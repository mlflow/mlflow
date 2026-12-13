"""Budget tracking and enforcement for the MLflow Gateway.

This module provides budget-related functions for recording costs, refreshing policies,
firing exceeded-budget webhooks, and creating on_complete callbacks for budget recording.
"""

import dataclasses
import logging
import threading
from concurrent.futures import Future
from functools import partial

from cachetools.func import ttl_cache
from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

import mlflow
from mlflow.entities import SpanType
from mlflow.entities.gateway_budget_policy import BudgetAction, BudgetTargetScope
from mlflow.entities.trace_location import MlflowExperimentLocation
from mlflow.entities.webhook import WebhookAction, WebhookEntity, WebhookEvent
from mlflow.environment_variables import MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget_tracker import (
    BudgetBackfillPending,
    BudgetTracker,
    BudgetTrackerUnavailable,
    BudgetWindow,
    get_budget_tracker,
)
from mlflow.gateway.tracing_utils import (
    _gateway_span_attributes,
    _gateway_span_name,
    _get_model_span_info,
    build_gateway_trace_metadata,
)
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.constant import CostKey, SpanAttributeKey
from mlflow.tracing.utils import calculate_cost_by_model_and_token_usage
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME
from mlflow.webhooks.delivery import deliver_webhook
from mlflow.webhooks.types import BudgetPolicyExceededPayload

_logger = logging.getLogger(__name__)
_refresh_lock = threading.Lock()
_refresh_in_progress: Future[None] | None = None


def calculate_existing_cost_for_windows(
    store: SqlAlchemyStore, windows: list[BudgetWindow]
) -> dict[str, float]:
    """Calculate spend for budget windows from trace history.

    Queries historical trace cost data for each window so that budget tracking
    accounts for spend across all gateway workers and survives server restarts.

    Returns:
        Dict mapping budget_policy_id to historical spend amount.
    """
    result: dict[str, float] = {}
    if not windows:
        return result

    for window in windows:
        try:
            start_ms = int(window.window_start.timestamp() * 1000)
            end_ms = int(window.window_end.timestamp() * 1000)
            workspace = (
                window.policy.workspace
                if window.policy.target_scope == BudgetTargetScope.WORKSPACE
                else None
            )
            # The policy's target_value is interpreted per scope: it filters trace
            # history by gateway endpoint for ENDPOINT policies and by recorded auth
            # username for USER policies.
            endpoint_id = (
                window.policy.target_value
                if window.policy.target_scope == BudgetTargetScope.ENDPOINT
                else None
            )
            username = (
                window.policy.target_value
                if window.policy.target_scope == BudgetTargetScope.USER
                else None
            )
            spend = store.sum_gateway_trace_cost(
                start_time_ms=start_ms,
                end_time_ms=end_ms,
                workspace=workspace,
                endpoint_id=endpoint_id,
                username=username,
            )
            # A successful zero must be distinguishable from a failed history read
            # so Redis can mark an empty window ready for admission.
            result[window.policy.budget_policy_id] = spend
        except Exception:
            _logger.debug(
                "Failed to calculate existing cost for policy %s",
                window.policy.budget_policy_id,
                exc_info=True,
            )
    return result


def _get_registry_store():
    """Return the model registry store used for webhook delivery, or None."""
    from mlflow.server.handlers import _get_model_registry_store

    try:
        return _get_model_registry_store()
    except Exception:
        return None


def maybe_refresh_budget_policies(
    store: SqlAlchemyStore, *, for_admission: bool = False, force: bool = False
) -> None:
    """Share one refresh and its outcome across admissions, completions and policy handlers."""
    global _refresh_in_progress

    tracker = get_budget_tracker()
    while True:
        with _refresh_lock:
            if _refresh_in_progress is None:
                if force:
                    tracker.invalidate()
                elif not tracker.needs_refresh():
                    return
                _refresh_in_progress = refresh = Future()
                break
            refresh = _refresh_in_progress

        # A policy mutation must read the database again after an older refresh
        # finishes. Other callers can share that refresh, including its failure.
        error = refresh.exception()
        if not force:
            if for_admission and error is not None:
                raise BudgetTrackerUnavailable(str(error)) from error
            return

    try:
        _refresh_budget_policies(store, tracker)
    except BudgetTrackerUnavailable as e:
        tracker.invalidate()
        refresh.set_exception(e)
        if for_admission:
            raise
        _logger.debug("Failed to refresh budget policies", exc_info=True)
    except Exception:
        _logger.debug("Failed to refresh budget policies", exc_info=True)
    finally:
        with _refresh_lock:
            _refresh_in_progress = None
            if not refresh.done():
                refresh.set_result(None)


def _refresh_budget_policies(store: SqlAlchemyStore, tracker: BudgetTracker) -> None:
    """Refresh budget policies and seed their spend from trace history.

    Seeding a window from trace history can carry it past its limit without any single
    request observing the crossing, so the windows that crossed here are alerted on too.
    Otherwise the flag would already be set by the time the next request records a cost,
    and the transition ``record_cost`` reports would never happen.
    """
    policies = store.list_budget_policies_across_workspaces()
    # Copies, so they keep the bounds the spend is calculated for even if a request
    # rolls a tracked window in place in the meantime.
    windows = [dataclasses.replace(w) for w in tracker.refresh_policies(policies)]
    existing_spend = calculate_existing_cost_for_windows(store, windows)
    if newly_exceeded := tracker.backfill_spend(existing_spend, windows):
        # The flag is committed by the time we get here, so delivery is
        # best-effort: if it fails the window stays muted. This is the tradeoff
        # ``record_cost`` already makes, where the flag flips atomically and
        # ``on_complete`` then delivers. Making delivery recoverable needs
        # "already alerted" persisted apart from "currently exceeded", which is
        # a larger change than this fix.
        if registry_store := _get_registry_store():
            # No request workspace here: the payload falls back to the policy's own.
            fire_budget_exceeded_webhooks(newly_exceeded, None, registry_store)
        else:
            _logger.debug(
                "%d budget window(s) crossed their limit during refresh, but no "
                "model registry store is available to deliver the webhook",
                len(newly_exceeded),
            )


def _compute_cost_from_child_spans(trace_id: str) -> float:
    """Sum total cost across child spans.

    Prefers ``LLM_COST`` if already set on the span (computed at span.end()),
    otherwise falls back to calculating from MODEL + CHAT_USAGE via LiteLLM.
    """
    total = 0.0
    for info in _get_model_span_info(trace_id):
        if llm_cost := info.attributes.get(SpanAttributeKey.LLM_COST):
            total += llm_cost.get(CostKey.TOTAL_COST, 0.0)
        else:
            model_name = info.attributes.get(SpanAttributeKey.MODEL)
            usage = info.attributes.get(SpanAttributeKey.CHAT_USAGE)
            if not usage:
                continue
            model_provider = info.attributes.get(SpanAttributeKey.MODEL_PROVIDER)
            region = info.attributes.get(SpanAttributeKey.MODEL_REGION)
            region_kwargs = {"model_region": region} if region else {}
            if cost := calculate_cost_by_model_and_token_usage(
                model_name, usage, model_provider, **region_kwargs
            ):
                total += cost.get(CostKey.TOTAL_COST, 0.0)
    return total


def fire_budget_exceeded_webhooks(
    newly_exceeded: list[BudgetWindow],
    workspace: str | None,
    registry_store,
) -> None:
    """Fire budget_policy.exceeded webhooks for newly-exceeded budget windows."""
    event = WebhookEvent(WebhookEntity.BUDGET_POLICY, WebhookAction.EXCEEDED)

    for window in newly_exceeded:
        policy = window.policy
        if policy.budget_action != BudgetAction.ALERT:
            continue

        payload = BudgetPolicyExceededPayload(
            budget_policy_id=policy.budget_policy_id,
            budget_unit=policy.budget_unit.value,
            budget_amount=policy.budget_amount,
            current_spend=window.cumulative_spend,
            duration_unit=policy.duration.unit.value,
            duration_value=policy.duration.value,
            target_scope=policy.target_scope.value,
            workspace=workspace or (policy.workspace or DEFAULT_WORKSPACE_NAME),
            target_value=policy.target_value,
            window_start=int(window.window_start.timestamp() * 1000),
        )
        deliver_webhook(event=event, payload=payload, store=registry_store)


def _create_budget_error_trace(
    endpoint_config: GatewayEndpointConfig,
    exception: HTTPException,
    metadata: dict[str, str] | None = None,
) -> None:
    """Create an error trace for a budget limit rejection.

    Only creates a trace when usage tracking is enabled, matching the guard
    in ``maybe_traced_gateway_call``.
    """
    if not endpoint_config.usage_tracking:
        return
    try:
        with mlflow.start_span(
            name=_gateway_span_name(endpoint_config),
            span_type=SpanType.LLM,
            trace_destination=MlflowExperimentLocation(endpoint_config.experiment_id),
            attributes=_gateway_span_attributes(endpoint_config),
        ) as span:
            if metadata:
                mlflow.update_current_trace(metadata=metadata)
            span.record_exception(exception)
    except Exception:
        _logger.debug("Failed to create budget error trace", exc_info=True)


@ttl_cache(maxsize=1, ttl=60)
def _warn_budget_unavailable(fail_closed: bool) -> None:
    _logger.warning(
        "Redis is unavailable for gateway budget checks. %s requests "
        "(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED=%s).",
        "Rejecting" if fail_closed else "Allowing",
        fail_closed,
    )


async def check_budget_limit(
    store: SqlAlchemyStore,
    endpoint_config: GatewayEndpointConfig,
    workspace: str | None = None,
    username: str | None = None,
    request_headers: dict[str, str] | None = None,
    metadata: dict[str, str] | None = None,
) -> None:
    """Check if any REJECT-capable budget policy is exceeded.

    Raises HTTPException(429) with an error trace if the budget limit is exceeded.
    If Redis is unavailable, fail closed with HTTP 503 unless configured to fail open.

    Args:
        store: The tracking store holding the budget policies.
        endpoint_config: The endpoint the request is routed to.
        workspace: The workspace the request was made from.
        username: The authenticated username the request was made by.
        request_headers: HTTP request headers, which identify the request's caller.
        metadata: Trace metadata for the request (e.g. auth user info), recorded on the
            error trace of a rejected request.
    """

    def refresh_and_check() -> tuple[bool, BudgetWindow | None]:
        check = partial(
            get_budget_tracker().should_reject_request,
            workspace=workspace,
            endpoint_id=endpoint_config.endpoint_id,
            username=username,
        )
        maybe_refresh_budget_policies(store, for_admission=True)
        try:
            return check()
        except BudgetBackfillPending:
            # Another worker published a window after our last refresh. Finish
            # its backfill once before applying the configured failure policy.
            maybe_refresh_budget_policies(store, for_admission=True)
            return check()

    try:
        exceeded, window = await run_in_threadpool(refresh_and_check)
    except BudgetTrackerUnavailable as e:
        fail_closed = MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.get()
        _warn_budget_unavailable(fail_closed)
        if fail_closed:
            raise MlflowException(
                "Gateway budget check is temporarily unavailable. Please retry later.",
                error_code=TEMPORARILY_UNAVAILABLE,
            ) from e
        return

    if exceeded:
        policy = window.policy
        unit = policy.duration.unit.value.lower()
        if policy.duration.value == 1:
            unit = unit.rstrip("s")
        reset_time = window.window_end.strftime("%Y-%m-%dT%H:%M:%SZ")
        detail = (
            f"Budget limit exceeded. "
            f"Limit: ${policy.budget_amount:.2f} USD per "
            f"{policy.duration.value} {unit}. "
            f"Budget resets at {reset_time}. "
            "Request rejected."
        )
        exc = HTTPException(status_code=429, detail=detail)
        trace_metadata = build_gateway_trace_metadata(endpoint_config, metadata, request_headers)
        _create_budget_error_trace(endpoint_config, exc, trace_metadata)
        raise exc


def make_budget_on_complete(
    store: SqlAlchemyStore,
    workspace: str | None,
    endpoint_id: str | None = None,
    username: str | None = None,
):
    """Create an on_complete callback that records budget cost from child span attributes."""
    registry_store = _get_registry_store()

    def on_complete():
        try:
            span = mlflow.get_current_active_span()
            if not span:
                return

            total_cost = _compute_cost_from_child_spans(span.trace_id)
            if total_cost <= 0:
                return

            maybe_refresh_budget_policies(store)
            tracker = get_budget_tracker()
            if newly_exceeded := tracker.record_cost(
                total_cost, workspace=workspace, endpoint_id=endpoint_id, username=username
            ):
                if registry_store:
                    fire_budget_exceeded_webhooks(newly_exceeded, workspace, registry_store)
        except Exception:
            _logger.debug("Failed to record budget cost", exc_info=True)

    return on_complete
