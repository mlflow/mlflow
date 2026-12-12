"""Request rate limit enforcement for the MLflow AI Gateway."""

from __future__ import annotations

import logging
import os
import threading

from cachetools.func import ttl_cache
from fastapi import HTTPException, Request
from starlette.concurrency import run_in_threadpool

from mlflow.entities.gateway_endpoint import (
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.environment_variables import (
    _MLFLOW_SERVER_WORKERS,
    MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.rate_limit_tracker import (
    RateLimitTracker,
    RateLimitTrackerUnavailable,
    get_rate_limit_redis_url,
    get_rate_limit_tracker,
)
from mlflow.gateway.rate_limit_tracker.in_memory import InMemoryRateLimitTracker
from mlflow.protos.databricks_pb2 import RESOURCE_EXHAUSTED, TEMPORARILY_UNAVAILABLE, ErrorCode
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig

_logger = logging.getLogger(__name__)
_warn_lock = threading.Lock()
_warned_multi_worker = False
_failure_lock = threading.Lock()
_failure_count = 0


def resolve_caller_identity(request: Request) -> str:
    """Resolve the prefixed caller identity for USER_DEFAULT rate limiting.

    Authenticated usernames take precedence over client IP addresses, and distinct
    prefixes prevent collisions between the two namespaces.
    """
    if username := getattr(request.state, "username", None):
        return f"user:{username}"
    host = request.client.host if request.client and request.client.host else "unknown"
    return f"ip:{host}"


def _configured_worker_count() -> int:
    workers = _MLFLOW_SERVER_WORKERS.get() or 1
    if raw := os.environ.get("WEB_CONCURRENCY"):
        try:
            workers = max(workers, int(raw))
        except ValueError:
            pass
    return workers


def _emit_multi_worker_warning(workers: int) -> None:
    global _warned_multi_worker
    with _warn_lock:
        if _warned_multi_worker:
            return
        _warned_multi_worker = True
    _logger.warning(
        "AI Gateway rate limits are using the in-memory tracker with %d server workers. "
        "Counters are process-local, so effective limits can scale up to %dx the configured "
        "values. Configure MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL or "
        "MLFLOW_GATEWAY_BUDGET_REDIS_URL for exact multi-worker enforcement.",
        workers,
        workers,
    )


def _warn_if_multi_worker_in_memory(tracker: RateLimitTracker) -> None:
    if isinstance(tracker, InMemoryRateLimitTracker):
        workers = _configured_worker_count()
        if workers > 1:
            _emit_multi_worker_warning(workers)


def _reset_multi_worker_warning() -> None:
    global _warned_multi_worker
    with _warn_lock:
        _warned_multi_worker = False


def get_rate_limit_failure_count() -> int:
    """Return the number of tracker failures observed in this worker process."""
    with _failure_lock:
        return _failure_count


def _increment_failure_count() -> None:
    global _failure_count
    with _failure_lock:
        _failure_count += 1


def _reset_failure_count() -> None:
    global _failure_count
    with _failure_lock:
        _failure_count = 0


@ttl_cache(maxsize=2, ttl=60)
def _warn_rate_limit_unavailable(fail_closed: bool) -> None:
    _logger.warning(
        "Redis is unavailable for gateway rate limit checks. %s requests "
        "(MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED=%s).",
        "Rejecting" if fail_closed else "Allowing",
        fail_closed,
    )


def warn_if_multi_worker_rate_limits_at_startup() -> None:
    """Warn once at server startup when multiple workers run without Redis and limits exist."""
    workers = _configured_worker_count()
    if workers <= 1 or get_rate_limit_redis_url():
        return

    from mlflow.server.handlers import _get_tracking_store
    from mlflow.store.tracking.dbmodels.models import SqlGatewayEndpoint
    from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

    store = _get_tracking_store()
    if not isinstance(store, SqlAlchemyStore):
        return
    with store.ManagedSessionMaker() as session:
        has_rate_limits = (
            session
            .query(SqlGatewayEndpoint.endpoint_id)
            .filter(SqlGatewayEndpoint.rate_limits_json.isnot(None))
            .limit(1)
            .first()
            is not None
        )
    if has_rate_limits:
        _emit_multi_worker_warning(workers)


def _format_rate_limit_message(
    endpoint_name: str, limit: GatewayRateLimit, retry_after_seconds: int
) -> str:
    period = "minute" if limit.renewal_period == RateLimitRenewalPeriod.MINUTE else "hour"
    request_word = "request" if limit.requests == 1 else "requests"
    second_word = "second" if retry_after_seconds == 1 else "seconds"
    if limit.key == RateLimitKey.USER_DEFAULT:
        scope_desc = f"{limit.requests} {request_word} per {period} per caller ({limit.key.value})"
    else:
        scope_desc = f"{limit.requests} {request_word} per {period} ({limit.key.value})"
    return (
        f"Rate limit exceeded for endpoint '{endpoint_name}': {scope_desc}. "
        f"Retry after {retry_after_seconds} {second_word}."
    )


async def check_rate_limit(
    endpoint_config: GatewayEndpointConfig,
    request: Request,
) -> None:
    """Enforce configured request rate limits for a gateway endpoint.

    Endpoints without configured rate limits return immediately without initializing
    or calling the tracker. Rejected requests raise HTTP 429 with ``Retry-After`` and
    a structured ``RESOURCE_EXHAUSTED`` error detail without creating an error trace.
    """
    if not endpoint_config.rate_limits:
        return

    tracker = get_rate_limit_tracker()
    _warn_if_multi_worker_in_memory(tracker)
    caller = resolve_caller_identity(request)

    try:
        decision = await run_in_threadpool(
            tracker.try_acquire,
            endpoint_config.endpoint_id,
            caller,
            endpoint_config.rate_limits,
        )
    except RateLimitTrackerUnavailable as e:
        _increment_failure_count()
        fail_closed = MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.get()
        _warn_rate_limit_unavailable(fail_closed)
        if fail_closed:
            raise MlflowException(
                "Gateway rate limit check is temporarily unavailable. Please retry later.",
                error_code=TEMPORARILY_UNAVAILABLE,
            ) from e
        return
    if not decision.allowed:
        violated = decision.violated
        retry_after = max(1, decision.retry_after_seconds or 1)
        _logger.debug(
            "Rate limit exceeded for endpoint '%s' (key=%s, renewal_period=%s, retry_after=%ds)",
            endpoint_config.endpoint_name,
            violated.key.value,
            violated.renewal_period.value,
            retry_after,
        )
        raise HTTPException(
            status_code=429,
            detail={
                "error_code": ErrorCode.Name(RESOURCE_EXHAUSTED),
                "message": _format_rate_limit_message(
                    endpoint_config.endpoint_name, violated, retry_after
                ),
            },
            headers={"Retry-After": str(retry_after)},
        )
