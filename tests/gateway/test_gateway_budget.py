import asyncio
import dataclasses
import threading
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import fastapi
import pytest

import mlflow
import mlflow.gateway.budget_tracker as _bt_module
from mlflow.entities import SpanStatusCode, SpanType
from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
    GatewayBudgetPolicy,
)
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES, MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget import (
    _compute_cost_from_child_spans,
    _warn_budget_unavailable,
    calculate_existing_cost_for_windows,
    check_budget_limit,
    fire_budget_exceeded_webhooks,
    make_budget_on_complete,
    maybe_refresh_budget_policies,
)
from mlflow.gateway.budget_tracker import BudgetTrackerUnavailable, get_budget_tracker
from mlflow.gateway.budget_tracker.redis import RedisBudgetTracker
from mlflow.gateway.tracing_utils import _ModelSpanInfo, maybe_traced_gateway_call
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
from mlflow.tracing.constant import CostKey, SpanAttributeKey, TraceMetadataKey
from mlflow.tracking._tracking_service import utils as tracking_utils
from mlflow.tracking.fluent import _get_experiment_id
from mlflow.utils.workspace_context import WorkspaceContext

_DELIVER_FUNC = "mlflow.gateway.budget.deliver_webhook"
_REGISTRY_STORE_FUNC = "mlflow.server.handlers._get_model_registry_store"


@pytest.fixture(autouse=True)
def _reset_budget_tracker():
    _bt_module._budget_tracker = None
    yield
    _bt_module._budget_tracker = None


def _make_policy(
    budget_policy_id="bp-test",
    budget_amount=100.0,
    budget_action=BudgetAction.ALERT,
    target_scope=BudgetTargetScope.GLOBAL,
    target_value=None,
):
    return GatewayBudgetPolicy(
        budget_policy_id=budget_policy_id,
        budget_unit=BudgetUnit.USD,
        budget_amount=budget_amount,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=target_scope,
        budget_action=budget_action,
        created_at=0,
        last_updated_at=0,
        target_value=target_value,
    )


def _make_endpoint_config(experiment_id=None, endpoint_id="ep-test"):
    return GatewayEndpointConfig(
        endpoint_id=endpoint_id,
        endpoint_name="test-endpoint",
        experiment_id=experiment_id or _get_experiment_id(),
        usage_tracking=True,
        models=[],
    )


_NO_TRACE_CONFIG = GatewayEndpointConfig(
    endpoint_id="ep-test",
    endpoint_name="test-endpoint",
    experiment_id=None,
    models=[],
)


def _make_store(policies=None):
    store = MagicMock()
    store.list_budget_policies_across_workspaces.return_value = policies or []
    store.sum_gateway_trace_cost.return_value = 0.0
    return store


async def maybe_traced_call(provider_func, endpoint_config, on_complete):
    traced = maybe_traced_gateway_call(provider_func, endpoint_config, on_complete=on_complete)
    return await traced({"messages": [{"role": "user", "content": "test"}]})


async def _provider_with_cost(payload):
    """Simulates a provider that sets LLM_COST on its child span."""
    with mlflow.start_span("provider/openai/gpt-4o", span_type=SpanType.LLM) as span:
        span.set_attributes({
            SpanAttributeKey.MODEL: "gpt-4o",
            SpanAttributeKey.MODEL_PROVIDER: "openai",
            SpanAttributeKey.LLM_COST: {
                CostKey.INPUT_COST: 0.025,
                CostKey.OUTPUT_COST: 0.050,
                CostKey.TOTAL_COST: 0.075,
            },
        })
    return {"choices": [{"message": {"content": "Hello"}}]}


async def _provider_no_cost(payload):
    """Simulates a provider that creates a span without cost attributes."""
    with mlflow.start_span("provider/custom/no-cost", span_type=SpanType.LLM) as span:
        span.set_attribute(SpanAttributeKey.MODEL, "custom-model")
    return {"choices": [{"message": {"content": "Hello"}}]}


# --- make_budget_on_complete integration tests ---


@pytest.mark.asyncio
async def test_budget_on_complete_records_cost():
    policy = _make_policy(budget_amount=100.0)
    store = _make_store(policies=[policy])

    on_complete = make_budget_on_complete(store, workspace=None)
    await maybe_traced_call(_provider_with_cost, _make_endpoint_config(), on_complete)

    tracker = get_budget_tracker()
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == pytest.approx(0.075)


@pytest.mark.asyncio
async def test_budget_on_complete_no_span():
    store = _make_store()
    on_complete = make_budget_on_complete(store, workspace=None)
    on_complete()  # called outside trace context — should not raise


@pytest.mark.asyncio
async def test_budget_on_complete_no_cost():
    policy = _make_policy(budget_amount=100.0)
    store = _make_store(policies=[policy])

    on_complete = make_budget_on_complete(store, workspace=None)
    await maybe_traced_call(_provider_no_cost, _make_endpoint_config(), on_complete)

    # No cost was computed, so record_cost was never called.
    # The tracker may or may not have refreshed policies (early return before refresh).
    tracker = get_budget_tracker()
    window = tracker._get_window_info("bp-test")
    if window is not None:
        assert window.cumulative_spend == 0.0


@pytest.mark.asyncio
async def test_budget_on_complete_triggers_webhook():
    with patch(_DELIVER_FUNC) as mock_deliver:
        policy = _make_policy(budget_amount=0.05, budget_action=BudgetAction.ALERT)
        store = _make_store(policies=[policy])
        endpoint_config = _make_endpoint_config()

        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)

        mock_deliver.assert_called_once()
        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["budget_policy_id"] == "bp-test"
        assert payload["budget_amount"] == 0.05
        assert payload["current_spend"] == pytest.approx(0.075)


@pytest.mark.asyncio
async def test_budget_on_complete_no_webhook_for_reject():
    with patch(_DELIVER_FUNC) as mock_deliver:
        policy = _make_policy(budget_amount=0.05, budget_action=BudgetAction.REJECT)
        store = _make_store(policies=[policy])
        endpoint_config = _make_endpoint_config()

        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)

        mock_deliver.assert_not_called()
        tracker = get_budget_tracker()
        assert tracker._get_window_info("bp-test").exceeded is True


# --- multi-invocation integration test ---


@pytest.mark.asyncio
async def test_budget_accumulates_over_multiple_invocations():
    with patch(_DELIVER_FUNC) as mock_deliver:
        policy = _make_policy(budget_amount=0.20, budget_action=BudgetAction.ALERT)
        store = _make_store(policies=[policy])
        endpoint_config = _make_endpoint_config()

        # Call 1: 0.075 spend, under budget
        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)
        mock_deliver.assert_not_called()

        # Call 2: 0.15 spend, still under budget
        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)
        mock_deliver.assert_not_called()

        # Call 3: 0.225 spend, exceeds $0.20 budget → webhook fires
        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)
        mock_deliver.assert_called_once()

        tracker = get_budget_tracker()
        window = tracker._get_window_info("bp-test")
        assert window.cumulative_spend == pytest.approx(0.225)
        assert window.exceeded is True

        # Call 4: already exceeded, webhook should not fire again
        on_complete = make_budget_on_complete(store, workspace=None)
        await maybe_traced_call(_provider_with_cost, endpoint_config, on_complete)
        mock_deliver.assert_called_once()  # still just the one call

        window = tracker._get_window_info("bp-test")
        assert window.cumulative_spend == pytest.approx(0.30)


# --- fire_budget_exceeded_webhooks tests ---


def test_fire_budget_exceeded_webhooks_alert():
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_policy(budget_amount=50.0, budget_action=BudgetAction.ALERT)
        tracker.refresh_policies([policy])
        crossed = tracker.record_cost(60.0)
        assert len(crossed) == 1

        fire_budget_exceeded_webhooks(crossed, workspace=None, registry_store=MagicMock())
        mock_deliver.assert_called_once()

        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["budget_policy_id"] == "bp-test"
        assert payload["budget_amount"] == 50.0
        assert payload["current_spend"] == 60.0


def test_fire_budget_exceeded_webhooks_reject_skipped():
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_policy(budget_amount=50.0, budget_action=BudgetAction.REJECT)
        tracker.refresh_policies([policy])
        crossed = tracker.record_cost(60.0)
        assert len(crossed) == 1

        fire_budget_exceeded_webhooks(crossed, workspace=None, registry_store=MagicMock())
        mock_deliver.assert_not_called()


def test_fire_budget_exceeded_webhooks_with_workspace():
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_policy(budget_amount=50.0, budget_action=BudgetAction.ALERT)
        tracker.refresh_policies([policy])
        crossed = tracker.record_cost(60.0)

        fire_budget_exceeded_webhooks(crossed, workspace="my-ws", registry_store=MagicMock())
        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["workspace"] == "my-ws"


# --- maybe_refresh_budget_policies tests ---


def test_maybe_refresh_budget_policies():
    store = MagicMock()
    store.list_budget_policies_across_workspaces.return_value = [_make_policy()]
    store.sum_gateway_trace_cost.return_value = 0.0

    maybe_refresh_budget_policies(store)

    store.list_budget_policies_across_workspaces.assert_called_once()
    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-test") is not None


def test_maybe_refresh_keeps_other_workspaces_windows(tmp_path, db_uri, monkeypatch):
    # A refresh is triggered by whichever workspace happens to send a request. It must not
    # drop the windows belonging to the other workspaces.
    # https://github.com/mlflow/mlflow/issues/26052
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())

    policy_ids = {}
    for workspace in ("budget-refresh-a", "budget-refresh-b"):
        with WorkspaceContext(workspace):
            policy_ids[workspace] = store.create_budget_policy(
                budget_unit=BudgetUnit.USD,
                budget_amount=100.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
                target_scope=BudgetTargetScope.WORKSPACE,
                budget_action=BudgetAction.REJECT,
            ).budget_policy_id

    tracker = get_budget_tracker()
    with WorkspaceContext("budget-refresh-a"):
        maybe_refresh_budget_policies(store)
    tracker.record_cost(150.0, workspace="budget-refresh-a")
    assert tracker.should_reject_request(workspace="budget-refresh-a")[0]

    # The refresh interval elapses and the next request happens to come from the other
    # workspace.
    tracker.invalidate()
    with WorkspaceContext("budget-refresh-b"):
        maybe_refresh_budget_policies(store)

    assert tracker._get_window_info(policy_ids["budget-refresh-b"]) is not None
    assert tracker._get_window_info(policy_ids["budget-refresh-a"]) is not None
    assert tracker.should_reject_request(workspace="budget-refresh-a")[0]


def test_maybe_refresh_skips_when_not_needed():
    tracker = get_budget_tracker()
    tracker.refresh_policies([_make_policy()])

    store = MagicMock()
    maybe_refresh_budget_policies(store)
    store.list_budget_policies_across_workspaces.assert_not_called()


@pytest.mark.asyncio
async def test_policy_mutation_refreshes_again_after_in_flight_read():
    started = threading.Event()
    release = threading.Event()
    policy = _make_policy(budget_amount=10, budget_action=BudgetAction.REJECT)
    store = _make_store([policy])
    store.sum_gateway_trace_cost.return_value = 20

    def read_old_policies():
        started.set()
        release.wait(timeout=5)
        return []

    old_store = _make_store()
    old_store.list_budget_policies_across_workspaces.side_effect = read_old_policies
    first = asyncio.create_task(asyncio.to_thread(maybe_refresh_budget_policies, old_store))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        update = asyncio.create_task(
            asyncio.to_thread(maybe_refresh_budget_policies, store, force=True)
        )
        done, _ = await asyncio.wait([update], timeout=0.1)
    finally:
        release.set()
    await asyncio.gather(first, update)
    assert not done
    store.list_budget_policies_across_workspaces.assert_called_once()
    assert get_budget_tracker().should_reject_request()[0]


# --- calculate_existing_cost_for_windows tests ---


def test_calculate_existing_cost_on_new_windows():
    tracker = get_budget_tracker()
    new_windows = tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    store = MagicMock()
    store.sum_gateway_trace_cost.return_value = 42.0

    existing_spend = calculate_existing_cost_for_windows(store, new_windows)
    tracker.backfill_spend(existing_spend)

    store.sum_gateway_trace_cost.assert_called_once()
    assert tracker._get_window_info("bp-test").cumulative_spend == 42.0


def test_calculate_existing_cost_skipped_when_no_new_windows():
    store = MagicMock()
    result = calculate_existing_cost_for_windows(store, [])
    assert result == {}
    store.sum_gateway_trace_cost.assert_not_called()


def test_calculate_existing_cost_handles_store_error():
    tracker = get_budget_tracker()
    new_windows = tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    store = MagicMock()
    store.sum_gateway_trace_cost.side_effect = Exception("DB error")

    existing_spend = calculate_existing_cost_for_windows(store, new_windows)
    assert existing_spend == {}
    tracker.backfill_spend(existing_spend)

    assert tracker._get_window_info("bp-test").cumulative_spend == 0.0


def test_calculate_existing_cost_includes_successful_zero():
    tracker = get_budget_tracker()
    new_windows = tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    store = MagicMock()
    store.sum_gateway_trace_cost.return_value = 0.0

    existing_spend = calculate_existing_cost_for_windows(store, new_windows)
    assert existing_spend == {"bp-test": 0.0}

    tracker.backfill_spend(existing_spend)
    assert tracker._get_window_info("bp-test").cumulative_spend == 0.0


@pytest.mark.parametrize("use_redis", [False, True])
def test_empty_history_does_not_trigger_zero_budget_alert(monkeypatch, use_redis):
    if use_redis:
        fakeredis = pytest.importorskip("fakeredis")
        tracker = RedisBudgetTracker(_client=fakeredis.FakeRedis(decode_responses=True))
        monkeypatch.setattr(_bt_module, "_budget_tracker", tracker)
    store = _make_store([_make_policy(budget_amount=0)])
    maybe_refresh_budget_policies(store)
    store.sum_gateway_trace_cost.assert_called_once()
    assert not get_budget_tracker()._get_window_info("bp-test").exceeded
    assert len(get_budget_tracker().record_cost(1.0)) == 1


def test_refresh_triggers_backfill():
    store = MagicMock()
    store.list_budget_policies_across_workspaces.return_value = [_make_policy(budget_amount=100.0)]
    store.sum_gateway_trace_cost.return_value = 25.0

    maybe_refresh_budget_policies(store)

    store.sum_gateway_trace_cost.assert_called_once()
    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-test").cumulative_spend == 25.0


def test_refresh_fires_webhook_when_backfill_crosses_the_limit():
    # The crossing is only ever visible in trace history: no single record_cost call
    # makes the transition, so without alerting here the window is silently muted.
    store = _make_store(policies=[_make_policy(budget_amount=100.0)])
    store.sum_gateway_trace_cost.return_value = 150.0

    with (
        patch(_DELIVER_FUNC) as mock_deliver,
        patch(_REGISTRY_STORE_FUNC),
    ):
        maybe_refresh_budget_policies(store)

    mock_deliver.assert_called_once()
    payload = mock_deliver.call_args.kwargs["payload"]
    assert payload["budget_policy_id"] == "bp-test"
    assert payload["budget_amount"] == 100.0
    assert payload["current_spend"] == 150.0
    assert get_budget_tracker()._get_window_info("bp-test").exceeded is True


def test_refresh_does_not_refire_for_an_already_exceeded_window():
    store = _make_store(policies=[_make_policy(budget_amount=100.0)])
    store.sum_gateway_trace_cost.return_value = 150.0

    with (
        patch(_DELIVER_FUNC) as mock_deliver,
        patch(_REGISTRY_STORE_FUNC),
    ):
        maybe_refresh_budget_policies(store)
        tracker = get_budget_tracker()
        tracker.invalidate()
        store.sum_gateway_trace_cost.return_value = 400.0
        maybe_refresh_budget_policies(store)

    mock_deliver.assert_called_once()


def test_refresh_does_not_fire_below_the_limit():
    store = _make_store(policies=[_make_policy(budget_amount=100.0)])
    store.sum_gateway_trace_cost.return_value = 25.0

    with (
        patch(_DELIVER_FUNC) as mock_deliver,
        patch(_REGISTRY_STORE_FUNC),
    ):
        maybe_refresh_budget_policies(store)

    mock_deliver.assert_not_called()


def test_refresh_does_not_fire_for_a_reject_policy():
    # fire_budget_exceeded_webhooks alerts on ALERT policies only, on this path too.
    store = _make_store(
        policies=[_make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)]
    )
    store.sum_gateway_trace_cost.return_value = 150.0

    with (
        patch(_DELIVER_FUNC) as mock_deliver,
        patch(_REGISTRY_STORE_FUNC),
    ):
        maybe_refresh_budget_policies(store)

    mock_deliver.assert_not_called()
    assert get_budget_tracker()._get_window_info("bp-test").exceeded is True


def test_a_crossing_is_alerted_once_whether_backfill_or_record_cost_sees_it_first():
    # Same window, opposite order: the live request crosses the limit first, so the
    # later backfill must stay quiet rather than alert a second time.
    store = _make_store(policies=[_make_policy(budget_amount=100.0)])

    with (
        patch(_DELIVER_FUNC) as mock_deliver,
        patch(_REGISTRY_STORE_FUNC),
    ):
        maybe_refresh_budget_policies(store)
        tracker = get_budget_tracker()
        crossed = tracker.record_cost(150.0)
        fire_budget_exceeded_webhooks(crossed, workspace=None, registry_store=MagicMock())

        tracker.invalidate()
        store.sum_gateway_trace_cost.return_value = 150.0
        maybe_refresh_budget_policies(store)

    mock_deliver.assert_called_once()


# --- check_budget_limit tests ---


@pytest.mark.asyncio
async def test_budget_refresh_and_admission_run_off_event_loop():
    loop_thread = threading.get_ident()
    store = _make_store()
    threads = []

    def list_policies():
        threads.append(threading.get_ident())
        return []

    def check(**kwargs):
        threads.append(threading.get_ident())
        return False, None

    with (
        patch.object(
            store, "list_budget_policies_across_workspaces", side_effect=list_policies
        ) as refresh,
        patch.object(get_budget_tracker(), "should_reject_request", side_effect=check) as admit,
    ):
        await check_budget_limit(store, _NO_TRACE_CONFIG)

    refresh.assert_called_once()
    admit.assert_called_once()
    assert loop_thread not in threads


@pytest.mark.asyncio
@pytest.mark.parametrize("external_refresh", [False, True])
async def test_concurrent_admission_waits_for_budget_backfill(external_refresh):
    store = _make_store([_make_policy(budget_amount=10, budget_action=BudgetAction.REJECT)])
    started = threading.Event()
    release = threading.Event()

    def sum_cost(**kwargs):
        started.set()
        release.wait(timeout=5)
        return 20

    async def check():
        with pytest.raises(fastapi.HTTPException, match="Request rejected") as exc:
            await check_budget_limit(store, _NO_TRACE_CONFIG)
        assert exc.value.status_code == 429

    with patch.object(store, "sum_gateway_trace_cost", side_effect=sum_cost) as backfill:
        first = asyncio.create_task(
            asyncio.to_thread(maybe_refresh_budget_policies, store) if external_refresh else check()
        )
        try:
            assert await asyncio.to_thread(started.wait, 5)
            second = asyncio.create_task(check())
            done, _ = await asyncio.wait([second], timeout=0.1)
        finally:
            release.set()
        await asyncio.gather(first, second)
        assert not done
        backfill.assert_called_once()


@pytest.mark.asyncio
async def test_admission_finishes_another_workers_pending_backfill(monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    publishing = RedisBudgetTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    admitting = RedisBudgetTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    monkeypatch.setattr(_bt_module, "_budget_tracker", admitting)
    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.name, "false")
    policy = _make_policy(budget_amount=10, budget_action=BudgetAction.REJECT)
    store = _make_store([policy])
    store.sum_gateway_trace_cost.return_value = 20

    admitting.refresh_policies([])
    publishing.refresh_policies([policy])
    with pytest.raises(fastapi.HTTPException, match="Request rejected") as exc:
        await check_budget_limit(store, _NO_TRACE_CONFIG)
    assert exc.value.status_code == 429
    store.sum_gateway_trace_cost.assert_called_once()
    assert publishing.should_reject_request()[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", [True, False])
@pytest.mark.parametrize("failure", ["refresh", "backfill", "external_backfill"])
async def test_redis_refresh_failure_is_shared_and_retried(monkeypatch, fail_closed, failure):
    fakeredis = pytest.importorskip("fakeredis")
    redis = pytest.importorskip("redis")
    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.name, str(fail_closed))
    client = fakeredis.FakeRedis(decode_responses=True)
    tracker = RedisBudgetTracker(_client=client)
    monkeypatch.setattr(_bt_module, "_budget_tracker", tracker)
    store = _make_store([_make_policy(budget_amount=10, budget_action=BudgetAction.REJECT)])
    store.sum_gateway_trace_cost.return_value = 20
    started = threading.Event()
    release = threading.Event()

    def timeout(*args, **kwargs):
        started.set()
        release.wait(timeout=5)
        raise redis.TimeoutError()

    async def check():
        if fail_closed:
            with pytest.raises(MlflowException, match="temporarily unavailable") as exc:
                await check_budget_limit(store, _NO_TRACE_CONFIG)
            assert exc.value.get_http_status_code() == 503
        else:
            await check_budget_limit(store, _NO_TRACE_CONFIG)

    command = "smembers" if failure == "refresh" else "hget"
    with patch.object(client, command, side_effect=timeout) as failed:
        first = asyncio.create_task(
            asyncio.to_thread(maybe_refresh_budget_policies, store)
            if failure == "external_backfill"
            else check()
        )
        try:
            assert await asyncio.to_thread(started.wait, 5)
            second = asyncio.create_task(check())
            done, _ = await asyncio.wait([second], timeout=0.1)
        finally:
            release.set()
        await asyncio.gather(first, second)
        assert not done
        failed.assert_called_once()

    assert tracker.needs_refresh()
    with pytest.raises(fastapi.HTTPException, match="Request rejected") as exc:
        await check_budget_limit(store, _NO_TRACE_CONFIG)
    assert exc.value.status_code == 429
    assert tracker._get_window_info("bp-test").cumulative_spend == 20
    assert not tracker.needs_refresh()


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_closed", [True, False])
async def test_budget_unavailable_warns_once_without_error_trace(monkeypatch, caplog, fail_closed):
    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.name, str(fail_closed))
    _warn_budget_unavailable.cache_clear()
    store = _make_store()
    endpoint = _make_endpoint_config()
    with (
        patch.object(
            get_budget_tracker(), "should_reject_request", side_effect=BudgetTrackerUnavailable
        ) as check,
        patch("mlflow.gateway.budget._create_budget_error_trace") as trace,
    ):
        for _ in range(2):
            if fail_closed:
                with pytest.raises(MlflowException, match="temporarily unavailable"):
                    await check_budget_limit(store, endpoint)
            else:
                await check_budget_limit(store, endpoint)

    assert check.call_count == 2
    trace.assert_not_called()
    assert caplog.text.count("Redis is unavailable for gateway budget checks") == 1


@pytest.mark.asyncio
async def test_check_budget_limit_no_policies():
    store = _make_store(policies=[])
    await check_budget_limit(store, _NO_TRACE_CONFIG)


@pytest.mark.asyncio
async def test_check_budget_limit_not_exceeded():
    policy = _make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(50.0)

    await check_budget_limit(store, _NO_TRACE_CONFIG)


@pytest.mark.asyncio
async def test_check_budget_limit_exceeded_rejects():
    policy = _make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(150.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG)


@pytest.mark.asyncio
async def test_check_budget_limit_alert_does_not_reject():
    policy = _make_policy(budget_amount=100.0, budget_action=BudgetAction.ALERT)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(150.0)

    await check_budget_limit(store, _NO_TRACE_CONFIG)


@pytest.mark.asyncio
async def test_check_budget_limit_error_message_format():
    policy = _make_policy(
        budget_policy_id="bp-monthly",
        budget_amount=500.0,
        budget_action=BudgetAction.REJECT,
    )
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(600.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected") as exc_info:
        await check_budget_limit(store, _NO_TRACE_CONFIG)

    detail = exc_info.value.detail
    assert "$500.00" in detail
    assert "1 day" in detail
    assert "resets at" in detail
    assert "Request rejected" in detail


@pytest.mark.asyncio
async def test_check_budget_limit_error_message_plural():
    policy = GatewayBudgetPolicy(
        budget_policy_id="bp-plural",
        budget_unit=BudgetUnit.USD,
        budget_amount=200.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.MONTHS, value=3),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.REJECT,
        created_at=0,
        last_updated_at=0,
    )
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(300.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected") as exc_info:
        await check_budget_limit(store, _NO_TRACE_CONFIG)

    detail = exc_info.value.detail
    assert "$200.00" in detail
    assert "3 months" in detail
    assert "resets at" in detail
    assert "Request rejected" in detail


@pytest.mark.asyncio
async def test_check_budget_limit_with_workspace():
    policy = GatewayBudgetPolicy(
        budget_policy_id="bp-ws",
        budget_unit=BudgetUnit.USD,
        budget_amount=50.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.WORKSPACE,
        budget_action=BudgetAction.REJECT,
        created_at=0,
        last_updated_at=0,
        workspace="ws1",
    )
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(100.0, workspace="ws1")

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG, workspace="ws1")

    await check_budget_limit(store, _NO_TRACE_CONFIG, workspace="ws2")


@pytest.mark.asyncio
async def test_check_budget_limit_multiple_policies():
    alert_policy = _make_policy(
        budget_policy_id="bp-alert",
        budget_amount=50.0,
        budget_action=BudgetAction.ALERT,
    )
    reject_policy = _make_policy(
        budget_policy_id="bp-reject",
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
    )
    store = _make_store(policies=[alert_policy, reject_policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([alert_policy, reject_policy])

    # 75 exceeds alert (50) but not reject (100) → no rejection
    tracker.record_cost(75.0)
    await check_budget_limit(store, _NO_TRACE_CONFIG)

    # Push to 105 → exceeds reject policy → should raise
    tracker.record_cost(30.0)
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG)


# --- _create_budget_error_trace tests ---


@pytest.mark.asyncio
async def test_check_budget_limit_creates_error_trace_when_exceeded():
    policy = _make_policy(budget_amount=10.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])
    endpoint_config = _make_endpoint_config()

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(20.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, endpoint_config)

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    root_span = trace.data.spans[0]
    assert root_span.name == "gateway/test-endpoint"
    assert root_span.status.status_code == SpanStatusCode.ERROR
    assert len(root_span.events) == 1
    assert root_span.events[0].name == "exception"


@pytest.mark.asyncio
async def test_check_budget_limit_error_trace_is_flagged_for_exclude_content():
    policy = _make_policy(budget_amount=10.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])
    endpoint_config = dataclasses.replace(_make_endpoint_config(), exclude_content=True)

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(20.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, endpoint_config)

    # Every trace of a content-excluded endpoint carries the flag, rejections included
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace.info.trace_metadata[TraceMetadataKey.GATEWAY_EXCLUDE_CONTENT] == "true"
    [root_span] = trace.data.spans
    assert root_span.status.status_code == SpanStatusCode.ERROR
    [event] = root_span.events
    assert event.attributes["exception.type"] == "HTTPException"


@pytest.mark.asyncio
async def test_check_budget_limit_no_trace_without_experiment_id():
    policy = _make_policy(budget_amount=10.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(20.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG)

    assert mlflow.get_last_active_trace_id() is None


@pytest.mark.asyncio
async def test_check_budget_limit_no_trace_when_under_budget():
    policy = _make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])
    endpoint_config = _make_endpoint_config()

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(50.0)

    await check_budget_limit(store, endpoint_config)

    assert mlflow.get_last_active_trace_id() is None


# --- endpoint-scoped budget tests ---


def _make_endpoint_policy(
    budget_policy_id="bp-ep",
    endpoint_id="ep-1",
    budget_amount=100.0,
    budget_action=BudgetAction.REJECT,
):
    return _make_policy(
        budget_policy_id=budget_policy_id,
        budget_amount=budget_amount,
        budget_action=budget_action,
        target_scope=BudgetTargetScope.ENDPOINT,
        target_value=endpoint_id,
    )


@pytest.mark.asyncio
async def test_check_budget_limit_endpoint_scoped_rejects_matching_endpoint():
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=100.0)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(150.0, endpoint_id="ep-1")

    # Requests to the matching endpoint are rejected...
    matching = _make_endpoint_config(endpoint_id="ep-1")
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, matching)

    # ...but requests to a different endpoint are not.
    other = _make_endpoint_config(endpoint_id="ep-2")
    await check_budget_limit(store, other)


@pytest.mark.asyncio
async def test_budget_on_complete_endpoint_scoped_records_matching_only():
    policy = _make_endpoint_policy(
        endpoint_id="ep-1", budget_amount=100.0, budget_action=BudgetAction.ALERT
    )
    store = _make_store(policies=[policy])

    # Cost recorded for a non-matching endpoint must not accumulate.
    on_complete = make_budget_on_complete(store, workspace=None, endpoint_id="ep-2")
    await maybe_traced_call(
        _provider_with_cost, _make_endpoint_config(endpoint_id="ep-2"), on_complete
    )

    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-ep").cumulative_spend == 0.0


@pytest.mark.asyncio
async def test_budget_on_complete_endpoint_scoped_accumulates_matching():
    policy = _make_endpoint_policy(
        endpoint_id="ep-1", budget_amount=100.0, budget_action=BudgetAction.ALERT
    )
    store = _make_store(policies=[policy])

    on_complete = make_budget_on_complete(store, workspace=None, endpoint_id="ep-1")
    await maybe_traced_call(
        _provider_with_cost, _make_endpoint_config(endpoint_id="ep-1"), on_complete
    )

    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-ep").cumulative_spend == pytest.approx(0.075)


def test_calculate_existing_cost_passes_endpoint_id_for_endpoint_policy():
    tracker = get_budget_tracker()
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=100.0)
    new_windows = tracker.refresh_policies([policy])

    store = MagicMock()
    store.sum_gateway_trace_cost.return_value = 12.0

    existing_spend = calculate_existing_cost_for_windows(store, new_windows)
    tracker.backfill_spend(existing_spend)

    store.sum_gateway_trace_cost.assert_called_once()
    # The endpoint_id filter is passed through, and workspace is not used.
    assert store.sum_gateway_trace_cost.call_args.kwargs["endpoint_id"] == "ep-1"
    assert store.sum_gateway_trace_cost.call_args.kwargs["workspace"] is None
    assert tracker._get_window_info("bp-ep").cumulative_spend == 12.0


def test_calculate_existing_cost_no_endpoint_id_for_global_policy():
    tracker = get_budget_tracker()
    policy = _make_policy(budget_amount=100.0)
    new_windows = tracker.refresh_policies([policy])

    store = MagicMock()
    store.sum_gateway_trace_cost.return_value = 5.0

    calculate_existing_cost_for_windows(store, new_windows)

    store.sum_gateway_trace_cost.assert_called_once()
    assert store.sum_gateway_trace_cost.call_args.kwargs["endpoint_id"] is None


def test_fire_budget_exceeded_webhooks_includes_target_value():
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_endpoint_policy(
            endpoint_id="ep-1", budget_amount=50.0, budget_action=BudgetAction.ALERT
        )
        tracker.refresh_policies([policy])
        crossed = tracker.record_cost(60.0, endpoint_id="ep-1")
        assert len(crossed) == 1

        fire_budget_exceeded_webhooks(crossed, workspace=None, registry_store=MagicMock())
        mock_deliver.assert_called_once()
        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["target_scope"] == "ENDPOINT"
        assert payload["target_value"] == "ep-1"


def test_fire_budget_exceeded_webhooks_target_value_none_for_global():
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_policy(budget_amount=50.0, budget_action=BudgetAction.ALERT)
        tracker.refresh_policies([policy])
        crossed = tracker.record_cost(60.0)

        fire_budget_exceeded_webhooks(crossed, workspace=None, registry_store=MagicMock())
        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["target_value"] is None


# --- endpoint-scoped edge cases: zero budget, exact boundary, mid-way crossing, overuse ---


@pytest.mark.asyncio
async def test_endpoint_budget_zero_rejects_immediately():
    # A $0 endpoint budget rejects the very first request (spend 0 >= limit 0).
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=0.0)
    store = _make_store(policies=[policy])

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _make_endpoint_config(endpoint_id="ep-1"))

    # Only the targeted endpoint is affected.
    await check_budget_limit(store, _make_endpoint_config(endpoint_id="ep-2"))


@pytest.mark.asyncio
async def test_check_budget_limit_endpoint_exact_boundary_rejects():
    # Spend exactly equal to the limit counts as exceeded (>= comparison).
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=100.0)
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(100.0, endpoint_id="ep-1")

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _make_endpoint_config(endpoint_id="ep-1"))


@pytest.mark.asyncio
async def test_endpoint_budget_crosses_midway_allows_then_rejects_next():
    # Soft cap: the request that crosses the limit still completes; the NEXT one is
    # rejected. Budget 0.10; each request costs 0.075.
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=0.10)
    store = _make_store(policies=[policy])
    config = _make_endpoint_config(endpoint_id="ep-1")

    # Empty budget: first pre-check passes.
    await check_budget_limit(store, config)

    # Request 1 (0.075): completes, recorded, still under budget.
    await maybe_traced_call(
        _provider_with_cost, config, make_budget_on_complete(store, None, "ep-1")
    )
    await check_budget_limit(store, config)  # 0.075 < 0.10 -> still allowed

    # Request 2 (0.075): NOT pre-rejected (pre-check above passed), completes and
    # pushes spend to 0.15, crossing the limit.
    await maybe_traced_call(
        _provider_with_cost, config, make_budget_on_complete(store, None, "ep-1")
    )
    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-ep").cumulative_spend == pytest.approx(0.15)

    # Request 3: now rejected before reaching the provider.
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, config)

    # A different endpoint is unaffected by ep-1's overspend.
    await check_budget_limit(store, _make_endpoint_config(endpoint_id="ep-2"))


@pytest.mark.asyncio
async def test_endpoint_budget_reject_stays_rejected_during_overuse():
    # In-flight requests can push spend further past the limit (concurrent overshoot);
    # the endpoint stays rejected and spend keeps climbing.
    policy = _make_endpoint_policy(endpoint_id="ep-1", budget_amount=100.0)
    store = _make_store(policies=[policy])
    config = _make_endpoint_config(endpoint_id="ep-1")

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])

    tracker.record_cost(150.0, endpoint_id="ep-1")
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, config)

    # Another already-in-flight request records more cost.
    tracker.record_cost(50.0, endpoint_id="ep-1")
    assert tracker._get_window_info("bp-ep").cumulative_spend == pytest.approx(200.0)
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, config)


def test_endpoint_budget_overuse_fires_webhook_only_once():
    # ALERT policy: the webhook fires once at the crossing and not again during overuse.
    with patch(_DELIVER_FUNC) as mock_deliver:
        tracker = get_budget_tracker()
        policy = _make_endpoint_policy(
            endpoint_id="ep-1", budget_amount=100.0, budget_action=BudgetAction.ALERT
        )
        tracker.refresh_policies([policy])
        registry_store = MagicMock()

        first = tracker.record_cost(120.0, endpoint_id="ep-1")
        assert len(first) == 1  # newly exceeded
        fire_budget_exceeded_webhooks(first, workspace=None, registry_store=registry_store)

        second = tracker.record_cost(50.0, endpoint_id="ep-1")
        assert second == []  # already exceeded -> no re-fire
        fire_budget_exceeded_webhooks(second, workspace=None, registry_store=registry_store)

        assert tracker._get_window_info("bp-ep").cumulative_spend == pytest.approx(170.0)
        mock_deliver.assert_called_once()


# --- per-user (USER scope) tests ---


@pytest.mark.asyncio
async def test_check_budget_limit_user_scope():
    policy = _make_policy(
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
        target_scope=BudgetTargetScope.USER,
        target_value="alice",
    )
    store = _make_store(policies=[policy])

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(150.0, username="alice")

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG, username="alice")

    # A different user is not rejected by alice's budget.
    await check_budget_limit(store, _NO_TRACE_CONFIG, username="bob")
    # Neither is an unauthenticated request.
    await check_budget_limit(store, _NO_TRACE_CONFIG, username=None)


@pytest.mark.asyncio
async def test_budget_on_complete_user_scope_records_for_matching_username():
    policy = _make_policy(
        budget_amount=100.0, target_scope=BudgetTargetScope.USER, target_value="alice"
    )
    store = _make_store(policies=[policy])

    on_complete = make_budget_on_complete(store, workspace=None, username="alice")
    await maybe_traced_call(_provider_with_cost, _make_endpoint_config(), on_complete)

    window = get_budget_tracker()._get_window_info("bp-test")
    assert window.cumulative_spend == pytest.approx(0.075)


@pytest.mark.asyncio
async def test_budget_on_complete_user_scope_ignores_other_username():
    policy = _make_policy(
        budget_amount=100.0, target_scope=BudgetTargetScope.USER, target_value="alice"
    )
    store = _make_store(policies=[policy])

    on_complete = make_budget_on_complete(store, workspace=None, username="bob")
    await maybe_traced_call(_provider_with_cost, _make_endpoint_config(), on_complete)

    window = get_budget_tracker()._get_window_info("bp-test")
    assert window.cumulative_spend == 0.0


@pytest.mark.asyncio
async def test_budget_on_complete_user_webhook_includes_username():
    with patch(_DELIVER_FUNC) as mock_deliver:
        policy = _make_policy(
            budget_amount=0.05,
            budget_action=BudgetAction.ALERT,
            target_scope=BudgetTargetScope.USER,
            target_value="alice",
        )
        store = _make_store(policies=[policy])

        on_complete = make_budget_on_complete(store, workspace=None, username="alice")
        await maybe_traced_call(_provider_with_cost, _make_endpoint_config(), on_complete)

        mock_deliver.assert_called_once()
        payload = mock_deliver.call_args.kwargs["payload"]
        assert payload["target_scope"] == "USER"
        assert payload["target_value"] == "alice"


def test_calculate_existing_cost_user_scope_passes_username():
    tracker = get_budget_tracker()
    windows = tracker.refresh_policies([
        _make_policy(target_scope=BudgetTargetScope.USER, target_value="alice", budget_amount=100.0)
    ])

    store = MagicMock()
    store.sum_gateway_trace_cost.return_value = 30.0

    existing_spend = calculate_existing_cost_for_windows(store, windows)
    tracker.backfill_spend(existing_spend)

    store.sum_gateway_trace_cost.assert_called_once()
    assert store.sum_gateway_trace_cost.call_args.kwargs["username"] == "alice"
    assert store.sum_gateway_trace_cost.call_args.kwargs["workspace"] is None
    assert tracker._get_window_info("bp-test").cumulative_spend == 30.0


@pytest.mark.asyncio
async def test_check_budget_limit_user_scope_zero_budget_rejects_first_request():
    policy = _make_policy(
        budget_amount=0.0,
        budget_action=BudgetAction.REJECT,
        target_scope=BudgetTargetScope.USER,
        target_value="alice",
    )
    store = _make_store(policies=[policy])

    # A $0 REJECT budget blocks alice with no spend recorded at all.
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG, username="alice")
    # Other users are still allowed.
    await check_budget_limit(store, _NO_TRACE_CONFIG, username="bob")


@pytest.mark.asyncio
async def test_user_budget_overshoots_crossing_request_then_rejects_next():
    # A budget is enforced *before* each request and cost is recorded *after* the
    # response completes (token usage is only known then). So the request that
    # crosses the limit is allowed to finish (overshoot), and the *next* request
    # from the same user is rejected.
    policy = _make_policy(
        budget_amount=0.05,
        budget_action=BudgetAction.REJECT,
        target_scope=BudgetTargetScope.USER,
        target_value="alice",
    )
    store = _make_store(policies=[policy])

    # Request 1: nothing spent yet → pre-request check passes → request completes,
    # recording $0.075 (overshooting the $0.05 limit).
    await check_budget_limit(store, _NO_TRACE_CONFIG, username="alice")
    on_complete = make_budget_on_complete(store, workspace=None, username="alice")
    await maybe_traced_call(_provider_with_cost, _make_endpoint_config(), on_complete)

    tracker = get_budget_tracker()
    assert tracker._get_window_info("bp-test").cumulative_spend == pytest.approx(0.075)

    # Request 2 from alice is now rejected.
    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(store, _NO_TRACE_CONFIG, username="alice")

    # A different user is unaffected by alice's overspend.
    await check_budget_limit(store, _NO_TRACE_CONFIG, username="bob")


_JUDGE_HEADERS = {"X-MLflow-Gateway-Caller": "judge"}


@pytest.mark.asyncio
async def test_check_budget_limit_rejected_request_trace_records_the_request():
    policy = _make_policy(budget_amount=10.0, budget_action=BudgetAction.REJECT)
    store = _make_store(policies=[policy])
    endpoint_config = _make_endpoint_config()

    tracker = get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(20.0)

    with pytest.raises(fastapi.HTTPException, match="Request rejected"):
        await check_budget_limit(
            store,
            endpoint_config,
            username="alice",
            request_headers=_JUDGE_HEADERS,
            metadata={TraceMetadataKey.AUTH_USERNAME: "alice"},
        )

    # Usage by feature and by user count a rejected request like an accepted one.
    metadata = mlflow.get_trace(mlflow.get_last_active_trace_id()).info.request_metadata
    assert metadata[TraceMetadataKey.GATEWAY_CALLER] == "judge"
    assert metadata[TraceMetadataKey.GATEWAY_ENDPOINT_ID] == "ep-test"
    assert metadata[TraceMetadataKey.AUTH_USERNAME] == "alice"


def test_refresh_does_not_seed_a_window_that_rolled_over_during_the_history_query():
    policy = dataclasses.replace(
        _make_policy(budget_amount=100.0),
        duration=BudgetDuration(unit=BudgetDurationUnit.MINUTES, value=1),
    )
    store = _make_store(policies=[policy])
    tracker = get_budget_tracker()

    def read_history(**kwargs):
        # A request lands in the next window while trace history for this one is read.
        next_window = datetime.fromtimestamp(kwargs["end_time_ms"] / 1000, tz=timezone.utc)

        class _Later(datetime):
            @classmethod
            def now(cls, tz=None):
                return next_window + timedelta(seconds=1)

        with patch("mlflow.gateway.budget_tracker.in_memory.datetime", _Later):
            tracker.record_cost(1.0)
        return 50.0

    store.sum_gateway_trace_cost.side_effect = read_history

    maybe_refresh_budget_policies(store)

    # The $50 belongs to the window that just ended, not the one the request rolled to.
    assert tracker._get_window_info("bp-test").cumulative_spend == 1.0


def test_budget_fallback_forwards_model_region():
    usage = {"input_tokens": 1000}
    info = _ModelSpanInfo(
        name="provider/vertex_ai/gemini-test",
        attributes={
            SpanAttributeKey.MODEL: "gemini-test",
            SpanAttributeKey.MODEL_PROVIDER: "vertex_ai",
            SpanAttributeKey.MODEL_REGION: "eu",
            SpanAttributeKey.CHAT_USAGE: usage,
        },
    )
    with (
        patch(
            "mlflow.gateway.budget._get_model_span_info", return_value=[info]
        ) as get_model_span_info,
        patch(
            "mlflow.gateway.budget.calculate_cost_by_model_and_token_usage",
            return_value={CostKey.TOTAL_COST: 1.1},
        ) as calculate_cost,
    ):
        assert _compute_cost_from_child_spans("trace-id") == 1.1
    get_model_span_info.assert_called_once_with("trace-id")
    calculate_cost.assert_called_once_with("gemini-test", usage, "vertex_ai", model_region="eu")


@pytest.mark.parametrize(("model", "expected"), [("gpt-4o", 0.0075), ("no-such-model-xyz", 0.0)])
def test_budget_fallback_handles_malformed_provider_and_region(model, expected, monkeypatch):
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", "")
    info = _ModelSpanInfo(
        name="provider/model",
        attributes={
            SpanAttributeKey.MODEL: model,
            SpanAttributeKey.MODEL_PROVIDER: 123,
            SpanAttributeKey.MODEL_REGION: 123,
            SpanAttributeKey.CHAT_USAGE: {"input_tokens": 1000, "output_tokens": 500},
        },
    )
    with patch("mlflow.gateway.budget._get_model_span_info", return_value=[info]):
        assert _compute_cost_from_child_spans("trace-id") == pytest.approx(expected)
