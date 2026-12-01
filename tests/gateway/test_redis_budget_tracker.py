from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
    GatewayBudgetPolicy,
)
from mlflow.gateway.budget_tracker import BudgetTracker

fakeredis = pytest.importorskip("fakeredis")


def _make_policy(
    budget_policy_id="bp-test",
    budget_amount=100.0,
    duration=None,
    target_scope=BudgetTargetScope.GLOBAL,
    budget_action=BudgetAction.ALERT,
    workspace=None,
    target_value=None,
):
    return GatewayBudgetPolicy(
        budget_policy_id=budget_policy_id,
        budget_unit=BudgetUnit.USD,
        budget_amount=budget_amount,
        duration=duration or BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=target_scope,
        budget_action=budget_action,
        created_at=0,
        last_updated_at=0,
        workspace=workspace,
        target_value=target_value,
    )


def _make_tracker():
    from mlflow.gateway.budget_tracker.redis import RedisBudgetTracker

    client = fakeredis.FakeRedis(decode_responses=True)
    return RedisBudgetTracker(_client=client)


def _make_shared_trackers():
    """Two trackers on one Redis, standing in for two gateway processes."""
    from mlflow.gateway.budget_tracker.redis import RedisBudgetTracker

    server = fakeredis.FakeServer()
    return (
        RedisBudgetTracker(_client=fakeredis.FakeRedis(server=server, decode_responses=True)),
        RedisBudgetTracker(_client=fakeredis.FakeRedis(server=server, decode_responses=True)),
    )


def test_redis_tracker_is_budget_tracker():
    tracker = _make_tracker()
    assert isinstance(tracker, BudgetTracker)


def test_record_cost_below_limit():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    newly_exceeded = tracker.record_cost(50.0)
    assert newly_exceeded == []

    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 50.0
    assert window.exceeded is False


def test_record_cost_exceeds_threshold():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    newly_exceeded = tracker.record_cost(150.0)
    assert len(newly_exceeded) == 1
    assert newly_exceeded[0].policy.budget_policy_id == "bp-test"

    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 150.0
    assert window.exceeded is True


def test_record_cost_exceeds_only_once():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    exceeded1 = tracker.record_cost(150.0)
    assert len(exceeded1) == 1

    exceeded2 = tracker.record_cost(50.0)
    assert exceeded2 == []

    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 200.0


def test_record_cost_incremental_exceeding():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    assert tracker.record_cost(60.0) == []
    exceeded = tracker.record_cost(50.0)
    assert len(exceeded) == 1
    assert tracker._get_window_info("bp-test").cumulative_spend == 110.0


def test_should_reject_request_reject():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)])

    tracker.record_cost(150.0)
    exceeded, window = tracker.should_reject_request()
    assert exceeded is True
    assert window.policy.budget_policy_id == "bp-test"


def test_should_reject_request_alert_only():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0, budget_action=BudgetAction.ALERT)])

    tracker.record_cost(150.0)
    exceeded, window = tracker.should_reject_request()
    assert exceeded is False
    assert window is None


def test_should_reject_request_not_yet():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)])

    tracker.record_cost(50.0)
    exceeded, window = tracker.should_reject_request()
    assert exceeded is False
    assert window is None


def test_refresh_policies_removes_deleted_policy():
    tracker = _make_tracker()
    policy1 = _make_policy(budget_policy_id="bp-1", budget_amount=100.0)
    policy2 = _make_policy(budget_policy_id="bp-2", budget_amount=200.0)
    tracker.refresh_policies([policy1, policy2])
    tracker.record_cost(50.0)

    tracker.refresh_policies([policy1])
    assert tracker._get_window_info("bp-1") is not None
    assert tracker._get_window_info("bp-2") is None


def test_multiple_policies_independent():
    tracker = _make_tracker()
    policy_alert = _make_policy(
        budget_policy_id="bp-alert",
        budget_amount=50.0,
        budget_action=BudgetAction.ALERT,
    )
    policy_reject = _make_policy(
        budget_policy_id="bp-reject",
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
    )
    tracker.refresh_policies([policy_alert, policy_reject])

    exceeded = tracker.record_cost(75.0)
    assert len(exceeded) == 1
    assert exceeded[0].policy.budget_policy_id == "bp-alert"

    exceeded, _ = tracker.should_reject_request()
    assert exceeded is False

    tracker.record_cost(30.0)
    exceeded, window = tracker.should_reject_request()
    assert exceeded is True
    assert window.policy.budget_policy_id == "bp-reject"


def test_workspace_scoped_cost_recording():
    tracker = _make_tracker()
    policy = _make_policy(
        target_scope=BudgetTargetScope.WORKSPACE,
        workspace="ws1",
        budget_amount=100.0,
    )
    tracker.refresh_policies([policy])

    tracker.record_cost(200.0, workspace="ws2")
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 0.0

    tracker.record_cost(50.0, workspace="ws1")
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 50.0


def test_backfill_spend_sets_cumulative():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    tracker.backfill_spend({"bp-test": 42.5})
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 42.5
    assert window.exceeded is False


def test_backfill_spend_sets_exceeded_when_exceeds():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    tracker.backfill_spend({"bp-test": 150.0})
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 150.0
    assert window.exceeded is True


def test_backfill_spend_sets_exceeded_at_exact_limit():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    tracker.backfill_spend({"bp-test": 100.0})
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 100.0
    assert window.exceeded is True


def test_backfill_spend_nonexistent_is_noop():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy()])
    assert tracker.backfill_spend({"nonexistent-policy": 50.0}) == []


def test_backfill_spend_returns_the_window_it_carried_over_the_limit():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    newly_exceeded = tracker.backfill_spend({"bp-test": 150.0})
    assert [w.policy.budget_policy_id for w in newly_exceeded] == ["bp-test"]
    assert newly_exceeded[0].cumulative_spend == 150.0
    assert newly_exceeded[0].exceeded is True


def test_backfill_spend_returns_nothing_below_the_limit():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    assert tracker.backfill_spend({"bp-test": 42.5}) == []


def test_backfill_spend_reports_a_crossing_only_once():
    # The alert is edge-triggered, so a window already over its limit stays quiet.
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    assert len(tracker.backfill_spend({"bp-test": 150.0})) == 1
    assert tracker.backfill_spend({"bp-test": 175.0}) == []


def test_backfill_spend_stays_quiet_when_record_cost_already_reported():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])
    assert len(tracker.record_cost(120.0)) == 1

    assert tracker.backfill_spend({"bp-test": 150.0}) == []


def test_backfill_spend_uses_max_to_protect_in_process_spend():
    # The window hash is the shared counter record_cost bumps, and the trace history the
    # seed comes from lags behind it. Seeding the lower value would regress the counter.
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])
    assert len(tracker.record_cost(120.0)) == 1

    assert tracker.backfill_spend({"bp-test": 50.0}) == []  # DB is behind
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 120.0
    assert window.exceeded is True

    # A regressed counter would re-cross the limit here and alert a second time.
    assert tracker.record_cost(60.0) == []


def test_backfill_spend_keeps_a_reject_policy_rejecting():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0, budget_action=BudgetAction.REJECT)])
    tracker.record_cost(120.0)
    assert tracker.should_reject_request()[0] is True

    tracker.backfill_spend({"bp-test": 50.0})  # DB is behind
    assert tracker.should_reject_request()[0] is True


def test_refresh_policies_returns_new_windows():
    tracker = _make_tracker()
    policy1 = _make_policy(budget_policy_id="bp-1")
    policy2 = _make_policy(budget_policy_id="bp-2")

    new_windows = tracker.refresh_policies([policy1, policy2])
    assert len(new_windows) == 2
    ids = {w.policy.budget_policy_id for w in new_windows}
    assert ids == {"bp-1", "bp-2"}


def test_refresh_policies_is_idempotent_for_existing_policies():
    tracker = _make_tracker()
    policy = _make_policy(budget_policy_id="bp-1", budget_amount=100.0)

    first_windows = tracker.refresh_policies([policy])
    assert len(first_windows) == 1

    tracker.backfill_spend({"bp-1": 42.5})
    window_before = tracker._get_window_info("bp-1")
    assert window_before.cumulative_spend == 42.5

    # Second call with the same policy should not create a new window
    second_windows = tracker.refresh_policies([policy])
    assert len(second_windows) == 0

    # Existing window state should be preserved
    window_after = tracker._get_window_info("bp-1")
    assert window_after.cumulative_spend == window_before.cumulative_spend
    assert window_after.exceeded == window_before.exceeded


def test_get_all_windows():
    tracker = _make_tracker()
    policy1 = _make_policy(budget_policy_id="bp-1", budget_amount=100.0)
    policy2 = _make_policy(budget_policy_id="bp-2", budget_amount=200.0)
    tracker.refresh_policies([policy1, policy2])

    tracker.record_cost(75.0)

    windows = tracker.get_all_windows()
    assert len(windows) == 2
    by_id = {w.policy.budget_policy_id: w for w in windows}
    assert by_id["bp-1"].cumulative_spend == 75.0
    assert by_id["bp-1"].exceeded is False
    assert by_id["bp-2"].cumulative_spend == 75.0
    assert by_id["bp-2"].exceeded is False


def test_get_all_windows_reports_the_current_window_after_the_stored_one_ends():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(
            budget_amount=10.0,
            duration=BudgetDuration(unit=BudgetDurationUnit.MINUTES, value=15),
        )
    ])
    tracker.record_cost(12.0)
    [ended] = tracker.get_all_windows()
    assert ended.cumulative_spend == 12.0
    assert ended.exceeded is True

    # No cost and no refresh after the window ended, so Redis still stores the ended one.
    with patch("mlflow.gateway.budget_tracker.redis.datetime") as mock_dt:
        mock_dt.now.return_value = ended.window_end + timedelta(minutes=20)
        mock_dt.fromisoformat = datetime.fromisoformat
        [current] = tracker.get_all_windows()

    assert current.window_start == ended.window_end + timedelta(minutes=15)
    assert current.window_end == current.window_start + timedelta(minutes=15)
    assert current.cumulative_spend == 0.0
    assert current.exceeded is False


def test_get_all_windows_reports_the_current_window_after_the_stored_one_expires():
    from mlflow.gateway.budget_tracker.redis import _window_key

    tracker = _make_tracker()
    # A fixed clock, so a minute boundary can't roll the one-minute window between the steps.
    with patch("mlflow.gateway.budget_tracker.redis.datetime") as mock_dt:
        mock_dt.now.return_value = datetime(2026, 3, 1, 8, 0, 30, tzinfo=timezone.utc)
        mock_dt.fromisoformat = datetime.fromisoformat
        tracker.refresh_policies([
            _make_policy(
                budget_policy_id="bp-1m",
                budget_amount=10.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.MINUTES, value=1),
            )
        ])
        tracker.record_cost(12.0)
        [stored] = tracker.get_all_windows()
        assert stored.cumulative_spend == 12.0
        # Redis drops the window hash an hour after the window ends, while the policy stays
        # registered until the next refresh.
        tracker._client.delete(_window_key("bp-1m"))

        now = stored.window_end + timedelta(hours=2)
        mock_dt.now.return_value = now
        [current] = tracker.get_all_windows()

    assert current.policy.budget_policy_id == "bp-1m"
    assert current.window_start <= now < current.window_end
    assert current.window_end == current.window_start + timedelta(minutes=1)
    assert current.cumulative_spend == 0.0
    assert current.exceeded is False


def test_get_all_windows_omits_removed_policies():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(budget_policy_id="bp-1"),
        _make_policy(budget_policy_id="bp-2"),
    ])
    tracker.record_cost(5.0)

    tracker.refresh_policies([_make_policy(budget_policy_id="bp-1")])

    [window] = tracker.get_all_windows()
    assert window.policy.budget_policy_id == "bp-1"
    assert window.cumulative_spend == 5.0


def test_should_reject_request_workspace_filtering():
    tracker = _make_tracker()
    policy = _make_policy(
        target_scope=BudgetTargetScope.WORKSPACE,
        workspace="ws1",
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
    )
    tracker.refresh_policies([policy])

    tracker.record_cost(150.0, workspace="ws1")

    exceeded, window = tracker.should_reject_request(workspace="ws2")
    assert exceeded is False
    assert window is None

    exceeded, window = tracker.should_reject_request(workspace="ws1")
    assert exceeded is True
    assert window.policy.budget_policy_id == "bp-test"


def test_endpoint_scoped_cost_recording():
    tracker = _make_tracker()
    policy = _make_policy(
        budget_policy_id="bp-ep",
        target_scope=BudgetTargetScope.ENDPOINT,
        target_value="ep-1",
        budget_amount=100.0,
    )
    tracker.refresh_policies([policy])

    tracker.record_cost(200.0, endpoint_id="ep-2")
    assert tracker._get_window_info("bp-ep").cumulative_spend == 0.0

    tracker.record_cost(50.0, endpoint_id="ep-1")
    assert tracker._get_window_info("bp-ep").cumulative_spend == 50.0


def test_should_reject_request_endpoint_filtering():
    tracker = _make_tracker()
    policy = _make_policy(
        budget_policy_id="bp-ep",
        target_scope=BudgetTargetScope.ENDPOINT,
        target_value="ep-1",
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
    )
    tracker.refresh_policies([policy])

    tracker.record_cost(150.0, endpoint_id="ep-1")

    exceeded, window = tracker.should_reject_request(endpoint_id="ep-2")
    assert exceeded is False
    assert window is None

    exceeded, window = tracker.should_reject_request(endpoint_id="ep-1")
    assert exceeded is True
    assert window.policy.budget_policy_id == "bp-ep"


def test_endpoint_scoped_policy_reloaded_from_redis():
    # Drop the in-process policy cache to force deserialization from Redis and
    # confirm endpoint_id survives the round trip.
    tracker = _make_tracker()
    policy = _make_policy(
        budget_policy_id="bp-ep",
        target_scope=BudgetTargetScope.ENDPOINT,
        target_value="ep-1",
        budget_amount=100.0,
        budget_action=BudgetAction.REJECT,
    )
    tracker.refresh_policies([policy])
    tracker.record_cost(150.0, endpoint_id="ep-1")

    tracker._policy_cache.clear()

    exceeded, window = tracker.should_reject_request(endpoint_id="ep-1")
    assert exceeded is True
    assert window.policy.target_value == "ep-1"

    exceeded_other, _ = tracker.should_reject_request(endpoint_id="ep-2")
    assert exceeded_other is False


def test_record_cost_at_exact_budget_boundary():
    tracker = _make_tracker()
    tracker.refresh_policies([_make_policy(budget_amount=100.0)])

    exceeded = tracker.record_cost(100.0)
    assert len(exceeded) == 1
    assert exceeded[0].policy.budget_policy_id == "bp-test"

    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 100.0
    assert window.exceeded is True


def test_window_rollover_resets_spend():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(
            budget_amount=100.0, duration=BudgetDuration(unit=BudgetDurationUnit.MINUTES, value=1)
        )
    ])

    tracker.record_cost(150.0)
    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 150.0
    assert window.exceeded is True

    # Simulate time advancing past the window boundary
    future = datetime.now(timezone.utc) + timedelta(minutes=2)
    with patch(
        "mlflow.gateway.budget_tracker.redis.datetime",
    ) as mock_dt:
        mock_dt.now.return_value = future
        mock_dt.fromisoformat = datetime.fromisoformat

        tracker.record_cost(10.0)

    window = tracker._get_window_info("bp-test")
    assert window.cumulative_spend == 10.0
    assert window.exceeded is False


def test_should_reject_request_ignores_window_from_another_policy_version():
    # A budget edit reaches one process before the other. The process still on the old
    # 1 MONTHS / $500 version rewrites the shared window to monthly bounds, so the
    # process already on 1 DAYS / $100 must not measure them against its daily limit.
    stale_proc, fresh_proc = _make_shared_trackers()
    monthly = _make_policy(
        budget_policy_id="bp-edited",
        budget_amount=500.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.MONTHS, value=1),
    )
    daily = _make_policy(
        budget_policy_id="bp-edited",
        budget_amount=100.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        budget_action=BudgetAction.REJECT,
    )

    fresh_proc.refresh_policies([daily])
    stale_proc.refresh_policies([monthly])
    stale_proc.record_cost(150.0)

    exceeded, window = fresh_proc.should_reject_request()
    assert exceeded is False
    assert window is None


def test_should_reject_request_uses_window_once_the_durations_agree():
    stale_proc, fresh_proc = _make_shared_trackers()
    daily = _make_policy(
        budget_policy_id="bp-edited",
        budget_amount=100.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        budget_action=BudgetAction.REJECT,
    )

    fresh_proc.refresh_policies([daily])
    stale_proc.refresh_policies([daily])
    stale_proc.record_cost(150.0)

    exceeded, window = fresh_proc.should_reject_request()
    assert exceeded is True
    assert window.cumulative_spend == 150.0


def test_window_rolls_when_duration_changes_without_changing_window_start():
    # On the first of a month, MONTHS and DAYS windows begin at the same instant, so
    # the stored window_start on its own cannot tell the two budget periods apart.
    tracker = _make_tracker()
    first_of_month = datetime(2026, 9, 1, 12, 0, tzinfo=timezone.utc)

    with patch("mlflow.gateway.budget_tracker.redis.datetime") as mock_dt:
        mock_dt.now.return_value = first_of_month
        mock_dt.fromisoformat = datetime.fromisoformat

        tracker.refresh_policies([
            _make_policy(
                budget_amount=500.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.MONTHS, value=1),
            )
        ])
        tracker.record_cost(150.0)

        rolled = tracker.refresh_policies([
            _make_policy(
                budget_amount=100.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
            )
        ])

    assert len(rolled) == 1
    window = tracker._get_window_info("bp-test")
    assert window.window_start == datetime(2026, 9, 1, tzinfo=timezone.utc)
    assert window.window_end == datetime(2026, 9, 2, tzinfo=timezone.utc)
    assert window.cumulative_spend == 0.0


def test_window_written_without_a_duration_rolls_once():
    # Windows stored before the duration was recorded alongside the bounds are rolled
    # once, after which the caller reseeds them from trace history.
    from mlflow.gateway.budget_tracker.redis import _window_key

    tracker = _make_tracker()
    policy = _make_policy(budget_amount=100.0)
    tracker.refresh_policies([policy])
    tracker.record_cost(50.0)

    tracker._client.hdel(_window_key("bp-test"), "duration_unit", "duration_value")

    rolled = tracker.refresh_policies([policy])
    assert len(rolled) == 1
    assert tracker._get_window_info("bp-test").cumulative_spend == 0.0


def test_get_budget_tracker_returns_redis_when_configured():
    from mlflow.gateway.budget_tracker.redis import RedisBudgetTracker

    with (
        patch(
            "mlflow.gateway.budget_tracker.MLFLOW_GATEWAY_BUDGET_REDIS_URL.get",
            return_value="redis://localhost:6379/0",
        ),
        patch(
            "mlflow.gateway.budget_tracker.redis.RedisBudgetTracker.__post_init__",
        ) as mock_init,
        patch(
            "mlflow.gateway.budget_tracker._budget_tracker",
            new=None,
        ),
    ):
        from mlflow.gateway.budget_tracker import get_budget_tracker

        tracker = get_budget_tracker()
        assert isinstance(tracker, RedisBudgetTracker)
        mock_init.assert_called_once()

        # Reset the singleton
        import mlflow.gateway.budget_tracker

        mlflow.gateway.budget_tracker._budget_tracker = None


# --- USER-scope tests ---


def test_serialize_roundtrip_preserves_target_value():
    from mlflow.gateway.budget_tracker.redis import _deserialize_policy, _serialize_policy

    policy = _make_policy(target_scope=BudgetTargetScope.USER, target_value="alice")
    restored = _deserialize_policy(_serialize_policy(policy))
    assert restored.target_scope == BudgetTargetScope.USER
    assert restored.target_value == "alice"


def test_user_scoped_cost_recording_matches_username():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(target_scope=BudgetTargetScope.USER, target_value="alice", budget_amount=100.0)
    ])

    tracker.record_cost(200.0, username="bob")
    assert tracker._get_window_info("bp-test").cumulative_spend == 0.0

    tracker.record_cost(50.0, username="alice")
    assert tracker._get_window_info("bp-test").cumulative_spend == 50.0


def test_user_scoped_should_reject_only_for_matching_username():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(
            target_scope=BudgetTargetScope.USER,
            target_value="alice",
            budget_amount=100.0,
            budget_action=BudgetAction.REJECT,
        )
    ])
    tracker.record_cost(150.0, username="alice")

    exceeded, window = tracker.should_reject_request(username="alice")
    assert exceeded is True
    assert window.policy.budget_policy_id == "bp-test"

    exceeded, window = tracker.should_reject_request(username="bob")
    assert exceeded is False
    assert window is None


def test_multiple_user_policies_are_independent():
    tracker = _make_tracker()
    tracker.refresh_policies([
        _make_policy(
            budget_policy_id="bp-alice",
            target_scope=BudgetTargetScope.USER,
            target_value="alice",
            budget_amount=100.0,
        ),
        _make_policy(
            budget_policy_id="bp-bob",
            target_scope=BudgetTargetScope.USER,
            target_value="bob",
            budget_amount=100.0,
        ),
    ])

    exceeded = tracker.record_cost(150.0, username="alice")
    assert {w.policy.budget_policy_id for w in exceeded} == {"bp-alice"}
    assert tracker._get_window_info("bp-alice").cumulative_spend == 150.0
    assert tracker._get_window_info("bp-bob").cumulative_spend == 0.0
