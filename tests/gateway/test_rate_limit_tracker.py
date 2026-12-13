from concurrent.futures import ThreadPoolExecutor

import pytest

from mlflow.entities.gateway_endpoint import (
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.gateway.rate_limit_tracker import (
    compute_retry_after_seconds,
    compute_window_index,
    get_rate_limit_tracker,
    reset_rate_limit_tracker,
)
from mlflow.gateway.rate_limit_tracker.in_memory import InMemoryRateLimitTracker


@pytest.mark.parametrize(
    ("period", "now", "expected_index", "expected_retry"),
    [
        (RateLimitRenewalPeriod.MINUTE, 120.0, 2, 60),
        (RateLimitRenewalPeriod.MINUTE, 156.2, 2, 24),
        (RateLimitRenewalPeriod.MINUTE, 179.9, 2, 1),
        (RateLimitRenewalPeriod.HOUR, 3600.0, 1, 3600),
        (RateLimitRenewalPeriod.HOUR, 7199.1, 1, 1),
    ],
)
def test_window_helpers(period, now, expected_index, expected_retry):
    assert compute_window_index(period, now) == expected_index
    assert compute_retry_after_seconds(period, now) == expected_retry


def test_empty_limits_always_allowed():
    tracker = InMemoryRateLimitTracker()
    decision = tracker.try_acquire("ep-1", "user:alice", [], now=1000.0)
    assert decision.allowed is True
    assert decision.violated is None
    assert decision.retry_after_seconds is None


def test_service_limit_shared_across_callers():
    tracker = InMemoryRateLimitTracker()
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 2)

    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=120.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:bob", [limit], now=125.0).allowed is True

    rejected = tracker.try_acquire("ep-1", "user:charlie", [limit], now=130.5)
    assert rejected.allowed is False
    assert rejected.violated == limit
    assert rejected.retry_after_seconds == 50
    assert tracker.get_rejection_count("ep-1", RateLimitKey.SERVICE) == 1


def test_user_default_limit_isolated_per_caller():
    tracker = InMemoryRateLimitTracker()
    limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 2)

    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=120.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=121.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=122.0).allowed is False

    # Independent counter for Bob
    assert tracker.try_acquire("ep-1", "user:bob", [limit], now=123.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:bob", [limit], now=124.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:bob", [limit], now=125.0).allowed is False
    assert tracker.get_rejection_count("ep-1", RateLimitKey.USER_DEFAULT) == 2


def test_combined_limits_are_atomic_and_rejections_do_not_consume_quota():
    tracker = InMemoryRateLimitTracker()
    service_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 5)
    user_limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 3)
    limits = [service_limit, user_limit]

    # Alice uses 3 of 3 user slots and 3 of 5 service slots
    for i in range(3):
        assert tracker.try_acquire("ep-1", "user:alice", limits, now=120.0 + i).allowed is True

    # Alice's 4th request is rejected by USER_DEFAULT and must NOT consume SERVICE quota
    for i in range(5):
        decision = tracker.try_acquire("ep-1", "user:alice", limits, now=125.0 + i)
        assert decision.allowed is False
        assert decision.violated == user_limit

    # Bob should still be able to consume the remaining 2 SERVICE slots
    assert tracker.try_acquire("ep-1", "user:bob", limits, now=131.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:bob", limits, now=132.0).allowed is True

    # Now SERVICE is exhausted: Bob and Charlie are rejected by SERVICE
    bob_rej = tracker.try_acquire("ep-1", "user:bob", limits, now=133.0)
    assert bob_rej.allowed is False
    assert bob_rej.violated == service_limit

    charlie_rej = tracker.try_acquire("ep-1", "user:charlie", limits, now=134.0)
    assert charlie_rej.allowed is False
    assert charlie_rej.violated == service_limit

    # If the SERVICE limit is raised inside the same window, Charlie's USER_DEFAULT counter
    # must still be at 0 because his rejected call did not increment it.
    raised_limits = [
        GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 10),
        user_limit,
    ]
    for i in range(3):
        assert tracker.try_acquire("ep-1", "user:charlie", raised_limits, now=135.0 + i).allowed
    assert tracker.try_acquire("ep-1", "user:charlie", raised_limits, now=138.0).allowed is False


def test_window_rollover_resets_minute_while_keeping_hour():
    tracker = InMemoryRateLimitTracker()
    minute_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 2)
    hour_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.HOUR, 3)
    limits = [minute_limit, hour_limit]

    # Window minute 0 (t=10..11)
    assert tracker.try_acquire("ep-1", "user:alice", limits, now=10.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:alice", limits, now=11.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:alice", limits, now=12.0).allowed is False

    # Next minute (t=60): minute counter resets, hour counter still has 2/3 used
    assert tracker.try_acquire("ep-1", "user:alice", limits, now=60.0).allowed is True
    hour_rej = tracker.try_acquire("ep-1", "user:alice", limits, now=61.0)
    assert hour_rej.allowed is False
    assert hour_rej.violated == hour_limit
    assert hour_rej.retry_after_seconds == 3539

    # Next hour (t=3600): both reset
    assert tracker.try_acquire("ep-1", "user:alice", limits, now=3600.0).allowed is True


def test_multiple_violated_limits_reports_longest_retry_after():
    tracker = InMemoryRateLimitTracker()
    minute_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)
    hour_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.HOUR, 1)

    assert tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=10.0).allowed
    decision = tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=15.0)

    assert decision.allowed is False
    assert decision.violated == hour_limit
    assert decision.retry_after_seconds == 3585


def test_zero_request_limit_rejects_all_requests():
    tracker = InMemoryRateLimitTracker()
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 0)

    decision = tracker.try_acquire("ep-1", "user:alice", [limit], now=120.5)
    assert decision.allowed is False
    assert decision.violated == limit
    assert decision.retry_after_seconds == 60
    assert tracker.get_rejection_count("ep-1", RateLimitKey.SERVICE) == 1


def test_different_endpoint_ids_are_independent():
    tracker = InMemoryRateLimitTracker()
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)

    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=120.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:alice", [limit], now=121.0).allowed is False
    assert tracker.try_acquire("ep-2", "user:alice", [limit], now=121.0).allowed is True


def test_concurrent_requests_never_overshoot():
    tracker = InMemoryRateLimitTracker()
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 25)

    def attempt(i: int) -> bool:
        return tracker.try_acquire("ep-conc", f"user:u{i}", [limit], now=120.0).allowed

    with ThreadPoolExecutor(max_workers=16, thread_name_prefix="rate-limit-test") as pool:
        results = list(pool.map(attempt, range(100)))

    assert sum(results) == 25
    assert tracker.get_rejection_count("ep-conc", RateLimitKey.SERVICE) == 75


def test_stale_counters_swept_after_threshold():
    tracker = InMemoryRateLimitTracker(_cleanup_threshold=4)
    limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 5)

    for i in range(5):
        assert tracker.try_acquire("ep-1", f"ip:10.0.0.{i}", [limit], now=60.0).allowed is True
    assert len(tracker._counters) == 5

    # Next minute triggers sweep of the 5 stale entries before recording the new caller
    assert tracker.try_acquire("ep-1", "ip:10.0.0.99", [limit], now=120.0).allowed is True
    assert len(tracker._counters) == 1


def test_singleton_tracker_lifecycle():
    reset_rate_limit_tracker()
    t1 = get_rate_limit_tracker()
    t2 = get_rate_limit_tracker()
    assert t1 is t2
    assert isinstance(t1, InMemoryRateLimitTracker)
    reset_rate_limit_tracker()
