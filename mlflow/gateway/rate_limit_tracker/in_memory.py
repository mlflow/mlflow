"""In-memory fixed-window rate limit tracker implementation."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field

from mlflow.entities.gateway_endpoint import (
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.gateway.rate_limit_tracker import (
    RateLimitDecision,
    RateLimitTracker,
    compute_retry_after_seconds,
    compute_window_index,
)

_DEFAULT_CLEANUP_THRESHOLD = 10_000

_CounterKey = tuple[str, RateLimitKey, str, RateLimitRenewalPeriod]


@dataclass
class InMemoryRateLimitTracker(RateLimitTracker):
    """Thread-safe in-memory fixed-window rate limit tracker.

    Counters are stored per process and keyed by endpoint ID, scope, caller identity
    (for ``USER_DEFAULT``), and renewal period.
    """

    _cleanup_threshold: int = _DEFAULT_CLEANUP_THRESHOLD
    _counters: dict[_CounterKey, tuple[int, int]] = field(default_factory=dict)
    _rejections: dict[tuple[str, RateLimitKey], int] = field(
        default_factory=lambda: defaultdict(int)
    )
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _last_sweep_minute: int = -1

    def _counter_key(self, endpoint_id: str, caller: str, limit: GatewayRateLimit) -> _CounterKey:
        caller_part = caller if limit.key == RateLimitKey.USER_DEFAULT else "-"
        return (endpoint_id, limit.key, caller_part, limit.renewal_period)

    def _maybe_sweep_stale(self, now: float) -> None:
        current_minute = compute_window_index(RateLimitRenewalPeriod.MINUTE, now)
        if (
            len(self._counters) < self._cleanup_threshold
            or current_minute == self._last_sweep_minute
        ):
            return
        current_windows = {
            RateLimitRenewalPeriod.MINUTE: current_minute,
            RateLimitRenewalPeriod.HOUR: compute_window_index(RateLimitRenewalPeriod.HOUR, now),
        }
        stale_keys = [
            key
            for key, (window_index, _) in self._counters.items()
            if window_index < current_windows[key[3]]
        ]
        for key in stale_keys:
            del self._counters[key]
        self._last_sweep_minute = current_minute

    def try_acquire(
        self,
        endpoint_id: str,
        caller: str,
        limits: list[GatewayRateLimit],
        now: float | None = None,
    ) -> RateLimitDecision:
        if not limits:
            return RateLimitDecision(allowed=True)

        ts = time.time() if now is None else now
        checks = [
            (
                self._counter_key(endpoint_id, caller, limit),
                limit,
                compute_window_index(limit.renewal_period, ts),
                compute_retry_after_seconds(limit.renewal_period, ts),
            )
            for limit in limits
        ]

        with self._lock:
            self._maybe_sweep_stale(ts)

            violated: GatewayRateLimit | None = None
            longest_retry_after = -1

            for counter_key, limit, window_index, retry_after in checks:
                entry = self._counters.get(counter_key)
                current_count = entry[1] if (entry is not None and entry[0] == window_index) else 0
                if current_count >= limit.requests and retry_after > longest_retry_after:
                    violated = limit
                    longest_retry_after = retry_after

            if violated is not None:
                self._rejections[(endpoint_id, violated.key)] += 1
                return RateLimitDecision(
                    allowed=False,
                    violated=violated,
                    retry_after_seconds=longest_retry_after,
                )

            for counter_key, _, window_index, _ in checks:
                entry = self._counters.get(counter_key)
                current_count = entry[1] if (entry is not None and entry[0] == window_index) else 0
                self._counters[counter_key] = (window_index, current_count + 1)

        return RateLimitDecision(allowed=True)

    def get_rejection_count(self, endpoint_id: str, key: RateLimitKey) -> int:
        with self._lock:
            return self._rejections.get((endpoint_id, key), 0)

    def get_all_rejection_counts(self) -> dict[tuple[str, RateLimitKey], int]:
        with self._lock:
            return dict(self._rejections)
