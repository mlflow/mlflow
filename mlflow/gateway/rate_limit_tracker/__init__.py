"""Rate limit tracker interface and helpers for AI Gateway request rate limiting."""

from __future__ import annotations

import math
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass

from mlflow.entities.gateway_endpoint import (
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.environment_variables import (
    MLFLOW_GATEWAY_BUDGET_REDIS_URL,
    MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL,
)

PERIOD_SECONDS: dict[RateLimitRenewalPeriod, int] = {
    RateLimitRenewalPeriod.MINUTE: 60,
    RateLimitRenewalPeriod.HOUR: 3600,
}

_rate_limit_tracker: RateLimitTracker | None = None
_tracker_lock = threading.Lock()


def compute_window_index(period: RateLimitRenewalPeriod, now: float) -> int:
    """Compute the epoch-aligned fixed window index for the given period and Unix timestamp."""
    period_seconds = PERIOD_SECONDS[period]
    return int(now) // period_seconds


def compute_retry_after_seconds(period: RateLimitRenewalPeriod, now: float) -> int:
    """Compute whole seconds until the current fixed window ends, rounded up to at least 1."""
    period_seconds = PERIOD_SECONDS[period]
    window_end = (int(now) // period_seconds + 1) * period_seconds
    return max(1, math.ceil(window_end - now))


@dataclass(frozen=True)
class RateLimitDecision:
    """Outcome of a rate limit admission check."""

    allowed: bool
    violated: GatewayRateLimit | None = None
    retry_after_seconds: int | None = None


class RateLimitTrackerUnavailable(Exception):
    """The tracker could not determine whether a request is within rate limits."""


class RateLimitTracker(ABC):
    """Abstract base class for AI Gateway request rate limit trackers."""

    @abstractmethod
    def try_acquire(
        self,
        endpoint_id: str,
        caller: str,
        limits: list[GatewayRateLimit],
        now: float | None = None,
    ) -> RateLimitDecision:
        """Atomically check all limits and record one request if every limit has capacity."""

    def get_rejection_count(self, endpoint_id: str, key: RateLimitKey) -> int:
        return 0

    def get_all_rejection_counts(self) -> dict[tuple[str, RateLimitKey], int]:
        return {}


def get_rate_limit_redis_url() -> str | None:
    """Resolve the Redis URL for rate limiting, falling back to the budget Redis URL."""
    return MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL.get() or MLFLOW_GATEWAY_BUDGET_REDIS_URL.get()


def get_rate_limit_tracker() -> RateLimitTracker:
    """Get or create the process-wide RateLimitTracker singleton."""
    global _rate_limit_tracker
    if _rate_limit_tracker is None:
        with _tracker_lock:
            if _rate_limit_tracker is None:
                if redis_url := get_rate_limit_redis_url():
                    from mlflow.gateway.rate_limit_tracker.redis import RedisRateLimitTracker

                    _rate_limit_tracker = RedisRateLimitTracker(_redis_url=redis_url)
                else:
                    from mlflow.gateway.rate_limit_tracker.in_memory import InMemoryRateLimitTracker

                    _rate_limit_tracker = InMemoryRateLimitTracker()
    return _rate_limit_tracker


def reset_rate_limit_tracker() -> None:
    """Reset the singleton tracker (for tests)."""
    global _rate_limit_tracker
    with _tracker_lock:
        _rate_limit_tracker = None
