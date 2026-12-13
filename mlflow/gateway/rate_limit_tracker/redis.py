"""Redis-backed distributed fixed-window rate limit tracker implementation."""

from __future__ import annotations

import hashlib
import math
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import redis

from mlflow.entities.gateway_endpoint import GatewayRateLimit, RateLimitKey
from mlflow.environment_variables import MLFLOW_GATEWAY_RATE_LIMIT_REDIS_TIMEOUT_SECONDS
from mlflow.exceptions import MlflowException
from mlflow.gateway.rate_limit_tracker import (
    PERIOD_SECONDS,
    RateLimitDecision,
    RateLimitTracker,
    RateLimitTrackerUnavailable,
)

_TTL_MARGIN_SECONDS = 60

# Single atomic Lua script for all-or-nothing fixed-window rate limit admission.
# Uses Redis server TIME by default so all replicas agree on window boundaries regardless
# of local clock skew. An explicit Unix timestamp may be passed in ARGV[3] for deterministic tests.
#
# KEYS[1]: hash-tagged prefix key (e.g. "mlflow:ratelimit:{endpoint_id}") for Redis Cluster routing
# ARGV[1]: endpoint_id
# ARGV[2]: truncated SHA-256 hash of caller identity
# ARGV[3]: optional Unix timestamp override in integer seconds ("" to use Redis TIME)
# ARGV[4..]: repeating 4-tuples of (scope, period_name, period_seconds, max_requests)
#
# Returns {allowed (1 or 0), violated_index (1-based or 0), retry_after_seconds (int or 0)}.
_TRY_ACQUIRE_LUA = """
if redis.replicate_commands then
    redis.replicate_commands()
end

local endpoint_id = ARGV[1]
local caller_hash = ARGV[2]
local ttl_margin = 60
local now_sec
if ARGV[3] ~= "" then
    now_sec = math.floor(tonumber(ARGV[3]))
else
    local t = redis.call("TIME")
    now_sec = tonumber(t[1])
end

local num_limits = (#ARGV - 3) / 4
local keys = {}
local retry_afters = {}
local violated_idx = 0
local longest_retry = -1

for i = 1, num_limits do
    local base = 3 + (i - 1) * 4
    local scope = ARGV[base + 1]
    local period_name = ARGV[base + 2]
    local period_sec = tonumber(ARGV[base + 3])
    local max_req = tonumber(ARGV[base + 4])

    local window_idx = math.floor(now_sec / period_sec)
    local retry_after = (window_idx + 1) * period_sec - now_sec
    if retry_after < 1 then
        retry_after = 1
    end

    local caller_part = "-"
    if scope == "USER_DEFAULT" then
        caller_part = caller_hash
    end

    local redis_key = table.concat({
        "mlflow:ratelimit",
        "{" .. endpoint_id .. "}",
        scope,
        caller_part,
        period_name,
        window_idx,
    }, ":")
    keys[i] = redis_key
    retry_afters[i] = retry_after

    local current = tonumber(redis.call("GET", redis_key) or "0")
    if current >= max_req and retry_after > longest_retry then
        violated_idx = i
        longest_retry = retry_after
    end
end

if violated_idx > 0 then
    return {0, violated_idx, longest_retry}
end

for i = 1, num_limits do
    local count = redis.call("INCR", keys[i])
    if count == 1 then
        redis.call("EXPIRE", keys[i], retry_afters[i] + ttl_margin)
    end
end

return {1, 0, 0}
"""


def hash_caller_identity(caller: str) -> str:
    """Return a short deterministic SHA-256 digest so raw caller PII is not stored in Redis."""
    return hashlib.sha256(caller.encode("utf-8")).hexdigest()[:16]


@dataclass
class RedisRateLimitTracker(RateLimitTracker):
    """Redis-backed fixed-window rate limit tracker for multi-worker and multi-replica gateways."""

    _redis_url: str = "redis://localhost:6379/0"
    _timeout_seconds: float | None = None
    _client: redis.Redis | None = field(default=None, repr=False)
    _rejections: dict[tuple[str, RateLimitKey], int] = field(
        default_factory=lambda: defaultdict(int), repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        if self._client is None:
            try:
                import redis
                from redis.backoff import NoBackoff
                from redis.retry import Retry
            except ImportError as e:
                raise MlflowException(
                    "The `redis` package is required for RedisRateLimitTracker. "
                    "Install it with: pip install redis"
                ) from e
            timeout = (
                self._timeout_seconds
                if self._timeout_seconds is not None
                else MLFLOW_GATEWAY_RATE_LIMIT_REDIS_TIMEOUT_SECONDS.get()
            )
            self._client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=timeout,
                socket_timeout=timeout,
                retry=Retry(NoBackoff(), retries=0),
            )

    def try_acquire(
        self,
        endpoint_id: str,
        caller: str,
        limits: list[GatewayRateLimit],
        now: float | None = None,
    ) -> RateLimitDecision:
        if not limits:
            return RateLimitDecision(allowed=True)

        from redis import RedisError

        caller_hash = hash_caller_identity(caller)
        now_arg = "" if now is None else str(math.floor(now))
        args: list[str] = [endpoint_id, caller_hash, now_arg]
        for limit in limits:
            args.extend([
                limit.key.value,
                limit.renewal_period.value,
                str(PERIOD_SECONDS[limit.renewal_period]),
                str(limit.requests),
            ])

        try:
            result = self._client.eval(
                _TRY_ACQUIRE_LUA,
                1,
                f"mlflow:ratelimit:{{{endpoint_id}}}",
                *args,
            )
        except RedisError as e:
            raise RateLimitTrackerUnavailable("Redis rate limit check failed") from e

        allowed = bool(int(result[0]))
        if allowed:
            return RateLimitDecision(allowed=True)

        violated_idx = int(result[1]) - 1
        retry_after = max(1, int(result[2]))
        violated = limits[violated_idx]
        with self._lock:
            self._rejections[(endpoint_id, violated.key)] += 1
        return RateLimitDecision(
            allowed=False,
            violated=violated,
            retry_after_seconds=retry_after,
        )

    def get_rejection_count(self, endpoint_id: str, key: RateLimitKey) -> int:
        with self._lock:
            return self._rejections.get((endpoint_id, key), 0)

    def get_all_rejection_counts(self) -> dict[tuple[str, RateLimitKey], int]:
        with self._lock:
            return dict(self._rejections)
