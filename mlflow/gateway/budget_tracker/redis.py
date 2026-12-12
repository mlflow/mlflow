"""Redis-backed budget tracker implementation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import redis

from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
    GatewayBudgetPolicy,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget_tracker import (
    BudgetTracker,
    BudgetTrackerUnavailable,
    BudgetWindow,
    _compute_window_end,
    _compute_window_start,
    _current_window,
    _policy_applies,
    _trackable_policies,
    _window_as_of,
    is_trackable_duration,
)

_logger = logging.getLogger(__name__)

# Redis key prefix for all budget tracker keys
_KEY_PREFIX = "mlflow:budget:"
_REDIS_TIMEOUT_SECONDS = 0.1

# Lua script: atomically initialize or roll a window only if the stored window
# no longer describes the same budget period (or the key doesn't exist).
# The duration is stored with the bounds so that a duration edit rolls the
# window even when the new bounds happen to start at the same instant.
# Returns {created, cumulative_spend, exceeded} so callers don't need a
# separate round-trip to read back the state.
_ENSURE_WINDOW_LUA = """
local wkey = KEYS[1]
local new_start = ARGV[1]
local new_end = ARGV[2]
local ttl = tonumber(ARGV[3])
local duration_unit = ARGV[4]
local duration_value = ARGV[5]

local current = redis.call('HMGET', wkey, 'window_start', 'duration_unit', 'duration_value')
if current[1] == new_start
    and current[2] == duration_unit
    and current[3] == duration_value then
    local spend = redis.call('HGET', wkey, 'cumulative_spend') or '0.0'
    local exceeded = redis.call('HGET', wkey, 'exceeded') or '0'
    return {0, spend, exceeded}
end

redis.call('HSET', wkey,
    'window_start', new_start,
    'window_end', new_end,
    'duration_unit', duration_unit,
    'duration_value', duration_value,
    'cumulative_spend', '0.0',
    'exceeded', '0')

if ttl and ttl > 0 then
    redis.call('EXPIRE', wkey, ttl)
end

return {1, '0.0', '0'}
"""

# Lua script: atomically increment spend and flip the exceeded flag exactly
# once. Returns [new_spend, just_flipped] where just_flipped is 1 if this
# call was the one that transitioned exceeded from 0 to 1.
_RECORD_COST_LUA = """
local wkey = KEYS[1]
local cost = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

local new_spend = redis.call('HINCRBYFLOAT', wkey, 'cumulative_spend', cost)
new_spend = tonumber(new_spend)

if new_spend >= limit then
    local was_exceeded = redis.call('HGET', wkey, 'exceeded')
    if was_exceeded ~= '1' then
        redis.call('HSET', wkey, 'exceeded', '1')
        return {tostring(new_spend), 1}
    end
end

return {tostring(new_spend), 0}
"""


def _window_duration_matches(stored: dict[str, str], policy: GatewayBudgetPolicy) -> bool:
    """Whether a stored window's bounds were computed from this policy's duration.

    Window bounds come from the duration, so a window written by a process that has
    not picked up a duration edit yet describes a different budget period than the
    one this policy defines.
    """
    stored_duration = (stored.get("duration_unit"), stored.get("duration_value"))
    return stored_duration == (policy.duration.unit.value, str(policy.duration.value))


# Lua script: seed a window's spend from trace history and set the exceeded flag,
# reporting whether this call was the one that flipped it. Mirrors _RECORD_COST_LUA
# so that a crossing first observed through backfill is reported exactly once, even
# when several gateway processes refresh at the same time.
#
# Takes max(stored, seeded) like InMemoryBudgetTracker.backfill_spend: this hash is
# the shared counter record_cost bumps with HINCRBYFLOAT, and the trace history the
# seed comes from lags behind it. Writing the seed unconditionally would regress the
# counter, which un-sets exceeded, lets the same window alert twice as live spend
# re-crosses the limit, and drops a REJECT policy below its limit until it does.
#
# The caller can pass the start and duration of the window the seed was calculated for
# (ARGV[3..5]). If the stored window no longer has them, another process rolled it to a
# new period or duration since, and the seed belongs to a window that is gone.
#
# Returns {flipped, cumulative_spend, window_start, window_end} so the caller can
# build the window from this same atomic read rather than a second round-trip that
# could observe a rolled window.
_BACKFILL_SPEND_LUA = """
local wkey = KEYS[1]
local spend = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])

if redis.call('EXISTS', wkey) == 0 then
    return {0, '0', '', ''}
end

if ARGV[3] then
    local current = redis.call('HMGET', wkey, 'window_start', 'duration_unit', 'duration_value')
    if current[1] ~= ARGV[3] or current[2] ~= ARGV[4] or current[3] ~= ARGV[5] then
        return {0, '0', '', ''}
    end
end

local was_exceeded = redis.call('HGET', wkey, 'exceeded')
local current = tonumber(redis.call('HGET', wkey, 'cumulative_spend') or '0')
local new_spend = math.max(current, spend)

local exceeded = '0'
if new_spend >= limit then
    exceeded = '1'
end

redis.call('HSET', wkey, 'cumulative_spend', tostring(new_spend), 'exceeded', exceeded)

local flipped = 0
if exceeded == '1' and was_exceeded ~= '1' then
    flipped = 1
end

return {
    flipped,
    tostring(new_spend),
    redis.call('HGET', wkey, 'window_start'),
    redis.call('HGET', wkey, 'window_end'),
}
"""


def _window_key(policy_id: str) -> str:
    return f"{_KEY_PREFIX}window:{policy_id}"


def _policy_key(policy_id: str) -> str:
    return f"{_KEY_PREFIX}policy:{policy_id}"


def _policy_set_key() -> str:
    return f"{_KEY_PREFIX}policies"


def _serialize_policy(policy: GatewayBudgetPolicy) -> str:
    return json.dumps({
        "budget_policy_id": policy.budget_policy_id,
        "budget_unit": policy.budget_unit.value,
        "budget_amount": policy.budget_amount,
        "duration_unit": policy.duration.unit.value,
        "duration_value": policy.duration.value,
        "target_scope": policy.target_scope.value,
        "budget_action": policy.budget_action.value,
        "workspace": policy.workspace,
        "target_value": policy.target_value,
        "created_at": policy.created_at,
        "last_updated_at": policy.last_updated_at,
    })


@dataclass(frozen=True)
class _CachedPolicy:
    """A deserialized policy and the stored form it was read from."""

    data: str
    policy: GatewayBudgetPolicy


def _deserialize_policy(data: str) -> GatewayBudgetPolicy:
    d = json.loads(data)
    return GatewayBudgetPolicy(
        budget_policy_id=d["budget_policy_id"],
        budget_unit=BudgetUnit(d["budget_unit"]),
        budget_amount=d["budget_amount"],
        duration=BudgetDuration(
            unit=BudgetDurationUnit(d["duration_unit"]),
            value=d["duration_value"],
        ),
        target_scope=BudgetTargetScope(d["target_scope"]),
        budget_action=BudgetAction(d["budget_action"]),
        workspace=d.get("workspace"),
        target_value=d.get("target_value"),
        created_at=d.get("created_at", 0),
        last_updated_at=d.get("last_updated_at", 0),
    )


@dataclass
class RedisBudgetTracker(BudgetTracker):
    """Redis-backed budget tracker for distributed deployments.

    Uses Redis to store budget windows, enabling shared budget tracking
    across multiple gateway instances. Lua scripts ensure atomicity for
    window initialization, cost accumulation, and exceeded-flag transitions.
    """

    _redis_url: str = "redis://localhost:6379/0"
    _client: redis.Redis | None = field(default=None, repr=False)
    # In-process cache of deserialized policies, populated by refresh_policies, so that
    # record_cost and should_reject_request only deserialize a policy that changed.
    _policy_cache: dict[str, _CachedPolicy] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self._client is None:
            try:
                import redis
                from redis.backoff import NoBackoff
                from redis.retry import Retry
            except ImportError:
                raise MlflowException(
                    "The `redis` package is required for RedisBudgetTracker. "
                    "Install it with: pip install redis"
                )
            self._client = redis.Redis.from_url(
                self._redis_url,
                decode_responses=True,
                socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
                socket_timeout=_REDIS_TIMEOUT_SECONDS,
                retry=Retry(NoBackoff(), retries=0),
            )

    def _ensure_window(
        self, policy: GatewayBudgetPolicy, now: datetime
    ) -> tuple[BudgetWindow, bool]:
        """Ensure a valid window exists in Redis for the given policy.

        Returns:
            Tuple of (window, created) where created is True if the window
            was just initialized or rolled over.
        """
        pid = policy.budget_policy_id
        wkey = _window_key(pid)

        window_start = _compute_window_start(policy.duration, now)
        window_end = _compute_window_end(policy.duration, window_start)

        # Keep the key for 1 hour past window_end so late-arriving requests
        # can still read/update the window before it expires from Redis.
        ttl_seconds = int((window_end - now).total_seconds()) + 3600
        result = self._client.eval(
            _ENSURE_WINDOW_LUA,
            1,
            wkey,
            window_start.isoformat(),
            window_end.isoformat(),
            ttl_seconds,
            policy.duration.unit.value,
            str(policy.duration.value),
        )

        created = int(result[0])
        cumulative_spend = float(result[1])
        exceeded = result[2] == "1"

        window = BudgetWindow(
            policy=policy,
            window_start=window_start,
            window_end=window_end,
            cumulative_spend=cumulative_spend,
            exceeded=exceeded,
        )
        return window, bool(created)

    def refresh_policies(self, policies: list[GatewayBudgetPolicy]) -> list[BudgetWindow]:
        now = datetime.now(timezone.utc)
        # Dropped policies are also removed from Redis below, so no process computes their windows.
        policies = _trackable_policies(policies, now)
        fresh_windows: list[BudgetWindow] = []

        new_policy_ids = {p.budget_policy_id for p in policies}

        # Remove stale policies before writing new data to avoid deleting
        # a re-added policy's data in the same refresh call.
        existing_ids = self._client.smembers(_policy_set_key())
        if stale_ids := existing_ids - new_policy_ids:
            pipe = self._client.pipeline()
            for stale_id in stale_ids:
                pipe.delete(_window_key(stale_id))
                pipe.delete(_policy_key(stale_id))
                pipe.srem(_policy_set_key(), stale_id)
            pipe.execute()

        # Write new/updated policy data and update the policy set
        cached = {p.budget_policy_id: _CachedPolicy(_serialize_policy(p), p) for p in policies}
        pipe = self._client.pipeline()
        for pid, entry in cached.items():
            pipe.hset(_policy_key(pid), mapping={"data": entry.data})
        pipe.execute()

        if new_policy_ids:
            self._client.sadd(_policy_set_key(), *new_policy_ids)

        # Update in-process policy cache
        self._policy_cache = cached

        for policy in policies:
            window, created = self._ensure_window(policy, now)
            if created:
                fresh_windows.append(window)

        self.mark_refreshed()
        return fresh_windows

    def _tracked_policies(self, now: datetime) -> list[GatewayBudgetPolicy]:
        """The policies to record and enforce against, as currently stored in Redis.

        Another process's refresh can store a version of a policy that this process has not
        refreshed into its cache yet: a duration edit, or (from a process without the
        trackability check, e.g. one not yet upgraded) a duration whose windows can't be
        computed. Acting on the cached version would recreate and enforce a window for a
        duration the policy no longer has, so the cache only saves deserializing a policy
        whose stored form is unchanged.
        """
        policy_ids = sorted(self._client.smembers(_policy_set_key()))
        pipe = self._client.pipeline()
        for pid in policy_ids:
            pipe.hget(_policy_key(pid), "data")

        policies = []
        for pid, data in zip(policy_ids, pipe.execute()):
            if data is None:
                continue
            cached = self._policy_cache.get(pid)
            if cached is not None and cached.data == data:
                policy = cached.policy
            else:
                stored = _deserialize_policy(data)
                # A refresh that read the database before this process's own last refresh
                # can still land after it, so keep whichever version is newer.
                if cached is not None and cached.policy.last_updated_at > stored.last_updated_at:
                    policy = cached.policy
                else:
                    policy = stored
                    self._policy_cache[pid] = _CachedPolicy(data, stored)

            # Computing the window of an untrackable policy raises, which would stop budget
            # tracking for every policy.
            if is_trackable_duration(policy.duration, now):
                policies.append(policy)
        return policies

    def record_cost(
        self,
        cost_usd: float,
        workspace: str | None = None,
        endpoint_id: str | None = None,
        username: str | None = None,
    ) -> list[BudgetWindow]:
        now = datetime.now(timezone.utc)
        newly_exceeded: list[BudgetWindow] = []

        for policy in self._tracked_policies(now):
            if not _policy_applies(policy, workspace, endpoint_id=endpoint_id, username=username):
                continue

            window, _created = self._ensure_window(policy, now)

            # Atomically increment spend and flip exceeded flag
            result = self._client.eval(
                _RECORD_COST_LUA,
                1,
                _window_key(policy.budget_policy_id),
                str(cost_usd),
                str(policy.budget_amount),
            )
            new_spend = float(result[0])
            just_flipped = int(result[1])

            if just_flipped:
                window.cumulative_spend = new_spend
                window.exceeded = True
                newly_exceeded.append(window)

        return newly_exceeded

    def should_reject_request(
        self,
        workspace: str | None = None,
        endpoint_id: str | None = None,
        username: str | None = None,
    ) -> tuple[bool, BudgetWindow | None]:
        from redis import RedisError

        try:
            return self._should_reject_request(workspace, endpoint_id, username)
        except RedisError as e:
            raise BudgetTrackerUnavailable("Redis budget check failed") from e

    def _should_reject_request(
        self,
        workspace: str | None,
        endpoint_id: str | None,
        username: str | None,
    ) -> tuple[bool, BudgetWindow | None]:
        now = datetime.now(timezone.utc)

        for policy in self._tracked_policies(now):
            if not _policy_applies(policy, workspace, endpoint_id=endpoint_id, username=username):
                continue

            if policy.budget_action != BudgetAction.REJECT:
                continue

            if not (stored := self._client.hgetall(_window_key(policy.budget_policy_id))):
                continue

            if not _window_duration_matches(stored, policy):
                # The window was written by a process still on an older version of this
                # policy. Its bounds and this budget_amount measure different periods,
                # so the next refresh or recorded cost has to roll it before it can be
                # compared against this limit.
                continue

            window = self._build_window(policy, stored)
            if now >= window.window_end:
                # Stale window: the budget period has ended; don't reject based on old data.
                continue

            if window.cumulative_spend >= policy.budget_amount:
                return True, window

        return False, None

    def backfill_spend(
        self,
        spend_by_policy: dict[str, float],
        windows: list[BudgetWindow] | None = None,
    ) -> list[BudgetWindow]:
        newly_exceeded: list[BudgetWindow] = []
        calculated_for = {w.policy.budget_policy_id: w for w in windows or []}

        for budget_policy_id, spend in spend_by_policy.items():
            if not (policy_data := self._client.hget(_policy_key(budget_policy_id), "data")):
                continue
            policy = _deserialize_policy(policy_data)
            # Another process can store a new version of the policy while its spend is read
            # from trace history. Spend read for the old duration's window would then be
            # judged against the new version, and could report a crossing that pairs the new
            # duration with the old window's bounds.
            window = calculated_for.get(budget_policy_id)
            if window is not None and window.policy.duration != policy.duration:
                continue
            if not is_trackable_duration(policy.duration):
                continue

            expected_window = ()
            if window is not None:
                expected_window = (
                    window.window_start.isoformat(),
                    window.policy.duration.unit.value,
                    str(window.policy.duration.value),
                )

            # The window may be absent (never created, or expired) or no longer the one the
            # spend was calculated for; the script writes nothing in either case.
            flipped, new_spend, window_start, window_end = self._client.eval(
                _BACKFILL_SPEND_LUA,
                1,
                _window_key(budget_policy_id),
                str(spend),
                str(policy.budget_amount),
                *expected_window,
            )

            if int(flipped):
                newly_exceeded.append(
                    BudgetWindow(
                        policy=policy,
                        window_start=datetime.fromisoformat(window_start),
                        window_end=datetime.fromisoformat(window_end),
                        cumulative_spend=float(new_spend),
                        exceeded=True,
                    )
                )

        return newly_exceeded

    def get_all_windows(self) -> list[BudgetWindow]:
        now = datetime.now(timezone.utc)
        windows: list[BudgetWindow] = []
        for pid in self._client.smembers(_policy_set_key()):
            # Read the window before the policy: a refresh deletes both at once, so finding the
            # policy afterwards means a missing window was not removed along with it.
            stored = self._client.hgetall(_window_key(pid))
            if not (policy_data := self._client.hget(_policy_key(pid), "data")):
                continue
            policy = _deserialize_policy(policy_data)
            # Stored back by a process without the trackability check: its current window
            # can't be computed, and a stored one is left over from its previous duration.
            if not is_trackable_duration(policy.duration, now):
                continue
            if stored:
                windows.append(_window_as_of(self._build_window(policy, stored), now))
            else:
                # The window hash expires an hour after its window ends, while the policy stays
                # until a refresh drops it. Recording a cost recreates the hash, so without one
                # the tracker has no spend for the current window.
                windows.append(_current_window(policy, now))
        return windows

    def _build_window(self, policy: GatewayBudgetPolicy, stored: dict[str, str]) -> BudgetWindow:
        return BudgetWindow(
            policy=policy,
            window_start=datetime.fromisoformat(stored["window_start"]),
            window_end=datetime.fromisoformat(stored["window_end"]),
            cumulative_spend=float(stored.get("cumulative_spend", 0.0)),
            exceeded=stored.get("exceeded", "0") == "1",
        )

    def _get_window_info(self, budget_policy_id: str) -> BudgetWindow | None:
        wkey = _window_key(budget_policy_id)
        if not (stored := self._client.hgetall(wkey)):
            return None

        if not (policy_data := self._client.hget(_policy_key(budget_policy_id), "data")):
            return None

        policy = _deserialize_policy(policy_data)
        # Stored back by a process without the trackability check: the window left over
        # from its previous duration no longer describes it.
        if not is_trackable_duration(policy.duration):
            return None
        return self._build_window(policy, stored)
