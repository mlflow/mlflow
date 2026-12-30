"""In-memory budget tracker implementation."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone

from mlflow.entities.gateway_budget_policy import BudgetAction, GatewayBudgetPolicy
from mlflow.gateway.budget_tracker import (
    BudgetTracker,
    BudgetWindow,
    _compute_window_end,
    _compute_window_start,
    _policy_applies,
    _trackable_policies,
    _window_as_of,
)

# Traces are indexed by request start, but cost arrives after streaming and export.
# Re-read recent requests on every refresh and periodically catch later arrivals.
_LOOKBACK = timedelta(minutes=30)
_FULL_REFRESH_INTERVAL = timedelta(hours=1)


@dataclass(frozen=True)
class _SpendCheckpoint:
    until: datetime
    spend: float
    last_full_refresh: datetime


@dataclass
class _InMemoryBudgetWindow(BudgetWindow):
    checkpoint: _SpendCheckpoint | None = None

    def matches_target(self, policy: GatewayBudgetPolicy) -> bool:
        return (
            self.policy.target_scope == policy.target_scope
            and self.policy.target_value == policy.target_value
            and self.policy.workspace == policy.workspace
        )

    def calculate_spend(self, sum_cost: Callable[[datetime, datetime], float]) -> float:
        # Short windows would roll over before a full refresh could catch late traces.
        if self.window_end - self.window_start <= _FULL_REFRESH_INTERVAL:
            return super().calculate_spend(sum_cost)

        now = datetime.now(timezone.utc)
        checkpoint = self.checkpoint
        if checkpoint is None or now - checkpoint.last_full_refresh >= _FULL_REFRESH_INTERVAL:
            checkpoint = _SpendCheckpoint(self.window_start, 0.0, now)

        # The end is exclusive, so include traces from the current millisecond.
        end = min(self.window_end, now + timedelta(milliseconds=1))
        cutoff = min(now - _LOOKBACK, end)
        if cutoff <= checkpoint.until:
            return checkpoint.spend + sum_cost(checkpoint.until, end)

        # Replace the recent part on every read so a trace is counted only once
        # as it moves past the cutoff. Advance only after both queries succeed.
        spend = checkpoint.spend + sum_cost(checkpoint.until, cutoff)
        recent = sum_cost(cutoff, end) if cutoff < end else 0.0
        self.checkpoint = _SpendCheckpoint(cutoff, spend, checkpoint.last_full_refresh)
        return spend + recent


@dataclass
class InMemoryBudgetTracker(BudgetTracker):
    """Thread-safe in-memory budget tracker.

    Tracks cumulative cost per budget policy within fixed time windows.
    Policies are periodically refreshed from the database.
    Cost accumulation resets on server restart.
    """

    _windows: dict[str, _InMemoryBudgetWindow] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def refresh_policies(self, policies: list[GatewayBudgetPolicy]) -> list[BudgetWindow]:
        """Load or refresh policies from the database.

        Preserves accumulated cost for unchanged windows. Removes windows
        for policies that no longer exist.

        Returns:
            All current windows. In a multi-worker setup each worker tracks
            spend independently, so all windows are returned so callers can
            sync cumulative spend from authoritative trace data on every
            refresh interval.
        """
        now = datetime.now(timezone.utc)
        policies = _trackable_policies(policies, now)
        active_windows: dict[str, _InMemoryBudgetWindow] = {}

        with self._lock:
            for policy in policies:
                pid = policy.budget_policy_id
                window_start = _compute_window_start(policy.duration, now)
                window_end = _compute_window_end(policy.duration, window_start)

                existing = self._windows.get(pid)
                if (
                    existing
                    and existing.window_start == window_start
                    and existing.matches_target(policy)
                ):
                    if existing.policy.duration != policy.duration:
                        existing.checkpoint = None
                    existing.policy = policy
                    existing.window_end = window_end
                    active_windows[pid] = existing
                else:
                    active_windows[pid] = _InMemoryBudgetWindow(
                        policy=policy,
                        window_start=window_start,
                        window_end=window_end,
                    )

            self._windows = active_windows
            self.mark_refreshed()

            # Read history on snapshots outside the lock. A concurrent request may
            # roll a window over while its queries are in flight.
            return [replace(window) for window in active_windows.values()]

    def record_cost(
        self,
        cost_usd: float,
        workspace: str | None = None,
        endpoint_id: str | None = None,
        username: str | None = None,
    ) -> list[BudgetWindow]:
        """Record a cost against all applicable policies.

        Args:
            cost_usd: The cost in USD to record.
            workspace: The workspace the request was made from.
            endpoint_id: The gateway endpoint the request was routed to.
            username: The authenticated username the request was made by.

        Returns:
            List of windows that were newly exceeded (limit exceeded for the first
            time in this window). Used to trigger webhook alerts.
        """
        newly_exceeded: list[BudgetWindow] = []
        now = datetime.now(timezone.utc)

        with self._lock:
            for window in self._windows.values():
                if now >= window.window_end:
                    window.window_start = _compute_window_start(window.policy.duration, now)
                    window.window_end = _compute_window_end(
                        window.policy.duration, window.window_start
                    )
                    window.cumulative_spend = 0.0
                    window.exceeded = False
                    window.checkpoint = None

                if not _policy_applies(
                    window.policy, workspace, endpoint_id=endpoint_id, username=username
                ):
                    continue

                window.cumulative_spend += cost_usd

                if not window.exceeded and window.cumulative_spend >= window.policy.budget_amount:
                    window.exceeded = True
                    newly_exceeded.append(window)

        return newly_exceeded

    def should_reject_request(
        self,
        workspace: str | None = None,
        endpoint_id: str | None = None,
        username: str | None = None,
    ) -> tuple[bool, BudgetWindow | None]:
        """Check if any REJECT-capable policy is exceeded.

        Args:
            workspace: The workspace to check against.
            endpoint_id: The gateway endpoint to check against.
            username: The authenticated username to check against.

        Returns:
            Tuple of (exceeded, window). If exceeded is True, window is the
            first exceeded window found.
        """
        now = datetime.now(timezone.utc)

        with self._lock:
            for window in self._windows.values():
                if now >= window.window_end:
                    continue

                if not _policy_applies(
                    window.policy, workspace, endpoint_id=endpoint_id, username=username
                ):
                    continue

                if window.policy.budget_action != BudgetAction.REJECT:
                    continue

                if window.cumulative_spend >= window.policy.budget_amount:
                    return True, window

        return False, None

    def backfill_spend(
        self,
        spend_by_policy: dict[str, float],
        windows: list[BudgetWindow] | None = None,
    ) -> list[BudgetWindow]:
        """Sync cumulative spend on windows from authoritative trace data.

        Uses max(current, db_value) so that in-process spend recorded since
        the last trace flush is never lost due to DB write lag.

        Skip results if the window rolled over or the policy changed duration or
        target while the queries were running.

        Returns:
            Windows whose limit this sync crossed for the first time.
        """
        newly_exceeded: list[BudgetWindow] = []
        calculated_for = {w.policy.budget_policy_id: w for w in windows or []}

        with self._lock:
            for budget_policy_id, window in self._windows.items():
                expected = calculated_for.get(budget_policy_id)
                if expected is not None and (
                    window.window_start != expected.window_start
                    or window.policy.duration != expected.policy.duration
                    or not window.matches_target(expected.policy)
                ):
                    continue
                # A successful zero-cost read advances the checkpoint too. A slower
                # concurrent refresh must never move it backwards.
                if (
                    isinstance(expected, _InMemoryBudgetWindow)
                    and expected.checkpoint is not None
                    and (
                        window.checkpoint is None
                        or expected.checkpoint.until > window.checkpoint.until
                    )
                ):
                    window.checkpoint = expected.checkpoint
                if (spend := spend_by_policy.get(budget_policy_id)) is None:
                    continue
                was_exceeded = window.exceeded
                window.cumulative_spend = max(window.cumulative_spend, spend)
                window.exceeded = window.cumulative_spend >= window.policy.budget_amount
                if window.exceeded and not was_exceeded:
                    newly_exceeded.append(window)

        return newly_exceeded

    def get_all_windows(self) -> list[BudgetWindow]:
        now = datetime.now(timezone.utc)
        with self._lock:
            return [_window_as_of(window, now) for window in self._windows.values()]

    def _get_window_info(self, budget_policy_id: str) -> BudgetWindow | None:
        """Get the current window info for a policy (for payload construction)."""
        with self._lock:
            return self._windows.get(budget_policy_id)
