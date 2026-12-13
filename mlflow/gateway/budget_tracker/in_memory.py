"""In-memory budget tracker implementation."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone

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


@dataclass
class InMemoryBudgetTracker(BudgetTracker):
    """Thread-safe in-memory budget tracker.

    Tracks cumulative cost per budget policy within fixed time windows.
    Policies are periodically refreshed from the database.
    Cost accumulation resets on server restart.
    """

    _windows: dict[str, BudgetWindow] = field(default_factory=dict)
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
        active_windows: dict[str, BudgetWindow] = {}

        with self._lock:
            for policy in policies:
                pid = policy.budget_policy_id
                window_start = _compute_window_start(policy.duration, now)
                window_end = _compute_window_end(policy.duration, window_start)

                existing = self._windows.get(pid)
                if existing and existing.window_start == window_start:
                    existing.policy = policy
                    existing.window_end = window_end
                    active_windows[pid] = existing
                else:
                    active_windows[pid] = BudgetWindow(
                        policy=policy,
                        window_start=window_start,
                        window_end=window_end,
                    )

            self._windows = active_windows
            self.mark_refreshed()

        return list(active_windows.values())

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

        Spend calculated for a window that has since rolled over or changed duration is
        skipped. Every refresh syncs all windows, so the next one reads it for the current
        window.

        Returns:
            Windows whose limit this sync crossed for the first time.
        """
        newly_exceeded: list[BudgetWindow] = []
        calculated_for = {w.policy.budget_policy_id: w for w in windows or []}

        with self._lock:
            for budget_policy_id, spend in spend_by_policy.items():
                if spend == 0:
                    continue
                window = self._windows.get(budget_policy_id)
                if window is None:
                    continue
                expected = calculated_for.get(budget_policy_id)
                if expected is not None and (
                    window.window_start != expected.window_start
                    or window.policy.duration != expected.policy.duration
                ):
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
