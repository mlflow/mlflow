"""
Client-side failover across Databricks workspaces that serve the same endpoints.

A :py:class:`WorkspaceFailoverGroup` is a list of workspaces that can stand in for each
other. Every call starts with a plan (one step per workspace), the plan goes through the
strategies left to right, and the group runs the plan and returns the first successful answer.
"""

import concurrent.futures
import logging
import math
import os
import random
import threading
import time
import weakref
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Hashable, Literal

import requests
from requests.adapters import HTTPAdapter

from mlflow.deployments.databricks import DatabricksEndpoint
from mlflow.environment_variables import MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT
from mlflow.exceptions import MlflowException, get_error_code
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.utils.annotations import experimental

_logger = logging.getLogger(__name__)

_MAX_AUTOMATIC_RESET_SECONDS = 3600
# Attempts that may run in one workspace at the same time. Each workspace has its own threads,
# so a workspace that hangs can't hold up the calls to another.
_MAX_ATTEMPTS_PER_WORKSPACE = 128
# Lookup threads per workspace, so a workspace that hangs can't hold up the lookups of another.
_LOOKUP_THREADS = 8
# After a failed endpoint lookup, don't look it up again for this long.
_LOOKUP_RETRY_SECONDS = 30
# The time one endpoint lookup may take, retries of the SDK included.
_LOOKUP_TIMEOUT_SECONDS = 15
# The time one token request may take.
_TOKEN_TIMEOUT_SECONDS = 15
# Get a new token in the background when the current one expires within this time.
_TOKEN_REFRESH_SECONDS = 300
# TryNextAfter measures its share of overlapping calls over this many seconds.
_OVERLAP_WINDOW_SECONDS = 10
# Log a workspace that can't be asked at most once per this many seconds.
_NOT_READY_LOG_SECONDS = 30
# ExternalControl stops starting new reads when this many reads hang.
_MAX_HANGING_READS = 3


@dataclass(frozen=True)
class Step:
    """One step of a call: a workspace, and when to ask it."""

    workspace: str
    # Seconds to wait after the step before it started. None: start only when every earlier
    # step has failed.
    start_after_seconds: float | None = None
    # Asked when the wait is over. If it returns False, the step waits for the earlier steps to
    # fail instead.
    allow_start: Callable[[], bool] | None = None
    # The workspace is reported as slow when it hasn't answered after this many seconds.
    slow_after_seconds: float | None = None


@dataclass(frozen=True)
class Attempt:
    """How one step of a call went."""

    workspace: str
    endpoint: str
    # slow: the workspace hasn't answered after the wait of the step. The attempt goes on, and
    # is recorded once more when it ends, with ``slow=True``.
    # overtaken: a workspace that was asked later answered first.
    # ignored: says nothing about the workspace. Another workspace answered first, the call
    # ended before this one had a fair chance, or the client was not ready to ask it.
    result: Literal["succeeded", "failed", "slow", "overtaken", "ignored"]
    status_code: int | None
    error: Exception | None
    duration_seconds: float
    # The attempt was reported as slow before it ended.
    slow: bool = False


@dataclass(frozen=True)
class Change:
    """The workspace that is first in line changed."""

    previous: str
    current: str
    strategy: str | None


@dataclass(frozen=True)
class Control:
    """What an operator or a central store tells the group. See :py:class:`ExternalControl`."""

    # Workspaces that must not be called.
    disabled: frozenset[str] = frozenset()
    # A marker for a manual fail back. When its value changes, every strategy forgets what it
    # remembers. Any value works, for example a time or a ticket number.
    fail_back_id: Hashable | None = None


class FailoverError(MlflowException):
    """No workspace answered a call."""

    def __init__(self, message: str, attempts: list[Attempt]):
        super().__init__(message)
        self.attempts = attempts


class _AttemptError(Exception):
    """An attempt failed in a way that lets the call move to the next workspace."""

    def __init__(self, message: str, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class _TimedOut(_AttemptError):
    """The workspace did not answer in the time that was left for the attempt."""


class _NotReady(_AttemptError):
    """The client could not ask the workspace. This says nothing about the workspace."""


class _Rejected(MlflowException):
    """The workspace rejected the request itself, so no other workspace is asked."""

    def __init__(self, message: str, status_code: int, **kwargs):
        super().__init__(message, **kwargs)
        self.status_code = status_code


def _workspace_name(url: str) -> str:
    url = url.strip().rstrip("/").lower()
    return url if "://" in url else f"https://{url}"


class FailoverStrategy:
    """
    A strategy changes the plan of a call and learns from how calls went. Strategies run left to
    right: each gets the steps that the one before it returned. ``plan`` and ``record`` run
    inside the call, so they must be fast.
    """

    group: "WorkspaceFailoverGroup | None" = None

    def bind(self, group: "WorkspaceFailoverGroup") -> None:
        """Called once by the group that the strategy is given to."""
        if self.group is not None and self.group is not group:
            raise MlflowException.invalid_parameter_value(
                f"A {type(self).__name__} can't be shared by two groups."
            )
        self.group = group

    def plan(self, endpoint: str | None, steps: list[Step]) -> list[Step]:
        """
        Return the steps of this call. ``endpoint`` is None when the group only asks for the
        current order. Default: unchanged.
        """
        return steps

    def record(self, attempt: Attempt) -> None:
        """Told about every attempt after it ends. Default: nothing."""

    def reset(self) -> None:
        """Forget what you remember. Default: nothing."""

    def close(self) -> None:
        """Stop background work. Default: nothing."""

    def after_fork(self) -> None:
        """Called in a child process after a fork. Default: nothing."""


@experimental(version="3.19.0")
class TryNextAfter(FailoverStrategy):
    """
    Overlap the calls: when a workspace hasn't answered after ``seconds``, the next workspace is
    asked too, and the first answer wins. At most ``max_share`` of the calls of the last 10
    seconds may do this, so a slowdown in one workspace can't overload the others. One overlap
    per second is always allowed, so a process with few calls still gets its second try.
    ``max_share=None`` removes the cap.
    """

    def __init__(
        self,
        seconds: float,
        max_share: float | None = 0.1,
        *,
        _clock: Callable[[], float] = time.monotonic,
    ):
        if not (math.isfinite(seconds) and seconds >= 0):
            raise MlflowException.invalid_parameter_value("`seconds` must be 0 or more.")
        if max_share is not None and not 0 < max_share <= 1:
            raise MlflowException.invalid_parameter_value("`max_share` must be in (0, 1].")
        self.seconds = seconds
        self.max_share = max_share
        self._clock = _clock
        self._lock = threading.Lock()
        # Per second of the window: [second, calls, overlaps], oldest first.
        self._window: deque = deque()

    def _current(self) -> list[int]:
        second = int(self._clock())
        while self._window and second - self._window[0][0] >= _OVERLAP_WINDOW_SECONDS:
            self._window.popleft()
        if not self._window or self._window[-1][0] != second:
            self._window.append([second, 0, 0])
        return self._window[-1]

    def _take(self) -> bool:
        with self._lock:
            current = self._current()
            calls = sum(entry[1] for entry in self._window)
            overlaps = sum(entry[2] for entry in self._window)
            # The first overlap of every second is always allowed.
            if overlaps + 1 <= self.max_share * calls or current[2] == 0:
                current[2] += 1
                return True
            return False

    def plan(self, endpoint: str | None, steps: list[Step]) -> list[Step]:
        allow_start = None
        if self.max_share is not None:
            allow_start = self._take
            if endpoint is not None:
                with self._lock:
                    self._current()[1] += 1
        steps = [replace(s, slow_after_seconds=self.seconds) for s in steps]
        return steps[:1] + [
            replace(s, start_after_seconds=self.seconds, allow_start=allow_start) for s in steps[1:]
        ]

    def after_fork(self) -> None:
        self._lock = threading.Lock()


@dataclass
class _BreakerState:
    # Times of the last failed attempts in a row, oldest first.
    failures: deque
    tripped_at: float | None = None
    trips: int = 0
    # How long this trip lasts, and when the workspace came back from the last one.
    wait: float = 0.0
    restored_at: float | None = None
    last_success: float | None = None


@experimental(version="3.19.0")
class WorkspaceCircuitBreaker(FailoverStrategy):
    """
    Remember failures per workspace. When ``failures`` attempts to a workspace fail in a row,
    all within ``seconds``, the workspace trips and goes to the back of the line. An attempt
    fails when the workspace returns a 5xx or can't be reached, or when it is slow: it hasn't
    answered after the wait of :py:class:`TryNextAfter`. An answer in time starts the count
    again, so a workspace with a few slow or failed calls does not trip.

    A tripped workspace comes back after ``reset_after_seconds`` or on ``reset()``. Each process
    waits a random time between half of and the whole ``reset_after_seconds``, so that the
    processes don't all come back at the same moment. The wait doubles when the workspace trips
    again soon after it came back, up to one hour. With ``reset_after_seconds=None`` it does not
    come back by time. When every workspace is tripped, the first one that answers a call comes
    back.
    """

    def __init__(
        self,
        failures: int = 5,
        seconds: float = 10,
        reset_after_seconds: float | None = 300,
        *,
        _clock: Callable[[], float] = time.monotonic,
        _random: Callable[[], float] = random.random,
    ):
        if not isinstance(failures, int) or failures < 1:
            raise MlflowException.invalid_parameter_value("`failures` must be 1 or more.")
        if not (math.isfinite(seconds) and seconds > 0):
            raise MlflowException.invalid_parameter_value("`seconds` must be positive.")
        if reset_after_seconds is not None and not (
            math.isfinite(reset_after_seconds) and reset_after_seconds > 0
        ):
            raise MlflowException.invalid_parameter_value(
                "`reset_after_seconds` must be positive or None."
            )
        self.failures = failures
        self.seconds = seconds
        self.reset_after_seconds = reset_after_seconds
        self._clock = _clock
        self._random = _random
        self._lock = threading.Lock()
        self._states: dict[str, _BreakerState] = {}
        # The workspaces of the last plan. A disabled workspace is not among them.
        self._planned: list[str] | None = None

    @staticmethod
    def _failed(attempt: Attempt) -> bool:
        if attempt.result == "slow":
            return True
        # A slow attempt was counted when it became slow. A 4xx, 429 included, says nothing
        # about the health of the workspace.
        return (
            attempt.result == "failed"
            and not attempt.slow
            and (attempt.status_code is None or attempt.status_code >= 500)
        )

    def record(self, attempt: Attempt) -> None:
        succeeded = attempt.result == "succeeded"
        if not succeeded and not self._failed(attempt):
            return
        now = self._clock()
        with self._lock:
            state = self._states.get(attempt.workspace)
            if state is None:
                state = _BreakerState(deque(maxlen=self.failures))
                self._states[attempt.workspace] = state
            if succeeded:
                state.last_success = now
                if not attempt.slow:
                    state.failures.clear()
                if (
                    state.tripped_at is not None
                    # An answer to a request from before the trip says nothing new.
                    and now - attempt.duration_seconds >= state.tripped_at
                    and self._all_tripped()
                ):
                    # Nothing else is left, and this one answers: it is back.
                    state.tripped_at = None
                    state.restored_at = now
                    state.failures.clear()
                    _logger.warning(
                        f"Failover group: workspace '{attempt.workspace}' answered while every "
                        "workspace was tripped, so it is back."
                    )
                return
            state.failures.append(now)
            if (
                state.tripped_at is None
                and len(state.failures) == self.failures
                and now - state.failures[0] <= self.seconds
            ):
                if state.restored_at is not None and now - state.restored_at >= state.wait:
                    # It stayed up for as long as it was away, so this is a new problem.
                    state.trips = 0
                state.tripped_at = now
                state.trips += 1
                if self.reset_after_seconds is None:
                    back = "until `reset()`"
                else:
                    # Not every process at the same moment: between half and the whole wait.
                    state.wait = self._reset_wait(state) * (0.5 + 0.5 * self._random())
                    back = f"for {state.wait:.0f} s"
                _logger.warning(
                    f"Failover group: workspace '{attempt.workspace}' tripped after "
                    f"{self.failures} failed attempts in a row (trip {state.trips}). It is asked "
                    f"last {back}."
                )

    def _all_tripped(self) -> bool:
        workspaces = self._planned
        if workspaces is None:
            workspaces = self.group.workspaces if self.group is not None else []
        return bool(workspaces) and all(self._is_tripped(w, restore=False) for w in workspaces)

    def _reset_wait(self, state: _BreakerState) -> float:
        doubled = self.reset_after_seconds * 2 ** min(state.trips - 1, 20)
        return min(doubled, max(self.reset_after_seconds, _MAX_AUTOMATIC_RESET_SECONDS))

    def _is_tripped(self, workspace: str, restore: bool) -> bool:
        state = self._states.get(workspace)
        if state is None or state.tripped_at is None:
            return False
        if self.reset_after_seconds is not None and self._clock() - state.tripped_at >= state.wait:
            if restore:
                state.tripped_at = None
                state.restored_at = self._clock()
                state.failures.clear()
                _logger.warning(f"Failover group: workspace '{workspace}' is tried again.")
            return False
        return True

    def plan(self, endpoint: str | None, steps: list[Step]) -> list[Step]:
        with self._lock:
            self._planned = [s.workspace for s in steps]
            tripped = [s for s in steps if self._is_tripped(s.workspace, restore=True)]
            if not tripped:
                return steps
            healthy = [s for s in steps if s not in tripped]
            # Tripped workspaces are not removed, so the group never refuses to send. Among
            # them, the one that answered most recently goes first.
            tripped.sort(
                key=lambda s: self._states[s.workspace].last_success or float("-inf"),
                reverse=True,
            )
        return healthy + tripped

    @property
    def tripped(self) -> list[str]:
        with self._lock:
            return [w for w in self._states if self._is_tripped(w, restore=False)]

    def reset(self) -> None:
        with self._lock:
            self._states.clear()

    def after_fork(self) -> None:
        self._lock = threading.Lock()


@experimental(version="3.19.0")
class ExternalControl(FailoverStrategy):
    """
    Let an operator or a central store steer the group. ``read`` returns a :py:class:`Control`.
    It is called when the group is created and then every ``refresh_seconds`` in the background,
    never during a call. Each read may take ``read_timeout_seconds``. The first read must
    succeed in that time, or creating the group fails. A later read that fails keeps the last
    control.
    """

    def __init__(
        self,
        read: Callable[[], Control],
        refresh_seconds: float = 10,
        read_timeout_seconds: float = 5,
    ):
        if not (math.isfinite(refresh_seconds) and refresh_seconds > 0):
            raise MlflowException.invalid_parameter_value("`refresh_seconds` must be positive.")
        if not (math.isfinite(read_timeout_seconds) and read_timeout_seconds > 0):
            raise MlflowException.invalid_parameter_value(
                "`read_timeout_seconds` must be positive."
            )
        self._read = read
        self.refresh_seconds = refresh_seconds
        self.read_timeout_seconds = read_timeout_seconds
        self._control = Control()
        # A value that was seen before is not a new fail back, for example when a read returns
        # an older value for a while.
        self._seen_fail_back_ids: set[Hashable] = set()
        self._warned: set[str] = set()
        self._start()

    def _start(self) -> None:
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._reads: list[threading.Thread] = []

    def _read_control(self) -> Control:
        # A read that hangs must not block the refresh or the exit of the process, so every
        # read runs on its own daemon thread. A read that takes too long is left behind.
        self._reads = [thread for thread in self._reads if thread.is_alive()]
        if len(self._reads) >= _MAX_HANGING_READS:
            raise TimeoutError(
                f"{len(self._reads)} reads of the failover control are still running."
            )
        future: concurrent.futures.Future = concurrent.futures.Future()

        def run() -> None:
            try:
                future.set_result(self._read())
            except BaseException as e:
                future.set_exception(e)

        thread = threading.Thread(target=run, name="mlflow-failover-control-read", daemon=True)
        self._reads.append(thread)
        thread.start()
        try:
            control = future.result(timeout=self.read_timeout_seconds)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(
                f"Reading the failover control took more than {self.read_timeout_seconds} s."
            ) from None
        if not isinstance(control, Control):
            raise TypeError(f"`read` must return a Control, got {type(control).__name__}.")
        if isinstance(control.disabled, (str, bytes)):
            raise TypeError("`Control.disabled` must be a set of workspace URLs, not a string.")
        disabled = frozenset(_workspace_name(w) for w in control.disabled)
        for name in disabled - set(self.group.workspaces) - self._warned:
            self._warned.add(name)
            _logger.warning(f"Failover control disables '{name}', which is not in the group.")
        return replace(control, disabled=disabled & set(self.group.workspaces))

    def bind(self, group: "WorkspaceFailoverGroup") -> None:
        super().bind(group)
        control = self._read_control()
        self._control = control
        self._seen_fail_back_ids.add(control.fail_back_id)
        self._start_thread()

    def _start_thread(self) -> None:
        self._thread = threading.Thread(
            target=self._refresh_loop, name="mlflow-failover-control-refresh", daemon=True
        )
        self._thread.start()

    def refresh(self) -> None:
        """Read the control now."""
        control = self._read_control()
        self._control = control
        if control.fail_back_id not in self._seen_fail_back_ids:
            self._seen_fail_back_ids.add(control.fail_back_id)
            if control.fail_back_id is not None:
                self.group._reset(cause=type(self).__name__)

    def _refresh_loop(self) -> None:
        stop = self._stop
        while not stop.wait(self.refresh_seconds):
            try:
                self.refresh()
            except Exception as e:
                _logger.warning(f"Failed to read the failover control, keeping the last one: {e!r}")

    def plan(self, endpoint: str | None, steps: list[Step]) -> list[Step]:
        disabled = self._control.disabled
        return [s for s in steps if s.workspace not in disabled]

    def close(self) -> None:
        self._stop.set()

    def after_fork(self) -> None:
        # Threads don't survive a fork.
        self._start()
        if self.group is not None:
            self._start_thread()


class _DatabricksTransport:
    """Sends a query to one workspace. One Databricks SDK client per workspace."""

    def __init__(self, workspaces: list[Any]):
        self._specs: dict[str, Any] = {}
        for workspace in workspaces:
            name = _workspace_name(
                workspace if isinstance(workspace, str) else workspace.config.host
            )
            if name in self._specs:
                raise MlflowException.invalid_parameter_value(
                    f"Workspace '{name}' is in the group more than once."
                )
            self._specs[name] = workspace
        self.workspaces = list(self._specs)
        self._clients: dict[str, Any] = {}
        self._targets: dict[tuple[str, str], tuple[str, str | None]] = {}
        self._failed: dict[tuple[str, str], tuple[float, Exception]] = {}
        self._start()
        # Creating the group must not depend on a workspace that is down, so sign in to each
        # workspace in the background and only log a failure.
        for name in self.workspaces:
            self._lookups[name].submit(self._sign_in, name)

    def _start(self) -> None:
        self._lock = threading.Lock()
        self._lookups = {
            name: concurrent.futures.ThreadPoolExecutor(
                max_workers=_LOOKUP_THREADS, thread_name_prefix="mlflow-failover-lookup"
            )
            for name in self.workspaces
        }
        self._in_flight: dict[tuple[str, str], concurrent.futures.Future] = {}
        # (workspace, authorization details) -> (access token, time it expires)
        self._tokens: dict[tuple[str, str], tuple[str, float]] = {}
        self._token_fetches: dict[tuple[str, str], concurrent.futures.Future] = {}
        self._sessions: dict[str, requests.Session] = {}
        for name in self.workspaces:
            session = requests.Session()
            # One host per route-optimized endpoint, so keep many hosts' connections open.
            session.mount("https://", HTTPAdapter(pool_connections=256, pool_maxsize=64))
            self._sessions[name] = session

    def after_fork(self) -> None:
        self._start()

    def close(self) -> None:
        for lookups in self._lookups.values():
            lookups.shutdown(wait=False, cancel_futures=True)

    def _client(self, workspace: str):
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.config import Config

        with self._lock:
            if workspace not in self._clients:
                spec = self._specs[workspace]
                if isinstance(spec, str):
                    config = Config(
                        host=spec,
                        retry_timeout_seconds=_LOOKUP_TIMEOUT_SECONDS,
                        http_timeout_seconds=_LOOKUP_TIMEOUT_SECONDS,
                    )
                    spec = WorkspaceClient(config=config)
                self._clients[workspace] = spec
            return self._clients[workspace]

    def _sign_in(self, workspace: str) -> None:
        try:
            self._client(workspace).config.authenticate()
        except Exception as e:
            _logger.error(f"Failover group: can't sign in to workspace '{workspace}': {e!r}")

    def _fetch_token(self, workspace: str, authorization_details: str) -> str:
        """Exchange the workspace token for a token of one route-optimized endpoint."""
        key = (workspace, authorization_details)
        try:
            config = self._client(workspace).config
            response = requests.post(
                f"{config.host.rstrip('/')}/oidc/v1/token",
                data={
                    "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                    "authorization_details": authorization_details,
                    "assertion": config.oauth_token().access_token,
                },
                timeout=_TOKEN_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            body = response.json()
            token = body["access_token"]
            with self._lock:
                self._tokens[key] = (token, time.monotonic() + int(body["expires_in"]))
            return token
        finally:
            with self._lock:
                self._token_fetches.pop(key, None)

    def _token(self, workspace: str, authorization_details: str, timeout: float) -> str:
        key = (workspace, authorization_details)
        with self._lock:
            token, expires = self._tokens.get(key, (None, 0.0))
            left = expires - time.monotonic()
            fetch = self._token_fetches.get(key)
            if left < _TOKEN_REFRESH_SECONDS and fetch is None:
                # Never inside the call: a token request that hangs must not hold the call.
                fetch = self._lookups[workspace].submit(
                    self._fetch_token, workspace, authorization_details
                )
                self._token_fetches[key] = fetch
        if left > 0:
            return token
        return fetch.result(timeout=min(timeout, _TOKEN_TIMEOUT_SECONDS))

    def _look_up(self, workspace: str, endpoint: str) -> tuple[str, str | None]:
        from databricks.sdk.errors import NotFound

        key = (workspace, endpoint)
        try:
            try:
                details = self._client(workspace).serving_endpoints.get(endpoint)
            except NotFound as e:
                raise _Rejected(
                    f"Serving endpoint '{endpoint}' does not exist in workspace '{workspace}'.",
                    status_code=404,
                    error_code=RESOURCE_DOES_NOT_EXIST,
                ) from e
            query_info = getattr(getattr(details, "data_plane_info", None), "query_info", None)
            if query_info is not None and query_info.endpoint_url:
                target = (query_info.endpoint_url, query_info.authorization_details)
                self._fetch_token(workspace, target[1])
            else:
                target = (f"{workspace}/serving-endpoints/{endpoint}/invocations", None)
        except Exception as e:
            with self._lock:
                self._failed[key] = (time.monotonic(), e)
                self._in_flight.pop(key, None)
            raise
        with self._lock:
            self._targets[key] = target
            self._failed.pop(key, None)
            self._in_flight.pop(key, None)
        return target

    def _lookup_future(self, workspace: str, endpoint: str) -> concurrent.futures.Future | None:
        """The lookup of an endpoint: one at a time, and not again right after a failure."""
        key = (workspace, endpoint)
        with self._lock:
            if future := self._in_flight.get(key):
                return future
            if target := self._targets.get(key):
                # Another thread finished the lookup in the meantime.
                future = concurrent.futures.Future()
                future.set_result(target)
                return future
            failed = self._failed.get(key)
            if failed and time.monotonic() - failed[0] < _LOOKUP_RETRY_SECONDS:
                return None
            future = self._lookups[workspace].submit(self._look_up, workspace, endpoint)
            self._in_flight[key] = future
            return future

    def warm(self, endpoint: str) -> None:
        """Look the endpoint up in every workspace, so a failover doesn't start with a lookup."""
        for workspace in self.workspaces:
            if (workspace, endpoint) not in self._targets:
                self._lookup_future(workspace, endpoint)

    def _target(self, workspace: str, endpoint: str, timeout: float) -> tuple[str, str | None]:
        key = (workspace, endpoint)
        if target := self._targets.get(key):
            return target
        future = self._lookup_future(workspace, endpoint)
        try:
            if future is None:
                raise self._failed[key][1]
            # A lookup that takes longer goes on in the background, for the next calls.
            return future.result(timeout=min(timeout, _LOOKUP_TIMEOUT_SECONDS))
        except _Rejected:
            raise
        except concurrent.futures.TimeoutError:
            raise _NotReady(f"Still looking up '{endpoint}' in '{workspace}'.") from None
        except Exception as e:
            raise _NotReady(f"Can't look up '{endpoint}' in '{workspace}': {e}") from e

    def call(
        self,
        workspace: str,
        endpoint: str,
        inputs: dict[str, Any],
        timeout: float,
        on_send: Callable[[], None] | None = None,
    ):
        """``on_send`` is called right before the request goes to the workspace."""
        started = time.monotonic()
        url, authorization_details = self._target(workspace, endpoint, timeout)
        try:
            if authorization_details is not None:
                left = timeout - (time.monotonic() - started)
                token = self._token(workspace, authorization_details, max(left, 0.001))
                headers = {"Authorization": f"Bearer {token}"}
            else:
                headers = self._client(workspace).config.authenticate()
        except concurrent.futures.TimeoutError:
            raise _NotReady(f"Still getting a token for '{endpoint}' in '{workspace}'.") from None
        except Exception as e:
            raise _AttemptError(f"Failed to get a token for '{endpoint}': {e}") from e

        if on_send is not None:
            on_send()
        try:
            # No retries here: moving to another workspace is the group's job.
            response = self._sessions[workspace].post(
                url,
                json=inputs,
                headers=headers,
                timeout=max(timeout - (time.monotonic() - started), 0.001),
            )
        except requests.Timeout as e:
            raise _TimedOut(f"'{workspace}' did not answer in time: {e}") from e
        except requests.RequestException as e:
            # The address may be stale, for example after the endpoint was recreated.
            self._targets.pop((workspace, endpoint), None)
            raise _AttemptError(f"Request to '{workspace}' failed: {e}") from e

        if response.status_code == 429 or response.status_code >= 500:
            raise _AttemptError(
                f"'{workspace}' answered {response.status_code}: {response.text[:500]}",
                status_code=response.status_code,
            )
        if response.status_code >= 400:
            if response.status_code in (401, 403, 404):
                self._targets.pop((workspace, endpoint), None)
            raise _Rejected(
                f"'{workspace}' answered {response.status_code}: {response.text[:2000]}",
                status_code=response.status_code,
                error_code=get_error_code(response.status_code),
            )
        try:
            return response.json()
        except ValueError as e:
            raise _AttemptError(f"'{workspace}' answered with a body that is not JSON.") from e


@dataclass
class _Running:
    index: int
    step: Step
    submitted: float
    # Set when the request goes to the workspace. None while the client still prepares it.
    sent: float | None = None
    slow: bool = False


def _after_fork_in_child(ref: "weakref.ref[WorkspaceFailoverGroup]") -> None:
    if (group := ref()) is not None:
        group._after_fork()


@experimental(version="3.19.0")
class WorkspaceFailoverGroup:
    """
    A group of Databricks workspaces that serve the same endpoints and can stand in for each
    other. An endpoint must have the same name, and return the same data, in every workspace of
    the group.

    Args:
        workspaces: Workspace URLs, in order of preference. An entry can also be a
            ``databricks.sdk.WorkspaceClient``. With a URL, credentials come from the
            environment, as usual for the Databricks SDK.
        timeout: Seconds. The total time one ``predict`` call may take. Defaults to the
            ``MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT`` environment variable (120 seconds).
        strategies: Strategies that shape the plan of every call, applied left to right.
        on_change: Called when the workspace that is first in line changes. It runs on a
            background thread, in order.

    .. code-block:: python

        group = WorkspaceFailoverGroup(
            workspaces=["https://east.cloud.databricks.com", "https://west.cloud.databricks.com"],
            strategies=[WorkspaceCircuitBreaker(), TryNextAfter(seconds=0.5)],
        )
        features = group.predict(endpoint="my-endpoint", inputs={"dataframe_records": [...]})
    """

    def __init__(
        self,
        workspaces: list[Any],
        timeout: float | None = None,
        strategies: list[FailoverStrategy] | tuple[FailoverStrategy, ...] = (),
        on_change: Callable[[Change], None] | None = None,
        *,
        _transport: Any = None,
    ):
        if not workspaces:
            raise MlflowException.invalid_parameter_value("A group needs at least one workspace.")
        if timeout is None:
            timeout = MLFLOW_DEPLOYMENT_PREDICT_TIMEOUT.get()
        if not (isinstance(timeout, (int, float)) and math.isfinite(timeout) and timeout > 0):
            raise MlflowException.invalid_parameter_value("`timeout` must be positive.")
        self._transport = _transport or _DatabricksTransport(workspaces)
        self.workspaces: list[str] = list(self._transport.workspaces)
        if len(set(self.workspaces)) != len(self.workspaces):
            raise MlflowException.invalid_parameter_value(
                "A workspace is in the group more than once."
            )
        self.timeout = timeout
        self._strategies = list(strategies)
        self._on_change = on_change
        self._closed = False
        self._active: str | None = self.workspaces[0]
        self._orders: list[tuple[str, ...]] | None = None
        self._reset_cause: str | None = None
        self._not_ready_logged: dict[str, float] = {}
        self._start()
        try:
            for strategy in self._strategies:
                strategy.bind(self)
            with self._lock:
                self._note_active(*self._plan(None))
        except BaseException:
            # Let the strategies be used for another group, for example on a second try.
            self.close()
            for strategy in self._strategies:
                if strategy.group is self:
                    strategy.group = None
            raise
        os.register_at_fork(after_in_child=lambda ref=weakref.ref(self): _after_fork_in_child(ref))

    def _start(self) -> None:
        self._lock = threading.Lock()
        self._executors = {
            workspace: concurrent.futures.ThreadPoolExecutor(
                max_workers=_MAX_ATTEMPTS_PER_WORKSPACE, thread_name_prefix="mlflow-failover"
            )
            for workspace in self.workspaces
        }
        self._in_flight = dict.fromkeys(self.workspaces, 0)
        # One thread, so that `on_change` gets the changes in order and off the call path.
        self._events = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="mlflow-failover-events"
        )

    def _after_fork(self) -> None:
        # Threads and held locks don't survive a fork, so start again in the child.
        self._start()
        if hasattr(self._transport, "after_fork"):
            self._transport.after_fork()
        for strategy in self._strategies:
            strategy.after_fork()

    def _plan(self, endpoint: str | None) -> tuple[list[Step], list[tuple[str, ...]]]:
        """Returns the steps, and the order of the workspaces after each strategy."""
        steps = [Step(workspace) for workspace in self.workspaces]
        orders = []
        for strategy in self._strategies:
            steps = list(strategy.plan(endpoint, steps))
            if unknown := [s.workspace for s in steps if s.workspace not in self.workspaces]:
                raise MlflowException(
                    f"{type(strategy).__name__} planned workspaces that are not in the group: "
                    f"{unknown}"
                )
            orders.append(tuple(s.workspace for s in steps))
        return steps, orders

    def _note_active(self, steps: list[Step], orders: list[tuple[str, ...]]) -> None:
        current = steps[0].workspace if steps else None
        previous_orders = self._orders
        self._orders = orders
        reset_cause = self._reset_cause
        self._reset_cause = None
        if current == self._active:
            return
        # The cause is the strategy that asked for a reset, or else the first strategy that
        # returns another order than before.
        cause = reset_cause
        if cause is None and previous_orders is not None:
            for strategy, before, now in zip(self._strategies, previous_orders, orders):
                if before != now:
                    cause = type(strategy).__name__
                    break
        change = Change(self._active, current, cause)
        self._active = current
        _logger.warning(
            f"Failover group: first workspace changed from '{change.previous}' to "
            f"'{change.current}' ({change.strategy})."
        )
        if self._on_change is not None:
            self._events.submit(self._deliver, change)

    def _deliver(self, change: Change) -> None:
        try:
            self._on_change(change)
        except Exception as e:
            _logger.warning(f"`on_change` raised: {e!r}")

    def _log_not_ready(self, workspace: str, error: Exception, now: float) -> None:
        last = self._not_ready_logged.get(workspace)
        if last is None or now - last >= _NOT_READY_LOG_SECONDS:
            self._not_ready_logged[workspace] = now
            _logger.warning(f"Failover group: workspace '{workspace}' can't be asked: {error}")

    def _moved_on(self, running) -> bool:
        """Whether the strategies no longer put any workspace that this call waits for first."""
        with self._lock:
            steps, _ = self._plan(None)
        return bool(steps) and steps[0].workspace not in {r.step.workspace for r in running}

    @property
    def active_workspace(self) -> str | None:
        """The workspace that is first in line now. None when every workspace is disabled."""
        with self._lock:
            self._note_active(*self._plan(None))
            return self._active

    def _record(self, attempts, running, result, status_code, error, now) -> None:
        attempt = Attempt(
            workspace=running.step.workspace,
            endpoint=attempts.endpoint,
            result=result,
            status_code=status_code,
            error=error,
            duration_seconds=now - (running.sent or running.submitted),
            slow=running.slow and result != "slow",
        )
        if result != "slow":
            attempts.items.append(attempt)
        for strategy in self._strategies:
            try:
                strategy.record(attempt)
            except Exception as e:
                _logger.warning(f"{type(strategy).__name__}.record raised: {e!r}")

    def _attempt(self, running: _Running, endpoint: str, inputs: dict[str, Any], deadline: float):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _NotReady("The call ended before this attempt could start.")

        def on_send() -> None:
            running.sent = time.monotonic()

        return self._transport.call(running.step.workspace, endpoint, inputs, remaining, on_send)

    def _release(self, workspace: str) -> None:
        with self._lock:
            self._in_flight[workspace] -= 1

    def _submit(self, running: _Running, endpoint: str, inputs: dict[str, Any], deadline: float):
        workspace = running.step.workspace
        with self._lock:
            if self._closed:
                raise MlflowException("This failover group is closed.")
            full = self._in_flight[workspace] >= _MAX_ATTEMPTS_PER_WORKSPACE
            if not full:
                self._in_flight[workspace] += 1
        if full:
            # Too many attempts wait for this workspace already, so don't add one.
            future = concurrent.futures.Future()
            future.set_exception(
                _NotReady(
                    f"{_MAX_ATTEMPTS_PER_WORKSPACE} attempts to '{workspace}' are still running."
                )
            )
            return future
        try:
            future = self._executors[workspace].submit(
                self._attempt, running, endpoint, inputs, deadline
            )
        except RuntimeError:
            self._release(workspace)
            raise MlflowException("This failover group is closed.") from None
        future.add_done_callback(lambda _: self._release(workspace))
        return future

    def predict(self, endpoint: str, inputs: dict[str, Any] | None = None) -> DatabricksEndpoint:
        """
        Query a serving endpoint, in the first workspace of the group that answers.

        Args:
            endpoint: The name of the serving endpoint. It is the same in every workspace.
            inputs: A dictionary containing the model inputs to query.

        Returns:
            A :py:class:`DatabricksEndpoint` object containing the query response.
        """
        if self._closed:
            raise MlflowException("This failover group is closed.")
        with self._lock:
            steps, orders = self._plan(endpoint)
            self._note_active(steps, orders)
        if not steps:
            raise FailoverError(
                f"Can't query '{endpoint}': every workspace of the group is disabled.", []
            )
        if hasattr(self._transport, "warm"):
            self._transport.warm(endpoint)

        attempts = _Attempts(endpoint)
        deadline = time.monotonic() + self.timeout
        running: dict[concurrent.futures.Future, _Running] = {}
        next_index = 0
        last_started = 0.0
        # A workspace rejected the request while an earlier one was still working on it.
        rejection: Exception | None = None

        def start_next() -> None:
            nonlocal next_index, last_started
            attempt = _Running(next_index, steps[next_index], time.monotonic())
            running[self._submit(attempt, endpoint, inputs or {}, deadline)] = attempt
            last_started = attempt.submitted
            next_index += 1

        def next_start_time() -> float | None:
            if (
                rejection is None
                and next_index < len(steps)
                and steps[next_index].start_after_seconds is not None
            ):
                return last_started + steps[next_index].start_after_seconds
            return None

        def next_slow_time(now: float) -> float | None:
            # An attempt that was not sent yet is looked at again after its wait.
            times = [
                (other.sent or now) + other.step.slow_after_seconds
                for other in running.values()
                if not other.slow and other.step.slow_after_seconds is not None
            ]
            return min(times, default=None)

        def mark_slow(now: float) -> None:
            for other in running.values():
                wait = other.step.slow_after_seconds
                if not other.slow and wait is not None and other.sent and now - other.sent >= wait:
                    other.slow = True
                    self._record(attempts, other, "slow", None, None, now)

        def end(winner: int | None, now: float) -> None:
            mark_slow(now)
            for future, other in running.items():
                # An attempt that was never sent says nothing about its workspace.
                overtaken = winner is not None and other.index < winner and other.sent
                self._record(
                    attempts, other, "overtaken" if overtaken else "ignored", None, None, now
                )
                future.cancel()

        start_next()
        while True:
            now = time.monotonic()
            wake = min(
                deadline,
                next_start_time() or deadline,
                next_slow_time(now) or deadline,
            )
            done, _ = concurrent.futures.wait(
                running,
                timeout=max(wake - now, 0),
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            for future in sorted(done, key=lambda f: running[f].index):
                attempt = running.pop(future)
                now = time.monotonic()
                try:
                    result = future.result()
                except _NotReady as e:
                    self._record(attempts, attempt, "ignored", None, e, now)
                    self._log_not_ready(attempt.step.workspace, e, now)
                except _TimedOut as e:
                    # Only blame a workspace that had a fair share of the time to answer.
                    fair = attempt.sent is not None and now - attempt.sent >= self.timeout / 2
                    self._record(attempts, attempt, "failed" if fair else "ignored", None, e, now)
                except _AttemptError as e:
                    self._record(attempts, attempt, "failed", e.status_code, e, now)
                except Exception as e:
                    self._record(
                        attempts, attempt, "failed", getattr(e, "status_code", None), e, now
                    )
                    if any(other.index < attempt.index for other in running.values()):
                        # An earlier workspace is still working on the call and may answer.
                        rejection = rejection or e
                        continue
                    # The request itself is the problem, so no other workspace is asked.
                    end(None, now)
                    raise
                else:
                    self._record(attempts, attempt, "succeeded", 200, None, now)
                    end(attempt.index, now)
                    return DatabricksEndpoint(result)

            now = time.monotonic()
            if now >= deadline:
                for future, other in running.items():
                    fair = other.sent is not None and now - other.sent >= self.timeout / 2
                    error = TimeoutError(f"No answer within {self.timeout} s") if fair else None
                    self._record(attempts, other, "failed" if fair else "ignored", None, error, now)
                    future.cancel()
                if rejection is not None:
                    raise rejection
                raise FailoverError(
                    f"No workspace answered the query to '{endpoint}' within {self.timeout} s. "
                    f"Attempts: {self._describe(attempts.items)}",
                    attempts.items,
                )
            mark_slow(now)
            if rejection is not None:
                if not running:
                    raise rejection
            elif next_index < len(steps):
                start_at = next_start_time()
                if not running:
                    start_next()
                elif start_at is not None and now >= start_at:
                    allow_start = steps[next_index].allow_start
                    if allow_start is None or self._moved_on(running.values()) or allow_start():
                        start_next()
                    else:
                        # Not allowed to start early. Ask again after another wait.
                        last_started = now
            elif not running:
                raise FailoverError(
                    f"Every workspace failed the query to '{endpoint}'. "
                    f"Attempts: {self._describe(attempts.items)}",
                    attempts.items,
                )

    @staticmethod
    def _describe(attempts: list[Attempt]) -> str:
        return "; ".join(
            f"{a.workspace}: {a.result}"
            + (f" {a.status_code}" if a.status_code else "")
            + (f" ({a.error})" if a.error else "")
            for a in attempts
        )

    def reset(self) -> None:
        """Every strategy forgets what it remembers. This is a manual fail back."""
        self._reset(cause=None)

    def _reset(self, cause: str | None) -> None:
        for strategy in self._strategies:
            strategy.reset()
        with self._lock:
            self._reset_cause = cause
            self._note_active(*self._plan(None))

    def close(self) -> None:
        """Stop background work. The group can't be used after this."""
        with self._lock:
            self._closed = True
        for strategy in self._strategies:
            strategy.close()
        if hasattr(self._transport, "close"):
            self._transport.close()
        # Calls that are running may still finish. New attempts are refused.
        for executor in self._executors.values():
            executor.shutdown(wait=False)
        self._events.shutdown(wait=False)


@dataclass
class _Attempts:
    endpoint: str
    items: list[Attempt] = field(default_factory=list)
