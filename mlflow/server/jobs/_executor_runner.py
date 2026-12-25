"""Executor-engine job runner.

Launched in place of the Huey ``_job_runner`` when
``MLFLOW_SERVER_JOB_EXECUTION_ENGINE=executor``. A scheduler loop claims PENDING jobs from the
job store and runs each in its own worker thread through the ``AbstractJobExecutor`` backend the
job was assigned at submission (``LocalJobExecutor`` by default; custom scorer jobs can be routed
to a separate backend), then records the terminal state back to the store.

Concurrency is bounded per job function by a semaphore sized to that function's ``max_workers``,
so one job type cannot starve another and the scheduler thread never blocks on a running job.
Each tick also forwards store-side cancellations to the executor for in-flight jobs. On startup the
runner recovers jobs left unfinished by a previous server generation.

Only job execution moves to the executor framework here. Periodic tasks (e.g. the online scoring
scheduler) still run on Huey via ``_launch_periodic_tasks_consumer``.
"""

import json
import logging
import os
import random
import sys
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable

from mlflow.entities._job import Job
from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_GATEWAY_URI,
    MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.constants import (
    INVOKE_ISSUE_DETECTION_JOB_NAME,
    ISSUE_DETECTION_WORKER_STOPPED,
    SCHEDULED_ISSUE_DETECTION_JOB_NAME,
)
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE, ErrorCode
from mlflow.server.constants import (
    BACKEND_STORE_URI_ENV_VAR,
    MLFLOW_SERVER_UP_TIME,
)
from mlflow.server.jobs.executor import (
    _MIN_JOB_LEASE_TTL,
    EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE,
    AbstractJobExecutor,
    JobExecutionContext,
    JobResult,
)
from mlflow.server.jobs.executor_registry import (
    _get_configured_backend_names,
    get_executor_registry,
)
from mlflow.server.jobs.lock_manager import JobLock, JobLockManager
from mlflow.store.jobs.abstract_store import AbstractJobStore, JobUpdateStatus
from mlflow.utils.workspace_context import ServerWorkspaceContext

# Use an explicit logger name rather than __name__: this module is launched as
# ``python -m mlflow.server.jobs._executor_runner``, where __name__ is "__main__" and would
# fall outside the "mlflow" logger hierarchy, so its logs would miss MLflow's log handler.
_logger = logging.getLogger("mlflow.server.jobs._executor_runner")

# How long the scheduler sleeps between ticks (workers run in the background between ticks).
_POLL_INTERVAL = 1.0
# On shutdown, how long to wait for each in-flight worker before stopping the executor.
_SHUTDOWN_JOIN_TIMEOUT = 5.0

# How many times a running job's lease is renewed per lease TTL: the renew interval is the TTL
# divided by this, so the lease is refreshed well before it expires. The interval is floored so a
# short TTL cannot drive a busy renew loop.
_LEASE_RENEWALS_PER_TTL = 3.0
_MIN_LEASE_RENEW_INTERVAL = 0.2
# Smallest lease TTL the executor accepts: the TTL at which the floored interval still fits the
# designed renewals-per-TTL (i.e. _MIN_LEASE_RENEW_INTERVAL * _LEASE_RENEWALS_PER_TTL, written as a
# literal to avoid float rounding rejecting the exact boundary). The scheduler rejects a configured
# TTL below this at startup, so the renew interval is always strictly below the TTL (the floor
# never reaches it) — no near-zero busy loop and no renewal that first fires after the lease has
# already expired.


class _UnschedulableJob(Exception):
    """A permanent reason a claimed job can never run (e.g. its params or lock key are malformed).

    Raised so the scheduler can fail exactly this case terminally and let any other (transient)
    error propagate, rather than catching broadly.
    """


class _LeaseRenewer:
    """Keeps a running job's lease alive until the job finishes.

    ``claim_job`` sets an initial lease when it moves a job to RUNNING. A job that runs longer than
    the lease TTL would otherwise look abandoned to stale-job recovery, so while the job runs this
    renews the lease on a daemon thread and stops as soon as the job returns. Used as a context
    manager wrapping both ``submit_job`` and ``wait_for_job``, so the renewal also covers any
    long synchronous setup ``submit_job`` performs (e.g. installing the job's environment).
    """

    def __init__(
        self,
        job_store: AbstractJobStore,
        job_id: str,
        lease_duration: float,
        workspace: str | None,
    ) -> None:
        self._job_store = job_store
        self._job_id = job_id
        self._lease_duration = lease_duration
        # The renewer runs on its own thread, which does not inherit the worker's workspace
        # ContextVar. Rebind it here so the workspace-aware store resolves the right tenant;
        # without it renew_job_lease would raise "Active workspace is required" on every tick.
        self._workspace = workspace
        # Renew at TTL/N, floored so a short TTL cannot drive a busy loop. The scheduler validates
        # the configured TTL is >= _MIN_JOB_LEASE_TTL at startup, so this interval is always
        # strictly below the lease (the floor never reaches the TTL) and fires before it expires.
        self._interval = max(lease_duration / _LEASE_RENEWALS_PER_TTL, _MIN_LEASE_RENEW_INTERVAL)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._renew_until_stopped,
            name=f"mlflow-job-lease-renewer-{job_id}",
            daemon=True,
        )

    def _renew_until_stopped(self) -> None:
        # Event.wait returns True once stopped and False on each timeout; renew on timeout.
        with ServerWorkspaceContext(self._workspace):
            while not self._stop.wait(self._interval):
                try:
                    status = self._job_store.renew_job_lease(self._job_id, self._lease_duration)
                except Exception:
                    # A transient store error must not silently kill renewal: log and retry on the
                    # next tick so the lease keeps being refreshed while the job runs.
                    _logger.exception("Failed to renew lease for job %s; will retry", self._job_id)
                    continue
                if status != JobUpdateStatus.APPLIED:
                    # The job row is no longer renewable (finalized or reset elsewhere); stop.
                    return

    def __enter__(self) -> "_LeaseRenewer":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        # `_stop.set()` wakes the thread immediately even mid-interval, so it only needs time to
        # finish an in-flight renew call — bound that by the fixed shutdown budget, not the
        # (possibly large) renewal interval, so a big TTL can't stretch shutdown.
        self._thread.join(timeout=_SHUTDOWN_JOIN_TIMEOUT)
        if self._thread.is_alive():
            # A renew call is wedged (e.g. a hung store); the daemon thread will not block process
            # exit, but surface it rather than leaking silently.
            _logger.warning(
                "Lease renewer for job %s did not stop within the join budget", self._job_id
            )


def _select_executors() -> dict[str, AbstractJobExecutor]:
    """Resolve every configured executor backend, keyed by backend name.

    That is the default backend plus, when it differs, the backend custom scorer jobs are routed to
    (``MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND``). The default backend is always included.
    """
    registry = get_executor_registry()
    return {name: registry.get(name) for name in _get_configured_backend_names()}


def _job_backend(job: Job) -> str:
    """The executor backend a job runs on: the one assigned at submission, else the default.

    Jobs submitted on the Huey engine, or before per-job backends were recorded, have no assigned
    backend and run on the default.
    """
    return job.executor_backend or MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get()


def _unserved_backend_message(backend: str, served: dict[str, AbstractJobExecutor]) -> str:
    served_names = ", ".join(repr(name) for name in sorted(served))
    return (
        f"Job was submitted to executor backend {backend!r} but this runner serves {served_names}."
    )


def _build_execution_context(job: Job) -> JobExecutionContext:
    workspace = job.workspace if MLFLOW_ENABLE_WORKSPACES.get() else None
    # Jobs get the backend store URI (the DB), not MLFLOW_TRACKING_URI. The runner is launched with
    # MLFLOW_TRACKING_URI set to the server's own HTTP URI, but a job can't authenticate to the
    # tracking API over HTTP (its only credential, the internal token, is gateway-only), and jobs
    # do privileged work directly against the store anyway — scorer jobs already call
    # _get_tracking_store(), which flips tracking to the DB. Gateway routing still needs the HTTP
    # URI, so it travels separately as MLFLOW_GATEWAY_URI.
    return JobExecutionContext(
        job_id=job.job_id,
        tracking_uri=os.environ.get(BACKEND_STORE_URI_ENV_VAR),
        gateway_uri=MLFLOW_GATEWAY_URI.get(),
        workspace=workspace,
    )


def _record_result(
    job_store: AbstractJobStore,
    job_id: str,
    job_name: str,
    result: JobResult,
    on_transient_release: Callable[[], bool] | None = None,
) -> int | None:
    """Map an executor ``JobResult`` onto the terminal job-store transition.

    Returns the ``retry_count`` when a transient error re-pended the job for retry, or ``None``
    otherwise, mirroring the outcome handling in the Huey ``_exec_job`` path. The retry backoff is
    enforced by the store (it stamps ``next_attempt_at`` and the claim query withholds the job
    until it is due), so this return value is informational here and does not drive a local wait.

    ``on_transient_release`` (when given) releases the exclusivity lock and returns whether it
    succeeded. It is called BEFORE the transient ``RUNNING -> PENDING`` re-pend so another replica
    cannot claim the re-pended row while this worker still holds the lock. If it returns False the
    job is NOT re-pended (leaving the row for recovery), since publishing a retry behind a
    still-held lock would strand whoever re-claims it.
    """
    # If the job was canceled after it was claimed, it still ran to completion (or was killed by
    # a forwarded cancel), but the cancel already finalized the row. Recording a terminal result
    # now would raise an invalid-transition error and log a scary traceback for a normal user
    # action, so skip it.
    if job_store.get_job(job_id).status == JobStatus.CANCELED:
        return None

    if result.status == JobStatus.SUCCEEDED:
        job_store.report_job_result(job_id, JobStatus.SUCCEEDED, result=result.result)
    elif result.status == JobStatus.TIMEOUT:
        job_store.report_job_result(job_id, JobStatus.TIMEOUT, error_message=result.error_message)
    elif result.status == JobStatus.CANCELED:
        # The executor reported the job as canceled while the store row is not CANCELED (a row
        # canceled through the store is already handled by the early return above). Record the
        # terminal CANCELED state so the claimed row is not left RUNNING forever. Tolerate a
        # concurrent store cancel that finalized the row between the check above and here.
        try:
            job_store.report_job_result(job_id, JobStatus.CANCELED)
        except MlflowException:
            if job_store.get_job(job_id).status != JobStatus.CANCELED:
                raise
    elif result.is_transient_error:
        # A transient error resets the job to PENDING (non-terminal) so a later poll can
        # re-claim it, so this cannot go through report_job_result. Release the exclusivity lock
        # first so the re-pended PENDING row does not keep holding it: the row is then cleanly
        # re-claimable and the re-claiming run acquires the lock fresh (a full staleness budget).
        # If release fails, do not re-pend -- leave the row for recovery.
        if on_transient_release is not None and not on_transient_release():
            _logger.error(
                "Could not release exclusive lock before retrying job %s; leaving it for recovery",
                job_id,
            )
            return None
        return job_store.retry_or_fail_job(job_id, result.error_message or "")
    else:
        _logger.error(f"Job {job_id} ({job_name}) failed with error: {result.error_message}")
        job_store.report_job_result(
            job_id, JobStatus.FAILED, error_message=result.error_message or ""
        )
    return None


def _execute_claimed_job(
    job_store: AbstractJobStore,
    executor: AbstractJobExecutor,
    job: Job,
    on_submitted: Callable[[], None] | None = None,
    lease_duration: float | None = None,
    workspace: str | None = None,
    on_transient_release: Callable[[], bool] | None = None,
) -> int | None:
    """Execute a job that has already been claimed (moved to RUNNING) and record its result.

    ``on_submitted`` is invoked right after the job reaches the executor, so the scheduler can
    start forwarding cancellations only once there is a backend job to cancel.

    While the job runs, its lease is renewed in the background (when ``lease_duration`` is set) so
    a long-running job is not treated as abandoned by stale-job recovery.

    Returns the ``retry_count`` when a transient error re-pended the job, or ``None`` otherwise.
    The exclusivity lock is released at the re-pend via ``on_transient_release``; the retry backoff
    itself is enforced by the store (``next_attempt_at``), not by the caller of this function.
    """
    from mlflow.server.jobs.utils import (
        _finalize_issue_detection_job,
        _load_function,
        get_job_fn_fullname,
    )

    fn_fullname = get_job_fn_fullname(job.job_name)
    function = _load_function(fn_fullname)
    python_env = function._job_fn_metadata.python_env
    params = json.loads(job.params)
    context = _build_execution_context(job)

    # A cancellation that arrived after the claim but before submission can't be forwarded to the
    # executor (there is no backend job yet). Check the store here so such a job is not started at
    # all; the row is already terminal CANCELED, so there is nothing to record.
    if job_store.get_job(job.job_id).status == JobStatus.CANCELED:
        _finalize_issue_detection_job(job_store, job.job_id, job.job_name)
        return None

    backend = _job_backend(job)
    _logger.info(f"Executor engine running job {job.job_id} ({job.job_name}) on backend {backend}")

    # Renew the lease across both submission and the wait, starting BEFORE submission. submit_job
    # can do long synchronous setup (e.g. installing a job's environment) that outlasts the lease
    # TTL, which would let stale-job recovery reclaim healthy work; renewing from here covers it.
    # Starting the renewer first also keeps the submit/wait contract intact: if the renewer thread
    # fails to start, it fails before submission, so there is never a submit_job without a paired
    # wait_for_job.
    lease_renewer = (
        _LeaseRenewer(job_store, job.job_id, lease_duration, workspace)
        if lease_duration is not None
        else nullcontext()
    )
    with lease_renewer:
        # Contract: every submit_job pairs with exactly one wait_for_job.
        executor.submit_job(
            job_id=job.job_id,
            job_name=job.job_name,
            fn_fullname=fn_fullname,
            params=params,
            context=context,
            python_env=python_env,
            timeout=job.timeout,
        )
        if on_submitted is not None:
            on_submitted()
        result = executor.wait_for_job(job.job_id)
    _logger.info(f"Executor engine job {job.job_id} finished with status {result.status.value}")
    try:
        return _record_result(
            job_store, job.job_id, job.job_name, result, on_transient_release=on_transient_release
        )
    finally:
        _finalize_issue_detection_job(job_store, job.job_id, job.job_name)


def _max_workers_for(job_name: str) -> int:
    """Concurrency limit for a job function, from its ``@job(max_workers=...)`` metadata."""
    from mlflow.server.jobs.utils import _load_function, get_job_fn_fullname

    max_workers = _load_function(get_job_fn_fullname(job_name))._job_fn_metadata.max_workers
    return max(1, max_workers or 1)


@dataclass
class _InFlightJob:
    """Bookkeeping for backend work, including work whose monitoring thread failed."""

    workspace: str | None
    thread: threading.Thread | None
    # The executor running this job (the backend it was assigned at submission), so cancellations
    # are forwarded to the right backend.
    executor: AbstractJobExecutor
    # Set once the job has reached the executor. Cancellation is forwarded only after this, since
    # there is no backend job to cancel before submission.
    submitted: bool = False
    # Set once a store-side cancellation has been successfully forwarded to the executor, so it is
    # forwarded at most once (AbstractJobExecutor.cancel_job is not required to be idempotent).
    cancel_forwarded: bool = False
    monitoring_failed: bool = False
    shutdown_confirmed: bool = False
    # The exclusive lock this job holds while it runs, released when the worker finishes. None for
    # a non-exclusive job.
    job_lock: JobLock | None = None


class _JobScheduler:
    """Non-blocking scheduler for the executor engine.

    Each ``tick()`` (1) forwards store-side cancellations to the executor for in-flight jobs, then
    (2) claims PENDING jobs it has capacity for and runs each in a worker thread. A per-``job_name``
    semaphore sized to that function's ``max_workers`` bounds how many jobs of a given type run at
    once (a process-wide budget per job type, matching the Huey engine's per-function pool), so the
    scheduler thread never blocks on a running job.

    Worker threads re-enter the job's workspace with ``ServerWorkspaceContext``, which binds only
    the thread-local request ContextVar. ``WorkspaceContext`` must not be used here: it also mutates
    the process-global ``MLFLOW_WORKSPACE`` env, which concurrent workers in different workspaces
    would race on. The store resolves the ContextVar first (see ``get_request_workspace``).

    Each claimed job runs on the executor backend it was assigned at submission (see
    ``_job_backend``). ``executors`` maps backend name to executor; when omitted, ``executor``
    serves the default backend alone. A job assigned a backend this scheduler does not serve is
    failed closed.
    """

    def __init__(
        self,
        job_store: AbstractJobStore,
        executor: AbstractJobExecutor,
        lease_duration: float | None,
        executors: dict[str, AbstractJobExecutor] | None = None,
    ) -> None:
        if lease_duration is not None and lease_duration < _MIN_JOB_LEASE_TTL:
            raise MlflowException(
                f"The job lease TTL must be at least {_MIN_JOB_LEASE_TTL} seconds so a running "
                "job's "
                f"lease can be renewed before it expires, but got {lease_duration}. Set "
                f"MLFLOW_SERVER_JOB_LEASE_TTL to a larger value."
            )
        self._job_store = job_store
        self._executors = (
            dict(executors) if executors else {MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get(): executor}
        )
        self._lease_duration = lease_duration
        # Coordinates exclusive-job locks (job_locks table) so that, across replicas, only one
        # job per exclusive key runs at a time.
        self._lock_manager = JobLockManager(job_store)
        # One semaphore per job_name (value = that function's max_workers).
        self._slots: dict[str, threading.Semaphore] = {}
        self._slots_lock = threading.Lock()
        # job_id -> _InFlightJob, for the cancel sweep and shutdown join. Guarded by
        # _in_flight_lock.
        self._in_flight: dict[str, _InFlightJob] = {}
        self._in_flight_lock = threading.Lock()

    def _slot_for(self, job_name: str) -> threading.Semaphore:
        with self._slots_lock:
            sem = self._slots.get(job_name)
        if sem is not None:
            return sem
        # Resolve max_workers (which may import the job module) before taking the lock, so the
        # import runs outside the lock's critical section. This is a no-op under the single
        # scheduler thread today, but keeps the hold time minimal if the scheduler ever runs
        # multi-threaded.
        max_workers = _max_workers_for(job_name)
        with self._slots_lock:
            return self._slots.setdefault(job_name, threading.Semaphore(max_workers))

    def _mark_submitted(self, job_id: str) -> None:
        with self._in_flight_lock:
            if (handle := self._in_flight.get(job_id)) is not None:
                handle.submitted = True

    def _exclusive_lock_key(self, job: Job, workspace: str | None) -> str | None:
        """Return the exclusive lock key for a job, or None if the job is not exclusive.

        Uses the shared ``_compute_job_lock_key`` so the executor and Huey engines derive the same
        key from a job's ``@job(exclusive=...)`` metadata.
        """
        from mlflow.server.jobs.utils import (
            _compute_job_lock_key,
            _load_function,
            get_job_fn_fullname,
        )

        exclusive = _load_function(get_job_fn_fullname(job.job_name))._job_fn_metadata.exclusive
        if not exclusive:
            return None
        try:
            params = json.loads(job.params)
        except (json.JSONDecodeError, TypeError) as e:
            # Malformed params can never yield a lock key, so this job can never be scheduled.
            raise _UnschedulableJob(f"job {job.job_id} has invalid params") from e
        return _compute_job_lock_key(job.job_name, params, exclusive, workspace)

    def _release_lock(self, job_lock: JobLock | None) -> None:
        if job_lock is None:
            return
        try:
            self._lock_manager.release_exclusive_lock(job_lock)
        except Exception:
            # Best effort: a lock left behind is reclaimed once it goes stale (an exclusive job
            # always has a timeout), so a failed release cannot wedge the key permanently.
            _logger.exception("Failed to release exclusive lock %s", job_lock.lock_key)

    def tick(self) -> int:
        """Run one scheduler iteration. Returns the number of jobs newly scheduled."""
        from mlflow.server.jobs.utils import _for_each_pending_detection_reconciliation

        _for_each_pending_detection_reconciliation(
            self._job_store, self._track_cancellation_recovery
        )
        self._forward_cancellations()
        return self._schedule_pending()

    def _track_cancellation_recovery(self, job: Job, workspace: str | None) -> None:
        if (executor := self._executors.get(_job_backend(job))) is None:
            _logger.error("Cannot reconcile canceled job %s: its backend is not served", job.job_id)
            return
        with self._in_flight_lock:
            self._in_flight.setdefault(
                job.job_id,
                _InFlightJob(
                    workspace=workspace,
                    thread=None,
                    executor=executor,
                    submitted=True,
                    monitoring_failed=True,
                    shutdown_confirmed=bool(
                        (job.status_details or {}).get(ISSUE_DETECTION_WORKER_STOPPED)
                    ),
                ),
            )

    def _forward_cancellations(self) -> None:
        with self._in_flight_lock:
            snapshot = list(self._in_flight.items())
        for job_id, handle in snapshot:
            # Only forward once the job has reached the executor and not already forwarded. Before
            # submission there is no backend job to cancel; the worker's own pre-submit check
            # (see _execute_claimed_job) handles a cancel that arrives in that window.
            if not handle.submitted or (handle.cancel_forwarded and not handle.monitoring_failed):
                continue
            try:
                with ServerWorkspaceContext(handle.workspace):
                    job = self._job_store.get_job(job_id)
                    canceled = job.status == JobStatus.CANCELED
            except Exception:
                _logger.exception("Failed to check cancellation state for job %s", job_id)
                continue
            if not canceled and not (
                handle.monitoring_failed and JobStatus.is_finalized(job.status)
            ):
                continue
            try:
                # Stop the still-running job so it cannot keep performing side effects after the
                # caller cancelled it. The worker's wait_for_job then returns and _record_result
                # skips the already-CANCELED row.
                if canceled and not handle.cancel_forwarded and not handle.shutdown_confirmed:
                    handle.executor.cancel_job(job_id)
                    with self._in_flight_lock:
                        handle.cancel_forwarded = True
                if handle.monitoring_failed:
                    if not handle.shutdown_confirmed:
                        results = handle.executor.recover_jobs([job_id])
                        if not any(
                            result.job_id == job_id and result.action in ("requeue", "fail")
                            for result in results
                        ):
                            continue
                        handle.shutdown_confirmed = True
                    from mlflow.server.jobs.utils import (
                        _finalize_issue_detection_job,
                        _local_issue_detection_worker_stopped,
                    )

                    with ServerWorkspaceContext(handle.workspace):
                        job = self._job_store.get_job(job_id)
                        if not _local_issue_detection_worker_stopped(job):
                            continue
                        self._release_lock(handle.job_lock)
                        handle.job_lock = None
                        if not _finalize_issue_detection_job(self._job_store, job_id, job.job_name):
                            continue
                    with self._in_flight_lock:
                        self._in_flight.pop(job_id, None)
                    self._release_lock(handle.job_lock)
                    continue
            except Exception:
                # Retry cancellation until forwarded, then retry recovery until shutdown is
                # confirmed. A failed monitor must not strand the canceled run.
                _logger.exception(
                    "Failed to stop or reconcile canceled job %s; retrying next tick", job_id
                )
                continue

    def _schedule_pending(self) -> int:
        from mlflow.server.jobs.utils import _workspace_contexts_for_recovery

        # Randomize the per-workspace order so a fixed (e.g. alphabetical) order can't let the
        # earliest workspaces consistently claim the max_workers slots and starve the rest.
        #
        # TODO: with workspaces enabled, _workspace_contexts_for_recovery() returns every defined
        # workspace, and the loop below runs one list_jobs(status=PENDING) query per workspace on
        # every tick (~1s) even when most have nothing pending — cost scales with total workspaces,
        # not active ones. To make it scale with active workspaces instead:
        #   1. add an AbstractJobStore method that returns, in a single cross-workspace query, the
        #      distinct workspaces that currently have PENDING jobs (the workspace-aware store
        #      filters by the active workspace today, so this query must not be workspace-scoped);
        #   2. have the scheduler iterate only those workspaces here instead of all of them;
        #   3. cover it with workspace-aware tests (see the jobs store's workspace test module).
        # Left as a follow-up since the per-tick cost only becomes material at multi-tenant scale.
        workspace_contexts = list(_workspace_contexts_for_recovery())
        random.shuffle(workspace_contexts)
        scheduled = 0
        for workspace_ctx in workspace_contexts:
            with workspace_ctx as workspace:
                for job in list(self._job_store.list_jobs(statuses=[JobStatus.PENDING])):
                    with self._in_flight_lock:
                        already_in_flight = job.job_id in self._in_flight
                    if already_in_flight:
                        # A prior worker for this job is still finishing (executing, or re-pending a
                        # transient failure). Skip it so this replica does not double-claim it while
                        # that worker still holds it.
                        continue
                    try:
                        sem = self._slot_for(job.job_name)
                    except Exception as exc:
                        # The function backing this job cannot be resolved (e.g. it was renamed or
                        # removed across an upgrade). Fail it, matching the old serial path, so it
                        # reaches a terminal state instead of staying PENDING and re-logging on
                        # every tick.
                        self._fail_unschedulable_job(job, workspace, exc)
                        continue
                    if not sem.acquire(blocking=False):
                        # This job type is already at max_workers; leave it PENDING for a
                        # later tick, once a slot frees.
                        continue
                    # Compute the exclusive key (if any) before claiming. Only a permanent
                    # (unschedulable) failure fails the job here; any other error propagates to the
                    # tick handler so a transient issue is retried rather than silently failing it.
                    try:
                        lock_key = self._exclusive_lock_key(job, workspace)
                    except _UnschedulableJob as exc:
                        sem.release()
                        self._fail_unschedulable_job(job, workspace, exc)
                        continue
                    try:
                        claimed = (
                            self._job_store.claim_job(job.job_id, self._lease_duration)
                            == JobUpdateStatus.APPLIED
                        )
                    except Exception:
                        sem.release()
                        _logger.exception("Failed to claim job %s", job.job_id)
                        continue
                    if not claimed:
                        # A concurrent worker claimed it first, or its status changed.
                        sem.release()
                        continue
                    backend = _job_backend(job)
                    job_executor = self._executors.get(backend)
                    if job_executor is None:
                        # Fail closed rather than run the job on a backend it was not assigned to
                        # (e.g. the backends were reconfigured after it was submitted). It is failed
                        # before any backend work is submitted, so there is nothing to cancel.
                        sem.release()
                        self._fail_claimed_job(
                            job.job_id,
                            workspace,
                            _unserved_backend_message(backend, self._executors),
                        )
                        continue
                    # Acquire the exclusive lock AFTER claiming, so the lock always references a
                    # RUNNING job. A lock on a still-PENDING job is treated as stale (and stealable)
                    # by other replicas, so acquiring before the claim would let a second same-key
                    # job steal it and run too. The job is RUNNING now, so if we do not run it we
                    # cancel or fail it rather than leave it stranded.
                    job_lock = None
                    if lock_key is not None:
                        try:
                            job_lock = self._lock_manager.acquire_exclusive_lock(
                                lock_key, job.job_id
                            )
                        except Exception:
                            # Do not fail the job on an infrastructure error (a store hiccup, or a
                            # leftover same-job lock from a crashed prior attempt that is not yet
                            # stale). Leave the claimed row: its lease is not renewed, so recovery
                            # reclaims it, and the leftover lock frees once it goes stale.
                            sem.release()
                            _logger.exception(
                                "Could not acquire exclusive lock for job %s; leaving it for "
                                "recovery",
                                job.job_id,
                            )
                            continue
                        if job_lock is None:
                            # Another running job holds this exclusivity key. Cancel this claimed
                            # job without submitting backend work; if the work is still needed, the
                            # next scheduler discovery cycle creates a fresh PENDING job.
                            sem.release()
                            self._cancel_exclusivity_conflict(job, lock_key)
                            continue
                    try:
                        started = self._start_worker(job, workspace, sem, job_lock, job_executor)
                    except Exception:
                        # _start_worker owns releasing the slot and lock on the failure paths it
                        # handles; this guards the unexpected case so neither leaks if it raises.
                        sem.release()
                        self._release_lock(job_lock)
                        _logger.exception("Failed to start worker for job %s", job.job_id)
                        continue
                    if started:
                        scheduled += 1
        return scheduled

    def _cancel_exclusivity_conflict(self, job: Job, lock_key: str) -> None:
        """Cancel a just-claimed job whose exclusivity key is held by another running job.

        Cancellation is terminal and does NOT requeue or preserve the work item; correctness
        depends on the scheduler's level-triggered discovery recreating a fresh PENDING job later
        if the work is still needed. The job was claimed (RUNNING) but no backend work
        was submitted on this attempt. A recovered job may already own a detection run from its
        earlier attempt, whose backend recovery stopped. Runs inside the caller's workspace context.
        """
        from mlflow.server.jobs.utils import _finalize_issue_detection_job

        _logger.info("Skipping job %s - exclusive lock %s already held", job.job_id, lock_key)
        try:
            try:
                self._job_store.cancel_job(job.job_id)
            finally:
                _finalize_issue_detection_job(self._job_store, job.job_id, job.job_name)
        except Exception:
            # Do not represent a store hiccup as a job failure. Leave the claimed row: nothing
            # renews its lease (no worker started), so recovery reclaims it and a later attempt
            # cancels or runs it.
            _logger.exception(
                "Could not cancel job %s on exclusivity conflict; leaving it for recovery",
                job.job_id,
            )

    def _fail_claimed_job(self, job_id: str, workspace: str | None, error: str) -> None:
        """Transition a claimed (RUNNING) job to FAILED, retrying once on a transient store error.

        A claimed job left RUNNING with no worker is only reclaimable by startup recovery, so a
        transient store failure on the first attempt should not strand it there. The managed
        session surfaces a transient DB error as ``MlflowException`` with
        ``error_code == TEMPORARILY_UNAVAILABLE``; that is retried once. Anything else — an invalid
        transition (the row is no longer RUNNING) or any other error — won't succeed on a retry, so
        it is logged once and not retried.
        """
        from mlflow.server.jobs.utils import _finalize_issue_detection_job

        temporarily_unavailable = ErrorCode.Name(TEMPORARILY_UNAVAILABLE)
        for attempt in (1, 2):
            try:
                with ServerWorkspaceContext(workspace):
                    try:
                        self._job_store.fail_job(job_id, error)
                    finally:
                        _finalize_issue_detection_job(self._job_store, job_id)
                return
            except MlflowException as e:
                if attempt == 1 and e.error_code == temporarily_unavailable:
                    _logger.warning("Transient store error failing job %s; retrying once", job_id)
                    continue
                _logger.exception("Could not transition job %s to FAILED", job_id)
                return
            except Exception:
                # The store wraps its errors as MlflowException; a bare exception here is
                # unexpected and not something a retry would fix, so log once and stop.
                _logger.exception("Unexpected error transitioning job %s to FAILED", job_id)
                return

    def _fail_unschedulable_job(self, job: Job, workspace: str | None, exc: Exception) -> None:
        """Claim and fail a PENDING job whose function cannot be resolved.

        ``workspace`` is the active workspace the claim runs under, so the fail targets the same
        workspace scope as the claim.
        """
        try:
            claimed = (
                self._job_store.claim_job(job.job_id, self._lease_duration)
                == JobUpdateStatus.APPLIED
            )
        except Exception:
            _logger.exception("Failed to claim unschedulable job %s", job.job_id)
            return
        if not claimed:
            return
        _logger.error("Job %s (%s) is not runnable: %r", job.job_id, job.job_name, exc)
        self._fail_claimed_job(job.job_id, workspace, repr(exc))

    def _start_worker(
        self,
        job: Job,
        workspace: str | None,
        sem: threading.Semaphore,
        job_lock: JobLock | None,
        executor: AbstractJobExecutor,
    ) -> bool:
        """Start the worker thread for a claimed job on ``executor``. Returns whether it started.

        If the thread cannot be started (e.g. the OS thread limit is hit), the claim's effects are
        undone — the slot and any exclusive lock are released and the job is failed — so nothing is
        leaked and the job does not stay RUNNING with nothing running it.
        """
        thread = threading.Thread(
            target=self._run_worker,
            args=(job, workspace, sem, executor),
            name=f"mlflow-executor-job-{job.job_id}",
            daemon=True,
        )
        with self._in_flight_lock:
            self._in_flight[job.job_id] = _InFlightJob(
                workspace=workspace, thread=thread, executor=executor, job_lock=job_lock
            )
        try:
            thread.start()
        except Exception:
            _logger.exception("Failed to start worker thread for job %s", job.job_id)
            with self._in_flight_lock:
                self._in_flight.pop(job.job_id, None)
            sem.release()
            self._release_lock(job_lock)
            self._fail_claimed_job(job.job_id, workspace, "Failed to start executor worker thread")
            return False
        return True

    def _run_worker(
        self,
        job: Job,
        workspace: str | None,
        sem: threading.Semaphore,
        executor: AbstractJobExecutor,
    ) -> None:
        needs_recovery = False
        lock_released = False

        def _release_before_retry() -> bool:
            # Release the exclusive lock at the RUNNING -> PENDING transient re-pend, before the row
            # becomes claimable again. Returns whether the release succeeded; on failure the caller
            # does not re-pend (the row is left for recovery rather than published behind our lock).
            nonlocal lock_released
            with self._in_flight_lock:
                handle = self._in_flight.get(job.job_id)
            job_lock = handle.job_lock if handle is not None else None
            if job_lock is None:
                return True
            try:
                self._lock_manager.release_exclusive_lock(job_lock)
            except Exception:
                _logger.exception(
                    "Failed to release exclusive lock before retrying job %s", job.job_id
                )
                return False
            lock_released = True
            return True

        try:
            with ServerWorkspaceContext(workspace):
                _execute_claimed_job(
                    self._job_store,
                    executor,
                    job,
                    on_submitted=lambda: self._mark_submitted(job.job_id),
                    lease_duration=self._lease_duration,
                    workspace=workspace,
                    on_transient_release=_release_before_retry,
                )
        except Exception as exc:
            with self._in_flight_lock:
                handle = self._in_flight.get(job.job_id)
                submitted = handle is not None and handle.submitted
            if submitted:
                # The failure happened after backend work was submitted, so that work may still be
                # running and its monitoring is now untrustworthy. Do NOT fail-and-release (a
                # same-key job could then start alongside it). Mark NEEDS_RECOVERY and keep the
                # lock; backend recovery later confirms termination and decides requeue/fail.
                # If the mark itself fails (a store hiccup), _mark_needs_recovery swallows it and
                # the row stays RUNNING holding its lock: that is safe here -- startup recovery
                # re-claims RUNNING orphans and reacquires the preserved lock, and the lock self-
                # heals via staleness in the meantime, so exclusivity is never permanently wedged.
                needs_recovery = True
                _logger.error(
                    "Job %s (%s) monitoring failed after submission: %r; marking NEEDS_RECOVERY",
                    job.job_id,
                    job.job_name,
                    exc,
                    exc_info=True,
                )
                self._mark_needs_recovery(job.job_id, workspace)
            else:
                # The failure happened before submission, so no backend work exists; fail it so a
                # claimed row is not left RUNNING with nothing running it.
                _logger.error(
                    "Job %s (%s) raised before submission: %r",
                    job.job_id,
                    job.job_name,
                    exc,
                    exc_info=True,
                )
                self._fail_claimed_job(job.job_id, workspace, repr(exc))
        finally:
            # No local backoff sleep here: a transiently re-pended job carries its retry deadline in
            # the store (next_attempt_at, stamped from the database clock) and the claim query holds
            # it unclaimable until that deadline passes, so the worker slot is freed immediately and
            # every replica honors the same delay. The exclusive lock was already released at the
            # re-pend.
            with self._in_flight_lock:
                handle = self._in_flight.get(job.job_id)
                if needs_recovery and job.job_name in (
                    INVOKE_ISSUE_DETECTION_JOB_NAME,
                    SCHEDULED_ISSUE_DETECTION_JOB_NAME,
                ):
                    # Keep forwarding cancellations after the monitor exits. The canceled job
                    # and its active run also let startup recovery resume this reconciliation.
                    if handle is not None:
                        handle.monitoring_failed = True
                else:
                    self._in_flight.pop(job.job_id, None)
            # Release the exclusive lock so a later same-key job can run -- EXCEPT when the job is
            # NEEDS_RECOVERY (its backend work may still be running; recovery releases it after
            # confirming termination) or it was already released at the transient re-pend above.
            if handle is not None and not needs_recovery and not lock_released:
                self._release_lock(handle.job_lock)
            sem.release()

    def _mark_needs_recovery(self, job_id: str, workspace: str | None) -> None:
        try:
            with ServerWorkspaceContext(workspace):
                self._job_store.mark_job_needs_recovery(job_id)
        except Exception:
            _logger.exception("Failed to mark job %s NEEDS_RECOVERY", job_id)

    def join(self, timeout: float | None = None) -> None:
        """Best-effort wait for in-flight workers to finish.

        ``timeout`` is a total budget across all workers, not per worker, so shutdown is bounded.
        """
        with self._in_flight_lock:
            threads = [
                handle.thread for handle in self._in_flight.values() if handle.thread is not None
            ]
        if timeout is None:
            for thread in threads:
                thread.join()
            return
        deadline = time.monotonic() + timeout
        for thread in threads:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(remaining)

    def mark_orphans_for_recovery(self) -> None:
        """Flag any still-in-flight jobs as needing recovery on shutdown.

        Workers are daemon threads: if any are still running when the process exits, their
        ``finally`` blocks may not run, leaving the store row RUNNING with nothing executing it.
        Marking those rows NEEDS_RECOVERY lets startup recovery re-queue them on the next launch.

        An orphan's exclusive lock (if any) is intentionally NOT released here, nor at startup
        recovery: a daemon worker may still be executing during this best-effort shutdown, and no
        code path clears lock rows at startup or shutdown, since a rolling restart could delete a
        lock still protecting another replica's work. The leftover lock is reclaimed through normal
        acquisition once its holder is terminal or its timeout + grace window elapses.
        """
        with self._in_flight_lock:
            orphans = [
                (job_id, handle.workspace)
                for job_id, handle in self._in_flight.items()
                if not handle.monitoring_failed
            ]
        if not orphans:
            return
        _logger.warning(
            "Shutdown cut off %d still-running job(s) before completion; marking them for "
            "recovery on the next launch: %s",
            len(orphans),
            ", ".join(job_id for job_id, _ in orphans),
        )
        for job_id, workspace in orphans:
            try:
                with ServerWorkspaceContext(workspace):
                    self._job_store.mark_job_needs_recovery(job_id)
            except Exception:
                _logger.exception("Failed to mark orphaned job %s for recovery", job_id)


def run_executor_loop(
    executor: AbstractJobExecutor,
    stop_event: threading.Event | None = None,
    poll_interval: float = _POLL_INTERVAL,
    executors: dict[str, AbstractJobExecutor] | None = None,
) -> None:
    """Run the executor claim loop until ``stop_event`` is set.

    ``executor`` is the default backend's executor. ``executors`` maps every served backend name to
    its executor (see ``_JobScheduler``); when omitted, ``executor`` serves the default backend
    alone. All executors must already be started; the caller (``main``) owns ``start_executor()`` /
    ``stop_executor()`` for each.
    """
    from mlflow.server.handlers import _get_job_store

    stop_event = stop_event or threading.Event()
    job_store = _get_job_store()
    lease_duration = executor.config.job_lease_ttl
    # Reclaim jobs left RUNNING/NEEDS_RECOVERY by a previous server generation (a crash, or a
    # shutdown that killed daemon workers) so they are re-scheduled instead of stuck. A transient
    # store error here must not crash the runner (same reasoning as the tick loop below): log it
    # and proceed to claim PENDING jobs; the next launch's recovery retries the reset.
    scheduler = _JobScheduler(job_store, executor, lease_duration, executors=executors)
    try:
        _recover_orphaned_executor_jobs(
            job_store, executor, executors=executors, scheduler=scheduler
        )
    except Exception:
        _logger.exception("Executor job recovery failed at startup; continuing.")
    try:
        while not stop_event.is_set():
            try:
                scheduled = scheduler.tick()
            except Exception:
                # The tick's store and workspace calls run outside the per-job worker. A
                # transient error here must not kill the scheduler (nothing would restart it),
                # so log it and try again on the next poll.
                _logger.exception("Executor job scheduler tick failed; continuing.")
                scheduled = 0
            if scheduled:
                _logger.debug("Executor engine scheduled %d job(s) this tick.", scheduled)
            stop_event.wait(poll_interval)
    finally:
        scheduler.join(timeout=_SHUTDOWN_JOIN_TIMEOUT)
        # Any worker still in flight after the join budget won't get to finalize its row on a
        # daemon-thread exit; flag it so the next launch's recovery re-queues it.
        scheduler.mark_orphans_for_recovery()


def _recover_orphaned_executor_jobs(
    job_store: AbstractJobStore,
    executor: AbstractJobExecutor,
    executors: dict[str, AbstractJobExecutor] | None = None,
    scheduler: _JobScheduler | None = None,
) -> None:
    """Recover jobs left unfinished by a previous server generation.

    Only jobs created before this server launch are touched, so it never races jobs submitted to
    the running server. Each job is put to the executor of the backend it was assigned (see
    ``_job_backend``; ``executors`` maps backend name to executor, defaulting to ``executor`` for
    the default backend) via ``recover_jobs``, and the returned action is honored: ``requeue``
    resets it to PENDING for the scheduler to re-claim, ``fail`` marks it FAILED, and ``reattach``
    leaves it RUNNING because the executor is still monitoring it. A job assigned a backend this
    runner does not serve is failed closed. Canceled detection jobs with active runs also go
    through backend recovery before their runs are reconciled, but are never requeued.

    A fresh local executor has no in-memory record of the previous generation's subprocesses.
    Canceled detection jobs additionally check their persisted worker identity before finalization;
    a local backend's requeue result alone is not proof that an orphan has stopped.

    This is the single-instance crash/restart recovery. Reclaiming a job whose lease expires while
    the runner is still live (a wedged worker, or another replica's jobs) is a follow-up that the
    lease primitive exists to enable once there is more than one owner.
    """
    from mlflow.server.jobs.utils import (
        _finalize_issue_detection_job,
        _for_each_pending_detection_reconciliation,
        _for_each_unfinished_job,
        _local_issue_detection_worker_stopped,
    )

    server_up_time = os.environ.get(MLFLOW_SERVER_UP_TIME)
    if server_up_time is None:
        # Set by the server that launches this runner; without it we cannot bound recovery to the
        # previous generation, so skip rather than risk resetting freshly submitted jobs.
        _logger.debug("%s is unset; skipping executor job recovery.", MLFLOW_SERVER_UP_TIME)
        return
    try:
        launch_ts = int(server_up_time)
    except ValueError:
        _logger.warning(
            "%s is not an integer (%r); skipping executor job recovery.",
            MLFLOW_SERVER_UP_TIME,
            server_up_time,
        )
        return

    # Collect the orphaned jobs first, keeping each job's workspace so the store transitions below
    # run in the right workspace context. recover_jobs itself is workspace-agnostic (it acts on
    # backend job ids), so it is called once per backend for all of that backend's orphans.
    orphaned: list[tuple[Job, str | None]] = []

    def collect(job: Job, workspace: str | None) -> None:
        if JobStatus.is_finalized(job.status) and scheduler is not None:
            scheduler._track_cancellation_recovery(job, workspace)
            return
        orphaned.append((job, workspace))

    _for_each_unfinished_job(
        job_store,
        [JobStatus.RUNNING, JobStatus.NEEDS_RECOVERY],
        launch_ts,
        collect,
    )
    _for_each_pending_detection_reconciliation(job_store, collect, launch_ts)
    if not orphaned:
        return

    served = dict(executors) if executors else {MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get(): executor}
    job_ids_by_backend: dict[str, list[str]] = {}
    for job, _ in orphaned:
        job_ids_by_backend.setdefault(_job_backend(job), []).append(job.job_id)

    recovery_by_id = {}
    for backend, job_ids in job_ids_by_backend.items():
        if (backend_executor := served.get(backend)) is None:
            continue  # Failed closed below.
        try:
            recovery_by_id.update({
                result.job_id: result for result in backend_executor.recover_jobs(job_ids)
            })
        except Exception:
            # A failure asking the executor how to recover must not strand its orphans. Fall back
            # to requeue (the reset-to-PENDING the runner did before recovery routed through the
            # executor) so the scheduler re-claims them on a later tick.
            _logger.exception(
                "recover_jobs failed for executor backend %r; requeuing its orphaned jobs", backend
            )

    for job, workspace in orphaned:
        backend = _job_backend(job)
        result = recovery_by_id.get(job.job_id)
        action = result.action if result is not None else "requeue"
        with ServerWorkspaceContext(workspace):
            # Do NOT clear the job's exclusivity lock here. Startup must not delete lock rows: in a
            # rolling restart another replica may still be protecting active work under the same
            # key. A lock left by a crashed holder is reclaimed through normal acquisition instead;
            # a recovered job reacquires its own preserved lock when it is re-claimed.
            try:
                if JobStatus.is_finalized(job.status):
                    # A cancellation is terminal in the store, but its backend may have outlived
                    # the monitoring worker. Never requeue it or end its run before shutdown.
                    if backend in served and result is not None and action in ("requeue", "fail"):
                        if _local_issue_detection_worker_stopped(job):
                            _finalize_issue_detection_job(job_store, job.job_id, job.job_name)
                    continue
                if backend not in served:
                    # Fail closed rather than requeue onto a backend the job was not assigned to.
                    job_store.fail_job(job.job_id, _unserved_backend_message(backend, served))
                elif action == "fail":
                    job_store.fail_job(
                        job.job_id,
                        result.error_message or "Executor could not recover the job.",
                    )
                elif action == "reattach":
                    # Reattach means the executor is still monitoring the job, but this runner does
                    # not yet re-establish monitoring (no in-flight entry, no lease renewer) and
                    # there is no live lease-based recovery. No in-tree executor returns reattach
                    # today; fail loudly so whoever adds a remote executor that does must wire up
                    # monitoring here rather than silently leaving a RUNNING job unmonitored.
                    raise NotImplementedError(
                        "reattach recovery is not implemented yet; the runner cannot resume "
                        f"monitoring job {job.job_id}."
                    )
                else:  # "requeue"
                    job_store.reset_job(job.job_id)
                    _logger.info(
                        "Recovered orphaned job %s (%s) to PENDING", job.job_id, job.job_name
                    )
            except Exception:
                _logger.exception("Failed to recover orphaned job %s", job.job_id)


def main() -> None:
    from mlflow.server.jobs.logging_utils import configure_logging_for_jobs
    from mlflow.server.jobs.utils import (
        _launch_periodic_tasks_consumer,
        _start_watcher_to_kill_job_runner_if_mlflow_server_dies,
    )

    configure_logging_for_jobs()
    _start_watcher_to_kill_job_runner_if_mlflow_server_dies()
    # Periodic tasks (e.g. the online scoring scheduler) still run on Huey.
    _launch_periodic_tasks_consumer()

    # Own the executor lifecycle here rather than inside the claim loop, starting and stopping each
    # configured backend (the default, plus a separate custom-scorer backend when one is set)
    # independently. Resolving and starting the executors run inside the try so any failure there
    # (the runner re-validates the backend registry independently of the parent) still triggers
    # cleanup and the exit below.
    started: list[tuple[str, AbstractJobExecutor]] = []
    fatal_exit = False
    try:
        executors = _select_executors()
        for name, executor in executors.items():
            # Recorded before starting so a backend whose start fails part way is still stopped.
            started.append((name, executor))
            executor.start_executor()
        default_backend = MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get()
        _logger.info(
            "Started executor-backed job runner "
            f"(default backend={default_backend}, backends={sorted(executors)})"
        )
        run_executor_loop(executors[default_backend], executors=executors)
    except Exception:
        # (KeyboardInterrupt/SystemExit are intentionally not caught: a clean shutdown signal
        # should propagate normally rather than be reported as an unexpected exit.)
        _logger.exception("Executor job runner exited unexpectedly; terminating process.")
        fatal_exit = True
    finally:
        # Guard each stop_executor so a failure (e.g. a half-initialized backend when
        # start_executor raised) cannot skip the others or the exit below: that exit is the only
        # thing that tears the process down, since the periodic-tasks consumer thread is
        # non-daemon. Backends that were never started are not stopped.
        for name, executor in started:
            try:
                executor.stop_executor()
            except Exception:
                _logger.exception("Failed to stop executor backend %r during shutdown.", name)
    if fatal_exit:
        # A non-daemon thread (the periodic-tasks consumer) keeps this process alive, so an
        # unhandled exit from the loop (e.g. a startup failure) would otherwise leave a live
        # process with no executor while jobs pile up PENDING. Exit at once, after stop_executor()
        # above, with a code of its own: the server stops when its runner exits with it, while a
        # SIGTERM can also mean the server is shutting down.
        # Log handlers flush on every record; os._exit skips the flush of the standard streams.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE)


if __name__ == "__main__":
    main()
