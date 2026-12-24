"""Executor-engine job runner.

Launched in place of the Huey ``_job_runner`` when
``MLFLOW_SERVER_JOB_EXECUTION_ENGINE=executor``. A scheduler loop claims PENDING jobs from the
job store and runs each in its own worker thread through the ``AbstractJobExecutor`` backend the
job was assigned at submission (``LocalJobExecutor`` by default; custom scorer jobs can be routed
to a separate backend), then records the terminal state back to the store.

Each runner admits new work up to ``max_workers`` per job type, counting adopted workloads
toward that limit. The scheduler thread does not block on running jobs. Each tick forwards
store-side cancellations and schedules recovery of jobs marked stale by periodic maintenance.

Only job execution moves to the executor framework here. Periodic tasks (e.g. the online scoring
scheduler) still run on Huey, independently of the job claim loop.
"""

import json
import logging
import math
import os
import random
import sys
import threading
import time
import uuid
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
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE, ErrorCode
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs.docker_executor import DockerJobExecutor, _UnverifiedDockerStart
from mlflow.server.jobs.executor import (
    _MIN_JOB_LEASE_TTL,
    EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE,
    AbstractJobExecutor,
    JobExecutionContext,
    JobResult,
    _JobLaunchRejected,
    _managed_submission,
    _ManagedSubmission,
    _StoppedJob,
    _UnsubmittedJobError,
)
from mlflow.server.jobs.executor_registry import (
    _get_configured_backend_names,
    get_executor_registry,
)
from mlflow.server.jobs.local_executor import LocalJobExecutor
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.store.jobs.abstract_store import JobUpdateStatus
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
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


class _UnschedulableJob(Exception):
    """A permanent reason a claimed job can never run (e.g. its params or lock key are malformed).

    Raised so the scheduler can fail exactly this case terminally and let any other (transient)
    error propagate, rather than catching broadly.
    """


class _LeaseRenewer:
    """Keeps a running job's lease alive until the job finishes.

    A claim sets an initial lease when it moves a job to RUNNING. A job that runs longer than
    the lease TTL would otherwise look abandoned to stale-job recovery, so while the job runs this
    renews the lease on a daemon thread and stops as soon as the job returns. Used as a context
    manager wrapping both ``submit_job`` and ``wait_for_job``, so the renewal also covers any
    long synchronous setup ``submit_job`` performs (e.g. installing the job's environment).
    """

    def __init__(
        self,
        job_store: SqlAlchemyJobStore,
        job_id: str,
        lease_duration: float,
        workspace: str | None,
        *,
        claim_id: str,
        recovering: bool = False,
    ) -> None:
        self._job_store = job_store
        self._job_id = job_id
        self._lease_duration = lease_duration
        self._claim_id = claim_id
        self._recovering = recovering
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
        stop_deadline = time.monotonic() + self._lease_duration if self._recovering else None
        with ServerWorkspaceContext(self._workspace):
            while not self._stop.wait(self._interval):
                lease_duration = self._lease_duration
                if stop_deadline is not None:
                    # Do not keep an unconfirmed stop owned indefinitely, even if wait hangs.
                    lease_duration = min(lease_duration, stop_deadline - time.monotonic())
                    if lease_duration <= 0:
                        return
                try:
                    status = self._job_store.renew_job_lease(
                        self._job_id,
                        lease_duration,
                        claim_id=self._claim_id,
                        recovering=self._recovering,
                    )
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


def _execute_claimed_job(
    job_store: SqlAlchemyJobStore,
    executor: AbstractJobExecutor,
    job: Job,
    *,
    claim_id: str,
    lease_duration: float,
    workspace: str | None,
    on_submitting: Callable[[], None],
    on_submitted: Callable[[], None],
) -> None:
    from mlflow.server.jobs.utils import _load_function, get_job_fn_fullname

    fn_fullname = get_job_fn_fullname(job.job_name)
    function = _load_function(fn_fullname)
    python_env = function._job_fn_metadata.python_env
    params = json.loads(job.params)
    context = _build_execution_context(job)

    # Submission can include synchronous setup, so start renewal before calling the backend.
    with _LeaseRenewer(job_store, job.job_id, lease_duration, workspace, claim_id=claim_id):
        workload_bound = type(executor) in (LocalJobExecutor, DockerJobExecutor)
        cleanup = executor._bind_stopped_cleanup(job.job_id) if workload_bound else None
        owned = job_store.owns_executor_job(job.job_id, claim_id, JobStatus.RUNNING)
        if owned and cleanup is not None:
            # A fresh execution claim proves the previous attempt was retired, even if
            # reconciliation could not observe its claim being cleared.
            cleanup()
            owned = job_store.owns_executor_job(job.job_id, claim_id, JobStatus.RUNNING)
        if not owned:
            if job_store.owns_executor_job(job.job_id, claim_id, JobStatus.CANCELED):
                job_store.finish_executor_job(
                    job.job_id, claim_id, JobStatus.CANCELED, stopped=True
                )
            return
        _logger.info(
            "Executor engine running job %s (%s) on backend %s",
            job.job_id,
            job.job_name,
            _job_backend(job),
        )
        on_submitting()
        token = _managed_submission.set(
            _ManagedSubmission(
                claim_id, lambda: job_store.guard_executor_launch(job.job_id, claim_id)
            )
            if workload_bound
            else None
        )
        try:
            executor.submit_job(
                job_id=job.job_id,
                job_name=job.job_name,
                fn_fullname=fn_fullname,
                params=params,
                context=context,
                python_env=python_env,
                timeout=job.timeout,
            )
        except _JobLaunchRejected:
            if job_store.executor_job_timed_out(job.job_id, claim_id):
                _finish_stopped_job(job_store, job.job_id, claim_id, JobStatus.TIMEOUT)
            elif job_store.owns_executor_job(job.job_id, claim_id, JobStatus.CANCELED):
                _finish_stopped_job(job_store, job.job_id, claim_id, JobStatus.CANCELED)
            return
        except _UnsubmittedJobError as exc:
            _finish_stopped_job(
                job_store, job.job_id, claim_id, JobStatus.FAILED, repr(exc.__cause__)
            )
            return
        finally:
            _managed_submission.reset(token)
        on_submitted()
        if type(executor) is DockerJobExecutor and not any(
            job_store.owns_executor_job(job.job_id, claim_id, status)
            for status in (JobStatus.RUNNING, JobStatus.CANCELED)
        ):
            # A reserved request may return after takeover. Stop only that attempt and leave
            # its evidence for the recovery owner; the old claim cannot finalize it.
            executor._bind_recovery(job.job_id, attempt_id=claim_id)()
            return
        if workload_bound:
            stopped = executor._wait_for_managed_job(job.job_id)
            assert stopped.result is not None
            if _finish_monitored_job(job_store, job.job_id, claim_id, stopped.result):
                stopped.acknowledge()
        else:
            result = executor.wait_for_job(job.job_id)
            _finish_monitored_job(job_store, job.job_id, claim_id, result)


def _finish_monitored_job(
    store: SqlAlchemyJobStore, job_id: str, claim_id: str, result: JobResult
) -> bool:
    if not JobStatus.is_finalized(result.status):
        raise MlflowException(f"Executor returned a non-terminal result for job {job_id}")
    return _finish_stopped_job(
        store,
        job_id,
        claim_id,
        result.status,
        result.result if result.status == JobStatus.SUCCEEDED else result.error_message,
        transient=result.status == JobStatus.FAILED and result.is_transient_error,
    )


def _finish_stopped_job(
    store: SqlAlchemyJobStore,
    job_id: str,
    claim_id: str,
    status: JobStatus,
    payload: str | None = None,
    *,
    transient: bool = False,
) -> bool:
    for retried in (False, True):
        try:
            outcome = store.finish_executor_job(
                job_id, claim_id, status, payload, stopped=True, transient=transient
            )
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(TEMPORARILY_UNAVAILABLE):
                raise
            if retried:
                if store.executor_job_claim_cleared(job_id):
                    return True
                raise
            _logger.warning("Transient store error finalizing job %s; retrying once", job_id)
        else:
            # A lost commit reply can leave no claim to retry. An expired or replaced
            # claim is not proof of retirement: recovery may still need the result.
            return outcome == JobUpdateStatus.APPLIED or (
                retried and store.executor_job_claim_cleared(job_id)
            )
    return False


def _max_workers_for(job_name: str) -> int:
    """Concurrency limit for a job function, from its ``@job(max_workers=...)`` metadata."""
    from mlflow.server.jobs.utils import _load_function, get_job_fn_fullname

    max_workers = _load_function(get_job_fn_fullname(job_name))._job_fn_metadata.max_workers
    return max(1, max_workers or 1)


@dataclass
class _InFlightJob:
    """Bookkeeping for a claimed job while its worker thread runs."""

    workspace: str | None
    thread: threading.Thread
    # The executor running this job (the backend it was assigned at submission), so cancellations
    # are forwarded to the right backend.
    executor: AbstractJobExecutor
    claim_id: str
    # Set once the job has reached the executor. Cancellation is forwarded only after this, since
    # there is no backend job to cancel before submission.
    submitted: bool = False
    # Set once a store-side cancellation has been successfully forwarded to the executor, so it is
    # forwarded at most once (AbstractJobExecutor.cancel_job is not required to be idempotent).
    cancel_forwarded: bool = False
    submitting: bool = False
    stopping_for_shutdown: bool = False
    capacity_released: bool = False


class _JobScheduler:
    """Non-blocking scheduler for the executor engine.

    Each ``tick()`` forwards cancellations, starts a recovery pass if needed, and claims PENDING
    jobs it has capacity to run in worker threads. New submissions are limited by the function's
    ``max_workers``. Recovered workloads also count toward this per-job-type budget, even if they
    are already running and put it over the limit.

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
        job_store: SqlAlchemyJobStore,
        executor: AbstractJobExecutor,
        lease_duration: float,
        executors: dict[str, AbstractJobExecutor] | None = None,
    ) -> None:
        if lease_duration < _MIN_JOB_LEASE_TTL:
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
        self._stop_recovery = threading.Event()
        self._recovery_thread: threading.Thread | None = None
        self._recovering_job_id: str | None = None
        self._next_recovery = 0.0
        # Coordinates exclusive-job locks (job_locks table) so that, across replicas, only one
        # job per exclusive key runs at a time.
        self._lock_manager = JobLockManager(job_store)
        self._worker_limits: dict[str, int] = {}
        self._active_workers: dict[str, int] = {}
        # job_id -> _InFlightJob, for the cancel sweep and shutdown join. Guarded by
        # _in_flight_lock.
        self._in_flight: dict[str, _InFlightJob] = {}
        self._in_flight_lock = threading.Lock()

    def _try_reserve_worker(self, job_name: str) -> bool:
        # Only the pending scheduler resolves the limit; adoption does not import the job function.
        if job_name not in self._worker_limits:
            self._worker_limits[job_name] = _max_workers_for(job_name)
        with self._in_flight_lock:
            if self._active_workers.get(job_name, 0) >= self._worker_limits[job_name]:
                return False
            self._reserve_worker(job_name)
            return True

    def _reserve_worker(self, job_name: str) -> None:
        # Called under _in_flight_lock.
        self._active_workers[job_name] = self._active_workers.get(job_name, 0) + 1

    def _release_worker(self, job_name: str) -> None:
        # Called under _in_flight_lock.
        if self._active_workers[job_name] == 1:
            del self._active_workers[job_name]
        else:
            self._active_workers[job_name] -= 1

    def _release_reservation(self, job_name: str) -> None:
        with self._in_flight_lock:
            self._release_worker(job_name)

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

    def tick(self) -> int:
        """Run one scheduler iteration. Returns the number of jobs newly scheduled."""
        self._forward_cancellations()
        self._schedule_recovery()
        return self._schedule_pending()

    def _forward_cancellations(self) -> None:
        with self._in_flight_lock:
            snapshot = list(self._in_flight.items())
        for job_id, handle in snapshot:
            # Only forward once the job has reached the executor and not already forwarded. Before
            # submission there is no backend job to cancel; the worker's own pre-submit check
            # (see _execute_claimed_job) handles a cancel that arrives in that window.
            if not handle.submitted or handle.cancel_forwarded:
                continue
            try:
                with ServerWorkspaceContext(handle.workspace):
                    canceled = self._job_store.owns_executor_job(
                        job_id, handle.claim_id, JobStatus.CANCELED
                    )
            except Exception:
                _logger.exception("Failed to check cancellation state for job %s", job_id)
                continue
            if not canceled:
                continue
            try:
                # Stop the still-running job so it cannot keep performing side effects after the
                # caller cancelled it. Finalization preserves CANCELED and records backend stop.
                handle.executor.cancel_job(job_id)
            except Exception:
                # Leave cancel_forwarded false so the next tick retries rather than letting the
                # canceled job run to normal completion. Log every failure: a repeated failure may
                # differ each time, so silencing later ones could hide something useful.
                _logger.exception(
                    "Failed to forward cancellation to executor for %s; retrying next tick", job_id
                )
                continue
            with self._in_flight_lock:
                # cancel_job may already have unblocked the worker, whose finally pops _in_flight;
                # only record on the live handle so a finished job's id is not left behind.
                if self._in_flight.get(job_id) is handle:
                    handle.cancel_forwarded = True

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
                        already_in_flight = (
                            job.job_id in self._in_flight or job.job_id == self._recovering_job_id
                        )
                    if already_in_flight:
                        # The monitor or recovery may have re-pended the job but not yet
                        # acknowledged the old executor record on this replica.
                        continue
                    try:
                        admitted = self._try_reserve_worker(job.job_name)
                    except Exception as exc:
                        # The function backing this job cannot be resolved (e.g. it was renamed or
                        # removed across an upgrade). Fail it, matching the old serial path, so it
                        # reaches a terminal state instead of staying PENDING and re-logging on
                        # every tick.
                        self._fail_unschedulable_job(job, workspace, exc)
                        continue
                    if not admitted:
                        # This job type is already at max_workers; leave it PENDING for a
                        # later tick, once a slot frees.
                        continue
                    # Compute the exclusive key (if any) before claiming. Only a permanent
                    # (unschedulable) failure fails the job here; any other error propagates to the
                    # tick handler so a transient issue is retried rather than silently failing it.
                    try:
                        lock_key = self._exclusive_lock_key(job, workspace)
                    except _UnschedulableJob as exc:
                        self._release_reservation(job.job_name)
                        self._fail_unschedulable_job(job, workspace, exc)
                        continue
                    except Exception:
                        self._release_reservation(job.job_name)
                        raise
                    try:
                        backend = _job_backend(job)
                        job_executor = self._executors.get(backend)
                        claim_id = str(uuid.uuid4())
                        timeout = (
                            job.timeout
                            if job.timeout is not None
                            else (
                                job_executor or next(iter(self._executors.values()))
                            ).config.default_timeout
                        )
                        finite_timeout = math.isfinite(timeout)
                        claimed = (
                            finite_timeout
                            and (
                                self._job_store.claim_executor_job(
                                    job.job_id,
                                    claim_id,
                                    self._lease_duration,
                                    # A nonpositive timeout is finalized below without submitting.
                                    self._lease_duration if timeout <= 0 else timeout,
                                    executor_backend=backend,
                                )
                            )
                            == JobUpdateStatus.APPLIED
                        )
                    except Exception:
                        self._release_reservation(job.job_name)
                        _logger.exception("Failed to claim job %s", job.job_id)
                        continue
                    if not finite_timeout:
                        self._release_reservation(job.job_name)
                        self._fail_unschedulable_job(
                            job, workspace, MlflowException(f"Invalid job timeout: {timeout}")
                        )
                        continue
                    if not claimed:
                        # A concurrent worker claimed it first, or its status changed.
                        self._release_reservation(job.job_name)
                        continue
                    if job_executor is None:
                        # Fail closed rather than run the job on a backend it was not assigned to
                        # (e.g. the backends were reconfigured after it was submitted). It is failed
                        # before any backend work is submitted, so there is nothing to cancel.
                        self._release_reservation(job.job_name)
                        self._finish_unsubmitted_job(
                            job.job_id,
                            workspace,
                            _unserved_backend_message(backend, self._executors),
                            claim_id=claim_id,
                        )
                        continue
                    # Acquire the exclusive lock AFTER claiming, so the lock always references a
                    # RUNNING job. A lock on a still-PENDING job is treated as stale (and stealable)
                    # by other replicas, so acquiring before the claim would let a second same-key
                    # job steal it and run too. The job is RUNNING now, so if we do not run it we
                    # cancel or fail it rather than leave it stranded.
                    if lock_key is not None:
                        try:
                            job_lock = self._lock_manager.acquire_exclusive_lock(
                                lock_key,
                                job.job_id,
                                claim_id=claim_id,
                            )
                        except Exception:
                            # Do not fail the job on an infrastructure error (a store hiccup, or a
                            # leftover same-job lock from a crashed prior attempt that is not yet
                            # stale). Leave the lease to expire so recovery can inspect the job.
                            self._release_reservation(job.job_name)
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
                            self._release_reservation(job.job_name)
                            try:
                                self._job_store.finish_executor_job(
                                    job.job_id, claim_id, JobStatus.CANCELED, stopped=True
                                )
                            except Exception:
                                _logger.exception(
                                    "Could not finalize exclusive conflict for %s", job.job_id
                                )
                            continue
                    if timeout <= 0:
                        # The executor previously reported an immediate timeout without launching.
                        self._release_reservation(job.job_name)
                        self._finish_unsubmitted_job(
                            job.job_id, workspace, None, claim_id=claim_id, status=JobStatus.TIMEOUT
                        )
                        continue
                    try:
                        started = self._start_worker(
                            job,
                            workspace,
                            job_executor,
                            claim_id=claim_id,
                        )
                    except Exception:
                        # Return capacity; the unused claim and any lock are left for recovery.
                        self._release_reservation(job.job_name)
                        _logger.exception("Failed to start worker for job %s", job.job_id)
                        continue
                    if started:
                        scheduled += 1
        return scheduled

    def _finish_unsubmitted_job(
        self,
        job_id: str,
        workspace: str | None,
        payload: str | None,
        *,
        claim_id: str,
        status: JobStatus = JobStatus.FAILED,
    ) -> None:
        """Finalize a claim before backend submission, retrying once on a transient store error."""
        temporarily_unavailable = ErrorCode.Name(TEMPORARILY_UNAVAILABLE)
        for attempt in (1, 2):
            try:
                with ServerWorkspaceContext(workspace):
                    self._job_store.finish_executor_job(
                        job_id, claim_id, status, payload, stopped=True
                    )
                return
            except MlflowException as e:
                if attempt == 1 and e.error_code == temporarily_unavailable:
                    _logger.warning(
                        "Transient store error finalizing job %s; retrying once", job_id
                    )
                    continue
                _logger.exception("Could not transition job %s to %s", job_id, status)
                return
            except Exception:
                # The store wraps its errors as MlflowException; a bare exception here is
                # unexpected and not something a retry would fix, so log once and stop.
                _logger.exception("Unexpected error transitioning job %s to %s", job_id, status)
                return

    def _fail_unschedulable_job(self, job: Job, workspace: str | None, exc: Exception) -> None:
        """Claim and fail a PENDING job that cannot be scheduled.

        ``workspace`` is the active workspace the claim runs under, so the fail targets the same
        workspace scope as the claim.
        """
        claim_id = str(uuid.uuid4())
        try:
            claimed = (
                # No backend will run; the job's execution timeout may itself be invalid.
                self._job_store.claim_executor_job(
                    job.job_id,
                    claim_id,
                    self._lease_duration,
                    self._lease_duration,
                    executor_backend=_job_backend(job),
                )
                == JobUpdateStatus.APPLIED
            )
        except Exception:
            _logger.exception("Failed to claim unschedulable job %s", job.job_id)
            return
        if not claimed:
            return
        _logger.error("Job %s (%s) is not runnable: %r", job.job_id, job.job_name, exc)
        self._finish_unsubmitted_job(job.job_id, workspace, repr(exc), claim_id=claim_id)

    def _start_worker(
        self,
        job: Job,
        workspace: str | None,
        executor: AbstractJobExecutor,
        *,
        claim_id: str,
    ) -> bool:
        """Start the worker thread for a claimed job on ``executor``. Returns whether it started.

        If the thread cannot be started (e.g. the OS thread limit is hit), the claim's effects are
        undone — the slot and any exclusive lock are released and the job is failed — so nothing is
        leaked and the job does not stay RUNNING with nothing running it.
        """

        def run_worker():
            self._run_managed_worker(job, handle)

        thread = threading.Thread(
            target=run_worker,
            name=f"mlflow-executor-job-{job.job_id}",
            daemon=True,
        )
        handle = _InFlightJob(
            workspace=workspace,
            thread=thread,
            executor=executor,
            claim_id=claim_id,
        )
        with self._in_flight_lock:
            self._in_flight[job.job_id] = handle
        try:
            thread.start()
        except Exception:
            _logger.exception("Failed to start worker thread for job %s", job.job_id)
            with self._in_flight_lock:
                self._retire_monitor(job, handle)
            self._finish_unsubmitted_job(
                job.job_id, workspace, "Failed to start executor worker thread", claim_id=claim_id
            )
            return False
        return True

    def _run_managed_worker(
        self,
        job: Job,
        handle: _InFlightJob,
        *,
        adopted: bool = False,
        stop_status: JobStatus | None = None,
    ) -> None:
        job_id = job.job_id
        claim_id = handle.claim_id
        executor = handle.executor
        workspace = handle.workspace

        def mark_submitting():
            handle.submitting = True

        def mark_submitted():
            handle.submitted = True

        with ServerWorkspaceContext(workspace):
            try:
                if adopted:
                    statuses = (
                        (JobStatus.NEEDS_RECOVERY, JobStatus.CANCELED)
                        if stop_status is not None
                        else (JobStatus.RUNNING, JobStatus.CANCELED)
                    )
                    if not any(
                        self._job_store.owns_executor_job(job_id, claim_id, status)
                        for status in statuses
                    ):
                        return
                    with _LeaseRenewer(
                        self._job_store,
                        job_id,
                        self._lease_duration,
                        workspace,
                        claim_id=claim_id,
                        recovering=stop_status is not None,
                    ):
                        if stop_status is not None:
                            executor.cancel_job(job_id)
                        result = executor.wait_for_job(job_id)
                        if stop_status is not None:
                            if not JobStatus.is_finalized(result.status):
                                raise MlflowException(f"Backend for job {job_id} has not stopped")
                            result = JobResult(stop_status)
                        _finish_monitored_job(self._job_store, job_id, claim_id, result)
                else:
                    _execute_claimed_job(
                        self._job_store,
                        executor,
                        job,
                        on_submitted=mark_submitted,
                        lease_duration=self._lease_duration,
                        workspace=workspace,
                        claim_id=claim_id,
                        on_submitting=mark_submitting,
                    )
            except Exception as exc:
                _logger.exception("Executor monitoring failed for job %s", job_id)
                if handle.stopping_for_shutdown:
                    # The shutdown path owns stop confirmation and the fallback to recovery.
                    return
                if adopted or handle.submitting:
                    # A submit exception can mean the backend accepted the request.
                    try:
                        self._job_store.mark_job_needs_recovery(job_id, claim_id=claim_id)
                    except Exception:
                        _logger.exception("Failed to mark job %s for recovery", job_id)
                else:
                    self._finish_unsubmitted_job(job_id, workspace, repr(exc), claim_id=claim_id)
            finally:
                with self._in_flight_lock:
                    self._retire_monitor(job, handle)

    def _retire_monitor(self, job: Job, handle: _InFlightJob) -> None:
        # Called under _in_flight_lock by recovery or the original monitor, whichever exits first.
        if self._in_flight.get(job.job_id) is handle:
            self._in_flight.pop(job.job_id)
        self._release_monitor_capacity(job, handle)

    def _release_monitor_capacity(self, job: Job, handle: _InFlightJob) -> None:
        if not handle.capacity_released:
            handle.capacity_released = True
            self._release_worker(job.job_name)

    def _schedule_recovery(self) -> None:
        if time.monotonic() < self._next_recovery or (
            self._recovery_thread is not None and self._recovery_thread.is_alive()
        ):
            return
        self._next_recovery = time.monotonic() + _POLL_INTERVAL
        self._recovery_thread = threading.Thread(
            target=self._recover_jobs, name="mlflow-executor-recovery", daemon=True
        )
        self._recovery_thread.start()

    def _recover_jobs(self) -> None:
        from mlflow.server.jobs.utils import _workspace_contexts_for_recovery

        try:
            for workspace_ctx in _workspace_contexts_for_recovery():
                with workspace_ctx as workspace:
                    for job, previous_claim in self._job_store.list_executor_jobs_for_recovery():
                        if self._stop_recovery.is_set():
                            return
                        with self._in_flight_lock:
                            self._recovering_job_id = job.job_id
                        try:
                            self._recover_job(job, workspace, previous_claim)
                        except Exception:
                            # Leave the claim to expire; a failed inspection isn't proof of stop.
                            _logger.exception("Could not recover executor job %s", job.job_id)
                        finally:
                            with self._in_flight_lock:
                                self._recovering_job_id = None
        except Exception:
            _logger.exception("Could not list jobs for executor recovery")

    def _recover_job(self, job: Job, workspace: str | None, previous_claim: str) -> None:
        store = self._job_store
        job_id = job.job_id
        with self._in_flight_lock:
            old_handle = self._in_flight.get(job_id)
        claim_id = str(uuid.uuid4())
        if (
            store.claim_executor_recovery(job_id, previous_claim, claim_id, self._lease_duration)
            != JobUpdateStatus.APPLIED
        ):
            return
        backend = _job_backend(job)
        executor = self._executors.get(backend)
        if executor is None:
            self._fail_recovery(
                job_id, claim_id, backend, _unserved_backend_message(backend, self._executors)
            )
            return

        statuses = (JobStatus.NEEDS_RECOVERY, JobStatus.CANCELED)
        workload_bound = type(executor) in (LocalJobExecutor, DockerJobExecutor)
        stopped = None
        if workload_bound:
            # Bind before checking ownership. If takeover occurs after the check, the old call
            # can only stop the captured workload, never a later attempt with the same job ID.
            attempt_id = store.get_executor_job_attempt_id(job_id, claim_id)
            if attempt_id is None:
                self._fail_recovery(job_id, claim_id, backend, "No verified execution attempt ID")
                return
            recover = (
                executor._bind_recovery(
                    job_id,
                    attempt_id=attempt_id,
                    timed_out=store.executor_job_timed_out(job_id, claim_id),
                )
                if type(executor) is LocalJobExecutor
                else executor._bind_recovery(job_id, attempt_id=attempt_id)
            )
            if not any(store.owns_executor_job(job_id, claim_id, status) for status in statuses):
                return
            recovery = recover()
            if isinstance(recovery, _StoppedJob):
                stopped = recovery
            else:
                results = [recovery]
            if not self._stop_recovery.is_set():
                # If the call outlasted the lease, compete for the same claim without reviving it
                # over a successor. Do not renew during I/O, so another runner can take over.
                store.claim_executor_recovery(job_id, claim_id, claim_id, self._lease_duration)
        else:
            # The public job-ID-only API does not let us bind arbitrary plugin side effects.
            with store.guard_executor_recovery(job_id, claim_id, self._lease_duration) as owned:
                if not owned:
                    return
                results = executor.recover_jobs([job_id])

        if self._stop_recovery.is_set() or not any(
            store.owns_executor_job(job_id, claim_id, status) for status in statuses
        ):
            return
        with _LeaseRenewer(
            store, job_id, self._lease_duration, workspace, claim_id=claim_id, recovering=True
        ):
            if stopped is not None:
                if stopped.result is not None:
                    applied = _finish_monitored_job(store, job_id, claim_id, stopped.result)
                else:
                    timed_out = store.executor_job_timed_out(job_id, claim_id)
                    applied = _finish_stopped_job(
                        store,
                        job_id,
                        claim_id,
                        JobStatus.TIMEOUT if timed_out else JobStatus.PENDING,
                    )
                if applied:
                    try:
                        stopped.acknowledge()
                    finally:
                        if old_handle is not None:
                            with self._in_flight_lock:
                                self._retire_monitor(job, old_handle)
                return
            if len(results) != 1 or results[0].job_id != job_id:
                raise MlflowException(f"Invalid recovery response for job {job_id}")
            result = results[0]
            timed_out = store.executor_job_timed_out(job_id, claim_id)
            if result.action == "requeue":
                outcome = store.finish_executor_job(
                    job_id,
                    claim_id,
                    JobStatus.TIMEOUT if timed_out else JobStatus.PENDING,
                    stopped=True,
                )
                if outcome == JobUpdateStatus.APPLIED and old_handle is not None:
                    with self._in_flight_lock:
                        # A job-ID-only waiter may still touch a replacement. Let other jobs run
                        # without forgetting this waiter.
                        self._release_monitor_capacity(job, old_handle)
            elif result.action == "fail":
                applied = self._fail_recovery(
                    job_id,
                    claim_id,
                    backend,
                    result.error_message or "Executor could not recover the job",
                )
                if applied and isinstance(result, _UnverifiedDockerStart):
                    result.cleanup_host_resources()
            elif result.action == "reattach":
                self._adopt_job(job, workspace, executor, claim_id, timed_out=timed_out)
            else:
                raise MlflowException(
                    f"Invalid recovery action for job {job_id}: {result.action!r}"
                )

    def _fail_recovery(self, job_id: str, claim_id: str, backend: str, reason: str) -> bool:
        store = self._job_store
        outcome = store.finish_executor_job(
            job_id, claim_id, JobStatus.FAILED, reason, stopped=False
        )
        # A canceled job keeps its status and does not store a failure reason.
        if outcome != JobUpdateStatus.APPLIED and store.owns_executor_job(
            job_id, claim_id, JobStatus.CANCELED
        ):
            _logger.warning(
                "Could not confirm backend stop for canceled job %s on executor %s: %.500s",
                job_id,
                backend,
                reason,
            )
        return outcome == JobUpdateStatus.APPLIED

    def _adopt_job(
        self,
        job: Job,
        workspace: str | None,
        executor: AbstractJobExecutor,
        claim_id: str,
        *,
        timed_out: bool,
    ) -> None:
        store = self._job_store
        job_id = job.job_id
        stop_status = JobStatus.TIMEOUT if timed_out else None
        if store.owns_executor_job(job_id, claim_id, JobStatus.CANCELED):
            stop_status = JobStatus.CANCELED
        elif stop_status is None:
            if store.reattach_job(job_id, self._lease_duration, claim_id=claim_id) != (
                JobUpdateStatus.APPLIED
            ):
                if not store.owns_executor_job(job_id, claim_id, JobStatus.CANCELED):
                    return
                stop_status = JobStatus.CANCELED
        elif not store.owns_executor_job(job_id, claim_id, JobStatus.NEEDS_RECOVERY):
            return

        def wait_for_adopted_job():
            self._run_managed_worker(job, handle, adopted=True, stop_status=stop_status)

        thread = threading.Thread(
            target=wait_for_adopted_job,
            name=f"mlflow-adopted-job-{job_id}",
            daemon=True,
        )
        handle = _InFlightJob(
            workspace=workspace,
            thread=thread,
            executor=executor,
            claim_id=claim_id,
            submitted=True,
            cancel_forwarded=stop_status is not None,
        )
        with self._in_flight_lock:
            if self._stop_recovery.is_set():
                return
            # The worker cannot retire before its handle is published under this lock.
            thread.start()
            if (old_handle := self._in_flight.get(job_id)) is not None:
                self._retire_monitor(job, old_handle)
            self._reserve_worker(job.job_name)
            self._in_flight[job_id] = handle

    def join(self, timeout: float | None = None) -> None:
        """Best-effort wait for in-flight workers to finish.

        ``timeout`` is a total budget across all workers, not per worker, so shutdown is bounded.
        """
        with self._in_flight_lock:
            threads = [handle.thread for handle in self._in_flight.values()]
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
        """Record verified built-in stops and flag unresolved jobs for recovery on shutdown."""
        start_deadline = time.monotonic() + _SHUTDOWN_JOIN_TIMEOUT
        with self._in_flight_lock:
            orphans = list(self._in_flight.items())
        for job_id, handle in orphans:
            with ServerWorkspaceContext(handle.workspace):
                try:
                    if self._finish_shutdown_job(job_id, handle, start_deadline):
                        continue
                except Exception:
                    _logger.exception("Could not finalize job %s during shutdown", job_id)
                try:
                    self._job_store.mark_job_needs_recovery(job_id, claim_id=handle.claim_id)
                except Exception:
                    _logger.exception("Failed to mark orphaned job %s for recovery", job_id)

    def _finish_shutdown_job(
        self, job_id: str, handle: _InFlightJob, start_deadline: float
    ) -> bool:
        executor = handle.executor
        if type(executor) not in (LocalJobExecutor, DockerJobExecutor):
            return False
        store = self._job_store
        claim_id = handle.claim_id
        attempt_id = store.get_executor_job_attempt_id(job_id, claim_id)
        if attempt_id is None:
            return False
        timed_out = store.executor_job_timed_out(job_id, claim_id)
        recover = (
            executor._bind_recovery(job_id, attempt_id=attempt_id, timed_out=timed_out)
            if type(executor) is LocalJobExecutor
            else executor._bind_recovery(
                job_id, attempt_id=attempt_id, start_deadline=start_deadline
            )
        )
        handle.stopping_for_shutdown = True
        if not any(
            store.owns_executor_job(job_id, claim_id, status)
            for status in (JobStatus.RUNNING, JobStatus.CANCELED)
        ):
            return False
        stopped = recover()
        if not isinstance(stopped, _StoppedJob):
            return False
        if stopped.result is not None:
            applied = _finish_monitored_job(store, job_id, claim_id, stopped.result)
        else:
            timed_out = store.executor_job_timed_out(job_id, claim_id)
            applied = _finish_stopped_job(
                store, job_id, claim_id, JobStatus.TIMEOUT if timed_out else JobStatus.PENDING
            )
        if applied:
            stopped.acknowledge()
        return applied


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
    scheduler = _JobScheduler(job_store, executor, lease_duration, executors)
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
        scheduler._stop_recovery.set()
        scheduler.join(timeout=_SHUTDOWN_JOIN_TIMEOUT)
        # Daemon workers may not get to finalize when the process exits.
        scheduler.mark_orphans_for_recovery()


def main() -> None:
    from mlflow.server.jobs.logging_utils import configure_logging_for_jobs
    from mlflow.server.jobs.utils import (
        _job_runner_stop_event,
        _periodic_tasks_consumer_if_enabled,
    )

    configure_logging_for_jobs()
    stop_event = _job_runner_stop_event()

    # Own the executor lifecycle here rather than inside the claim loop, starting and stopping each
    # configured backend (the default, plus a separate custom-scorer backend when one is set)
    # independently. Resolving and starting the executors run inside the try so any failure there
    # (the runner re-validates the backend registry independently of the parent) still triggers
    # cleanup and the exit below.
    started: list[tuple[str, AbstractJobExecutor]] = []
    fatal_exit = False
    try:
        with _periodic_tasks_consumer_if_enabled(stop_event):
            executors = _select_executors()
            for name, executor in executors.items():
                # Record the backend before starting so a partial startup is still cleaned up.
                started.append((name, executor))
                executor.start_executor()
            default_backend = MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get()
            _logger.info(
                "Started executor-backed job runner "
                f"(default backend={default_backend}, backends={sorted(executors)})"
            )
            run_executor_loop(
                executors[default_backend],
                stop_event=stop_event,
                executors=executors,
            )
    except Exception:
        # (KeyboardInterrupt/SystemExit are intentionally not caught: a clean shutdown signal
        # should propagate normally rather than be reported as an unexpected exit.)
        _logger.exception("Executor job runner exited unexpectedly; terminating process.")
        fatal_exit = True
    finally:
        # A failed cleanup must not skip the other backends or mask a fatal runner exit.
        for name, executor in started:
            try:
                executor.stop_executor()
            except Exception:
                _logger.exception("Failed to stop executor backend %r during shutdown.", name)
    if fatal_exit:
        # The server recognizes this exit code as a failure rather than a normal shutdown.
        # Log handlers flush on every record; os._exit skips the flush of the standard streams.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE)


if __name__ == "__main__":
    main()
