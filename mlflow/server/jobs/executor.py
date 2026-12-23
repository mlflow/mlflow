"""Executor interface and supporting types for the job execution framework."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Literal

from mlflow.entities._job_status import JobStatus
from mlflow.utils.annotations import experimental
from mlflow.utils.environment import _PythonEnv

_MIN_JOB_LEASE_TTL = 0.6

# Exit code of the executor-engine job runner when it stops because of an error (for example when
# it cannot prepare the docker job image). `mlflow server` stops when its job runner exits with it.
EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE = 70


@dataclass
class JobExecutorConfig:
    """Framework-level configuration shared across executor instances."""

    retry_base_delay: float = 1.0
    retry_max_delay: float = 60.0
    max_retries: int = 3
    default_timeout: float = 3600.0
    job_lease_ttl: float = 60.0


@dataclass
class JobResult:
    """Result returned by an executor's ``wait_for_job()`` method."""

    status: JobStatus
    result: str | None = None
    error_message: str | None = None
    is_transient_error: bool = False


@dataclass
class JobExecutionContext:
    """Execution metadata the framework passes to the selected backend."""

    job_id: str
    tracking_uri: str
    gateway_uri: str | None = None
    token: str | None = None
    workspace: str | None = None


@dataclass
class JobRecoveryResult:
    """Per-job recovery outcome returned by ``recover_jobs()``."""

    job_id: str
    action: Literal["reattach", "requeue", "fail"]
    error_message: str | None = None


@dataclass
class _ManagedSubmission:
    attempt_id: str
    guard_launch: Callable[[], AbstractContextManager[bool]]


_managed_submission: ContextVar[_ManagedSubmission | None] = ContextVar(
    "managed_submission", default=None
)


class _UnsubmittedJobError(Exception):
    """The built-in backend can prove that no workload is running."""


class _JobLaunchRejected(_UnsubmittedJobError):
    """The framework no longer authorizes a launch for this attempt."""


@contextmanager
def _guard_managed_launch() -> Iterator[None]:
    submission = _managed_submission.get()
    if submission is None:
        yield
        return

    with submission.guard_launch() as authorized:
        if authorized:
            try:
                yield
            except Exception as exc:
                error = exc
            else:
                return
        else:
            error = _JobLaunchRejected()
    # The session wrapper translates exceptions that escape its body into store errors.
    raise error


@dataclass
class _StoppedJob:
    # No result means recovery stopped the workload and may requeue it.
    result: JobResult | None
    # The runner calls this only after the claim-fenced transition commits.
    acknowledge: Callable[[], None]


@experimental(version="3.17.0")
class AbstractJobExecutor(ABC):
    """Backend contract for job executor plugins."""

    def __init__(self, config: JobExecutorConfig) -> None:
        self._config = config

    @property
    def config(self) -> JobExecutorConfig:
        """The executor's framework configuration."""
        return self._config

    def start_executor(self) -> None:
        """Called during MLflow server startup.

        Subclasses may override this to acquire background resources.
        """

    def stop_executor(self) -> None:
        """Called during MLflow server shutdown for graceful cleanup.

        Subclasses may override this to release background resources.
        """

    @abstractmethod
    def submit_job(
        self,
        job_id: str,
        job_name: str,
        fn_fullname: str,
        params: dict[str, Any],
        context: JobExecutionContext,
        python_env: _PythonEnv | None = None,
        timeout: float | None = None,
    ) -> None:
        """Submit a job for execution.

        In normal execution, each successful ``submit_job`` call is paired with one
        ``wait_for_job`` call for the same ``job_id``. Executors may retain per-job
        resources (subprocesses, temporary directories, in-memory records) until
        ``wait_for_job`` observes the terminal state and releases them.
        ``stop_executor``/``recover_jobs`` reclaim any that are left behind.

        Args:
            job_id: Unique job identifier.
            job_name: Static name of the decorated job function.
            fn_fullname: Fully-qualified Python module path of the job function.
            params: Job parameters (JSON-serialisable).
            context: Execution metadata including tracking URI and auth.
            python_env: Optional Python environment specification.
            timeout: Optional per-job timeout in seconds. For executors that
                provision a Python environment, the timeout covers environment
                setup in addition to job execution.
        """

    @abstractmethod
    def wait_for_job(self, job_id: str) -> JobResult:
        """Block until the job reaches a terminal state.

        For remote execution, wait for the backend workload to terminate, then read
        its persisted result without consuming it. A terminated workload with no
        reported result is a backend failure.

        Returns:
            A ``JobResult`` with a terminal status.
        """

    @abstractmethod
    def cancel_job(self, job_id: str) -> None:
        """Request cancellation of backend work for the given job.

        Bound the request with client timeouts and limited retries. Stop is confirmed separately
        by observing workload termination; a request timeout does not establish that it stopped.
        """

    @abstractmethod
    def recover_jobs(self, unfinished_job_ids: list[str]) -> list[JobRecoveryResult]:
        """Determine recovery action for jobs whose monitor lost ownership.

        Return ``reattach`` only after binding ``wait_for_job`` and ``cancel_job`` to the
        existing backend workload. The previous monitor may still be waiting: its wait or
        cleanup must not prevent the adopted monitor from observing that workload's result
        or affect a later attempt with the same job ID.

        Return ``requeue`` only after confirming that the prior workload has exited and
        cannot still start from an in-progress submission. Backend lookup or cleanup errors
        are not evidence of stop. Do not mutate the job store from this method; the framework
        owns recovery transitions.

        Bound recovery calls with client timeouts and limited retries. Each runner inspects
        jobs serially, so a blocked call delays recovery for other jobs. On non-SQLite stores,
        the framework holds the job row lock during plugin recovery to prevent takeover while
        the plugin resolves the workload by ID. Cancellation of that job also waits for the lock.

        Args:
            unfinished_job_ids: Job IDs whose previous monitor no longer owns them.

        Returns:
            One ``JobRecoveryResult`` per job indicating whether to reattach,
            requeue, or fail.
        """

    @property
    def remote_execution(self) -> bool:
        """Whether this executor runs jobs through the remote execution contract.

        When ``True``, the framework generates scoped tokens and, unless the executor also sets
        ``supports_direct_provider_models``, requires Gateway-backed model URIs. Defaults to
        ``False``.
        """
        return False

    @property
    def supports_direct_provider_models(self) -> bool:
        """Whether this executor can reach direct-provider (non-Gateway) model URIs.

        The remote-execution contract assumes a remote job gets only a Gateway-scoped token and no
        provider API keys, so the framework rejects direct-provider model URIs for a remote
        executor by default. An executor that provisions provider credentials another way (e.g.
        workload identity or Kubernetes secrets) may override this to ``True`` to opt out of that
        rejection. Ignored when ``remote_execution`` is ``False``. Defaults to ``False``.
        """
        return False

    def supports_job(self, job_name: str, params: dict[str, Any]) -> bool:
        """Whether this executor can run a job with the given job function name and parameters.

        Consulted when routing a custom scorer job to a separate custom-scorer backend: a job that
        backend does not support is refused, except an online scoring job, which runs on the
        default backend (see ``mlflow.server.jobs.router.select_executor_backend``). Defaults to
        ``True``.
        """
        return True

    def check_requirements(self) -> None:
        """Optional fail-fast validation run during server startup.

        Subclasses may override this to verify that external dependencies
        are available (e.g. Docker daemon, Kubernetes API). Raise
        ``MlflowException`` if requirements are not met.
        """
