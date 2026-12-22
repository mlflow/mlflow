import json
import logging
import math
import os
import urllib.parse
from dataclasses import dataclass
from types import FunctionType
from typing import Any, Callable, ParamSpec, TypeVar

from mlflow.entities._job import Job as JobEntity
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES, MLFLOW_GATEWAY_URI
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.constants import (
    INVOKE_ISSUE_DETECTION_JOB_NAME,
    SCHEDULED_ISSUE_DETECTION_JOB_NAME,
)
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.handlers import (
    _get_job_store,
    _get_servable_proxied_artifact_repo,
    _is_servable_proxied_run_artifact_root,
)
from mlflow.store.artifact.artifact_repository_registry import _artifact_repository_registry
from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository
from mlflow.telemetry.issue_detection import record_issue_detection_cancellation
from mlflow.tracking._tracking_service.utils import get_tracking_uri, set_tracking_uri
from mlflow.utils.environment import _PythonEnv

_logger = logging.getLogger(__name__)

P = ParamSpec("P")
R = TypeVar("R")


# The server's HTTP URI, kept when tracking is redirected to the store: a proxied artifact
# location this server does not serve is still fetched over HTTP.
_http_tracking_uri: str | None = None


def _is_http_uri(uri: str | None) -> bool:
    return bool(uri) and urllib.parse.urlparse(uri).scheme in ("http", "https")


def _http_uri_for_artifacts(tracking_uri: str | None) -> str | None:
    # A client built after the redirect passes the store URI, which cannot serve here.
    if _is_http_uri(tracking_uri):
        return tracking_uri
    return _http_tracking_uri or tracking_uri or get_tracking_uri()


def _proxied_artifact_repository(artifact_uri, tracking_uri=None, registry_uri=None):
    """Resolve an ``mlflow-artifacts:/`` URI the way the server's own artifact routes do.

    A location this server serves is read from ``--artifacts-destination`` directly; any other
    stays on HTTP, where an auth-enabled server still rejects the job's request.
    """
    if _is_servable_proxied_run_artifact_root(artifact_uri):
        return _get_servable_proxied_artifact_repo(artifact_uri)
    return MlflowArtifactsRepository(
        artifact_uri,
        tracking_uri=_http_uri_for_artifacts(tracking_uri),
        registry_uri=registry_uri,
    )


def use_backend_store_for_tracking() -> None:
    """Point this process's tracking APIs at the backend store instead of the server's HTTP API.

    A job cannot authenticate to the server (its only credential is gateway-only), so the job
    subprocess entry calls this before running any job function. Proxied artifact locations are
    redirected with it, since their default handler needs the HTTP tracking URI this gives up.
    """
    global _http_tracking_uri

    store_uri = os.environ.get(BACKEND_STORE_URI_ENV_VAR)
    if not store_uri:
        raise MlflowException(
            "Cannot point tracking at the backend store: "
            f"{BACKEND_STORE_URI_ENV_VAR} is unset in this job's environment."
        )

    # Under the executor engine tracking is already the store URI; the gateway URI is the
    # server's HTTP URI there.
    if _http_tracking_uri is None:
        _http_tracking_uri = next(
            (uri for uri in (get_tracking_uri(), MLFLOW_GATEWAY_URI.get()) if _is_http_uri(uri)),
            None,
        )

    # Not left to `_get_tracking_store()`, whose redirect runs only on the first resolution.
    set_tracking_uri(store_uri)
    _artifact_repository_registry.register("mlflow-artifacts", _proxied_artifact_repository)


_SUPPORTED_JOB_FUNCTION_LIST = [
    # Putting all supported job function fullname in the list
    "mlflow.genai.scorers.job.invoke_scorer_job",
    "mlflow.genai.scorers.job.run_online_trace_scorer_job",
    "mlflow.genai.scorers.job.run_online_session_scorer_job",
    "mlflow.genai.optimize.job.optimize_prompts_job",
    "mlflow.genai.discovery.job.invoke_issue_detection_job",
    "mlflow.genai.discovery.job.run_scheduled_issue_detection_job",
    "mlflow.genai.evaluation.job.invoke_genai_evaluate_job",
]

if supported_job_function_list_env := os.environ.get("_MLFLOW_SUPPORTED_JOB_FUNCTION_LIST"):
    _SUPPORTED_JOB_FUNCTION_LIST += supported_job_function_list_env.split(",")


_ALLOWED_JOB_NAME_LIST = [
    # Putting all allowed job function static name in the list
    "invoke_scorer",
    "run_online_trace_scorer",
    "run_online_session_scorer",
    "optimize_prompts",
    INVOKE_ISSUE_DETECTION_JOB_NAME,
    SCHEDULED_ISSUE_DETECTION_JOB_NAME,
    "invoke_genai_evaluate",
]

if allowed_job_name_list_env := os.environ.get("_MLFLOW_ALLOWED_JOB_NAME_LIST"):
    _ALLOWED_JOB_NAME_LIST += allowed_job_name_list_env.split(",")


class TransientError(RuntimeError):
    """
    Raise `TransientError` in a job to trigger job retry
    """

    def __init__(self, origin_error: Exception):
        super().__init__()
        self._origin_error = origin_error

    @property
    def origin_error(self) -> Exception:
        return self._origin_error


@dataclass
class JobFunctionMetadata:
    name: str
    fn_fullname: str
    max_workers: int
    transient_error_classes: list[type[Exception]] | None = None
    python_env: _PythonEnv | None = None
    exclusive: bool | list[str] = False
    resource_requests: dict[str, str] | None = None
    resource_limits: dict[str, str] | None = None


def job(
    name: str,
    max_workers: int,
    transient_error_classes: list[type[Exception]] | None = None,
    python_version: str | None = None,
    pip_requirements: list[str] | None = None,
    exclusive: bool | list[str] = False,
    resource_requests: dict[str, str] | None = None,
    resource_limits: dict[str, str] | None = None,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    The decorator for the custom job function for setting max parallel workers that
    the job function can use.
    Each job is executed in an individual subprocess.

    Args:
        name: The static name of the job function.
        max_workers: The maximum number of workers that are allowed to run the jobs
            using this job function.
        transient_error_classes: (optional) Specify a list of classes that are regarded as
            transient error classes.
        python_version: (optional) The required python version to run the job function.
        pip_requirements: (optional) The required pip requirements to run the job function,
            relative file references such as "-r requirements.txt" are not supported.
        exclusive: (optional) If True, only one instance of this job with the same params
            can run at a time. If a list of parameter names is provided, only those
            parameters are considered when determining exclusivity. Default is False.
        resource_requests: (optional) Resource requests metadata for executor backends.
        resource_limits: (optional) Resource limits metadata for executor backends.
    """
    from mlflow.utils import PYTHON_VERSION
    from mlflow.utils.requirements_utils import _parse_requirements
    from mlflow.version import VERSION

    if not python_version and not pip_requirements:
        python_env = None
    else:
        python_version = python_version or PYTHON_VERSION
        try:
            pip_requirements = [
                req.req_str for req in _parse_requirements(pip_requirements, is_constraint=False)
            ]
        except Exception as e:
            raise MlflowException.invalid_parameter_value(
                f"Invalid pip_requirements for job function: {pip_requirements}, "
                f"parsing error: {e!r}"
            )
        if mlflow_home := os.environ.get("MLFLOW_HOME"):
            # Append MLflow dev version dependency (for testing)
            pip_requirements += [mlflow_home]
        else:
            pip_requirements += [f"mlflow=={VERSION}"]

        python_env = _PythonEnv(
            python=python_version,
            dependencies=pip_requirements,
        )

    def decorator(fn: Callable[P, R]) -> Callable[P, R]:
        fn._job_fn_metadata = JobFunctionMetadata(
            name=name,
            fn_fullname=f"{fn.__module__}.{fn.__name__}",
            max_workers=max_workers,
            transient_error_classes=transient_error_classes,
            python_env=python_env,
            exclusive=exclusive,
            resource_requests=resource_requests,
            resource_limits=resource_limits,
        )
        return fn

    return decorator


def _current_authenticated_user() -> str | None:
    # The basic-auth plugin stamps g.mlflow_authenticated_user; recorded as the job
    # creator for per-job ownership. None when auth is off or no request context.
    try:
        from flask import g, has_request_context
    except ImportError:
        return None
    if not has_request_context():
        return None
    return getattr(g, "mlflow_authenticated_user", None)


def _resolve_exclusive_job_timeout(timeout: float | None) -> float:
    """Return a positive, finite timeout for an exclusive job on the executor engine.

    A caller-supplied positive, finite timeout is used as-is; otherwise the selected executor's
    configured ``default_timeout`` is used. The result bounds both job execution and the
    exclusivity lock's staleness, so they always agree.
    """
    from mlflow.environment_variables import MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND
    from mlflow.server.jobs.executor_registry import get_executor_registry

    if timeout is not None and math.isfinite(timeout) and timeout > 0:
        return timeout

    backend = MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND.get()
    default_timeout = get_executor_registry().get(backend).config.default_timeout
    if not (default_timeout is not None and math.isfinite(default_timeout) and default_timeout > 0):
        raise MlflowException.invalid_parameter_value(
            "An exclusive job needs a positive, finite timeout, but none was given and the "
            f"{backend!r} executor's configured default_timeout ({default_timeout!r}) is not "
            "usable."
        )
    return default_timeout


def _check_custom_scorers_allowed(job_name: str, params: dict[str, Any]) -> bool:
    """Reject custom scorer jobs unless the operator opted in; return whether the job has one.

    Custom (@scorer decorator) scorers carry inline code that is executed on the server when
    the scorer runs. Gate them behind an explicit operator opt-in regardless of engine, since
    the code executes on both. This is a security control, so it is enforced at submission.
    """
    from mlflow.environment_variables import MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS
    from mlflow.genai.scorers.scorer_utils import params_contain_custom_scorer_code

    is_custom_scorer = params_contain_custom_scorer_code(job_name, params)
    if is_custom_scorer and not MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS.get():
        raise MlflowException.invalid_parameter_value(
            "Custom scorers defined with the @scorer decorator are disabled on this server "
            "because they execute arbitrary code. To run them, an operator must set the "
            "environment variable 'MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS' to 'true'."
        )
    return is_custom_scorer


def submit_job(
    function: Callable[..., Any],
    params: dict[str, Any],
    timeout: float | None = None,
    extra_envs: dict[str, str | None] | None = None,
    creator: str | None = None,
) -> JobEntity:
    """
    Submit a job to the job queue. The job is executed at most once.
    If the MLflow server crashes while the job is pending or running,
    it is rescheduled on restart.

    Note:
        This is a server-side API and requires the MLflow server to configure
        the backend store URI to a database URI.

    Args:
        function: The job function, it must be a python module-level function,
            and all params and return value must be JSON-serializable.
            The function can raise `TransientError` in order to trigger
            job retry, or you can annotate a list of transient error classes
            by ``@job(..., transient_error_classes=[...])``.
            You can set `MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES`
            to configure maximum allowed retries for transient errors
            and set `MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY` to
            configure base retry delay in seconds.

            The function must be decorated by `mlflow.server.jobs.job_function` decorator.
        params: The params to be passed to the job function.
        timeout: (optional) The job execution timeout, default None (no timeout)
        extra_envs: (optional) Additional environment variables to set in the job subprocess.
            A ``None`` value removes the variable from the subprocess's environment instead.
        creator: (optional) Username to record as the job creator. When omitted, falls back to
            the authenticated user stamped on ``flask.g`` by the basic-auth plugin.

    Returns:
        The job entity. You can call `get_job` API by the job id to get
        the updated job entity.
    """
    from mlflow.environment_variables import MLFLOW_SERVER_ENABLE_JOB_EXECUTION
    from mlflow.genai.scorers.scorer_utils import scorer_params_use_direct_provider_model
    from mlflow.server.jobs.executor_registry import get_executor_registry
    from mlflow.server.jobs.router import select_executor_backend
    from mlflow.server.jobs.utils import (
        _check_requirements,
        _get_or_init_huey_instance,
        _validate_function_parameters,
        get_job_execution_engine,
    )

    if not MLFLOW_SERVER_ENABLE_JOB_EXECUTION.get():
        raise MlflowException(
            "Mlflow server job execution feature is not enabled, please set "
            "environment variable 'MLFLOW_SERVER_ENABLE_JOB_EXECUTION' to 'true' to enable it."
        )

    try:
        _check_requirements()
    except MlflowException as e:
        raise MlflowException(
            f"Requirement not satisfied for running the job: {e.message}. "
            "Please address the issue and restart the MLflow server."
        ) from e

    if not (isinstance(function, FunctionType) and "." not in function.__qualname__):
        raise MlflowException("The job function must be a python global function.")

    func_fullname = f"{function.__module__}.{function.__name__}"

    if not hasattr(function, "_job_fn_metadata"):
        raise MlflowException(
            f"The job function {func_fullname} is not decorated by "
            "'mlflow.server.jobs.job_function'."
        )

    fn_meta = function._job_fn_metadata

    if fn_meta.name not in _ALLOWED_JOB_NAME_LIST:
        raise MlflowException.invalid_parameter_value(
            f"The function {func_fullname} is not in the allowed job function list"
        )

    if not isinstance(params, dict):
        raise MlflowException.invalid_parameter_value(
            "When calling 'submit_job', the 'params' argument must be a dict."
        )
    # Validate that required parameters are provided
    _validate_function_parameters(function, params)

    # Resolve (and validate) the engine before persisting the job, so a rejected
    # submission never leaves a runnable PENDING row behind.
    engine = get_job_execution_engine()
    if engine == "executor" and extra_envs:
        # The AbstractJobExecutor.submit_job contract has no extra_envs parameter, so
        # honoring them would silently drop caller-supplied environment (e.g.
        # invoke_issue_detection_job passes credentials). Fail loudly instead.
        # TODO (follow-up, before Huey stops being the default): migrate the only production
        # caller that uses extra_envs (issue detection) — e.g. pass secret_id/provider in the
        # job params and resolve them in the executor — so this path is not needed.
        raise MlflowException(
            "extra_envs is not yet supported on the executor job-execution engine; "
            "use the huey engine (unset MLFLOW_SERVER_JOB_EXECUTION_ENGINE) instead."
        )

    is_custom_scorer = _check_custom_scorers_allowed(fn_meta.name, params)

    # Select the executor backend for this job so the executor engine (and crash recovery) can
    # route it to the right backend. Only relevant to the executor engine; the default (Huey)
    # engine does not use a backend, so it is left unset there.
    executor_backend = None
    if engine == "executor":
        # The runner runs each job on the backend recorded here, so custom scorer jobs can be
        # routed to a separate backend (MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND).
        executor_backend = select_executor_backend(
            is_custom_scorer=is_custom_scorer, job_name=fn_meta.name, params=params
        )
        # Remote executor backends are refused at startup today (see
        # JobExecutorRegistry.validate_backends), so this check does not fire yet. It is kept as
        # the model-resolution policy that becomes live once remote execution is supported: a
        # remote executor gets only a Gateway-scoped token and no provider API keys, so it cannot
        # resolve a direct-provider model URI unless it opts in via supports_direct_provider_models
        # (e.g. it provisions provider creds another way). Reject such a scorer before it is
        # persisted, checking the backend the job will actually run on.
        executor = get_executor_registry().get(executor_backend)
        if (
            executor.remote_execution
            and not executor.supports_direct_provider_models
            and scorer_params_use_direct_provider_model(fn_meta.name, params)
        ):
            raise MlflowException.invalid_parameter_value(
                "The executor backend runs jobs remotely and can only reach models through the "
                "gateway, but this scorer references a direct-provider model. Use a gateway-backed "
                "model URI (e.g. 'gateway:/', 'endpoints:/', or 'databricks:/') or a local "
                "executor backend."
            )

    if engine == "executor" and fn_meta.exclusive:
        # The executor engine deduplicates exclusive jobs with a database lock
        # (mlflow.server.jobs.lock_manager) whose staleness is bounded by the job's timeout (plus a
        # grace window), so an exclusive job must carry a positive, finite timeout. Callers are not
        # required to pass one -- the production online-scoring jobs do not -- so fall back to the
        # selected executor's configured default_timeout and persist the effective value, so
        # lock expiry and execution use the same number. (The Huey engine uses its own in-process
        # lock and does not need this.)
        timeout = _resolve_exclusive_job_timeout(timeout)

    job_store = _get_job_store()
    serialized_params = json.dumps(params)
    # FastAPI callers pass creator explicitly (no flask.g there); Flask callers fall back to g.
    # Resolve it before create_job so the creator is recorded on both engine paths.
    if creator is None:
        creator = _current_authenticated_user()
    job = job_store.create_job(
        fn_meta.name, serialized_params, timeout, creator=creator, executor_backend=executor_backend
    )

    if engine == "executor":
        # Executor engine: the job is persisted as PENDING and the executor runner loop
        # (mlflow.server.jobs._executor_runner) claims and runs it. Nothing to enqueue here.
        # Exclusive-job dedup is enforced there at claim time via a per-key database lock. The
        # default Huey path is unchanged.
        return job

    # Huey engine (default): enqueue to the per-job Huey execution pool.
    # Only propagate workspace to subprocess when workspaces are enabled
    workspace = job.workspace if MLFLOW_ENABLE_WORKSPACES.get() else None
    huey_instance = _get_or_init_huey_instance(fn_meta.name)
    huey_instance.submit_task(
        job.job_id,
        workspace,
        fn_meta.name,
        params,
        timeout,
        fn_meta.exclusive,
        extra_envs,
    )

    return job


def get_job(job_id: str) -> JobEntity:
    """
    Get the job entity by the job id.

    Note:
        This is a server-side API, and it requires MLflow server configures
        backend store URI to database URI.

    Args:
        job_id: The job id.

    Returns:
        The job entity. If the job does not exist, error is raised.
    """
    job_store = _get_job_store()
    return job_store.get_job(job_id)


def cancel_job(job_id: str) -> JobEntity:
    """
    Cancel a job by its ID.

    Args:
        job_id: The ID of the job to cancel

    Returns:
        The job entity

    Raises:
        MlflowException: If job with the given ID is not found
    """
    job_store = _get_job_store()
    # Imported here: the detection job module imports this one.
    from mlflow.genai.discovery.job import (
        _ISSUE_DETECTION_JOB_NAMES,
        end_cancelled_detection_run,
    )

    if job_store.get_job(job_id).job_name in _ISSUE_DETECTION_JOB_NAMES:
        # This conditional transition excludes a concurrent claim: no worker can create or
        # finish a run after a pending cancellation is reconciled here.
        if job := job_store.cancel_job(job_id, pending_only=True):
            record_issue_detection_cancellation(job)
            end_cancelled_detection_run(job)
            return job
    job = job_store.cancel_job(job_id)
    record_issue_detection_cancellation(job)
    return job
