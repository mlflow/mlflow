import importlib
import logging
import os
import secrets
import shlex
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import types
import uuid
import warnings
from pathlib import Path

_logger = logging.getLogger("mlflow.server")

from flask import Flask, Response, current_app, has_request_context, send_from_directory
from packaging.version import Version

from mlflow.environment_variables import (
    _MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY,
    _MLFLOW_AUTH_ADMIN_BOOTSTRAPPED,
    _MLFLOW_IN_JOB_EXECUTOR,
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    _MLFLOW_SERVER_BOOT_ID,
    _MLFLOW_SERVER_TLS_LISTENER,
    _MLFLOW_SGI_NAME,
    MLFLOW_ARTIFACTS_PRESIGNED_ONLY,
    MLFLOW_FLASK_SERVER_SECRET_KEY,
    MLFLOW_SERVER_ENABLE_JOB_EXECUTION,
    MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS,
    MLFLOW_SQL_TRACE_ROLLUPS_ENABLED,
)
from mlflow.exceptions import MlflowException
from mlflow.server import handlers
from mlflow.server.constants import (
    ARTIFACT_ROOT_ENV_VAR,
    ARTIFACTS_DESTINATION_ENV_VAR,
    ARTIFACTS_ONLY_ENV_VAR,
    BACKEND_STORE_URI_ENV_VAR,
    HUEY_STORAGE_PATH_ENV_VAR,
    PROMETHEUS_EXPORTER_ENV_VAR,
    READ_REPLICA_BACKEND_STORE_URI_ENV_VAR,
    REGISTRY_STORE_URI_ENV_VAR,
    SECRETS_CACHE_MAX_SIZE_ENV_VAR,
    SECRETS_CACHE_TTL_ENV_VAR,
    SERVE_ARTIFACTS_ENV_VAR,
)
from mlflow.server.handlers import (
    STATIC_PREFIX_ENV_VAR,
    _add_static_prefix,
    _search_datasets_handler,
    create_promptlab_run_handler,
    gateway_proxy_handler,
    get_artifact_handler,
    get_logged_model_artifact_handler,
    get_metric_history_bulk_handler,
    get_metric_history_bulk_interval_handler,
    get_model_version_artifact_handler,
    get_trace_artifact_handler,
    get_ui_telemetry_handler,
    post_ui_telemetry_handler,
    upload_artifact_handler,
)
from mlflow.server.jobs.executor import EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE
from mlflow.server.jobs.executor_registry import warm_executor_registry_in_background
from mlflow.server.workspace_helpers import (
    workspace_before_request_handler,
    workspace_teardown_request_handler,
)
from mlflow.utils import get_installed_version
from mlflow.utils.os import is_windows
from mlflow.utils.plugins import get_entry_points
from mlflow.utils.process import ShellCommandException, _exec_cmd
from mlflow.version import VERSION

REL_STATIC_DIR = "js/build"

app = Flask(__name__, static_folder=REL_STATIC_DIR)
_flask_version = get_installed_version("flask")
IS_FLASK_V1 = _flask_version is not None and _flask_version < Version("2.0")


def _is_serving_request() -> bool:
    # Code running in this app's request context is server code, whichever WSGI/ASGI server runs
    # the app.
    return has_request_context() and current_app._get_current_object() is app


is_running_as_server = (
    "gunicorn" in sys.modules
    or "uvicorn" in sys.modules
    or "waitress" in sys.modules
    or os.environ.get(BACKEND_STORE_URI_ENV_VAR)
    or os.environ.get(SERVE_ARTIFACTS_ENV_VAR)
)

if is_running_as_server:
    from mlflow.server import security

    security.init_security_middleware(app)

app.before_request(workspace_before_request_handler)
app.teardown_request(workspace_teardown_request_handler)

_executor_registry_warm_lock = threading.Lock()
_executor_registry_warm_started = False


@app.before_request
def _warm_executor_registry_on_first_request():
    """Check the job executor backends on a gunicorn or waitress worker's first request.

    uvicorn workers do this when they start (the FastAPI lifespan). gunicorn and waitress serve
    this Flask app, which has no startup hook, so their workers do it here, once, in a background
    thread. See ``warm_executor_registry_in_background``.
    """
    global _executor_registry_warm_started
    if _executor_registry_warm_started:
        return
    with _executor_registry_warm_lock:
        if _executor_registry_warm_started:
            return
        _executor_registry_warm_started = True
    if _MLFLOW_SGI_NAME.get() not in ("gunicorn", "waitress"):
        return
    try:
        warm_executor_registry_in_background()
    except Exception:
        _logger.warning("Could not start checking the job executor backends", exc_info=True)


for http_path, handler, methods in handlers.get_endpoints():
    app.add_url_rule(http_path, handler.__name__, handler, methods=methods)

if os.environ.get(PROMETHEUS_EXPORTER_ENV_VAR):
    from mlflow.server.prometheus_exporter import activate_prometheus_exporter

    prometheus_metrics_path = os.environ.get(PROMETHEUS_EXPORTER_ENV_VAR)
    os.makedirs(prometheus_metrics_path, exist_ok=True)
    activate_prometheus_exporter(app)


# Provide a health check endpoint to ensure the application is responsive
@app.route(_add_static_prefix("/health"))
def health():
    return "OK", 200


# Provide an endpoint to query the version of mlflow running on the server
@app.route(_add_static_prefix("/version"))
def version():
    return VERSION, 200


# Serve the "get-artifact" route.
@app.route(_add_static_prefix("/get-artifact"))
def serve_artifacts():
    return get_artifact_handler()


# Serve the "model-versions/get-artifact" route.
@app.route(_add_static_prefix("/model-versions/get-artifact"))
def serve_model_version_artifact():
    return get_model_version_artifact_handler()


# Serve the "metrics/get-history-bulk" route.
@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/metrics/get-history-bulk"))
def serve_get_metric_history_bulk():
    return get_metric_history_bulk_handler()


# Serve the "metrics/get-history-bulk-interval" route.
@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/metrics/get-history-bulk-interval"))
def serve_get_metric_history_bulk_interval():
    return get_metric_history_bulk_interval_handler()


# Serve the "experiments/search-datasets" route.
@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/experiments/search-datasets"), methods=["POST"])
def serve_search_datasets():
    return _search_datasets_handler()


# Serve the "runs/create-promptlab-run" route.
@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/runs/create-promptlab-run"), methods=["POST"])
def serve_create_promptlab_run():
    return create_promptlab_run_handler()


@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/gateway-proxy"), methods=["POST", "GET"])
def serve_gateway_proxy():
    return gateway_proxy_handler()


@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/upload-artifact"), methods=["POST"])
def serve_upload_artifact():
    return upload_artifact_handler()


# Serve the "/get-trace-artifact" route to allow frontend to fetch trace artifacts
# and render them in the Trace UI. The request body should contain the request_id
# of the trace.
@app.route(_add_static_prefix("/ajax-api/2.0/mlflow/get-trace-artifact"), methods=["GET"])
@app.route(_add_static_prefix("/ajax-api/3.0/mlflow/get-trace-artifact"), methods=["GET"])
def serve_get_trace_artifact():
    return get_trace_artifact_handler()


@app.route(
    _add_static_prefix("/ajax-api/2.0/mlflow/logged-models/<model_id>/artifacts/files"),
    methods=["GET"],
)
def serve_get_logged_model_artifact(model_id: str):
    return get_logged_model_artifact_handler(model_id)


@app.route(_add_static_prefix("/ajax-api/3.0/mlflow/ui-telemetry"), methods=["GET"])
def serve_get_ui_telemetry():
    return get_ui_telemetry_handler()


@app.route(_add_static_prefix("/ajax-api/3.0/mlflow/ui-telemetry"), methods=["POST"])
def serve_post_ui_telemetry():
    return post_ui_telemetry_handler()


# We expect the react app to be built assuming it is hosted at /static-files, so that requests for
# CSS/JS resources will be made to e.g. /static-files/main.css and we can handle them here.
# The files are hashed based on source code, so ok to send Cache-Control headers via max_age.
@app.route(_add_static_prefix("/static-files/<path:path>"))
def serve_static_file(path):
    if IS_FLASK_V1:
        return send_from_directory(app.static_folder, path, cache_timeout=2419200)
    else:
        return send_from_directory(app.static_folder, path, max_age=2419200)


# Serve the index.html for the React App for all other routes.
@app.route(_add_static_prefix("/"))
def serve():
    if os.path.exists(os.path.join(app.static_folder, "index.html")):
        return send_from_directory(app.static_folder, "index.html")

    text = textwrap.dedent(
        """
    Unable to display MLflow UI - landing page (index.html) not found.

    You are very likely running the MLflow server using a source installation of the Python MLflow
    package.

    If you are a developer making MLflow source code changes and intentionally running a source
    installation of MLflow, you can view the UI by running the Javascript dev server:
    https://github.com/mlflow/mlflow/blob/master/CONTRIBUTING.md#running-the-javascript-dev-server

    Otherwise, uninstall MLflow via 'pip uninstall mlflow', reinstall an official MLflow release
    from PyPI via 'pip install mlflow', and rerun the MLflow server.
    """
    )
    return Response(text, mimetype="text/plain")


def _find_app(app_name: str) -> str:
    apps = get_entry_points("mlflow.app")
    for app in apps:
        if app.name == app_name:
            return app.value

    raise MlflowException(
        f"Failed to find app '{app_name}'. Available apps: {[a.name for a in apps]}"
    )


def _is_factory(app: str) -> bool:
    """
    Returns True if the given app is a factory function, False otherwise.

    Args:
        app: The app to check, e.g. "mlflow.server.app:app
    """
    module, obj_name = app.rsplit(":", 1)
    mod = importlib.import_module(module)
    obj = getattr(mod, obj_name)
    return isinstance(obj, types.FunctionType)


def get_app_client(app_name: str, *args, **kwargs):
    """
    Instantiate a client provided by an app.

    Args:
        app_name: The app name defined in `setup.py`, e.g., "basic-auth".
        args: Additional arguments passed to the app client constructor.
        kwargs: Additional keyword arguments passed to the app client constructor.

    Returns:
        An app client instance.
    """
    clients = get_entry_points("mlflow.app.client")
    for client in clients:
        if client.name == app_name:
            cls = client.load()
            return cls(*args, **kwargs)

    raise MlflowException(
        f"Failed to find client for '{app_name}'. Available clients: {[c.name for c in clients]}"
    )


def _build_waitress_command(waitress_opts, host, port, app_name, is_factory):
    opts = shlex.split(waitress_opts) if waitress_opts else []
    return [
        sys.executable,
        "-m",
        "waitress",
        *opts,
        f"--host={host}",
        f"--port={port}",
        "--ident=mlflow",
        *(["--call"] if is_factory else []),
        app_name,
    ]


def _build_gunicorn_command(gunicorn_opts, host, port, workers, app_name):
    bind_address = f"{host}:{port}"
    opts = shlex.split(gunicorn_opts) if gunicorn_opts else []
    return [
        sys.executable,
        "-m",
        "gunicorn",
        *opts,
        "-b",
        bind_address,
        "-w",
        str(workers),
        app_name,
    ]


_UVICORN_LOG_CONFIG = Path(__file__).parent / "uvicorn_log_config.yaml"


def _uvicorn_opts_enable_tls(uvicorn_opts: str | None) -> bool:
    """Whether ``--uvicorn-opts`` makes uvicorn terminate TLS itself.

    Uvicorn serves HTTPS as soon as either ``--ssl-keyfile`` or ``--ssl-certfile`` is given.
    """
    opts = shlex.split(uvicorn_opts) if uvicorn_opts else []
    return any(
        opt == flag or opt.startswith(f"{flag}=")
        for opt in opts
        for flag in ("--ssl-keyfile", "--ssl-certfile")
    )


def _build_uvicorn_command(
    uvicorn_opts, host, port, workers, app_name, env_file=None, is_factory=False
):
    """Build command to run uvicorn server."""
    opts = shlex.split(uvicorn_opts) if uvicorn_opts else []
    if not any(o == "--log-config" or o.startswith("--log-config=") for o in opts):
        opts.extend(["--log-config", str(_UVICORN_LOG_CONFIG)])
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        *opts,
        "--host",
        host,
        "--port",
        str(port),
        "--workers",
        str(workers),
    ]
    if env_file:
        cmd.extend(["--env-file", env_file])
    if is_factory:
        cmd.append("--factory")
    cmd.append(app_name)
    return cmd


def _bootstrap_basic_auth() -> None:
    """Validate the basic-auth configuration and create the admin user before spawning workers.

    A missing secret key, a malformed page token key or a missing/insecure bootstrap password
    then fails ``mlflow server`` with one error instead of an endless loop of the uvicorn
    supervisor restarting crashed workers.
    """
    # `mlflow.server.auth` requires the optional `auth` extra, so only import it when needed.
    from mlflow.server.auth import (
        bootstrap_admin_user,
        get_flask_server_secret_key,
        get_page_token_encryption_key,
    )

    get_flask_server_secret_key()
    get_page_token_encryption_key()
    bootstrap_admin_user()


# How long the server gets to stop after the job runner failed, before it is killed. The server
# waits for open connections (for example streaming responses) without a time limit of its own.
_SERVER_STOP_TIMEOUT_SECONDS = 30
_JOB_RUNNER_STOP_TIMEOUT_SECONDS = 15

# Windows has no SIGKILL.
_SIGKILL = getattr(signal, "SIGKILL", None)


def _watch_job_runner(
    job_runner_proc, server_proc, shutting_down: threading.Event, runner_failed: threading.Event
) -> None:
    """Wait for the job runner, and stop the server if the runner failed while the server runs.

    The runner failed when it exits with ``EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE``, or is killed with
    SIGKILL (for example by the out-of-memory killer). Other exits, such as a SIGTERM, are also how
    the runner stops when the server stops, so they are not treated as failures.
    """
    returncode = job_runner_proc.wait()
    if returncode == EXECUTOR_JOB_RUNNER_FATAL_EXIT_CODE:
        reason = f"exited with code {returncode}. See the job runner's error above"
    elif _SIGKILL is not None and returncode == -_SIGKILL:
        reason = "was killed with SIGKILL, for example by the out-of-memory killer"
    else:
        return
    if shutting_down.is_set() or server_proc.poll() is not None:
        return
    _logger.error("The job runner %s. No jobs can run, so the server is stopping.", reason)
    runner_failed.set()
    server_proc.terminate()
    try:
        server_proc.wait(timeout=_SERVER_STOP_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        _logger.error(
            "The server did not stop within %s seconds; killing it.", _SERVER_STOP_TIMEOUT_SECONDS
        )
        server_proc.kill()


def _stop_server_if_job_runner_exits(
    job_runner_proc, server_proc, shutting_down: threading.Event
) -> threading.Event:
    """Stop the server when the job runner fails while the server is still running.

    Nothing restarts the job runner, so a server whose runner failed would keep serving requests
    while no job runs. Stopping it makes the failure visible, and lets a process manager restart
    the server. Returns an event that is set when the runner failed.
    """
    runner_failed = threading.Event()
    threading.Thread(
        target=_watch_job_runner,
        args=(job_runner_proc, server_proc, shutting_down, runner_failed),
        name="job-runner-watcher",
        daemon=True,
    ).start()
    return runner_failed


def _run_server(
    *,
    file_store_path,
    read_replica_backend_store_uri=None,
    registry_store_uri,
    default_artifact_root,
    serve_artifacts,
    artifacts_only,
    artifacts_presigned_only=False,
    artifacts_destination,
    host,
    port,
    static_prefix=None,
    workers=None,
    gunicorn_opts=None,
    waitress_opts=None,
    expose_prometheus=None,
    app_name=None,
    uvicorn_opts=None,
    env_file=None,
    secrets_cache_ttl=None,
    secrets_cache_max_size=None,
):
    """
    Run the MLflow server, wrapping it in gunicorn, uvicorn, or waitress on windows

    Args:
        static_prefix: If set, the index.html asset will be served from the path static_prefix.
                       If left None, the index.html asset will be served from the root path.
        uvicorn_opts: Additional options for uvicorn server.

    Returns:
        None
    """
    env_map = {}
    if file_store_path:
        env_map[BACKEND_STORE_URI_ENV_VAR] = file_store_path
    if read_replica_backend_store_uri:
        env_map[READ_REPLICA_BACKEND_STORE_URI_ENV_VAR] = read_replica_backend_store_uri
    if registry_store_uri:
        env_map[REGISTRY_STORE_URI_ENV_VAR] = registry_store_uri
    if default_artifact_root:
        env_map[ARTIFACT_ROOT_ENV_VAR] = default_artifact_root
    if serve_artifacts:
        env_map[SERVE_ARTIFACTS_ENV_VAR] = "true"
    if artifacts_only:
        env_map[ARTIFACTS_ONLY_ENV_VAR] = "true"
    if artifacts_presigned_only:
        env_map[MLFLOW_ARTIFACTS_PRESIGNED_ONLY.name] = "true"
    if artifacts_destination:
        env_map[ARTIFACTS_DESTINATION_ENV_VAR] = artifacts_destination
    if static_prefix:
        env_map[STATIC_PREFIX_ENV_VAR] = static_prefix

    if expose_prometheus:
        env_map[PROMETHEUS_EXPORTER_ENV_VAR] = expose_prometheus

    if secrets_cache_ttl is not None:
        env_map[SECRETS_CACHE_TTL_ENV_VAR] = str(secrets_cache_ttl)
    if secrets_cache_max_size is not None:
        env_map[SECRETS_CACHE_MAX_SIZE_ENV_VAR] = str(secrets_cache_max_size)

    if secret_key := MLFLOW_FLASK_SERVER_SECRET_KEY.get():
        env_map[MLFLOW_FLASK_SERVER_SECRET_KEY.name] = secret_key

    # A per-boot id shared by all worker processes, used to distinguish sandbox containers of
    # this server generation from orphans left by a previous one during startup cleanup.
    env_map[_MLFLOW_SERVER_BOOT_ID.name] = uuid.uuid4().hex

    # This marker permits reconstructing custom scorer code, which the server process must never
    # do. It is meant to be set only inside job-executor subprocesses, so force it off for the
    # server workers in case it is present in the ambient environment.
    env_map[_MLFLOW_IN_JOB_EXECUTOR.name] = "false"

    # Determine which server we're using (only one should be true)
    using_gunicorn = gunicorn_opts is not None
    using_waitress = waitress_opts is not None
    using_uvicorn = not using_gunicorn and not using_waitress

    if using_uvicorn:
        env_map[_MLFLOW_SGI_NAME.name] = "uvicorn"
    elif using_waitress:
        env_map[_MLFLOW_SGI_NAME.name] = "waitress"
    elif using_gunicorn:
        env_map[_MLFLOW_SGI_NAME.name] = "gunicorn"

    if app_name is None:
        is_factory = False
        # For uvicorn, use the FastAPI app; for gunicorn/waitress, use the Flask app
        app = "mlflow.server.fastapi_app:app" if using_uvicorn else f"{__name__}:app"
    else:
        app = _find_app(app_name)
        is_factory = _is_factory(app)
        # `waitress` doesn't support `()` syntax for factory functions.
        # Instead, we need to use the `--call` flag.
        # Don't use () syntax if we're using uvicorn
        use_factory_syntax = not is_windows() and is_factory and not using_uvicorn
        app = f"{app}()" if use_factory_syntax else app
        if app_name == "basic-auth":
            _bootstrap_basic_auth()
            env_map[_MLFLOW_AUTH_ADMIN_BOOTSTRAPPED.name] = "true"

    # Determine which server to use
    if using_uvicorn:
        # Use uvicorn (default when no specific server options are provided)
        full_command = _build_uvicorn_command(
            uvicorn_opts, host, port, workers or 4, app, env_file, is_factory
        )
    elif using_waitress:
        # Use waitress if explicitly requested
        warnings.warn(
            "We recommend using uvicorn for improved performance. "
            "Please use uvicorn by default or specify '--uvicorn-opts' "
            "instead of '--waitress-opts'.",
            FutureWarning,
            stacklevel=2,
        )
        full_command = _build_waitress_command(waitress_opts, host, port, app, is_factory)
    elif using_gunicorn:
        # Use gunicorn if explicitly requested
        if sys.platform == "win32":
            raise MlflowException(
                "Gunicorn is not supported on Windows. "
                "Please use uvicorn (default) or specify '--waitress-opts'."
            )
        warnings.warn(
            "We recommend using uvicorn for improved performance. "
            "Please use uvicorn by default or specify '--uvicorn-opts' "
            "instead of '--gunicorn-opts'.",
            FutureWarning,
            stacklevel=2,
        )
        full_command = _build_gunicorn_command(gunicorn_opts, host, port, workers or 4, app)
    else:
        # This shouldn't happen given the logic in CLI, but handle it just in case
        raise MlflowException("No server configuration specified.")

    if not artifacts_only:
        from mlflow.tracing.trace_rollup_service import validate_sql_trace_rollup_startup

        validate_sql_trace_rollup_startup(file_store_path)

    # Check if job execution can be enabled (requirements met)
    job_execution_enabled = False
    job_execution_engine = None
    if MLFLOW_SERVER_ENABLE_JOB_EXECUTION.get():
        from mlflow.server.jobs.utils import _check_requirements

        try:
            _check_requirements(file_store_path)
            job_execution_enabled = True
        except Exception as e:
            if MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.get():
                raise MlflowException(
                    "SQL trace rollups require an available SQL job-execution backend."
                ) from e
            _logger.warning(
                f"MLflow job execution requirements not met ({e!s}). "
                "Server will start without job execution support. "
                "Errors will be surfaced at job invocation time."
            )

        if job_execution_enabled:
            from mlflow.server.jobs.executor_registry import validate_executor_config
            from mlflow.server.jobs.utils import get_job_execution_engine

            validate_executor_config()
            # Validate the engine selection before the server is spawned below, so an
            # invalid value fails fast instead of leaving an unmanaged server running.
            job_execution_engine = get_job_execution_engine()

            if MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.get():
                from mlflow.tracing.trace_rollup_service import (
                    validate_and_resolve_sql_trace_rollup_schedule,
                )

                validate_and_resolve_sql_trace_rollup_schedule()

    if app_name == "basic-auth":
        # Generate the token here (before forking uvicorn workers) so that all worker processes
        # and job subprocesses share the same token. Server-internal callers of the in-server
        # gateway (job workers, and the MLflow Assistant's gateway provider) authenticate their
        # own requests with it, so it must exist on any auth-enabled server, independent of
        # whether job execution is available.
        env_map[_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name] = secrets.token_hex(32)

        # Key for signing and verifying MLflow Assistant delegation credentials. Generated here so
        # all worker processes share it, but deliberately excluded from the job runner env below so
        # that code running in a job subprocess (e.g. a user-supplied scorer) cannot mint one. A
        # delegation credential is honored on any route, so its signing key must stay inside the
        # server workers that mint and verify it, never reaching an untrusted subprocess.
        env_map[_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name] = secrets.token_hex(32)

    if job_execution_enabled:
        # The `HUEY_STORAGE_PATH_ENV_VAR` is used by both MLflow server handler workers and
        # huey job runner (huey_consumer).
        env_map[HUEY_STORAGE_PATH_ENV_VAR] = (
            tempfile.mkdtemp(dir="/dev/shm")  # Use in-memory file system if possible
            if os.path.exists("/dev/shm")
            else tempfile.mkdtemp()
        )

    # Whether server self-calls (e.g. the Assistant's gateway provider) must speak HTTPS to the
    # listener; see mlflow.server.asgi_utils.get_server_self_url. Written for every launch this
    # command owns, so a value inherited from the environment (a parent server that terminates
    # TLS) cannot make a child server without TLS call itself over HTTPS.
    env_map[_MLFLOW_SERVER_TLS_LISTENER.name] = (
        "true" if using_uvicorn and _uvicorn_opts_enable_tls(uvicorn_opts) else "false"
    )

    server_proc = _exec_cmd(
        full_command,
        extra_env=env_map,
        capture_output=False,
        synchronous=False,
    )

    shutting_down = threading.Event()

    def _forward_signal(signum, _frame):
        """Forward signals to the child server process to enable graceful shutdown."""
        shutting_down.set()
        if server_proc.poll() is not None:
            return
        try:
            server_proc.send_signal(signum)
        except ProcessLookupError:
            pass

    signal.signal(signal.SIGTERM, _forward_signal)
    signal.signal(signal.SIGINT, _forward_signal)

    job_runner_failed = None
    job_runner_proc = None
    wait_for_job_runner = False
    if job_execution_enabled:
        from mlflow.environment_variables import MLFLOW_GATEWAY_URI, MLFLOW_TRACKING_URI
        from mlflow.server.jobs.utils import (
            _EXECUTOR_JOB_EXECUTION_ENGINE,
            _launch_job_execution_runner,
            _uses_single_scheduler,
        )

        server_uri = f"http://{host}:{port}{static_prefix or ''}"
        job_env = {
            **env_map,
            # Periodic services initialize the primary store once from the supported public
            # server configuration instead of resolving it indirectly through MLFLOW_TRACKING_URI
            # (which intentionally points back to this HTTP server for normal job code).
            "MLFLOW_BACKEND_STORE_URI": file_store_path,
            # Set tracking URI environment variable for job runner
            # so that all job processes inherit it.
            MLFLOW_TRACKING_URI.name: server_uri,
        }
        if default_artifact_root:
            job_env["MLFLOW_DEFAULT_ARTIFACT_ROOT"] = default_artifact_root
        # Withhold the Assistant delegation signing key from the job runner (and thus from any
        # user-supplied code a job runs): only the server workers that mint and verify delegation
        # credentials may hold it. Job subprocesses authenticate their own gateway calls with the
        # internal gateway token instead.
        job_env.pop(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, None)
        # Set gateway URI for job workers if not already set. Jobs may call
        # _get_tracking_store() which overwrites MLFLOW_TRACKING_URI with the backend
        # store URI (e.g., sqlite://). MLFLOW_GATEWAY_URI preserves the HTTP URI for
        # gateway routing (e.g., judge LLM calls via /gateway/mlflow/v1/).
        if not MLFLOW_GATEWAY_URI.is_set():
            job_env[MLFLOW_GATEWAY_URI.name] = server_uri
        wait_for_job_runner = (
            MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS.get()
            and _uses_single_scheduler(job_env.get(BACKEND_STORE_URI_ENV_VAR))
        )
        job_runner_proc = _launch_job_execution_runner(job_env, server_proc.pid)
        # The executor engine's runner exits when it cannot start, for example when it cannot
        # prepare the docker job image; the default engine's runner does not exit on its own.
        if job_execution_engine == _EXECUTOR_JOB_EXECUTION_ENGINE:
            job_runner_failed = _stop_server_if_job_runner_exits(
                job_runner_proc, server_proc, shutting_down
            )

    returncode = server_proc.wait()
    if (
        job_runner_proc is not None
        and wait_for_job_runner
        and (shutting_down.is_set() or returncode == 0)
    ):
        # The runner watches the server process and stops its periodic consumer when it exits.
        try:
            job_runner_proc.wait(timeout=_JOB_RUNNER_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            _logger.warning("The job runner did not finish shutting down before the timeout.")
    if job_runner_failed is not None and job_runner_failed.is_set():
        raise ShellCommandException("The job runner failed, so the server stopped.")
    if returncode != 0 and not shutting_down.is_set():
        raise ShellCommandException(f"The server process exited with code {returncode}.")
