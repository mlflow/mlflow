import importlib
import os
import sys
import threading
from typing import Any
from unittest import mock

import pytest

import mlflow.server.jobs
from mlflow.entities._job_status import JobStatus
from mlflow.exceptions import MlflowException
from mlflow.server.constants import PERIODIC_TASKS_LEASE_KEY, PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR
from mlflow.server.jobs.executor import (
    AbstractJobExecutor,
    JobExecutionContext,
    JobExecutorConfig,
    JobRecoveryResult,
    JobResult,
)
from mlflow.server.jobs.executor_registry import (
    ENTRY_POINT_GROUP,
    JobExecutorRegistry,
    _build_executor_config_from_env,
    _register_default_executors,
    get_executor_registry,
    shutdown_executor_registry,
    validate_executor_config,
    warm_executor_registry_in_background,
)
from mlflow.store.jobs.abstract_store import SchedulerLeaseOwner
from mlflow.utils.environment import _PythonEnv
from mlflow.utils.os import is_windows


class StubExecutor(AbstractJobExecutor):
    """Minimal concrete executor for testing."""

    def __init__(self, config: JobExecutorConfig) -> None:
        super().__init__(config)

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
        pass

    def wait_for_job(self, job_id: str) -> JobResult:
        return JobResult(status=JobStatus.SUCCEEDED)

    def cancel_job(self, job_id: str) -> None:
        pass

    def recover_jobs(self, unfinished_job_ids: list[str]) -> list[JobRecoveryResult]:
        return []


class FailingRequirementsExecutor(StubExecutor):
    """Executor whose check_requirements raises."""

    def check_requirements(self) -> None:
        raise MlflowException("Docker daemon is not running")


class RemoteExecutor(StubExecutor):
    """Executor that declares remote execution, which is not supported yet."""

    @property
    def remote_execution(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# JobExecutorRegistry unit tests
# ---------------------------------------------------------------------------


def test_register_and_get():
    registry = JobExecutorRegistry()
    executor = StubExecutor(registry.config)
    registry.register("test-backend", executor)

    assert registry.get("test-backend") is executor
    assert "test-backend" in registry.get_registered_names()


def test_register_duplicate_name_raises():
    registry = JobExecutorRegistry()
    executor = StubExecutor(registry.config)
    registry.register("dup", executor)

    with pytest.raises(MlflowException, match="already registered"):
        registry.register("dup", StubExecutor(registry.config))


def test_get_unknown_name_raises():
    registry = JobExecutorRegistry()

    with pytest.raises(MlflowException, match="No job executor backend registered"):
        registry.get("nonexistent")


def test_get_unknown_name_lists_available():
    registry = JobExecutorRegistry()
    registry.register("alpha", StubExecutor(registry.config))

    with pytest.raises(MlflowException, match="alpha"):
        registry.get("nonexistent")


def test_validate_backends_success():
    registry = JobExecutorRegistry()
    registry.register("local", StubExecutor(registry.config))

    registry.validate_backends("local")


def test_validate_backends_failing_requirements():
    registry = JobExecutorRegistry()
    registry.register("docker", FailingRequirementsExecutor(registry.config))

    with pytest.raises(MlflowException, match="Docker daemon is not running"):
        registry.validate_backends("docker")


def test_validate_backends_rejects_remote_executor():
    registry = JobExecutorRegistry()
    registry.register("remote", RemoteExecutor(registry.config))

    with pytest.raises(MlflowException, match="remote_execution=True, which is not supported yet"):
        registry.validate_backends("remote")


def test_validate_backends_unknown_name():
    registry = JobExecutorRegistry()

    with pytest.raises(MlflowException, match="No job executor backend registered"):
        registry.validate_backends("missing")


def test_get_registered_names_sorted():
    registry = JobExecutorRegistry()
    registry.register("zulu", StubExecutor(registry.config))
    registry.register("alpha", StubExecutor(registry.config))

    assert registry.get_registered_names() == ["alpha", "zulu"]


def test_custom_config_propagated():
    config = JobExecutorConfig(max_retries=10, default_timeout=7200.0)
    registry = JobExecutorRegistry(config)
    registry.register("test", StubExecutor(config))

    assert registry.get("test").config.max_retries == 10
    assert registry.get("test").config.default_timeout == 7200.0


# ---------------------------------------------------------------------------
# Built-in registration
# ---------------------------------------------------------------------------


def test_register_default_executors():
    from mlflow.server.jobs.docker_executor import DockerJobExecutor
    from mlflow.server.jobs.local_executor import LocalJobExecutor

    registry = JobExecutorRegistry()
    _register_default_executors(registry)

    assert "local" in registry.get_registered_names()
    assert isinstance(registry.get("local"), LocalJobExecutor)
    assert isinstance(registry.get("docker"), DockerJobExecutor)


# ---------------------------------------------------------------------------
# Entry-point discovery
# ---------------------------------------------------------------------------


def _make_entry_point(name: str, executor_cls: type):
    """Create a mock entry point that loads to the given class."""
    ep = mock.Mock()
    ep.name = name
    ep.value = f"{executor_cls.__module__}:{executor_cls.__qualname__}"
    ep.load.return_value = executor_cls
    return ep


def test_discover_and_register_from_entry_points():
    ep = _make_entry_point("remote", StubExecutor)

    registry = JobExecutorRegistry()
    with mock.patch(
        "mlflow.server.jobs.executor_registry.get_entry_points", return_value=[ep]
    ) as mock_get_entry_points:
        registry.discover_and_register()

    mock_get_entry_points.assert_called_once_with(ENTRY_POINT_GROUP)
    ep.load.assert_called_once_with()
    assert "remote" in registry.get_registered_names()
    assert isinstance(registry.get("remote"), StubExecutor)


def test_discover_entry_point_conflicting_with_builtin_raises():
    ep = _make_entry_point("local", StubExecutor)

    registry = JobExecutorRegistry()
    _register_default_executors(registry)

    with mock.patch(
        "mlflow.server.jobs.executor_registry.get_entry_points", return_value=[ep]
    ) as mock_get_entry_points:
        with pytest.raises(MlflowException, match="conflicts with an already-registered"):
            registry.discover_and_register()

    mock_get_entry_points.assert_called_once_with(ENTRY_POINT_GROUP)
    ep.load.assert_not_called()


def test_discover_non_executor_class_skips_with_warning():
    ep = _make_entry_point("bad", dict)

    registry = JobExecutorRegistry()
    with mock.patch(
        "mlflow.server.jobs.executor_registry.get_entry_points", return_value=[ep]
    ) as mock_get_entry_points:
        registry.discover_and_register()

    mock_get_entry_points.assert_called_once_with(ENTRY_POINT_GROUP)
    ep.load.assert_called_once_with()
    assert "bad" not in registry.get_registered_names()


def test_discover_import_failure_skips_with_warning():
    ep = mock.Mock()
    ep.name = "broken"
    ep.value = "nonexistent.module:Cls"
    ep.load.side_effect = ImportError("No module named 'nonexistent'")

    registry = JobExecutorRegistry()
    with mock.patch(
        "mlflow.server.jobs.executor_registry.get_entry_points", return_value=[ep]
    ) as mock_get_entry_points:
        registry.discover_and_register()

    mock_get_entry_points.assert_called_once_with(ENTRY_POINT_GROUP)
    ep.load.assert_called_once_with()
    assert "broken" not in registry.get_registered_names()


# ---------------------------------------------------------------------------
# Config from environment
# ---------------------------------------------------------------------------


def test_build_executor_config_from_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY", "2")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY", "30")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "7")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_DEFAULT_TIMEOUT", "120")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_LEASE_TTL", "45")

    config = _build_executor_config_from_env()

    assert config.retry_base_delay == 2
    assert config.retry_max_delay == 30
    assert config.max_retries == 7
    assert config.default_timeout == 120
    assert config.job_lease_ttl == 45


@pytest.mark.parametrize("lease_ttl", ["0.59", "nan", "inf"])
def test_build_executor_config_rejects_invalid_lease_ttl(monkeypatch, lease_ttl):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_LEASE_TTL", lease_ttl)

    with pytest.raises(MlflowException, match="must be finite and at least 0.6 seconds"):
        _build_executor_config_from_env()


def test_build_executor_config_accepts_minimum_lease_ttl(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_LEASE_TTL", "0.6")

    assert _build_executor_config_from_env().job_lease_ttl == 0.6


# ---------------------------------------------------------------------------
# Lazy global singleton
# ---------------------------------------------------------------------------


def test_get_executor_registry_lazy_init(monkeypatch):
    import mlflow.server.jobs.executor_registry as mod

    mod._global_registry = None
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "local")
    monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)
    monkeypatch.setattr(
        "mlflow.server.jobs.local_executor.LocalJobExecutor.check_requirements",
        lambda self: None,
    )

    with mock.patch("mlflow.server.jobs.executor_registry.get_entry_points", return_value=[]):
        registry = get_executor_registry()

    assert "local" in registry.get_registered_names()

    # Second call returns the same cached instance
    assert get_executor_registry() is registry

    shutdown_executor_registry()


@pytest.fixture
def executor_engine_server(monkeypatch, tmp_path):
    """The environment of a server process that runs jobs on the executor engine."""
    import mlflow.server.jobs.executor_registry as mod

    monkeypatch.setattr(mod, "_global_registry", None)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
    monkeypatch.setenv("_MLFLOW_SERVER_FILE_STORE", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "local")
    monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)
    with mock.patch("mlflow.server.jobs.executor_registry.get_entry_points", return_value=[]):
        yield mod
    shutdown_executor_registry()


@pytest.mark.skipif(is_windows(), reason="Job execution not supported on Windows")
def test_warm_executor_registry_builds_the_registry_on_the_executor_engine(
    executor_engine_server, monkeypatch
):
    check = mock.Mock()
    monkeypatch.setattr(
        "mlflow.server.jobs.local_executor.LocalJobExecutor.check_requirements", check
    )

    warm_executor_registry_in_background().join(10)

    check.assert_called_once()
    assert executor_engine_server._global_registry is not None
    # Later job submissions reuse it without checking the backends again.
    assert get_executor_registry() is executor_engine_server._global_registry
    check.assert_called_once()


@pytest.mark.skipif(is_windows(), reason="Job execution not supported on Windows")
def test_warm_executor_registry_logs_a_failed_check_and_leaves_it_for_first_use(
    executor_engine_server, monkeypatch, caplog
):
    check = mock.Mock(side_effect=MlflowException("The Docker daemon is not reachable"))
    monkeypatch.setattr(
        "mlflow.server.jobs.local_executor.LocalJobExecutor.check_requirements", check
    )

    warm_executor_registry_in_background().join(10)

    assert executor_engine_server._global_registry is None
    assert "The Docker daemon is not reachable" in caplog.text
    # The first job submission checks the backends again.
    check.side_effect = None
    assert get_executor_registry() is executor_engine_server._global_registry
    assert check.call_count == 2


@pytest.mark.skipif(is_windows(), reason="Job execution not supported on Windows")
def test_warm_executor_registry_in_background_does_not_block_the_caller(
    executor_engine_server, monkeypatch
):
    release = threading.Event()
    build = mock.Mock(side_effect=lambda: release.wait(10))
    monkeypatch.setattr(executor_engine_server, "get_executor_registry", build)

    thread = warm_executor_registry_in_background()

    # The caller gets the thread back while the check is still running.
    assert thread.is_alive()
    assert thread.daemon
    release.set()
    thread.join(10)
    build.assert_called_once()


@pytest.mark.skipif(is_windows(), reason="Job execution not supported on Windows")
def test_warm_executor_registry_in_background_logs_an_unexpected_error(
    executor_engine_server, monkeypatch, caplog
):
    monkeypatch.setattr(
        executor_engine_server,
        "get_executor_registry",
        mock.Mock(side_effect=RuntimeError("unexpected")),
    )

    warm_executor_registry_in_background().join(10)

    assert "Could not check the job executor backends" in caplog.text
    assert "unexpected" in caplog.text


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", None),
        ("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "huey"),
        ("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "false"),
        ("_MLFLOW_SERVER_FILE_STORE", None),
    ],
)
def test_warm_executor_registry_in_background_starts_no_thread_without_the_executor_engine(
    executor_engine_server, monkeypatch, setting, value
):
    # A thread importing modules while the process forks can deadlock the child, so processes
    # that have no registry to build must not start one.
    if value is None:
        monkeypatch.delenv(setting)
    else:
        monkeypatch.setenv(setting, value)
    thread_class = mock.Mock(wraps=threading.Thread)
    monkeypatch.setattr(executor_engine_server.threading, "Thread", thread_class)

    assert warm_executor_registry_in_background() is None
    thread_class.assert_not_called()
    assert executor_engine_server._global_registry is None


def _import_periodic_tasks_consumer(monkeypatch, warm):
    module = "mlflow.server.jobs._periodic_tasks_consumer"
    # Import the module fresh, and restore the original afterwards.
    monkeypatch.delitem(sys.modules, module, raising=False)
    monkeypatch.delattr(mlflow.server.jobs, "_periodic_tasks_consumer", raising=False)
    monkeypatch.setattr("mlflow.server.jobs.logging_utils.configure_logging_for_jobs", mock.Mock())
    monkeypatch.setattr("mlflow.server.jobs.utils._exit_when_orphaned", mock.Mock())
    get_huey = mock.Mock()
    monkeypatch.setattr("mlflow.server.jobs.utils._get_or_init_huey_instance", get_huey)
    register = mock.Mock()
    monkeypatch.setattr("mlflow.server.jobs.utils.register_periodic_tasks", register)
    monkeypatch.setattr(
        "mlflow.server.jobs.executor_registry.warm_executor_registry_in_background", warm
    )
    monkeypatch.setenv(PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR, "owner")
    importlib.import_module(module)
    register.assert_called_once_with(
        get_huey.return_value.instance,
        scheduler_owner=SchedulerLeaseOwner(PERIODIC_TASKS_LEASE_KEY, "owner"),
    )
    get_huey.assert_called_once()
    assert PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR not in os.environ


def test_periodic_tasks_consumer_checks_the_executor_backends_when_it_starts(monkeypatch):
    warm = mock.Mock()

    _import_periodic_tasks_consumer(monkeypatch, warm)

    warm.assert_called_once()


def test_periodic_tasks_consumer_starts_when_the_check_cannot_start(monkeypatch, caplog):
    warm = mock.Mock(side_effect=RuntimeError("can't start new thread"))

    _import_periodic_tasks_consumer(monkeypatch, warm)

    warm.assert_called_once()
    assert "Could not start checking the job executor backends" in caplog.text


def test_shutdown_executor_registry_is_idempotent():
    shutdown_executor_registry()
    shutdown_executor_registry()


# ---------------------------------------------------------------------------
# Early validation (called from _run_server)
# ---------------------------------------------------------------------------


def test_validate_executor_config_succeeds(monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "local")
    monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)
    monkeypatch.setattr(
        "mlflow.server.jobs.local_executor.LocalJobExecutor.check_requirements",
        lambda self: None,
    )

    with mock.patch("mlflow.server.jobs.executor_registry.get_entry_points", return_value=[]):
        validate_executor_config()


def test_validate_executor_config_rejects_invalid_lease_ttl(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_LEASE_TTL", "nan")

    with pytest.raises(MlflowException, match="must be finite and at least 0.6 seconds"):
        validate_executor_config()


def test_validate_executor_config_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "nonexistent")
    monkeypatch.delenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", raising=False)

    with mock.patch("mlflow.server.jobs.executor_registry.get_entry_points", return_value=[]):
        with pytest.raises(MlflowException, match="No job executor backend registered"):
            validate_executor_config()


# ---------------------------------------------------------------------------
# AbstractJobExecutor defaults
# ---------------------------------------------------------------------------


def test_executor_remote_execution_defaults_to_false():
    executor = StubExecutor(JobExecutorConfig())
    assert executor.remote_execution is False


def test_executor_check_requirements_default_is_noop():
    executor = StubExecutor(JobExecutorConfig())
    executor.check_requirements()


@pytest.mark.parametrize("default_backend", ["local", "docker"])
def test_validate_executor_config_rejects_custom_scorer_backend_without_executor_engine(
    monkeypatch, default_backend
):
    # Rejected even when the default backend names the same backend: without the executor engine,
    # jobs never run on a backend.
    monkeypatch.delenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", raising=False)
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", default_backend)
    monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "docker")

    with pytest.raises(
        MlflowException, match="requires MLFLOW_SERVER_JOB_EXECUTION_ENGINE=executor"
    ):
        validate_executor_config()


def test_validate_executor_config_allows_local_custom_scorer_backend_without_executor_engine(
    monkeypatch,
):
    monkeypatch.delenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", raising=False)
    monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "local")
    monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "local")
    monkeypatch.setattr(
        "mlflow.server.jobs.local_executor.LocalJobExecutor.check_requirements",
        lambda self: None,
    )

    with mock.patch("mlflow.server.jobs.executor_registry.get_entry_points", return_value=[]):
        validate_executor_config()
