import http.client
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import requests
from databricks.sdk.errors import PermissionDenied, ResourceDoesNotExist
from packaging.version import InvalidVersion

import mlflow.telemetry.utils
from mlflow.exceptions import MlflowException, RestException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE, RESOURCE_DOES_NOT_EXIST
from mlflow.telemetry.constant import (
    CONFIG_STAGING_URL,
    CONFIG_URL,
    FALLBACK_UI_CONFIG,
    UI_CONFIG_STAGING_URL,
    UI_CONFIG_URL,
)
from mlflow.telemetry.schemas import Environment
from mlflow.telemetry.utils import (
    _detect_agent,
    _detect_environment,
    _get_config_url,
    _get_databricks_context,
    _get_error_info,
    _get_exception_type,
    _is_in_spark_task,
    fetch_ui_telemetry_config,
    is_telemetry_disabled,
)


@pytest.mark.parametrize(
    ("env_var", "expected"),
    [
        ("KAGGLE_KERNEL_RUN_TYPE", Environment.KAGGLE.value),
        ("COLAB_RELEASE_TAG", Environment.COLAB.value),
        ("AZUREML_FRAMEWORK", Environment.AZURE_ML.value),
        ("SAGEMAKER_APP_TYPE", Environment.SAGEMAKER_STUDIO.value),
    ],
)
def test_detect_environment_from_env_var(monkeypatch, env_var, expected):
    monkeypatch.setenv(env_var, "some_value")
    assert _detect_environment() == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("demo", Environment.DEMO.value),
        ("staging", None),
    ],
)
def test_detect_environment_deployment_env(monkeypatch, value, expected):
    monkeypatch.setenv("MLFLOW_DEPLOYMENT_ENV", value)
    assert _detect_environment() == expected


def test_detect_environment_sagemaker_notebook(tmp_path, monkeypatch):
    metadata_file = tmp_path / "resource-metadata.json"
    metadata_file.write_text("{}")
    with patch("mlflow.telemetry.utils.Path") as mock_path:

        def path_side_effect(p):
            if p == "/opt/ml/metadata/resource-metadata.json":
                return metadata_file
            return Path(p)

        mock_path.side_effect = path_side_effect
        assert _detect_environment() == Environment.SAGEMAKER_NOTEBOOK


def test_detect_environment_docker(tmp_path, monkeypatch):
    dockerenv = tmp_path / ".dockerenv"
    dockerenv.touch()
    with patch("mlflow.telemetry.utils.Path") as mock_path:

        def path_side_effect(p):
            if p == "/.dockerenv":
                return dockerenv
            return Path(p)

        mock_path.side_effect = path_side_effect
        assert _detect_environment() == Environment.DOCKER


def test_detect_environment_none():
    assert _detect_environment() is None


@pytest.mark.parametrize(
    ("environment", "expected"),
    [
        ({"AI_AGENT": "custom-agent"}, "custom-agent"),
        ({"AI_AGENT": "codex-custom"}, "codex-custom"),
        ({"AI_AGENT": "claude-code_2-1-232_agent"}, "claude-code"),
        ({"CODEX_THREAD_ID": "thread-id"}, "codex"),
        ({"GEMINI_CLI": "1"}, "gemini-cli"),
        ({"COPILOT_CLI": "1"}, "copilot-cli"),
        ({"OPENCODE": "1"}, "opencode"),
        ({"CLINE_ACTIVE": "true"}, "cline"),
        ({"CLAUDECODE": "1"}, "claude-code"),
        ({"CURSOR_TRACE_ID": "trace-id"}, "cursor"),
        ({"CURSOR_AGENT": "1"}, "cursor-cli"),
        ({"KIRO_AGENT_PATH": "/path/to/kiro"}, "kiro"),
        ({"PI_CODING_AGENT": "1"}, "pi"),
    ],
)
def test_detect_agent(clear_os_environ, environment, expected):
    for name, value in environment.items():
        clear_os_environ.setenv(name, value)
    assert _detect_agent() == expected


@pytest.mark.parametrize("agent", ["", "contains spaces", "agent@1", "x" * 65])
def test_detect_agent_ignores_invalid_ai_agent(clear_os_environ, agent):
    clear_os_environ.setenv("AI_AGENT", agent)
    assert _detect_agent() is None


def test_detect_agent_none(clear_os_environ):
    assert _detect_agent() is None


@pytest.mark.parametrize(
    "environment",
    [
        {"COPILOT_MODEL": "gpt-5"},
        {"COPILOT_ALLOW_ALL": "1"},
        {"COPILOT_GITHUB_TOKEN": "token"},
        {"TERM_PROGRAM": "kiro"},
    ],
)
def test_detect_agent_ignores_non_agent_markers(clear_os_environ, environment):
    for name, value in environment.items():
        clear_os_environ.setenv(name, value)
    assert _detect_agent() is None


@pytest.mark.parametrize(
    "environment",
    [
        {"AGENT": "amp", "CLAUDECODE": "1"},
        {"CLAUDE_CODE": "1", "CLAUDE_CODE_IS_COWORK": "1"},
    ],
)
def test_detect_agent_ignores_unsupported_claude_variants(clear_os_environ, environment):
    for name, value in environment.items():
        clear_os_environ.setenv(name, value)
    assert _detect_agent() is None


def test_is_telemetry_disabled(monkeypatch, bypass_env_check):
    assert is_telemetry_disabled() is False

    with monkeypatch.context() as m:
        m.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        assert is_telemetry_disabled() is True

    assert is_telemetry_disabled() is False

    with monkeypatch.context() as m:
        m.setenv("DO_NOT_TRACK", "true")
        assert is_telemetry_disabled() is True


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("false", False),
        ("0", False),
    ],
)
def test_is_telemetry_disabled_do_not_track_values(monkeypatch, bypass_env_check, value, expected):
    monkeypatch.setenv("DO_NOT_TRACK", value)
    assert is_telemetry_disabled() is expected


def test_is_telemetry_disabled_does_not_disable_in_databricks(monkeypatch, bypass_env_check):
    # Running inside DBR / model serving must not disable telemetry — events
    # are routed to the workspace via _forward_to_databricks. The OSS branch
    # is independently gated inside TelemetryClient._process_records.
    monkeypatch.setattr(mlflow.telemetry.utils, "_IS_IN_DATABRICKS", True)
    assert is_telemetry_disabled() is False


def test_get_config_url(bypass_env_check):
    assert _get_config_url("1.0.0") == f"{CONFIG_URL}/1.0.0.json"
    assert _get_config_url("1.0.0.rc0") == f"{CONFIG_URL}/1.0.0.rc0.json"
    assert _get_config_url("1.0.0.dev0") == f"{CONFIG_STAGING_URL}/1.0.0.dev0.json"
    assert _get_config_url("1.0.0+abc") is None
    assert _get_config_url("1.0.0", is_ui=True) == f"{UI_CONFIG_URL}/1.0.0.json"
    assert _get_config_url("1.0.0.rc0", is_ui=True) == f"{UI_CONFIG_URL}/1.0.0.rc0.json"
    assert _get_config_url("1.0.0.dev0", is_ui=True) == f"{UI_CONFIG_STAGING_URL}/1.0.0.dev0.json"
    assert _get_config_url("1.0.0+abc", is_ui=True) is None


def test_fetch_ui_telemetry_config_fetch_success(bypass_env_check):
    mock_config = {
        "mlflow_version": "3.7.1.dev0",
        "disable_telemetry": False,
        "rollout_percentage": 100,
        "ingestion_url": "https://api.mlflow-telemetry.io/staging/log",
        "disable_sdks": [],
        "disable_os": [],
        "disable_events": [],
        "disable_ui_telemetry": False,
        "disable_ui_events": ["test_event"],
        "ui_rollout_percentage": 100,
    }

    with patch("requests.get") as mock_get:
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = mock_config
        mock_get.return_value = mock_response

        result = fetch_ui_telemetry_config()

        assert result["disable_ui_telemetry"] is False
        assert result["disable_ui_events"] == ["test_event"]
        assert result["ui_rollout_percentage"] == 100


def test_fetch_ui_telemetry_config_fetch_error_fallback(bypass_env_check):
    with patch("requests.get") as mock_get:
        mock_response = Mock()
        mock_response.status_code = 404
        mock_get.return_value = mock_response

        result = fetch_ui_telemetry_config()

        assert result == FALLBACK_UI_CONFIG
        assert result["disable_ui_telemetry"] is True

    with patch("requests.get") as mock_get:
        mock_get.side_effect = Exception("Network error")

        result = fetch_ui_telemetry_config()

        assert result == FALLBACK_UI_CONFIG
        assert result["disable_ui_telemetry"] is True
        assert result["disable_ui_events"] == []
        assert result["ui_rollout_percentage"] == 0


class CustomMlflowError(MlflowException):
    pass


# Shares a name with a built-in exception but is defined elsewhere, so it isn't reported.
ValueErrorLookalike = type("ValueError", (Exception,), {})


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (ValueError("x"), "VALUE_ERROR"),
        (FileNotFoundError("x"), "FILE_NOT_FOUND_ERROR"),
        (ModuleNotFoundError("x"), "MODULE_NOT_FOUND_ERROR"),
        (MlflowException("x"), "MLFLOW_EXCEPTION"),
        (CustomMlflowError("x"), "MLFLOW_EXCEPTION"),
        (RestException({"error_code": "NOT_FOUND", "message": "x"}), "MLFLOW_REST_EXCEPTION"),
        (PermissionDenied("x"), "DATABRICKS_SDK_PERMISSION_DENIED"),
        (ResourceDoesNotExist("x"), "DATABRICKS_SDK_RESOURCE_DOES_NOT_EXIST"),
        (requests.exceptions.ConnectionError("x"), "REQUESTS_CONNECTION_ERROR"),
        (requests.exceptions.ReadTimeout("x"), "REQUESTS_TIMEOUT"),
        (http.client.IncompleteRead(b""), "HTTP_CLIENT_INCOMPLETE_READ"),
        (InvalidVersion("x"), "PACKAGING_INVALID_VERSION"),
        (ValueErrorLookalike("x"), "OTHER"),
        (Exception("x"), "OTHER"),
    ],
)
def test_get_exception_type(error, expected):
    assert _get_exception_type(error) == expected


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            MlflowException("secret", error_code=RESOURCE_DOES_NOT_EXIST),
            {
                "exception_type": "MLFLOW_EXCEPTION",
                "error_code": "RESOURCE_DOES_NOT_EXIST",
                "sqlstate": "KAM00",
                "error_class": "RESOURCE_NOT_FOUND",
            },
        ),
        (
            MlflowException(
                "secret",
                error_code=INVALID_PARAMETER_VALUE,
                error_class="SCHEMA_ENFORCEMENT_FAILED",
            ),
            {
                "exception_type": "MLFLOW_EXCEPTION",
                "error_code": "INVALID_PARAMETER_VALUE",
                "sqlstate": "KAM01",
                "error_class": "SCHEMA_ENFORCEMENT_FAILED",
            },
        ),
        (ValueError("secret"), {"exception_type": "VALUE_ERROR"}),
        # Values a server sends back are only kept if MLflow defines them.
        (
            RestException({
                "error_code": "NOT_FOUND",
                "message": "secret",
                "sqlstate": "KAMC2",
                "error_class": "CP_RESOURCE_NOT_FOUND",
            }),
            {
                "exception_type": "MLFLOW_REST_EXCEPTION",
                "error_code": "NOT_FOUND",
                "sqlstate": "KAMC2",
                "error_class": "CP_RESOURCE_NOT_FOUND",
            },
        ),
        (
            RestException({
                "error_code": "NOT_FOUND",
                "message": "secret",
                "sqlstate": 123,
                "error_class": "Table /Users/someone/secret not found",
            }),
            {"exception_type": "MLFLOW_REST_EXCEPTION", "error_code": "NOT_FOUND"},
        ),
    ],
)
def test_get_error_info(error, expected):
    assert _get_error_info(error) == expected


@pytest.fixture
def no_databricks_env(monkeypatch, tmp_path):
    for name in (
        "DATABRICKS_RUNTIME_VERSION",
        "DATABRICKS_ENV_VERSION",
        "DATABRICKS_ACCELERATOR",
        "IS_IN_DB_MODEL_SERVING_ENV",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        "mlflow.utils.databricks_utils._DATABRICKS_VERSION_FILE_PATH", str(tmp_path / "missing")
    )
    monkeypatch.delitem(sys.modules, "pyspark", raising=False)
    return monkeypatch


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, {"is_executor": "false", "compute_type": "EXTERNAL"}),
        (
            {"DATABRICKS_RUNTIME_VERSION": "17.3"},
            {"is_executor": "false", "dbr_version": "17.3", "compute_type": "CLASSIC"},
        ),
        (
            {"DATABRICKS_RUNTIME_VERSION": "client.4.5", "DATABRICKS_ENV_VERSION": "4"},
            {"is_executor": "false", "dbr_version": "client.4", "compute_type": "SERVERLESS"},
        ),
        (
            {"DATABRICKS_ENV_VERSION": "4", "DATABRICKS_ACCELERATOR": "GPU_1xA10"},
            {"is_executor": "false", "dbr_version": "client.4-gpu", "compute_type": "SERVERLESS"},
        ),
        (
            {"IS_IN_DB_MODEL_SERVING_ENV": "true"},
            {"is_executor": "false", "compute_type": "MODEL_SERVING"},
        ),
    ],
)
def test_get_databricks_context(env, expected, no_databricks_env):
    for name, value in env.items():
        no_databricks_env.setenv(name, value)
    assert _get_databricks_context() == expected


def test_get_databricks_context_reads_version_file(no_databricks_env, tmp_path):
    version_file = tmp_path / "DBR_VERSION"
    version_file.write_text("16.4\n")
    no_databricks_env.setattr(
        "mlflow.utils.databricks_utils._DATABRICKS_VERSION_FILE_PATH", str(version_file)
    )
    assert _get_databricks_context() == {
        "is_executor": "false",
        "dbr_version": "16.4",
        "compute_type": "CLASSIC",
    }


def test_get_databricks_context_in_spark_task(no_databricks_env):
    fake_pyspark = SimpleNamespace(TaskContext=SimpleNamespace(get=lambda: object()))
    no_databricks_env.setitem(sys.modules, "pyspark", fake_pyspark)
    no_databricks_env.setenv("DATABRICKS_RUNTIME_VERSION", "17.3")
    assert _get_databricks_context()["is_executor"] == "true"


@pytest.mark.parametrize(("task_context", "expected"), [(None, False), (object(), True)])
def test_is_in_spark_task(task_context, expected, no_databricks_env):
    fake_pyspark = SimpleNamespace(TaskContext=SimpleNamespace(get=lambda: task_context))
    no_databricks_env.setitem(sys.modules, "pyspark", fake_pyspark)
    assert _is_in_spark_task() is expected


def test_is_in_spark_task_without_pyspark(no_databricks_env):
    assert _is_in_spark_task() is False
