from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.rfunc.backend import RFuncBackend, _r_quote


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("localhost", "'localhost'"),
        ("0.0.0.0", "'0.0.0.0'"),
        ("foo bar", "'foo bar'"),
        ("it's", "'it\\'s'"),
        ("back\\slash", "'back\\\\slash'"),
        (
            "localhost'); file.create('/tmp/pwned'); cat('",
            "'localhost\\'); file.create(\\'/tmp/pwned\\'); cat(\\''",
        ),
    ],
)
def test_r_quote_escapes_single_quotes_and_backslashes(value, expected):
    assert _r_quote(value) == expected


def test_serve_escapes_malicious_host():
    backend = RFuncBackend(config={})
    malicious_host = "localhost'); file.create('/tmp/pwned'); cat('"

    with (
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri",
            return_value="/tmp/model",
        ) as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        backend.serve(
            model_uri="models:/foo/1",
            port=5000,
            host=malicious_host,
            timeout=None,
        )

    mock_download.assert_called_once_with("models:/foo/1")
    mock_execute.assert_called_once()
    (command,) = mock_execute.call_args.args

    # The injected payload must not appear as a separate top-level R statement;
    # the single quotes that would close the host argument must be escaped.
    assert "file.create('/tmp/pwned')" not in command
    assert "\\'); file.create(\\'/tmp/pwned\\'); cat(\\'" in command
    # The full host value is contained as a single R single-quoted string literal.
    assert "host = 'localhost\\'); file.create(\\'/tmp/pwned\\'); cat(\\''" in command
    # The model path is also passed as an R string literal (no surrounding `'{}'`
    # template anymore - `_r_quote` adds its own quotes).
    assert "mlflow::mlflow_rfunc_serve('/tmp/model', port = 5000, host = " in command


def test_serve_benign_host():
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri",
            return_value="/tmp/model",
        ),
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        backend.serve(
            model_uri="models:/foo/1",
            port=5000,
            host="127.0.0.1",
            timeout=None,
        )

    mock_execute.assert_called_once_with(
        "mlflow::mlflow_rfunc_serve('/tmp/model', port = 5000, host = '127.0.0.1')"
    )


_BACKEND_METHOD_ARGS = {
    "predict": {
        "model_uri": "models:/foo/1",
        "input_path": None,
        "output_path": None,
        "content_type": "json",
    },
    "serve": {"model_uri": "models:/foo/1", "port": 5000, "host": "127.0.0.1", "timeout": None},
}


@pytest.mark.parametrize("method", ["predict", "serve"])
def test_crate_model_refused_when_model_code_execution_disallowed(monkeypatch, method):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as mock_managed_environment,
        mock.patch("mlflow.rfunc.backend._download_artifact_from_uri") as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
        pytest.raises(MlflowException, match="Loading an R crate model is disallowed"),
    ):
        getattr(backend, method)(**_BACKEND_METHOD_ARGS[method])

    mock_managed_environment.assert_called_once_with()
    mock_download.assert_not_called()
    mock_execute.assert_not_called()


@pytest.mark.parametrize("parent_value", [None, "true"])
@pytest.mark.parametrize("override", ["false", "0", "FALSE", ""])
def test_crate_model_predict_refused_when_extra_envs_disallow(monkeypatch, parent_value, override):
    if parent_value is None:
        monkeypatch.delenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", parent_value)
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as mock_managed_environment,
        mock.patch("mlflow.rfunc.backend._download_artifact_from_uri") as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
        pytest.raises(MlflowException, match="Loading an R crate model is disallowed"),
    ):
        backend.predict(
            **_BACKEND_METHOD_ARGS["predict"],
            extra_envs={"MLFLOW_ALLOW_MODEL_CODE_EXECUTION": override},
        )

    mock_managed_environment.assert_called_once_with()
    mock_download.assert_not_called()
    mock_execute.assert_not_called()


def test_crate_model_predict_refused_when_lowercase_extra_envs_disallow_on_windows(monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", raising=False)
    monkeypatch.setattr("mlflow.utils.model_utils.os.name", "nt")
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as mock_managed_environment,
        mock.patch("mlflow.rfunc.backend._download_artifact_from_uri") as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
        pytest.raises(MlflowException, match="Loading an R crate model is disallowed"),
    ):
        backend.predict(
            **_BACKEND_METHOD_ARGS["predict"],
            extra_envs={"mlflow_allow_model_code_execution": "false"},
        )

    mock_managed_environment.assert_called_once_with()
    mock_download.assert_not_called()
    mock_execute.assert_not_called()


def test_crate_model_predict_extra_envs_cannot_relax_parent_setting(monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as mock_managed_environment,
        mock.patch("mlflow.rfunc.backend._download_artifact_from_uri") as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
        pytest.raises(MlflowException, match="Loading an R crate model is disallowed"),
    ):
        backend.predict(
            **_BACKEND_METHOD_ARGS["predict"],
            extra_envs={"MLFLOW_ALLOW_MODEL_CODE_EXECUTION": "true"},
        )

    mock_managed_environment.assert_called_once_with()
    mock_download.assert_not_called()
    mock_execute.assert_not_called()


def test_crate_model_predict_allowed_when_extra_envs_allow(monkeypatch):
    monkeypatch.delenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", raising=False)
    backend = RFuncBackend(config={})
    extra_envs = {"MLFLOW_ALLOW_MODEL_CODE_EXECUTION": "true"}

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as mock_managed_environment,
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri", return_value="/tmp/model"
        ) as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        backend.predict(**_BACKEND_METHOD_ARGS["predict"], extra_envs=extra_envs)

    mock_managed_environment.assert_not_called()
    mock_download.assert_called_once_with("models:/foo/1")
    mock_execute.assert_called_once_with(mock.ANY, extra_envs=extra_envs)


@pytest.mark.parametrize("method", ["predict", "serve"])
def test_crate_model_allowed_in_databricks_managed_environment(monkeypatch, method):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    backend = RFuncBackend(config={})

    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=True
        ) as mock_managed_environment,
        mock.patch(
            "mlflow.rfunc.backend._download_artifact_from_uri", return_value="/tmp/model"
        ) as mock_download,
        mock.patch("mlflow.rfunc.backend._execute") as mock_execute,
    ):
        getattr(backend, method)(**_BACKEND_METHOD_ARGS[method])

    mock_managed_environment.assert_called_once_with()
    mock_download.assert_called_once_with("models:/foo/1")
    mock_execute.assert_called_once()
