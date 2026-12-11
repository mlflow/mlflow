import sys
import types
from pathlib import Path
from unittest import mock

import pytest

import mlflow.h2o
from mlflow.environment_variables import MLFLOW_ALLOW_MODEL_CODE_EXECUTION
from mlflow.exceptions import MlflowException


@pytest.fixture
def h2o():
    h2o = types.ModuleType("h2o")
    h2o.upload_model = mock.MagicMock(return_value="h2o-model")
    with mock.patch.dict(sys.modules, {"h2o": h2o}):
        yield h2o


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    (tmp_path / "MLmodel").write_text("flavors:\n  h2o:\n    data: model.h2o\n")
    data_dir = tmp_path / "model.h2o"
    data_dir.mkdir()
    (data_dir / "h2o.yaml").write_text("model_file: model.bin\n")
    (data_dir / "model.bin").write_bytes(b"")
    return tmp_path


@pytest.mark.parametrize(
    ("loader", "model_subpath"),
    [
        (mlflow.h2o.load_model, ""),
        (mlflow.h2o._load_pyfunc, "model.h2o"),
    ],
)
def test_load_model_refused_when_model_code_execution_disallowed(
    h2o, model_path, monkeypatch, loader, model_subpath
):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")
    h2o.init = mock.MagicMock()

    with pytest.raises(MlflowException, match=MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name):
        loader(str(model_path / model_subpath))

    h2o.init.assert_not_called()
    h2o.upload_model.assert_not_called()


def test_load_model_refused_before_downloading_artifacts(monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")

    with (
        mock.patch("mlflow.h2o._download_artifact_from_uri") as mock_download,
        pytest.raises(MlflowException, match=MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name),
    ):
        mlflow.h2o.load_model("runs:/123/model")

    mock_download.assert_not_called()


def test_load_model_allowed_when_model_code_execution_allowed(h2o, model_path, monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "true")

    assert mlflow.h2o.load_model(str(model_path)) == "h2o-model"

    h2o.upload_model.assert_called_once_with(str(model_path / "model.h2o" / "model.bin"))


def test_load_model_allowed_in_databricks_runtime(h2o, model_path, monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")

    with mock.patch(
        "mlflow.utils.model_utils.is_in_databricks_runtime", return_value=True
    ) as mock_is_in_databricks_runtime:
        assert mlflow.h2o.load_model(str(model_path)) == "h2o-model"

    mock_is_in_databricks_runtime.assert_called_with()

    h2o.upload_model.assert_called_once()
