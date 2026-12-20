import os
import pickle
import sys
import types
import uuid
from unittest import mock

import cloudpickle
import numpy as np
import pytest
import sklearn.datasets
import sklearn.neighbors
import yaml

import mlflow
import mlflow.pyfunc
from mlflow.environment_variables import MLFLOW_ALLOW_MODEL_CODE_EXECUTION
from mlflow.exceptions import MlflowException
from mlflow.models import Model, infer_signature
from mlflow.models.utils import _read_example
from mlflow.tracking.artifact_utils import _download_artifact_from_uri
from mlflow.utils.environment import _mlflow_conda_env
from mlflow.utils.file_utils import TempDir
from mlflow.utils.model_utils import _get_flavor_configuration

from tests.helper_functions import _assert_pip_requirements


def _load_pyfunc(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


@pytest.fixture
def pyfunc_custom_env_file(tmp_path):
    conda_env = os.path.join(tmp_path, "conda_env.yml")
    _mlflow_conda_env(
        conda_env,
        additional_pip_deps=[
            "scikit-learn",
            "pytest",
            "cloudpickle",
            "-e " + os.path.dirname(mlflow.__path__[0]),
        ],
    )
    return conda_env


@pytest.fixture
def pyfunc_custom_env_dict():
    return _mlflow_conda_env(
        additional_pip_deps=[
            "scikit-learn",
            "pytest",
            "cloudpickle",
            "-e " + os.path.dirname(mlflow.__path__[0]),
        ],
    )


@pytest.fixture(scope="module")
def iris_data():
    iris = sklearn.datasets.load_iris()
    x = iris.data[:, :2]
    y = iris.target
    return x, y


@pytest.fixture(scope="module")
def sklearn_knn_model(iris_data):
    x, y = iris_data
    knn_model = sklearn.neighbors.KNeighborsClassifier()
    knn_model.fit(x, y)
    return knn_model


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def test_model_save_load(sklearn_knn_model, iris_data, tmp_path, model_path):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    model_config = Model(run_id="test", artifact_path="testtest")
    mlflow.pyfunc.save_model(
        path=model_path,
        data_path=sk_model_path,
        loader_module=__name__,
        code_paths=[__file__],
        mlflow_model=model_config,
    )

    reloaded_model_config = Model.load(os.path.join(model_path, "MLmodel"))
    assert model_config.__dict__ == reloaded_model_config.__dict__
    assert mlflow.pyfunc.FLAVOR_NAME in reloaded_model_config.flavors
    assert mlflow.pyfunc.PY_VERSION in reloaded_model_config.flavors[mlflow.pyfunc.FLAVOR_NAME]
    reloaded_model = mlflow.pyfunc.load_model(model_path)
    np.testing.assert_array_equal(
        sklearn_knn_model.predict(iris_data[0]), reloaded_model.predict(iris_data[0])
    )


@pytest.mark.parametrize("allowed", [None, "true", "false"])
def test_load_model_refused_when_model_code_execution_disallowed(allowed, tmp_path, monkeypatch):
    module_name = f"payload_{uuid.uuid4().hex}"
    marker = tmp_path / "imported"
    (tmp_path / f"{module_name}.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('imported')\n"
        "class Model:\n"
        "    def predict(self, data):\n"
        "        return data\n"
        "def _load_pyfunc(data_path):\n"
        "    return Model()\n"
    )
    Model().add_flavor("python_function", loader_module=module_name, code=".").save(
        tmp_path / "MLmodel"
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    original_path = sys.path.copy()
    if allowed is None:
        monkeypatch.delenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, raising=False)
    else:
        monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, allowed)

    try:
        if allowed == "false":
            with mock.patch(
                "mlflow.pyfunc._download_artifact_from_uri", return_value=str(tmp_path)
            ) as download_mock:
                with pytest.raises(MlflowException, match="Loading PyFunc models is disallowed"):
                    mlflow.pyfunc.load_model(tmp_path, suppress_warnings=True)
                download_mock.assert_not_called()
            assert not marker.exists()
            assert sys.path == original_path
        else:
            mlflow.pyfunc.load_model(tmp_path, suppress_warnings=True)
            assert marker.read_text() == "imported"
    finally:
        sys.modules.pop(module_name, None)


def test_save_model_skips_requirement_inference_when_model_code_execution_disallowed(
    sklearn_knn_model, tmp_path, model_path, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    with mock.patch("mlflow.utils.requirements_utils._capture_imported_modules") as capture_mock:
        mlflow.pyfunc.save_model(
            path=model_path,
            data_path=sk_model_path,
            loader_module=__name__,
        )

    # Inference is skipped, so the model is never loaded in a subprocess, but saving still
    # succeeds with the fallback (default) requirements instead of the inferred ones.
    capture_mock.assert_not_called()
    with open(os.path.join(model_path, "requirements.txt")) as f:
        packages = [line.split("==")[0] for line in f.read().splitlines() if line]
    assert "scikit-learn" not in packages


def test_save_model_with_explicit_pip_requirements_when_model_code_execution_disallowed(
    sklearn_knn_model, tmp_path, model_path, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    with mock.patch("mlflow.utils.requirements_utils._capture_imported_modules") as capture_mock:
        mlflow.pyfunc.save_model(
            path=model_path,
            data_path=sk_model_path,
            loader_module=__name__,
            pip_requirements=["scikit-learn"],
        )

    # Explicit requirements make inference unnecessary, so saving a trusted model with
    # model code execution disallowed behaves as usual.
    capture_mock.assert_not_called()
    with open(os.path.join(model_path, "requirements.txt")) as f:
        packages = [line.split("==")[0] for line in f.read().splitlines() if line]
    assert "scikit-learn" in packages


def test_signature_and_examples_are_saved_correctly(sklearn_knn_model, iris_data):
    data = iris_data
    signature_ = infer_signature(*data)
    example_ = data[0][:3]
    for signature in (None, signature_):
        for example in (None, example_):
            with TempDir() as tmp:
                with open(tmp.path("skmodel"), "wb") as f:
                    pickle.dump(sklearn_knn_model, f)
                path = tmp.path("model")
                mlflow.pyfunc.save_model(
                    path=path,
                    data_path=tmp.path("skmodel"),
                    loader_module=__name__,
                    code_paths=[__file__],
                    signature=signature,
                    input_example=example,
                )
                mlflow_model = Model.load(path)
                assert signature == mlflow_model.signature
                if example is None:
                    assert mlflow_model.saved_input_example_info is None
                else:
                    np.testing.assert_array_equal(_read_example(mlflow_model, path), example)


def test_model_log_load(sklearn_knn_model, iris_data, tmp_path):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name=pyfunc_artifact_path,
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
        )
        pyfunc_model_path = _download_artifact_from_uri(
            f"runs:/{mlflow.active_run().info.run_id}/{pyfunc_artifact_path}"
        )

    model_config = Model.load(os.path.join(pyfunc_model_path, "MLmodel"))
    assert mlflow.pyfunc.FLAVOR_NAME in model_config.flavors
    assert mlflow.pyfunc.PY_VERSION in model_config.flavors[mlflow.pyfunc.FLAVOR_NAME]
    reloaded_model = mlflow.pyfunc.load_model(pyfunc_model_path)
    assert model_config.to_yaml() == reloaded_model.metadata.to_yaml()
    np.testing.assert_array_equal(
        sklearn_knn_model.predict(iris_data[0]), reloaded_model.predict(iris_data[0])
    )


@pytest.mark.skip(
    reason="In MLflow 3.0, `log_model` does not start a run. Consider removing this test."
)
def test_model_log_load_no_active_run(sklearn_knn_model, iris_data, tmp_path):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    assert mlflow.active_run() is None
    mlflow.pyfunc.log_model(
        name=pyfunc_artifact_path,
        data_path=sk_model_path,
        loader_module=__name__,
        code_paths=[__file__],
    )
    pyfunc_model_path = _download_artifact_from_uri(
        f"runs:/{mlflow.active_run().info.run_id}/{pyfunc_artifact_path}"
    )

    model_config = Model.load(os.path.join(pyfunc_model_path, "MLmodel"))
    assert mlflow.pyfunc.FLAVOR_NAME in model_config.flavors
    assert mlflow.pyfunc.PY_VERSION in model_config.flavors[mlflow.pyfunc.FLAVOR_NAME]
    reloaded_model = mlflow.pyfunc.load_model(pyfunc_model_path)
    np.testing.assert_array_equal(
        sklearn_knn_model.predict(iris_data[0]), reloaded_model.predict(iris_data[0])
    )
    mlflow.end_run()


def test_save_model_with_unsupported_argument_combinations_throws_exception(model_path):
    with pytest.raises(
        MlflowException, match="Either `loader_module` or `python_model` must be specified"
    ):
        mlflow.pyfunc.save_model(path=model_path, data_path="/path/to/data")


def test_log_model_with_unsupported_argument_combinations_throws_exception():
    with (
        mlflow.start_run(),
        pytest.raises(
            MlflowException, match="Either `loader_module` or `python_model` must be specified"
        ),
    ):
        mlflow.pyfunc.log_model(name="pyfunc_model", data_path="/path/to/data")


def test_log_model_persists_specified_conda_env_file_in_mlflow_model_directory(
    sklearn_knn_model, tmp_path, pyfunc_custom_env_file
):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name=pyfunc_artifact_path,
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
            conda_env=pyfunc_custom_env_file,
        )
        run_id = mlflow.active_run().info.run_id

    pyfunc_model_path = _download_artifact_from_uri(f"runs:/{run_id}/{pyfunc_artifact_path}")

    pyfunc_conf = _get_flavor_configuration(
        model_path=pyfunc_model_path, flavor_name=mlflow.pyfunc.FLAVOR_NAME
    )
    saved_conda_env_path = os.path.join(pyfunc_model_path, pyfunc_conf[mlflow.pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)
    assert saved_conda_env_path != pyfunc_custom_env_file

    with open(pyfunc_custom_env_file) as f:
        pyfunc_custom_env_parsed = yaml.safe_load(f)
    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == pyfunc_custom_env_parsed


def test_log_model_persists_specified_conda_env_dict_in_mlflow_model_directory(
    sklearn_knn_model, tmp_path, pyfunc_custom_env_dict
):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name=pyfunc_artifact_path,
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
            conda_env=pyfunc_custom_env_dict,
        )
        run_id = mlflow.active_run().info.run_id

    pyfunc_model_path = _download_artifact_from_uri(f"runs:/{run_id}/{pyfunc_artifact_path}")

    pyfunc_conf = _get_flavor_configuration(
        model_path=pyfunc_model_path, flavor_name=mlflow.pyfunc.FLAVOR_NAME
    )
    saved_conda_env_path = os.path.join(pyfunc_model_path, pyfunc_conf[mlflow.pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)

    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == pyfunc_custom_env_dict


def test_log_model_persists_requirements_in_mlflow_model_directory(
    sklearn_knn_model, tmp_path, pyfunc_custom_env_dict
):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    with mlflow.start_run():
        mlflow.pyfunc.log_model(
            name=pyfunc_artifact_path,
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
            conda_env=pyfunc_custom_env_dict,
        )
        run_id = mlflow.active_run().info.run_id

    pyfunc_model_path = _download_artifact_from_uri(f"runs:/{run_id}/{pyfunc_artifact_path}")

    saved_pip_req_path = os.path.join(pyfunc_model_path, "requirements.txt")
    assert os.path.exists(saved_pip_req_path)

    with open(saved_pip_req_path) as f:
        requirements = f.read().split("\n")

    assert pyfunc_custom_env_dict["dependencies"][-1]["pip"] == requirements


def test_log_model_without_specified_conda_env_uses_default_env_with_expected_dependencies(
    sklearn_knn_model, tmp_path
):
    sk_model_path = os.path.join(tmp_path, "knn.pkl")
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    pyfunc_artifact_path = "pyfunc_model"
    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            name=pyfunc_artifact_path,
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
        )
    _assert_pip_requirements(model_info.model_uri, mlflow.pyfunc.get_default_pip_requirements())


def test_streamable_model_save_load(tmp_path, model_path):
    class StreamableModel:
        def __init__(self):
            pass

        def predict(self, model_input, params=None):
            pass

        def predict_stream(self, model_input, params=None):
            yield "test1"
            yield "test2"

    custom_model = StreamableModel()

    custom_model_path = os.path.join(tmp_path, "model.pkl")
    with open(custom_model_path, "wb") as f:
        cloudpickle.dump(custom_model, f)

    model_config = Model(run_id="test", artifact_path="testtest")
    mlflow.pyfunc.save_model(
        path=model_path,
        data_path=custom_model_path,
        loader_module=__name__,
        code_paths=[__file__],
        mlflow_model=model_config,
        streamable=True,
    )
    loaded_pyfunc_model = mlflow.pyfunc.load_model(model_uri=model_path)

    stream_result = loaded_pyfunc_model.predict_stream("single-input")
    assert isinstance(stream_result, types.GeneratorType)

    assert list(stream_result) == ["test1", "test2"]


def test_log_loader_module_model_does_not_emit_pickle_warning(sklearn_knn_model, tmp_path):
    sk_model_path = tmp_path / "knn.pkl"
    with open(sk_model_path, "wb") as f:
        pickle.dump(sklearn_knn_model, f)

    with mlflow.start_run(), mock.patch("mlflow.pyfunc._logger.warning") as mock_log_warning:
        mlflow.pyfunc.log_model(
            name="pyfunc_model",
            data_path=sk_model_path,
            loader_module=__name__,
            code_paths=[__file__],
        )

    warning_messages = [args[0] for args, _ in mock_log_warning.call_args_list if args]
    assert not any(
        "Passing a Python object as `python_model` causes it to be serialized using CloudPickle"
        in msg
        for msg in warning_messages
    )
