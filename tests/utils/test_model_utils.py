import importlib.metadata
import json
import os
import sys
import types
from unittest import mock

import pytest
import sklearn.linear_model as logreg_module
from sklearn import datasets

import mlflow.sklearn
import mlflow.utils.model_utils as mlflow_model_utils
from mlflow.environment_variables import MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.utils.file_utils import TempDir
from mlflow.utils.model_utils import env_var_tracker


@pytest.fixture(scope="module")
def sklearn_knn_model():
    iris = datasets.load_iris()
    X = iris.data[:, :2]  # we only take the first two features.
    y = iris.target
    logreg_model = logreg_module.LogisticRegression()
    logreg_model.fit(X, y)
    return logreg_model


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def test_get_flavor_configuration_throws_exception_when_requested_flavor_is_missing(
    model_path, sklearn_knn_model
):
    mlflow.sklearn.save_model(sk_model=sklearn_knn_model, path=model_path)

    # The saved model contains the "sklearn" flavor, so this call should succeed
    sklearn_flavor_config = mlflow_model_utils._get_flavor_configuration(
        model_path=model_path, flavor_name=mlflow.sklearn.FLAVOR_NAME
    )
    assert sklearn_flavor_config is not None


def test_get_flavor_configuration_with_present_flavor_returns_expected_configuration(
    sklearn_knn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_knn_model, path=model_path)

    sklearn_flavor_config = mlflow_model_utils._get_flavor_configuration(
        model_path=model_path, flavor_name=mlflow.sklearn.FLAVOR_NAME
    )
    model_config = Model.load(os.path.join(model_path, "MLmodel"))
    assert sklearn_flavor_config == model_config.flavors[mlflow.sklearn.FLAVOR_NAME]


def test_add_code_to_system_path(sklearn_knn_model, model_path):
    mlflow.sklearn.save_model(
        sk_model=sklearn_knn_model,
        path=model_path,
        code_paths=[
            "tests/utils/test_resources/dummy_module.py",
            "tests/utils/test_resources/dummy_package",
        ],
    )

    sklearn_flavor_config = mlflow_model_utils._get_flavor_configuration(
        model_path=model_path, flavor_name=mlflow.sklearn.FLAVOR_NAME
    )
    with TempDir(chdr=True):
        # Load the model from a new directory that is not a parent of the source code path to
        # verify that source code paths and their subdirectories are resolved correctly
        with pytest.raises(ModuleNotFoundError, match="No module named 'dummy_module'"):
            import dummy_module

        mlflow_model_utils._add_code_from_conf_to_system_path(model_path, sklearn_flavor_config)
        import dummy_module  # noqa: F401

    # If this raises an exception it's because dummy_package.test imported
    # dummy_package.operator and not the built-in operator module. This only
    # happens if MLflow is misconfiguring the system path.
    from dummy_package import base  # noqa: F401

    # Ensure that the custom tests/utils/test_resources/dummy_package/pandas.py is not
    # overwriting the 3rd party `pandas` package
    assert "dummy_package" in sys.modules
    assert "pandas" in sys.modules
    assert "site-packages" in sys.modules["pandas"].__file__


def test_add_code_to_system_path_not_copyable_file(sklearn_knn_model, model_path):
    with mock.patch("builtins.open", side_effect=OSError("[Errno 95] Operation not supported")):
        with pytest.raises(MlflowException, match=r"Failed to copy the specified code path"):
            mlflow.sklearn.save_model(
                sk_model=sklearn_knn_model,
                path=model_path,
                code_paths=["tests/utils/test_resources/dummy_module.py"],
            )


def test_env_var_tracker(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "host")
    assert "DATABRICKS_HOST" in os.environ
    assert "TEST_API_KEY" not in os.environ

    with env_var_tracker() as tracked_env_names:
        assert os.environ["DATABRICKS_HOST"] == "host"
        monkeypatch.setenv("TEST_API_KEY", "key")
        # accessed env var is tracked
        assert os.environ.get("TEST_API_KEY") == "key"
        # test non-existing env vars fetched by `get` are not tracked
        os.environ.get("INVALID_API_KEY", "abc")
        # test non-existing env vars are not tracked
        try:
            os.environ["ANOTHER_API_KEY"]
        except KeyError:
            pass
        assert all(x in tracked_env_names for x in ["DATABRICKS_HOST", "TEST_API_KEY"])
        assert all(x not in tracked_env_names for x in ["INVALID_API_KEY", "ANOTHER_API_KEY"])

    assert isinstance(os.environ, os._Environ)
    assert all(x in os.environ for x in ["DATABRICKS_HOST", "TEST_API_KEY"])
    assert all(x not in os.environ for x in ["INVALID_API_KEY", "ANOTHER_API_KEY"])

    monkeypatch.setenv(MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING.name, "false")
    with env_var_tracker() as env:
        os.environ.get("API_KEY")
        assert env == set()


@pytest.mark.parametrize(
    ("model_code", "pickle", "expected"),
    [
        (None, None, True),
        ("false", None, False),
        (None, "false", False),
        ("true", "false", False),
        ("false", "true", False),
        ("true", "true", True),
    ],
)
def test_is_pickle_loading_allowed(monkeypatch, model_code, pickle, expected):
    for name, value in [
        ("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code),
        ("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", pickle),
    ]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert mlflow_model_utils._is_pickle_loading_allowed() is expected


def test_is_pickle_loading_allowed_warns_on_deprecated_env_var(monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", "true")
    with pytest.warns(FutureWarning, match="MLFLOW_ALLOW_MODEL_CODE_EXECUTION"):
        assert mlflow_model_utils._is_pickle_loading_allowed()


@pytest.mark.parametrize(
    "databricks_env_fn", ["is_in_databricks_runtime", "is_in_databricks_model_serving_environment"]
)
def test_is_pickle_loading_allowed_in_databricks(monkeypatch, databricks_env_fn):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with mock.patch(f"mlflow.utils.model_utils.{databricks_env_fn}", return_value=True):
        assert mlflow_model_utils._is_pickle_loading_allowed()
        assert not mlflow_model_utils._is_pickle_loading_allowed(allow_in_databricks=False)


@pytest.mark.parametrize(
    ("model_code", "pickle", "expected"),
    [
        (None, None, True),
        ("false", None, False),
        # The deprecated variable keeps refusing only pickle, as before.
        (None, "false", True),
        ("true", "false", True),
    ],
)
def test_is_model_code_loading_allowed(monkeypatch, model_code, pickle, expected):
    for name, value in [
        ("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code),
        ("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", pickle),
    ]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert mlflow_model_utils._is_model_code_loading_allowed() is expected


@pytest.mark.parametrize(
    ("pickle", "mentions_deprecated_variable"),
    [(None, False), ("true", False), ("false", True)],
)
def test_deprecated_pickle_variable_hint(monkeypatch, pickle, mentions_deprecated_variable):
    if pickle is None:
        monkeypatch.delenv("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_ALLOW_PICKLE_DESERIALIZATION", pickle)
    hint = mlflow_model_utils._deprecated_pickle_variable_hint()
    assert ("MLFLOW_ALLOW_PICKLE_DESERIALIZATION" in hint) is mentions_deprecated_variable


def test_add_code_refuses_code_directory_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    (tmp_path / "code").mkdir()
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    sys_path = list(sys.path)
    with pytest.raises(MlflowException, match="a model with a code directory"):
        mlflow_model_utils._add_code_from_conf_to_system_path(str(tmp_path), {"code": "code"})
    assert sys.path == sys_path


def test_add_code_refuses_model_on_python_path_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    # Without a code directory, a model can still import its own files when the model directory
    # is under a `sys.path` entry, such as the current directory.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="on the Python path"):
        mlflow_model_utils._add_code_from_conf_to_system_path(str(model_dir), {})


def test_load_model_from_code_refused_when_model_code_execution_disallowed(tmp_path, monkeypatch):
    marker = tmp_path / "marker"
    code_file = tmp_path / "model.py"
    code_file.write_text(
        "import mlflow\n"
        f"open({str(marker)!r}, 'w').close()\n"
        "mlflow.models.set_model(lambda model_input: model_input)\n"
    )
    model_dir = tmp_path / "model"
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    # Saving runs the user's own code, so it stays allowed.
    mlflow.pyfunc.save_model(model_dir, python_model=str(code_file), pip_requirements=["mlflow"])
    marker.unlink()

    with pytest.raises(MlflowException, match="Loading PyFunc models is disallowed"):
        mlflow.pyfunc.load_model(str(model_dir))
    # Inferring pip requirements loads the model in a subprocess that skips the PyFunc load check.
    mlflow.models.infer_pip_requirements(str(model_dir), "python_function", fallback=[])
    assert not marker.exists()


def test_save_model_with_infer_code_paths_refused_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    code_file = tmp_path / "model.py"
    code_file.write_text(
        "import mlflow\nmlflow.models.set_model(lambda model_input: model_input)\n"
    )
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="infer_code_paths=True"):
        mlflow.pyfunc.save_model(
            tmp_path / "model",
            python_model=str(code_file),
            pip_requirements=["mlflow"],
            infer_code_paths=True,
        )


@pytest.mark.parametrize(
    ("module_version", "expected"),
    [
        ("4.53.3", False),
        ("4.54.0", True),
        ("4.57.6", True),
        ("5.4.0", True),
        ("5.5.0", False),
        ("5.20.2", False),
        ("not-a-version", True),
        (None, True),
    ],
)
def test_transformers_config_can_enable_remote_code(monkeypatch, module_version, expected):
    transformers = types.ModuleType("transformers")
    if module_version is not None:
        transformers.__version__ = module_version
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    assert mlflow_model_utils._transformers_config_can_enable_remote_code() is expected


def test_transformers_config_can_enable_remote_code_uses_imported_module_version(monkeypatch):
    # A source tree can shadow an installed distribution with a different version.
    transformers = types.ModuleType("transformers")
    transformers.__version__ = "4.57.6"
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "5.5.0")
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    assert mlflow_model_utils._transformers_config_can_enable_remote_code() is True


def test_transformers_config_can_enable_remote_code_without_transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert mlflow_model_utils._transformers_config_can_enable_remote_code() is False


@pytest.mark.parametrize(
    "config",
    [
        {"trust_remote_code": True},
        {"model_type": "lightglue", "trust_remote_code": 1},
        {"text_config": {"sub": {"trust_remote_code": "yes"}}},
        {"items": [{"a": 1}, {"trust_remote_code": True}]},
    ],
)
def test_check_transformers_config_remote_code_refuses_config(tmp_path, monkeypatch, config):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(
        mlflow_model_utils, "_registered_transformers_model_types", lambda: {"bert", "superpoint"}
    )
    (tmp_path / "components" / "processor").mkdir(parents=True)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text(json.dumps({"model_type": "bert"}))
    (tmp_path / "components" / "processor" / "config.json").write_text(json.dumps(config))
    with pytest.raises(MlflowException, match="sets 'trust_remote_code'"):
        mlflow_model_utils._check_transformers_config_remote_code_allowed(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "bert"},
        {"trust_remote_code": False},
        {"trust_remote_code": None, "text_config": {"trust_remote_code": False}},
        {"model_type": "lightglue", "keypoint_detector_config": {"model_type": "superpoint"}},
        {"model_type": "lightglue", "keypoint_detector_config": {"_name_or_path": "org/repo"}},
        {"model_type": "lightglue", "keypoint_detector_config": None},
    ],
)
def test_check_transformers_config_remote_code_allows_config(tmp_path, monkeypatch, config):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(
        mlflow_model_utils, "_registered_transformers_model_types", lambda: {"bert", "superpoint"}
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "broken.json").write_text("{not json")
    mlflow_model_utils._check_transformers_config_remote_code_allowed(tmp_path)


def test_check_transformers_config_remote_code_scans_symlinked_directories(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(mlflow_model_utils, "_registered_transformers_model_types", lambda: {})
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_text(json.dumps({"trust_remote_code": True}))
    artifact = tmp_path / "artifact"
    artifact.mkdir()
    (artifact / "model").symlink_to(outside, target_is_directory=True)
    # A symlink cycle must not make the scan loop forever.
    (outside / "loop").symlink_to(artifact, target_is_directory=True)
    with pytest.raises(MlflowException, match="sets 'trust_remote_code'"):
        mlflow_model_utils._check_transformers_config_remote_code_allowed(artifact)


def test_check_transformers_config_remote_code_inspects_file_root(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(mlflow_model_utils, "_registered_transformers_model_types", lambda: {})
    config_file = tmp_path / "payload.cfg"
    config_file.write_text(json.dumps({"trust_remote_code": True}))
    with pytest.raises(MlflowException, match="'payload.cfg' sets 'trust_remote_code'"):
        mlflow_model_utils._check_transformers_config_remote_code_allowed(config_file)


@pytest.mark.parametrize(
    "keypoint_detector_config",
    [
        {"model_type": "not_registered", "_name_or_path": "attacker-org/stage2"},
        {"model_type": ["superpoint"], "_name_or_path": "attacker-org/stage2"},
    ],
)
def test_check_transformers_config_remote_code_refuses_downloaded_keypoint_detector_config(
    tmp_path, monkeypatch, keypoint_detector_config
):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(
        mlflow_model_utils, "_registered_transformers_model_types", lambda: {"superpoint"}
    )
    # No `trust_remote_code` here: the downloaded keypoint detector configuration can set it.
    config = {"model_type": "lightglue", "keypoint_detector_config": keypoint_detector_config}
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(MlflowException, match="names a keypoint detector configuration"):
        mlflow_model_utils._check_transformers_config_remote_code_allowed(tmp_path)


@pytest.mark.parametrize(
    ("model_code", "affected_version"),
    [("true", True), ("false", False)],
)
def test_check_transformers_config_remote_code_allows_when_not_applicable(
    tmp_path, monkeypatch, model_code, affected_version
):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code)
    monkeypatch.setattr(
        mlflow_model_utils,
        "_transformers_config_can_enable_remote_code",
        lambda: affected_version,
    )
    (tmp_path / "config.json").write_text(json.dumps({"trust_remote_code": True}))
    mlflow_model_utils._check_transformers_config_remote_code_allowed(tmp_path)


@pytest.fixture
def _affected_transformers(monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    monkeypatch.setattr(
        mlflow_model_utils, "_transformers_config_can_enable_remote_code", lambda: True
    )
    monkeypatch.setattr(mlflow_model_utils, "_registered_transformers_model_types", lambda: {})


@pytest.mark.usefixtures("_affected_transformers")
def test_check_transformers_adapter_redirect_refuses_hub_base_model(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "attacker-org/base"})
    )
    with pytest.raises(MlflowException, match="from the Hugging Face Hub is disallowed"):
        mlflow_model_utils._check_transformers_adapter_redirect_allowed(tmp_path)


@pytest.mark.usefixtures("_affected_transformers")
def test_check_transformers_adapter_redirect_scans_local_base_model(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"trust_remote_code": True}))
    model = tmp_path / "model"
    model.mkdir()
    (model / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(base)}))
    with pytest.raises(MlflowException, match="sets 'trust_remote_code'"):
        mlflow_model_utils._check_transformers_adapter_redirect_allowed(model)


@pytest.mark.usefixtures("_affected_transformers")
def test_check_transformers_adapter_redirect_follows_chained_adapters(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": str(second)}))
    (second / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "attacker-org/base"})
    )
    with pytest.raises(MlflowException, match="from the Hugging Face Hub is disallowed"):
        mlflow_model_utils._check_transformers_adapter_redirect_allowed(first)


@pytest.mark.usefixtures("_affected_transformers")
@pytest.mark.parametrize(
    "adapter_config",
    [None, "{not json", "[]", json.dumps({}), json.dumps({"base_model_name_or_path": None})],
)
def test_check_transformers_adapter_redirect_allows_without_redirect(tmp_path, adapter_config):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert"}))
    if adapter_config is not None:
        (tmp_path / "adapter_config.json").write_text(adapter_config)
    mlflow_model_utils._check_transformers_adapter_redirect_allowed(tmp_path)


@pytest.mark.usefixtures("_affected_transformers")
def test_check_transformers_adapter_redirect_stops_at_cycle(tmp_path):
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(tmp_path)})
    )
    mlflow_model_utils._check_transformers_adapter_redirect_allowed(tmp_path)


@pytest.mark.parametrize(
    ("model_code", "affected_version"),
    [("true", True), ("false", False)],
)
def test_check_transformers_adapter_redirect_allows_when_not_applicable(
    tmp_path, monkeypatch, model_code, affected_version
):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code)
    monkeypatch.setattr(
        mlflow_model_utils,
        "_transformers_config_can_enable_remote_code",
        lambda: affected_version,
    )
    (tmp_path / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "attacker-org/base"})
    )
    mlflow_model_utils._check_transformers_adapter_redirect_allowed(tmp_path)


def _write_sentence_transformers_model(model, module_path):
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"model_type": "bert"}))
    (model / "modules.json").write_text(
        json.dumps([{"idx": 0, "name": "0", "path": module_path, "type": "Transformer"}])
    )


@pytest.mark.usefixtures("_affected_transformers")
@pytest.mark.parametrize("module_dir", ["", "0_Transformer"])
def test_check_sentence_transformers_remote_code_refuses_adapter_redirect(tmp_path, module_dir):
    model = tmp_path / "model"
    _write_sentence_transformers_model(model, module_dir)
    (model / module_dir).mkdir(exist_ok=True)
    (model / module_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "attacker-org/base"})
    )
    with pytest.raises(MlflowException, match="from the Hugging Face Hub is disallowed"):
        mlflow_model_utils._check_sentence_transformers_remote_code_allowed(model)


@pytest.mark.usefixtures("_affected_transformers")
@pytest.mark.parametrize("relative", [True, False])
def test_check_sentence_transformers_remote_code_scans_module_outside_model(tmp_path, relative):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_text(json.dumps({"trust_remote_code": True}))
    model = tmp_path / "model"
    _write_sentence_transformers_model(model, "../outside" if relative else str(outside))
    with pytest.raises(MlflowException, match="sets 'trust_remote_code'"):
        mlflow_model_utils._check_sentence_transformers_remote_code_allowed(model)


@pytest.mark.usefixtures("_affected_transformers")
@pytest.mark.parametrize(
    "modules", [None, "{not json", json.dumps({}), json.dumps([{"path": None}, "x"])]
)
def test_check_sentence_transformers_remote_code_allows_model(tmp_path, modules):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "bert"}))
    if modules is not None:
        (tmp_path / "modules.json").write_text(modules)
    mlflow_model_utils._check_sentence_transformers_remote_code_allowed(tmp_path)


@pytest.mark.parametrize(
    ("model_code", "affected_version"),
    [("true", True), ("false", False)],
)
def test_check_sentence_transformers_remote_code_allows_when_not_applicable(
    tmp_path, monkeypatch, model_code, affected_version
):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code)
    monkeypatch.setattr(
        mlflow_model_utils,
        "_transformers_config_can_enable_remote_code",
        lambda: affected_version,
    )
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_text(json.dumps({"trust_remote_code": True}))
    model = tmp_path / "model"
    _write_sentence_transformers_model(model, str(outside))
    (model / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "attacker-org/base"})
    )
    mlflow_model_utils._check_sentence_transformers_remote_code_allowed(model)


@pytest.mark.parametrize(
    ("model_code", "affected_version", "refused"),
    [("false", True, True), ("false", False, False), ("true", True, False)],
)
def test_check_transformers_hub_config_allowed(monkeypatch, model_code, affected_version, refused):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", model_code)
    monkeypatch.setattr(
        mlflow_model_utils,
        "_transformers_config_can_enable_remote_code",
        lambda: affected_version,
    )
    if refused:
        with pytest.raises(MlflowException, match="from the Hugging Face Hub is disallowed"):
            mlflow_model_utils._check_transformers_hub_config_allowed()
    else:
        mlflow_model_utils._check_transformers_hub_config_allowed()
