import importlib
import inspect
import re
from pathlib import Path

import pytest
import yaml

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.models.inference import _build_inference_section, _validate_inference_section

_USER_TRUE = {"batchable": {"value": True, "source": "user"}}


class _IdentityModel(mlflow.pyfunc.PythonModel):
    def predict(self, context, model_input):
        return model_input


@pytest.mark.parametrize(
    ("inference", "expected"),
    [
        ({"batchable": True}, _USER_TRUE),
        ({"batchable": False}, {"batchable": {"value": False, "source": "user"}}),
        (None, None),
        ({}, None),
    ],
)
def test_build_inference_section(inference, expected):
    assert _build_inference_section(inference) == expected


@pytest.mark.parametrize(
    ("inference", "match"),
    [
        ([("batchable", True)], "must be a dict"),
        ({"batchable": 1}, "must be True or False"),
        ({"batchable": "true"}, "must be True or False"),
        ({"batchable": None}, "must be True or False"),
        ({"batchable": True, "triton": {}}, r"Unknown key\(s\) in `inference`: \['triton'\]"),
    ],
)
def test_build_inference_section_rejects_invalid_argument(inference, match):
    with pytest.raises(MlflowException, match=match) as exc_info:
        _build_inference_section(inference)
    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    "section",
    [
        _USER_TRUE,
        {"batchable": {"value": False, "source": "user"}},
        {"batchable": {"value": "unknown", "source": "detected"}},
        {"triton": {"format_version": 1}},
    ],
)
def test_model_inference_round_trip(section, tmp_path):
    model = Model(inference=section)
    assert model.inference == section
    assert model.to_dict()["inference"] == section

    path = tmp_path / "MLmodel"
    model.save(path)
    assert yaml.safe_load(path.read_text())["inference"] == section
    assert Model.load(path).inference == section


@pytest.mark.parametrize("section", [None, {}])
def test_model_without_inference_writes_nothing(section, tmp_path):
    model = Model(inference=section)
    assert model.inference is None
    assert "inference" not in model.to_dict()

    path = tmp_path / "MLmodel"
    model.save(path)
    assert "inference" not in yaml.safe_load(path.read_text())


def test_old_mlmodel_without_inference_loads_as_none(tmp_path):
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "model_uuid": "abc"}))
    assert Model.load(path).inference is None


def test_model_inference_keeps_unknown_keys(tmp_path):
    section = {
        "batchable": {
            "value": True,
            "source": "detected",
            "reason_code": "SOME_FUTURE_CODE",
            "detected_value": False,
        },
        "triton": {"format_version": 1, "forms": [{"name": "default"}]},
    }
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "inference": section}))

    model = Model.load(path)
    assert model.inference == section
    model.save(path)
    assert yaml.safe_load(path.read_text())["inference"] == section


def test_model_inference_is_a_copy():
    section = {"batchable": {"value": True, "source": "user"}}
    model = Model(inference=section)
    section["batchable"]["value"] = False
    assert model.inference == _USER_TRUE

    model.inference["batchable"]["value"] = 1
    info = model.get_model_info()
    info.inference["batchable"]["value"] = 1
    assert info.inference == _USER_TRUE
    model.to_dict()["inference"]["batchable"]["value"] = 1
    assert model.inference == _USER_TRUE


def test_setting_inference_replaces_an_unvalidated_section(tmp_path):
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "inference": "gpu"}))
    model = Model.load(path)
    model.inference = _USER_TRUE
    assert model.to_dict()["inference"] == _USER_TRUE


@pytest.mark.parametrize(
    ("section", "readable"),
    [
        ("gpu", None),
        ({"batch_size": 8, "batchable": True}, {"batch_size": 8}),
        ({"batchable": {"value": True, "source": "detected_v2"}}, None),
        ({"batchable": {"value": "maybe"}}, None),
    ],
)
def test_model_load_keeps_inference_entries_it_cannot_validate(section, readable, tmp_path, caplog):
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "inference": section}))

    model = Model.load(path)
    assert model.inference == readable
    assert model.get_model_info().inference == readable
    assert "Ignoring the `inference" in caplog.text

    model.save(path)
    assert yaml.safe_load(path.read_text())["inference"] == section


@pytest.fixture
def known_triton_key(monkeypatch):
    """
    This version knows only the `batchable` key. Pretend that `triton` is a known key whose
    entries are validated, so that an invalid known entry can sit next to a valid one.
    """
    model_module = importlib.import_module("mlflow.models.model")
    validate = model_module._validate_inference_section

    def validate_with_triton(section):
        triton = section.get("triton") if isinstance(section, dict) else None
        if "triton" in (section or {}) and not (
            isinstance(triton, dict) and isinstance(triton.get("format_version"), int)
        ):
            raise MlflowException.invalid_parameter_value("`inference.triton` is malformed.")
        return validate(section)

    monkeypatch.setattr(model_module, "KNOWN_SECTION_KEYS", ("batchable", "triton"))
    monkeypatch.setattr(model_module, "_validate_inference_section", validate_with_triton)


def test_invalid_known_entry_keeps_valid_entries(known_triton_key, tmp_path, caplog):
    section = {
        "batchable": {"value": True, "source": "user"},
        "triton": {"format_version": "1"},
        "batch_size": 8,
    }
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "inference": section}))

    model = Model.load(path)
    assert model.inference == {"batchable": _USER_TRUE["batchable"], "batch_size": 8}
    assert model.get_model_info().inference == model.inference
    assert "Ignoring the `inference.triton` entry" in caplog.text

    model.save(path)
    assert yaml.safe_load(path.read_text())["inference"] == section


def test_resaving_keeps_every_inference_entry_verbatim(known_triton_key, tmp_path):
    section = {
        "batchable": {"value": True, "source": "user"},
        "triton": {"format_version": "1"},
        "batch_size": 8,
    }
    path = tmp_path / "MLmodel"
    path.write_text(yaml.safe_dump({"flavors": {}, "inference": section}))
    model = Model.load(path)

    model.inference = model.inference
    model.save(path)
    assert yaml.safe_load(path.read_text())["inference"] == section

    # Setting the section replaces the entries that the getter returns. The entry this version
    # can't validate is kept unless the new section sets the same key.
    model.inference = {"batchable": {"value": False, "source": "user"}}
    assert model.inference == {"batchable": {"value": False, "source": "user"}}
    assert model.to_dict()["inference"] == {
        "batchable": {"value": False, "source": "user"},
        "triton": {"format_version": "1"},
    }

    model.inference = None
    assert model.inference is None
    assert model.to_dict()["inference"] == {"triton": {"format_version": "1"}}


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ("batchable", "must be a dict"),
        ({"batchable": True}, r"inference.batchable` must be a dict"),
        ({"batchable": {"source": "user"}}, r"inference.batchable.value` must be"),
        ({"batchable": {"value": 1, "source": "user"}}, r"inference.batchable.value` must be"),
        ({"batchable": {"value": "yes", "source": "user"}}, r"inference.batchable.value` must be"),
        ({"batchable": {"value": True}}, r"inference.batchable.source` must be"),
        ({"batchable": {"value": True, "source": "other"}}, r"inference.batchable.source` must"),
    ],
)
def test_model_inference_rejects_invalid_section(section, match):
    with pytest.raises(MlflowException, match=match):
        _validate_inference_section(section)
    with pytest.raises(MlflowException, match=match):
        Model(inference=section)
    model = Model()
    with pytest.raises(MlflowException, match=match):
        model.inference = section


def test_unknown_top_level_keys_round_trip():
    # MLflow versions without `inference` support keep it through the generic path for unknown
    # top-level keys: `from_dict` passes it to `Model.__init__(**kwargs)` and `to_dict` writes it
    # back. Exercise that path with a key this version doesn't know either.
    future = {"batchable": {"value": True, "source": "user"}, "extra": [1, 2]}
    model = Model.from_dict({"flavors": {}, "future_section": future})
    assert yaml.safe_load(model.to_yaml())["future_section"] == future


def test_metadata_does_not_affect_inference(tmp_path):
    mlflow.pyfunc.save_model(
        path=tmp_path / "m1", python_model=_IdentityModel(), metadata={"batchable": True}
    )
    m1 = Model.load(tmp_path / "m1")
    assert m1.metadata == {"batchable": True}
    assert m1.inference is None

    mlflow.pyfunc.save_model(
        path=tmp_path / "m2",
        python_model=_IdentityModel(),
        metadata={"batchable": False, "inference": {"batchable": True}},
        inference={"batchable": True},
    )
    m2 = Model.load(tmp_path / "m2")
    assert m2.metadata == {"batchable": False, "inference": {"batchable": True}}
    assert m2.inference == _USER_TRUE


def test_log_model_info_inference():
    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            name="model", python_model=_IdentityModel(), inference={"batchable": True}
        )
    assert model_info.inference == _USER_TRUE
    loaded = mlflow.pyfunc.load_model(model_info.model_uri)
    assert loaded.metadata.inference == _USER_TRUE
    assert loaded.metadata.get_model_info().inference == _USER_TRUE


def test_log_model_rejects_invalid_inference_before_creating_logged_model():
    experiment_id = mlflow.set_experiment("inference-validation").experiment_id
    with pytest.raises(MlflowException, match="Unknown key"):
        mlflow.pyfunc.log_model(
            name="model", python_model=_IdentityModel(), inference={"batchabel": True}
        )
    assert mlflow.search_logged_models(experiment_ids=[experiment_id], output_format="list") == []


def test_save_model_and_log_model_write_the_same_mlmodel(tmp_path):
    save_path = tmp_path / "saved"
    mlflow.pyfunc.save_model(
        path=save_path, python_model=_IdentityModel(), inference={"batchable": False}
    )
    with mlflow.start_run():
        model_info = mlflow.pyfunc.log_model(
            name="model", python_model=_IdentityModel(), inference={"batchable": False}
        )
    log_path = mlflow.artifacts.download_artifacts(model_info.model_uri, dst_path=tmp_path / "log")

    # Keys that identify one particular logged copy of the model.
    volatile = {"artifact_path", "model_id", "model_uuid", "run_id", "utc_time_created"}

    def _load(path):
        return {
            k: v
            for k, v in yaml.safe_load((Path(path) / "MLmodel").read_text()).items()
            if k not in volatile
        }

    saved = _load(save_path)
    logged = _load(log_path)
    assert saved["inference"] == {"batchable": {"value": False, "source": "user"}}
    assert saved == logged


_FLAVOR_MODULES = [
    "mlflow.catboost",
    "mlflow.diffusers",
    "mlflow.dspy",
    "mlflow.h2o",
    "mlflow.johnsnowlabs",
    "mlflow.keras",
    "mlflow.langchain",
    "mlflow.lightgbm",
    "mlflow.llama_index",
    "mlflow.onnx",
    "mlflow.openai",
    "mlflow.paddle",
    "mlflow.pmdarima",
    "mlflow.prophet",
    "mlflow.pyfunc",
    "mlflow.pytorch",
    "mlflow.sentence_transformers",
    "mlflow.sklearn",
    "mlflow.spacy",
    "mlflow.spark",
    "mlflow.statsmodels",
    "mlflow.tensorflow",
    "mlflow.transformers",
    "mlflow.xgboost",
]


_FLAVOR_FUNCTIONS = [
    *((module, function) for module in _FLAVOR_MODULES for function in ("log_model", "save_model")),
    ("mlflow.shap", "log_explainer"),
    ("mlflow.shap", "save_explainer"),
]


@pytest.mark.parametrize(("module_name", "function_name"), _FLAVOR_FUNCTIONS)
def test_flavor_accepts_and_documents_inference(module_name, function_name):
    func = getattr(importlib.import_module(module_name), function_name)
    param = inspect.signature(func).parameters["inference"]
    assert param.default is None
    assert param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY)
    assert "{{ inference }}" not in func.__doc__
    assert "``batchable`` (``bool``)" in func.__doc__


def test_flavor_list_covers_every_log_model():
    mlflow_root = Path(mlflow.__file__).parent
    packages = {
        "mlflow." + path.relative_to(mlflow_root).parts[0]
        for path in mlflow_root.rglob("*.py")
        if re.search(r"^def log_(model|explainer)\(", path.read_text(), re.MULTILINE)
    }
    assert packages == {module for module, _ in _FLAVOR_FUNCTIONS}
