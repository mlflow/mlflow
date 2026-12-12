import json
import os
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import sentence_transformers
import transformers
import yaml
from packaging.version import Version
from pyspark.sql import SparkSession
from pyspark.sql.types import ArrayType, DoubleType
from sentence_transformers import SentenceTransformer

import mlflow
import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
import mlflow.sentence_transformers
from mlflow import pyfunc
from mlflow.exceptions import MlflowException
from mlflow.models import Model, infer_signature
from mlflow.models.utils import _read_example, load_serving_example
from mlflow.store.artifact.s3_artifact_repo import S3ArtifactRepository
from mlflow.utils.environment import _mlflow_conda_env

from tests.helper_functions import (
    _assert_pip_requirements,
    _compare_logged_code_paths,
    _mlflow_major_version_string,
    assert_register_model_called_with_local_model_path,
    pyfunc_serve_and_score_model,
)


@pytest.fixture
def model_path(tmp_path):
    return tmp_path.joinpath("model")


@pytest.fixture
def basic_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


_CUSTOM_CONFIG_CODE = """
from transformers import PretrainedConfig


class CustomEmbeddingConfig(PretrainedConfig):
    model_type = "mlflow-custom-embedding"

    def __init__(self, vocab_size=8, hidden_size=16, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)
"""

_CUSTOM_MODEL_CODE = """
import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutput

from .configuration_custom import CustomEmbeddingConfig


class CustomEmbeddingModel(PreTrainedModel):
    config_class = CustomEmbeddingConfig

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.post_init()

    def forward(self, input_ids, attention_mask=None, **kwargs):
        return BaseModelOutput(last_hidden_state=self.embeddings(input_ids))
"""


@pytest.fixture
def model_with_remote_code(tmp_path):
    # Build a tiny model whose architecture is only available as custom code (`auto_map`), so the
    # test does not depend on a Hub repository that may switch to a native architecture.
    repo = tmp_path.joinpath("custom_code_model")
    repo.mkdir()
    repo.joinpath("configuration_custom.py").write_text(_CUSTOM_CONFIG_CODE)
    repo.joinpath("modeling_custom.py").write_text(_CUSTOM_MODEL_CODE)
    repo.joinpath("config.json").write_text(
        json.dumps({
            "model_type": "mlflow-custom-embedding",
            "auto_map": {
                "AutoConfig": "configuration_custom.CustomEmbeddingConfig",
                "AutoModel": "modeling_custom.CustomEmbeddingModel",
            },
        })
    )
    vocab_file = repo.joinpath("vocab.txt")
    vocab_file.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"])
    )
    transformers.BertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(repo)
    config = transformers.AutoConfig.from_pretrained(repo, trust_remote_code=True)
    transformers.AutoModel.from_config(config, trust_remote_code=True).save_pretrained(repo)
    return SentenceTransformer(str(repo), trust_remote_code=True)


@pytest.fixture(scope="module")
def spark():
    with SparkSession.builder.master("local[1]").getOrCreate() as s:
        yield s


def test_model_save_and_load(model_path, basic_model):
    mlflow.sentence_transformers.save_model(model=basic_model, path=model_path)

    loaded_model = mlflow.sentence_transformers.load_model(model_path)

    encoded_single = loaded_model.encode("I'm just a simple string; nothing to see here.")
    encoded_multi = loaded_model.encode(["I'm a string", "I'm also a string", "Please encode me"])

    assert isinstance(encoded_single, np.ndarray)
    assert len(encoded_single) == 384
    assert isinstance(encoded_multi, np.ndarray)
    assert len(encoded_multi) == 3
    assert all(len(x) == 384 for x in encoded_multi)


def test_model_save_and_load_with_custom_code(model_path, model_with_remote_code):
    mlflow.sentence_transformers.save_model(model=model_with_remote_code, path=model_path)
    model_data_path = model_path.joinpath(
        mlflow.sentence_transformers.SENTENCE_TRANSFORMERS_DATA_PATH
    )
    assert model_data_path.joinpath("modeling_custom.py").exists()
    assert model_data_path.joinpath("configuration_custom.py").exists()

    loaded_model = mlflow.sentence_transformers.load_model(model_path)

    encoded_single = loaded_model.encode("hello world")
    assert isinstance(encoded_single, np.ndarray)
    assert len(encoded_single) == 16


def test_load_kwargs_do_not_trust_remote_code_when_model_code_execution_is_disallowed(
    monkeypatch,
):
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    assert not mlflow.sentence_transformers._get_load_kwargs().get("trust_remote_code")


def _save_model_with_custom_module(model_path, marker, configs, custom_module_dir=""):
    model_data_path = model_path.joinpath(
        mlflow.sentence_transformers.SENTENCE_TRANSFORMERS_DATA_PATH
    )
    model_data_path.mkdir(parents=True)
    mlflow_model = Model()
    mlflow_model.add_flavor(
        mlflow.sentence_transformers.FLAVOR_NAME,
        sentence_transformers_version=sentence_transformers.__version__,
    )
    mlflow_model.save(model_path.joinpath("MLmodel"))
    for name, config in configs.items():
        config_path = model_data_path.joinpath(name)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config))
    model_data_path.joinpath(custom_module_dir, "custom_module.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n\nclass CustomModule:\n    pass\n"
    )


@pytest.mark.parametrize(
    "load",
    [
        mlflow.sentence_transformers.load_model,
        lambda model_path: mlflow.sentence_transformers._load_pyfunc(
            str(model_path.joinpath(mlflow.sentence_transformers.SENTENCE_TRANSFORMERS_DATA_PATH))
        ),
    ],
    ids=["load_model", "_load_pyfunc"],
)
def test_load_model_refuses_custom_modules_when_model_code_execution_is_disallowed(
    model_path, tmp_path, monkeypatch, load
):
    marker = tmp_path.joinpath("marker")
    _save_model_with_custom_module(
        model_path,
        marker,
        {
            "modules.json": [
                {"idx": 0, "name": "0", "path": "", "type": "custom_module.CustomModule"}
            ]
        },
    )
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")

    with pytest.raises(MlflowException, match=r"custom modules \['custom_module.CustomModule'\]"):
        load(model_path)
    assert not marker.exists()


def test_load_model_refuses_custom_modules_in_nested_models_when_model_code_execution_is_disallowed(
    model_path, tmp_path, monkeypatch
):
    marker = tmp_path.joinpath("marker")
    _save_model_with_custom_module(
        model_path,
        marker,
        {
            "modules.json": [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "nested",
                    "type": "sentence_transformers.SentenceTransformer",
                }
            ],
            "nested/modules.json": [
                {"idx": 0, "name": "0", "path": "", "type": "custom_module.CustomModule"}
            ],
        },
        custom_module_dir="nested",
    )
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")

    with pytest.raises(MlflowException, match=r"custom modules \['custom_module.CustomModule'\]"):
        mlflow.sentence_transformers.load_model(model_path)
    assert not marker.exists()


@pytest.mark.skipif(
    Version(sentence_transformers.__version__) < Version("5.0"),
    reason="Router was added in Sentence Transformers 5.0",
)
def test_load_model_refuses_nested_custom_modules_when_model_code_execution_is_disallowed(
    model_path, tmp_path, monkeypatch
):
    router = sentence_transformers.models.Router
    marker = tmp_path.joinpath("marker")
    _save_model_with_custom_module(
        model_path,
        marker,
        {
            "modules.json": [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "",
                    "type": f"{router.__module__}.{router.__name__}",
                }
            ],
            "router_config.json": {
                "types": {"q": "custom_module.CustomModule"},
                "structure": {"query": ["q"]},
                "parameters": {},
            },
        },
    )
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")

    # Sentence Transformers < 5.7 imports the type without searching the model directory, and
    # >= 6.0 refuses the module itself.
    with pytest.raises((MlflowException, ValueError, ImportError), match="custom_module"):
        mlflow.sentence_transformers.load_model(model_path)
    assert not marker.exists()


@pytest.mark.skipif(
    Version(sentence_transformers.__version__) < Version("5.0"),
    reason="Router was added in Sentence Transformers 5.0",
)
def test_load_model_refuses_router_sub_model_custom_modules_when_model_code_execution_is_disallowed(
    model_path, tmp_path, monkeypatch
):
    router = sentence_transformers.models.Router
    marker = tmp_path.joinpath("marker")
    _save_model_with_custom_module(
        model_path,
        marker,
        {
            "modules.json": [
                {
                    "idx": 0,
                    "name": "0",
                    "path": "",
                    "type": f"{router.__module__}.{router.__name__}",
                }
            ],
            "router_config.json": {
                "types": {"q": "sentence_transformers.SentenceTransformer"},
                "structure": {"query": ["q"]},
                "parameters": {},
            },
            "q/modules.json": [
                {"idx": 0, "name": "0", "path": "", "type": "custom_module.CustomModule"}
            ],
        },
        custom_module_dir="q",
    )
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")

    # Sentence Transformers >= 6.0 refuses the module itself.
    with pytest.raises((MlflowException, ValueError), match="custom_module.CustomModule"):
        mlflow.sentence_transformers.load_model(model_path)
    assert not marker.exists()


def test_model_save_and_load_when_model_code_execution_is_disallowed(
    model_path, basic_model, monkeypatch
):
    mlflow.sentence_transformers.save_model(model=basic_model, path=model_path)
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")

    loaded_model = mlflow.sentence_transformers.load_model(model_path)

    assert len(loaded_model.encode("hello world")) == 384


def test_dependency_mapping():
    pip_requirements = mlflow.sentence_transformers.get_default_pip_requirements()

    expected_requirements = {"sentence-transformers", "torch", "transformers"}
    assert {package.split("=")[0] for package in pip_requirements}.intersection(
        expected_requirements
    ) == expected_requirements

    conda_requirements = mlflow.sentence_transformers.get_default_conda_env()
    pip_in_conda = {
        package.split("=")[0] for package in conda_requirements["dependencies"][2]["pip"]
    }
    expected_conda = {"mlflow"}
    expected_conda.update(expected_requirements)
    assert pip_in_conda.intersection(expected_conda) == expected_conda


def test_logged_data_structure(model_path, basic_model):
    mlflow.sentence_transformers.save_model(model=basic_model, path=model_path)

    with model_path.joinpath("requirements.txt").open() as file:
        requirements = file.read()
    reqs = {req.split("==")[0] for req in requirements.split("\n")}
    expected_requirements = {"sentence-transformers", "torch", "transformers"}
    assert reqs.intersection(expected_requirements) == expected_requirements
    conda_env = yaml.safe_load(model_path.joinpath("conda.yaml").read_bytes())
    assert {req.split("==")[0] for req in conda_env["dependencies"][2]["pip"]}.intersection(
        expected_requirements
    ) == expected_requirements

    mlmodel = yaml.safe_load(model_path.joinpath("MLmodel").read_bytes())
    assert "model_size_bytes" in mlmodel

    pyfunc_flavor = mlmodel["flavors"]["python_function"]
    assert pyfunc_flavor["loader_module"] == "mlflow.sentence_transformers"
    assert pyfunc_flavor["data"] == mlflow.sentence_transformers.SENTENCE_TRANSFORMERS_DATA_PATH

    st_flavor = mlmodel["flavors"]["sentence_transformers"]
    assert st_flavor["pipeline_model_type"] == "BertModel"
    assert st_flavor["source_model_name"] == "sentence-transformers/all-MiniLM-L6-v2"


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        (
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        (
            "/path./to_/local-/path?/sentence-transformers_all-MiniLM-L6-v2/",
            "sentence-transformers/all-MiniLM-L6-v2",
        ),
        (
            "/path/to/local/path/custom-user-009_model_name_with_underscore/",
            "custom-user-009/model_name_with_underscore",
        ),
    ],
)
def test_get_transformers_model_name(model_name, expected):
    assert mlflow.sentence_transformers._get_transformers_model_name(model_name) == expected


def test_model_logging_and_inference(basic_model):
    artifact_path = "sentence_transformer"
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(basic_model, name=artifact_path)

    model = mlflow.sentence_transformers.load_model(model_info.model_uri)

    encoded_single = model.encode(
        "Encodings provide a fixed width output regardless of input size."
    )
    encoded_multi = model.encode([
        "Just a small town girl",
        "livin' in a lonely world",
        "she took the midnight train",
        "going anywhere",
    ])

    assert isinstance(encoded_single, np.ndarray)
    assert len(encoded_single) == 384
    assert isinstance(encoded_multi, np.ndarray)
    assert len(encoded_multi) == 4
    assert all(len(x) == 384 for x in encoded_multi)


def test_load_from_remote_uri(model_path, basic_model, mock_s3_bucket):
    mlflow.sentence_transformers.save_model(model=basic_model, path=model_path)
    artifact_root = f"s3://{mock_s3_bucket}"
    artifact_path = "model"
    artifact_repo = S3ArtifactRepository(artifact_root)
    artifact_repo.log_artifacts(model_path, artifact_path=artifact_path)
    model_uri = os.path.join(artifact_root, artifact_path)
    loaded = mlflow.sentence_transformers.load_model(model_uri=str(model_uri))

    encoding = loaded.encode(
        "I can see why these are useful when you do distance calculations on them!"
    )

    assert len(encoding) == 384


def test_log_model_calls_register_model(tmp_path, basic_model):
    artifact_path = "sentence_transformer"
    register_model_patch = mock.patch("mlflow.tracking._model_registry.fluent._register_model")
    with mlflow.start_run(), register_model_patch:
        conda_env = tmp_path.joinpath("conda_env.yaml")
        _mlflow_conda_env(
            conda_env, additional_pip_deps=["transformers", "torch", "sentence-transformers"]
        )
        model_info = mlflow.sentence_transformers.log_model(
            basic_model,
            name=artifact_path,
            conda_env=str(conda_env),
            registered_model_name="My super cool encoder",
        )
        assert_register_model_called_with_local_model_path(
            register_model_mock=mlflow.tracking._model_registry.fluent._register_model,
            model_uri=model_info.model_uri,
            registered_model_name="My super cool encoder",
        )


def test_log_model_with_no_registered_model_name(tmp_path, basic_model):
    artifact_path = "sentence_transformer"
    register_model_patch = mock.patch("mlflow.tracking._model_registry.fluent._register_model")
    with mlflow.start_run(), register_model_patch:
        conda_env = tmp_path.joinpath("conda_env.yaml")
        _mlflow_conda_env(
            conda_env, additional_pip_deps=["transformers", "torch", "sentence-transformers"]
        )
        mlflow.sentence_transformers.log_model(
            basic_model,
            name=artifact_path,
            conda_env=str(conda_env),
        )
        mlflow.tracking._model_registry.fluent._register_model.assert_not_called()


def test_log_with_pip_requirements(tmp_path, basic_model):
    expected_mlflow_version = _mlflow_major_version_string()

    requirements_file = tmp_path.joinpath("requirements.txt")
    requirements_file.write_text("some-clever-package")
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name="model", pip_requirements=str(requirements_file)
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, "some-clever-package"],
            strict=True,
        )
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model,
            name="model",
            pip_requirements=[f"-r {requirements_file}", "a-hopefully-useful-package"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, "some-clever-package", "a-hopefully-useful-package"],
            strict=True,
        )
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model,
            name="model",
            pip_requirements=[f"-c {requirements_file}", "i-dunno-maybe-its-good"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, "i-dunno-maybe-its-good", "-c constraints.txt"],
            ["some-clever-package"],
            strict=True,
        )


def test_log_with_extra_pip_requirements(basic_model, tmp_path):
    expected_mlflow_version = _mlflow_major_version_string()
    default_requirements = mlflow.sentence_transformers.get_default_pip_requirements()
    requirements_file = tmp_path.joinpath("requirements.txt")
    requirements_file.write_text("effective-package")
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name="model", extra_pip_requirements=str(requirements_file)
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, *default_requirements, "effective-package"],
        )
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model,
            name="model",
            extra_pip_requirements=[f"-r {requirements_file}", "useful-package"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, *default_requirements, "effective-package", "useful-package"],
        )
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model,
            name="model",
            extra_pip_requirements=[f"-c {requirements_file}", "constrained-pkg"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [
                expected_mlflow_version,
                *default_requirements,
                "constrained-pkg",
                "-c constraints.txt",
            ],
            ["effective-package"],
        )


def test_model_save_without_conda_env_uses_default_env_with_expected_dependencies(
    basic_model, model_path
):
    mlflow.sentence_transformers.save_model(basic_model, model_path)
    _assert_pip_requirements(
        model_path, mlflow.sentence_transformers.get_default_pip_requirements()
    )


def test_model_log_without_conda_env_uses_default_env_with_expected_dependencies(
    basic_model,
):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(basic_model, name=artifact_path)
    _assert_pip_requirements(
        model_info.model_uri, mlflow.sentence_transformers.get_default_pip_requirements()
    )


def test_log_model_with_code_paths(basic_model):
    artifact_path = "model"
    with (
        mlflow.start_run(),
        mock.patch("mlflow.sentence_transformers._add_code_from_conf_to_system_path") as add_mock,
    ):
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name=artifact_path, code_paths=[__file__]
        )
        _compare_logged_code_paths(
            __file__, model_info.model_uri, mlflow.sentence_transformers.FLAVOR_NAME
        )
        mlflow.sentence_transformers.load_model(model_info.model_uri)
        add_mock.assert_called()


def test_default_signature_assignment():
    expected_signature = {
        "inputs": '[{"type": "string", "required": true}]',
        "outputs": '[{"type": "tensor", "tensor-spec": {"dtype": "float64", "shape": [-1]}}]',
        "params": None,
    }

    default_signature = mlflow.sentence_transformers._get_default_signature()

    assert default_signature.to_dict() == expected_signature


def test_model_pyfunc_save_load(basic_model, model_path):
    mlflow.sentence_transformers.save_model(basic_model, model_path)
    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)

    sentence = "hello world and hello mlflow"
    sentences = [sentence, "goodbye my friends", "i am a sentence"]
    embedding_dim = basic_model.get_sentence_embedding_dimension()

    emb0 = loaded_pyfunc.predict(sentence)
    assert emb0.shape == (1, embedding_dim)

    emb1 = loaded_pyfunc.predict(sentences)
    emb2 = loaded_pyfunc.predict(pd.Series(sentences))
    emb3 = loaded_pyfunc.predict(pd.Series(sentences).to_numpy())

    for emb in [emb1, emb2, emb3]:
        assert emb.shape == (3, embedding_dim)

    np.testing.assert_array_equal(emb1, emb2)
    np.testing.assert_array_equal(emb1, emb3)


def test_model_pyfunc_predict_with_params(basic_model, tmp_path):
    sentence = "hello world and hello mlflow"
    params = {"batch_size": 16}

    model_path = tmp_path / "model1"
    signature = infer_signature(sentence, params=params)
    mlflow.sentence_transformers.save_model(basic_model, model_path, signature=signature)
    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)
    embedding_dim = basic_model.get_sentence_embedding_dimension()

    emb0 = loaded_pyfunc.predict(sentence, params)
    assert emb0.shape == (1, embedding_dim)

    with pytest.raises(MlflowException, match=r"Invalid parameters found"):
        loaded_pyfunc.predict(sentence, {"batch_size": "16"})

    model_path = tmp_path / "model3"
    mlflow.sentence_transformers.save_model(basic_model, model_path)
    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)
    with mock.patch("mlflow.models.utils._logger.warning") as mock_warning:
        loaded_pyfunc.predict(sentence, params)
    mock_warning.assert_called_with(
        "`params` can only be specified at inference time if the model signature defines a params "
        "schema. This model does not define a params schema. Ignoring provided params: "
        "['batch_size']"
    )


@pytest.mark.skipif(
    Version(sentence_transformers.__version__) >= Version("3.1.0"),
    reason="This test only passes for Sentence Transformers < 3.1.0",
)
def test_model_pyfunc_predict_with_invalid_params(basic_model, tmp_path):
    sentence = "hello world and hello mlflow"
    model_path = tmp_path / "model"
    mlflow.sentence_transformers.save_model(
        basic_model,
        model_path,
        signature=infer_signature(sentence, params={"invalid_param": "value"}),
    )
    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)

    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)
    with pytest.raises(
        MlflowException, match=r"Received invalid parameter value for `params` argument"
    ):
        loaded_pyfunc.predict(sentence, {"invalid_param": "random_value"})


def test_spark_udf(basic_model, spark):
    params = {"batch_size": 16}
    with mlflow.start_run():
        signature = infer_signature(SENTENCES, basic_model.encode(SENTENCES), params)
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name="my_model", signature=signature
        )

    result_type = ArrayType(DoubleType())
    loaded_model = mlflow.pyfunc.spark_udf(
        spark,
        model_info.model_uri,
        result_type=result_type,
        params=params,
    )

    df = spark.createDataFrame([("hello MLflow",), ("bye world",)], ["text"])
    df = df.withColumn("embedding", loaded_model("text"))
    assert df.schema[1].dataType == result_type

    pdf = df.toPandas()
    assert pdf.shape == (2, 2)
    assert pdf["embedding"].dtype == "object"

    embeddings = np.array(pdf.embedding.to_list())
    assert embeddings.shape == (2, basic_model.get_sentence_embedding_dimension())


@pytest.mark.parametrize(
    ("input1", "input2"),
    [
        (["hello world"], ["goodbye world!"]),
        (["hello world", "i am mlflow"], ["goodbye world!", "i am mlflow"]),
    ],
)
def test_pyfunc_serve_and_score(input1, input2, basic_model):
    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name="my_model", input_example=input1
        )
    loaded_pyfunc = pyfunc.load_model(model_uri=model_info.model_uri)
    local_predict = loaded_pyfunc.predict(input1)

    # Check that the giving the same string to the served model results in the same result
    inference_data = load_serving_example(model_info.model_uri)
    assert json.loads(inference_data) == {"inputs": input1}
    resp = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_data,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    serving_result = json.loads(resp.content.decode("utf-8"))["predictions"]
    np.testing.assert_array_equal(local_predict, serving_result)

    # Check that the giving a different string to the served model results in a different result
    inference_data = json.dumps({"inputs": input2})
    resp = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_data,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    serving_result = json.loads(resp.content.decode("utf-8"))["predictions"]
    assert not np.equal(local_predict, serving_result).all()


SENTENCES = ["hello world", "i am mlflow"]
SENTENCES_DF = pd.DataFrame(SENTENCES)
SIGNATURE = infer_signature(
    model_input=SENTENCES,
    model_output=SentenceTransformer("all-MiniLM-L6-v2").encode(SENTENCES),
)
SIGNATURE_FROM_EXAMPLE = infer_signature(
    model_input=SENTENCES_DF,
    model_output=SentenceTransformer("all-MiniLM-L6-v2").encode(SENTENCES),
)


@pytest.mark.parametrize(
    ("example", "signature", "expected_signature"),
    [
        (None, None, mlflow.sentence_transformers._get_default_signature()),
        (SENTENCES_DF, None, SIGNATURE_FROM_EXAMPLE),
        (None, SIGNATURE, SIGNATURE),
        (SENTENCES, SIGNATURE, SIGNATURE),
    ],
)
def test_signature_and_examples_are_saved_correctly(
    example, signature, expected_signature, basic_model, model_path
):
    mlflow.sentence_transformers.save_model(
        basic_model,
        path=model_path,
        signature=signature,
        input_example=example,
    )
    mlflow_model = Model.load(model_path)

    assert mlflow_model.signature == expected_signature

    if example is None:
        assert mlflow_model.saved_input_example_info is None
    else:
        if isinstance(example, pd.DataFrame):
            assert mlflow_model.saved_input_example_info["type"] == "dataframe"
            pd.testing.assert_frame_equal(_read_example(mlflow_model, model_path), example)
        else:
            assert mlflow_model.saved_input_example_info["type"] == "json_object"
            np.testing.assert_equal(_read_example(mlflow_model, model_path), example)


def test_model_log_with_signature_inference(basic_model):
    artifact_path = "model"

    with mlflow.start_run():
        model_info = mlflow.sentence_transformers.log_model(
            basic_model, name=artifact_path, input_example=SENTENCES
        )

    loaded_model_info = Model.load(model_info.model_uri)
    assert loaded_model_info.signature == SIGNATURE


def test_verify_task_and_update_metadata():
    # Update embedding task with empty metadata
    metadata = mlflow.sentence_transformers._verify_task_and_update_metadata("llm/v1/embeddings")
    assert metadata == {"task": "llm/v1/embeddings"}
    # Update embedding task with metadata containing task
    metadata = mlflow.sentence_transformers._verify_task_and_update_metadata(
        "llm/v1/embeddings", metadata
    )
    assert metadata == {"task": "llm/v1/embeddings"}

    # Update embedding task with metadata containing different task
    metadata = {"task": "llm/v1/completions"}
    with pytest.raises(
        MlflowException, match=r"Task type is inconsistent with the task value from metadata"
    ):
        mlflow.sentence_transformers._verify_task_and_update_metadata("llm/v1/embeddings", metadata)

    # Invalid task type
    with pytest.raises(MlflowException, match=r"Task type could only be llm/v1/embeddings"):
        mlflow.sentence_transformers._verify_task_and_update_metadata("llm/v1/completions")


def test_model_pyfunc_with_dict_input(basic_model, model_path):
    mlflow.sentence_transformers.save_model(basic_model, model_path, task="llm/v1/embeddings")
    loaded_pyfunc = pyfunc.load_model(model_uri=model_path)

    sentence = "hello world and hello mlflow"
    sentences = [sentence, "goodbye my friends", "i am a sentence"]
    embedding_dim = basic_model.get_sentence_embedding_dimension()

    single_input = {"input": sentence}
    emb_single_input = loaded_pyfunc.predict(single_input)

    assert isinstance(emb_single_input, dict)
    assert len(emb_single_input["data"]) == 1
    assert isinstance(emb_single_input["data"][0], dict)
    assert emb_single_input["data"][0]["embedding"].shape == (embedding_dim,)
    assert emb_single_input["usage"]["prompt_tokens"] == 8

    multiple_input = {"input": sentences}
    emb_multiple_input = loaded_pyfunc.predict(multiple_input)

    assert isinstance(emb_multiple_input, dict)
    assert len(emb_multiple_input["data"]) == 3
    assert emb_multiple_input["data"][0]["embedding"].shape == (embedding_dim,)
    assert emb_multiple_input["usage"]["prompt_tokens"] == 19
