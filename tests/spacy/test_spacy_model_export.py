import functools
import json
import os
import random
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import pandas as pd
import pytest
import spacy
import yaml
from packaging.version import Version
from spacy.training.callbacks import create_copy_from_base_model
from spacy.util import compounding, minibatch

import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
import mlflow.spacy
from mlflow import pyfunc
from mlflow.exceptions import MlflowException
from mlflow.models import Model, infer_signature
from mlflow.models.utils import _read_example, load_serving_example
from mlflow.tracking.artifact_utils import _download_artifact_from_uri
from mlflow.utils.environment import _mlflow_conda_env
from mlflow.utils.file_utils import TempDir
from mlflow.utils.model_utils import _get_flavor_configuration

from tests.helper_functions import (
    _assert_pip_requirements,
    _compare_conda_env_requirements,
    _compare_logged_code_paths,
    _is_available_on_pypi,
    _mlflow_major_version_string,
    allow_infer_pip_requirements_fallback_if,
    pyfunc_serve_and_score_model,
)

EXTRA_PYFUNC_SERVING_TEST_ARGS = (
    [] if _is_available_on_pypi("spacy") else ["--env-manager", "local"]
)


class ModelWithData(NamedTuple):
    model: Any
    inference_data: Any


spacy_version = Version(spacy.__version__)
IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0 = spacy_version >= Version("3.0.0")


@pytest.fixture(scope="module")
def spacy_model_with_data():
    # Creating blank model and setting up the spaCy pipeline
    nlp = spacy.blank("en")
    if IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0:
        from spacy.pipeline.tok2vec import DEFAULT_TOK2VEC_MODEL

        model = {
            "@architectures": "spacy.TextCatCNN.v1",
            "exclusive_classes": True,
            "tok2vec": DEFAULT_TOK2VEC_MODEL,
        }
        textcat = nlp.add_pipe("textcat", config={"model": model}, last=True)
    else:
        textcat = nlp.create_pipe(
            "textcat", config={"exclusive_classes": True, "architecture": "simple_cnn"}
        )
        nlp.add_pipe(textcat, last=True)

    # Training the model to recognize between computer graphics and baseball in 20newsgroups dataset
    categories = ["comp.graphics", "rec.sport.baseball"]
    for cat in categories:
        textcat.add_label(cat)

    # Split train/test and train the model
    train_x, train_y, test_x, _ = _get_train_test_dataset()
    train_data = list(zip(train_x, [{"cats": cats} for cats in train_y]))

    if IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0:
        from spacy.training import Example

        train_data = [Example.from_dict(nlp.make_doc(text), cats) for text, cats in train_data]

    _train_model(nlp, train_data)
    return ModelWithData(nlp, pd.DataFrame(test_x))


@pytest.fixture
def spacy_custom_env(tmp_path):
    conda_env = os.path.join(tmp_path, "conda_env.yml")
    _mlflow_conda_env(conda_env, additional_pip_deps=["pytest", "spacy"])
    return conda_env


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def test_model_save_load(spacy_model_with_data, model_path):
    spacy_model = spacy_model_with_data.model
    mlflow.spacy.save_model(spacy_model=spacy_model, path=model_path)
    loaded_model = mlflow.spacy.load_model(model_path)

    # Remove a `_sourced_vectors_hashes` field which is added when spaCy loads a model:
    # https://github.com/explosion/spaCy/blob/e8ef4a46d5dbc9bb6d629ecd0b02721d6bdf2f87/spacy/language.py#L1701
    loaded_model.meta.pop("_sourced_vectors_hashes", None)

    # Comparing the meta dictionaries for the original and loaded models
    assert spacy_model.meta == loaded_model.meta

    # Load pyfunc model using saved model and asserting its predictions are equal to the created one
    pyfunc_loaded = mlflow.pyfunc.load_model(model_path)
    assert all(
        _predict(spacy_model, spacy_model_with_data.inference_data)
        == pyfunc_loaded.predict(spacy_model_with_data.inference_data)
    )


def test_model_export_with_schema_and_examples(spacy_model_with_data):
    spacy_model = spacy_model_with_data.model
    signature_ = infer_signature(spacy_model_with_data.inference_data)
    example_ = spacy_model_with_data.inference_data.head(3)
    for signature in (None, signature_):
        for example in (None, example_):
            with TempDir() as tmp:
                path = tmp.path("model")
                mlflow.spacy.save_model(
                    spacy_model, path=path, signature=signature, input_example=example
                )
                mlflow_model = Model.load(path)
                if signature is not None or example is None:
                    assert signature == mlflow_model.signature
                else:
                    # signature is inferred from input_example
                    assert mlflow_model.signature is not None
                if example is None:
                    assert mlflow_model.saved_input_example_info is None
                else:
                    assert all((_read_example(mlflow_model, path) == example).all())


def test_predict_df_with_wrong_shape(spacy_model_with_data, model_path):
    mlflow.spacy.save_model(spacy_model=spacy_model_with_data.model, path=model_path)
    pyfunc_loaded = mlflow.pyfunc.load_model(model_path)

    # Concatenating with itself to duplicate column and mess up input shape
    # then asserting n MlflowException is raised
    with pytest.raises(MlflowException, match="Shape of input dataframe must be"):
        pyfunc_loaded.predict(
            pd.concat(
                [spacy_model_with_data.inference_data, spacy_model_with_data.inference_data], axis=1
            )
        )


def test_model_log(spacy_model_with_data, tracking_uri_mock):
    spacy_model = spacy_model_with_data.model
    old_uri = mlflow.get_tracking_uri()
    # should_start_run tests whether or not calling log_model() automatically starts a run.
    for should_start_run in [False, True]:
        with TempDir(chdr=True, remove_on_exit=True):
            try:
                artifact_path = "model"
                if should_start_run:
                    mlflow.start_run()
                model_info = mlflow.spacy.log_model(spacy_model, name=artifact_path)
                model_uri = model_info.model_uri
                assert model_info.model_uri == model_uri

                # Load model
                spacy_model_loaded = mlflow.spacy.load_model(model_uri=model_uri)
                assert all(
                    _predict(spacy_model, spacy_model_with_data.inference_data)
                    == _predict(spacy_model_loaded, spacy_model_with_data.inference_data)
                )
            finally:
                mlflow.end_run()
                mlflow.set_tracking_uri(old_uri)


def test_model_save_persists_requirements_in_mlflow_model_directory(
    spacy_model_with_data, model_path, spacy_custom_env
):
    mlflow.spacy.save_model(
        spacy_model=spacy_model_with_data.model, path=model_path, conda_env=spacy_custom_env
    )

    saved_pip_req_path = os.path.join(model_path, "requirements.txt")
    _compare_conda_env_requirements(spacy_custom_env, saved_pip_req_path)


def test_save_model_with_pip_requirements(spacy_model_with_data, tmp_path):
    expected_mlflow_version = _mlflow_major_version_string()
    # Path to a requirements file
    tmpdir1 = tmp_path.joinpath("1")
    req_file = tmp_path.joinpath("requirements.txt")
    req_file.write_text("a")
    mlflow.spacy.save_model(spacy_model_with_data.model, tmpdir1, pip_requirements=str(req_file))
    _assert_pip_requirements(tmpdir1, [expected_mlflow_version, "a"], strict=True)

    # List of requirements
    tmpdir2 = tmp_path.joinpath("2")
    mlflow.spacy.save_model(
        spacy_model_with_data.model,
        tmpdir2,
        pip_requirements=[f"-r {req_file}", "b"],
    )
    _assert_pip_requirements(tmpdir2, [expected_mlflow_version, "a", "b"], strict=True)

    # Constraints file
    tmpdir3 = tmp_path.joinpath("3")
    mlflow.spacy.save_model(
        spacy_model_with_data.model,
        tmpdir3,
        pip_requirements=[f"-c {req_file}", "b"],
    )
    _assert_pip_requirements(
        tmpdir3, [expected_mlflow_version, "b", "-c constraints.txt"], ["a"], strict=True
    )


def test_save_model_with_extra_pip_requirements(spacy_model_with_data, tmp_path):
    expected_mlflow_version = _mlflow_major_version_string()
    default_reqs = mlflow.spacy.get_default_pip_requirements()

    # Path to a requirements file
    tmpdir1 = tmp_path.joinpath("1")
    req_file = tmp_path.joinpath("requirements.txt")
    req_file.write_text("a")
    mlflow.spacy.save_model(
        spacy_model_with_data.model, tmpdir1, extra_pip_requirements=str(req_file)
    )
    _assert_pip_requirements(tmpdir1, [expected_mlflow_version, *default_reqs, "a"])

    # List of requirements
    tmpdir2 = tmp_path.joinpath("2")
    mlflow.spacy.save_model(
        spacy_model_with_data.model,
        tmpdir2,
        extra_pip_requirements=[f"-r {req_file}", "b"],
    )
    _assert_pip_requirements(tmpdir2, [expected_mlflow_version, *default_reqs, "a", "b"])

    # Constraints file
    tmpdir3 = tmp_path.joinpath("3")
    mlflow.spacy.save_model(
        spacy_model_with_data.model,
        tmpdir3,
        extra_pip_requirements=[f"-c {req_file}", "b"],
    )
    _assert_pip_requirements(
        tmpdir3, [expected_mlflow_version, *default_reqs, "b", "-c constraints.txt"], ["a"]
    )


def test_model_save_persists_specified_conda_env_in_mlflow_model_directory(
    spacy_model_with_data, model_path, spacy_custom_env
):
    mlflow.spacy.save_model(
        spacy_model=spacy_model_with_data.model, path=model_path, conda_env=spacy_custom_env
    )

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)
    assert saved_conda_env_path != spacy_custom_env

    with open(spacy_custom_env) as f:
        spacy_custom_env_text = f.read()
    with open(saved_conda_env_path) as f:
        saved_conda_env_text = f.read()
    assert saved_conda_env_text == spacy_custom_env_text


def test_model_save_accepts_conda_env_as_dict(spacy_model_with_data, model_path):
    conda_env = dict(mlflow.spacy.get_default_conda_env())
    conda_env["dependencies"].append("pytest")
    mlflow.spacy.save_model(
        spacy_model=spacy_model_with_data.model, path=model_path, conda_env=conda_env
    )

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)

    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == conda_env


def test_model_log_persists_specified_conda_env_in_mlflow_model_directory(
    spacy_model_with_data, spacy_custom_env
):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(
            spacy_model_with_data.model,
            name=artifact_path,
            conda_env=spacy_custom_env,
        )
        model_path = _download_artifact_from_uri(model_info.model_uri)

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)
    assert saved_conda_env_path != spacy_custom_env

    with open(spacy_custom_env) as f:
        spacy_custom_env_text = f.read()
    with open(saved_conda_env_path) as f:
        saved_conda_env_text = f.read()
    assert saved_conda_env_text == spacy_custom_env_text


def test_model_log_persists_requirements_in_mlflow_model_directory(
    spacy_model_with_data, spacy_custom_env
):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(
            spacy_model_with_data.model,
            name=artifact_path,
            conda_env=spacy_custom_env,
        )
        model_path = _download_artifact_from_uri(model_info.model_uri)

    saved_pip_req_path = os.path.join(model_path, "requirements.txt")
    _compare_conda_env_requirements(spacy_custom_env, saved_pip_req_path)


def test_model_save_without_specified_conda_env_uses_default_env_with_expected_dependencies(
    spacy_model_with_data, model_path
):
    mlflow.spacy.save_model(spacy_model=spacy_model_with_data.model, path=model_path)
    _assert_pip_requirements(model_path, mlflow.spacy.get_default_pip_requirements())


def test_model_log_without_specified_conda_env_uses_default_env_with_expected_dependencies(
    spacy_model_with_data,
):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(spacy_model_with_data.model, name=artifact_path)
    _assert_pip_requirements(model_info.model_uri, mlflow.spacy.get_default_pip_requirements())


def test_model_log_with_pyfunc_flavor(spacy_model_with_data):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(spacy_model_with_data.model, name=artifact_path)

        loaded_model = Model.load(model_info.model_uri)
        assert pyfunc.FLAVOR_NAME in loaded_model.flavors


# In this test, `infer_pip_requirements` fails to load a spacy model for spacy < 3.0.0 due to:
# https://github.com/explosion/spaCy/issues/4658
@allow_infer_pip_requirements_fallback_if(not IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0)
def test_model_log_without_pyfunc_flavor():
    artifact_path = "model"
    nlp = spacy.blank("en")

    # Add a component not compatible with pyfunc
    if IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0:
        nlp.add_pipe("ner", last=True)
    else:
        ner = nlp.create_pipe("ner")
        nlp.add_pipe(ner, last=True)

    # Ensure the pyfunc flavor is not present after logging and loading the model
    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(nlp, name=artifact_path)
        model_path = _download_artifact_from_uri(model_info.model_uri)

        loaded_model = Model.load(model_path)
        assert loaded_model.flavors.keys() == {"spacy"}


def test_pyfunc_serve_and_score(spacy_model_with_data):
    model, inference_dataframe = spacy_model_with_data
    artifact_path = "model"
    with mlflow.start_run():
        if spacy_version <= Version("3.0.9"):
            extra_pip_requirements = ["click<8.1.0", "flask<2.1.0", "werkzeug<3"]
        elif spacy_version < Version("3.2.4"):
            extra_pip_requirements = ["click<8.1.0"]
        else:
            extra_pip_requirements = None
        model_info = mlflow.spacy.log_model(
            model,
            name=artifact_path,
            extra_pip_requirements=extra_pip_requirements,
            input_example=inference_dataframe,
        )

    inference_payload = load_serving_example(model_info.model_uri)
    resp = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=EXTRA_PYFUNC_SERVING_TEST_ARGS,
    )
    scores = pd.DataFrame(data=json.loads(resp.content.decode("utf-8"))["predictions"])
    pd.testing.assert_frame_equal(scores, _predict(model, inference_dataframe))


def test_log_model_with_code_paths(spacy_model_with_data):
    artifact_path = "model"
    with (
        mlflow.start_run(),
        mock.patch("mlflow.spacy._add_code_from_conf_to_system_path") as add_mock,
    ):
        model_info = mlflow.spacy.log_model(
            spacy_model_with_data.model, name=artifact_path, code_paths=[__file__]
        )
        _compare_logged_code_paths(__file__, model_info.model_uri, mlflow.spacy.FLAVOR_NAME)
        mlflow.spacy.load_model(model_info.model_uri)
        add_mock.assert_called()


def _train_model(nlp, train_data, n_iter=5):
    optimizer = nlp.begin_training()
    batch_sizes = compounding(4.0, 32.0, 1.001)
    for _ in range(n_iter):
        losses = {}
        random.shuffle(train_data)
        batches = minibatch(train_data, size=batch_sizes)
        for batch in batches:
            if IS_SPACY_VERSION_NEWER_THAN_OR_EQUAL_TO_3_0_0:
                nlp.update(batch, sgd=optimizer, drop=0.2, losses=losses)
            else:
                texts, annotations = zip(*batch)
                nlp.update(texts, annotations, sgd=optimizer, drop=0.2, losses=losses)


def _get_train_test_dataset():
    graphics_texts = [
        "The GPU renders 3D graphics with high frame rates.",
        "OpenGL provides excellent graphics rendering capabilities.",
        "Computer graphics require powerful hardware acceleration.",
        "The shader program processes vertex and fragment data.",
        "Rasterization converts vector graphics to pixels.",
        "Anti-aliasing smooths jagged edges in rendered images.",
        "The graphics pipeline transforms 3D models to 2D screens.",
        "Texture mapping adds detail to polygonal surfaces.",
        "Ray tracing simulates realistic lighting and shadows.",
        "The display adapter outputs high resolution graphics.",
    ] * 5

    baseball_texts = [
        "The pitcher threw a fastball at 95 miles per hour.",
        "Home runs are exciting moments in baseball games.",
        "The shortstop made an incredible diving catch.",
        "Baseball season runs from spring through fall.",
        "The batting average measures hitting performance.",
        "Strikeouts are important for pitching statistics.",
        "The World Series determines the champion team.",
        "Base stealing requires speed and good timing.",
        "The umpire called the runner out at home plate.",
        "Relief pitchers enter the game in later innings.",
    ] * 5

    X = graphics_texts + baseball_texts
    y = [0] * len(graphics_texts) + [1] * len(baseball_texts)
    combined = list(zip(X, y))
    random.shuffle(combined)
    X, y = zip(*combined) if combined else ([], [])
    X = list(X)
    y = list(y)

    cats = [{"comp.graphics": not bool(el), "rec.sport.baseball": bool(el)} for el in y]

    split = int(len(X) * 0.8)
    return X[:split], cats[:split], X[split:], cats[split:]


def _predict(spacy_model, test_x):
    return pd.DataFrame({
        "predictions": test_x.iloc[:, 0].apply(lambda text: spacy_model(text).cats)
    })


def test_virtualenv_subfield_points_to_correct_path(spacy_model_with_data, model_path):
    mlflow.spacy.save_model(spacy_model_with_data.model, path=model_path)
    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    python_env_path = Path(model_path, pyfunc_conf[pyfunc.ENV]["virtualenv"])
    assert python_env_path.exists()
    assert python_env_path.is_file()


def test_model_save_load_with_metadata(spacy_model_with_data, model_path):
    mlflow.spacy.save_model(
        spacy_model_with_data.model, path=model_path, metadata={"metadata_key": "metadata_value"}
    )

    reloaded_model = mlflow.pyfunc.load_model(model_uri=model_path)
    assert reloaded_model.metadata.metadata["metadata_key"] == "metadata_value"


def test_model_log_with_metadata(spacy_model_with_data):
    artifact_path = "model"

    with mlflow.start_run():
        model_info = mlflow.spacy.log_model(
            spacy_model_with_data.model,
            name=artifact_path,
            metadata={"metadata_key": "metadata_value"},
        )

    reloaded_model = mlflow.pyfunc.load_model(model_uri=model_info.model_uri)
    assert reloaded_model.metadata.metadata["metadata_key"] == "metadata_value"


@spacy.Language.component("mlflow_test_component")
def _mlflow_test_component(doc):
    return doc


@spacy.registry.callbacks("mlflow_test_callback.v1")
def _mlflow_test_callback():
    return lambda nlp: nlp


@spacy.registry.callbacks("mlflow_test_wrapped_callback.v1")
@functools.wraps(create_copy_from_base_model)
def _mlflow_test_wrapped_callback(tokenizer=None, vocab=None):
    return lambda nlp: nlp


@spacy.registry.callbacks("mlflow_test_notebook_callback.v1")
@functools.wraps(create_copy_from_base_model)
def _mlflow_test_notebook_callback(tokenizer=None, vocab=None):
    return lambda nlp: nlp


# Functions defined in a notebook or with `exec` have a synthetic file name.
_mlflow_test_notebook_callback.__code__ = _mlflow_test_notebook_callback.__code__.replace(
    co_filename="<ipython-input-1>"
)
spacy.registry.callbacks(
    "mlflow_test_partial_callback.v1",
    func=functools.update_wrapper(
        functools.partial(_mlflow_test_wrapped_callback), create_copy_from_base_model
    ),
)


_mlflow_test_misc_calls = []


@spacy.registry.misc("mlflow_test_misc.v1")
def _mlflow_test_misc():
    _mlflow_test_misc_calls.append(1)


_mlflow_test_language_inits = []


@spacy.registry.languages("mlflow_test_lang")
class _MlflowTestLanguage(spacy.language.Language):
    lang = "mlflow_test_lang"

    def __init__(self, *args, **kwargs):
        _mlflow_test_language_inits.append(1)
        super().__init__(*args, **kwargs)


def test_load_model_with_spacy_components_when_model_code_execution_disallowed(
    spacy_model_with_data, model_path, monkeypatch
):
    mlflow.spacy.save_model(spacy_model_with_data.model, model_path)
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    loaded_model = mlflow.spacy.load_model(model_path)
    assert loaded_model.pipe_names == spacy_model_with_data.model.pipe_names


def test_load_model_with_spacy_tokenizer_for_language_with_optional_default_tokenizer(
    model_path, monkeypatch
):
    # The default Korean tokenizer needs MeCab, which the configured tokenizer doesn't use.
    nlp = spacy.blank("ko", config={"nlp": {"tokenizer": {"@tokenizers": "spacy.Tokenizer.v1"}}})
    mlflow.spacy.save_model(nlp, model_path)
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with mock.patch(
        "spacy.lang.ko.try_mecab_import", side_effect=ImportError("MeCab not installed")
    ) as mock_try_mecab_import:
        assert mlflow.spacy.load_model(model_path).lang == "ko"
    mock_try_mecab_import.assert_not_called()


def _pipeline_with_custom_component():
    nlp = spacy.blank("en")
    nlp.add_pipe("mlflow_test_component")
    return nlp


def _pipeline_with_custom_callback():
    return spacy.blank(
        "en", config={"nlp": {"after_creation": {"@callbacks": "mlflow_test_callback.v1"}}}
    )


def _pipeline_with_wrapped_callback():
    return spacy.blank(
        "en", config={"nlp": {"after_creation": {"@callbacks": "mlflow_test_wrapped_callback.v1"}}}
    )


def _pipeline_with_notebook_callback():
    return spacy.blank(
        "en", config={"nlp": {"after_creation": {"@callbacks": "mlflow_test_notebook_callback.v1"}}}
    )


def _pipeline_with_partial_callback():
    return spacy.blank(
        "en", config={"nlp": {"after_creation": {"@callbacks": "mlflow_test_partial_callback.v1"}}}
    )


@pytest.mark.parametrize(
    ("make_nlp", "untrusted"),
    [
        (_pipeline_with_custom_component, "component 'mlflow_test_component'"),
        (_pipeline_with_custom_callback, "'mlflow_test_callback.v1'"),
        (_pipeline_with_wrapped_callback, "'mlflow_test_wrapped_callback.v1'"),
        (_pipeline_with_notebook_callback, "'mlflow_test_notebook_callback.v1'"),
        (_pipeline_with_partial_callback, "'mlflow_test_partial_callback.v1'"),
    ],
)
def test_load_model_refuses_non_spacy_functions_when_model_code_execution_disallowed(
    make_nlp, untrusted, model_path, monkeypatch
):
    mlflow.spacy.save_model(make_nlp(), model_path)
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="MLFLOW_ALLOW_MODEL_CODE_EXECUTION") as e:
        mlflow.spacy.load_model(model_path)
    assert untrusted in str(e.value)

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
    assert isinstance(mlflow.spacy.load_model(model_path), spacy.language.Language)


def test_load_model_refuses_functions_referenced_from_other_sections(model_path, monkeypatch):
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    mlflow.spacy.save_model(nlp, model_path)
    config_path = Path(model_path, "model.spacy", "config.cfg")
    config = config_path.read_text().replace(
        "punct_chars = null", "punct_chars = ${initialize.mlflow_test}"
    )
    config_path.write_text(config + '\n[initialize.mlflow_test]\n@misc = "mlflow_test_misc.v1"\n')
    _mlflow_test_misc_calls.clear()

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="'mlflow_test_misc.v1'"):
        mlflow.spacy.load_model(model_path)
    assert _mlflow_test_misc_calls == []

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
    assert mlflow.spacy.load_model(model_path).pipe_names == ["sentencizer"]


def test_load_model_refuses_untrusted_language_before_creating_it(model_path, monkeypatch):
    mlflow.spacy.save_model(spacy.blank("mlflow_test_lang"), model_path)
    _mlflow_test_language_inits.clear()

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="language 'mlflow_test_lang'"):
        mlflow.spacy.load_model(model_path)
    assert _mlflow_test_language_inits == []

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "true")
    assert mlflow.spacy.load_model(model_path).lang == "mlflow_test_lang"


@pytest.mark.parametrize(
    ("registry", "layer"),
    [("architectures", "spacy.TorchBiLSTMEncoder.v1"), ("layers", "PyTorchWrapper.v2")],
)
def test_load_model_refuses_layers_that_deserialize_torch_weights(
    registry, layer, model_path, monkeypatch
):
    nlp = spacy.blank("en")
    nlp.add_pipe("tok2vec")
    nlp.initialize()
    mlflow.spacy.save_model(nlp, model_path)
    config_path = Path(model_path, "model.spacy", "config.cfg")
    config = config_path.read_text().replace(
        '@architectures = "spacy.HashEmbedCNN.v2"', f'@{registry} = "{layer}"'
    )
    config_path.write_text(config)

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with (
        mock.patch("spacy.load") as mock_load,
        pytest.raises(MlflowException, match="deserialize PyTorch") as e,
    ):
        mlflow.spacy.load_model(model_path)
    assert repr(layer) in str(e.value)
    mock_load.assert_not_called()


def test_load_model_refuses_callback_that_loads_another_pipeline(tmp_path, model_path, monkeypatch):
    base_path = tmp_path / "base"
    base_nlp = spacy.blank("en")
    base_nlp.add_pipe("mlflow_test_component")
    base_nlp.to_disk(base_path)
    mlflow.spacy.save_model(spacy.blank("en"), model_path)
    config_path = Path(model_path, "model.spacy", "config.cfg")
    config = config_path.read_text().replace("after_creation = null\n", "")
    config_path.write_text(
        config
        + '\n[nlp.after_creation]\n@callbacks = "spacy.copy_from_base_model.v1"\n'
        + f'tokenizer = "{base_path}"\n'
    )

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with (
        mock.patch("spacy.util.load_model") as mock_load_model,
        pytest.raises(MlflowException, match="load other pipelines") as e,
    ):
        mlflow.spacy.load_model(model_path)
    assert "'spacy.copy_from_base_model.v1', which loads another pipeline" in str(e.value)
    mock_load_model.assert_not_called()


@pytest.mark.parametrize("pkuseg_in", ["config", "model_files"])
def test_load_model_refuses_chinese_tokenizer_with_pkuseg_model(pkuseg_in, model_path, monkeypatch):
    mlflow.spacy.save_model(spacy.blank("zh"), model_path)
    pipeline_path = Path(model_path, "model.spacy")
    if pkuseg_in == "config":
        config_path = pipeline_path / "config.cfg"
        config = config_path.read_text()
        assert 'segmenter = "char"' in config
        config_path.write_text(config.replace('segmenter = "char"', 'segmenter = "pkuseg"'))
    else:
        pkuseg_model_path = pipeline_path / "tokenizer" / "pkuseg_model"
        pkuseg_model_path.mkdir(parents=True)
        pkuseg_model_path.joinpath("features.pkl").write_bytes(b"")

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with (
        mock.patch("spacy.load") as mock_load,
        pytest.raises(MlflowException, match="pkuseg tokenizer models") as e,
    ):
        mlflow.spacy.load_model(model_path)
    assert "'spacy.zh.ChineseTokenizer' with a pkuseg model" in str(e.value)
    mock_load.assert_not_called()
