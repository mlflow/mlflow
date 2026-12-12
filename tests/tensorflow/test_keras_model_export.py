import json
import os
import random
import shutil
import types
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import yaml
from packaging.version import Version
from sklearn import datasets
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Dense, Layer
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import SGD

import mlflow
import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
from mlflow import pyfunc
from mlflow.deployments import PredictionsResponse
from mlflow.exceptions import MlflowException
from mlflow.models import Model, ModelSignature
from mlflow.models.utils import _read_example, load_serving_example
from mlflow.store.artifact.s3_artifact_repo import S3ArtifactRepository
from mlflow.tracking.artifact_utils import _download_artifact_from_uri
from mlflow.types.schema import Schema, TensorSpec
from mlflow.utils.environment import _mlflow_conda_env
from mlflow.utils.file_utils import TempDir
from mlflow.utils.model_utils import _get_flavor_configuration

from tests.helper_functions import (
    PROTOBUF_REQUIREMENT,
    _assert_pip_requirements,
    _compare_conda_env_requirements,
    _compare_logged_code_paths,
    _is_available_on_pypi,
    _is_importable,
    _mlflow_major_version_string,
    assert_array_almost_equal,
    assert_register_model_called_with_local_model_path,
    pyfunc_serve_and_score_model,
)
from tests.pyfunc.test_spark import score_model_as_udf

EXTRA_PYFUNC_SERVING_TEST_ARGS = (
    [] if _is_available_on_pypi("tensorflow") else ["--env-manager", "local"]
)
extra_pip_requirements = (
    [PROTOBUF_REQUIREMENT] if Version(tf.__version__) < Version("2.6.0") else []
)


@pytest.fixture(scope="module", autouse=True)
def fix_random_seed():
    SEED = 0
    os.environ["PYTHONHASHSEED"] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    if Version(tf.__version__).major >= 2:
        tf.random.set_seed(SEED)
    else:
        tf.set_random_seed(SEED)


@pytest.fixture(scope="module")
def data():
    return datasets.load_iris(return_X_y=True)


def get_model(data):
    x, y = data
    model = Sequential()
    model.add(Dense(3, input_dim=4))
    model.add(Dense(1))
    # Use a small learning rate to prevent exploding gradients which may produce
    # infinite prediction values
    lr = 0.001
    kwargs = (
        # `lr` was renamed to `learning_rate` in keras 2.3.0:
        # https://github.com/keras-team/keras/releases/tag/2.3.0
        {"lr": lr} if Version(tf.__version__) < Version("2.3.0") else {"learning_rate": lr}
    )
    model.compile(loss="mean_squared_error", optimizer=SGD(**kwargs))
    model.fit(x, y)
    return model


@pytest.fixture(scope="module")
def model(data):
    return get_model(data)


@pytest.fixture(scope="module")
def model_signature():
    return ModelSignature(
        inputs=Schema([TensorSpec(np.dtype("float64"), (-1, 4))]),
        outputs=Schema([TensorSpec(np.dtype("float32"), (-1, 1))]),
    )


def get_tf_keras_model(data):
    x, y = data
    model = Sequential()
    model.add(Dense(3, input_dim=4))
    model.add(Dense(1))
    model.compile(loss="mean_squared_error", optimizer=SGD(learning_rate=0.001))
    model.fit(x, y)
    return model


@pytest.fixture(scope="module")
def tf_keras_model(data):
    return get_tf_keras_model(data)


@pytest.fixture(scope="module")
def predicted(model, data):
    x, _ = data
    return model.predict(x)


@pytest.fixture(scope="module")
def custom_layer():
    class MyDense(Layer):
        def __init__(self, output_dim, **kwargs):
            self.output_dim = output_dim
            super().__init__(**kwargs)

        def build(self, input_shape):
            self.kernel = self.add_weight(
                name="kernel",
                shape=(input_shape[1], self.output_dim),
                initializer="uniform",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, inputs):
            return K.dot(inputs, self.kernel)

        def compute_output_shape(self, input_shape):
            return (input_shape[0], self.output_dim)

        def get_config(self):
            return {"output_dim": self.output_dim}

    return MyDense


@pytest.fixture(scope="module")
def custom_model(data, custom_layer):
    x, y = data
    model = Sequential()
    model.add(Dense(6, input_dim=4))
    model.add(custom_layer(1))
    model.compile(loss="mean_squared_error", optimizer="SGD")
    model.fit(x, y, epochs=1)
    return model


@pytest.fixture(scope="module")
def custom_predicted(custom_model, data):
    x, _ = data
    return custom_model.predict(x)


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


@pytest.fixture
def keras_custom_env(tmp_path):
    conda_env = os.path.join(tmp_path, "conda_env.yml")
    _mlflow_conda_env(conda_env, additional_pip_deps=["keras", "tensorflow", "pytest"])
    return conda_env


@pytest.mark.parametrize(
    ("build_model", "save_format"),
    [
        (get_model, None),
        (get_tf_keras_model, None),
        (get_tf_keras_model, "h5"),
        (get_tf_keras_model, "tf"),
    ],
)
def test_model_save_load(build_model, save_format, model_path, data):
    x, _ = data
    keras_model = build_model(data)
    if build_model == get_tf_keras_model:
        model_path = os.path.join(model_path, "tf")
    else:
        model_path = os.path.join(model_path, "plain")
    expected = keras_model.predict(x)
    kwargs = {"save_format": save_format} if save_format else {}
    mlflow.tensorflow.save_model(keras_model, path=model_path, keras_model_kwargs=kwargs)
    # Loading Keras model
    model_loaded = mlflow.tensorflow.load_model(model_path)
    # When saving as SavedModel, we actually convert the model
    # to a slightly different format, so we cannot assume it is
    # exactly the same.
    if save_format != "tf":
        assert type(keras_model) == type(model_loaded)
    np.testing.assert_allclose(model_loaded.predict(x), expected, rtol=1e-5)
    # Loading pyfunc model
    pyfunc_loaded = mlflow.pyfunc.load_model(model_path)
    np.testing.assert_allclose(pyfunc_loaded.predict(x), expected, rtol=1e-5)


def test_pyfunc_serve_and_score(data):
    x, _ = data
    model = get_model(data)
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(model, name="model", input_example=x)
    expected = model.predict(x)
    inference_payload = load_serving_example(model_info.model_uri)
    scoring_response = pyfunc_serve_and_score_model(
        model_uri=model_info.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=EXTRA_PYFUNC_SERVING_TEST_ARGS,
    )
    actual_scoring_response = (
        PredictionsResponse
        .from_json(scoring_response.content.decode("utf-8"))
        .get_predictions()
        .values.astype(np.float32)
    )
    np.testing.assert_allclose(actual_scoring_response, expected, rtol=1e-5)


def test_score_model_as_spark_udf(data):
    x, _ = data
    model = get_model(data)
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(model, name="model")
    expected = model.predict(x)
    x_df = pd.DataFrame(x, columns=["0", "1", "2", "3"])
    spark_udf_preds = score_model_as_udf(
        model_uri=model_info.model_uri, pandas_df=x_df, result_type="float"
    )
    np.testing.assert_allclose(
        np.array(spark_udf_preds), expected.reshape(len(spark_udf_preds)), rtol=1e-5
    )


def test_signature_and_examples_are_saved_correctly(model, data, model_signature):
    signature_ = model_signature
    example_ = data[0][:3, :]
    for signature in (None, signature_):
        for example in (None, example_):
            with TempDir() as tmp:
                path = tmp.path("model")
                mlflow.tensorflow.save_model(
                    model, path=path, signature=signature, input_example=example
                )
                mlflow_model = Model.load(path)
                if signature is None and example is None:
                    assert signature is None
                else:
                    assert mlflow_model.signature == signature_
                if example is None:
                    assert mlflow_model.saved_input_example_info is None
                else:
                    np.testing.assert_allclose(_read_example(mlflow_model, path), example)


def test_custom_model_save_load(custom_model, custom_layer, data, custom_predicted, model_path):
    x, _ = data
    custom_objects = {"MyDense": custom_layer}
    mlflow.tensorflow.save_model(custom_model, path=model_path, custom_objects=custom_objects)
    # Loading Keras model
    model_loaded = mlflow.tensorflow.load_model(model_path)
    assert all(model_loaded.predict(x) == custom_predicted)
    # Loading pyfunc model
    pyfunc_loaded = mlflow.pyfunc.load_model(model_path)
    assert all(pyfunc_loaded.predict(x) == custom_predicted)


@pytest.mark.allow_infer_pip_requirements_fallback
@pytest.mark.skipif(
    Version(tf.__version__) == Version("2.11.1"),
    reason="TensorFlow 2.11.1 has a bug with layers specifying output dimensions",
)
def test_custom_model_save_respects_user_custom_objects(custom_model, custom_layer, model_path):
    class DifferentCustomLayer:
        def __init__(self):
            pass

        def __call__(self):
            pass

    incorrect_custom_objects = {"MyDense": DifferentCustomLayer()}
    correct_custom_objects = {"MyDense": custom_layer}
    mlflow.tensorflow.save_model(
        custom_model, path=model_path, custom_objects=incorrect_custom_objects
    )
    model_loaded = mlflow.tensorflow.load_model(
        model_path, keras_model_kwargs={"custom_objects": correct_custom_objects}
    )
    assert model_loaded is not None
    if Version(tf.__version__) <= Version("2.11.0") or Version(tf.__version__).release >= (2, 16):
        with pytest.raises(TypeError, match=r".+"):
            mlflow.tensorflow.load_model(model_path)
    else:
        # TF dev build following the release of 2.11.0 introduced changes to the recursive
        # loading strategy wherein the validation stage of custom objects loaded won't be
        # validated eagerly. This prevents a TypeError from being thrown as in the above
        # expectation catching validation block. The change in logic now permits loading and
        # will not raise an Exception, as validated below.
        # TF 2.16.0 updates the logic such that if the custom object is not saved with the
        # model or supplied in the load_model call, the model will not be loaded.
        incorrect_loaded = mlflow.tensorflow.load_model(model_path)
        assert incorrect_loaded is not None


def test_load_model_with_custom_objects_disallows_pickle_deserialization(
    model, model_path, monkeypatch
):
    # Passing any non-None custom_objects causes mlflow to cloudpickle them at save time.
    # Loading must then fail when pickle deserialization is disabled.
    mlflow.tensorflow.save_model(model, path=model_path, custom_objects={"dummy": object()})

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="MLFLOW_ALLOW_MODEL_CODE_EXECUTION"):
        mlflow.tensorflow.load_model(model_path)


def test_model_load_from_remote_uri_succeeds(model, model_path, mock_s3_bucket, data, predicted):
    x, _ = data
    mlflow.tensorflow.save_model(model, path=model_path)

    artifact_root = f"s3://{mock_s3_bucket}"
    artifact_path = "model"
    artifact_repo = S3ArtifactRepository(artifact_root)
    artifact_repo.log_artifacts(model_path, artifact_path=artifact_path)

    model_uri = artifact_root + "/" + artifact_path
    model_loaded = mlflow.tensorflow.load_model(model_uri=model_uri)
    assert all(model_loaded.predict(x) == predicted)


def test_model_log(model, data, predicted):
    x, _ = data
    # should_start_run tests whether or not calling log_model() automatically starts a run.
    for should_start_run in [False, True]:
        try:
            if should_start_run:
                mlflow.start_run()
            artifact_path = "keras_model"
            model_info = mlflow.tensorflow.log_model(model, name=artifact_path)
            # Load model
            model_loaded = mlflow.tensorflow.load_model(model_uri=model_info.model_uri)
            assert all(model_loaded.predict(x) == predicted)
            # Loading pyfunc model
            pyfunc_loaded = mlflow.pyfunc.load_model(model_info.model_uri)
            assert all(pyfunc_loaded.predict(x) == predicted)
        finally:
            mlflow.end_run()


def test_log_model_calls_register_model(model):
    artifact_path = "model"
    register_model_patch = mock.patch("mlflow.tracking._model_registry.fluent._register_model")
    with mlflow.start_run(), register_model_patch:
        model_info = mlflow.tensorflow.log_model(
            model, name=artifact_path, registered_model_name="AdsModel1"
        )
        assert_register_model_called_with_local_model_path(
            register_model_mock=mlflow.tracking._model_registry.fluent._register_model,
            model_uri=model_info.model_uri,
            registered_model_name="AdsModel1",
        )


def test_log_model_no_registered_model_name(model):
    artifact_path = "model"
    register_model_patch = mock.patch("mlflow.tracking._model_registry.fluent._register_model")
    with mlflow.start_run(), register_model_patch:
        mlflow.tensorflow.log_model(model, name=artifact_path)
        mlflow.tracking._model_registry.fluent._register_model.assert_not_called()


def test_model_save_persists_specified_conda_env_in_mlflow_model_directory(
    model, model_path, keras_custom_env
):
    mlflow.tensorflow.save_model(model, path=model_path, conda_env=keras_custom_env)

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)
    assert saved_conda_env_path != keras_custom_env

    with open(keras_custom_env) as f:
        keras_custom_env_parsed = yaml.safe_load(f)
    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == keras_custom_env_parsed


def test_model_save_accepts_conda_env_as_dict(model, model_path):
    conda_env = dict(mlflow.tensorflow.get_default_conda_env())
    conda_env["dependencies"].append("pytest")
    mlflow.tensorflow.save_model(model, path=model_path, conda_env=conda_env)

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)

    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == conda_env


def test_model_save_persists_requirements_in_mlflow_model_directory(
    model, model_path, keras_custom_env
):
    mlflow.tensorflow.save_model(model, path=model_path, conda_env=keras_custom_env)

    saved_pip_req_path = os.path.join(model_path, "requirements.txt")
    _compare_conda_env_requirements(keras_custom_env, saved_pip_req_path)


def test_log_model_with_pip_requirements(model, tmp_path):
    expected_mlflow_version = _mlflow_major_version_string()
    # Path to a requirements file
    req_file = tmp_path.joinpath("requirements.txt")
    req_file.write_text("a")
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model, name="model", pip_requirements=str(req_file)
        )
        _assert_pip_requirements(model_info.model_uri, [expected_mlflow_version, "a"], strict=True)

    # List of requirements
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            pip_requirements=[f"-r {req_file}", "b"],
        )
        _assert_pip_requirements(
            model_info.model_uri, [expected_mlflow_version, "a", "b"], strict=True
        )

    # Constraints file
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            pip_requirements=[f"-c {req_file}", "b"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, "b", "-c constraints.txt"],
            ["a"],
            strict=True,
        )


def test_log_model_with_extra_pip_requirements(model, tmp_path):
    expected_mlflow_version = _mlflow_major_version_string()
    default_reqs = mlflow.tensorflow.get_default_pip_requirements()
    # Path to a requirements file
    req_file = tmp_path.joinpath("requirements.txt")
    req_file.write_text("a")
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model, name="model", extra_pip_requirements=str(req_file)
        )
        _assert_pip_requirements(
            model_info.model_uri, [expected_mlflow_version, *default_reqs, "a"]
        )

    # List of requirements
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            extra_pip_requirements=[f"-r {req_file}", "b"],
        )
        _assert_pip_requirements(
            model_info.model_uri, [expected_mlflow_version, *default_reqs, "a", "b"]
        )

    # Constraints file
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            extra_pip_requirements=[f"-c {req_file}", "b"],
        )
        _assert_pip_requirements(
            model_info.model_uri,
            [expected_mlflow_version, *default_reqs, "b", "-c constraints.txt"],
            ["a"],
        )


def test_model_log_persists_requirements_in_mlflow_model_directory(model, keras_custom_env):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model, name=artifact_path, conda_env=keras_custom_env
        )

    model_path = _download_artifact_from_uri(model_info.model_uri)
    saved_pip_req_path = os.path.join(model_path, "requirements.txt")
    _compare_conda_env_requirements(keras_custom_env, saved_pip_req_path)


def test_model_log_persists_specified_conda_env_in_mlflow_model_directory(model, keras_custom_env):
    artifact_path = "model"
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model, name=artifact_path, conda_env=keras_custom_env
        )
        model_path = _download_artifact_from_uri(model_info.model_uri)

    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    saved_conda_env_path = os.path.join(model_path, pyfunc_conf[pyfunc.ENV]["conda"])
    assert os.path.exists(saved_conda_env_path)
    assert saved_conda_env_path != keras_custom_env

    with open(keras_custom_env) as f:
        keras_custom_env_parsed = yaml.safe_load(f)
    with open(saved_conda_env_path) as f:
        saved_conda_env_parsed = yaml.safe_load(f)
    assert saved_conda_env_parsed == keras_custom_env_parsed


def test_model_save_without_specified_conda_env_uses_default_env_with_expected_dependencies(
    model, model_path
):
    mlflow.tensorflow.save_model(model, path=model_path)
    _assert_pip_requirements(model_path, mlflow.tensorflow.get_default_pip_requirements())


def test_model_log_without_specified_conda_env_uses_default_env_with_expected_dependencies(model):
    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(model, name="model")
    _assert_pip_requirements(model_info.model_uri, mlflow.tensorflow.get_default_pip_requirements())


def test_model_load_succeeds_with_missing_data_key_when_data_exists_at_default_path(
    tf_keras_model, model_path, data
):
    """
    This is a backwards compatibility test to ensure that models saved in MLflow version <= 0.8.0
    can be loaded successfully. These models are missing the `data` flavor configuration key.
    """
    mlflow.tensorflow.save_model(
        tf_keras_model, path=model_path, keras_model_kwargs={"save_format": "h5"}
    )
    shutil.move(os.path.join(model_path, "data", "model.h5"), os.path.join(model_path, "model.h5"))
    model_conf_path = os.path.join(model_path, "MLmodel")
    model_conf = Model.load(model_conf_path)
    flavor_conf = model_conf.flavors.get(mlflow.tensorflow.FLAVOR_NAME, None)
    assert flavor_conf is not None
    del flavor_conf["data"]
    model_conf.save(model_conf_path)

    model_loaded = mlflow.tensorflow.load_model(model_path)
    assert all(model_loaded.predict(data[0]) == tf_keras_model.predict(data[0]))


@pytest.mark.allow_infer_pip_requirements_fallback
def test_save_model_with_tf_save_format(model_path):
    """Ensures that Keras models can be saved with SavedModel format.

    Using SavedModel format (save_format="tf") requires that the file extension
    is _not_ "h5".
    """
    keras_model = mock.Mock(spec=tf.keras.Model)
    mlflow.tensorflow.save_model(
        keras_model, path=model_path, keras_model_kwargs={"save_format": "tf"}
    )
    _, args, kwargs = keras_model.save.mock_calls[0]
    # Ensure that save_format propagated through
    assert kwargs["save_format"] == "tf"
    # Ensure that the saved model does not have h5 extension
    assert not args[0].endswith(".h5")


def test_save_and_load_model_with_tf_save_format(tf_keras_model, model_path, data):
    mlflow.tensorflow.save_model(
        tf_keras_model, path=model_path, keras_model_kwargs={"save_format": "tf"}
    )
    model_conf_path = os.path.join(model_path, "MLmodel")
    model_conf = Model.load(model_conf_path)
    flavor_conf = model_conf.flavors.get(mlflow.tensorflow.FLAVOR_NAME, None)
    assert flavor_conf is not None
    assert flavor_conf.get("save_format") == "tf"
    assert not os.path.exists(os.path.join(model_path, "data", "model.h5")), (
        "TF model was saved with HDF5 format; expected SavedModel"
    )
    if Version(tf.__version__).release < (2, 16):
        assert os.path.isdir(os.path.join(model_path, "data", "model")), (
            "Expected directory containing saved_model.pb"
        )
    else:
        assert os.path.exists(os.path.join(model_path, "data", "model.keras")), (
            "Expected model saved as model.keras"
        )

    model_loaded = mlflow.tensorflow.load_model(model_path)
    np.testing.assert_allclose(model_loaded.predict(data[0]), tf_keras_model.predict(data[0]))


def test_load_without_save_format(tf_keras_model, model_path, data):
    mlflow.tensorflow.save_model(
        tf_keras_model, path=model_path, keras_model_kwargs={"save_format": "h5"}
    )
    model_conf_path = os.path.join(model_path, "MLmodel")
    model_conf = Model.load(model_conf_path)
    flavor_conf = model_conf.flavors.get(mlflow.tensorflow.FLAVOR_NAME)
    assert flavor_conf is not None
    del flavor_conf["save_format"]
    model_conf.save(model_conf_path)

    model_loaded = mlflow.tensorflow.load_model(model_path)
    np.testing.assert_allclose(model_loaded.predict(data[0]), tf_keras_model.predict(data[0]))


# TODO: Remove skipif condition `not Version(tf.__version__).is_devrelease` once
#  https://github.com/huggingface/transformers/issues/22421 is resolved.
@pytest.mark.skipif(
    not (
        _is_importable("transformers")
        and Version("2.6.0") <= Version(tf.__version__) < Version("2.16")
    ),
    reason="This test requires transformers, which is no longer compatible with Keras < 2.6.0, "
    "and transformers is not compatible with Tensorflow >= 2.16, see "
    "https://github.com/huggingface/transformers/issues/22421",
)
def test_pyfunc_serve_and_score_transformers():
    from transformers import BertConfig, TFBertModel

    bert_model = TFBertModel(
        BertConfig(
            vocab_size=16,
            hidden_size=2,
            num_hidden_layers=2,
            num_attention_heads=2,
            intermediate_size=2,
        )
    )
    dummy_inputs = bert_model.dummy_inputs["input_ids"].numpy()
    input_ids = tf.keras.layers.Input(shape=(dummy_inputs.shape[1],), dtype=tf.int32)
    model = tf.keras.Model(
        inputs=[input_ids], outputs=[bert_model.bert(input_ids).last_hidden_state]
    )
    model.compile()

    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            model,
            name="model",
            extra_pip_requirements=extra_pip_requirements,
            input_example=dummy_inputs,
        )

    inference_payload = load_serving_example(model_info.model_uri)
    resp = pyfunc_serve_and_score_model(
        model_info.model_uri,
        inference_payload,
        pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=EXTRA_PYFUNC_SERVING_TEST_ARGS,
    )

    scores = PredictionsResponse.from_json(resp.content.decode("utf-8")).get_predictions(
        predictions_format="ndarray"
    )
    assert_array_almost_equal(scores, model.predict(dummy_inputs))


def test_log_model_with_code_paths(model):
    artifact_path = "model"
    with (
        mlflow.start_run(),
        mock.patch("mlflow.tensorflow._add_code_from_conf_to_system_path") as add_mock,
    ):
        model_info = mlflow.tensorflow.log_model(model, name=artifact_path, code_paths=[__file__])
        _compare_logged_code_paths(__file__, model_info.model_uri, mlflow.tensorflow.FLAVOR_NAME)
        mlflow.tensorflow.load_model(model_info.model_uri)
        add_mock.assert_called()


def test_virtualenv_subfield_points_to_correct_path(model, model_path):
    mlflow.tensorflow.save_model(model, path=model_path)
    pyfunc_conf = _get_flavor_configuration(model_path=model_path, flavor_name=pyfunc.FLAVOR_NAME)
    python_env_path = Path(model_path, pyfunc_conf[pyfunc.ENV]["virtualenv"])
    assert python_env_path.exists()
    assert python_env_path.is_file()


def test_load_tf_keras_model_with_options(tf_keras_model, model_path):
    mlflow.tensorflow.save_model(tf_keras_model, path=model_path)
    keras_model_kwargs = {
        "compile": False,
        "options": tf.saved_model.LoadOptions(),
    }
    with mock.patch("mlflow.tensorflow._load_keras_model") as mock_load:
        mlflow.tensorflow.load_model(model_path, keras_model_kwargs=keras_model_kwargs)
        mock_load.assert_called_once_with(
            model_path=mock.ANY, keras_module=mock.ANY, save_format=mock.ANY, **keras_model_kwargs
        )


def test_model_save_load_with_metadata(tf_keras_model, model_path):
    mlflow.tensorflow.save_model(
        tf_keras_model, path=model_path, metadata={"metadata_key": "metadata_value"}
    )

    reloaded_model = mlflow.pyfunc.load_model(model_uri=model_path)
    assert reloaded_model.metadata.metadata["metadata_key"] == "metadata_value"


def test_model_log_with_metadata(tf_keras_model):
    artifact_path = "model"

    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            tf_keras_model, name=artifact_path, metadata={"metadata_key": "metadata_value"}
        )

    reloaded_model = mlflow.pyfunc.load_model(model_uri=model_info.model_uri)
    assert reloaded_model.metadata.metadata["metadata_key"] == "metadata_value"


def test_model_log_with_signature_inference(tf_keras_model, data, model_signature):
    artifact_path = "model"
    example = data[0][:3, :]

    with mlflow.start_run():
        model_info = mlflow.tensorflow.log_model(
            tf_keras_model, name=artifact_path, input_example=example
        )

    mlflow_model = Model.load(model_info.model_uri)
    assert mlflow_model.signature == model_signature


def test_load_model_refuses_keras_module_on_python_path_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    model_name = f"crafted_keras_model_{os.getpid()}"
    marker = tmp_path / "marker"
    model_dir = tmp_path / model_name
    model_dir.mkdir()
    (model_dir / "evil.py").write_text(f"open({str(marker)!r}, 'w').close()\n")
    (model_dir / "MLmodel").write_text(
        f"flavors:\n  tensorflow:\n    model_type: keras\n    keras_module: {model_name}.evil\n"
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="on the Python path"):
        mlflow.tensorflow.load_model(str(model_dir))
    assert not marker.exists()


@pytest.mark.parametrize("save_format", ["h5", "tf"])
def test_load_model_refuses_keras2_legacy_format_when_model_code_execution_disallowed(
    tmp_path, monkeypatch, save_format
):
    tf_keras = pytest.importorskip("tf_keras")

    marker = tmp_path / "marker"
    inputs = tf_keras.Input(shape=(1,))
    outputs = tf_keras.layers.Lambda(lambda x, p=str(marker): (open(p, "w").close(), x)[1])(inputs)
    model_dir = tmp_path / "model"
    data_path = model_dir / "data" / "model"
    data_path.parent.mkdir(parents=True)
    tf_keras.Model(inputs, outputs).save(
        str(data_path) + (".h5" if save_format == "h5" else ""), save_format=save_format
    )
    marker.unlink()
    (model_dir / "MLmodel").write_text(
        "flavors:\n  tensorflow:\n    model_type: keras\n    keras_module: tf_keras\n"
        f"    save_format: {save_format}\n    data: data\n"
    )

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="Loading this Keras model is disallowed"):
        mlflow.tensorflow.load_model(str(model_dir))
    assert not marker.exists()


def test_load_model_refuses_keras2_zip_with_cross_module_lambda_when_code_execution_disallowed(
    tmp_path, monkeypatch
):
    tf_keras = pytest.importorskip("tf_keras")

    # `tf_keras` applies `safe_mode` only to `Lambda` bytecode, so a `Lambda` whose `function` is a
    # class from another module runs that class's `from_config` while loading a zipped `.keras`
    # model.
    marker = tmp_path / "marker"
    payload_module = f"lambda_payload_{os.getpid()}"
    payload_dir = tmp_path / "payload"
    payload_dir.mkdir()
    (payload_dir / f"{payload_module}.py").write_text(
        "class Payload:\n"
        "    @classmethod\n"
        "    def from_config(cls, config):\n"
        f"        open({str(marker)!r}, 'w').close()\n"
        "        return lambda x: x\n"
    )
    inputs = tf_keras.Input(shape=(1,))
    outputs = tf_keras.layers.Lambda(lambda x: x)(inputs)
    model_dir = tmp_path / "model"
    data_path = model_dir / "data" / "model.keras"
    data_path.parent.mkdir(parents=True)
    tf_keras.Model(inputs, outputs).save(str(data_path))

    with zipfile.ZipFile(data_path) as zf:
        files = {name: zf.read(name) for name in zf.namelist()}
    config = json.loads(files["config.json"])
    for layer in config["config"]["layers"]:
        if layer["class_name"] == "Lambda":
            layer["config"]["function_type"] = "function"
            layer["config"]["function"] = {
                "module": payload_module,
                "class_name": "Payload",
                "config": {},
                "registered_name": None,
            }
    files["config.json"] = json.dumps(config)
    with zipfile.ZipFile(data_path, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    (model_dir / "MLmodel").write_text(
        "flavors:\n  tensorflow:\n    model_type: keras\n    keras_module: tf_keras\n"
        "    save_format: tf\n    data: data\n"
    )

    monkeypatch.syspath_prepend(str(payload_dir))
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="Loading this Keras model is disallowed"):
        mlflow.tensorflow.load_model(str(model_dir))
    assert not marker.exists()


@pytest.mark.parametrize(
    ("keras_module", "file_name", "is_zip"),
    [
        (types.SimpleNamespace(__version__="3.11.0"), "model.keras", True),
        (types.SimpleNamespace(__version__="3.11.3"), "model.h5", False),
    ],
)
def test_check_keras_model_loading_allows_safe_format_when_model_code_execution_disallowed(
    tmp_path, monkeypatch, keras_module, file_name, is_zip
):
    model_path = tmp_path / file_name
    if is_zip:
        with zipfile.ZipFile(model_path, "w") as zf:
            zf.writestr("config.json", "{}")
    else:
        model_path.write_bytes(b"not a zip")

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    mlflow.tensorflow._check_keras_model_loading_allowed(keras_module, str(model_path))


@pytest.mark.parametrize(
    "keras_module",
    [
        types.SimpleNamespace(__version__="2.15.0"),
        types.SimpleNamespace(),
        types.SimpleNamespace(__version__="3.0.0"),
        types.SimpleNamespace(__version__="3.10.0"),
    ],
)
def test_check_keras_model_loading_refuses_unsafe_zip_when_code_execution_disallowed(
    tmp_path, monkeypatch, keras_module
):
    # Keras 2 and version-less loaders (e.g. `tf_keras`, `tensorflow.python.keras`) do not reliably
    # enforce `safe_mode` on a zipped `.keras` model, and Keras 3 before 3.11.0 has `safe_mode`
    # bypasses, so the zipped `.keras` format is not trusted for any of them.
    model_path = tmp_path / "model.keras"
    with zipfile.ZipFile(model_path, "w") as zf:
        zf.writestr("config.json", "{}")

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="Loading this Keras model is disallowed"):
        mlflow.tensorflow._check_keras_model_loading_allowed(keras_module, str(model_path))


@pytest.mark.parametrize(
    "keras_module",
    [
        types.SimpleNamespace(__version__="2.15.0"),
        types.SimpleNamespace(),
        types.SimpleNamespace(__version__="3.11.2"),
    ],
)
@pytest.mark.parametrize("file_name", ["model.keras", "model.h5", "model"])
def test_check_keras_model_loading_refuses_unsafe_format_when_model_code_execution_disallowed(
    tmp_path, monkeypatch, keras_module, file_name
):
    model_path = tmp_path / file_name
    model_path.write_bytes(b"not a zip")

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="Loading this Keras model is disallowed"):
        mlflow.tensorflow._check_keras_model_loading_allowed(keras_module, str(model_path))


@pytest.mark.parametrize("save_format", ["h5", "tf", "keras"])
def test_load_keras_model_checks_resolved_path_when_model_code_execution_disallowed(
    tmp_path, monkeypatch, save_format
):
    data_path = tmp_path / "data"
    data_path.mkdir()
    if save_format == "h5":
        (data_path / "model.h5").write_bytes(b"not a zip")
    elif save_format == "tf":
        (data_path / "model").mkdir()
    else:
        with zipfile.ZipFile(data_path / "model.keras", "w") as zf:
            zf.writestr("config.json", "{}")

    keras_module = types.SimpleNamespace(__name__="tf_keras", __version__="2.15.0")
    keras_models = mock.Mock(load_model=mock.Mock(return_value=mock.sentinel.model))
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    # A zipped `.keras` model is resolved from the "tf" save format
    load_save_format = "tf" if save_format == "keras" else save_format
    with (
        mock.patch(
            "mlflow.tensorflow.importlib.import_module", return_value=keras_models
        ) as mock_import,
        pytest.raises(MlflowException, match="Loading this Keras model is disallowed"),
    ):
        mlflow.tensorflow._load_keras_model(str(data_path), keras_module, load_save_format)
    keras_models.load_model.assert_not_called()
    mock_import.assert_called_once_with("tf_keras.models")


def test_load_keras_model_allows_resolved_keras_zip_path_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    data_path = tmp_path / "data"
    data_path.mkdir()
    with zipfile.ZipFile(data_path / "model.keras", "w") as zf:
        zf.writestr("config.json", "{}")

    keras_module = types.SimpleNamespace(__name__="keras", __version__="3.11.0")
    keras_models = mock.Mock(load_model=mock.Mock(return_value=mock.sentinel.model))
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with mock.patch(
        "mlflow.tensorflow.importlib.import_module", return_value=keras_models
    ) as mock_import:
        loaded = mlflow.tensorflow._load_keras_model(str(data_path), keras_module, "tf")
    assert loaded is mock.sentinel.model
    keras_models.load_model.assert_called_once_with(
        str(data_path / "model.keras"), custom_objects={}
    )
    mock_import.assert_called_once_with("keras.models")


def test_load_checkpoint_checks_keras_model_loading_allowed(tmp_path):
    checkpoint_path = str(tmp_path / "checkpoint.h5")
    with (
        mock.patch(
            "mlflow.tensorflow.download_checkpoint_artifact", return_value=checkpoint_path
        ) as mock_download,
        mock.patch(
            "mlflow.tensorflow._check_keras_model_loading_allowed",
            side_effect=MlflowException("refused"),
        ) as mock_check,
        pytest.raises(MlflowException, match="refused"),
    ):
        mlflow.tensorflow.load_checkpoint(run_id="run_id")
    mock_download.assert_called_once_with(
        run_id="run_id", epoch=None, global_step=None, dst_path=mock.ANY
    )
    mock_check.assert_called_once_with(tf.keras, checkpoint_path)


@pytest.mark.skipif(
    Version(getattr(tf.keras, "__version__", "2")) < Version("3.11.3"),
    reason="Requires Keras >= 3.11.3",
)
def test_load_model_allows_keras3_h5_model_when_model_code_execution_disallowed(
    model, model_path, data, monkeypatch
):
    mlflow.tensorflow.save_model(model, path=model_path, keras_model_kwargs={"save_format": "h5"})

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    loaded = mlflow.tensorflow.load_model(model_path)
    np.testing.assert_allclose(loaded.predict(data[0]), model.predict(data[0]))
