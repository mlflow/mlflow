from unittest import mock

import keras
import numpy as np
import pytest

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.keras.utils import get_model_signature
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec


def _get_keras_model():
    return keras.Sequential([
        keras.Input([28, 28, 3]),
        keras.layers.Flatten(),
        keras.layers.Dense(2),
    ])


def test_keras_save_model_export():
    if keras.backend.backend() == "torch":
        pytest.skip("Keras model exporting is not supported in torch backend.")

    model = _get_keras_model()

    model.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=keras.optimizers.Adam(0.002),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )

    model_path = "model"
    input_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3))])
    signature = ModelSignature(inputs=input_schema)
    with mlflow.start_run():
        model_info = mlflow.keras.log_model(
            model,
            name=model_path,
            save_exported_model=True,
            signature=signature,
        )

    loaded_model = mlflow.keras.load_model(model_info.model_uri)

    # Test the loaded model produces the same output for the same input as the model.
    test_input = np.random.uniform(size=[2, 28, 28, 3]).astype(np.float32)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        loaded_model.serve(test_input),
    )

    # Test the loaded pyfunc model produces the same output for the same input as the model.
    loaded_pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
    predict_outputs = loaded_pyfunc_model.predict(test_input)
    assert isinstance(predict_outputs, np.ndarray)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        predict_outputs,
    )


def test_keras_save_model_non_export():
    model = _get_keras_model()

    model.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=keras.optimizers.Adam(0.002),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )

    with mlflow.start_run():
        model_info = mlflow.keras.log_model(model, name="model", save_exported_model=False)

    loaded_model = mlflow.keras.load_model(model_info.model_uri)

    # Test the loaded model produces the same output for the same input as the model.
    test_input = np.random.uniform(size=[2, 28, 28, 3])
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        loaded_model.predict(test_input),
    )

    assert loaded_model.optimizer.name == "adam"
    assert loaded_model.optimizer.learning_rate == model.optimizer.learning_rate

    # Test the loaded pyfunc model produces the same output for the same input as the model.
    loaded_pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        loaded_pyfunc_model.predict(test_input),
    )


def test_save_model_with_signature():
    keras.mixed_precision.set_dtype_policy("mixed_float16")

    model = _get_keras_model()
    signature = get_model_signature(model)
    assert signature.outputs.input_types()[0] == np.dtype("float16")
    model_path = "model"
    with mlflow.start_run():
        model_info = mlflow.keras.log_model(model, name=model_path, signature=signature)

    loaded_pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)

    assert signature == loaded_pyfunc_model.metadata.signature

    # Test the loaded model produces the same output for the same input as the model.
    test_input = np.random.uniform(size=[2, 28, 28, 3]).astype(np.float32)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        loaded_pyfunc_model.predict(test_input),
    )

    # Clean up the global policy.
    keras.mixed_precision.set_dtype_policy("float32")


def test_load_exported_model_refused_when_model_code_execution_disallowed(tmp_path, monkeypatch):
    if keras.backend.backend() == "torch":
        pytest.skip("Keras model exporting is not supported in torch backend.")

    model = _get_keras_model()
    signature = ModelSignature(inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3))]))
    model_path = tmp_path / "model"
    mlflow.keras.save_model(model, model_path, save_exported_model=True, signature=signature)

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with (
        mock.patch("tensorflow.saved_model.load") as mock_load,
        pytest.raises(MlflowException, match="Loading an exported Keras model is disallowed"),
    ):
        mlflow.keras.load_model(str(model_path))
    mock_load.assert_not_called()


def test_save_exported_model_includes_tensorflow_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    if keras.backend.backend() == "torch":
        pytest.skip("Keras model exporting is not supported in torch backend.")

    model = _get_keras_model()
    signature = ModelSignature(inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3))]))
    model_path = tmp_path / "model"
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    mlflow.keras.save_model(model, model_path, save_exported_model=True, signature=signature)

    requirements = (model_path / "requirements.txt").read_text().splitlines()
    assert any(req.startswith("tensorflow==") for req in requirements)


def test_save_exported_model_does_not_add_tensorflow_when_inference_succeeds(tmp_path):
    if keras.backend.backend() == "torch":
        pytest.skip("Keras model exporting is not supported in torch backend.")

    model = _get_keras_model()
    signature = ModelSignature(inputs=Schema([TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3))]))
    model_path = tmp_path / "model"
    with mock.patch(
        "mlflow.keras.save.infer_pip_requirements", return_value=["tensorflow-cpu==2.0.0"]
    ) as mock_infer:
        mlflow.keras.save_model(model, model_path, save_exported_model=True, signature=signature)

    mock_infer.assert_called_once_with(model_path, "keras", fallback=mock.ANY)
    assert any(req.startswith("tensorflow==") for req in mock_infer.call_args.kwargs["fallback"])

    requirements = (model_path / "requirements.txt").read_text().splitlines()
    assert "tensorflow-cpu==2.0.0" in requirements
    assert not any(req.startswith("tensorflow==") for req in requirements)
