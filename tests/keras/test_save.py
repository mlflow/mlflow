import keras
import numpy as np
import pytest

import mlflow
from mlflow.keras.utils import get_model_signature
from mlflow.models import Model, ModelSignature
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


def test_save_model_with_input_example(tmp_path):
    model = _get_keras_model()
    path = str(tmp_path / "model")
    input_example = np.ones((1, 28, 28, 3), dtype=np.float32)

    mlflow.keras.save_model(model, path, input_example=input_example, pip_requirements=[])

    np.testing.assert_array_equal(Model.load(path).load_input_example(path), input_example)


@pytest.mark.parametrize("output_type", ["single", "list", "tuple", "dict"])
@pytest.mark.parametrize("with_signature", [False, True])
def test_pyfunc_predict_preserves_outputs(tmp_path, output_type, with_signature):
    inputs = keras.Input((2,))
    outputs = [
        keras.layers.Dense(width, kernel_initializer="ones", bias_initializer="zeros")(inputs)
        for width in (1, 2)
    ]
    if output_type == "single":
        outputs = outputs[0]
    elif output_type == "tuple":
        outputs = tuple(outputs)
    elif output_type == "dict":
        outputs = dict(zip(["first", "second"], outputs))
    model = keras.Model(inputs, outputs)
    data = np.ones((3, 2), dtype=np.float32)
    signature = (
        ModelSignature(inputs=Schema([TensorSpec(np.dtype("float32"), (-1, 2))]))
        if with_signature
        else None
    )
    path = str(tmp_path / "model")
    mlflow.keras.save_model(model, path, signature=signature, pip_requirements=[])
    expected = mlflow.keras.load_model(path).predict(data)

    actual = mlflow.pyfunc.load_model(path).predict(data)

    assert type(actual) is type(expected)
    if output_type == "dict":
        assert actual.keys() == expected.keys()
        actual, expected = list(actual.values()), list(expected.values())
    elif output_type == "single":
        actual, expected = [actual], [expected]
    assert len(actual) == len(expected)
    for actual_output, expected_output in zip(actual, expected):
        assert isinstance(actual_output, np.ndarray)
        assert actual_output.shape == expected_output.shape
        np.testing.assert_allclose(actual_output, expected_output)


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
