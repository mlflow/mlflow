import json
import math
import re

import keras
import numpy as np
import pytest

import mlflow
from mlflow.models import Model
from mlflow.tracking.fluent import flush_async_logging
from mlflow.types import Schema, TensorSpec
from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS
from mlflow.utils.mlflow_tags import MLFLOW_DATASET_CONTEXT


@pytest.fixture(autouse=True)
def clear_autologging_config():
    yield
    AUTOLOGGING_INTEGRATIONS.pop("keras", None)


def _create_keras_model():
    model = keras.Sequential([
        keras.Input([28, 28, 3]),
        keras.layers.Flatten(),
        keras.layers.Dense(2),
    ])

    model.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=keras.optimizers.Adam(0.001),
        metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )
    return model


def test_default_autolog_behavior():
    mlflow.keras.autolog()

    # Prepare data for a 2-class classification.
    data = np.random.uniform(size=(20, 28, 28, 3))
    label = np.random.randint(2, size=20)

    model = _create_keras_model()

    num_epochs = 2
    batch_size = 4
    with mlflow.start_run() as run:
        model.fit(
            data,
            label,
            validation_data=(data, label),
            batch_size=batch_size,
            epochs=num_epochs,
        )
    flush_async_logging()
    client = mlflow.MlflowClient()
    mlflow_run = client.get_run(run.info.run_id)
    run_metrics = mlflow_run.data.metrics
    model_info = mlflow_run.data.params

    # Assert training configs are logged correctly.
    assert int(model_info["batch_size"]) == batch_size
    # Keras >= 3.15 uniquifies optimizer names, so the 2nd/3rd optimizer created in
    # the same process is logged as "adam_1"/"adam_2" instead of "adam".
    assert re.fullmatch(r"adam(_\d+)?", model_info["optimizer_name"])
    assert math.isclose(float(model_info["optimizer_learning_rate"]), 0.001, rel_tol=1e-6)

    assert "loss" in run_metrics
    assert "sparse_categorical_accuracy" in run_metrics
    assert "validation_loss" in run_metrics

    # Assert metrics are logged in the correct number of times.
    loss_history = client.get_metric_history(run_id=run.info.run_id, key="loss")
    assert len(loss_history) == num_epochs

    validation_loss_history = client.get_metric_history(
        run_id=run.info.run_id,
        key="validation_loss",
    )
    assert len(validation_loss_history) == num_epochs

    # Test the loaded pyfunc model produces the same output for the same input as the model.
    test_input = np.random.uniform(size=[2, 28, 28, 3]).astype(np.float32)
    model_uri = f"runs:/{run.info.run_id}/model"
    loaded_pyfunc_model = mlflow.pyfunc.load_model(model_uri)
    np.testing.assert_allclose(
        keras.ops.convert_to_numpy(model(test_input)),
        loaded_pyfunc_model.predict(test_input),
    )

    # Test the signature is logged.
    input_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3))])
    output_schema = Schema([TensorSpec(np.dtype(np.float32), (-1, 2))])
    mlflow_model = Model.load(model_uri)
    assert mlflow_model.signature.inputs == input_schema
    assert mlflow_model.signature.outputs == output_schema


@pytest.mark.parametrize(
    ("multiple_inputs", "multiple_outputs"), [(True, False), (False, True), (True, True)]
)
def test_autolog_model_signature_multiple_tensors(multiple_inputs, multiple_outputs):
    features = keras.Input(shape=(3,), name="features")
    inputs = features
    hidden = features
    x = np.ones((6, 3), dtype=np.float32)
    input_specs = [TensorSpec(np.dtype(np.float32), (-1, 3))]
    if multiple_inputs:
        extra = keras.Input(shape=(1,), name="extra")
        inputs = [features, extra]
        hidden = keras.layers.Concatenate()(inputs)
        x = [x, np.ones((6, 1), dtype=np.float32)]
        input_specs = [
            TensorSpec(np.dtype(np.float32), (-1, 3), name="features"),
            TensorSpec(np.dtype(np.float32), (-1, 1), name="extra"),
        ]

    outputs = keras.layers.Dense(1)(hidden)
    y = np.zeros((6, 1), dtype=np.float32)
    output_specs = [TensorSpec(np.dtype(np.float32), (-1, 1))]
    if multiple_outputs:
        outputs = [outputs, keras.layers.Dense(2)(hidden)]
        y = [y, np.zeros((6, 2), dtype=np.float32)]
        output_specs = [
            TensorSpec(np.dtype(np.float32), (-1, 1), name="output_0"),
            TensorSpec(np.dtype(np.float32), (-1, 2), name="output_1"),
        ]

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="sgd", loss="mse")
    mlflow.keras.autolog(log_model_signatures=True, log_datasets=False)
    with mlflow.start_run() as run:
        model.fit(x, y, batch_size=3, epochs=1, verbose=0)
    flush_async_logging()

    model_uri = f"runs:/{run.info.run_id}/model"
    signature = Model.load(model_uri).signature
    assert signature is not None
    assert signature.inputs == Schema(input_specs)
    assert signature.outputs == Schema(output_specs)

    if multiple_inputs and not multiple_outputs:
        loaded_model = mlflow.pyfunc.load_model(model_uri)
        np.testing.assert_allclose(
            keras.ops.convert_to_numpy(model(x)),
            loaded_model.predict({"features": x[0], "extra": x[1]}),
        )


@pytest.mark.parametrize(
    (
        "log_every_epoch",
        "log_every_n_steps",
        "log_models",
        "log_model_signatures",
        "save_exported_model",
    ),
    [
        (False, 1, False, False, False),
        (False, 2, True, True, True),
        (True, None, False, False, False),
    ],
)
def test_custom_autolog_behavior(
    log_every_epoch,
    log_every_n_steps,
    log_models,
    log_model_signatures,
    save_exported_model,
):
    if keras.backend.backend() != "tensorflow" and save_exported_model:
        pytest.skip("Only TensorFlow backend supports saving exported models.")
    mlflow.keras.autolog(
        log_every_epoch=log_every_epoch,
        log_every_n_steps=log_every_n_steps,
        log_models=log_models,
        log_model_signatures=log_model_signatures,
        save_exported_model=save_exported_model,
    )

    # Prepare data for a 2-class classification.
    data = np.random.uniform(size=(20, 28, 28, 3))
    label = np.random.randint(2, size=20)

    model = _create_keras_model()

    num_epochs = 1
    batch_size = 4
    with mlflow.start_run() as run:
        model.fit(
            data,
            label,
            validation_data=(data, label),
            batch_size=batch_size,
            epochs=num_epochs,
        )
    flush_async_logging()
    client = mlflow.MlflowClient()
    mlflow_run = client.get_run(run.info.run_id)
    run_metrics = mlflow_run.data.metrics
    model_info = mlflow_run.data.params

    # Assert training configs are logged correctly.
    assert int(model_info["batch_size"]) == batch_size
    # Keras >= 3.15 uniquifies optimizer names, so the 2nd/3rd optimizer created in
    # the same process is logged as "adam_1"/"adam_2" instead of "adam".
    assert re.fullmatch(r"adam(_\d+)?", model_info["optimizer_name"])
    assert math.isclose(float(model_info["optimizer_learning_rate"]), 0.001, rel_tol=1e-6)

    assert "loss" in run_metrics
    assert "sparse_categorical_accuracy" in run_metrics
    assert "validation_loss" in run_metrics

    # Assert metrics are logged in the correct number of times.
    loss_history = client.get_metric_history(run_id=run.info.run_id, key="loss")
    if log_every_n_steps:
        metric_length = model.optimizer.iterations.numpy() // log_every_n_steps
    else:
        metric_length = num_epochs
    assert len(loss_history) == metric_length

    validation_loss_history = client.get_metric_history(
        run_id=run.info.run_id,
        key="validation_loss",
    )
    assert len(validation_loss_history) == num_epochs

    logged_model = mlflow.last_logged_model()
    if log_models:
        assert logged_model is not None
        assert run_metrics.items() <= {m.key: m.value for m in logged_model.metrics}.items()
    else:
        assert logged_model is None
        assert "mlflow.log-model.history" not in mlflow_run.data.tags


@pytest.mark.parametrize("log_models", [True, False])
@pytest.mark.parametrize("log_datasets", [True, False])
def test_keras_autolog_log_datasets(log_datasets, log_models):
    mlflow.keras.autolog(log_datasets=log_datasets, log_models=log_models)

    # Prepare data for a 2-class classification.
    data = np.random.uniform(size=(20, 28, 28, 3)).astype(np.float32)
    label = np.random.randint(2, size=20)

    model = _create_keras_model()

    model.fit(data, label, epochs=2)
    flush_async_logging()
    client = mlflow.MlflowClient()
    run_inputs = client.get_run(mlflow.last_active_run().info.run_id).inputs
    dataset_inputs = run_inputs.dataset_inputs
    if log_datasets:
        assert len(dataset_inputs) == 1
        feature_schema = Schema([
            TensorSpec(np.dtype(np.float32), (-1, 28, 28, 3)),
        ])
        target_schema = Schema([
            TensorSpec(np.dtype(np.int64), (-1,)),
        ])
        expected = json.dumps({
            "mlflow_tensorspec": {
                "features": feature_schema.to_json(),
                "targets": target_schema.to_json(),
            }
        })
        assert dataset_inputs[0].dataset.schema == expected
    else:
        assert len(dataset_inputs) == 0
    if log_models:
        if log_datasets:
            assert len(run_inputs.model_inputs) == 1
            assert run_inputs.model_inputs[0].model_id == mlflow.last_logged_model().model_id
        else:
            assert mlflow.last_logged_model() is not None
    else:
        assert len(run_inputs.model_inputs) == 0


def test_autolog_logs_positional_validation_data_as_eval_dataset():
    mlflow.keras.autolog(log_models=False)

    data = np.random.uniform(size=(8, 28, 28, 3)).astype(np.float32)
    label = np.random.randint(2, size=8)
    val_data = np.random.uniform(size=(4, 28, 28, 3)).astype(np.float32)
    val_label = np.random.randint(2, size=4)

    # x, y, batch_size, epochs, verbose, callbacks, validation_split, validation_data
    model = _create_keras_model()
    model.fit(data, label, 4, 1, 0, None, 0.0, (val_data, val_label))
    flush_async_logging()

    run = mlflow.get_run(mlflow.last_active_run().info.run_id)
    contexts = {
        tag.value
        for dataset_input in run.inputs.dataset_inputs
        for tag in dataset_input.tags
        if tag.key == MLFLOW_DATASET_CONTEXT
    }
    assert contexts == {"train", "eval"}


def test_autolog_does_not_modify_user_callbacks_across_fit_calls():
    mlflow.keras.autolog(log_models=False, log_datasets=False)

    data = np.random.uniform(size=(8, 28, 28, 3))
    label = np.random.randint(2, size=8)
    history = keras.callbacks.History()
    callbacks = [history]

    run_ids = []
    for _ in range(2):
        _create_keras_model().fit(data, label, epochs=1, callbacks=callbacks)
        run_ids.append(mlflow.last_active_run().info.run_id)
        assert callbacks == [history]

    flush_async_logging()
    assert mlflow.active_run() is None
    runs = mlflow.search_runs(output_format="list")
    assert {r.info.run_id for r in runs} == set(run_ids)
    for run in runs:
        assert run.info.status == "FINISHED"
        assert "loss" in run.data.metrics


def test_autolog_logs_positional_fit_args_and_respects_positional_callbacks():
    mlflow.keras.autolog(log_models=False, log_datasets=False)

    data = np.random.uniform(size=(8, 28, 28, 3))
    label = np.random.randint(2, size=8)
    history = keras.callbacks.History()
    callbacks = [history]

    # x, y, batch_size, epochs, verbose, callbacks
    model = _create_keras_model()
    model.fit(data, label, 4, 3, 0, callbacks)

    assert callbacks == [history]
    assert history.params["epochs"] == 3
    run = mlflow.last_active_run()
    assert run.data.params["epochs"] == "3"
    assert run.data.params["batch_size"] == "4"
    flush_async_logging()
    run = mlflow.get_run(run.info.run_id)
    assert "loss" in run.data.metrics
