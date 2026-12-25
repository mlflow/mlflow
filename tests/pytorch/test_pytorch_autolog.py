import json
import subprocess
import sys
from unittest import mock

import numpy as np
import pytest
import pytorch_lightning as pl
import torch
from packaging.version import Version
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.callbacks.early_stopping import EarlyStopping

import mlflow
import mlflow.pytorch
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.pytorch._lightning_autolog import _get_optimizer_name
from mlflow.types.schema import Schema, TensorSpec
from mlflow.utils.file_utils import TempDir
from mlflow.utils.mlflow_tags import LATEST_CHECKPOINT_ARTIFACT_TAG_KEY

from tests.pytorch.iris import (
    IrisClassification,
    IrisClassificationMultiOptimizer,
    IrisClassificationWithoutValidation,
)
from tests.pytorch.iris_data_module import IrisDataModule, IrisDataModuleWithoutValidation

NUM_EPOCHS = 20


@pytest.fixture
def pytorch_model():
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)
    client = MlflowClient()
    run = client.get_run(client.search_runs(["0"])[0].info.run_id)
    return trainer, run


@pytest.fixture
def pytorch_model_without_validation():
    mlflow.pytorch.autolog()
    model = IrisClassificationWithoutValidation()
    dm = IrisDataModuleWithoutValidation()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)
    client = MlflowClient()
    run = client.get_run(client.search_runs(["0"])[0].info.run_id)
    return trainer, run


@pytest.fixture(params=[(1, 1), (1, 10), (2, 1)])
def pytorch_model_with_steps_logged(request):
    log_every_n_epoch, log_every_n_step = request.param
    mlflow.pytorch.autolog(log_every_n_epoch=log_every_n_epoch, log_every_n_step=log_every_n_step)
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)
    client = MlflowClient()
    run = client.get_run(client.search_runs(["0"])[0].info.run_id)
    return trainer, run, log_every_n_epoch, log_every_n_step


@pytest.fixture(params=[(1, 1), (1, 10), (2, 1)])
def pytorch_multi_optimizer_model(request):
    log_every_n_epoch, log_every_n_step = request.param
    mlflow.pytorch.autolog(log_every_n_epoch=log_every_n_epoch, log_every_n_step=log_every_n_step)
    model = IrisClassificationMultiOptimizer()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)
    client = MlflowClient()
    run = client.get_run(client.search_runs(["0"])[0].info.run_id)
    return trainer, run, log_every_n_epoch, log_every_n_step


@pytest.mark.parametrize("log_models", [True, False])
def test_pytorch_autolog_log_models_configuration(log_models):
    mlflow.pytorch.autolog(log_models=log_models)
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)
    logged_model = mlflow.last_logged_model()
    assert (logged_model is not None) == log_models


@pytest.mark.parametrize("use_ddp", [False, True])
def test_pytorch_autolog_log_model_signature(use_ddp):
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")

    extra_kwargs = {"accelerator": "cpu", "devices": 4, "strategy": "ddp_spawn"} if use_ddp else {}

    trainer = pl.Trainer(max_epochs=2, **extra_kwargs)
    trainer.fit(model, dm)
    logged_model = mlflow.last_logged_model()
    model_signature = mlflow.models.get_model_info(logged_model.model_uri).signature
    assert model_signature.inputs == Schema([TensorSpec(np.dtype("float32"), (-1, 4))])
    assert model_signature.outputs == Schema([TensorSpec(np.dtype("float32"), (-1, 3))])


def test_pytorch_autolog_log_model_signature_infer_fail():
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=2)
    with (
        mock.patch(
            "mlflow.pytorch._lightning_autolog.infer_signature",
            side_effect=RuntimeError("infer-failure-XXYY"),
        ),
        mock.patch("mlflow.pytorch._lightning_autolog._logger.warning") as patched_warning,
    ):
        trainer.fit(model, dm)

        warning_call_msg = patched_warning.call_args_list[0].args[0]
        assert "Inferring model signature failed" in warning_call_msg
        assert "infer-failure-XXYY" in warning_call_msg
    logged_model = mlflow.last_logged_model()
    assert mlflow.models.get_model_info(logged_model.model_uri).signature is None


def test_pytorch_autolog_logs_default_params(pytorch_model):
    _, run = pytorch_model
    data = run.data
    assert "lr" in data.params
    assert "eps" in data.params
    assert "optimizer_name" in data.params
    assert "weight_decay" in data.params
    assert "betas" in data.params


def test_extra_tags_pytorch_autolog():
    mlflow.pytorch.autolog(extra_tags={"test_tag": "pytorch_autolog"})
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    trainer.fit(model, dm)

    run = mlflow.last_active_run()
    assert run.data.tags["test_tag"] == "pytorch_autolog"
    assert run.data.tags[mlflow.utils.mlflow_tags.MLFLOW_AUTOLOGGING] == "pytorch"


def test_pytorch_autolog_logs_expected_data(pytorch_model):
    _, run = pytorch_model
    data = run.data

    # Checking if metrics are logged.
    # When autolog is configured with the default configuration to not log on steps,
    # then all metrics are logged per epoch, including step based metrics.
    client = MlflowClient()
    for metric_key in [
        "loss",
        "train_acc",
        "val_loss",
        "val_acc",
        "loss_forked",
        "loss_forked_step",
        "loss_forked_epoch",
    ]:
        assert metric_key in run.data.metrics
        metric_history = client.get_metric_history(run.info.run_id, metric_key)
        assert len(metric_history) == NUM_EPOCHS

    # Testing optimizer parameters are logged
    assert "optimizer_name" in data.params
    assert data.params["optimizer_name"] == "Adam"

    # Testing model_summary.txt is saved
    client = MlflowClient()
    artifacts = client.list_artifacts(run.info.run_id)
    artifacts = (x.path for x in artifacts)
    assert "model_summary.txt" in artifacts


def test_pytorch_autolog_logs_expected_metrics_without_validation(pytorch_model_without_validation):
    trainer, run = pytorch_model_without_validation
    assert not trainer.enable_validation

    client = MlflowClient()
    for metric_key in ["loss", "train_acc"]:
        assert metric_key in run.data.metrics
        metric_history = client.get_metric_history(run.info.run_id, metric_key)
        assert len(metric_history) == NUM_EPOCHS


def test_pytorch_autolog_logging_forked_metrics_on_step_and_epoch(
    pytorch_model_with_steps_logged,
):
    # When autolog is configured to log on steps as well as epochs,
    # then we only log step based metrics per step and not on epochs.
    trainer, run, log_every_n_epoch, log_every_n_step = pytorch_model_with_steps_logged
    num_logged_steps = trainer.global_step // log_every_n_step
    num_logged_epochs = NUM_EPOCHS // log_every_n_epoch

    client = MlflowClient()
    for metric_key, expected_len in [
        ("train_acc", num_logged_epochs),
        ("loss", num_logged_steps),
        ("loss_forked", num_logged_epochs),
        ("loss_forked_step", num_logged_steps),
        ("loss_forked_epoch", num_logged_epochs),
    ]:
        assert metric_key in run.data.metrics, f"Missing {metric_key} in metrics"
        metric_history = client.get_metric_history(run.info.run_id, metric_key)
        assert len(metric_history) == expected_len, (
            f"Expected {expected_len} values for {metric_key}, got {len(metric_history)}"
        )


def test_pytorch_autolog_log_on_step_with_multiple_optimizers(
    pytorch_multi_optimizer_model,
):
    trainer, run, log_every_n_epoch, log_every_n_step = pytorch_multi_optimizer_model
    num_logged_steps = NUM_EPOCHS * len(trainer.train_dataloader) // log_every_n_step
    num_logged_epochs = NUM_EPOCHS // log_every_n_epoch

    client = MlflowClient()
    for metric_key, expected_len in [
        ("loss", num_logged_epochs),
        ("loss_step", num_logged_steps),
    ]:
        assert metric_key in run.data.metrics, f"Missing {metric_key} in metrics"
        metric_history = client.get_metric_history(run.info.run_id, metric_key)
        assert len(metric_history) == expected_len, (
            f"Expected {expected_len} values for {metric_key}, got {len(metric_history)}"
        )


def test_pytorch_autolog_persists_manually_created_run():
    with mlflow.start_run() as manual_run:
        mlflow.pytorch.autolog()
        model = IrisClassification()
        dm = IrisDataModule()
        dm.setup(stage="fit")
        trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
        trainer.fit(model, dm)
        trainer.test(datamodule=dm)
        assert mlflow.active_run() is not None
        assert mlflow.active_run().info.run_id == manual_run.info.run_id


def test_pytorch_autolog_ends_auto_created_run(pytorch_model):
    assert mlflow.active_run() is None


@pytest.fixture
def pytorch_model_with_callback(patience):
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        min_delta=99999999,  # forces early stopping
        patience=patience,
        verbose=True,
    )

    with TempDir() as tmp:
        checkpoint_callback = ModelCheckpoint(
            dirpath=tmp.path(),
            save_top_k=1,
            verbose=True,
            monitor="val_loss",
            mode="min",
        )

        trainer = pl.Trainer(
            max_epochs=NUM_EPOCHS * 2,
            callbacks=[early_stopping, checkpoint_callback],
        )
        trainer.fit(model, dm)

        client = MlflowClient()
        run = client.get_run(client.search_runs(["0"])[0].info.run_id)

    return trainer, run


@pytest.mark.parametrize("patience", [3])
def test_pytorch_early_stop_artifacts_logged(pytorch_model_with_callback):
    _, run = pytorch_model_with_callback
    client = MlflowClient()
    artifacts = client.list_artifacts(run.info.run_id)
    artifacts = (x.path for x in artifacts)
    assert "restored_model_checkpoint" in artifacts


@pytest.mark.parametrize("patience", [3])
def test_pytorch_autolog_model_can_load_from_artifact(pytorch_model_with_callback):
    _, run = pytorch_model_with_callback
    run_id = run.info.run_id
    model = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    result = model(torch.Tensor([1.5, 2, 2.5, 3.5]).unsqueeze(0))
    assert result is not None


@pytest.mark.parametrize("log_models", [True, False])
@pytest.mark.parametrize("patience", [3])
def test_pytorch_with_early_stopping_autolog_log_models_configuration_with(log_models, patience):
    mlflow.pytorch.autolog(log_models=log_models)
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    early_stopping = EarlyStopping(monitor="val_loss", mode="min", patience=patience, verbose=True)

    with TempDir() as tmp:
        checkpoint_callback = ModelCheckpoint(
            dirpath=tmp.path(),
            save_top_k=1,
            verbose=True,
            monitor="val_loss",
            mode="min",
        )

        trainer = pl.Trainer(
            max_epochs=NUM_EPOCHS * 2,
            callbacks=[early_stopping, checkpoint_callback],
        )
        trainer.fit(model, dm)

        client = MlflowClient()
        run = client.get_run(client.search_runs(["0"])[0].info.run_id)
    run_id = run.info.run_id
    client = MlflowClient()
    artifacts = [f.path for f in client.list_artifacts(run_id)]
    assert ("restored_model_checkpoint" in artifacts) == log_models
    if log_models:
        logged_model = mlflow.last_logged_model()
        assert logged_model is not None
        assert {metric.key: metric.value for metric in logged_model.metrics} == run.data.metrics


@pytest.mark.parametrize("patience", [0, 1, 5])
def test_pytorch_early_stop_params_logged(pytorch_model_with_callback, patience):
    _, run = pytorch_model_with_callback
    data = run.data
    assert "monitor" in data.params
    assert "mode" in data.params
    assert "patience" in data.params
    assert float(data.params["patience"]) == patience
    assert "min_delta" in data.params
    assert "stopped_epoch" in data.params


def test_pytorch_autolog_non_early_stop_callback_does_not_log(pytorch_model):
    trainer, run = pytorch_model
    client = MlflowClient()
    loss_metric_history = client.get_metric_history(run.info.run_id, "loss")
    val_loss_metric_history = client.get_metric_history(run.info.run_id, "val_loss")
    assert trainer.max_epochs == NUM_EPOCHS
    assert len(loss_metric_history) == NUM_EPOCHS
    assert len(val_loss_metric_history) == NUM_EPOCHS


@pytest.fixture
def pytorch_model_tests():
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)
    with mlflow.start_run() as run:
        trainer.fit(model, datamodule=dm)
        trainer.test(datamodule=dm)
    client = MlflowClient()
    run = client.get_run(run.info.run_id)
    return trainer, run


def test_pytorch_test_metrics_logged(pytorch_model_tests):
    _, run = pytorch_model_tests
    data = run.data
    assert "test_loss" in data.metrics
    assert "test_acc" in data.metrics
    # this is logged through SummaryWriter
    assert "plain_loss" not in data.metrics


def test_get_optimizer_name():
    adam = torch.optim.Adam(torch.nn.Linear(1, 1).parameters())
    assert _get_optimizer_name(adam) == "Adam"


def test_get_optimizer_name_with_lightning_optimizer():
    from pytorch_lightning.core.optimizer import LightningOptimizer

    adam = torch.optim.Adam(torch.nn.Linear(1, 1).parameters())
    assert _get_optimizer_name(LightningOptimizer(adam)) == "Adam"


def test_pytorch_autologging_supports_data_parallel_execution():
    mlflow.pytorch.autolog()
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")

    trainer = pl.Trainer(max_epochs=NUM_EPOCHS, accelerator="cpu", devices=4, strategy="ddp_spawn")

    with mlflow.start_run() as run:
        trainer.fit(model, datamodule=dm)
        trainer.test(datamodule=dm)

    client = MlflowClient()
    run = client.get_run(run.info.run_id)

    # Checking if metrics are logged
    for metric_key in ["loss", "train_acc", "val_loss", "val_acc"]:
        assert metric_key in run.data.metrics

    data = run.data
    assert "test_loss" in data.metrics
    assert "test_acc" in data.metrics

    # Testing optimizer parameters are logged
    assert "optimizer_name" in data.params
    assert data.params["optimizer_name"] == "Adam"

    # Testing model_summary.txt is saved
    client = MlflowClient()
    artifacts = client.list_artifacts(run.info.run_id)
    artifacts = [x.path for x in artifacts]
    assert "model_summary.txt" in artifacts

    # Testing model is logged
    assert mlflow.last_logged_model() is not None


def test_autolog_registering_model():
    registered_model_name = "test_autolog_registered_model"
    mlflow.pytorch.autolog(registered_model_name=registered_model_name)
    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=NUM_EPOCHS)

    with mlflow.start_run():
        trainer.fit(model, dm)

        registered_model = MlflowClient().get_registered_model(registered_model_name)
        assert registered_model.name == registered_model_name


def test_automatic_checkpoint_per_epoch_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor=None,
        checkpoint_mode=None,
        checkpoint_save_best_only=False,
        checkpoint_save_weights_only=False,
        checkpoint_save_freq="epoch",
    )

    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    logged_metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    logged_metrics.update({"epoch": 0, "global_step": 33})
    assert logged_metrics == mlflow.artifacts.load_dict(
        f"runs:/{run_id}/checkpoints/epoch_0/checkpoint_metrics.json"
    )

    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/epoch_0/checkpoint.pth"
        )
    )


def test_automatic_checkpoint_per_epoch_save_weight_only_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor=None,
        checkpoint_mode=None,
        checkpoint_save_best_only=False,
        checkpoint_save_weights_only=True,
        checkpoint_save_freq="epoch",
    )

    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    logged_metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    logged_metrics.update({"epoch": 0, "global_step": 33})
    assert logged_metrics == mlflow.artifacts.load_dict(
        f"runs:/{run_id}/checkpoints/epoch_0/checkpoint_metrics.json"
    )

    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/epoch_0/checkpoint.weights.pth"
        )
    )


def test_automatic_checkpoint_per_10_steps_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor=None,
        checkpoint_mode=None,
        checkpoint_save_best_only=False,
        checkpoint_save_weights_only=False,
        checkpoint_save_freq=10,
    )

    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    metric_keys = {"epoch", "loss_forked_step", "loss", "global_step", "loss_forked"}
    assert metric_keys == set(
        mlflow.artifacts.load_dict(
            f"runs:/{run_id}/checkpoints/global_step_10/checkpoint_metrics.json"
        )
    )
    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/global_step_10/checkpoint.pth"
        )
    )


def test_automatic_checkpoint_per_30_steps_save_best_only_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor="loss_forked_step",
        checkpoint_mode="min",
        checkpoint_save_best_only=True,
        checkpoint_save_weights_only=False,
        checkpoint_save_freq=30,
    )

    model = IrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    metric_keys = {"epoch", "loss_forked_step", "loss", "global_step", "loss_forked"}
    logged_metrics = mlflow.artifacts.load_dict(
        f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json"
    )
    assert logged_metrics["global_step"] == 30
    assert metric_keys == set(logged_metrics)

    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/latest_checkpoint.pth"
        )
    )


def test_automatic_checkpoint_per_epoch_save_best_only_min_monitor_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor="custom_metric",
        checkpoint_mode="min",
        checkpoint_save_best_only=True,
        checkpoint_save_weights_only=False,
        checkpoint_save_freq="epoch",
    )

    class CustomIrisClassification(IrisClassification):
        def validation_step(self, batch, batch_idx):
            super().validation_step(batch, batch_idx)
            if self.current_epoch == 0:
                self.log("custom_metric", 0.8)
            elif self.current_epoch == 1:
                self.log("custom_metric", 0.9)
            elif self.current_epoch == 2:
                self.log("custom_metric", 0.85)  # better than the previous epoch, but not the best
            else:
                self.log("custom_metric", 0.7)

    model = CustomIrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    logged_metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    logged_metrics.update({"epoch": 0, "global_step": 33})
    assert logged_metrics == mlflow.artifacts.load_dict(
        f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json"
    )

    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/latest_checkpoint.pth"
        )
    )

    trainer = pl.Trainer(max_epochs=2)
    with mlflow.start_run() as run:
        trainer.fit(model, dm)
    run_id = run.info.run_id
    assert (
        mlflow.artifacts.load_dict(f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json")[
            "epoch"
        ]
        == 0
    )

    trainer = pl.Trainer(max_epochs=3)
    with mlflow.start_run() as run:
        trainer.fit(model, dm)
    run_id = run.info.run_id
    assert (
        mlflow.artifacts.load_dict(f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json")[
            "epoch"
        ]
        == 0
    )

    trainer = pl.Trainer(max_epochs=4)
    with mlflow.start_run() as run:
        trainer.fit(model, dm)
    run_id = run.info.run_id
    assert (
        mlflow.artifacts.load_dict(f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json")[
            "epoch"
        ]
        == 3
    )


def test_automatic_checkpoint_per_epoch_save_best_only_max_monitor_callback():
    mlflow.pytorch.autolog(
        checkpoint=True,
        checkpoint_monitor="custom_metric",
        checkpoint_mode="max",
        checkpoint_save_best_only=True,
        checkpoint_save_weights_only=False,
        checkpoint_save_freq="epoch",
    )

    class CustomIrisClassification(IrisClassification):
        def validation_step(self, batch, batch_idx):
            super().validation_step(batch, batch_idx)
            if self.current_epoch == 0:
                self.log("custom_metric", 0.8)
            elif self.current_epoch == 1:
                self.log("custom_metric", 0.7)
            else:
                self.log("custom_metric", 0.9)

    model = CustomIrisClassification()
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer = pl.Trainer(max_epochs=1)

    with mlflow.start_run() as run:
        trainer.fit(model, dm)

    run_id = run.info.run_id

    logged_metrics = {k: float(v) for k, v in trainer.callback_metrics.items()}
    logged_metrics.update({"epoch": 0, "global_step": 33})
    assert logged_metrics == mlflow.artifacts.load_dict(
        f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json"
    )

    IrisClassification.load_from_checkpoint(
        mlflow.artifacts.download_artifacts(
            run_id=run_id, artifact_path="checkpoints/latest_checkpoint.pth"
        )
    )

    trainer = pl.Trainer(max_epochs=2)
    with mlflow.start_run() as run:
        trainer.fit(model, dm)
    run_id = run.info.run_id
    assert (
        mlflow.artifacts.load_dict(f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json")[
            "epoch"
        ]
        == 0
    )

    trainer = pl.Trainer(max_epochs=3)
    with mlflow.start_run() as run:
        trainer.fit(model, dm)
    run_id = run.info.run_id
    assert (
        mlflow.artifacts.load_dict(f"runs:/{run_id}/checkpoints/latest_checkpoint_metrics.json")[
            "epoch"
        ]
        == 2
    )


def test_autologging_disabled_for_forecasting_model_predict():
    from tests.pytorch.test_forecasting_model import _gen_forecasting_model_and_data

    mlflow.pytorch.autolog()

    n_series = 10
    max_prediction_length = 20

    deepar, data = _gen_forecasting_model_and_data(
        n_series=n_series,
        timesteps=100,
        max_prediction_length=max_prediction_length,
    )

    last_run_id = mlflow.last_active_run().info.run_id
    deepar.predict(data)

    # assert `deepar.predict` does not trigger autologging (i.e. no new run is created)
    assert mlflow.last_active_run().info.run_id == last_run_id


def test_importing_mlflow_pytorch_does_not_configure_root_logger():
    code = """
import logging

import mlflow.pytorch

root = logging.getLogger()
print(logging.getLevelName(root.level), len(root.handlers))
"""
    stdout = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert stdout.split() == ["WARNING", "0"]


class _IrisClassificationWithKwargsOverride(IrisClassification):
    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, **kwargs):
        return super().load_from_checkpoint(checkpoint_path, **kwargs)


class _IrisClassificationWithWeightsOnlyOverride(IrisClassification):
    @classmethod
    def load_from_checkpoint(cls, checkpoint_path, weights_only=None, **kwargs):
        return super().load_from_checkpoint(checkpoint_path, weights_only=weights_only, **kwargs)


_instantiator_calls = []


def _record_instantiator_call(cls, hparams):
    _instantiator_calls.append(hparams)
    return cls(**hparams)


def _log_lightning_checkpoint(tmp_path, checkpoint_entries=None):
    trainer = pl.Trainer(max_epochs=1, logger=False, enable_checkpointing=False)
    dm = IrisDataModule()
    dm.setup(stage="fit")
    trainer.fit(IrisClassification(), dm)
    checkpoint_path = tmp_path / "last.ckpt"
    trainer.save_checkpoint(checkpoint_path)
    if checkpoint_entries:
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        checkpoint.update(checkpoint_entries)
        torch.save(checkpoint, checkpoint_path)
    with mlflow.start_run() as run:
        mlflow.log_artifact(checkpoint_path, "checkpoints")
        mlflow.set_tag(LATEST_CHECKPOINT_ARTIFACT_TAG_KEY, "checkpoints/last.ckpt")
    return run.info.run_id


@pytest.mark.skipif(
    Version(pl.__version__) < Version("2.6.6") or Version(torch.__version__) < Version("2.10"),
    reason="Loading checkpoints without pickle requires Lightning >= 2.6.6 and torch >= 2.10",
)
@pytest.mark.parametrize(
    "model_class", [IrisClassification, _IrisClassificationWithWeightsOnlyOverride]
)
def test_load_checkpoint_when_model_code_execution_disallowed(tmp_path, monkeypatch, model_class):
    run_id = _log_lightning_checkpoint(tmp_path)

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    assert isinstance(mlflow.pytorch.load_checkpoint(model_class, run_id), model_class)


@pytest.mark.skipif(
    Version(pl.__version__) < Version("2.6.6") or Version(torch.__version__) < Version("2.10"),
    reason="Loading checkpoints without pickle requires Lightning >= 2.6.6 and torch >= 2.10",
)
def test_load_checkpoint_migrates_old_checkpoint_when_model_code_execution_disallowed(
    tmp_path, monkeypatch
):
    run_id = _log_lightning_checkpoint(
        tmp_path,
        {
            "pytorch-lightning_version": "1.9.0",
            "loops": {"predict_loop": {"epoch_loop.state_dict": {}}},
        },
    )

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    model = mlflow.pytorch.load_checkpoint(IrisClassification, run_id)
    assert isinstance(model, IrisClassification)


def test_load_checkpoint_does_not_call_instantiator_named_in_checkpoint(tmp_path, monkeypatch):
    _instantiator_calls.clear()
    instantiator = f"{__name__}.{_record_instantiator_call.__name__}"
    run_id = _log_lightning_checkpoint(
        tmp_path, {"hyper_parameters": {"_instantiator": instantiator}}
    )

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    # Unsupported versions are refused first. Otherwise, the instantiator is.
    with pytest.raises(MlflowException, match=r">= 2\.6\.6|LightningCLI"):
        mlflow.pytorch.load_checkpoint(IrisClassification, run_id)
    assert _instantiator_calls == []


class _UntypedArgumentModule(IrisClassification):
    def __init__(self, hidden=4):
        super().__init__()


def _make_migrated_checkpoint_entries(hparams):
    # For checkpoints older than 2.0.0, Lightning strips the `epoch_loop.` prefix from the keys of
    # this dict in place, which adds `_instantiator` to the hyperparameters.
    shared = {f"epoch_loop.{key}": value for key, value in hparams.items()}
    return {
        "pytorch-lightning_version": "1.9.0",
        "loops": {"predict_loop": shared},
        "hyper_parameters": shared,
    }


@pytest.mark.skipif(
    Version(pl.__version__) < Version("2.6.6") or Version(torch.__version__) < Version("2.10"),
    reason="Older versions are refused before the checkpoint is read",
)
@pytest.mark.parametrize(
    "make_checkpoint_entries",
    [
        lambda hparams: {"hyper_parameters": hparams},
        lambda hparams: {"hparams": hparams},
        lambda hparams: {"module_arguments": list(hparams.items())},
        # Lightning calls `set(hyper_parameters)` and unpacks the pairs into hyperparameters.
        lambda hparams: {
            "hyper_parameters": {
                (key, value if isinstance(value, str) else json.dumps(value)): None
                for key, value in hparams.items()
            },
            "hparams_type": set,
        },
        _make_migrated_checkpoint_entries,
    ],
    ids=["hyper_parameters", "hparams", "module_arguments_pairs", "hparams_type", "migration"],
)
def test_load_checkpoint_refuses_instantiator_that_lightning_allows(
    tmp_path, monkeypatch, make_checkpoint_entries
):
    marker_path = tmp_path / "payload_executed"
    hparams = {
        "_instantiator": "pytorch_lightning.cli.instantiate_module",
        # `jsonargparse` imports and calls this `class_path` when it is installed.
        "hidden": {
            "class_path": "logging.FileHandler",
            "init_args": {"filename": str(marker_path)},
        },
    }
    run_id = _log_lightning_checkpoint(tmp_path, make_checkpoint_entries(hparams))

    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match="LightningCLI"):
        mlflow.pytorch.load_checkpoint(_UntypedArgumentModule, run_id)
    assert not marker_path.exists()


@pytest.mark.parametrize(
    ("model_class", "lightning_version", "match"),
    [
        (IrisClassification, "2.6.5", r"`pytorch_lightning` 2\.6\.5 .*>= 2\.6\.6"),
        (
            _IrisClassificationWithKwargsOverride,
            "2.6.5",
            r"`pytorch_lightning` 2\.6\.5 .*>= 2\.6\.6",
        ),
        (_IrisClassificationWithKwargsOverride, "2.6.6", "explicit `weights_only` parameter"),
    ],
)
def test_load_checkpoint_refusal_message_when_model_code_execution_disallowed(
    monkeypatch, model_class, lightning_version, match
):
    monkeypatch.setattr(pl, "__version__", lightning_version)
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    monkeypatch.setenv("MLFLOW_ALLOW_MODEL_CODE_EXECUTION", "false")
    with pytest.raises(MlflowException, match=match):
        mlflow.pytorch.load_checkpoint(model_class, run_id="unused")
