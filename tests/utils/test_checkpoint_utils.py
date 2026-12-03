from pathlib import Path

import mlflow
from mlflow.utils.checkpoint_utils import (
    MlflowModelCheckpointCallbackBase,
    download_checkpoint_artifact,
)


class _Callback(MlflowModelCheckpointCallbackBase):
    def save_checkpoint(self, filepath: str):
        Path(filepath).write_text("weights")


def test_download_checkpoint_artifact_in_active_run():
    callback = _Callback(
        checkpoint_file_suffix=".pth",
        monitor=None,
        mode=None,
        save_best_only=False,
        save_weights_only=False,
        save_freq="epoch",
    )
    with mlflow.start_run():
        callback.check_and_save_checkpoint_if_needed(
            current_epoch=0, global_step=1, metric_dict={"loss": 1.0}
        )
        path = download_checkpoint_artifact()

    assert Path(path).read_text() == "weights"
