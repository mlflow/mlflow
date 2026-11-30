"""Attach illustrative audit results to separate dataset inputs in one run."""

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import mlflow


def main():
    # Use a throwaway local store rather than the user's configured server.
    with TemporaryDirectory() as tmpdir:
        mlflow.set_tracking_uri(f"sqlite:///{(Path(tmpdir) / 'mlflow.db').as_posix()}")
        mlflow.set_experiment("dataset-input-audit")

        train = mlflow.data.from_pandas(pd.DataFrame({"x": [1.0, 2.0]}), name="train")
        validation = mlflow.data.from_pandas(pd.DataFrame({"x": [3.0, 4.0]}), name="validation")

        # These are illustrative results supplied by an external audit.
        # Attach tags when logging each input for the first time.
        with mlflow.start_run() as run:
            mlflow.log_input(train, context="training", tags={"audit.status": "pass"})
            mlflow.log_input(validation, context="validation", tags={"audit.status": "review"})

        saved_run = mlflow.get_run(run.info.run_id)
        inputs = {
            entry.dataset.name: {tag.key: tag.value for tag in entry.tags}
            for entry in saved_run.inputs.dataset_inputs
        }
        for name in ("train", "validation"):
            tags = inputs[name]
            print(f"{name} ({tags['mlflow.data.context']}): {tags['audit.status']}")


if __name__ == "__main__":
    main()
