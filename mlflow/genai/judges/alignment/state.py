"""Resumable state for `mlflow scorers align`, stored as artifacts on a dedicated run.

The experiment holds only a short pointer tag (``mlflow.scorerAlign.<name>`` ->
align run ID); the state itself is a versioned JSON artifact on that run, so
trace-ID lists of any size fit (experiment tag values are capped).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mlflow.artifacts import download_artifacts
from mlflow.tracking import MlflowClient


def _align_run_tag(name: str) -> str:
    return f"mlflow.scorerAlign.{name}"


def _get_align_run_id(client: MlflowClient, experiment_id: str, name: str) -> str | None:
    experiment = client.get_experiment(experiment_id)
    return experiment.tags.get(_align_run_tag(name))


def load_state(experiment_id: str, name: str) -> dict[str, Any] | None:
    """The latest persisted align state for a judge, or None if never started."""
    client = MlflowClient()
    run_id = _get_align_run_id(client, experiment_id, name)
    if run_id is None:
        return None
    run = client.get_run(run_id)
    version = int(run.data.tags.get("state_version", "0"))
    if version == 0:
        return None
    local_path = download_artifacts(run_id=run_id, artifact_path=f"state/state_{version:04d}.json")
    return json.loads(Path(local_path).read_text())


def save_state(client: MlflowClient, experiment_id: str, name: str, state: dict[str, Any]) -> str:
    """Persist a new state version; returns the align run ID."""
    run_id = _get_align_run_id(client, experiment_id, name)
    if run_id is None:
        run = client.create_run(
            experiment_id,
            tags={
                "mlflow.runName": f"scorer align {name}",
                "mlflow.scorerAlign.name": name,
            },
        )
        run_id = run.info.run_id
        client.set_experiment_tag(experiment_id, _align_run_tag(name), run_id)
    run = client.get_run(run_id)
    version = int(run.data.tags.get("state_version", "0")) + 1
    client.log_dict(run_id, state, f"state/state_{version:04d}.json")
    client.set_tag(run_id, "state_version", str(version))
    return run_id


def load_split(experiment_id: str, name: str) -> dict[str, list[str]] | None:
    """The persisted train/test split for a judge, from the align state."""
    state = load_state(experiment_id, name)
    return state.get("split") if state else None


__all__ = ["load_split", "load_state", "save_state"]
