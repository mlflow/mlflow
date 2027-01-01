from pathlib import Path
from typing import Callable
from unittest import mock

import pytest

from mlflow.entities import Metric
from mlflow.environment_variables import MLFLOW_ALLOW_FILE_STORE
from mlflow.store.tracking.file_store import FileStore


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FileStore:
    monkeypatch.setenv(MLFLOW_ALLOW_FILE_STORE.name, "true")
    return FileStore(str(tmp_path / "mlruns"))


def _create_run_id(store: FileStore, experiment_id: str) -> str:
    run = store.create_run(experiment_id, user_id="user", start_time=0, tags=[], run_name="run")
    return run.info.run_id


@pytest.mark.parametrize(
    "log",
    [
        lambda store, run_id, metric: store.log_metric(run_id, metric),
        lambda store, run_id, metric: store.log_batch(run_id, [metric], [], []),
    ],
    ids=["log_metric", "log_batch"],
)
def test_model_metrics_logged_from_run_in_another_experiment(
    store: FileStore, log: Callable[[FileStore, str, Metric], None]
):
    model_exp_id = store.create_experiment("train")
    eval_exp_id = store.create_experiment("eval")
    low, high = (store.create_logged_model(model_exp_id, name=n) for n in ("low", "high"))
    run_id = _create_run_id(store, eval_exp_id)

    log(store, run_id, Metric("accuracy", 0.1, 1, 0, model_id=low.model_id))
    log(store, run_id, Metric("accuracy", 0.9, 1, 0, model_id=high.model_id))

    [metric] = store.get_logged_model(high.model_id).metrics
    assert (metric.key, metric.value, metric.run_id) == ("accuracy", 0.9, run_id)
    filtered = store.search_logged_models([model_exp_id], filter_string="metrics.accuracy > 0.5")
    assert [m.name for m in filtered] == ["high"]
    for ascending, expected in [(True, ["low", "high"]), (False, ["high", "low"])]:
        ordered = store.search_logged_models(
            [model_exp_id],
            order_by=[{"field_name": "metrics.accuracy", "ascending": ascending}],
        )
        assert [m.name for m in ordered] == expected
    assert store.search_logged_models([eval_exp_id]) == []


@pytest.mark.parametrize("model_experiment_first", [True, False])
def test_get_logged_model_ignores_model_directory_without_metadata(
    store: FileStore, model_experiment_first: bool
):
    model_exp_id = store.create_experiment("train")
    eval_exp_id = store.create_experiment("eval")
    model = store.create_logged_model(model_exp_id)
    # Layout left behind by versions that wrote the metric to the run's experiment
    Path(store._get_model_dir(eval_exp_id, model.model_id), "metrics").mkdir(parents=True)

    experiment_ids = [model_exp_id, eval_exp_id]
    if not model_experiment_first:
        experiment_ids.reverse()
    with mock.patch.object(
        store, "_get_active_experiments", return_value=experiment_ids
    ) as mock_get_active_experiments:
        assert store.get_logged_model(model.model_id).experiment_id == model_exp_id
        mock_get_active_experiments.assert_called_once()
