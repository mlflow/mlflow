import json
import math
from pathlib import Path
from unittest import mock

import pytest
from sqlalchemy import create_engine, text

from mlflow.entities import (
    AssessmentSource,
    Expectation,
    Experiment,
    Feedback,
    IssueReference,
    LoggedModelInput,
    Metric,
    Run,
    ViewType,
)
from mlflow.store.fs2db import migrate
from mlflow.store.fs2db._tracking import (
    _migrate_assessments_for_experiment,
    _migrate_traces_for_experiment,
)
from mlflow.store.fs2db._utils import MigrationStats
from mlflow.store.tracking.dbmodels.models import SqlAssessments, SqlTraceInfo
from mlflow.store.tracking.file_store import FileStore
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.constant import (
    MAX_CHARS_IN_TRACE_INFO_METADATA,
    MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE,
    AssessmentMetadataKey,
    TraceMetadataKey,
    TraceTagKey,
)
from mlflow.tracking import MlflowClient
from mlflow.utils.file_utils import local_file_uri_to_path, write_yaml

Clients = tuple[MlflowClient, MlflowClient]


def _get_all_experiments(client: MlflowClient) -> list[Experiment]:
    return client.search_experiments(view_type=ViewType.ALL)


def _get_all_runs(client: MlflowClient, experiment_ids: list[str]) -> list[Run]:
    runs = []
    for exp_id in experiment_ids:
        runs.extend(client.search_runs(experiment_ids=[exp_id], run_view_type=ViewType.ALL))
    return runs


def test_experiments(clients: Clients) -> None:
    src, dst = clients
    src_exps = _get_all_experiments(src)
    dst_exps = _get_all_experiments(dst)

    # DB auto-creates a Default experiment (id=0) during _initialize_tables,
    # so filter to only source experiment IDs for comparison.
    src_by_id = {e.experiment_id: e for e in src_exps}
    dst_by_id = {e.experiment_id: e for e in dst_exps if e.experiment_id in src_by_id}

    assert any(e.lifecycle_stage == "deleted" for e in src_by_id.values())

    for exp_id, src_exp in src_by_id.items():
        dst_exp = dst_by_id[exp_id]
        assert dst_exp.name == src_exp.name
        assert dst_exp.lifecycle_stage == src_exp.lifecycle_stage
        assert dst_exp.creation_time == src_exp.creation_time
        assert dst_exp.last_update_time == src_exp.last_update_time
        assert dst_exp.artifact_location == src_exp.artifact_location

        src_tags = {k: v for k, v in src_exp.tags.items() if not k.startswith("mlflow.")}
        dst_tags = {k: v for k, v in dst_exp.tags.items() if not k.startswith("mlflow.")}
        assert dst_tags == src_tags


def test_runs(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]
    src_runs = _get_all_runs(src, exp_ids)
    dst_runs = _get_all_runs(dst, exp_ids)
    assert len(dst_runs) == len(src_runs)

    src_by_id = {r.info.run_id: r for r in src_runs}
    dst_by_id = {r.info.run_id: r for r in dst_runs}
    assert set(dst_by_id) == set(src_by_id)

    assert any(r.info.lifecycle_stage == "deleted" for r in src_by_id.values())

    for run_id, src_run in src_by_id.items():
        dst_run = dst_by_id[run_id]
        assert dst_run.info.status == src_run.info.status
        assert dst_run.info.lifecycle_stage == src_run.info.lifecycle_stage
        assert dst_run.info.start_time == src_run.info.start_time
        assert dst_run.info.end_time == src_run.info.end_time
        assert dst_run.info.run_name == src_run.info.run_name
        assert dst_run.data.params == src_run.data.params
        assert set(dst_run.data.metrics) == set(src_run.data.metrics)
        for key, src_val in src_run.data.metrics.items():
            dst_val = dst_run.data.metrics[key]
            if math.isnan(src_val):
                assert math.isnan(dst_val)
            elif math.isinf(src_val):
                # DB stores Inf as ±1.7976931348623157e308
                assert math.copysign(1, dst_val) == math.copysign(1, src_val)
            else:
                assert dst_val == src_val

        src_tags = {k: v for k, v in src_run.data.tags.items() if not k.startswith("mlflow.")}
        dst_tags = {k: v for k, v in dst_run.data.tags.items() if not k.startswith("mlflow.")}
        assert dst_tags == src_tags


def test_dataset_inputs(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]
    src_runs = _get_all_runs(src, exp_ids)
    dst_by_id = {r.info.run_id: r for r in _get_all_runs(dst, exp_ids)}

    for src_run in src_runs:
        dst_run = dst_by_id[src_run.info.run_id]
        src_ds = src_run.inputs.dataset_inputs if src_run.inputs else []
        dst_ds = dst_run.inputs.dataset_inputs if dst_run.inputs else []
        assert len(dst_ds) == len(src_ds)

        src_by_name = {d.dataset.name: d for d in src_ds}
        dst_by_name = {d.dataset.name: d for d in dst_ds}
        for name, src_di in src_by_name.items():
            dst_di = dst_by_name[name]
            assert dst_di.dataset.digest == src_di.dataset.digest
            assert dst_di.dataset.source_type == src_di.dataset.source_type
            assert dst_di.dataset.source == src_di.dataset.source
            assert dst_di.dataset.schema == src_di.dataset.schema
            assert dst_di.dataset.profile == src_di.dataset.profile
            assert {t.key: t.value for t in dst_di.tags} == {t.key: t.value for t in src_di.tags}


def test_model_inputs(clients: Clients) -> None:
    # search_runs doesn't populate model_inputs; use get_run instead
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]
    run_ids = [r.info.run_id for r in _get_all_runs(src, exp_ids)]

    all_src_model_inputs = []
    for run_id in run_ids:
        src_run = src.get_run(run_id)
        dst_run = dst.get_run(run_id)
        src_mi = src_run.inputs.model_inputs if src_run.inputs else []
        dst_mi = dst_run.inputs.model_inputs if dst_run.inputs else []
        assert len(dst_mi) == len(src_mi)
        assert sorted(m.model_id for m in dst_mi) == sorted(m.model_id for m in src_mi)
        all_src_model_inputs.extend(src_mi)

    assert len(all_src_model_inputs) > 0


def test_migrate_model_inputs_without_dataset_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    model_id = src.create_logged_model(exp_id, name="model").model_id
    src.log_inputs(run_id, models=[LoggedModelInput(model_id=model_id)])
    assert not (source / exp_id / FileStore.DATASETS_FOLDER_NAME).exists()

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    dst = MlflowClient(tracking_uri=target_uri)
    assert [m.model_id for m in dst.get_run(run_id).inputs.model_inputs] == [model_id]
    summary_rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["inputs", "1", "1"] in summary_rows


def test_traces(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]

    src_traces = src.search_traces(locations=exp_ids)
    dst_traces = dst.search_traces(locations=exp_ids)
    assert len(dst_traces) == len(src_traces)

    dst_by_id = {t.info.request_id: t for t in dst_traces}
    for src_trace in src_traces:
        dst_trace = dst_by_id[src_trace.info.request_id]
        assert dst_trace.info.status == src_trace.info.status
        assert dst_trace.info.request_time == src_trace.info.request_time
        assert dst_trace.info.execution_duration == src_trace.info.execution_duration
        assert set(dst_trace.info.tags) >= set(src_trace.info.tags)
        assert (
            dst_trace.info.tags[TraceTagKey.TRACE_NAME]
            == src_trace.info.tags[TraceTagKey.TRACE_NAME]
        )
        assert (
            dst_trace.info.trace_metadata[TraceMetadataKey.TRACE_SESSION]
            == src_trace.info.trace_metadata[TraceMetadataKey.TRACE_SESSION]
        )
        for key in (TraceMetadataKey.TOKEN_USAGE, TraceMetadataKey.COST):
            assert json.loads(dst_trace.info.trace_metadata[key]) == json.loads(
                src_trace.info.trace_metadata[key]
            )
        dst_token_usage = json.loads(dst_trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE])
        assert all(type(value) is int for value in dst_token_usage.values())

    engine = create_engine(dst.tracking_uri)
    with engine.connect() as conn:
        traces_without_authoritative_values = conn.execute(
            text("SELECT COUNT(*) FROM trace_info WHERE trace_name IS NULL OR session_id IS NULL")
        ).scalar()
        legacy_trace_names = conn.execute(
            text("SELECT COUNT(*) FROM trace_tags WHERE key = :key"),
            {"key": TraceTagKey.TRACE_NAME},
        ).scalar()
        legacy_analytics_metadata = conn.execute(
            text(
                "SELECT COUNT(*) FROM trace_request_metadata "
                "WHERE key IN (:session, :tokens, :cost)"
            ),
            {
                "session": TraceMetadataKey.TRACE_SESSION,
                "tokens": TraceMetadataKey.TOKEN_USAGE,
                "cost": TraceMetadataKey.COST,
            },
        ).scalar()
        assert traces_without_authoritative_values == 0
        assert legacy_trace_names == 0
        assert legacy_analytics_metadata == 0


def test_migrate_reads_files_as_utf8_regardless_of_locale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("実験_café")
    run = src.create_run(exp_id, run_name="ラン")
    src.log_param(run.info.run_id, "lr", "パラメータ値")
    src.set_tag(run.info.run_id, "note", "résumé 🚀")

    # Emulate a Windows cp1252 locale, where read_text() without an encoding is not UTF-8
    original_read_text = Path.read_text

    def read_text(self, encoding=None, errors=None):
        return original_read_text(self, encoding=encoding or "cp1252", errors=errors)

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    with mock.patch.object(
        Path, "read_text", autospec=True, side_effect=read_text
    ) as mock_read_text:
        migrate(source, target_uri, progress=False)
    mock_read_text.assert_called()

    dst = MlflowClient(tracking_uri=target_uri)
    assert dst.get_experiment(exp_id).name == "実験_café"
    dst_run = dst.get_run(run.info.run_id)
    assert dst_run.info.run_name == "ラン"
    assert dst_run.data.params == {"lr": "パラメータ値"}
    assert dst_run.data.tags["note"] == "résumé 🚀"


def test_migrate_preserves_line_endings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    value = "crlf\r\ncr\rlf\nend"
    exp_id = src.create_experiment("exp", tags={"note": value})
    run_id = src.create_run(exp_id).info.run_id
    src.log_param(run_id, "prompt", value)
    src.set_tag(run_id, "note", value)

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    dst = MlflowClient(tracking_uri=target_uri)
    assert dst.get_experiment(exp_id).tags["note"] == value
    dst_run = dst.get_run(run_id)
    assert dst_run.data.params == {"prompt": value}
    assert dst_run.data.tags["note"] == value


@pytest.mark.parametrize("value", [1, 0.95, math.nan, math.inf])
def test_migrate_deduplicates_metrics_relogged_by_log_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: float
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    src.log_metric(run_id, "accuracy", value, timestamp=1, step=0)
    src.log_metric(run_id, "accuracy", 0.5, timestamp=2, step=1)
    model_ids = [src.create_logged_model(exp_id, name=n).model_id for n in ("m1", "m2")]
    # `log_model` re-logs the run's metric history with the model ID, so the second model's metric
    # file also contains duplicates
    for model_id in model_ids:
        src.log_batch(
            run_id,
            metrics=[
                Metric(m.key, m.value, m.timestamp, m.step, model_id=model_id)
                for m in src.get_metric_history(run_id, "accuracy")
            ],
        )
    assert len(src.get_metric_history(run_id, "accuracy")) == 8

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    dst = MlflowClient(tracking_uri=target_uri)
    history = dst.get_metric_history(run_id, "accuracy")
    assert sorted((m.timestamp, m.step) for m in history) == [(1, 0), (2, 1)]
    assert dst.get_run(run_id).data.metrics == {"accuracy": 0.5}
    with create_engine(target_uri).connect() as conn:
        rows = conn.execute(
            text("SELECT model_id, metric_timestamp_ms, metric_step FROM logged_model_metrics")
        ).all()
    assert sorted(rows) == sorted((m, ts, step) for m in model_ids for ts, step in [(1, 0), (2, 1)])


@pytest.mark.parametrize(
    "values",
    [[0.9, 0.4], [0.4, 0.9], [math.nan, 0.4], [0.4, math.nan]],
)
def test_migrate_logged_model_metrics_with_conflicting_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: list[float]
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    model_id = src.create_logged_model(exp_id, name="model").model_id
    src.log_batch(run_id, metrics=[Metric("score", v, 1, 5, model_id=model_id) for v in values])

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    [expected] = src.get_logged_model(model_id).metrics
    [actual] = MlflowClient(tracking_uri=target_uri).get_logged_model(model_id).metrics
    assert (actual.timestamp, actual.step, actual.run_id) == (1, 5, run_id)
    assert actual.value == pytest.approx(expected.value, nan_ok=True)


@pytest.mark.parametrize("datasets", [["train", "test"], ["test", "train"]])
def test_migrate_logged_model_metrics_with_conflicting_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, datasets: list[str]
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    model_id = src.create_logged_model(exp_id, name="model").model_id
    values = {"train": 0.9, "test": 0.4}
    src.log_batch(
        run_id,
        metrics=[
            Metric(
                "score",
                values[name],
                1,
                5,
                model_id=model_id,
                dataset_name=name,
                dataset_digest=f"{name}-digest",
            )
            for name in datasets
        ],
    )

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    with mock.patch("mlflow.store.fs2db._tracking._logger.warning") as mock_warning:
        migrate(source, target_uri, progress=False)
    mock_warning.assert_called_once_with(mock.ANY, "score", model_id)

    dst = MlflowClient(tracking_uri=target_uri)
    [metric] = dst.get_logged_model(model_id).metrics
    assert (metric.value, metric.dataset_name, metric.dataset_digest) == (
        0.9,
        "train",
        "train-digest",
    )
    # The run's own metric history still has both values
    assert sorted(m.value for m in dst.get_metric_history(run_id, "score")) == [0.4, 0.9]


def test_migrate_preserves_dataset_metric_steps_and_latest_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    dataset = {"dataset_name": "ds", "dataset_digest": "abc"}
    # The larger step has the smaller timestamp, so losing the steps changes the latest value
    src.log_metric(run_id, "accuracy", 0.9, timestamp=1, step=10, **dataset)
    src.log_metric(run_id, "accuracy", 0.5, timestamp=2, step=3, **dataset)

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    for client in (src, MlflowClient(tracking_uri=target_uri)):
        history = client.get_metric_history(run_id, "accuracy")
        assert sorted((m.timestamp, m.step, m.value) for m in history) == [
            (1, 10, 0.9),
            (2, 3, 0.5),
        ]
        assert client.get_run(run_id).data.metrics == {"accuracy": 0.9}


@pytest.mark.parametrize("last_value", [3, math.nan])
def test_logged_model_metric_history_matches_before_and_after_migration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, last_value: float
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_id = src.create_experiment("exp")
    run_id = src.create_run(exp_id).info.run_id
    model_id = src.create_logged_model(exp_id, name="model").model_id
    dataset = {"dataset_name": "ds", "dataset_digest": "abc"}
    src.log_metric(run_id, "loss", 1.0, timestamp=1, step=0, model_id=model_id)
    src.log_metric(run_id, "loss", 2.0, timestamp=2, step=1, model_id=model_id)
    src.log_metric(run_id, "loss", 4.0, timestamp=4, step=0, model_id=model_id, **dataset)
    src.log_metric(run_id, "loss", 5.0, timestamp=5, step=1, model_id=model_id, **dataset)
    # The SQL store and the migration ignore exact duplicates, even if one is an int
    for value in (last_value, float(last_value)):
        src.log_metric(run_id, "loss", value, timestamp=3, step=2, model_id=model_id)

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    for client in (src, MlflowClient(tracking_uri=target_uri)):
        for model in (
            client.get_logged_model(model_id),
            client.search_logged_models([exp_id])[0],
        ):
            # Compare values as strings because NaN != NaN
            assert sorted(
                (m.timestamp, m.step, str(m.value), m.dataset_name) for m in model.metrics
            ) == [
                (1, 0, "1.0", None),
                (2, 1, "2.0", None),
                (3, 2, str(float(last_value)), None),
                (4, 0, "4.0", "ds"),
                (5, 1, "5.0", "ds"),
            ]


def test_migrate_logged_model_metrics_from_run_in_another_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    source = tmp_path / "mlruns"
    src = MlflowClient(tracking_uri=source.as_uri())
    exp_ids = [FileStore.DEFAULT_EXPERIMENT_ID, src.create_experiment("exp")]
    # Log in both directions so that one of the runs belongs to an experiment that is migrated
    # after the model's, whatever order the experiments are migrated in
    expected = {}
    for model_exp_id, run_exp_id in (exp_ids, reversed(exp_ids)):
        model_id = src.create_logged_model(model_exp_id, name="model").model_id
        run_id = src.create_run(run_exp_id).info.run_id
        src.log_metric(run_id, "accuracy", 0.9, timestamp=1, step=0, model_id=model_id)
        expected[model_id] = (run_id, int(run_exp_id))

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    migrate(source, target_uri, progress=False)

    dst = MlflowClient(tracking_uri=target_uri)
    for model_id, (run_id, _) in expected.items():
        [metric] = dst.get_logged_model(model_id).metrics
        assert (metric.key, metric.value, metric.run_id) == ("accuracy", 0.9, run_id)
    with create_engine(target_uri).connect() as conn:
        rows = conn.execute(
            text("SELECT model_id, run_id, experiment_id FROM logged_model_metrics")
        ).all()
    # Like `SqlAlchemyStore`, store the experiment of the run rather than the model's
    assert {model_id: (run_id, exp_id) for model_id, run_id, exp_id in rows} == expected


def test_migrate_traces_truncates_legacy_promoted_dimensions(tmp_path: Path) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-long-dimensions"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-long-dimensions\ntimestamp_ms: 1\nstatus: OK\n"
    )
    tags_dir = trace_dir / FileStore.TRACE_TAGS_FOLDER_NAME
    tags_dir.mkdir()
    (tags_dir / TraceTagKey.TRACE_NAME).write_text("n" * (MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE + 1))
    metadata_dir = trace_dir / FileStore.TRACE_TRACE_METADATA_FOLDER_NAME
    metadata_dir.mkdir()
    (metadata_dir / TraceMetadataKey.TRACE_SESSION).write_text(
        "s" * (MAX_CHARS_IN_TRACE_INFO_METADATA + 1)
    )

    target_uri = f"sqlite:///{tmp_path / 'target.db'}"
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(target_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-long-dimensions"))
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())

        trace_info = session.get(SqlTraceInfo, "tr-long-dimensions")
        assert trace_info.trace_name == "n" * MAX_CHARS_IN_TRACE_INFO_TAGS_VALUE
        assert trace_info.session_id == "s" * MAX_CHARS_IN_TRACE_INFO_METADATA


@pytest.mark.parametrize("value", [["a", "b"], {"k": "v"}, "text", 1])
def test_migrate_assessments_preserves_expectation_values_and_timestamps(
    tmp_path: Path, db_uri: str, value: object
) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-1"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-1\ntimestamp_ms: 1\nstatus: OK\n"
    )
    assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
    assessments_dir.mkdir()
    expectation = Expectation(
        name="expected",
        value=value,
        trace_id="tr-1",
        create_time_ms=1_700_000_000_123,
        last_update_time_ms=1_700_000_000_456,
    )
    expectation.assessment_id = "a-expectation"
    feedback = Feedback(
        name="quality",
        value=0.75,
        trace_id="tr-1",
        create_time_ms=1_700_000_000_789,
        last_update_time_ms=1_700_000_000_789,
    )
    feedback.assessment_id = "a-feedback"
    for assessment in [expectation, feedback]:
        write_yaml(assessments_dir, f"{assessment.assessment_id}.yaml", assessment.to_dictionary())

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-assessments"))
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())
        _migrate_assessments_for_experiment(session, exp_dir, experiment_id, MigrationStats())

    with store.ManagedSessionMaker() as session:
        migrated = {
            row.assessment_id: row.to_mlflow_entity() for row in session.query(SqlAssessments)
        }

    assert migrated["a-expectation"].value == value
    assert migrated["a-expectation"].create_time_ms == 1_700_000_000_123
    assert migrated["a-expectation"].last_update_time_ms == 1_700_000_000_456
    assert migrated["a-feedback"].value == 0.75
    assert migrated["a-feedback"].create_time_ms == 1_700_000_000_789
    assert migrated["a-feedback"].last_update_time_ms == 1_700_000_000_789


@pytest.mark.parametrize("value", [4, 2**53 + 1, {"ids": [1, 2]}, 4.0, 0.75, True, "text"])
def test_migrate_assessments_keeps_feedback_value_and_type(
    tmp_path: Path, db_uri: str, value: object
) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-1"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-1\ntimestamp_ms: 1\nstatus: OK\n"
    )
    assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
    assessments_dir.mkdir()
    feedback = Feedback(name="quality", value=value, trace_id="tr-1")
    feedback.assessment_id = "a-feedback"
    write_yaml(assessments_dir, "a-feedback.yaml", feedback.to_dictionary())

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-feedback"))
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())
        _migrate_assessments_for_experiment(session, exp_dir, experiment_id, MigrationStats())

    with store.ManagedSessionMaker() as session:
        migrated = session.get(SqlAssessments, "a-feedback").to_mlflow_entity()

    # `json.dumps` tells `4` from `4.0`
    assert json.dumps(migrated.value) == json.dumps(value)


@pytest.mark.parametrize("assessment_cls", [Feedback, Expectation])
@pytest.mark.parametrize("run_id", ["a" * 32, None])
def test_migrate_assessments_restores_run_id_from_metadata(
    tmp_path: Path,
    db_uri: str,
    assessment_cls: type[Feedback] | type[Expectation],
    run_id: str | None,
) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-1"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-1\ntimestamp_ms: 1\nstatus: OK\n"
    )
    assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
    assessments_dir.mkdir()
    metadata = {AssessmentMetadataKey.SOURCE_RUN_ID: run_id} if run_id else None
    assessment = assessment_cls(name="quality", value=0.75, trace_id="tr-1", metadata=metadata)
    assessment.assessment_id = "a-1"
    write_yaml(assessments_dir, "a-1.yaml", assessment.to_dictionary())

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-assessment-run-id"))
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())
        _migrate_assessments_for_experiment(session, exp_dir, experiment_id, MigrationStats())

    with store.ManagedSessionMaker() as session:
        migrated = session.get(SqlAssessments, "a-1").to_mlflow_entity()

    assert migrated.run_id == run_id
    assert migrated.metadata == metadata


def test_migrate_assessments_preserves_issue_references(tmp_path: Path, db_uri: str) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-1"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-1\ntimestamp_ms: 1\nstatus: OK\n"
    )
    assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
    assessments_dir.mkdir()
    issue = IssueReference(
        issue_id="iss-1234",
        issue_name="Slow responses",
        source=AssessmentSource(source_type="LLM_JUDGE", source_id="judge"),
        trace_id="tr-1",
        rationale="p99 latency exceeds threshold",
        metadata={"severity": "high"},
        span_id="span-1",
        create_time_ms=1_700_000_000_123,
        last_update_time_ms=1_700_000_000_456,
    )
    issue.assessment_id = "a-issue"
    issue.overrides = "a-previous"
    issue.valid = False
    write_yaml(assessments_dir, "a-issue.yaml", issue.to_dictionary())

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-issue-references"))
    stats = MigrationStats()
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())
        _migrate_assessments_for_experiment(session, exp_dir, experiment_id, stats)

    with store.ManagedSessionMaker() as session:
        row = session.get(SqlAssessments, "a-issue")
        assert row.assessment_type == "issue"
        assert json.loads(row.value) == {"issue_name": "Slow responses"}
        migrated = row.to_mlflow_entity()

    assert stats.assessments == 1
    assert migrated == issue


def test_migrate_assessments_skips_malformed_values_and_timestamps(
    tmp_path: Path, db_uri: str
) -> None:
    exp_dir = tmp_path / "1"
    trace_dir = exp_dir / FileStore.TRACES_FOLDER_NAME / "tr-1"
    trace_dir.mkdir(parents=True)
    (trace_dir / FileStore.TRACE_INFO_FILE_NAME).write_text(
        "trace_id: tr-1\ntimestamp_ms: 1\nstatus: OK\n"
    )
    assessments_dir = trace_dir / FileStore.ASSESSMENTS_FOLDER_NAME
    assessments_dir.mkdir()
    write_yaml(
        assessments_dir,
        "a-no-value.yaml",
        {"assessment_id": "a-no-value", "assessment_name": "x", "expectation": {}},
    )
    write_yaml(
        assessments_dir,
        "a-bad-serialized.yaml",
        {
            "assessment_id": "a-bad-serialized",
            "assessment_name": "y",
            "expectation": {"serialized_value": {"value": "not json"}},
        },
    )
    write_yaml(
        assessments_dir,
        "a-no-issue-name.yaml",
        {"assessment_id": "a-no-issue-name", "assessment_name": "iss-1", "issue": {}},
    )
    write_yaml(
        assessments_dir,
        "a-bad-time.yaml",
        {
            "assessment_id": "a-bad-time",
            "assessment_name": "z",
            "expectation": {"value": "ok"},
            "create_time": 1_700_000_000_123,
            "last_update_time": "not a timestamp",
        },
    )

    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_root.as_uri())
    experiment_id = int(store.create_experiment("fs2db-malformed-assessments"))
    stats = MigrationStats()
    with store.ManagedSessionMaker(read_only=False) as session:
        _migrate_traces_for_experiment(session, exp_dir, experiment_id, MigrationStats())
        _migrate_assessments_for_experiment(session, exp_dir, experiment_id, stats)

    with store.ManagedSessionMaker() as session:
        migrated = {
            row.assessment_id: row.to_mlflow_entity() for row in session.query(SqlAssessments)
        }

    assert stats.assessments == 1
    assert list(migrated) == ["a-bad-time"]
    assert migrated["a-bad-time"].value == "ok"
    assert migrated["a-bad-time"].create_time_ms == 0
    assert migrated["a-bad-time"].last_update_time_ms == 0


def test_assessments(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]

    src_traces = src.search_traces(locations=exp_ids)
    dst_traces = dst.search_traces(locations=exp_ids)
    dst_by_id = {t.info.request_id: t for t in dst_traces}

    for src_trace in src_traces:
        dst_trace = dst_by_id[src_trace.info.request_id]
        src_assessments = src_trace.search_assessments(all=True)
        dst_assessments = dst_trace.search_assessments(all=True)
        assert len(dst_assessments) == len(src_assessments)

        src_by_name = {a.name: a for a in src_assessments}
        dst_by_name = {a.name: a for a in dst_assessments}
        for name, src_a in src_by_name.items():
            dst_a = dst_by_name[name]
            assert dst_a.source.source_type == src_a.source.source_type
            assert dst_a.source.source_id == src_a.source.source_id
            assert dst_a.rationale == src_a.rationale
            assert dst_a.metadata == src_a.metadata
            if src_a.feedback is not None:
                assert dst_a.feedback is not None
                assert dst_a.feedback.value == src_a.feedback.value
            if src_a.expectation is not None:
                assert dst_a.expectation is not None
                assert dst_a.expectation.value == src_a.expectation.value

    engine = create_engine(dst.tracking_uri)
    with engine.connect() as conn:
        assessments_without_authoritative_values = conn.execute(
            text(
                "SELECT COUNT(*) FROM assessments "
                "WHERE experiment_id IS NULL OR trace_timestamp_ms IS NULL"
            )
        ).scalar()
        assert assessments_without_authoritative_values == 0
        numeric_rows = conn.execute(
            text(
                "SELECT aggregate_value, is_numeric_value FROM assessments "
                "WHERE name = 'relevance_score'"
            )
        ).all()
        assert numeric_rows
        assert all(value == pytest.approx(0.6) and is_numeric for value, is_numeric in numeric_rows)


def test_logged_models(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]

    src_models = src.search_logged_models(experiment_ids=exp_ids)
    dst_models = dst.search_logged_models(experiment_ids=exp_ids)
    assert len(dst_models) == len(src_models)

    dst_by_id = {m.model_id: m for m in dst_models}
    for src_model in src_models:
        dst_model = dst_by_id[src_model.model_id]
        assert dst_model.name == src_model.name
        assert dst_model.creation_timestamp == src_model.creation_timestamp
        assert dst_model.last_updated_timestamp == src_model.last_updated_timestamp
        assert dst_model.status == src_model.status
        assert dst_model.model_type == src_model.model_type
        assert dst_model.source_run_id == src_model.source_run_id
        assert set(dst_model.tags) >= set(src_model.tags)


def test_run_outputs(clients: Clients) -> None:
    src, dst = clients
    exp_ids = [e.experiment_id for e in _get_all_experiments(src)]
    src_runs = _get_all_runs(src, exp_ids)
    dst_by_id = {r.info.run_id: r for r in _get_all_runs(dst, exp_ids)}

    for src_run in src_runs:
        dst_run = dst_by_id[src_run.info.run_id]
        src_outputs = src_run.outputs.model_outputs if src_run.outputs else []
        dst_outputs = dst_run.outputs.model_outputs if dst_run.outputs else []
        assert len(dst_outputs) == len(src_outputs)
        assert sorted(o.model_id for o in dst_outputs) == sorted(o.model_id for o in src_outputs)


def test_registered_models(clients: Clients) -> None:
    src, dst = clients

    src_models = src.search_registered_models()
    dst_models = dst.search_registered_models()
    assert len(dst_models) == len(src_models)

    dst_by_name = {m.name: m for m in dst_models}
    for src_model in src_models:
        dst_model = dst_by_name[src_model.name]
        assert dst_model.description == src_model.description
        assert dst_model.creation_timestamp == src_model.creation_timestamp
        assert dst_model.last_updated_timestamp == src_model.last_updated_timestamp
        assert set(dst_model.tags) >= set(src_model.tags)

        src_versions = src.search_model_versions(f"name='{src_model.name}'")
        dst_versions = dst.search_model_versions(f"name='{dst_model.name}'")
        assert len(dst_versions) == len(src_versions)


def test_model_versions(clients: Clients) -> None:
    src, dst = clients

    src_models = src.search_registered_models()

    for src_rm in src_models:
        src_versions = src.search_model_versions(f"name='{src_rm.name}'")
        dst_versions = dst.search_model_versions(f"name='{src_rm.name}'")
        assert len(dst_versions) == len(src_versions)

        dst_by_ver = {v.version: v for v in dst_versions}
        for src_mv in src_versions:
            dst_mv = dst_by_ver[src_mv.version]
            assert dst_mv.description == src_mv.description
            assert dst_mv.creation_timestamp == src_mv.creation_timestamp
            assert dst_mv.status == src_mv.status
            assert dst_mv.source == src_mv.source
            assert dst_mv.run_id == src_mv.run_id
            assert set(dst_mv.tags) >= set(src_mv.tags)


def test_prompts(clients: Clients) -> None:
    src, dst = clients

    # search_registered_models excludes prompts, so use search_prompts instead.
    src_prompts = src.search_prompts()
    dst_prompts = dst.search_prompts()
    assert len(dst_prompts) == len(src_prompts)
    assert len(src_prompts) > 0

    for src_prompt in src_prompts:
        name = src_prompt.name
        dst_prompt = next(p for p in dst_prompts if p.name == name)
        assert dst_prompt is not None

        src_pv = src.get_prompt_version(name, 1)
        dst_pv = dst.get_prompt_version(name, 1)
        assert src_pv is not None
        assert dst_pv is not None
        assert dst_pv.template == src_pv.template


def test_rollback_on_failure(clients: Clients, tmp_path: Path) -> None:
    src, _ = clients
    source = Path(local_file_uri_to_path(src.tracking_uri))
    target_uri = f"sqlite:///{tmp_path / 'rollback.db'}"

    with mock.patch(
        "mlflow.store.fs2db._tracking._migrate_runs_in_dir",
        side_effect=RuntimeError("boom"),
    ):
        with pytest.raises(RuntimeError, match="boom"):
            migrate(source, target_uri, progress=False)

    engine = create_engine(target_uri)
    with engine.connect() as conn:
        for table in ("experiments", "runs", "registered_models"):
            count = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar()
            assert count == 0
