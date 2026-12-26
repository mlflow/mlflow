import json

import pytest
from click.testing import CliRunner

import mlflow
from mlflow.cli.traces import commands
from mlflow.exceptions import MlflowException
from mlflow.tracing.atif import import_atif

_META = {"type": "meta", "meta": {"schema_version": "ATIF-v2.0", "document_type": "trajectories"}}


def _write_doc(path, tid):
    rows = [
        _META,
        {"type": "trajectory", "trajectory_id": tid, "trajectory": {"agent": {"name": "agent"}}},
        {
            "type": "step",
            "trajectory_id": tid,
            "step": {
                "step_id": 1,
                "source": "user",
                "start_time": "2026-10-30T18:00:01Z",
                "content": [{"type": "text", "text": f"hello from {tid}"}],
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


@pytest.fixture
def experiment_id():
    return mlflow.create_experiment("atif-import")


def test_import_atif_multiple_files(tmp_path, experiment_id):
    a = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    b = _write_doc(tmp_path / "b.atif.jsonl", "traj-b")

    result = CliRunner().invoke(commands, ["import-atif", str(a), str(b), "-x", experiment_id])

    assert result.exit_code == 0, result.output
    trace_ids = result.output.split()
    assert len(trace_ids) == 2
    requests = [mlflow.get_trace(t).data.request for t in trace_ids]
    assert "traj-a" in requests[0]
    assert "traj-b" in requests[1]


def test_import_atif_tags_and_run_id(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    with mlflow.start_run(experiment_id=experiment_id) as run:
        pass

    result = CliRunner().invoke(
        commands,
        ["import-atif", str(doc), "-x", experiment_id]
        + ["--tag", "source=cli", "--tag", "team=a=b", "--run-id", run.info.run_id],
    )

    assert result.exit_code == 0, result.output
    trace = mlflow.get_trace(result.output.strip())
    assert trace.info.tags["source"] == "cli"
    assert trace.info.tags["team"] == "a=b"
    assert trace.info.trace_metadata["mlflow.sourceRun"] == run.info.run_id


def test_import_atif_experiment_id_from_env(tmp_path, experiment_id, monkeypatch):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", experiment_id)

    result = CliRunner().invoke(commands, ["import-atif", str(doc)])

    assert result.exit_code == 0, result.output
    assert mlflow.get_trace(result.output.strip()).info.experiment_id == experiment_id


@pytest.mark.parametrize("tag", ["novalue", "=value"])
def test_import_atif_rejects_bad_tag(tmp_path, experiment_id, tag):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")

    result = CliRunner().invoke(
        commands, ["import-atif", str(doc), "-x", experiment_id, "--tag", tag]
    )

    assert result.exit_code == 2
    assert "Expected KEY=VALUE" in result.output


def test_import_atif_bad_file_names_the_file(tmp_path, experiment_id):
    good = _write_doc(tmp_path / "good.atif.jsonl", "traj-a")
    bad = tmp_path / "bad.atif.jsonl"
    bad.write_text("not json\n")

    result = CliRunner().invoke(commands, ["import-atif", str(good), str(bad), "-x", experiment_id])

    assert result.exit_code == 1
    assert f"Failed to import {bad}" in result.output
    # The good file was imported before the failure and its trace ID was printed.
    assert result.output.splitlines()[0].startswith("tr-")


@pytest.mark.parametrize("value", ["", " "])
def test_import_atif_blank_experiment_id_fails(tmp_path, value):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")

    result = CliRunner().invoke(commands, ["import-atif", str(doc), "-x", value])

    assert result.exit_code == 2
    assert "Must not be empty" in result.output
    assert mlflow.search_traces(locations=["0"], return_type="list") == []


def test_import_atif_rejects_run_outside_the_experiment(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    with mlflow.start_run(experiment_id=mlflow.create_experiment("other")) as run:
        pass

    for run_id in [run.info.run_id, "nonexistent-run"]:
        result = CliRunner().invoke(
            commands, ["import-atif", str(doc), "-x", experiment_id, "--run-id", run_id]
        )
        assert result.exit_code == 1
        assert run_id in result.output
    assert mlflow.search_traces(locations=[experiment_id], return_type="list") == []


def test_import_atif_rejects_deleted_run(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    with mlflow.start_run(experiment_id=experiment_id) as run:
        pass
    mlflow.delete_run(run.info.run_id)

    result = CliRunner().invoke(
        commands, ["import-atif", str(doc), "-x", experiment_id, "--run-id", run.info.run_id]
    )

    assert result.exit_code == 1
    assert f"Run '{run.info.run_id}' is deleted; restore it first." in result.output
    assert mlflow.search_traces(locations=[experiment_id], return_type="list") == []


def test_import_atif_unknown_experiment_fails(tmp_path):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")

    result = CliRunner().invoke(commands, ["import-atif", str(doc), "-x", "99999"])

    assert result.exit_code == 1
    assert "No Experiment with id=99999" in result.output


def test_import_atif_deleted_experiment_fails(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    mlflow.delete_experiment(experiment_id)

    result = CliRunner().invoke(commands, ["import-atif", str(doc), "-x", experiment_id])

    assert result.exit_code == 1
    assert f"Experiment '{experiment_id}' is deleted; restore it first." in result.output
    assert mlflow.search_traces(locations=[experiment_id], return_type="list") == []


def test_import_atif_api_rejects_deleted_active_experiment(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    mlflow.set_experiment(experiment_id=experiment_id)
    mlflow.delete_experiment(experiment_id)

    with pytest.raises(MlflowException, match="is deleted; restore it first"):
        import_atif(doc)


def test_import_atif_malformed_row_names_the_file(tmp_path, experiment_id):
    doc = _write_doc(tmp_path / "a.atif.jsonl", "traj-a")
    rows = doc.read_text().splitlines()
    step = json.loads(rows[2])
    step["step"]["content"] = "hi"
    doc.write_text("\n".join([*rows[:2], json.dumps(step)]) + "\n")

    result = CliRunner().invoke(commands, ["import-atif", str(doc), "-x", experiment_id])

    assert result.exit_code == 1
    assert f"Failed to import {doc}: Invalid ATIF trajectory 'traj-a'" in result.output


def test_import_atif_relative_path_starting_with_brace(tmp_path, experiment_id, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _write_doc(tmp_path / "{brace}.atif.jsonl", "traj-a")

    result = CliRunner().invoke(
        commands, ["import-atif", "{brace}.atif.jsonl", "-x", experiment_id]
    )

    assert result.exit_code == 0, result.output
    assert result.output.strip().startswith("tr-")
