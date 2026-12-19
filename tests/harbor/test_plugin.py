import asyncio
from types import SimpleNamespace
from unittest import mock

import pytest

import mlflow
from mlflow.entities import RunStatus
from mlflow.harbor import JOB_ID_TAG, VERIFIER_SOURCE, MlflowHarborPlugin, trace_id_for_trial
from mlflow.tracking import MlflowClient

EVAL_KEY = "claude-code__claude-sonnet-5-5__my-dataset"


def _job(job_id="job-1"):
    return SimpleNamespace(id=job_id, config=SimpleNamespace(job_name="my-job"))


def _trial(trial_name, rewards, exception_type=None, reward_valid=None):
    return SimpleNamespace(
        trial_name=trial_name,
        task_name=trial_name.split("__")[0],
        source="my-dataset",
        agent_info=SimpleNamespace(
            name="claude-code", model_info=SimpleNamespace(name="claude-sonnet-5-5")
        ),
        verifier_result=None if rewards is None else SimpleNamespace(rewards=rewards),
        exception_info=exception_type and SimpleNamespace(exception_type=exception_type),
        reward_valid=bool(rewards) if reward_valid is None else reward_valid,
    )


def _job_result(trials, job_id="job-1", evals=None):
    stats = SimpleNamespace(
        n_errored_trials=sum(t.exception_info is not None for t in trials),
        n_input_tokens=900,
        n_output_tokens=52,
        cost_usd=None,
        evals=evals or {EVAL_KEY: SimpleNamespace(pass_at_k={1: 0.5})},
    )
    return SimpleNamespace(id=job_id, trial_results=trials, stats=stats)


def _start_trace():
    with mlflow.start_span("agent") as span:
        pass
    return span.trace_id


def _run_plugin(job, job_result, trace_ids, experiment_name="harbor"):
    plugin = MlflowHarborPlugin(experiment_name=experiment_name)
    # Map trial names to traces created in the test instead of atif2otel's hashed IDs.
    with mock.patch(
        "mlflow.harbor.trace_id_for_trial", side_effect=lambda name: trace_ids.get(name, "tr-0")
    ) as mock_trace_id:
        asyncio.run(plugin.on_job_start(job))
        asyncio.run(plugin.on_job_end(job_result))
    assert mock_trace_id.call_count == len(job_result.trial_results)
    return plugin._run_id


def test_trace_id_for_trial_matches_atif2otel():
    # Trace ID that harbor-atif2otel 0.1.1 produced for this trial in a real Harbor job.
    assert trace_id_for_trial("hello-file__dSqeKUu") == "tr-bf06b85f8fe70005a1fa0d85293cde1c"


def test_logs_job_as_run():
    # atif2otel uploads traces to the same experiment.
    mlflow.set_experiment("harbor")
    traced = _start_trace()
    trials = [
        _trial("hello-file__a", {"reward": 1.0, "style": 0.5}),
        _trial("hello-file__b", None, exception_type="AgentTimeoutError"),
    ]
    trace_ids = {"hello-file__a": traced, "hello-file__b": _start_trace()}

    run_id = _run_plugin(_job(), _job_result(trials), trace_ids)

    run = MlflowClient().get_run(run_id)
    assert run.info.run_name == "my-job"
    assert run.info.status == RunStatus.to_string(RunStatus.FINISHED)
    assert run.data.tags[JOB_ID_TAG] == "job-1"
    assert run.data.params == {
        "agent": "claude-code",
        "model": "claude-sonnet-5-5",
        "dataset": "my-dataset",
    }
    assert run.data.metrics == {
        "reward/mean": 1.0,
        "style/mean": 0.5,
        "n_trials": 2,
        "n_errors": 1,
        "n_input_tokens": 900,
        "n_output_tokens": 52,
        "pass_at_1": 0.5,
    }
    assert mlflow.get_experiment(run.info.experiment_id).name == "harbor"

    trace = mlflow.get_trace(traced)
    assert {(a.name, a.value, a.source.source_id) for a in trace.info.assessments} == {
        ("reward", 1.0, VERIFIER_SOURCE.source_id),
        ("style", 0.5, VERIFIER_SOURCE.source_id),
    }
    assert trace.info.tags["harbor.trial_name"] == "hello-file__a"
    assert trace.info.tags["harbor.task_name"] == "hello-file"
    assert trace.info.tags[JOB_ID_TAG] == "job-1"

    errored = mlflow.get_trace(trace_ids["hello-file__b"])
    assert errored.info.assessments == []
    assert errored.info.tags["harbor.exception_type"] == "AgentTimeoutError"

    linked = mlflow.search_traces(run_id=run_id, return_type="list")
    assert {t.info.trace_id for t in linked} == set(trace_ids.values())


def test_trials_without_traces_still_log_metrics(caplog):
    run_id = _run_plugin(_job(), _job_result([_trial("hello-file__a", {"reward": 0.0})]), {})

    run = MlflowClient().get_run(run_id)
    assert run.info.status == RunStatus.to_string(RunStatus.FINISHED)
    assert run.data.metrics["reward/mean"] == 0.0
    assert "1 of 1 Harbor trials have no trace in MLflow" in caplog.text


def test_resume_reuses_run_and_skips_logged_rewards():
    trace_id = _start_trace()
    trace_ids = {"hello-file__a": trace_id}
    job_result = _job_result([_trial("hello-file__a", {"reward": 1.0})])

    first = _run_plugin(_job(), job_result, trace_ids)
    second = _run_plugin(_job(), job_result, trace_ids)

    assert first == second
    assert len(mlflow.search_runs(search_all_experiments=True, output_format="list")) == 1
    assert len(mlflow.get_trace(trace_id).info.assessments) == 1


def test_skips_invalid_rewards():
    trace_id = _start_trace()
    trials = [
        _trial("hello-file__a", {"reward": 1.0}),
        _trial("hello-file__b", {"reward": 0.0}, "ApiRateLimitError", reward_valid=False),
    ]
    run_id = _run_plugin(_job(), _job_result(trials), {"hello-file__b": trace_id})

    assert MlflowClient().get_run(run_id).data.metrics["reward/mean"] == 1.0
    trace = mlflow.get_trace(trace_id)
    assert trace.info.assessments == []
    assert trace.info.tags["harbor.exception_type"] == "ApiRateLimitError"


def test_multiple_evals_prefix_per_eval_metrics():
    evals = {
        "a__m__d": SimpleNamespace(pass_at_k={1: 1.0}, metrics=[{"mean": 1.0}]),
        "b__m__bench@2.0": SimpleNamespace(pass_at_k={1: 0.0}, metrics=[{"mean": 0.0}]),
    }
    run_id = _run_plugin(_job(), _job_result([], evals=evals), {})

    metrics = MlflowClient().get_run(run_id).data.metrics
    assert metrics["a__m__d/pass_at_1"] == 1.0
    # "@" isn't allowed in metric names.
    assert metrics["b__m__bench_2.0/pass_at_1"] == 0.0
    assert metrics["a__m__d/mean"] == 1.0
    assert metrics["b__m__bench_2.0/mean"] == 0.0


@pytest.mark.parametrize(("env_value", "expected"), [("from-env", "from-env"), (None, "my-job")])
def test_experiment_name_fallbacks(monkeypatch, env_value, expected):
    if env_value:
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", env_value)
    else:
        monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    run_id = _run_plugin(_job(), _job_result([]), {}, experiment_name=None)

    experiment_id = MlflowClient().get_run(run_id).info.experiment_id
    assert mlflow.get_experiment(experiment_id).name == expected


@pytest.mark.parametrize("failing", ["create_run", "log_batch"])
def test_mlflow_errors_never_fail_the_job(failing, caplog):
    plugin = MlflowHarborPlugin(experiment_name="harbor")
    with mock.patch.object(MlflowClient, failing, side_effect=RuntimeError("boom")) as mock_failing:
        asyncio.run(plugin.on_job_start(_job()))
        asyncio.run(plugin.on_job_end(_job_result([])))

    mock_failing.assert_called_once()
    assert "Failed to" in caplog.text
    if plugin._run_id:
        status = MlflowClient().get_run(plugin._run_id).info.status
        assert status == RunStatus.to_string(RunStatus.FAILED)
