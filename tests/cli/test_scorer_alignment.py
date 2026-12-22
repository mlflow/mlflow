import json
from typing import Literal
from unittest import mock
from uuid import uuid4

import pytest
from click.testing import CliRunner
from sklearn.model_selection import train_test_split

import mlflow
from mlflow.cli.scorer_alignment import (
    _queue_traces_for_review,
    align_scorer,
    evaluate_scorer,
)
from mlflow.cli.scorers import commands
from mlflow.entities import AssessmentSource, Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai import label_schemas, review_queues
from mlflow.genai.databricks.review_queues import _client as review_client
from mlflow.genai.judges import make_judge, optimizers
from mlflow.genai.scorers import Safety, make_scorer_ensemble
from mlflow.mcp.server import fn_wrapper, get_input_schema
from mlflow.tracking._tracking_service.utils import _use_tracking_uri


@pytest.fixture
def experiment():
    return mlflow.set_experiment(f"scorer-align-{uuid4().hex}").experiment_id


@pytest.fixture
def model_calls(monkeypatch):
    calls = []

    def invoke_model(**kwargs):
        text = str(kwargs["prompt"])
        calls.append(text)
        if "BAD" in text:
            raise ValueError("scorer failed")
        return Feedback(name=kwargs["assessment_name"], value="no" if "REJECT" in text else " yes ")

    monkeypatch.setattr("mlflow.genai.judges.instructions_judge.invoke_judge_model", invoke_model)
    return calls


def _trace(index, *, human=None, code=None, tag=None):
    span = mlflow.start_span_no_context(
        name="request",
        inputs={"question": index},
        start_time_ns=1_700_000_000_000_000_000 + index * 1_000_000_000,
    )
    span.set_outputs(f"trace-{index}" if index != 2 else "BAD")
    span.end()
    for value, source in ((human, "HUMAN"), (code, "CODE")):
        if value is not None:
            mlflow.log_feedback(
                trace_id=span.trace_id,
                name="quality",
                value=value,
                source=AssessmentSource(source_type=source, source_id=f"{source}-reviewer"),
            )
    if tag:
        mlflow.set_trace_tag(span.trace_id, "group", tag)
    return span.trace_id


def _register_scorer(experiment_id, value_type=str):
    scorer = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }}",
        model="openai:/test",
        feedback_value_type=value_type,
    )
    return scorer.register(experiment_id=experiment_id)


class _IdentityOptimizer:
    calls = []
    candidate = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def align(self, scorer, traces):
        self.calls.append((self.kwargs, [trace.info.trace_id for trace in traces]))
        return self.candidate or scorer


@pytest.mark.parametrize(
    ("optimizer", "class_name", "model_key"),
    [
        ("memalign", "MemAlignOptimizer", "reflection_lm"),
        ("gepa", "GEPAAlignmentOptimizer", "model"),
        ("simba", "SIMBAAlignmentOptimizer", "model"),
    ],
)
@pytest.mark.parametrize("improves", [True, False])
def test_align_uses_labeled_traces_outside_recent_window(
    experiment, model_calls, monkeypatch, optimizer, class_name, model_key, improves
):
    _register_scorer(experiment)
    old = [_trace(i, human="YES", tag="keep") for i in range(3, 6)]
    excluded = _trace(6, human="YES", tag="other")
    recent = [_trace(i, tag="keep") for i in range(7, 10)]
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, class_name, _IdentityOptimizer)
    if not improves:
        candidate = make_judge(
            name="quality",
            instructions="REJECT {{ outputs }}",
            model="openai:/test",
            feedback_value_type=str,
        )
        monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(
        experiment_id=experiment,
        scorer_name="quality",
        max_traces=2,
        filter_string="tag.group = 'keep'",
        optimizer=optimizer,
        model="openai:/optimizer",
    )
    assert result["status"] == "aligned"
    kwargs, train_ids = _IdentityOptimizer.calls[-1]
    assert kwargs == {model_key: "openai:/optimizer"}
    assert len(train_ids) == 2
    assert set(train_ids) <= set(old)
    assert excluded not in train_ids
    assert not set(train_ids) & set(recent)
    assert result["baseline"]["agreement"] == 1
    assert result["aligned"]["agreement"] == (1 if improves else 0)
    assert ("kept" in result["message"]) is not improves
    assert not review_queues.list_review_queues(experiment_id=experiment)


def test_integer_literal_review_input(experiment, monkeypatch):
    _register_scorer(experiment, Literal[1, 2])
    _trace(3, human=1)
    result = align_scorer(experiment_id=experiment, scorer_name="quality")
    assert "No unlabeled traces" in result["message"]
    assert not review_queues.list_review_queues(experiment_id=experiment)
    trace_ids = {_trace(4), _trace(5)}
    assert (
        align_scorer(experiment_id=experiment, scorer_name="quality", max_traces=3)["status"]
        == "awaiting_labels"
    )
    schema = label_schemas.get_label_schema(name="quality", experiment_id=experiment)
    assert isinstance(schema.input, label_schemas.InputNumeric)
    queue = review_queues.get_review_queue(name="align-quality", experiment_id=experiment)
    assert {
        item.item_id for item in review_queues.list_review_queue_items(queue.queue_id)
    } == trace_ids
    monkeypatch.setattr(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        lambda **kwargs: Feedback(name=kwargs["assessment_name"], value=1),
    )
    assert (
        evaluate_scorer(experiment_id=experiment, scorer_name="quality", repeats=1)["agreement"]
        == 1
    )


def test_evaluate_caps_human_traces_and_counts_errors(experiment, model_calls):
    _register_scorer(experiment)
    _trace(1, human="YES")
    _trace(2, human="YES")
    _trace(3, human="YES")
    for index in range(4, 105):
        _trace(index, code="yes")
    summary = evaluate_scorer(
        experiment_id=experiment, scorer_name="quality", repeats=2, max_traces=2
    )
    assert summary["n_labeled"] == 2
    assert summary["n_scored"] == 2
    assert summary["n_errored"] == 2
    assert summary["agreement"] == 1
    assert summary["self_consistency"] == 1
    assert len(model_calls) == 4
    assert all("trace-3" in call or "BAD" in call for call in model_calls)


def test_evaluate_reports_all_failed_calls(experiment, model_calls):
    _register_scorer(experiment)
    _trace(2, human="yes")
    with pytest.raises(MlflowException, match="1 labeled, 0 scored, 2 errored"):
        evaluate_scorer(experiment_id=experiment, scorer_name="quality", repeats=2)
    assert len(model_calls) == 2


@pytest.mark.parametrize(
    ("command", "kwargs", "message"),
    [
        (align_scorer, {"max_traces": 1}, "max_traces must be at least 2"),
        (align_scorer, {"test_fraction": 0}, "test_fraction must be between 0 and 1"),
        (align_scorer, {"test_fraction": 1}, "test_fraction must be between 0 and 1"),
        (align_scorer, {"test_fraction": float("nan")}, "test_fraction must be between 0 and 1"),
        (evaluate_scorer, {"repeats": 0}, "repeats must be at least 1"),
        (evaluate_scorer, {"max_traces": 0}, "max_traces must be at least 1"),
    ],
)
def test_numeric_range_validation(command, kwargs, message):
    with pytest.raises(MlflowException, match=message):
        command(experiment_id="1", scorer_name="quality", **kwargs)


def test_non_llm_scorer_is_rejected_before_evaluation(experiment):
    ensemble = make_scorer_ensemble(
        name="quality", scorers=[Safety(model="openai:/test")], ensemble_fn="majority_vote"
    )
    ensemble.register(experiment_id=experiment)
    _trace(1, human="yes")
    before = len(mlflow.search_runs(experiment_ids=[experiment]))
    with pytest.raises(MlflowException, match="not an LLM scorer"):
        evaluate_scorer(experiment_id=experiment, scorer_name="quality")
    assert len(mlflow.search_runs(experiment_ids=[experiment])) == before


@pytest.mark.parametrize("value_type", [list[str], dict[str, str]])
@pytest.mark.parametrize("command", [align_scorer, evaluate_scorer])
def test_collection_feedback_types_are_rejected(experiment, value_type, command):
    _register_scorer(experiment, value_type)
    with pytest.raises(MlflowException, match="list or dict"):
        command(experiment_id=experiment, scorer_name="quality")


@pytest.mark.parametrize("output_format", ["table", "json"])
def test_cli_options_use_real_scorer_and_traces(
    experiment, model_calls, monkeypatch, output_format
):
    _register_scorer(experiment)
    trace_ids = [_trace(index, human="YES") for index in (3, 4, 5)]
    runner = CliRunner(catch_exceptions=False)
    args = (
        f"evaluate -x {experiment} -n quality --repeats 2 --max-traces 1 --output {output_format}"
    )
    result = runner.invoke(commands, args.split())
    assert result.exit_code == 0
    if output_format == "json":
        output = json.loads(result.stdout)
        assert (output["n_labeled"], output["n_scored"], output["n_errored"]) == (1, 2, 0)
    else:
        assert "n labeled" in result.stdout
        assert "n scored" in result.stdout
        assert "n errored" in result.stdout
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    args = (
        f"align -x {experiment} -n quality -m openai:/optimizer --optimizer memalign "
        f"--max-traces 2 --test-fraction 0.5 --seed 42 --output {output_format}"
    )
    result = runner.invoke(commands, args.split())
    assert result.exit_code == 0
    if output_format == "json":
        assert json.loads(result.stdout)["status"] == "aligned"
    else:
        assert "Test agreement" in result.stdout
        assert "Registered aligned scorer" in result.stdout
    assert _IdentityOptimizer.calls[-1][0] == {"reflection_lm": "openai:/optimizer"}
    expected_train, _ = train_test_split(sorted(trace_ids), test_size=0.5, random_state=42)
    assert _IdentityOptimizer.calls[-1][1] == expected_train


def test_mcp_numeric_options_with_real_scorer(experiment, model_calls, monkeypatch):
    _register_scorer(experiment)
    for index in (3, 4, 5):
        _trace(index, human="yes")
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    align_command = commands.commands["align"]
    align_schema = get_input_schema(align_command.params)["properties"]
    assert align_schema["max_traces"]["type"] == "integer"
    assert align_schema["test_fraction"]["type"] == "number"
    result = fn_wrapper(align_command)(
        experiment_id=experiment, scorer_name="quality", max_traces=2, test_fraction=0.5
    )
    assert "Registered aligned scorer" in result
    evaluate_command = commands.commands["evaluate"]
    evaluate_schema = get_input_schema(evaluate_command.params)["properties"]
    assert evaluate_schema["repeats"]["type"] == "integer"
    assert evaluate_schema["max_traces"]["type"] == "integer"
    result = fn_wrapper(evaluate_command)(
        experiment_id=experiment, scorer_name="quality", repeats=2, max_traces=1
    )
    assert "n labeled" in result
    assert "n errored" in result


@pytest.mark.parametrize(
    ("value_type", "input_field", "input_value"),
    [
        (bool, "pass_fail", {}),
        (Literal[1, 2], "numeric", {}),
    ],
)
def test_databricks_queue_at_http_boundary(
    experiment, monkeypatch, value_type, input_field, input_value
):
    trace_id = _trace(3)
    trace = mlflow.get_trace(trace_id)
    experiment_path = f"experiments/{experiment}"
    question = {
        "name": f"{experiment_path}/reviewQuestions/q1",
        "title": "quality",
        "type": "FEEDBACK",
    }
    question[input_field] = input_value
    queue = {
        "name": f"{experiment_path}/reviewQueues/rq1",
        "display_name": "align-quality",
        "queue_type": "CUSTOM",
    }
    responses = [{"review_questions": []}, question, {"review_queues": []}, queue, {}, queue]
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.com")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy")
    with (
        _use_tracking_uri("databricks"),
        mock.patch.object(review_client, "call", side_effect=responses) as call,
        mock.patch.object(
            review_client, "call_api", return_value={"userName": "reviewer@example.com"}
        ),
    ):
        url = _queue_traces_for_review(experiment, "quality", [trace], value_type)
    assert "rq1" in url
    assert call.call_args_list[1].kwargs["json"][input_field] == input_value
    items = call.call_args_list[4].kwargs["json"]["requests"]
    assert [item["review_queue_item"]["v4_trace"]["trace_id"] for item in items] == [trace_id]
