import itertools
import json
import threading
from types import SimpleNamespace
from typing import Literal
from unittest import mock
from uuid import uuid4

import pandas as pd
import pytest
from click.testing import CliRunner

import mlflow
from mlflow.cli.scorer_alignment import (
    _is_test_trace,
    _labeled_traces,
    _queue_traces_for_review,
    _review_input,
    align_scorer,
    evaluate_scorer,
)
from mlflow.cli.scorers import commands
from mlflow.entities import AssessmentSource, Feedback
from mlflow.environment_variables import MLFLOW_SEARCH_TRACES_MAX_THREADS
from mlflow.exceptions import MlflowException
from mlflow.genai import label_schemas, review_queues
from mlflow.genai.databricks import review_queues as db_review_queues
from mlflow.genai.databricks.review_queues import _client as review_client
from mlflow.genai.judges import make_judge, optimizers
from mlflow.genai.scorers import Safety, get_scorer, make_scorer_ensemble
from mlflow.mcp.server import fn_wrapper, get_input_schema
from mlflow.protos.databricks_pb2 import (
    ALREADY_EXISTS,
    INVALID_PARAMETER_VALUE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
)
from mlflow.store.entities import PagedList
from mlflow.tracking import MlflowClient
from mlflow.tracking._tracking_service.utils import _use_tracking_uri
from mlflow.utils import get_results_from_paginated_fn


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


def _register_scorer(experiment_id, value_type=str, instructions="Evaluate {{ outputs }}"):
    scorer = make_judge(
        name="quality",
        instructions=instructions,
        model="openai:/test",
        feedback_value_type=value_type,
    )
    return scorer.register(experiment_id=experiment_id)


def _test_side(trace_ids: list[str], *, seed: int, test_fraction: float) -> set[str]:
    return {
        trace_id
        for trace_id in trace_ids
        if _is_test_trace(trace_id=trace_id, seed=seed, test_fraction=test_fraction)
    }


def _seed_splitting(*trace_groups: list[str], test_fraction: float = 0.3, min_test: int = 1) -> int:
    # Trace IDs are random per run, so find a seed that leaves traces on both sides.
    return next(
        seed
        for seed in range(100)
        if all(
            min_test <= len(_test_side(group, seed=seed, test_fraction=test_fraction)) < len(group)
            for group in trace_groups
        )
    )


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
@pytest.mark.parametrize(
    ("baseline_text", "candidate_text", "registered"),
    [
        ("REJECT {{ outputs }}", "Evaluate {{ outputs }}", True),
        ("Evaluate {{ outputs }}", "REJECT {{ outputs }}", False),
        ("Evaluate {{ outputs }}", None, False),
        ("Evaluate {{ outputs }}", "Check {{ outputs }}", False),
    ],
)
def test_align_uses_labeled_traces_outside_recent_window(
    experiment,
    model_calls,
    monkeypatch,
    optimizer,
    class_name,
    model_key,
    baseline_text,
    candidate_text,
    registered,
):
    _register_scorer(experiment, instructions=baseline_text)
    old = [_trace(i, human="YES", tag="keep") for i in range(3, 33)]
    excluded = _trace(33, human="YES", tag="other")
    recent = [_trace(i, tag="keep") for i in range(34, 37)]
    seed = _seed_splitting(old, min_test=10)
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, class_name, _IdentityOptimizer)
    if candidate_text:
        candidate = make_judge(
            name="quality",
            instructions=candidate_text,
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
        seed=seed,
    )
    assert result["status"] == "aligned"
    kwargs, train_ids = _IdentityOptimizer.calls[-1]
    assert kwargs == {model_key: "openai:/optimizer"}
    assert train_ids == sorted(set(old) - _test_side(old, seed=seed, test_fraction=0.3))
    assert set(train_ids) <= set(old)
    assert excluded not in train_ids
    assert not set(train_ids) & set(recent)
    assert result["baseline"]["agreement"] == (0 if registered else 1)
    assert result["aligned"]["agreement"] == (0 if "REJECT" in (candidate_text or "") else 1)
    assert ("kept" in result["message"]) is not registered
    current = get_scorer(name="quality", experiment_id=experiment)
    assert current.instructions == (candidate_text if registered else baseline_text)
    assert not review_queues.list_review_queues(experiment_id=experiment)


def test_labeled_traces_fall_back_when_server_rejects_feedback_filter(experiment, monkeypatch):
    _register_scorer(experiment)
    labeled = {_trace(i, human="YES", tag="keep") for i in range(3, 6)}
    _trace(6, tag="keep")
    _trace(7, human="YES", tag="other")
    search = MlflowClient.search_traces
    filters = []

    def reject_feedback_filter(self, *args, **kwargs):
        filters.append((kwargs["filter_string"], kwargs["include_spans"]))
        if "feedback." in kwargs["filter_string"]:
            raise MlflowException("Invalid table name feedback", INVALID_PARAMETER_VALUE)
        return search(self, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "search_traces", reject_feedback_filter)
    traces = _labeled_traces(
        experiment_id=experiment, scorer_name="quality", filter_string="tag.group = 'keep'"
    )
    assert {t.info.trace_id for t in traces} == labeled
    assert all(t.data.spans for t in traces)
    assert filters == [
        ("feedback.`quality` IS NOT NULL AND tag.group = 'keep'", True),
        ("tag.group = 'keep'", False),
    ]


def test_labeled_traces_fallback_loads_spans_in_parallel(experiment, monkeypatch):
    _register_scorer(experiment)
    expected = [_trace(i, human="YES") for i in range(3, 9)]
    search = MlflowClient.search_traces
    get_trace = MlflowClient.get_trace
    workers = 3
    barrier = threading.Barrier(workers, timeout=10)
    lock = threading.Lock()
    running = []

    def reject_feedback_filter(self, *args, **kwargs):
        if "feedback." in (kwargs["filter_string"] or ""):
            raise MlflowException("Invalid table name feedback", INVALID_PARAMETER_VALUE)
        return search(self, *args, **kwargs)

    def get_trace_concurrently(self, *args, **kwargs):
        with lock:
            running.append(threading.get_ident())
        barrier.wait()  # a sequential loop never gets enough callers and times out
        return get_trace(self, *args, **kwargs)

    monkeypatch.setenv(MLFLOW_SEARCH_TRACES_MAX_THREADS.name, str(workers))
    monkeypatch.setattr(MlflowClient, "search_traces", reject_feedback_filter)
    monkeypatch.setattr(MlflowClient, "get_trace", get_trace_concurrently)
    traces = _labeled_traces(experiment_id=experiment, scorer_name="quality")
    assert [t.info.trace_id for t in traces] == expected[::-1]
    assert all(t.data.spans for t in traces)
    assert len(set(running)) == workers


def test_labeled_traces_request_only_the_page_size_from_the_server_filter(experiment, monkeypatch):
    _register_scorer(experiment)
    for index in range(3, 13):
        _trace(index, human="YES", tag="keep")
    search = MlflowClient.search_traces
    page_sizes = []

    def record_page_size(self, *args, **kwargs):
        page_sizes.append(kwargs["max_results"])
        return search(self, *args, **kwargs)

    monkeypatch.setattr(MlflowClient, "search_traces", record_page_size)
    traces = _labeled_traces(experiment_id=experiment, scorer_name="quality", max_traces=4)
    assert len(traces) == 4
    assert all(t.data.spans for t in traces)
    assert page_sizes == [4]


def test_labeled_traces_reraise_other_search_errors(experiment, monkeypatch):
    monkeypatch.setattr(
        MlflowClient, "search_traces", mock.Mock(side_effect=MlflowException("boom"))
    )
    with pytest.raises(MlflowException, match="boom"):
        _labeled_traces(experiment_id=experiment, scorer_name="quality")


def test_align_requires_ten_test_traces(experiment, model_calls, monkeypatch):
    _register_scorer(experiment)
    trace_ids = [_trace(index, human="yes") for index in range(3, 33)]
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    nine_test = next(
        seed for seed in range(100) if len(_test_side(trace_ids, seed=seed, test_fraction=0.3)) == 9
    )
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=nine_test)
    assert result["status"] == "awaiting_labels"
    assert "30 labeled traces found; need 1 train and 10 test traces" in result["message"]
    assert "All matching traces are labeled" in result["message"]
    assert "--max-traces" not in result["message"]
    assert not _IdentityOptimizer.calls
    ten_test = next(
        seed
        for seed in range(100)
        if len(_test_side(trace_ids, seed=seed, test_fraction=0.3)) >= 10
    )
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=ten_test)
    assert result["status"] == "aligned"


def test_align_rejects_experiment_with_no_traces(experiment):
    _register_scorer(experiment)

    with pytest.raises(MlflowException, match="No traces found in experiment"):
        align_scorer(experiment_id=experiment, scorer_name="quality")


@pytest.mark.parametrize(
    ("command", "error_message"),
    [("align", "No traces found in experiment"), ("evaluate", "No human feedback")],
)
def test_cli_commands_render_mlflow_errors_without_tracebacks(experiment, command, error_message):
    _register_scorer(experiment)
    result = CliRunner().invoke(commands, [command, "-x", experiment, "-n", "quality"])

    assert result.exit_code != 0
    assert error_message in result.output
    assert "Traceback" not in result.output


def test_split_keeps_traces_on_same_side_when_labels_are_added(
    experiment, model_calls, monkeypatch
):
    monkeypatch.setattr("mlflow.cli.scorer_alignment._MIN_TEST_TRACES", 1)
    _register_scorer(experiment)
    first = [_trace(index, human="YES") for index in range(3, 13)]
    later = [_trace(index) for index in range(13, 23)]
    seed = _seed_splitting(first, first + later)
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    first_train = set(_IdentityOptimizer.calls[-1][1])
    for trace_id in later:
        mlflow.log_feedback(
            trace_id=trace_id,
            name="quality",
            value="YES",
            source=AssessmentSource(source_type="HUMAN", source_id="HUMAN-reviewer"),
        )
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    later_train = set(_IdentityOptimizer.calls[-1][1])
    first_test = set(first) - first_train
    assert first_train <= later_train
    assert not first_test & later_train


def test_integer_literal_review_input(experiment, monkeypatch):
    _register_scorer(experiment, Literal[1, 2])
    _trace(3, human=1)
    result = align_scorer(experiment_id=experiment, scorer_name="quality")
    assert "All matching traces are labeled" in result["message"]
    assert not review_queues.list_review_queues(experiment_id=experiment)
    trace_ids = {_trace(4), _trace(5)}
    assert (
        align_scorer(experiment_id=experiment, scorer_name="quality", max_traces=3)["status"]
        == "awaiting_labels"
    )
    schema = label_schemas.get_label_schema(name="quality", experiment_id=experiment)
    assert isinstance(schema.input, label_schemas.InputNumeric)
    assert (schema.input.min_value, schema.input.max_value) == (1, 2)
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


def test_align_queues_more_traces_than_one_add_request(experiment):
    _register_scorer(experiment)
    trace_ids = {_trace(index) for index in range(130)}
    result = align_scorer(experiment_id=experiment, scorer_name="quality", max_traces=130)
    assert result["status"] == "awaiting_labels"
    queue = review_queues.get_review_queue(name="align-quality", experiment_id=experiment)
    items = get_results_from_paginated_fn(
        lambda limit, token: review_queues.list_review_queue_items(
            queue.queue_id, max_results=limit, page_token=token
        ),
        100,
    )
    assert {item.item_id for item in items} == trace_ids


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


def test_evaluate_reports_results_that_were_not_read_back(experiment, monkeypatch):
    _register_scorer(experiment)
    _trace(1, human="yes")
    _trace(2, human="yes")
    empty = pd.DataFrame({"trace_id": ["t"], "assessments": [[]]})
    monkeypatch.setattr(
        "mlflow.cli.scorer_alignment.evaluate",
        lambda **kwargs: mock.Mock(result_df=empty, run_id="run"),
    )
    with pytest.raises(MlflowException, match="2 labeled, 0 scored, 0 errored, 4 with no result"):
        evaluate_scorer(experiment_id=experiment, scorer_name="quality", repeats=2)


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


def test_aligned_scorer_with_more_errors_is_not_registered(experiment, monkeypatch):
    monkeypatch.setattr("mlflow.cli.scorer_alignment._MIN_TEST_TRACES", 1)
    _register_scorer(experiment)
    trace_ids = [_trace(index, human="YES") for index in range(3, 13)]
    seed = _seed_splitting(trace_ids, min_test=2)
    failures = itertools.count()

    def invoke_model(**kwargs):
        # Only the candidate's prompt carries FLAKY, and only its first call fails.
        if "FLAKY" in str(kwargs["prompt"]) and next(failures) == 0:
            raise ValueError("scorer failed")
        return Feedback(name=kwargs["assessment_name"], value=" yes ")

    monkeypatch.setattr("mlflow.genai.judges.instructions_judge.invoke_judge_model", invoke_model)
    candidate = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }} FLAKY",
        model="openai:/test",
        feedback_value_type=str,
    )
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    assert result["baseline"]["n_errored"] == 0
    assert result["aligned"]["n_errored"] == 1
    assert result["aligned"]["agreement"] == result["baseline"]["agreement"] == 1
    assert result["message"] == (
        "Baseline scorer 'quality' was kept; aligned scorer errored on more test traces."
    )
    current = get_scorer(name="quality", experiment_id=experiment)
    assert current.instructions == "Evaluate {{ outputs }}"


def test_candidate_erroring_on_every_test_trace_is_kept(experiment, monkeypatch):
    _register_scorer(experiment)
    trace_ids = [_trace(index, human="YES") for index in range(3, 33)]
    seed = _seed_splitting(trace_ids, min_test=10)
    test_count = len(_test_side(trace_ids, seed=seed, test_fraction=0.3))

    def invoke_model(**kwargs):
        if "FLAKY" in str(kwargs["prompt"]):
            raise ValueError("scorer failed")
        return Feedback(name=kwargs["assessment_name"], value=" yes ")

    monkeypatch.setattr("mlflow.genai.judges.instructions_judge.invoke_judge_model", invoke_model)
    candidate = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }} FLAKY",
        model="openai:/test",
        feedback_value_type=str,
    )
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    assert result["baseline"]["agreement"] == 1
    assert result["aligned"]["n_errored"] == test_count
    assert "agreement" not in result["aligned"]
    assert result["p_value"] is None
    assert result["message"] == (
        "Baseline scorer 'quality' was kept; aligned scorer errored on more test traces."
    )
    assert get_scorer(name="quality", experiment_id=experiment).instructions == (
        "Evaluate {{ outputs }}"
    )

    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    runner = CliRunner(catch_exceptions=False)
    args = f"align -x {experiment} -n quality --seed {seed}"
    result = runner.invoke(commands, args.split())
    assert result.exit_code == 0
    assert "n/a" in result.stdout
    assert "errored on more test traces" in result.stdout


def test_significant_improvement_registers(experiment, model_calls, monkeypatch):
    _register_scorer(experiment, instructions="REJECT {{ outputs }}")
    trace_ids = [_trace(index, human="YES") for index in range(3, 33)]
    seed = _seed_splitting(trace_ids, min_test=10)
    candidate = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }}",
        model="openai:/test",
        feedback_value_type=str,
    )
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    assert result["message"] == "Registered aligned scorer 'quality' as a new version."
    assert result["p_value"] < 0.05
    assert get_scorer(name="quality", experiment_id=experiment).instructions == (
        "Evaluate {{ outputs }}"
    )


def test_one_trace_improvement_is_not_registered(experiment, monkeypatch):
    _register_scorer(experiment, instructions="REJECT {{ outputs }}")
    # Indices are two digits so that "trace-N" matches exactly one trace in the prompts.
    trace_ids = [_trace(index, human="YES") for index in range(10, 40)]
    seed = _seed_splitting(trace_ids, min_test=10)
    test_ids = _test_side(trace_ids, seed=seed, test_fraction=0.3)
    lucky = next(index for index, trace_id in zip(range(10, 40), trace_ids) if trace_id in test_ids)

    def invoke_model(**kwargs):
        text = str(kwargs["prompt"])
        verdict = "yes" if "REJECT" not in text and f"trace-{lucky}" in text else "no"
        return Feedback(name=kwargs["assessment_name"], value=verdict)

    monkeypatch.setattr("mlflow.genai.judges.instructions_judge.invoke_judge_model", invoke_model)
    candidate = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }}",
        model="openai:/test",
        feedback_value_type=str,
    )
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    assert result["aligned"]["agreement"] - result["baseline"]["agreement"] == pytest.approx(
        1 / len(test_ids)
    )
    assert result["p_value"] > 0.05
    assert result["message"] == (
        "Baseline scorer 'quality' was kept; aligned scorer was not significantly better "
        f"on {len(test_ids)} test traces."
    )
    assert get_scorer(name="quality", experiment_id=experiment).instructions == (
        "REJECT {{ outputs }}"
    )


def test_numeric_scorer_with_worse_error_is_not_registered(experiment, monkeypatch):
    _register_scorer(experiment, value_type=int)
    # Indices are two digits so that "trace-N" matches exactly one trace in the prompts.
    trace_ids = [_trace(index, human=5) for index in range(10, 40)]
    seed = _seed_splitting(trace_ids, min_test=10)
    test_ids = _test_side(trace_ids, seed=seed, test_fraction=0.3)
    exact = [
        f"trace-{index}"
        for index, trace_id in zip(range(10, 40), trace_ids)
        if trace_id in test_ids
    ][:2]

    def invoke_model(**kwargs):
        text = str(kwargs["prompt"])
        if "CANDIDATE" not in text:
            value = 4
        else:
            value = 5 if any(output in text for output in exact) else 9
        return Feedback(name=kwargs["assessment_name"], value=value)

    monkeypatch.setattr("mlflow.genai.judges.instructions_judge.invoke_judge_model", invoke_model)
    candidate = make_judge(
        name="quality",
        instructions="Evaluate {{ outputs }} CANDIDATE",
        model="openai:/test",
        feedback_value_type=int,
    )
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    monkeypatch.setattr(_IdentityOptimizer, "candidate", candidate)
    result = align_scorer(experiment_id=experiment, scorer_name="quality", seed=seed)
    assert result["status"] == "aligned"
    assert result["aligned"]["agreement"] > result["baseline"]["agreement"]
    assert result["aligned"]["mae"] > result["baseline"]["mae"]
    assert result["message"] == (
        "Baseline scorer 'quality' was kept; aligned scorer was not significantly better "
        f"on {len(test_ids)} test traces."
    )
    assert get_scorer(name="quality", experiment_id=experiment).instructions == (
        "Evaluate {{ outputs }}"
    )


@pytest.mark.parametrize("command", [align_scorer, evaluate_scorer])
def test_session_level_scorer_is_rejected(experiment, command):
    make_judge(
        name="quality",
        instructions="Evaluate {{ conversation }}",
        model="openai:/test",
        feedback_value_type=str,
    ).register(experiment_id=experiment)
    with pytest.raises(MlflowException, match="session-level scorer, which is not supported"):
        command(experiment_id=experiment, scorer_name="quality")


@pytest.mark.parametrize("optimizer", ["gepa", "simba"])
def test_embedding_model_is_memalign_only(optimizer):
    with pytest.raises(MlflowException, match="only supported by the memalign optimizer"):
        align_scorer(
            experiment_id="1",
            scorer_name="quality",
            optimizer=optimizer,
            embedding_model="openai:/text-embedding-3-small",
        )


@pytest.mark.parametrize(
    ("value_type", "input_type"),
    [
        (bool | None, label_schemas.InputPassFail),
        (int | None, label_schemas.InputNumeric),
    ],
)
def test_optional_feedback_types_use_inner_type(value_type, input_type):
    assert isinstance(_review_input(value_type, label_schemas), input_type)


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
    monkeypatch.setattr("mlflow.cli.scorer_alignment._MIN_TEST_TRACES", 1)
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
        assert "agreement ci" in result.stdout
        assert "1.000-1.000" in result.stdout
    _IdentityOptimizer.calls.clear()
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    seed = _seed_splitting(trace_ids, test_fraction=0.5)
    args = (
        f"align -x {experiment} -n quality -m openai:/optimizer "
        "--embedding-model openai:/text-embedding-3-small --optimizer memalign "
        f"--max-traces 2 --test-fraction 0.5 --seed {seed} --output {output_format}"
    )
    result = runner.invoke(commands, args.split())
    assert result.exit_code == 0
    if output_format == "json":
        assert json.loads(result.stdout)["status"] == "aligned"
    else:
        assert "Test agreement" in result.stdout
        assert "Errors" in result.stdout
        assert "was kept" in result.stdout
    assert _IdentityOptimizer.calls[-1][0] == {
        "reflection_lm": "openai:/optimizer",
        "embedding_model": "openai:/text-embedding-3-small",
    }
    expected_train = sorted(set(trace_ids) - _test_side(trace_ids, seed=seed, test_fraction=0.5))
    assert _IdentityOptimizer.calls[-1][1] == expected_train


def test_mcp_numeric_options_with_real_scorer(experiment, model_calls, monkeypatch):
    monkeypatch.setattr("mlflow.cli.scorer_alignment._MIN_TEST_TRACES", 1)
    _register_scorer(experiment)
    trace_ids = [_trace(index, human="yes") for index in (3, 4, 5)]
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", _IdentityOptimizer)
    align_command = commands.commands["align"]
    align_schema = get_input_schema(align_command.params)["properties"]
    assert align_schema["max_traces"]["type"] == "integer"
    assert align_schema["test_fraction"]["type"] == "number"
    result = fn_wrapper(align_command)(
        experiment_id=experiment,
        scorer_name="quality",
        max_traces=2,
        test_fraction=0.5,
        seed=_seed_splitting(trace_ids, test_fraction=0.5),
        output="json",
    )
    assert json.loads(result)["status"] == "aligned"
    evaluate_command = commands.commands["evaluate"]
    evaluate_schema = get_input_schema(evaluate_command.params)["properties"]
    assert evaluate_schema["repeats"]["type"] == "integer"
    assert evaluate_schema["max_traces"]["type"] == "integer"
    result = fn_wrapper(evaluate_command)(
        experiment_id=experiment, scorer_name="quality", repeats=2, max_traces=1, output="json"
    )
    summary = json.loads(result)
    assert summary["n_labeled"] == 1
    assert summary["n_errored"] == 0


@pytest.mark.parametrize(
    ("value_type", "input_field", "input_value"),
    [
        (bool, "pass_fail", {"positive_label": "Pass", "negative_label": "Fail"}),
        (Literal[1, 2], "numeric", {"min_value": 1, "max_value": 2}),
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
    responses = [
        {"review_questions": []},
        question,
        {"review_questions": [question]},
        {"review_queues": []},
        queue,
        {},
        queue,
    ]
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
    items = call.call_args_list[5].kwargs["json"]["requests"]
    assert [item["review_queue_item"]["v4_trace"]["trace_id"] for item in items] == [trace_id]


def _db_question(question_id, *, create_time_ms):
    return db_review_queues.ReviewQuestion(
        question_id=question_id,
        experiment_id="1",
        title="quality",
        type=db_review_queues.QuestionType.FEEDBACK,
        input=db_review_queues.InputText(),
        create_time_ms=create_time_ms,
    )


def _db_queue():
    return db_review_queues.ReviewQueue(
        queue_id="rq1",
        experiment_id="1",
        display_name="align-quality",
        queue_type=db_review_queues.ReviewQueueType.CUSTOM,
    )


@pytest.fixture
def databricks_review_api(monkeypatch):
    api = mock.Mock()
    for name in [
        "list_review_questions",
        "create_review_question",
        "delete_review_question",
        "list_review_queues",
        "create_review_queue",
        "add_review_queue_items",
    ]:
        monkeypatch.setattr(db_review_queues, name, getattr(api, name))
    monkeypatch.setattr(db_review_queues.ReviewQueue, "url", "https://queue")
    with _use_tracking_uri("databricks"):
        yield api


def test_databricks_queue_reuses_the_oldest_of_duplicate_questions(databricks_review_api):
    api = databricks_review_api
    api.list_review_questions.return_value = PagedList(
        [_db_question("q2", create_time_ms=2), _db_question("q1", create_time_ms=1)], None
    )
    api.list_review_queues.return_value = PagedList([], None)
    api.create_review_queue.return_value = _db_queue()
    _queue_traces_for_review("1", "quality", [], str)
    api.create_review_question.assert_not_called()
    api.delete_review_question.assert_not_called()
    assert api.create_review_queue.call_args.kwargs["question_ids"] == ["q1"]


def test_databricks_queue_keeps_the_oldest_question_when_runs_race(databricks_review_api):
    api = databricks_review_api
    ours = _db_question("q2", create_time_ms=2)
    other = _db_question("q1", create_time_ms=1)
    api.list_review_questions.side_effect = [PagedList([], None), PagedList([ours, other], None)]
    api.create_review_question.return_value = ours
    api.list_review_queues.return_value = PagedList([], None)
    api.create_review_queue.return_value = _db_queue()
    _queue_traces_for_review("1", "quality", [], str)
    api.delete_review_question.assert_not_called()
    assert api.create_review_queue.call_args.kwargs["question_ids"] == ["q1"]


def test_databricks_queue_keeps_our_question_when_it_is_the_oldest(databricks_review_api):
    api = databricks_review_api
    ours = _db_question("q1", create_time_ms=1)
    api.list_review_questions.side_effect = [
        PagedList([], None),
        PagedList([_db_question("q2", create_time_ms=2), ours], None),
    ]
    api.create_review_question.return_value = ours
    api.list_review_queues.return_value = PagedList([], None)
    api.create_review_queue.return_value = _db_queue()
    _queue_traces_for_review("1", "quality", [], str)
    api.delete_review_question.assert_not_called()
    assert api.create_review_queue.call_args.kwargs["question_ids"] == ["q1"]


def test_databricks_queue_reuses_the_queue_a_parallel_run_created(databricks_review_api):
    api = databricks_review_api
    api.list_review_questions.return_value = PagedList([_db_question("q1", create_time_ms=1)], None)
    api.list_review_queues.side_effect = [PagedList([], None), PagedList([_db_queue()], None)]
    api.create_review_queue.side_effect = MlflowException("queue exists", error_code=ALREADY_EXISTS)
    assert _queue_traces_for_review("1", "quality", [], str) == "https://queue"
    assert api.add_review_queue_items.call_args.args == ("1", "rq1")


def test_databricks_queue_reraises_other_queue_errors(databricks_review_api):
    api = databricks_review_api
    api.list_review_questions.return_value = PagedList([_db_question("q1", create_time_ms=1)], None)
    api.list_review_queues.return_value = PagedList([], None)
    api.create_review_queue.side_effect = MlflowException("boom")
    with pytest.raises(MlflowException, match="boom"):
        _queue_traces_for_review("1", "quality", [], str)


def _missing():
    return MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)


def test_oss_queue_reuses_the_queue_a_parallel_run_created(monkeypatch):
    queue = SimpleNamespace(queue_id="rq1")
    monkeypatch.setattr(
        label_schemas, "get_label_schema", mock.Mock(return_value=SimpleNamespace(schema_id="s1"))
    )
    monkeypatch.setattr(
        review_queues, "get_review_queue", mock.Mock(side_effect=[_missing(), queue])
    )
    create_queue = mock.Mock(
        side_effect=MlflowException("exists", error_code=RESOURCE_ALREADY_EXISTS)
    )
    monkeypatch.setattr(review_queues, "create_review_queue", create_queue)
    assert "(rq1)" in _queue_traces_for_review("1", "quality", [], str)
    create_queue.assert_called_once()


def test_oss_queue_reuses_the_label_schema_a_parallel_run_created(monkeypatch):
    queue = SimpleNamespace(queue_id="rq1")
    monkeypatch.setattr(
        label_schemas,
        "get_label_schema",
        mock.Mock(side_effect=[_missing(), SimpleNamespace(schema_id="s1")]),
    )
    monkeypatch.setattr(
        label_schemas,
        "create_label_schema",
        mock.Mock(side_effect=MlflowException("exists", error_code=RESOURCE_ALREADY_EXISTS)),
    )
    monkeypatch.setattr(
        review_queues, "get_review_queue", mock.Mock(side_effect=[_missing(), queue])
    )
    create_queue = mock.Mock(return_value=queue)
    monkeypatch.setattr(review_queues, "create_review_queue", create_queue)
    _queue_traces_for_review("1", "quality", [], str)
    assert create_queue.call_args.kwargs["schema_ids"] == ["s1"]


def test_oss_queue_reraises_other_queue_errors(monkeypatch):
    monkeypatch.setattr(
        label_schemas, "get_label_schema", mock.Mock(return_value=SimpleNamespace(schema_id="s1"))
    )
    monkeypatch.setattr(review_queues, "get_review_queue", mock.Mock(side_effect=_missing()))
    monkeypatch.setattr(
        review_queues, "create_review_queue", mock.Mock(side_effect=MlflowException("boom"))
    )
    with pytest.raises(MlflowException, match="boom"):
        _queue_traces_for_review("1", "quality", [], str)
