from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock

import pytest

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.align import _queue_traces_for_review, align_judge
from mlflow.genai.judges.base import Judge
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.store.entities.paged_list import PagedList


def _trace(trace_id):
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id, assessments=[]))


@pytest.mark.parametrize("value_type", [bool, float, Literal["yes", "no"]])
def test_oss_review_queue_reuses_question_and_queue(value_type):
    experiment = mlflow.set_experiment(f"queue-{value_type}")
    with mlflow.start_span(name="request") as span:
        span.set_inputs({"question": "hello"})
        span.set_outputs("hello")
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
    first = _queue_traces_for_review(experiment.experiment_id, "judge", traces, value_type, None)
    second = _queue_traces_for_review(experiment.experiment_id, "judge", traces, value_type, None)
    assert first == second
    from mlflow.genai import label_schemas, review_queues

    schema = label_schemas.get_label_schema(name="judge", experiment_id=experiment.experiment_id)
    queue = review_queues.get_review_queue(
        name="align-judge", experiment_id=experiment.experiment_id
    )
    assert queue.schema_ids == [schema.schema_id]
    assert [item.item_id for item in review_queues.list_review_queue_items(queue.queue_id)] == [
        traces[0].info.trace_id
    ]


def test_oss_existing_empty_queue_gets_question():
    from mlflow.genai import label_schemas, review_queues

    experiment = mlflow.set_experiment("existing-review-queue")
    queue = review_queues.create_review_queue(
        "align-judge", queue_type="custom", experiment_id=experiment.experiment_id
    )
    with mlflow.start_span(name="request"):
        pass
    traces = mlflow.search_traces(locations=[experiment.experiment_id], return_type="list")
    _queue_traces_for_review(experiment.experiment_id, "judge", traces, bool, None)
    question = label_schemas.get_label_schema(name="judge", experiment_id=experiment.experiment_id)
    assert review_queues.get_review_queue(queue.queue_id).schema_ids == [question.schema_id]


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("value_type", [bool, float, Literal["yes", "no"]])
def test_databricks_review_queue(existing, value_type, monkeypatch):
    from mlflow.genai.databricks import review_queues as rq

    monkeypatch.setattr("mlflow.genai.judges.alignment.align.is_databricks_uri", lambda uri: True)
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align.get_tracking_uri", lambda: "databricks"
    )
    input_type = (
        rq.InputPassFail()
        if value_type is bool
        else rq.InputNumeric()
        if value_type is float
        else rq.InputCategorical(options=["yes", "no"])
    )
    question = SimpleNamespace(question_id="question-1", input=input_type, type="FEEDBACK")
    queue = SimpleNamespace(
        queue_id="queue-1", display_name="align-judge", url="https://example.com/queue"
    )
    get_question = MagicMock(return_value=question)
    if not existing:
        get_question.side_effect = MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
    create_question = MagicMock(return_value=question)
    create_queue = MagicMock(return_value=queue)
    add = MagicMock()
    monkeypatch.setattr(rq, "get_review_question", get_question)
    monkeypatch.setattr(rq, "create_review_question", create_question)
    monkeypatch.setattr(rq, "create_review_queue", create_queue)
    monkeypatch.setattr(
        rq, "list_review_queues", lambda *a, **kw: PagedList([queue] if existing else [], None)
    )
    monkeypatch.setattr(rq, "resolve_effective_review_questions", lambda *a: [question])
    monkeypatch.setattr(rq, "add_review_queue_items", add)
    assert _queue_traces_for_review("1", "judge", [_trace("tr-1")], value_type, None) == queue.url
    if existing:
        create_question.assert_not_called()
        create_queue.assert_not_called()
    else:
        create_question.assert_called_once_with(
            "1", title="judge", type="FEEDBACK", input=input_type
        )
        create_queue.assert_called_once_with("1", "align-judge", question_ids=["question-1"])
    add.assert_called_once_with("1", "queue-1", trace_ids=["tr-1"])


@pytest.mark.parametrize(
    ("optimizer_name", "class_name", "model_key"),
    [
        ("memalign", "MemAlignOptimizer", "reflection_lm"),
        ("gepa", "GEPAAlignmentOptimizer", "model"),
        ("simba", "SIMBAAlignmentOptimizer", "model"),
    ],
)
@pytest.mark.parametrize("model", [None, "openai:/gpt-4"])
@pytest.mark.parametrize(
    ("baseline", "candidate", "registered"), [(0.5, 0.4, False), (0.5, 0.5, True), (0.5, 0.6, True)]
)
def test_align_uses_optimizer_and_registers_only_nonregressing(
    optimizer_name, class_name, model_key, model, baseline, candidate, registered, monkeypatch
):
    from mlflow.genai.judges import optimizers

    judge = MagicMock(spec=Judge)
    judge.name = "judge"
    judge.feedback_value_type = bool
    aligned = MagicMock(spec=Judge)
    aligned.name = "judge"
    judge.align.return_value = aligned
    optimizer_class = MagicMock()
    optimizer_class.get_min_traces_required.return_value = 10
    monkeypatch.setattr(optimizers, class_name, optimizer_class)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.get_scorer", lambda **kw: judge)
    traces = [_trace(f"tr-{i:02}") for i in range(20)]
    search = MagicMock(return_value=traces)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.search_traces", search)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align._label", lambda *args: True)

    def evaluate(scorer, test):
        return {
            "agreement": baseline if scorer is judge else candidate,
            "_trace_ids": sorted(t.info.trace_id for t in test),
        }

    monkeypatch.setattr("mlflow.genai.judges.alignment.align._evaluate_traces", evaluate)
    result = align_judge("1", "judge", optimizer=optimizer_name, model=model)
    optimizer_class.assert_called_once_with(**({model_key: model} if model else {}))
    search.assert_called_once()
    train = judge.align.call_args.args[0]
    test_ids = {t.info.trace_id for t in traces} - {t.info.trace_id for t in train}
    assert len(train) == 14
    assert len(test_ids) == 6
    assert result["baseline"]["agreement"] == baseline
    assert result["aligned"]["agreement"] == candidate
    assert aligned.register.called == registered
    if registered:
        aligned.register.assert_called_once_with(name="judge", experiment_id="1")
    else:
        assert "kept" in result["message"]


def test_align_rejects_incomparable_test_results(monkeypatch):
    from mlflow.genai.judges import optimizers

    judge = MagicMock(spec=Judge)
    judge.name = "judge"
    judge.feedback_value_type = bool
    aligned = judge.align.return_value
    opt = MagicMock()
    opt.get_min_traces_required.return_value = 1
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", opt)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.get_scorer", lambda **kw: judge)
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align.search_traces",
        lambda **kw: [_trace(str(i)) for i in range(4)],
    )
    monkeypatch.setattr("mlflow.genai.judges.alignment.align._label", lambda *args: True)
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align._evaluate_traces",
        lambda scorer, test: {"agreement": 1.0, "_trace_ids": ["a"] if scorer is judge else ["b"]},
    )
    with pytest.raises(MlflowException, match="same test traces"):
        align_judge("1", "judge")
    aligned.register.assert_not_called()


def test_align_split_is_deterministic_for_unsorted_traces(monkeypatch):
    from mlflow.genai.judges import optimizers

    judge = MagicMock(spec=Judge)
    judge.name = "judge"
    judge.feedback_value_type = bool
    opt = MagicMock()
    opt.get_min_traces_required.return_value = 1
    monkeypatch.setattr(optimizers, "MemAlignOptimizer", opt)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.get_scorer", lambda **kw: judge)
    traces = [_trace(f"tr-{i:02}") for i in range(20)]
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align.search_traces",
        lambda **kw: list(traces),
    )
    monkeypatch.setattr("mlflow.genai.judges.alignment.align._label", lambda *args: True)
    monkeypatch.setattr(
        "mlflow.genai.judges.alignment.align._evaluate_traces",
        lambda scorer, test: {
            "agreement": 1.0,
            "_trace_ids": sorted(t.info.trace_id for t in test),
        },
    )
    align_judge("1", "judge")
    first_train = {t.info.trace_id for t in judge.align.call_args.args[0]}
    traces.reverse()
    align_judge("1", "judge")
    assert {t.info.trace_id for t in judge.align.call_args.args[0]} == first_train


def test_align_queues_unlabeled_traces(monkeypatch):
    judge = MagicMock(spec=Judge)
    judge.name = "judge"
    judge.feedback_value_type = bool
    traces = [_trace("tr-1"), _trace("tr-2")]
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.get_scorer", lambda **kw: judge)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align.search_traces", lambda **kw: traces)
    monkeypatch.setattr("mlflow.genai.judges.alignment.align._label", lambda *args: None)
    queue = MagicMock(return_value="queue-1")
    monkeypatch.setattr("mlflow.genai.judges.alignment.align._queue_traces_for_review", queue)
    result = align_judge("1", "judge")
    assert result["status"] == "awaiting_labels"
    assert "queue-1" in result["message"]
    queue.assert_called_once_with("1", "judge", traces, bool, None)
    judge.align.assert_not_called()
