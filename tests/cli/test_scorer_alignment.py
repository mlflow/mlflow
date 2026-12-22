from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock

import pytest

from mlflow.cli.scorer_alignment import _queue_traces_for_review, align_judge, evaluate_judge
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.base import Judge
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.store.entities.paged_list import PagedList


def _trace(trace_id):
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id))


@pytest.mark.parametrize("backend", ["oss", "databricks"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    ("value_type", "input_name"),
    [
        (bool, "InputPassFail"),
        (float, "InputNumeric"),
        (Literal["yes", "no"], "InputCategorical"),
        (str, "InputText"),
    ],
)
def test_review_queue_backend(backend, existing, value_type, input_name, monkeypatch):
    from mlflow.genai import label_schemas, review_queues
    from mlflow.genai.databricks import review_queues as db

    monkeypatch.setattr(
        "mlflow.cli.scorer_alignment.is_databricks_uri", lambda uri: backend == "databricks"
    )
    missing = MlflowException("missing", error_code=RESOURCE_DOES_NOT_EXIST)
    question = SimpleNamespace(question_id="q1", schema_id="q1")
    queue = SimpleNamespace(queue_id="rq1", display_name="align-judge", url="https://example.com/q")
    get_question = MagicMock(return_value=question, side_effect=None if existing else missing)
    create_question = MagicMock(return_value=question)
    create_queue = MagicMock(return_value=queue)
    add = MagicMock()
    if backend == "databricks":
        monkeypatch.setattr(db, "get_review_question", get_question)
        monkeypatch.setattr(db, "create_review_question", create_question)
        monkeypatch.setattr(db, "create_review_queue", create_queue)
        monkeypatch.setattr(
            db, "list_review_queues", lambda *a, **kw: PagedList([queue] if existing else [], None)
        )
        monkeypatch.setattr(db, "add_review_queue_items", add)
    else:
        monkeypatch.setattr(label_schemas, "get_label_schema", get_question)
        monkeypatch.setattr(label_schemas, "create_label_schema", create_question)
        monkeypatch.setattr(
            review_queues,
            "get_review_queue",
            MagicMock(return_value=queue, side_effect=None if existing else missing),
        )
        monkeypatch.setattr(review_queues, "create_review_queue", create_queue)
        monkeypatch.setattr(review_queues, "add_items_to_review_queue", add)
    result = _queue_traces_for_review("1", "judge", [_trace("tr-1")], value_type)
    assert "rq1" in result or result == queue.url
    if existing:
        create_question.assert_not_called()
        create_queue.assert_not_called()
    else:
        input_type = create_question.call_args.kwargs["input"]
        assert isinstance(
            input_type, getattr(db if backend == "databricks" else label_schemas, input_name)
        )
        if input_name == "InputCategorical":
            assert input_type.options == ["yes", "no"]
        elif input_name == "InputPassFail":
            assert input_type.positive_label == (None if backend == "databricks" else "Pass")
        create_queue.assert_called_once()
    add.assert_called_once()


@pytest.mark.parametrize(
    ("optimizer_name", "class_name", "model_key"),
    [
        ("memalign", "MemAlignOptimizer", "reflection_lm"),
        ("gepa", "GEPAAlignmentOptimizer", "model"),
        ("simba", "SIMBAAlignmentOptimizer", "model"),
    ],
)
@pytest.mark.parametrize("model", [None, "openai:/gpt-4"])
@pytest.mark.parametrize(("candidate", "registered"), [(0.4, False), (0.5, True)])
def test_align_optimizer_and_registration(
    optimizer_name, class_name, model_key, model, candidate, registered, monkeypatch
):
    from mlflow.genai.judges import optimizers

    judge = MagicMock(spec=Judge)
    judge.configure_mock(name="judge", feedback_value_type=bool)
    aligned = judge.align.return_value
    optimizer_class = MagicMock()
    optimizer_class.get_min_traces_required.return_value = 10
    monkeypatch.setattr(optimizers, class_name, optimizer_class)
    monkeypatch.setattr("mlflow.cli.scorer_alignment.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.cli.scorer_alignment.get_scorer", lambda **kw: judge)
    monkeypatch.setattr(
        "mlflow.cli.scorer_alignment.search_traces",
        lambda **kw: [_trace(f"tr-{i:02}") for i in range(20)],
    )
    monkeypatch.setattr("mlflow.cli.scorer_alignment._label", lambda *args: True)
    monkeypatch.setattr(
        "mlflow.cli.scorer_alignment._evaluate_traces",
        lambda scorer, traces: {"agreement": 0.5 if scorer is judge else candidate},
    )
    result = align_judge(experiment_id="1", name="judge", optimizer=optimizer_name, model=model)
    optimizer_class.assert_called_once_with(**({model_key: model} if model else {}))
    assert len(judge.align.call_args.args[0]) == 14
    assert aligned.register.called == registered
    assert ("kept" in result["message"]) is not registered


def test_align_queues_unlabeled_traces(monkeypatch):
    judge = MagicMock(spec=Judge)
    judge.configure_mock(name="judge", feedback_value_type=bool)
    traces = [_trace("tr-1"), _trace("tr-2")]
    monkeypatch.setattr("mlflow.cli.scorer_alignment.set_experiment", lambda **kw: None)
    monkeypatch.setattr("mlflow.cli.scorer_alignment.get_scorer", lambda **kw: judge)
    monkeypatch.setattr("mlflow.cli.scorer_alignment.search_traces", lambda **kw: traces)
    monkeypatch.setattr("mlflow.cli.scorer_alignment._label", lambda *args: None)
    queue = MagicMock(return_value="queue-1")
    monkeypatch.setattr("mlflow.cli.scorer_alignment._queue_traces_for_review", queue)
    result = align_judge(experiment_id="1", name="judge")
    assert result["status"] == "awaiting_labels"
    assert "queue-1" in result["message"]
    queue.assert_called_once_with("1", "judge", traces, bool)
    judge.align.assert_not_called()


@pytest.mark.parametrize(
    ("function", "kwargs", "message"),
    [
        (align_judge, {"max_traces": 1}, "max_traces must be at least 2"),
        (align_judge, {"test_fraction": 0}, "test_fraction must be between 0 and 1"),
        (align_judge, {"test_fraction": 1}, "test_fraction must be between 0 and 1"),
        (align_judge, {"test_fraction": float("nan")}, "test_fraction must be between 0 and 1"),
        (evaluate_judge, {"repeats": 0}, "repeats must be at least 1"),
    ],
)
def test_numeric_range_validation(function, kwargs, message):
    with pytest.raises(MlflowException, match=message):
        function(experiment_id="1", name="judge", **kwargs)
