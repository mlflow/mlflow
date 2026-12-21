from types import SimpleNamespace

import pandas as pd
import pytest

import mlflow
from mlflow.entities import AssessmentSource, Feedback
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.alignment.evaluate import (
    _evaluate_traces,
    _label,
    _summarize,
    evaluate_judge,
)
from mlflow.tracing.constant import AssessmentMetadataKey


def _trace(trace_id, assessments):
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id, assessments=assessments))


def _feedback(value, source=AssessmentSourceType.HUMAN, name="judge", time=1):
    return Feedback(
        name=name,
        value=value,
        source=AssessmentSource(source_type=source),
        create_time_ms=time,
    )


def test_label_uses_human_majority_and_preserves_string_values():
    trace = _trace(
        "one",
        [
            _feedback("true", name=" JUDGE "),
            _feedback("true", time=2),
            _feedback("false", time=3),
            _feedback(False, source=AssessmentSourceType.CODE),
        ],
    )
    assert _label(trace, "judge") == "true"


def test_label_resolves_tie_using_most_recent_assessment():
    trace = _trace("one", [_feedback(False, time=1), _feedback(True, time=2)])
    assert _label(trace, "judge") is True


@pytest.mark.parametrize(
    ("human", "outputs", "numeric", "agreement", "consistency"),
    [
        ({"a": True, "b": False}, {"a": [True, False], "b": [False, False]}, False, 0.75, 0.75),
        ({"a": 1.0, "b": 2.0}, {"a": [1.5], "b": [2.0]}, True, 0.5, None),
    ],
)
def test_summarize(human, outputs, numeric, agreement, consistency):
    result = _summarize(human, outputs, numeric)
    assert result["agreement"] == agreement
    assert result["self_consistency"] == consistency
    assert result["agreement_ci"][0] <= agreement <= result["agreement_ci"][1]
    if numeric:
        assert result["mae"] == 0.25
    else:
        assert result["per_class"]["False"]["precision"] == pytest.approx(2 / 3)
        assert result["kappa"] is not None


def test_self_consistency_excludes_traces_with_one_successful_repeat():
    result = _summarize({"a": True, "b": False}, {"a": [True], "b": [False, True]}, False)
    assert result["self_consistency"] == 0.5


def test_summarize_rejects_incompatible_types_without_coercion():
    with pytest.raises(MlflowException, match="same value type"):
        _summarize({"a": "true"}, {"a": [True]}, numeric=False)


def test_evaluate_pairs_by_id_and_ignores_other_runs_and_failed_assessments(monkeypatch):
    traces = [_trace("a", [_feedback(True)]), _trace("b", [_feedback(False)])]
    judge = SimpleNamespace(name="judge", feedback_value_type=bool)
    calls = []

    def evaluate(data, scorers):
        calls.append((data, scorers))
        run_id = f"run-{len(calls)}"

        def assessment(value, run):
            return {
                "assessment_name": "judge",
                "feedback": {"value": value},
                "metadata": {AssessmentMetadataKey.SOURCE_RUN_ID: run},
            }

        rows = [
            {"trace_id": "b", "assessments": [assessment(False, run_id)]},
            {"trace_id": "a", "assessments": [assessment(False, "older")]},
        ]
        if len(calls) == 2:
            rows[1]["assessments"].append(assessment(True, run_id))
        else:
            rows[1]["assessments"].append({
                "assessment_name": "judge",
                "error": {"error_code": "SCORER_ERROR"},
                "metadata": {AssessmentMetadataKey.SOURCE_RUN_ID: run_id},
            })
        return SimpleNamespace(run_id=run_id, result_df=pd.DataFrame(rows))

    monkeypatch.setattr(mlflow.genai, "evaluate", evaluate)
    result = _evaluate_traces(judge, traces, repeats=2)
    assert result["agreement"] == 1
    assert result["n_traces"] == 2
    assert len(calls) == 2
    assert all(call == (traces, [judge]) for call in calls)


def test_evaluate_with_real_traces_and_harness(monkeypatch):
    from mlflow.genai.judges import make_judge

    experiment = mlflow.set_experiment("judge-evaluate-test")
    with mlflow.start_span(name="request") as span:
        span.set_inputs({"question": "hello"})
        span.set_outputs("hello")
    mlflow.log_feedback(
        trace_id=span.trace_id,
        name="judge",
        value=True,
        source=AssessmentSource(source_type=AssessmentSourceType.HUMAN),
    )
    judge = make_judge(
        name="judge",
        instructions="Evaluate {{ outputs }}",
        model="openai:/gpt-4",
        feedback_value_type=bool,
    )
    monkeypatch.setattr(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        lambda *args, **kwargs: Feedback(name="judge", value=True),
    )
    monkeypatch.setattr("mlflow.genai.judges.alignment.evaluate.get_scorer", lambda **kwargs: judge)
    assert evaluate_judge(experiment.experiment_id, "judge", repeats=2)["agreement"] == 1


def test_evaluate_raises_when_all_scorer_assessments_fail(monkeypatch):
    traces = [_trace("a", [_feedback(True)])]
    judge = SimpleNamespace(name="judge", feedback_value_type=bool)
    result = SimpleNamespace(
        run_id="run", result_df=pd.DataFrame([{"trace_id": "a", "assessments": []}])
    )
    monkeypatch.setattr(mlflow.genai, "evaluate", lambda **kwargs: result)
    with pytest.raises(MlflowException, match="No successful scorer assessments"):
        _evaluate_traces(judge, traces)
