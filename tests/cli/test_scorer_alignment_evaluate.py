from types import SimpleNamespace

import pandas as pd
import pytest

from mlflow.cli import scorer_alignment
from mlflow.cli.scorer_alignment import _evaluate_traces, _label, _summarize
from mlflow.entities import AssessmentSource, Feedback
from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.tracing.constant import AssessmentMetadataKey


def _trace(trace_id, values):
    return SimpleNamespace(info=SimpleNamespace(trace_id=trace_id, assessments=values))


def _feedback(value, time=1, source=AssessmentSourceType.HUMAN, name="judge"):
    return Feedback(
        name=name, value=value, source=AssessmentSource(source_type=source), create_time_ms=time
    )


def test_label_resolves_conflicts_and_ignores_nonhuman_feedback():
    trace = _trace(
        "a",
        [
            _feedback("yes", name=" JUDGE "),
            _feedback("yes", time=2),
            _feedback("no", time=3),
            _feedback("no", source=AssessmentSourceType.CODE),
        ],
    )
    assert _label(trace, "judge") == "yes"
    assert _label(_trace("b", [_feedback(False), _feedback(True, time=2)]), "judge") is True


@pytest.mark.parametrize(
    ("human", "outputs", "numeric", "agreement", "consistency"),
    [
        ({"a": True, "b": False}, {"a": [True, False], "b": [False, False]}, False, 0.75, 0.75),
        ({"a": True, "b": False}, {"a": [True], "b": [False, True]}, False, 0.75, 0.5),
        ({"a": "yes", "b": "no"}, {"a": ["yes", "no"], "b": ["no", "no"]}, False, 0.75, 0.75),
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
        assert result["kappa"] is not None
        assert len(result["per_class"]) == 2


def test_evaluate_excludes_failed_and_previous_run_assessments(monkeypatch):
    traces = [_trace("a", [_feedback(True)]), _trace("b", [_feedback(False)])]
    judge = SimpleNamespace(name="judge", feedback_value_type=bool)

    def assessment(run, **fields):
        return {
            "assessment_name": "judge",
            "metadata": {AssessmentMetadataKey.SOURCE_RUN_ID: run},
            **fields,
        }

    result = SimpleNamespace(
        run_id="run",
        result_df=pd.DataFrame([
            {"trace_id": "b", "assessments": [assessment("run", feedback={"value": False})]},
            {
                "trace_id": "a",
                "assessments": [
                    assessment("old", feedback={"value": False}),
                    assessment("run", error={"error_code": "SCORER_ERROR"}),
                ],
            },
        ]),
    )
    monkeypatch.setattr(scorer_alignment, "evaluate", lambda data, scorers: result)
    summary = _evaluate_traces(judge, traces)
    assert summary["agreement"] == 1
    assert summary["n_traces"] == 1
    assert summary["self_consistency"] is None
