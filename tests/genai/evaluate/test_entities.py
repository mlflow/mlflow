import numpy as np
import pandas as pd
import pytest

import mlflow
from mlflow.entities.assessment import Feedback
from mlflow.entities.dataset_record_source import DatasetRecordSource, DatasetRecordSourceType
from mlflow.genai.evaluation.entities import EvalItem, EvaluationResult
from mlflow.genai.evaluation.quality_criteria import QualityCriteriaRule
from mlflow.genai.judges import CategoricalRating
from mlflow.tracing.constant import AssessmentMetadataKey


def _logged_feedback(assessment_id, name, value, run_id="r1", valid=True):
    feedback = Feedback(
        name=name, value=value, metadata={AssessmentMetadataKey.SOURCE_RUN_ID: run_id}
    )
    feedback.assessment_id = assessment_id
    feedback.valid = valid
    return feedback.to_dictionary()


def test_eval_item_from_dataset_row_extracts_source():
    source = DatasetRecordSource(
        source_type=DatasetRecordSourceType.TRACE,
        source_data={"trace_id": "tr-123", "session_id": "session_1"},
    )

    row = {
        "inputs": {"question": "test"},
        "outputs": "answer",
        "expectations": {},
        "source": source,
    }

    eval_item = EvalItem.from_dataset_row(row)

    assert eval_item.source == source
    assert eval_item.source.source_data["session_id"] == "session_1"
    assert eval_item.inputs == {"question": "test"}
    assert eval_item.outputs == "answer"


def test_eval_item_from_dataset_row_handles_missing_source():
    row = {
        "inputs": {"question": "test"},
        "outputs": "answer",
        "expectations": {},
    }

    eval_item = EvalItem.from_dataset_row(row)

    assert eval_item.source is None
    assert eval_item.inputs == {"question": "test"}
    assert eval_item.outputs == "answer"


@pytest.mark.parametrize(
    ("outputs", "expected"),
    [(None, None), (float("nan"), None), ("", ""), (0.0, 0.0), ([], []), ({}, {})],
)
def test_eval_item_from_dataset_row_converts_only_nan_outputs_to_none(outputs, expected):
    eval_item = EvalItem.from_dataset_row({"inputs": {"question": "test"}, "outputs": outputs})

    assert eval_item.outputs == expected


def test_all_passing():
    df = pd.DataFrame([
        {"scorer_a/value": True, "scorer_a/rationale": None},
        {"scorer_a/value": True, "scorer_a/rationale": None},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert result.passed
    assert result.reason == ""


def test_with_failures():
    df = pd.DataFrame([
        {
            "scorer_a/value": True,
            "scorer_a/rationale": None,
            "scorer_b/value": False,
            "scorer_b/rationale": "bad output",
        }
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "scorer_b" in result.reason


def test_string_yes_no():
    df = pd.DataFrame([
        {"scorer_a/value": "yes", "scorer_a/rationale": None},
        {"scorer_a/value": "no", "scorer_a/rationale": "failed check"},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "scorer_a" in result.reason


def test_no_rating_fails_cleanly_without_pass_if_hint():
    # "no" is a recognized rating, so it fails without nagging about pass_if.
    df = pd.DataFrame([{"scorer_a/value": "no", "scorer_a/rationale": None}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "value='no'" in result.reason
    assert "pass_if" not in result.reason


def test_unrecognized_string_gets_pass_if_hint():
    # A non-yes/no string is not a recognized rating; surface the pass_if hint.
    df = pd.DataFrame([{"scorer_a/value": "pass", "scorer_a/rationale": None}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "'pass'" in result.reason
    assert "pass_if" in result.reason


def test_none_result_df_fails():
    # Without per-row results there is nothing to check, so the run must not pass.
    result = EvaluationResult(run_id="r1", metrics={}, result_df=None)
    assert not result.passed
    assert "per-row results are unavailable" in result.reason


@pytest.mark.parametrize(
    ("scorer_value", "expected_reason"),
    [
        ("yes", ""),
        ("no", "scorer_a: value='no'"),
    ],
)
def test_only_scorer_feedback_columns_are_checked(scorer_value, expected_reason):
    # Expectations and feedback logged outside the run share the "<name>/value" shape.
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "scorer_a/value": scorer_value,
            "expected_response/value": "hello",
            "max_length/value": 10,
            "app_self_grade/value": "no",
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_feedback_names_by_trace={"tr-1": {"scorer_a"}},
    )
    assert result.passed is (expected_reason == "")
    assert result.reason == expected_reason


def test_scorer_feedback_names_are_checked_per_trace():
    # tr-2 carries outside feedback named like the scorer, which skipped that trace.
    df = pd.DataFrame([
        {"trace_id": "tr-1", "scorer_a/value": "yes"},
        {"trace_id": "tr-2", "scorer_a/value": "no"},
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_feedback_names_by_trace={"tr-1": {"scorer_a"}, "tr-2": set()},
    )
    assert result.passed, result.reason


def test_without_scorer_feedback_names_by_trace_every_value_column_is_checked():
    df = pd.DataFrame([{"scorer_a/value": "yes", "app_self_grade/value": "no"}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert result.reason == "app_self_grade: value='no'"


def test_categorical_rating_value():
    df = pd.DataFrame([
        {"scorer_a/value": CategoricalRating.YES, "scorer_a/rationale": None},
        {"scorer_a/value": CategoricalRating.NO, "scorer_a/rationale": "nope"},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "scorer_a" in result.reason


def test_error_message_fails_with_detail():
    df = pd.DataFrame([
        {
            "scorer_a/value": None,
            "scorer_a/rationale": None,
            "scorer_a/error_message": "scorer blew up",
        }
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "scorer blew up" in result.reason


def test_numeric_value_without_pass_if_fails_loudly():
    df = pd.DataFrame([{"scorer_a/value": 0.7, "scorer_a/rationale": None}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "pass_if" in result.reason


def test_numeric_value_rationale_does_not_suppress_pass_if_hint():
    df = pd.DataFrame([{"scorer_a/value": 0.7, "scorer_a/rationale": "looks good"}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "looks good" in result.reason
    assert "pass_if" in result.reason


def test_pass_if_predicate_gates_numeric_value():
    df = pd.DataFrame([{"scorer_a/value": 0.7, "scorer_a/rationale": None}])

    lenient = EvaluationResult(
        run_id="r1", metrics={}, result_df=df, pass_criteria={"scorer_a": lambda v: v >= 0.6}
    )
    assert lenient.passed

    strict = EvaluationResult(
        run_id="r1", metrics={}, result_df=df, pass_criteria={"scorer_a": lambda v: v >= 0.8}
    )
    assert not strict.passed
    assert "scorer_a" in strict.reason


def test_pass_if_is_resolved_from_each_rows_producing_scorer():
    df = pd.DataFrame([
        {"trace_id": "tr-1", "quality/value": 0.9},
        {"trace_id": "tr-2", "quality/value": 0.9},
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        pass_criteria={"lenient": lambda v: v >= 0.8, "strict": lambda v: v >= 0.95},
        scorer_names_by_feedback_by_trace={
            "tr-1": {"quality": "lenient"},
            "tr-2": {"quality": "strict"},
        },
    )
    assert result.reason == "quality: value=0.9"


def test_feedback_named_like_another_scorer_does_not_inherit_its_pass_if():
    df = pd.DataFrame([{"trace_id": "tr-1", "safety/value": "safe", "policy_check/value": "no"}])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        pass_criteria={"categorical": lambda v: v != "unsafe"},
        scorer_names_by_feedback_by_trace={
            "tr-1": {"safety": "categorical", "policy_check": "safety"},
        },
    )
    assert result.reason == "policy_check: value='no'"


@pytest.mark.parametrize("verdicts", [["yes", "no"], ["no", "yes"]])
def test_every_same_name_feedback_is_checked(verdicts):
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "retrieval_groundedness/value": verdicts[-1],
            "assessments": [
                _logged_feedback(f"a-{i}", "retrieval_groundedness", v)
                for i, v in enumerate(verdicts)
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_feedback_names_by_trace={"tr-1": {"retrieval_groundedness"}},
        checked_feedback_by_trace={
            "tr-1": {"a-0": "retrieval_groundedness", "a-1": "retrieval_groundedness"}
        },
    )
    assert result.reason == "retrieval_groundedness: value='no'"


@pytest.mark.parametrize("run_id", ["r1", "other-run"])
def test_feedback_not_logged_by_this_evaluation_is_not_checked(run_id):
    # An earlier evaluate() call in the same run also logs feedback with this run's ID.
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "judged/value": "yes",
            "assessments": [
                _logged_feedback("a-old", "judged", "no", run_id=run_id),
                _logged_feedback("a-new", "judged", "yes"),
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_feedback_names_by_trace={"tr-1": {"judged"}},
        checked_feedback_by_trace={"tr-1": {"a-new": "judged"}},
    )
    assert result.passed, result.reason


def test_overridden_feedback_is_not_checked():
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "judged/value": "yes",
            "assessments": [
                _logged_feedback("a-0", "judged", "no", valid=False),
                _logged_feedback("a-1", "judged", "yes"),
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        checked_feedback_by_trace={"tr-1": {"a-0": "judged", "a-1": "judged"}},
    )
    assert result.passed, result.reason


def test_pass_if_is_applied_to_every_same_name_feedback():
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "score/value": 0.9,
            "assessments": [
                _logged_feedback("a-0", "score", 0.5),
                _logged_feedback("a-1", "score", 0.9),
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        pass_criteria={"score": lambda v: v >= 0.8},
        checked_feedback_by_trace={"tr-1": {"a-0": "score", "a-1": "score"}},
    )
    assert result.reason == "score: value=0.5"


@pytest.mark.parametrize("strict_last", [True, False])
def test_pass_if_is_resolved_from_each_same_name_feedbacks_producing_scorer(strict_last):
    feedbacks = [
        _logged_feedback("a-lenient", "quality", 0.6),
        _logged_feedback("a-strict", "quality", 0.9),
    ]
    if not strict_last:
        feedbacks.reverse()
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "quality/value": feedbacks[-1]["feedback"]["value"],
            "assessments": feedbacks,
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        pass_criteria={"lenient": lambda v: v >= 0.5, "strict": lambda v: v >= 0.8},
        scorer_names_by_feedback_by_trace={
            "tr-1": {"quality": "strict" if strict_last else "lenient"}
        },
        checked_feedback_by_trace={"tr-1": {"a-lenient": "lenient", "a-strict": "strict"}},
    )
    assert result.passed, result.reason


@pytest.mark.parametrize(
    ("verdicts", "expected_reason"),
    [
        (["yes", "yes"], ""),
        (["yes", "no"], "retrieval_relevance: value='no'"),
    ],
)
def test_metric_only_feedback_is_not_checked(verdicts, expected_reason):
    precision = verdicts.count("yes") / len(verdicts)
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "retrieval_relevance/value": verdicts[-1],
            "retrieval_relevance/precision/value": precision,
            "assessments": [
                _logged_feedback("a-precision", "retrieval_relevance/precision", precision),
                *(
                    _logged_feedback(f"a-{i}", "retrieval_relevance", v)
                    for i, v in enumerate(verdicts)
                ),
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_names_by_feedback_by_trace={
            "tr-1": {
                "retrieval_relevance": "retrieval_relevance",
                "retrieval_relevance/precision": "retrieval_relevance",
            }
        },
        metric_only_feedback_names={"retrieval_relevance/precision": "retrieval_relevance"},
        checked_feedback_by_trace={
            "tr-1": {f"a-{i}": "retrieval_relevance" for i in range(len(verdicts))}
        },
    )
    assert result.passed is (expected_reason == "")
    assert result.reason == expected_reason


def test_metric_only_feedback_is_skipped_in_cell_fallback():
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "retrieval_relevance/value": "yes",
            "retrieval_relevance/precision/value": 0.5,
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        scorer_names_by_feedback_by_trace={
            "tr-1": {
                "retrieval_relevance": "retrieval_relevance",
                "retrieval_relevance/precision": "retrieval_relevance",
            }
        },
        metric_only_feedback_names={"retrieval_relevance/precision": "retrieval_relevance"},
    )
    assert result.passed, result.reason


def test_same_name_feedback_from_another_scorer_than_metric_only_one_is_checked():
    df = pd.DataFrame([
        {
            "trace_id": "tr-1",
            "retrieval_relevance/value": "yes",
            "retrieval_relevance/precision/value": 0.4,
            "assessments": [
                _logged_feedback("a-rr", "retrieval_relevance", "yes"),
                _logged_feedback("a-rr-precision", "retrieval_relevance/precision", 1.0),
                _logged_feedback("a-custom", "retrieval_relevance/precision", 0.4),
            ],
        }
    ])
    result = EvaluationResult(
        run_id="r1",
        metrics={},
        result_df=df,
        pass_criteria={"custom": lambda v: v >= 0.8},
        metric_only_feedback_names={"retrieval_relevance/precision": "retrieval_relevance"},
        checked_feedback_by_trace={"tr-1": {"a-rr": "retrieval_relevance", "a-custom": "custom"}},
    )
    assert result.reason == "retrieval_relevance/precision: value=0.4"


def test_pass_if_raising_is_reported_not_propagated():
    df = pd.DataFrame([{"scorer_a/value": "weird", "scorer_a/rationale": None}])

    def boom(v):
        raise RuntimeError("bad predicate")

    result = EvaluationResult(
        run_id="r1", metrics={}, result_df=df, pass_criteria={"scorer_a": boom}
    )
    assert not result.passed
    assert "pass_if raised" in result.reason


def test_numpy_scalar_values():
    # Regression for np.bool_ / np.float64 scalars from DataFrame.iterrows().
    df = pd.DataFrame([
        {
            "flag/value": np.bool_(True),
            "score/value": np.float64(0.95),
        }
    ])
    result = EvaluationResult(
        run_id="r1", metrics={}, result_df=df, pass_criteria={"score": lambda v: v >= 0.9}
    )
    assert result.passed, result.reason

    df_fail = pd.DataFrame([{"flag/value": np.bool_(False)}])
    assert not EvaluationResult(run_id="r1", metrics={}, result_df=df_fail).passed


def test_sparse_columns_are_skipped():
    # Different rows run different scorers, so each row has NaN for the other's column.
    df = pd.DataFrame([
        {"scorer_a/value": True},
        {"scorer_b/value": True},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert result.passed, result.reason


@pytest.mark.parametrize(
    ("metrics", "expected_reason"),
    [
        ({"latency/p90": 1.5}, ""),
        ({"latency/p90": 2.0}, ""),
        ({"latency/p90": 4.35}, "quality criteria latency/p90 <= 2: got 4.35"),
        ({"latency/p90": 2.0000004}, "quality criteria latency/p90 <= 2: got 2.0000004"),
        ({}, "quality criteria latency/p90 <= 2: this evaluation produced no such metric"),
    ],
)
def test_quality_criteria_gate_passed(metrics, expected_reason):
    df = pd.DataFrame([{"latency/value": 1.0}, {"latency/value": 4.5}])
    result = EvaluationResult(
        run_id="r1",
        metrics=metrics,
        result_df=df,
        pass_criteria={"latency": lambda v: v <= 5},
        quality_criteria=[QualityCriteriaRule("latency", "p90", "<=", 2.0)],
    )
    assert result.passed is (expected_reason == "")
    assert result.reason == expected_reason


def test_quality_criteria_failures_are_listed_with_row_failures():
    df = pd.DataFrame([{"correctness/value": False}])
    result = EvaluationResult(
        run_id="r1",
        metrics={"correctness/mean": 0.0},
        result_df=None,
        quality_criteria=[QualityCriteriaRule("correctness", "mean", ">=", 0.9)],
    )
    assert not result.passed
    assert "per-row results are unavailable" in result.reason
    assert "quality criteria correctness/mean >= 0.9: got 0" in result.reason

    result.result_df = df
    assert not result.passed
    assert result.reason.startswith("2 assertions failed:")
    assert "quality criteria correctness/mean >= 0.9: got 0" in result.reason


def test_no_scored_cells_fails():
    # Every cell is NaN: no scorer produced a value, so there is nothing to pass on.
    df = pd.DataFrame([
        {"scorer_a/value": np.nan, "scorer_a/rationale": None},
        {"scorer_a/value": None, "scorer_a/rationale": None},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "no scorer produced a value" in result.reason


def test_no_value_columns_fails():
    # A scorer that returns None for every row leaves no /value column at all.
    df = pd.DataFrame([{"request": "q1"}, {"request": "q2"}])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert not result.passed
    assert "no scorer produced a value" in result.reason


def test_one_scored_cell_is_enough_evidence():
    df = pd.DataFrame([
        {"scorer_a/value": True},
        {"scorer_a/value": np.nan},
    ])
    result = EvaluationResult(run_id="r1", metrics={}, result_df=df)
    assert result.passed, result.reason


def test_eval_item_from_trace_takes_inputs_and_outputs_from_the_root_span():
    with mlflow.start_span(name="root") as span:
        span.set_inputs({"question": "q"})
        span.set_outputs({"answer": "a"})
    trace = mlflow.get_trace(span.trace_id)

    eval_item = EvalItem.from_trace(trace)

    assert eval_item.request_id == trace.info.trace_id
    assert eval_item.inputs == {"question": "q"}
    assert eval_item.outputs == {"answer": "a"}
    assert eval_item.trace is trace


def test_eval_item_from_trace_without_spans_has_no_inputs_or_outputs():
    with mlflow.start_span(name="root") as span:
        span.set_inputs({"question": "q"})
    trace = mlflow.get_trace(span.trace_id)
    trace.data.spans.clear()

    eval_item = EvalItem.from_trace(trace)

    assert eval_item.inputs is None
    assert eval_item.outputs is None
