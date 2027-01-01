import logging

import pandas as pd
import pytest

import mlflow
from mlflow.entities import (
    AssessmentError,
    Feedback,
    Trace,
    TraceData,
    TraceInfo,
    TraceLocation,
    TraceState,
)
from mlflow.genai import scorer
from mlflow.genai.evaluation.entities import EvalItem
from mlflow.genai.evaluation.harness import _compute_eval_scores
from mlflow.genai.evaluation.session_utils import evaluate_session_level_scorers
from mlflow.genai.scorers.aggregation import compute_aggregated_metrics
from mlflow.genai.scorers.base import SCORER_BACKEND_DATABRICKS
from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey

from tests.tracing.helper import create_test_trace_info


def test_compute_eval_scores_adds_registered_scorer_metadata():
    @scorer(name="quality_judge")
    def quality_judge(outputs):
        return Feedback(value=True, metadata={"existing": "value"})

    quality_judge._set_registration_metadata(
        backend=SCORER_BACKEND_DATABRICKS,
        experiment_id="123",
        sampling_config=None,
        scorer_version=4,
        canonical_resource_name="experiments/123/scorers/cXVhbGl0eV9qdWRnZQ/versions/4",
        canonical_resource_name_type="databricks_scorer_version",
    )
    eval_item = EvalItem(request_id="request", inputs={}, outputs="output", expectations={})

    result = _compute_eval_scores(eval_item=eval_item, scorers=[quality_judge])

    assert result.assessments[0].metadata == {
        "existing": "value",
        AssessmentMetadataKey.SCORER_DIGEST: get_scorer_definition_digest(quality_judge),
        AssessmentMetadataKey.SCORER_NAME: "quality_judge",
        AssessmentMetadataKey.SCORER_VERSION: "4",
        AssessmentMetadataKey.SCORER_RESOURCE_NAME: (
            "experiments/123/scorers/cXVhbGl0eV9qdWRnZQ/versions/4"
        ),
        AssessmentMetadataKey.SCORER_RESOURCE_NAME_TYPE: "databricks_scorer_version",
    }


def test_compute_eval_scores_adds_registered_scorer_metadata_to_errors():
    @scorer(name="broken_judge")
    def broken_judge(outputs):
        raise RuntimeError("scoring failed")

    broken_judge._set_registration_metadata(
        backend=SCORER_BACKEND_DATABRICKS,
        experiment_id="123",
        sampling_config=None,
        scorer_version=2,
        canonical_resource_name="experiments/123/scorers/YnJva2VuX2p1ZGdl/versions/2",
        canonical_resource_name_type="databricks_scorer_version",
    )
    eval_item = EvalItem(request_id="request", inputs={}, outputs="output", expectations={})

    result = _compute_eval_scores(eval_item=eval_item, scorers=[broken_judge])

    assert result.assessments[0].metadata == {
        AssessmentMetadataKey.SCORER_DIGEST: get_scorer_definition_digest(broken_judge),
        AssessmentMetadataKey.SCORER_NAME: "broken_judge",
        AssessmentMetadataKey.SCORER_VERSION: "2",
        AssessmentMetadataKey.SCORER_RESOURCE_NAME: (
            "experiments/123/scorers/YnJva2VuX2p1ZGdl/versions/2"
        ),
        AssessmentMetadataKey.SCORER_RESOURCE_NAME_TYPE: "databricks_scorer_version",
    }


@pytest.mark.parametrize("session_level", [False, True], ids=["single-turn", "session"])
@pytest.mark.parametrize(
    ("errors", "failure_count"),
    [
        ([], 0),
        ([False], 0),
        ([False, False], 0),
        ([True], 1),
        ([True, True], 1),
        ([True, False], 1),
        ([False, True], 1),
        ([True, True, False], 1),
    ],
)
def test_scorer_failure_accounting_for_returned_feedback(errors, failure_count, session_level):
    feedbacks = [
        Feedback(name=f"metric_{i}", error=ValueError("scoring failed"))
        if error
        else Feedback(name=f"metric_{i}", value=False)
        for i, error in enumerate(errors)
    ]

    @scorer(name="quality")
    def single_turn(outputs):
        return feedbacks

    @scorer(name="quality")
    def session_scorer(session):
        return feedbacks

    if session_level:
        items = [
            EvalItem(
                request_id=f"request-{i}",
                inputs={},
                outputs={},
                expectations={},
                trace=Trace(
                    info=TraceInfo(
                        trace_id=f"trace-{i}",
                        trace_location=TraceLocation.from_experiment_id("0"),
                        request_time=i,
                        state=TraceState.OK,
                        trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-1"},
                    ),
                    data=TraceData(spans=[]),
                ),
            )
            for i in range(2)
        ]
        active_scorer = session_scorer
        result = evaluate_session_level_scorers("session-1", items, [active_scorer])
    else:
        active_scorer = single_turn
        result = _compute_eval_scores(
            eval_item=EvalItem(request_id="request", inputs={}, outputs="output", expectations={}),
            scorers=[active_scorer],
        )

    stats = result.scorer_stats["quality"]
    assert stats.total_count == 1
    assert stats.failure_count == failure_count
    assert [feedback.error is not None for feedback in result.assessments] == errors
    expected_metrics = {f"metric_{i}/mean": 0.0 for i, error in enumerate(errors) if not error}
    if failure_count:
        expected_metrics["quality/error_count"] = 1
    assert (
        compute_aggregated_metrics(
            [result],
            [active_scorer],
            scorer_stats=result.scorer_stats,
        )
        == expected_metrics
    )


def _make_feedbacks(values, prefix="feedback"):
    if values is None:
        return None
    return [
        Feedback(
            name=f"{prefix}_{index}",
            error=AssessmentError(error_code="SCORER_ERROR", error_message="Scoring failed"),
        )
        if value is None
        else Feedback(name=f"{prefix}_{index}", value=value)
        for index, value in enumerate(values)
    ]


@pytest.fixture(params=["row", "session"])
def evaluate_feedbacks(request):
    def evaluate(feedbacks):
        eval_item = EvalItem(request_id="request", inputs={}, outputs="output", expectations={})
        if request.param == "row":

            @scorer(name="multi_feedback")
            def multi_feedback(outputs):
                return feedbacks

            return _compute_eval_scores(eval_item=eval_item, scorers=[multi_feedback])

        @scorer(name="multi_feedback")
        def multi_feedback(session):
            return feedbacks

        eval_item.trace = Trace(
            info=create_test_trace_info(
                trace_id="trace", trace_metadata={TraceMetadataKey.TRACE_SESSION: "session"}
            ),
            data=TraceData(spans=[]),
        )
        return evaluate_session_level_scorers("session", [eval_item], [multi_feedback])

    return evaluate


@pytest.mark.parametrize(
    ("values", "failure_count", "error_codes"),
    [
        pytest.param((False, 0), 0, [None, None], id="false-and-zero"),
        pytest.param(None, 0, [], id="none-result"),
        pytest.param(
            (True, float("nan")), 1, [None, "INVALID_SCORER_VALUE"], id="nan-after-success"
        ),
        pytest.param(
            (float("inf"), True), 1, ["INVALID_SCORER_VALUE", None], id="inf-before-success"
        ),
    ],
)
def test_multi_feedback_normalized_invocation_stats(
    evaluate_feedbacks, values, failure_count, error_codes
):
    result = evaluate_feedbacks(_make_feedbacks(values))

    stat = result.scorer_stats["multi_feedback"]
    assert stat.total_count == 1
    assert stat.failure_count == failure_count
    assert stat.has_failures is bool(failure_count)
    assert [
        feedback.error.error_code if feedback.error else None for feedback in result.assessments
    ] == error_codes
    for feedback, value, error_code in zip(result.assessments, values or (), error_codes):
        assert feedback.value == (None if error_code else value)
        if value is False:
            assert feedback.value is False
        elif value == 0 and error_code is None:
            assert not isinstance(feedback.value, bool)
    assert result.scorer_names_by_feedback == {
        f"feedback_{index}": "multi_feedback" for index in range(len(error_codes))
    }


def test_evaluate_multi_feedback_errors_are_counted_per_invocation(caplog):
    values_by_mode = {"errors": (None, None), "mixed": (0.5, None), "healthy": (False, 0)}

    @mlflow.trace
    def model(mode):
        mlflow.update_current_trace(
            metadata={TraceMetadataKey.TRACE_SESSION: f"session-{mode}", "mode": mode}
        )
        return mode

    traces = []
    for mode in values_by_mode:
        for _ in range(2):
            model(mode)
            traces.append(mlflow.get_trace(mlflow.get_last_active_trace_id()))

    @scorer
    def row_multi(outputs):
        return _make_feedbacks(values_by_mode[outputs], prefix="row")

    @scorer
    def session_multi(session):
        mode = session[0].info.trace_metadata["mode"]
        return _make_feedbacks(values_by_mode[mode], prefix="session")

    with caplog.at_level(logging.WARNING, logger="mlflow.genai.evaluation.harness"):
        result = mlflow.genai.evaluate(
            data=pd.DataFrame({"trace": traces}), scorers=[row_multi, session_multi]
        )

    assert result.metrics == {
        "row_0/mean": 0.25,
        "row_1/mean": 0.0,
        "session_0/mean": 0.25,
        "session_1/mean": 0.0,
        "row_multi/error_count": 4,
        "session_multi/error_count": 2,
    }
    assert mlflow.get_run(result.run_id).data.metrics == result.metrics
    assessments = [
        assessment
        for trace_id in result.result_df["trace_id"].unique()
        for assessment in mlflow.get_trace(trace_id).info.assessments
        if isinstance(assessment, Feedback)
    ]
    for prefix, expected_count in [("row", 4), ("session", 2)]:
        assert (
            sum(
                assessment.name == f"{prefix}_0" and assessment.value is False
                for assessment in assessments
            )
            == expected_count // 2
        )
        assert (
            sum(
                assessment.name == f"{prefix}_1"
                and assessment.value == 0
                and not isinstance(assessment.value, bool)
                for assessment in assessments
            )
            == expected_count // 2
        )
        assert sorted(result.result_df[f"{prefix}_0/value"].dropna().tolist()) == [0.0] * (
            expected_count // 2
        ) + [0.5] * (expected_count // 2)
        assert result.result_df[f"{prefix}_1/value"].dropna().tolist() == [0] * (
            expected_count // 2
        )
    summaries = [
        record.message
        for record in caplog.records
        if record.name == "mlflow.genai.evaluation.harness"
        and "Some scorer invocations failed during evaluation" in record.message
    ]
    assert len(summaries) == 1
    assert "'row_multi': 4/6 failed" in summaries[0]
    assert "'session_multi': 2/3 failed" in summaries[0]


@pytest.mark.parametrize("lag", ["stale_assessments", "no_traces"])
def test_evaluate_result_df_reads_logged_assessments_when_backend_reads_lag(monkeypatch, lag):
    @mlflow.trace
    def model(question):
        return question

    traces = []
    for question in ["a", "b"]:
        model(question)
        traces.append(mlflow.get_trace(mlflow.get_last_active_trace_id()))

    @scorer
    def quality(outputs):
        return Feedback(value=outputs == "a", rationale="because")

    # Mimic eventually consistent trace storage: the assessments the harness just logged are not
    # yet visible to the run-scoped search or to the refresh of the traces, or the search finds
    # no trace at all.
    search_traces = mlflow.search_traces
    get_trace = mlflow.get_trace

    def lagging_search_traces(*args, **kwargs):
        found = search_traces(*args, **kwargs)
        if lag == "no_traces":
            return []
        for trace in found:
            trace.info.assessments = []
        return found

    def lagging_get_trace(*args, **kwargs):
        trace = get_trace(*args, **kwargs)
        trace.info.assessments = []
        return trace

    monkeypatch.setattr(mlflow, "search_traces", lagging_search_traces)
    monkeypatch.setattr(mlflow, "get_trace", lagging_get_trace)

    result = mlflow.genai.evaluate(data=pd.DataFrame({"trace": traces}), scorers=[quality])

    assert result.result_df is not None
    assert sorted(result.result_df["quality/value"].tolist()) == [False, True]
    assert set(result.result_df["quality/rationale"]) == {"because"}


def test_evaluate_result_df_keeps_logged_order_when_backend_returns_some_assessments(monkeypatch):
    @mlflow.trace
    def model(question):
        return question

    model("a")
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())

    @scorer
    def quality(outputs):
        return [Feedback(name="quality", value=0.2), Feedback(name="quality", value=0.8)]

    # Only the second of the two same-name feedbacks is visible when the results are read back.
    search_traces = mlflow.search_traces
    get_trace = mlflow.get_trace

    def drop_first_feedback(found):
        for t in found:
            t.info.assessments = [
                a for a in t.info.assessments if a.feedback is None or a.feedback.value != 0.2
            ]
        return found

    monkeypatch.setattr(
        mlflow, "search_traces", lambda *a, **kw: drop_first_feedback(search_traces(*a, **kw))
    )
    monkeypatch.setattr(
        mlflow, "get_trace", lambda *a, **kw: drop_first_feedback([get_trace(*a, **kw)])[0]
    )

    result = mlflow.genai.evaluate(data=pd.DataFrame({"trace": [trace]}), scorers=[quality])

    assert result.result_df["quality/value"].tolist() == [0.8]
