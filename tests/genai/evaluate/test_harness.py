import pytest

from mlflow.entities import Feedback, Trace, TraceData, TraceInfo, TraceLocation, TraceState
from mlflow.genai import scorer
from mlflow.genai.evaluation.entities import EvalItem
from mlflow.genai.evaluation.harness import _compute_eval_scores
from mlflow.genai.evaluation.session_utils import evaluate_session_level_scorers
from mlflow.genai.scorers.aggregation import compute_aggregated_metrics
from mlflow.genai.scorers.base import SCORER_BACKEND_DATABRICKS
from mlflow.genai.scorers.scorer_utils import get_scorer_definition_digest
from mlflow.tracing.constant import AssessmentMetadataKey, TraceMetadataKey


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
