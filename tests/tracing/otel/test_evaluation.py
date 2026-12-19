import pytest

from mlflow.entities.assessment_source import AssessmentSourceType
from mlflow.tracing.otel.evaluation import feedback_from_evaluation_event


@pytest.mark.parametrize(
    ("attributes", "value", "metadata"),
    [
        ({"gen_ai.evaluation.score.value": 0.75}, 0.75, None),
        ({"gen_ai.evaluation.score.value": 3}, 3, None),
        ({"gen_ai.evaluation.score.label": "relevant"}, "relevant", None),
        (
            {"gen_ai.evaluation.score.value": 1.0, "gen_ai.evaluation.score.label": "pass"},
            1.0,
            {"gen_ai.evaluation.score.label": "pass"},
        ),
        (
            {"gen_ai.evaluation.score.value": float("nan"), "gen_ai.evaluation.score.label": "ok"},
            "ok",
            None,
        ),
        (
            {"gen_ai.evaluation.score.label": "pass", "gen_ai.response.id": "chatcmpl-1"},
            "pass",
            {"gen_ai.response.id": "chatcmpl-1"},
        ),
    ],
)
def test_feedback_from_evaluation_event(attributes, value, metadata):
    feedback = feedback_from_evaluation_event(
        {
            "gen_ai.evaluation.name": "Relevance",
            "gen_ai.evaluation.explanation": "ok",
            **attributes,
        },
        trace_id="tr-1",
        span_id="span-1",
        time_unix_nano=1_500_000_000,
    )

    assert feedback.name == "Relevance"
    assert feedback.value == value
    assert feedback.metadata == metadata
    assert feedback.rationale == "ok"
    assert feedback.trace_id == "tr-1"
    assert feedback.span_id == "span-1"
    assert feedback.create_time_ms == 1_500
    assert feedback.source.source_type == AssessmentSourceType.CODE
    assert feedback.source.source_id == "opentelemetry"
    assert feedback.error is None


def test_feedback_from_failed_evaluation_event():
    feedback = feedback_from_evaluation_event(
        {"gen_ai.evaluation.name": "Relevance", "error.type": "timeout"}, "tr-1", None, 0
    )

    assert feedback.value is None
    assert feedback.error.error_code == "timeout"
    assert feedback.span_id is None


@pytest.mark.parametrize(
    "attributes",
    [
        {"gen_ai.evaluation.score.value": 1.0},
        {"gen_ai.evaluation.name": " ", "gen_ai.evaluation.score.value": 1.0},
        {"gen_ai.evaluation.name": "Relevance"},
        {"gen_ai.evaluation.name": "Relevance", "gen_ai.evaluation.score.value": True},
        {"gen_ai.evaluation.name": "Relevance", "gen_ai.evaluation.score.value": float("inf")},
    ],
)
def test_events_without_a_name_or_result_are_ignored(attributes):
    assert feedback_from_evaluation_event(attributes, "tr-1", "span-1", 0) is None
