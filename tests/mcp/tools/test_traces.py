from unittest.mock import patch

import pytest

import mlflow
from mlflow import MlflowClient
from mlflow.entities.assessment import AssessmentError, Expectation, FeedbackValue
from mlflow.exceptions import MlflowException
from mlflow.mcp.tools._types import AssessmentErrorInfo, AssessmentInfo
from mlflow.mcp.tools.traces import (
    _project,
    get_trace,
    get_trace_assessment,
    log_trace_expectation,
    log_trace_feedback,
    search_traces,
    update_trace_assessment,
)
from mlflow.tracing.client import TracingClient


@pytest.fixture
def experiment_id():
    experiment_id = MlflowClient().create_experiment("exp")
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


def _log_trace(name: str = "span") -> str:
    with mlflow.start_span(name) as span:
        span.set_inputs({"q": "hi"})
        span.set_outputs({"a": "hello"})
    return span.trace_id


def test_search_traces_projects_fields_and_pages(ctx, experiment_id):
    trace_ids = [_log_trace(f"span-{i}") for i in range(3)]

    collected = []
    page_token = None
    while True:
        page = search_traces(
            ctx,
            experiment_id,
            max_results=2,
            page_token=page_token,
            order_by=["timestamp_ms ASC"],
            extract_fields=["info.trace_id"],
        )
        assert all(
            trace == {"info": {"trace_id": trace["info"]["trace_id"]}} for trace in page.traces
        )
        collected.extend(trace["info"]["trace_id"] for trace in page.traces)
        if not (page_token := page.next_page_token):
            break
    assert collected == trace_ids


@pytest.mark.parametrize("field", ["info.nope", "info.execution_duration"])
def test_search_traces_rejects_unknown_fields(ctx, experiment_id, field):
    _log_trace()
    with pytest.raises(MlflowException, match=field):
        search_traces(ctx, experiment_id, extract_fields=[field])


def test_search_traces_allows_wildcard_fields_absent_from_entire_page(ctx, experiment_id):
    trace_id = _log_trace()
    page = search_traces(
        ctx,
        experiment_id,
        extract_fields=[
            "info.trace_id",
            "info.assessments.*.name",
            "data.spans.*.attributes.llm.model",
        ],
    )
    assert page.traces == [{"info": {"trace_id": trace_id}}]


def test_search_traces_projects_serialized_duration(ctx, experiment_id):
    trace_id = _log_trace()
    duration = get_trace(ctx, trace_id).trace["info"]["execution_duration_ms"]
    page = search_traces(
        ctx, experiment_id, include_spans=False, extract_fields=["info.execution_duration_ms"]
    )
    assert page.traces == [{"info": {"execution_duration_ms": duration}}]


def test_projection_allows_missing_fields_on_individual_traces():
    pending = {"info": {"trace_id": "pending"}}
    complete = {
        "info": {"trace_id": "complete", "execution_duration_ms": 0, "response_preview": "ok"}
    }
    assert _project([pending], ["info.trace_id", "info.execution_duration_ms"], False) == [pending]
    assert _project(
        [pending, complete],
        ["info.trace_id", "info.execution_duration_ms", "info.response_preview"],
        False,
    ) == [pending, complete]


def test_sparse_projection_fields_on_separate_pages():
    fields = ["info.response_preview", "info.tags.team", "info.trace_metadata.`app.version`"]
    assert _project([{"info": {"trace_id": "first"}}], fields, False) == [{}]
    second = {
        "info": {
            "response_preview": "ok",
            "tags": {"team": "blue"},
            "trace_metadata": {"app.version": "1"},
        }
    }
    assert _project([second], fields, False) == [second]


def test_update_preserves_concurrent_changes_and_uses_write_response(ctx, experiment_id):
    trace_id = _log_trace()
    initial = mlflow.log_feedback(trace_id=trace_id, name="q", value=1, metadata={"round": 1})
    # Simulate the GET having observed an older value. Updating the rationale must neither
    # send that value back nor re-read the same stale snapshot for the result.
    ctx.tracing.store.update_assessment(trace_id, initial.assessment_id, feedback=FeedbackValue(2))
    with patch.object(TracingClient, "get_assessment", return_value=initial) as read:
        updated = update_trace_assessment(ctx, trace_id, initial.assessment_id, rationale="reason")
        read.assert_called_once_with(trace_id, initial.assessment_id)
    assert updated.value == 2
    assert updated.rationale == "reason"
    assert updated.metadata == {"round": "1"}
    assert get_trace_assessment(ctx, trace_id, initial.assessment_id) == updated


@pytest.mark.parametrize("changes", [{"rationale": "reason"}, {"rationale": "", "value": 2}])
def test_update_rejects_expectation_rationale_before_write(ctx, experiment_id, changes):
    trace_id = _log_trace()
    initial = log_trace_expectation(ctx, trace_id, "answer", value=1)
    with patch.object(ctx.tracing.store, "update_assessment") as write:
        with pytest.raises(MlflowException, match="Only feedback assessments support rationale"):
            update_trace_assessment(ctx, trace_id, initial.assessment_id, **changes)
        write.assert_not_called()


@pytest.mark.parametrize("tool", [log_trace_feedback, log_trace_expectation])
def test_assessment_metadata_values_are_stored_as_strings(ctx, experiment_id, tool):
    # The REST API serializes assessment metadata as a string map, so a direct store connection
    # stores and returns the same strings a remote tracking server would.
    trace_id = _log_trace()
    logged = tool(ctx, trace_id, "q", value=1, metadata={"confidence": 0.9, "round": 2})
    assert logged.metadata == {"confidence": "0.9", "round": "2"}
    assert get_trace_assessment(ctx, trace_id, logged.assessment_id).metadata == logged.metadata
    assert mlflow.get_assessment(trace_id, logged.assessment_id).metadata == logged.metadata

    updated = update_trace_assessment(ctx, trace_id, logged.assessment_id, metadata={"round": 3})
    assert updated.metadata["round"] == "3"
    assert mlflow.get_assessment(trace_id, logged.assessment_id).metadata["round"] == "3"


def test_update_trace_assessment_keeps_the_error_unless_the_value_changes(ctx, experiment_id):
    trace_id = _log_trace()
    failed = mlflow.log_feedback(
        trace_id=trace_id,
        name="judge",
        error=AssessmentError(error_code="RATE_LIMIT", error_message="slow down"),
    )
    error = AssessmentErrorInfo(error_code="RATE_LIMIT", error_message="slow down")

    updated = update_trace_assessment(ctx, trace_id, failed.assessment_id, rationale="retry later")
    assert updated.error == error
    assert updated.value is None
    assert updated.rationale == "retry later"
    updated = update_trace_assessment(ctx, trace_id, failed.assessment_id, metadata={"attempt": 2})
    assert updated.error == error
    assert updated.metadata == {"attempt": "2"}

    scored = update_trace_assessment(ctx, trace_id, failed.assessment_id, value=0.5)
    assert scored.value == 0.5
    assert scored.error is None
    assert get_trace_assessment(ctx, trace_id, failed.assessment_id).error is None


def test_assessment_info_reports_expectation_overrides_and_valid():
    expectation = Expectation(
        name="should_escalate", value="no", trace_id="tr-123", overrides="a-previous", valid=False
    )
    info = AssessmentInfo.from_entity(expectation)
    assert info.valid is False
    assert info.overrides == "a-previous"
