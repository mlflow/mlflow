from unittest import mock

import pytest

from mlflow.entities import Run, RunData, RunInfo, RunTag
from mlflow.entities.issue import Issue, IssueCategory, IssueSeverity, IssueStatus
from mlflow.entities.run_status import RunStatus
from mlflow.entities.webhook import WebhookAction, WebhookEntity, WebhookEvent
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_TRIGGER,
    MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
    MLFLOW_ISSUE_DETECTION_WINDOW_END,
    MLFLOW_ISSUE_DETECTION_WINDOW_START,
)
from mlflow.webhooks.issue_detection import (
    ISSUE_DETECTION_RUN_COMPLETED_EVENT,
    deliver_issue_detection_run_completed_webhook,
    issue_detection_run_completed_payload,
)
from mlflow.webhooks.types import (
    IssueDetectionRunCompletedPayload,
    get_example_payload_for_event,
    get_payload_class_for_event,
)


def _run(status: RunStatus = RunStatus.FINISHED, **tags: str) -> Run:
    info = RunInfo(
        run_id="run-1",
        experiment_id="7",
        user_id="",
        status=RunStatus.to_string(status),
        start_time=1_000,
        end_time=2_000,
        lifecycle_stage="active",
    )
    return Run(info, RunData(tags=[RunTag(key, value) for key, value in tags.items()]))


def _issue(issue_id: str, **fields) -> Issue:
    defaults = {
        "experiment_id": "7",
        "name": f"Title of {issue_id}",
        "description": "Quoted from a trace: card 4111-1111",
        "status": IssueStatus.PENDING,
        "created_timestamp": 1,
        "last_updated_timestamp": 1,
        "root_causes": ["Also from a trace"],
    }
    return Issue(issue_id=issue_id, **(defaults | fields))


def test_a_finished_run_lists_the_issues_it_filed_apart_from_those_it_found_again():
    run = _run(
        total_traces="148",
        total_traces_analyzed="100",
        total_cost_usd="0.42",
        model="openai:/gpt-5-mini",
    )
    filed = _issue(
        "iss-new",
        severity=IssueSeverity.HIGH,
        categories=[IssueCategory.CORRECTNESS, "refunds"],
    )
    found_again = _issue("iss-old")

    payload = issue_detection_run_completed_payload(
        run,
        experiment_name="agent-quality",
        issues=[filed, found_again],
        new_issue_ids=["iss-new"],
    )

    assert payload == IssueDetectionRunCompletedPayload(
        run_id="run-1",
        experiment_id="7",
        experiment_name="agent-quality",
        trigger="ON_DEMAND",
        outcome="COMPLETED",
        error_message=None,
        model="openai:/gpt-5-mini",
        start_time_ms=1_000,
        end_time_ms=2_000,
        trace_count=148,
        analyzed_trace_count=100,
        window_start_time_ms=None,
        window_end_time_ms=None,
        total_cost_usd=0.42,
        new_issues=[
            {
                "issue_id": "iss-new",
                "title": "Title of iss-new",
                "severity": "high",
                "categories": ["correctness", "refunds"],
            }
        ],
        updated_issues=[
            {"issue_id": "iss-old", "title": "Title of iss-old", "severity": None, "categories": []}
        ],
    )


def test_the_payload_carries_no_issue_description_or_root_causes():
    payload = issue_detection_run_completed_payload(
        _run(total_traces="1"),
        experiment_name="e",
        issues=[_issue("iss-new")],
        new_issue_ids=["iss-new"],
    )

    assert "4111" not in str(payload)
    assert "Also from a trace" not in str(payload)


def test_a_scheduled_run_reports_its_trigger_and_window():
    run = _run(
        total_traces="3",
        **{
            MLFLOW_ISSUE_DETECTION_TRIGGER: MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
            MLFLOW_ISSUE_DETECTION_WINDOW_START: "100",
            MLFLOW_ISSUE_DETECTION_WINDOW_END: "200",
        },
    )

    payload = issue_detection_run_completed_payload(run, experiment_name="e")

    assert payload["trigger"] == "SCHEDULED"
    assert payload["window_start_time_ms"] == 100
    assert payload["window_end_time_ms"] == 200


@pytest.mark.parametrize("trigger", [None, MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE])
def test_a_finished_run_over_zero_traces_found_no_new_traces(trigger):
    tags = {"total_traces": "0", "total_traces_analyzed": "0", "total_cost_usd": "0.0"}
    if trigger:
        tags[MLFLOW_ISSUE_DETECTION_TRIGGER] = trigger

    payload = issue_detection_run_completed_payload(_run(**tags), experiment_name="e")

    assert payload["outcome"] == "NO_NEW_TRACES"
    assert payload["trace_count"] == 0
    assert payload["analyzed_trace_count"] == 0
    assert payload["total_cost_usd"] == 0.0
    assert payload["new_issues"] == []
    assert payload["updated_issues"] == []


def test_a_failed_run_reports_why():
    run = _run(
        RunStatus.FAILED,
        total_traces="5",
        **{MLFLOW_ISSUE_DETECTION_ERROR: "MlflowException: no API key"},
    )

    payload = issue_detection_run_completed_payload(run, experiment_name="e")

    assert payload["outcome"] == "FAILED"
    assert payload["error_message"] == "MlflowException: no API key"
    assert payload["analyzed_trace_count"] is None
    assert payload["total_cost_usd"] is None


def test_a_failed_run_with_zero_traces_is_still_failed():
    payload = issue_detection_run_completed_payload(
        _run(RunStatus.FAILED, total_traces="0"), experiment_name="e"
    )

    assert payload["outcome"] == "FAILED"


def test_a_cancelled_run_reports_it_was_cancelled():
    run = _run(RunStatus.KILLED, total_traces="5", **{MLFLOW_ISSUE_DETECTION_ERROR: "stale"})

    payload = issue_detection_run_completed_payload(run, experiment_name="e")

    assert payload["outcome"] == "CANCELED"
    assert payload["error_message"] is None
    assert payload["trace_count"] == 5
    assert payload["new_issues"] == []
    assert payload["updated_issues"] == []


def test_only_a_failed_run_carries_an_error_message():
    run = _run(total_traces="1", **{MLFLOW_ISSUE_DETECTION_ERROR: "stale"})

    assert issue_detection_run_completed_payload(run, experiment_name="e")["error_message"] is None


def test_unreadable_tags_read_as_unknown():
    run = _run(total_traces="many", total_traces_analyzed="", total_cost_usd="None")

    payload = issue_detection_run_completed_payload(run, experiment_name=None)

    assert payload["trace_count"] is None
    assert payload["analyzed_trace_count"] is None
    assert payload["total_cost_usd"] is None
    assert payload["experiment_name"] is None
    assert payload["outcome"] == "COMPLETED"


def test_the_event_has_a_payload_class_and_an_example():
    event = WebhookEvent(WebhookEntity.ISSUE_DETECTION_RUN, WebhookAction.COMPLETED)

    assert event == ISSUE_DETECTION_RUN_COMPLETED_EVENT
    assert get_payload_class_for_event(event) is IssueDetectionRunCompletedPayload
    example = get_example_payload_for_event(event)
    assert set(example) == set(IssueDetectionRunCompletedPayload.__annotations__)


def test_deliver_sends_the_payload_to_the_store_given():
    store = mock.Mock()
    payload = IssueDetectionRunCompletedPayload.example()

    with mock.patch("mlflow.webhooks.issue_detection.deliver_webhook") as deliver:
        deliver_issue_detection_run_completed_webhook(payload, store, wait=True)

    deliver.assert_called_once_with(
        event=ISSUE_DETECTION_RUN_COMPLETED_EVENT, payload=payload, store=store, wait=True
    )


def test_deliver_looks_up_the_registry_store_when_none_is_given():
    store = mock.Mock()

    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store", return_value=store),
        mock.patch("mlflow.webhooks.issue_detection.deliver_webhook") as deliver,
    ):
        deliver_issue_detection_run_completed_webhook(IssueDetectionRunCompletedPayload.example())

    assert deliver.call_args.kwargs["store"] is store
    assert deliver.call_args.kwargs["wait"] is False


def test_deliver_skips_when_there_is_no_registry_store():
    with (
        mock.patch(
            "mlflow.server.handlers._get_model_registry_store",
            side_effect=Exception("no registry"),
        ),
        mock.patch("mlflow.webhooks.issue_detection.deliver_webhook") as deliver,
    ):
        deliver_issue_detection_run_completed_webhook(IssueDetectionRunCompletedPayload.example())

    deliver.assert_not_called()
