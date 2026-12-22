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
        "description": "Search requests exceed the configured timeout.",
        "status": IssueStatus.PENDING,
        "severity": IssueSeverity.LOW,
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
                "short_summary": "Search requests exceed the configured timeout.",
                "severity": "high",
                "categories": ["correctness", "refunds"],
            }
        ],
        updated_issues=[
            {
                "issue_id": "iss-old",
                "title": "Title of iss-old",
                "short_summary": "Search requests exceed the configured timeout.",
                "severity": "low",
                "categories": [],
            }
        ],
    )


def test_the_payload_includes_a_bounded_summary_without_the_full_issue_record():
    description = "Slow search results " * 30 + "PRIVATE TRACE BODY"
    payload = issue_detection_run_completed_payload(
        _run(total_traces="1"),
        experiment_name="e",
        issues=[_issue("iss-new", description=description)],
        new_issue_ids=["iss-new"],
    )

    entry = payload["new_issues"][0]
    assert entry["short_summary"].startswith("Slow search results")
    assert entry["short_summary"].endswith("...")
    assert len(entry["short_summary"]) <= 300
    assert "description" not in entry
    assert "root_causes" not in entry
    assert description not in str(payload)
    assert "PRIVATE TRACE BODY" not in str(payload)
    assert "Also from a trace" not in str(payload)


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("", ""),
        ("\n\t ", ""),
        ("\n  Cache\u00a0misses\t delay\r\n tool  calls.  ", "Cache misses delay tool calls."),
        ("a" * 300, "a" * 300),
        ("a" * 300 + "\n ", "a" * 300),
        ("a" * 301, "a" * 297 + "..."),
        ("a" * 290 + " boundary after", "a" * 290 + "..."),
        ("a" * 291 + " short more", "a" * 291 + " short..."),
    ],
)
def test_issue_summaries_collapse_whitespace_and_respect_word_and_length_boundaries(
    description, expected
):
    payload = issue_detection_run_completed_payload(
        _run(total_traces="1"),
        experiment_name="e",
        issues=[_issue("iss-new", description=description)],
        new_issue_ids=["iss-new"],
    )

    assert payload["new_issues"][0]["short_summary"] == expected


@pytest.mark.parametrize("status", list(IssueStatus))
@pytest.mark.parametrize("severity", [None, *IssueSeverity])
def test_updated_issues_only_include_pending_issues_with_actionable_severity(status, severity):
    payload = issue_detection_run_completed_payload(
        _run(total_traces="1"),
        experiment_name="e",
        issues=[_issue("iss-existing", status=status, severity=severity)],
    )

    expected_ids = (
        ["iss-existing"]
        if status == IssueStatus.PENDING
        and severity in (IssueSeverity.LOW, IssueSeverity.MEDIUM, IssueSeverity.HIGH)
        else []
    )
    assert [issue["issue_id"] for issue in payload["updated_issues"]] == expected_ids
    assert payload["new_issues"] == []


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
def test_a_finished_run_over_zero_traces_is_completed(trigger):
    tags = {"total_traces": "0", "total_traces_analyzed": "0", "total_cost_usd": "0.0"}
    if trigger:
        tags[MLFLOW_ISSUE_DETECTION_TRIGGER] = trigger

    payload = issue_detection_run_completed_payload(_run(**tags), experiment_name="e")

    assert payload["outcome"] == "COMPLETED"
    assert payload["trace_count"] == 0
    assert payload["analyzed_trace_count"] == 0
    assert payload["total_cost_usd"] == 0.0
    assert payload["new_issues"] == []
    assert payload["updated_issues"] == []


@pytest.mark.parametrize(
    "error", ["MlflowException: no API key", "ValidationError: synthetic trace text", ""]
)
def test_a_failed_run_keeps_detailed_errors_on_the_run(error):
    run = _run(
        RunStatus.FAILED,
        total_traces="5",
        **{MLFLOW_ISSUE_DETECTION_ERROR: error},
    )

    payload = issue_detection_run_completed_payload(run, experiment_name="e")

    assert payload["outcome"] == "FAILED"
    assert payload["error_message"] == "Issue detection failed. See the detection run for details."
    assert run.data.tags[MLFLOW_ISSUE_DETECTION_ERROR] == error
    assert payload["analyzed_trace_count"] is None
    assert payload["total_cost_usd"] is None


def test_a_failed_run_with_zero_traces_is_still_failed():
    payload = issue_detection_run_completed_payload(
        _run(RunStatus.FAILED, total_traces="0"), experiment_name="e"
    )

    assert payload["outcome"] == "FAILED"


@pytest.mark.parametrize("trigger", [None, MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE])
def test_a_canceled_run_has_no_payload(trigger):
    run = _run(RunStatus.KILLED, total_traces="5", **{MLFLOW_ISSUE_DETECTION_ERROR: "stale"})
    if trigger:
        run.data.tags[MLFLOW_ISSUE_DETECTION_TRIGGER] = trigger

    payload = issue_detection_run_completed_payload(run, experiment_name="e")

    assert payload is None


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
