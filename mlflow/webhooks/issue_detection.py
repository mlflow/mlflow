"""The ``issue_detection_run.completed`` webhook event."""

import logging
from collections.abc import Iterable, Mapping
from concurrent.futures import Future

from mlflow.entities.issue import Issue, IssueSeverity, IssueStatus
from mlflow.entities.run import Run
from mlflow.entities.run_status import RunStatus
from mlflow.entities.webhook import WebhookAction, WebhookEntity, WebhookEvent
from mlflow.store.model_registry.abstract_store import AbstractStore
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_TRIGGER,
    MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
    MLFLOW_ISSUE_DETECTION_WINDOW_END,
    MLFLOW_ISSUE_DETECTION_WINDOW_START,
)
from mlflow.webhooks.delivery import deliver_webhook
from mlflow.webhooks.types import IssueDetectionRunCompletedPayload, IssueDetectionRunIssue

_logger = logging.getLogger(__name__)
_MAX_ISSUE_SUMMARY_LENGTH = 300

ISSUE_DETECTION_RUN_COMPLETED_EVENT = WebhookEvent(
    WebhookEntity.ISSUE_DETECTION_RUN, WebhookAction.COMPLETED
)


def _int_tag(tags: Mapping[str, str], key: str) -> int | None:
    try:
        return int(tags[key])
    except (KeyError, TypeError, ValueError):
        return None


def _float_tag(tags: Mapping[str, str], key: str) -> float | None:
    try:
        return float(tags[key])
    except (KeyError, TypeError, ValueError):
        return None


def _short_summary(description: str) -> str:
    summary = " ".join(description.split())
    if len(summary) <= _MAX_ISSUE_SUMMARY_LENGTH:
        return summary
    prefix_length = _MAX_ISSUE_SUMMARY_LENGTH - len("...")
    boundary = summary.rfind(" ", 0, prefix_length + 1)
    # A single overlong word has no boundary; keep a useful prefix within the same limit.
    return summary[: boundary if boundary >= 0 else prefix_length] + "..."


def _issue_entry(issue: Issue) -> IssueDetectionRunIssue:
    return IssueDetectionRunIssue(
        issue_id=issue.issue_id,
        title=issue.name,
        short_summary=_short_summary(issue.description),
        severity=str(issue.severity) if issue.severity is not None else None,
        categories=[str(category) for category in issue.categories or []],
    )


def issue_detection_run_completed_payload(
    run: Run,
    *,
    experiment_name: str | None,
    issues: Iterable[Issue] = (),
    new_issue_ids: Iterable[str] = (),
) -> IssueDetectionRunCompletedPayload | None:
    """
    The ``issue_detection_run.completed`` payload for a detection run that has ended.

    Read from the run's status and tags rather than handed over by each caller, so that every way
    a run can end -- scheduled or on demand, finished, over zero traces, or failed -- describes
    itself the same way. Canceled runs have no payload. The tags are the ones the run was created
    with and the ones the job records before it ends the run.

    Args:
        run: The detection run, already terminated.
        experiment_name: The name of the run's experiment, or None when it could not be read.
        issues: The issues the run reported, both new and found again. Empty for a run that
            failed or had no traces to analyze.
        new_issue_ids: Which of ``issues`` the run filed.
    """
    tags = run.data.tags
    if run.info.status == RunStatus.to_string(RunStatus.KILLED):
        return None
    trace_count = _int_tag(tags, "total_traces")
    outcome = "FAILED" if run.info.status == RunStatus.to_string(RunStatus.FAILED) else "COMPLETED"
    new_ids = set(new_issue_ids)
    issues = list(issues)
    return IssueDetectionRunCompletedPayload(
        run_id=run.info.run_id,
        experiment_id=run.info.experiment_id,
        experiment_name=experiment_name,
        trigger=(
            "SCHEDULED"
            if tags.get(MLFLOW_ISSUE_DETECTION_TRIGGER) == MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE
            else "ON_DEMAND"
        ),
        outcome=outcome,
        # Exception messages can contain model outputs derived from private traces.
        error_message="Issue detection failed. See the detection run for details."
        if outcome == "FAILED"
        else None,
        model=tags.get("model"),
        start_time_ms=run.info.start_time,
        end_time_ms=run.info.end_time,
        trace_count=trace_count,
        analyzed_trace_count=_int_tag(tags, "total_traces_analyzed"),
        window_start_time_ms=_int_tag(tags, MLFLOW_ISSUE_DETECTION_WINDOW_START),
        window_end_time_ms=_int_tag(tags, MLFLOW_ISSUE_DETECTION_WINDOW_END),
        total_cost_usd=_float_tag(tags, "total_cost_usd"),
        new_issues=[_issue_entry(issue) for issue in issues if issue.issue_id in new_ids],
        updated_issues=[
            _issue_entry(issue)
            for issue in issues
            if issue.issue_id not in new_ids
            and issue.status == IssueStatus.PENDING
            and issue.severity in (IssueSeverity.LOW, IssueSeverity.MEDIUM, IssueSeverity.HIGH)
        ],
    )


def get_webhook_store() -> AbstractStore | None:
    """
    The model registry store webhooks are registered in, or ``None`` when there is none.

    Webhooks live in the registry store rather than the tracking store detection runs live in, so
    the event has to look it up separately. A failure to build it skips the notification rather
    than failing the run the event describes.
    """
    # Imported here: the handlers module imports the detection job, which imports this one.
    from mlflow.server.handlers import _get_model_registry_store

    try:
        return _get_model_registry_store()
    except Exception:
        _logger.debug("No model registry store to deliver webhooks from", exc_info=True)
        return None


def deliver_issue_detection_run_completed_webhook(
    payload: IssueDetectionRunCompletedPayload,
    store: AbstractStore | None = None,
    *,
    wait: bool = False,
) -> list[Future[None]] | None:
    """
    Fire ``issue_detection_run.completed``.

    Args:
        payload: The run's payload, from :py:func:`issue_detection_run_completed_payload`.
        store: The registry store to read webhooks from. Looked up when omitted.
        wait: Block until the deliveries finish, for callers in a process that exits right after.
    """
    if store is None and (store := get_webhook_store()) is None:
        return None
    return deliver_webhook(
        event=ISSUE_DETECTION_RUN_COMPLETED_EVENT, payload=payload, store=store, wait=wait
    )
