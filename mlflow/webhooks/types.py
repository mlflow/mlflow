"""Type definitions for MLflow webhook payloads.

This module contains class definitions for all webhook event payloads
that are sent when various model registry events occur.
"""

from typing import Literal, TypeAlias, TypedDict

from mlflow.entities.webhook import WebhookAction, WebhookEntity, WebhookEvent


class RegisteredModelCreatedPayload(TypedDict):
    """Payload sent when a new registered model is created.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "tags": {"example_key": "example_value"},
            "description": "An example registered model",
        }

    """

    name: str
    """The name of the registered model."""
    tags: dict[str, str]
    """Tags associated with the registered model."""
    description: str | None
    """Description of the registered model."""

    @classmethod
    def example(cls) -> "RegisteredModelCreatedPayload":
        return cls(
            name="example_model",
            tags={"example_key": "example_value"},
            description="An example registered model",
        )


class ModelVersionCreatedPayload(TypedDict):
    """Payload sent when a new model version is created.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "version": "1",
            "source": "models:/123",
            "run_id": "abcd1234abcd5678",
            "tags": {"example_key": "example_value"},
            "description": "An example model version",
        }

    """

    name: str
    """The name of the registered model."""
    version: str
    """The version of the model."""
    source: str
    """The source URI of the model version."""
    run_id: str | None
    """The run ID associated with the model version, if applicable."""
    tags: dict[str, str]
    """Tags associated with the model version."""
    description: str | None
    """Description of the model version."""

    @classmethod
    def example(cls) -> "ModelVersionCreatedPayload":
        return cls(
            name="example_model",
            version="1",
            source="models:/123",
            run_id="abcd1234abcd5678",
            tags={"example_key": "example_value"},
            description="An example model version",
        )


class ModelVersionTagSetPayload(TypedDict):
    """Payload sent when a tag is set on a model version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "version": "1",
            "key": "example_key",
            "value": "example_value",
        }

    """

    name: str
    """The name of the registered model."""
    version: str
    """The version of the model."""
    key: str
    """The tag key being set."""
    value: str
    """The tag value being set."""

    @classmethod
    def example(cls) -> "ModelVersionTagSetPayload":
        return cls(
            name="example_model",
            version="1",
            key="example_key",
            value="example_value",
        )


class ModelVersionTagDeletedPayload(TypedDict):
    """Payload sent when a tag is deleted from a model version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "version": "1",
            "key": "example_key",
        }

    """

    name: str
    """The name of the registered model."""
    version: str
    """The version of the model."""
    key: str
    """The tag key being deleted."""

    @classmethod
    def example(cls) -> "ModelVersionTagDeletedPayload":
        return cls(
            name="example_model",
            version="1",
            key="example_key",
        )


class ModelVersionAliasCreatedPayload(TypedDict):
    """
    Payload sent when an alias is created for a model version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "alias": "example_alias",
            "version": "1",
        }

    """

    name: str
    """The name of the registered model."""
    alias: str
    """The alias being created."""
    version: str
    """The version of the model the alias is being assigned to."""

    @classmethod
    def example(cls) -> "ModelVersionAliasCreatedPayload":
        return cls(
            name="example_model",
            alias="example_alias",
            version="1",
        )


class ModelVersionAliasDeletedPayload(TypedDict):
    """Payload sent when an alias is deleted from a model version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_model",
            "alias": "example_alias",
        }

    """

    name: str
    """The name of the registered model."""
    alias: str
    """The alias being deleted."""

    @classmethod
    def example(cls) -> "ModelVersionAliasDeletedPayload":
        return cls(
            name="example_model",
            alias="example_alias",
        )


class PromptCreatedPayload(TypedDict):
    """Payload sent when a new prompt is created.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "tags": {"example_key": "example_value"},
            "description": "An example prompt",
        }

    """

    name: str
    """The name of the prompt."""
    tags: dict[str, str]
    """Tags associated with the prompt."""
    description: str | None
    """Description of the prompt."""

    @classmethod
    def example(cls) -> "PromptCreatedPayload":
        return cls(
            name="example_prompt",
            tags={"example_key": "example_value"},
            description="An example prompt",
        )


class PromptVersionCreatedPayload(TypedDict):
    """Payload sent when a new prompt version is created.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "version": "1",
            "template": "Hello {{name}}!",
            "tags": {"example_key": "example_value"},
            "description": "An example prompt version",
        }

    """

    name: str
    """The name of the prompt."""
    version: str
    """The version of the prompt."""
    template: str
    """The template content of the prompt version."""
    tags: dict[str, str]
    """Tags associated with the prompt version."""
    description: str | None
    """Description of the prompt version."""

    @classmethod
    def example(cls) -> "PromptVersionCreatedPayload":
        return cls(
            name="example_prompt",
            version="1",
            template="Hello {{name}}!",
            tags={"example_key": "example_value"},
            description="An example prompt version",
        )


class PromptTagSetPayload(TypedDict):
    """Payload sent when a tag is set on a prompt.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "key": "example_key",
            "value": "example_value",
        }

    """

    name: str
    """The name of the prompt."""
    key: str
    """The tag key being set."""
    value: str
    """The tag value being set."""

    @classmethod
    def example(cls) -> "PromptTagSetPayload":
        return cls(
            name="example_prompt",
            key="example_key",
            value="example_value",
        )


class PromptTagDeletedPayload(TypedDict):
    """Payload sent when a tag is deleted from a prompt.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "key": "example_key",
        }

    """

    name: str
    """The name of the prompt."""
    key: str
    """The tag key being deleted."""

    @classmethod
    def example(cls) -> "PromptTagDeletedPayload":
        return cls(
            name="example_prompt",
            key="example_key",
        )


class PromptVersionTagSetPayload(TypedDict):
    """Payload sent when a tag is set on a prompt version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "version": "1",
            "key": "example_key",
            "value": "example_value",
        }

    """

    name: str
    """The name of the prompt."""
    version: str
    """The version of the prompt."""
    key: str
    """The tag key being set."""
    value: str
    """The tag value being set."""

    @classmethod
    def example(cls) -> "PromptVersionTagSetPayload":
        return cls(
            name="example_prompt",
            version="1",
            key="example_key",
            value="example_value",
        )


class PromptVersionTagDeletedPayload(TypedDict):
    """Payload sent when a tag is deleted from a prompt version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "version": "1",
            "key": "example_key",
        }

    """

    name: str
    """The name of the prompt."""
    version: str
    """The version of the prompt."""
    key: str
    """The tag key being deleted."""

    @classmethod
    def example(cls) -> "PromptVersionTagDeletedPayload":
        return cls(
            name="example_prompt",
            version="1",
            key="example_key",
        )


class PromptAliasCreatedPayload(TypedDict):
    """Payload sent when an alias is created for a prompt version.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "alias": "example_alias",
            "version": "1",
        }

    """

    name: str
    """The name of the prompt."""
    alias: str
    """The alias being created."""
    version: str
    """The version of the prompt the alias is being assigned to."""

    @classmethod
    def example(cls) -> "PromptAliasCreatedPayload":
        return cls(
            name="example_prompt",
            alias="example_alias",
            version="1",
        )


class PromptAliasDeletedPayload(TypedDict):
    """Payload sent when an alias is deleted from a prompt.

    Example payload:

    .. code-block:: python

        {
            "name": "example_prompt",
            "alias": "example_alias",
        }

    """

    name: str
    """The name of the prompt."""
    alias: str
    """The alias being deleted."""

    @classmethod
    def example(cls) -> "PromptAliasDeletedPayload":
        return cls(
            name="example_prompt",
            alias="example_alias",
        )


class BudgetPolicyExceededPayload(TypedDict):
    """Payload sent when a budget policy limit is exceeded.

    Example payload:

    .. code-block:: python

        {
            "budget_policy_id": "bp-abc123",
            "budget_unit": "USD",
            "budget_amount": 100.0,
            "current_spend": 105.50,
            "duration_unit": "MONTHS",
            "duration_value": 1,
            "target_scope": "ENDPOINT",
            "workspace": "default",
            "target_value": "ep-abc123",
            "window_start": 1704067200000,
        }

    """

    budget_policy_id: str
    """The unique identifier of the budget policy."""
    budget_unit: Literal["USD"]
    """The budget measurement unit (e.g. USD)."""
    budget_amount: float
    """The budget limit amount."""
    current_spend: float
    """The current cumulative spend when the limit was exceeded."""
    duration_unit: Literal["MINUTES", "HOURS", "DAYS", "WEEKS", "MONTHS"]
    """The duration unit (MINUTES, HOURS, DAYS, WEEKS, MONTHS)."""
    duration_value: int
    """The duration value."""
    target_scope: Literal["GLOBAL", "WORKSPACE", "ENDPOINT", "USER"]
    """The target scope (GLOBAL, WORKSPACE, ENDPOINT, or USER)."""
    workspace: str
    """The workspace this budget applies to."""
    target_value: str | None
    """The target this budget applies to, interpreted per target_scope: a gateway
    endpoint ID for ENDPOINT scope, a username for USER scope.
    None for GLOBAL and WORKSPACE scopes."""
    window_start: int
    """The start timestamp (milliseconds) of the current budget window."""

    @classmethod
    def example(cls) -> "BudgetPolicyExceededPayload":
        return cls(
            budget_policy_id="bp-abc123",
            budget_unit="USD",
            budget_amount=100.0,
            current_spend=105.50,
            duration_unit="MONTHS",
            duration_value=1,
            target_scope="ENDPOINT",
            workspace="default",
            target_value="ep-abc123",
            window_start=1704067200000,
        )


class IssueDetectionRunIssue(TypedDict):
    """An issue listed in an :py:class:`IssueDetectionRunCompletedPayload`.

    Carries the issue's triage fields and a bounded description summary. Full descriptions, root
    causes, and raw traces stay out of the payload. Fetch the issue with
    :py:func:`mlflow.genai.get_issue` for the full record.
    """

    issue_id: str
    """The unique identifier of the issue."""
    title: str
    """The issue's title, its ``name``."""
    short_summary: str
    """The description with whitespace collapsed, at most 300 characters including a trailing
    ``...`` when truncated. Cuts at a word boundary, or within a single overlong word."""
    severity: str | None
    """The issue's severity, such as ``high``, or None when it has none."""
    categories: list[str]
    """The categories the issue was filed under."""


class IssueDetectionRunCompletedPayload(TypedDict):
    """Payload sent when an issue detection run finishes or fails.

    Sent for scheduled runs and runs started from the UI or the API. Successful runs with no
    traces still send ``COMPLETED`` with a zero trace count. Canceled runs send no event. One
    message per run lists its new issues and the open issues it found again.

    Example payload:

    .. code-block:: python

        {
            "run_id": "abcd1234abcd5678",
            "experiment_id": "1",
            "experiment_name": "agent-quality",
            "trigger": "SCHEDULED",
            "outcome": "COMPLETED",
            "error_message": None,
            "model": "openai:/gpt-5-mini",
            "start_time_ms": 1704067200000,
            "end_time_ms": 1704067500000,
            "trace_count": 148,
            "analyzed_trace_count": 100,
            "window_start_time_ms": 1703462400000,
            "window_end_time_ms": 1704067200000,
            "total_cost_usd": 0.42,
            "new_issues": [
                {
                    "issue_id": "iss-abc123",
                    "title": "Agent answers refund questions with an outdated policy",
                    "short_summary": "The agent quotes a refund policy that no longer applies.",
                    "severity": "high",
                    "categories": ["correctness"],
                }
            ],
            "updated_issues": [
                {
                    "issue_id": "iss-def456",
                    "title": "Tool calls time out on large search results",
                    "short_summary": "Search tool calls exceed the timeout on large result sets.",
                    "severity": "medium",
                    "categories": ["latency"],
                }
            ],
        }

    """

    run_id: str
    """The MLflow run that records the detection run."""
    experiment_id: str
    """The experiment whose traces the run analyzed."""
    experiment_name: str | None
    """The experiment's name, or None when it could not be read."""
    trigger: Literal["SCHEDULED", "ON_DEMAND"]
    """``SCHEDULED`` for a run the experiment's detection schedule started, ``ON_DEMAND`` for one
    started from the UI or the API."""
    outcome: Literal["COMPLETED", "FAILED"]
    """How the run ended. Successful runs with no traces use ``COMPLETED`` and a zero
    ``trace_count``. Canceled runs send no event."""
    error_message: str | None
    """A generic failure notice. Detailed errors stay on the run and may contain trace data.
    None unless the outcome is ``FAILED``."""
    model: str | None
    """The model the run analyzed traces with, such as ``openai:/gpt-5-mini``."""
    start_time_ms: int
    """When the run started, in milliseconds since the Unix epoch."""
    end_time_ms: int | None
    """When the run ended, in milliseconds since the Unix epoch."""
    trace_count: int | None
    """How many traces the run was given to analyze, or None when it failed before it knew."""
    analyzed_trace_count: int | None
    """How many of them the model analyzed, which sampling can cap below ``trace_count``. None
    when the run failed before it finished."""
    window_start_time_ms: int | None
    """For a scheduled run, the start of the trace window it covered, in milliseconds since the
    Unix epoch. None for a run started from the UI or the API."""
    window_end_time_ms: int | None
    """For a scheduled run, the end of the trace window it covered. None otherwise."""
    total_cost_usd: float | None
    """What the run's model calls cost, or None when it is unknown."""
    new_issues: list[IssueDetectionRunIssue]
    """The issues the run filed."""
    updated_issues: list[IssueDetectionRunIssue]
    """Previously reported issues found in new traces, limited to status ``pending`` and severity
    ``low``, ``medium``, or ``high``."""

    @classmethod
    def example(cls) -> "IssueDetectionRunCompletedPayload":
        return cls(
            run_id="abcd1234abcd5678",
            experiment_id="1",
            experiment_name="agent-quality",
            trigger="SCHEDULED",
            outcome="COMPLETED",
            error_message=None,
            model="openai:/gpt-5-mini",
            start_time_ms=1704067200000,
            end_time_ms=1704067500000,
            trace_count=148,
            analyzed_trace_count=100,
            window_start_time_ms=1703462400000,
            window_end_time_ms=1704067200000,
            total_cost_usd=0.42,
            new_issues=[
                IssueDetectionRunIssue(
                    issue_id="iss-abc123",
                    title="Agent answers refund questions with an outdated policy",
                    short_summary="The agent quotes a refund policy that no longer applies.",
                    severity="high",
                    categories=["correctness"],
                )
            ],
            updated_issues=[
                IssueDetectionRunIssue(
                    issue_id="iss-def456",
                    title="Tool calls time out on large search results",
                    short_summary="Search tool calls exceed the timeout on large result sets.",
                    severity="medium",
                    categories=["latency"],
                )
            ],
        )


WebhookPayload: TypeAlias = (
    RegisteredModelCreatedPayload
    | ModelVersionCreatedPayload
    | ModelVersionTagSetPayload
    | ModelVersionTagDeletedPayload
    | ModelVersionAliasCreatedPayload
    | ModelVersionAliasDeletedPayload
    | PromptCreatedPayload
    | PromptVersionCreatedPayload
    | PromptTagSetPayload
    | PromptTagDeletedPayload
    | PromptVersionTagSetPayload
    | PromptVersionTagDeletedPayload
    | PromptAliasCreatedPayload
    | PromptAliasDeletedPayload
    | BudgetPolicyExceededPayload
    | IssueDetectionRunCompletedPayload
)

# Mapping of (entity, action) tuples to their corresponding payload classes
EVENT_TO_PAYLOAD_CLASS: dict[tuple[WebhookEntity, WebhookAction], type[WebhookPayload]] = {
    (WebhookEntity.REGISTERED_MODEL, WebhookAction.CREATED): RegisteredModelCreatedPayload,
    (WebhookEntity.MODEL_VERSION, WebhookAction.CREATED): ModelVersionCreatedPayload,
    (WebhookEntity.MODEL_VERSION_TAG, WebhookAction.SET): ModelVersionTagSetPayload,
    (WebhookEntity.MODEL_VERSION_TAG, WebhookAction.DELETED): ModelVersionTagDeletedPayload,
    (WebhookEntity.MODEL_VERSION_ALIAS, WebhookAction.CREATED): ModelVersionAliasCreatedPayload,
    (WebhookEntity.MODEL_VERSION_ALIAS, WebhookAction.DELETED): ModelVersionAliasDeletedPayload,
    (WebhookEntity.PROMPT, WebhookAction.CREATED): PromptCreatedPayload,
    (WebhookEntity.PROMPT_VERSION, WebhookAction.CREATED): PromptVersionCreatedPayload,
    (WebhookEntity.PROMPT_TAG, WebhookAction.SET): PromptTagSetPayload,
    (WebhookEntity.PROMPT_TAG, WebhookAction.DELETED): PromptTagDeletedPayload,
    (WebhookEntity.PROMPT_VERSION_TAG, WebhookAction.SET): PromptVersionTagSetPayload,
    (WebhookEntity.PROMPT_VERSION_TAG, WebhookAction.DELETED): PromptVersionTagDeletedPayload,
    (WebhookEntity.PROMPT_ALIAS, WebhookAction.CREATED): PromptAliasCreatedPayload,
    (WebhookEntity.PROMPT_ALIAS, WebhookAction.DELETED): PromptAliasDeletedPayload,
    (WebhookEntity.BUDGET_POLICY, WebhookAction.EXCEEDED): BudgetPolicyExceededPayload,
    (
        WebhookEntity.ISSUE_DETECTION_RUN,
        WebhookAction.COMPLETED,
    ): IssueDetectionRunCompletedPayload,
}


def get_example_payload_for_event(event: WebhookEvent) -> WebhookPayload:
    """Get an example payload for the given webhook event type.

    Args:
        event: The webhook event instance

    Returns:
        Example payload for the event type

    Raises:
        ValueError: If the event type is unknown
    """
    event_key = (event.entity, event.action)
    if payload_class := EVENT_TO_PAYLOAD_CLASS.get(event_key):
        return payload_class.example()

    raise ValueError(f"Unknown event type: {event.entity}.{event.action}")


def get_payload_class_for_event(event: WebhookEvent) -> type[WebhookPayload] | None:
    """Get the payload class for the given webhook event type.

    Args:
        event: The webhook event instance

    Returns:
        Payload class for the event type, or None if unknown
    """
    return EVENT_TO_PAYLOAD_CLASS.get((event.entity, event.action))
