"""
Shared argument types and result models for the MLflow MCP tools.

Tools that mirror a REST response use its protobuf instead. These models describe MCP-specific
results: field projections, composite operations, and confirmations for writes where REST
returns an empty body.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from mlflow.entities import Assessment, Expectation, Feedback

View = Annotated[
    Literal["active_only", "deleted_only", "all"], Field(description="Lifecycle view.")
]
OrderBy = Annotated[list[str] | None, Field(description="Ordered list of sort clauses.")]
PageToken = Annotated[
    str | None,
    Field(
        description="Omit for the first page. For the next page, pass the previous result's "
        "next_page_token and keep the same search criteria."
    ),
]


class ExperimentRef(BaseModel):
    experiment_id: str
    name: str | None = None


class ExperimentUpdate(BaseModel):
    # One MCP call can change several archival settings; no single REST response lists them.
    experiment_id: str
    changes: list[str]


class CreatedRun(BaseModel):
    # The tool creates and then ends the run, so report its final status, not its creation status.
    run_id: str
    experiment_id: str
    run_name: str | None
    status: str


class RunRef(BaseModel):
    run_id: str


class LinkedTraces(BaseModel):
    run_id: str
    trace_ids: list[str]


# Both trace tools support extract_fields, so the caller chooses which fields appear in each trace.
class TraceResult(BaseModel):
    trace: dict[str, Any]


class TracePage(BaseModel):
    traces: list[dict[str, Any]]
    next_page_token: str | None


class TraceTag(BaseModel):
    trace_id: str
    key: str
    value: str | None = None


class AssessmentSourceInfo(BaseModel):
    source_type: str
    source_id: str | None


class AssessmentErrorInfo(BaseModel):
    error_code: str | None
    error_message: str | None


def stringify_assessment_metadata(metadata: dict[str, Any] | None) -> dict[str, str] | None:
    # Match Assessment.to_proto() even when a direct store preserves the original JSON types.
    return None if metadata is None else {key: str(value) for key, value in metadata.items()}


class AssessmentInfo(BaseModel):
    # MCP exposes one kind/value pair for both feedback and expectations instead of
    # making callers unpack the two different REST representations.
    assessment_id: str | None
    trace_id: str | None
    name: str
    kind: Literal["feedback", "expectation", "other"]
    value: Any | None = None
    error: AssessmentErrorInfo | None = None
    rationale: str | None = None
    metadata: dict[str, str] | None = None
    span_id: str | None = None
    source: AssessmentSourceInfo | None = None
    create_time_ms: int | None = None
    last_update_time_ms: int | None = None
    valid: bool | None = None
    overrides: str | None = None

    @classmethod
    def from_entity(cls, assessment: Assessment) -> "AssessmentInfo":
        value = None
        error = None
        if isinstance(assessment, Feedback):
            kind = "feedback"
            value = assessment.value
            if assessment.error_code is not None or assessment.error_message is not None:
                error = AssessmentErrorInfo(
                    error_code=assessment.error_code,
                    error_message=assessment.error_message,
                )
        elif isinstance(assessment, Expectation):
            kind = "expectation"
            value = assessment.value
        else:
            kind = "other"
        source = assessment.source
        return cls(
            assessment_id=assessment.assessment_id,
            trace_id=assessment.trace_id,
            name=assessment.name,
            kind=kind,
            value=value,
            error=error,
            rationale=assessment.rationale,
            metadata=stringify_assessment_metadata(assessment.metadata),
            span_id=assessment.span_id,
            source=AssessmentSourceInfo(source_type=source.source_type, source_id=source.source_id)
            if source is not None
            else None,
            create_time_ms=assessment.create_time_ms,
            last_update_time_ms=assessment.last_update_time_ms,
            # Only feedback supports overrides; some stores also set valid on expectations.
            valid=assessment.valid if isinstance(assessment, Feedback) else None,
            overrides=assessment.overrides,
        )


class AssessmentRef(BaseModel):
    trace_id: str
    assessment_id: str


class ScorerInfo(BaseModel):
    # The tool lists either registered scorers from REST or built-ins from the local catalog.
    name: str
    description: str | None
    # Populated for built-in scorers only.
    required_columns: list[str] | None = None
    session_level: bool | None = None
    required_args: list[str] | None = None


class ScorerList(BaseModel):
    scorers: list[ScorerInfo]


class RegisteredScorer(BaseModel):
    name: str
    experiment_id: str
    # A managed scorer backend may not return a version.
    version: int | None
