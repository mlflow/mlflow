from dataclasses import fields
from typing import Annotated, Any, Literal

from pydantic import Field

from mlflow.entities import AssessmentSource, Expectation, Feedback, TraceInfo
from mlflow.entities.assessment import ExpectationValue, FeedbackValue
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import ToolContext
from mlflow.mcp.tools._types import (
    AssessmentInfo,
    AssessmentRef,
    PageToken,
    TracePage,
    TraceResult,
    TraceTag,
    stringify_assessment_metadata,
)
from mlflow.protos import service_pb2
from mlflow.store.tracking import SEARCH_TRACES_DEFAULT_MAX_RESULTS
from mlflow.utils.jsonpath_utils import (
    filter_json_by_fields,
    split_path_respecting_backticks,
    validate_field_paths,
)

TraceId = Annotated[str, Field(description="Use info.trace_id from a search_traces result.")]
AssessmentId = Annotated[
    str, Field(description="ID of the feedback or expectation on this trace, not its name.")
]
ExtractFields = Annotated[
    list[str] | None,
    Field(
        description="Return only these paths within each trace, preserving their nesting. "
        "For example, ['info.execution_duration_ms', 'data.spans.*.name'] returns the duration "
        "and each span's name. Quote dotted keys with backticks: 'info.tags.`mlflow.traceName`'. "
        "Omit to return all loaded fields."
    ),
]
Verbose = Annotated[
    bool,
    Field(
        description="On an invalid extract_fields path, false shows up to 8 info paths and "
        "5 data paths in the error; true shows all suggested paths. Neither setting changes "
        "which trace fields are returned."
    ),
]
SourceType = Annotated[
    Literal["HUMAN", "LLM_JUDGE", "CODE"] | None,
    Field(description="Who produced the assessment. Supply source_id too to record the source."),
]
SourceId = Annotated[
    str | None,
    Field(description="Source identifier, e.g. an email for HUMAN or a model name for LLM_JUDGE."),
]
Metadata = Annotated[
    dict[str, Any] | None,
    Field(description="Assessment metadata. Values are stored as strings."),
]
SpanId = Annotated[
    str | None, Field(description="ID of the span being assessed. Omit to assess the whole trace.")
]


_TRACE_INFO_FIELDS = {f.name for f in fields(TraceInfo)} - {"execution_duration"} | {
    "execution_duration_ms"
}


def _known_info_path(path: str) -> bool:
    # Optional fields and map keys need not occur anywhere on the current page.
    match split_path_respecting_backticks(path):
        case ["info", field]:
            return field in _TRACE_INFO_FIELDS
        case ["info", "tags" | "trace_metadata", _]:
            return True
        case _:
            return False


def _project(
    trace_dicts: list[dict[str, Any]], fields: list[str] | None, verbose: bool
) -> list[dict[str, Any]]:
    if not fields or not trace_dicts:
        return trace_dicts
    try:
        validate_field_paths(
            [field for field in fields if not _known_info_path(field)],
            trace_dicts,
            verbose=verbose,
        )
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(str(e)) from None
    return [filter_json_by_fields(trace_dict, fields) for trace_dict in trace_dicts]


def _source(source_type: str | None, source_id: str | None) -> AssessmentSource | None:
    # As in the CLI, a source is only recorded when both parts are given.
    if source_type and source_id:
        return AssessmentSource(source_type=source_type, source_id=source_id)
    return None


def search_traces(
    ctx: ToolContext,
    /,
    experiment_id: Annotated[str, Field(description="ID of the experiment to search.")],
    filter_string: Annotated[
        str | None,
        Field(
            description="Select matching traces, e.g. \"status = 'OK' AND "
            'timestamp_ms > 1700000000000". '
            "Fields: run_id, status, timestamp_ms, execution_time_ms, name, metadata.<key>, "
            "tags.<key> (backticks for keys containing dots)."
        ),
    ] = None,
    max_results: Annotated[
        int | None,
        Field(
            description="Traces per page (1–100; default 100).",
            ge=1,
            le=SEARCH_TRACES_DEFAULT_MAX_RESULTS,
        ),
    ] = SEARCH_TRACES_DEFAULT_MAX_RESULTS,
    order_by: Annotated[
        list[str] | None,
        Field(description="Sort in this order; e.g. ['timestamp_ms DESC'] for newest first."),
    ] = None,
    page_token: PageToken = None,
    run_id: Annotated[
        str | None, Field(description="Only return traces associated with this run.")
    ] = None,
    include_spans: Annotated[
        bool,
        Field(
            description="Set false to skip loading spans when you only need info fields. "
            "Leave true to read data.spans or select span fields."
        ),
    ] = True,
    model_id: Annotated[
        str | None, Field(description="Only return traces associated with this model.")
    ] = None,
    extract_fields: ExtractFields = None,
    verbose: Verbose = False,
) -> TracePage:
    """
    Find traces in an experiment. Returns a page of traces and a next_page_token, if any.
    Each trace has info (metadata, timing, tags and assessments) and data.spans (operations).
    """
    traces = ctx.tracing.search_traces(
        locations=[experiment_id],
        filter_string=filter_string,
        max_results=SEARCH_TRACES_DEFAULT_MAX_RESULTS if max_results is None else max_results,
        order_by=order_by,
        page_token=page_token,
        run_id=run_id,
        include_spans=include_spans,
        model_id=model_id,
    )
    return TracePage(
        traces=_project([trace.to_dict() for trace in traces], extract_fields, verbose),
        next_page_token=traces.token or None,
    )


def get_trace(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    extract_fields: ExtractFields = None,
    verbose: Verbose = False,
) -> TraceResult:
    """Fetch one trace by ID. The result contains trace.info (metadata) and trace.data.spans."""
    trace_dict = ctx.tracing.get_trace(trace_id).to_dict()
    (projected,) = _project([trace_dict], extract_fields, verbose)
    return TraceResult(trace=projected)


def delete_traces(
    ctx: ToolContext,
    /,
    experiment_id: Annotated[str, Field(description="ID of the experiment to delete from.")],
    trace_ids: Annotated[
        list[str] | None,
        Field(description="IDs of traces to delete. Give this or max_timestamp_millis."),
    ] = None,
    max_timestamp_millis: Annotated[
        int | None,
        Field(
            description="Delete traces started at or before this Unix timestamp in milliseconds."
        ),
    ] = None,
    max_traces: Annotated[
        int | None, Field(description="Maximum number of traces to delete.")
    ] = None,
) -> service_pb2.DeleteTraces.Response:
    """Delete traces from an experiment, by ID or by age."""
    count = ctx.tracing.delete_traces(
        experiment_id=experiment_id,
        trace_ids=trace_ids,
        max_timestamp_millis=max_timestamp_millis,
        max_traces=max_traces,
    )
    return service_pb2.DeleteTraces.Response(traces_deleted=count)


def set_trace_tag(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    key: Annotated[str, Field(description="Tag key.")],
    value: Annotated[str, Field(description="Tag value.")],
) -> TraceTag:
    """Set a tag on a trace."""
    ctx.tracing.set_trace_tag(trace_id, key, value)
    return TraceTag(trace_id=trace_id, key=key, value=value)


def delete_trace_tag(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    key: Annotated[str, Field(description="Key of the tag to delete.")],
) -> TraceTag:
    """Delete a tag from a trace."""
    ctx.tracing.delete_trace_tag(trace_id, key)
    return TraceTag(trace_id=trace_id, key=key)


def log_trace_feedback(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    name: Annotated[str, Field(description="Feedback name, e.g. 'relevance'.")],
    value: Annotated[
        Any,
        Field(description="Feedback value: a number, string, boolean, list or object."),
    ] = None,
    source_type: SourceType = None,
    source_id: SourceId = None,
    rationale: Annotated[
        str | None, Field(description="Explanation or justification for the feedback.")
    ] = None,
    metadata: Metadata = None,
    span_id: SpanId = None,
) -> AssessmentInfo:
    """Log feedback (an evaluation score) to a trace."""
    assessment = Feedback(
        name=name,
        value=value,
        source=_source(source_type, source_id),
        rationale=rationale,
        metadata=stringify_assessment_metadata(metadata),
        span_id=span_id,
    )
    return AssessmentInfo.from_entity(ctx.tracing.log_assessment(trace_id, assessment))


def log_trace_expectation(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    name: Annotated[str, Field(description="Expectation name, e.g. 'expected_answer'.")],
    value: Annotated[
        Any,
        Field(description="Expected value: a string, number, boolean, list or object."),
    ],
    source_type: SourceType = None,
    source_id: SourceId = None,
    metadata: Metadata = None,
    span_id: SpanId = None,
) -> AssessmentInfo:
    """Log an expectation (a ground truth label) to a trace."""
    assessment = Expectation(
        name=name,
        value=value,
        source=_source(source_type, source_id),
        metadata=stringify_assessment_metadata(metadata),
        span_id=span_id,
    )
    return AssessmentInfo.from_entity(ctx.tracing.log_assessment(trace_id, assessment))


def get_trace_assessment(
    ctx: ToolContext, /, trace_id: TraceId, assessment_id: AssessmentId
) -> AssessmentInfo:
    """Get an assessment (feedback or expectation) of a trace."""
    return AssessmentInfo.from_entity(ctx.tracing.get_assessment(trace_id, assessment_id))


def update_trace_assessment(
    ctx: ToolContext,
    /,
    trace_id: TraceId,
    assessment_id: AssessmentId,
    value: Annotated[
        Any,
        Field(description="New value. Unchanged when omitted or null."),
    ] = None,
    rationale: Annotated[
        str | None, Field(description="New rationale (feedback only). Unchanged when omitted.")
    ] = None,
    metadata: Annotated[
        dict[str, Any] | None,
        Field(description="New metadata. Values are stored as strings. Unchanged when omitted."),
    ] = None,
) -> AssessmentInfo:
    """
    Update the value, rationale or metadata of an assessment. Its name cannot be changed.
    """
    client = ctx.tracing
    existing = client.get_assessment(trace_id, assessment_id)
    feedback = None
    expectation = None
    if value is not None:
        if isinstance(existing, Feedback):
            feedback = FeedbackValue(value=value)
        elif isinstance(existing, Expectation):
            expectation = ExpectationValue(value=value)
        else:
            raise MlflowException.invalid_parameter_value(
                "Only feedback and expectations have values."
            )
    if rationale is not None and not isinstance(existing, Feedback):
        raise MlflowException.invalid_parameter_value(
            "Only feedback assessments support rationale."
        )
    if value is None and rationale is None and metadata is None:
        return AssessmentInfo.from_entity(existing)
    updated = client.store.update_assessment(
        trace_id,
        assessment_id,
        feedback=feedback,
        expectation=expectation,
        rationale=rationale,
        metadata=stringify_assessment_metadata(metadata),
    )
    return AssessmentInfo.from_entity(updated)


def delete_trace_assessment(
    ctx: ToolContext, /, trace_id: TraceId, assessment_id: AssessmentId
) -> AssessmentRef:
    """Delete an assessment from a trace."""
    ctx.tracing.delete_assessment(trace_id, assessment_id)
    return AssessmentRef(trace_id=trace_id, assessment_id=assessment_id)
