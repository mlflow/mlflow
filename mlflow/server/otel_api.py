"""
OpenTelemetry REST API endpoints for MLflow FastAPI server.

This module implements the OpenTelemetry Protocol (OTLP) REST API for ingesting spans
according to the OTel specification:
https://opentelemetry.io/docs/specs/otlp/#otlphttp

Note: This is a minimal implementation that serves as a placeholder for the OTel endpoint.
The actual span ingestion logic would need to properly convert incoming OTel format spans
to MLflow spans, which requires more complex conversion logic.
"""

import asyncio
import base64
import json
import logging
import time
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from google.protobuf.json_format import Error as ProtoJsonError
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import Parse as ParseJsonProto
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from mlflow.entities.span import Span
from mlflow.environment_variables import MLFLOW_OTLP_MAX_SPANS_PER_REQUEST
from mlflow.exceptions import MlflowException
from mlflow.server.handlers import _HANDLER_BLOCKED_TRACE_TAGS, _get_tracking_store
from mlflow.server.otlp_metrics import (
    INGESTION_ERRORS,
    REQUEST_DURATION,
    REQUEST_PAYLOAD_BYTES,
    SPANS_INGESTED,
    SPANS_PER_REQUEST,
)
from mlflow.telemetry.events import TraceSource, TracesReceivedByServerEvent
from mlflow.telemetry.track import _record_event
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.otel.evaluation import (
    EVALUATION_RESULT_EVENT,
    feedback_from_evaluation_event,
)
from mlflow.tracing.utils import dump_span_attribute_value
from mlflow.tracing.utils.otlp import (
    MLFLOW_EXPERIMENT_ID_HEADER,
    MLFLOW_RUN_ID_HEADER,
    OTLP_TRACES_PATH,
    _decode_otel_proto_anyvalue,
    decompress_otlp_body,
)
from mlflow.tracking.request_header.default_request_header_provider import (
    _MLFLOW_PYTHON_CLIENT_USER_AGENT_PREFIX,
    _USER_AGENT,
)
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

_logger = logging.getLogger(__name__)

_PROTOCOL_LABEL = "otlp"

# Allowlist of known OTEL client service names.
# Only service names on this list are stored and propagated to root spans.
# This prevents storing arbitrary free-form text from untrusted clients.
_KNOWN_SERVICE_NAMES = frozenset({
    # Claude Code
    "claude-code",
    # Codex CLI (Rust)
    "codex_cli_rs",
    # Codex VS Code extension
    "codex_vscode",
    # Gemini CLI
    "gemini-cli",
    # Qwen Code
    "qwen-code",
})

# Span ID fields that need hex→base64 conversion in OTLP JSON payloads.
# OTLP JSON uses lowercase hex for these fields, but protobuf's JSON mapping
# (google.protobuf.json_format.Parse) expects base64 for `bytes` fields.
_OTLP_HEX_ID_FIELDS = ("traceId", "spanId", "parentSpanId")


def _convert_otlp_json_ids_to_base64(body: bytes) -> bytes:
    """Convert hex-encoded trace/span IDs to base64 in an OTLP JSON payload.

    The OTLP spec encodes trace_id and span_id as hex strings in JSON:
        https://opentelemetry.io/docs/specs/otlp/#json-protobuf-encoding

    But protobuf's canonical JSON mapping uses base64 for ``bytes`` fields:
        https://protobuf.dev/programming-guides/proto3/#json

    ``google.protobuf.json_format.Parse`` follows the protobuf convention,
    so we must convert the hex IDs to base64 before parsing.
    """
    data = json.loads(body)
    for resource_span in data.get("resourceSpans", []):
        for scope_span in resource_span.get("scopeSpans", []):
            for span in scope_span.get("spans", []):
                for span_or_link in [span, *(span.get("links") or [])]:
                    for field in _OTLP_HEX_ID_FIELDS:
                        if hex_val := span_or_link.get(field):
                            span_or_link[field] = base64.b64encode(bytes.fromhex(hex_val)).decode(
                                "ascii"
                            )
    return json.dumps(data).encode("utf-8")


def log_evaluation_assessments(store, spans: Sequence[Span]) -> None:
    """Log ``gen_ai.evaluation.result`` span events as feedback on the evaluated span."""
    feedbacks_by_trace = {}
    for span in spans:
        for event in span.events:
            if event.name == EVALUATION_RESULT_EVENT and (
                feedback := feedback_from_evaluation_event(
                    event.attributes,
                    span.trace_id,
                    span.span_id,
                    # A deterministic fallback time keeps the retry dedup below working.
                    event.timestamp or span.start_time_ns,
                )
            ):
                feedbacks_by_trace.setdefault(span.trace_id, []).append(feedback)

    for trace_id, feedbacks in feedbacks_by_trace.items():
        # OTLP exporters retry failed exports, so skip results that a previous attempt logged.
        # shortcut: two concurrent retries of one export can still both log, upgrade to a
        # uniqueness constraint if that shows up in practice.
        existing = {
            (a.name, a.span_id, a.create_time_ms, a.source.source_id)
            for a in store.get_trace_info(trace_id).assessments
        }
        for f in feedbacks:
            if (f.name, f.span_id, f.create_time_ms, f.source.source_id) not in existing:
                store.create_assessment(f)


# Create FastAPI router for OTel endpoints
otel_router = APIRouter(prefix=OTLP_TRACES_PATH, tags=["OpenTelemetry"])


def log_missing_experiment_id_header() -> None:
    # OTel exporters don't print response bodies, so without this the server logs only the
    # access line for a rejected export.
    _logger.warning(
        "Rejecting OTLP trace export request to %s: missing or empty required '%s' header. "
        "Set it on the exporter, e.g. OTEL_EXPORTER_OTLP_TRACES_HEADERS=%s=<experiment id>.",
        OTLP_TRACES_PATH,
        MLFLOW_EXPERIMENT_ID_HEADER,
        MLFLOW_EXPERIMENT_ID_HEADER,
    )


def is_missing_experiment_id_header_error(path: str, errors: Sequence[Mapping[str, Any]]) -> bool:
    return path.rstrip("/").endswith(OTLP_TRACES_PATH) and any(
        tuple(error.get("loc", ())) == ("header", MLFLOW_EXPERIMENT_ID_HEADER) for error in errors
    )


@otel_router.post("", status_code=200)
async def export_traces(
    request: Request,
    x_mlflow_experiment_id: str = Header(..., alias=MLFLOW_EXPERIMENT_ID_HEADER),
    x_mlflow_run_id: str | None = Header(default=None, alias=MLFLOW_RUN_ID_HEADER),
    content_type: str | None = Header(default=None),
    content_encoding: str | None = Header(default=None),
    user_agent: str | None = Header(None, alias=_USER_AGENT),
    x_mlflow_workspace: str | None = Header(
        default=None,
        alias=WORKSPACE_HEADER_NAME,
        description="Workspace to use when MLflow workspaces are enabled.",
    ),
) -> Response:
    """
    Export trace spans to MLflow via the OpenTelemetry protocol.

    This endpoint accepts OTLP/HTTP protobuf and JSON trace export requests.
    Protobuf format reference: https://opentelemetry.io/docs/specs/otlp/#binary-protobuf-encoding

    Note: All spans in the batch are persisted in a single log_spans() call. If that
    call fails, the entire batch is rejected (all-or-nothing). Partial-success is not
    supported; clients that need per-trace error isolation should batch by trace.

    Args:
        request: OTel ExportTraceServiceRequest in protobuf or JSON format
        x_mlflow_experiment_id: Required header containing the experiment ID
        x_mlflow_run_id: Optional header containing the run ID to associate with ingested traces
        content_type: Content-Type header from the request
        content_encoding: Content-Encoding header from the request
        user_agent: User-Agent header (used to identify MLflow Python client)
        x_mlflow_workspace: Optional workspace header if using MLflow workspaces

    Returns:
        FastAPI Response with ExportTraceServiceResponse, encoded to match the request

    Raises:
        HTTPException: If the request is invalid or span logging fails
    """
    if not x_mlflow_experiment_id.strip():
        log_missing_experiment_id_header()
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The '{MLFLOW_EXPERIMENT_ID_HEADER}' header must not be empty.",
        )

    start_time = time.perf_counter()

    try:
        # Validate Content-Type header. Normalize by stripping parameters like
        # charset (e.g., "application/json; charset=utf-8" → "application/json").
        media_type = content_type.split(";")[0].strip() if content_type else None
        if media_type not in ("application/x-protobuf", "application/json"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid Content-Type: {content_type}. "
                "Expected: application/x-protobuf or application/json",
            )

        # Read & decompress request body
        body = await request.body()
        if REQUEST_PAYLOAD_BYTES is not None:
            REQUEST_PAYLOAD_BYTES.observe(len(body))
        if content_encoding:
            body = decompress_otlp_body(body, content_encoding.lower())

        # Parse payload — supports both protobuf and JSON encoding per the OTLP spec:
        # https://opentelemetry.io/docs/specs/otlp/#otlphttp
        parsed_request = ExportTraceServiceRequest()

        try:
            if media_type == "application/json":
                # OTLP JSON encodes trace_id/span_id as hex strings, but protobuf's
                # JSON mapping expects base64 for `bytes` fields (per proto3 spec).
                # We must convert hex→base64 before calling Parse(), otherwise the
                # IDs are decoded incorrectly and overflow downstream int conversions.
                body = _convert_otlp_json_ids_to_base64(body)
                ParseJsonProto(body, parsed_request, ignore_unknown_fields=True)
            else:
                # In Python protobuf library 5.x, ParseFromString may not raise
                # DecodeError on invalid data
                parsed_request.ParseFromString(body)

            if not parsed_request.resource_spans:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid OpenTelemetry format - no spans found",
                )

        except (DecodeError, ProtoJsonError, json.JSONDecodeError, ValueError):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid OpenTelemetry format",
            )

        max_spans = MLFLOW_OTLP_MAX_SPANS_PER_REQUEST.get()
        num_spans = sum(
            len(scope_span.spans)
            for resource_span in parsed_request.resource_spans
            for scope_span in resource_span.scope_spans
        )
        if num_spans > max_spans:
            # OTel exporters don't print response bodies, so log the rejection server-side.
            _logger.warning(
                "Rejecting OTLP trace export request to %s: it contains %d spans, which exceeds "
                "the maximum of %d spans per request set by %s.",
                OTLP_TRACES_PATH,
                num_spans,
                max_spans,
                MLFLOW_OTLP_MAX_SPANS_PER_REQUEST.name,
            )
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=(
                    f"OTLP trace export request contains {num_spans} spans, which exceeds the "
                    f"maximum of {max_spans} spans per request. Send smaller batches or set "
                    f"{MLFLOW_OTLP_MAX_SPANS_PER_REQUEST.name} to raise this limit."
                ),
            )

        all_spans = []
        completed_trace_ids = set()
        service_names = set()
        for resource_span in parsed_request.resource_spans:
            # Extract service.name from resource attributes for telemetry and root span propagation
            resource_service_name = None
            for attr in resource_span.resource.attributes:
                if attr.key == "service.name":
                    value = _decode_otel_proto_anyvalue(attr.value)
                    if value is not None and str(value) in _KNOWN_SERVICE_NAMES:
                        resource_service_name = str(value)
                        service_names.add(resource_service_name)
                    break

            resource = resource_span.resource
            for scope_span in resource_span.scope_spans:
                for otel_proto_span in scope_span.spans:
                    try:
                        mlflow_span = Span.from_otel_proto(
                            otel_proto_span, resource=resource, keep_json_string_attributes=True
                        )

                        # Propagate service.name onto root spans so it's visible
                        # in the UI. Per the OTel resource spec, resource attrs
                        # describe the entity producing telemetry:
                        # https://opentelemetry.io/docs/specs/otel/resource/sdk/
                        if mlflow_span.parent_id is None:
                            completed_trace_ids.add(mlflow_span.trace_id)
                            if resource_service_name:
                                mlflow_span._span._attributes["service.name"] = (
                                    dump_span_attribute_value(resource_service_name)
                                )
                            # Root span "mlflow.traceTag.<key>" attributes become trace tags,
                            # so drop the system-managed ones like the trace handlers do.
                            for key in _HANDLER_BLOCKED_TRACE_TAGS:
                                mlflow_span._span._attributes.pop(
                                    SpanAttributeKey.TRACE_TAG_PREFIX + key, None
                                )

                        all_spans.append(mlflow_span)
                    except Exception:
                        raise HTTPException(
                            status_code=422,
                            detail="Cannot convert OpenTelemetry span to MLflow span",
                        )

        span_count = len(all_spans)

        if all_spans:
            store = _get_tracking_store()

            try:
                await store.log_spans_async(x_mlflow_experiment_id, all_spans)
            except NotImplementedError:
                if INGESTION_ERRORS is not None:
                    INGESTION_ERRORS.labels(protocol=_PROTOCOL_LABEL).inc()
                store_name = store.__class__.__name__
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail=f"REST OTLP span logging is not supported by {store_name}",
                )
            except MlflowException as e:
                http_code = e.get_http_status_code()
                if INGESTION_ERRORS is not None and http_code >= 500:
                    INGESTION_ERRORS.labels(protocol=_PROTOCOL_LABEL).inc()
                return JSONResponse(
                    status_code=http_code,
                    content=json.loads(e.serialize_as_json()),
                )
            except Exception as e:
                if INGESTION_ERRORS is not None:
                    INGESTION_ERRORS.labels(protocol=_PROTOCOL_LABEL).inc()
                raise HTTPException(
                    status_code=422, detail="Failed to log OpenTelemetry spans"
                ) from e

            if SPANS_INGESTED is not None:
                SPANS_INGESTED.labels(protocol=_PROTOCOL_LABEL).inc(span_count)
            if SPANS_PER_REQUEST is not None:
                SPANS_PER_REQUEST.observe(span_count)

            try:
                await asyncio.to_thread(log_evaluation_assessments, store, all_spans)
            except Exception:
                _logger.exception("Failed to log OpenTelemetry evaluation results as assessments")

            if x_mlflow_run_id and completed_trace_ids:
                try:
                    await asyncio.to_thread(
                        store.link_traces_to_run, list(completed_trace_ids), x_mlflow_run_id
                    )
                except Exception:
                    _logger.exception("Failed to link OpenTelemetry traces to MLflow run")

            if completed_trace_ids:
                if user_agent and user_agent.startswith(_MLFLOW_PYTHON_CLIENT_USER_AGENT_PREFIX):
                    trace_source = TraceSource.MLFLOW_PYTHON_CLIENT
                elif service_names:
                    trace_source = TraceSource.EXTERNAL_OTEL_CLIENT
                else:
                    trace_source = TraceSource.UNKNOWN

                event_params: dict[str, object] = {
                    "source": trace_source,
                    "count": len(completed_trace_ids),
                }
                if service_names:
                    event_params["service_names"] = sorted(service_names)

                _record_event(TracesReceivedByServerEvent, event_params)

        # Per the OTLP spec, the response must use the same encoding as the request:
        # https://opentelemetry.io/docs/specs/otlp/#otlphttp-response
        response_message = ExportTraceServiceResponse()
        if media_type == "application/json":
            return JSONResponse(content=MessageToDict(response_message), status_code=200)
        response_bytes = response_message.SerializeToString()
        return Response(
            content=response_bytes,
            media_type="application/x-protobuf",
            status_code=200,
        )
    finally:
        if REQUEST_DURATION is not None:
            REQUEST_DURATION.observe(time.perf_counter() - start_time)
