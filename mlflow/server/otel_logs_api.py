"""
OTLP/HTTP logs endpoint that attaches GenAI events sent as log records, such as
``gen_ai.client.inference.operation.details``, as span events on the spans they reference.
Updated spans are re-logged with ``log_spans`` so they get the same translation as ``/v1/traces``.
"""

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord

from mlflow.entities.span import Span
from mlflow.entities.trace import Trace
from mlflow.environment_variables import MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST
from mlflow.exceptions import MlflowException
from mlflow.server.handlers import _get_tracking_store
from mlflow.tracing.constant import SpansLocation, TraceTagKey
from mlflow.tracing.utils import encode_span_id, generate_mlflow_trace_id_from_otel_trace_id
from mlflow.tracing.utils.otlp import (
    MLFLOW_EXPERIMENT_ID_HEADER,
    OTLP_LOGS_PATH,
    _decode_otel_proto_anyvalue,
    _otel_proto_bytes_to_id,
    decompress_otlp_body,
)

# Older OTel SDKs carry the event name in this attribute instead of ``LogRecord.event_name``.
_EVENT_NAME_ATTRIBUTE = "event.name"
_PRIMITIVE_TYPES = (str, bool, int, float)

_logger = logging.getLogger(__name__)

otel_logs_router = APIRouter(prefix=OTLP_LOGS_PATH, tags=["OpenTelemetry"])


@dataclass(frozen=True)
class _PendingEvent:
    trace_id: str
    # None targets the trace's root span.
    span_id: str | None
    event: dict[str, Any]


def _to_event_attribute_value(value: Any) -> Any:
    # Span event attributes only hold primitives and homogeneous primitive arrays, so structured
    # values are stored as JSON and ``bytes_value`` as base64 (as in OTLP JSON).
    if isinstance(value, bytes):
        return base64.b64encode(value).decode("ascii")
    if isinstance(value, _PRIMITIVE_TYPES):
        return value
    if isinstance(value, list) and all(isinstance(v, _PRIMITIVE_TYPES) for v in value):
        if len({type(v) for v in value}) <= 1:
            return value
    return json.dumps(value, default=lambda v: base64.b64encode(v).decode("ascii"))


def _log_record_to_event(record: LogRecord) -> dict[str, Any] | None:
    attributes = {attr.key: _decode_otel_proto_anyvalue(attr.value) for attr in record.attributes}
    name = record.event_name or attributes.pop(_EVENT_NAME_ATTRIBUTE, None)
    if not name:
        return None
    attributes.pop(_EVENT_NAME_ATTRIBUTE, None)

    body = _decode_otel_proto_anyvalue(record.body)
    if isinstance(body, dict):
        # Legacy GenAI events (e.g. ``gen_ai.user.message``) put ``content``/``role`` in the body.
        for key, value in body.items():
            attributes.setdefault(key, value)
    elif body is not None:
        attributes.setdefault("body", body)

    return {
        "name": str(name),
        "time_unix_nano": record.time_unix_nano or record.observed_time_unix_nano,
        "attributes": {
            key: _to_event_attribute_value(value)
            for key, value in attributes.items()
            if value is not None
        },
    }


def _collect_pending_events(
    parsed_request: ExportLogsServiceRequest,
) -> tuple[list[_PendingEvent], int]:
    pending = []
    rejected = 0
    for resource_logs in parsed_request.resource_logs:
        for scope_logs in resource_logs.scope_logs:
            for record in scope_logs.log_records:
                trace_id = _otel_proto_bytes_to_id(record.trace_id)
                event = _log_record_to_event(record)
                if not trace_id or event is None:
                    rejected += 1
                    continue
                span_id = _otel_proto_bytes_to_id(record.span_id)
                pending.append(
                    _PendingEvent(
                        trace_id=generate_mlflow_trace_id_from_otel_trace_id(trace_id),
                        span_id=encode_span_id(span_id) if span_id else None,
                        event=event,
                    )
                )
    return pending, rejected


def _attach_events(traces: list[Trace], pending: list[_PendingEvent]) -> tuple[list[Span], int]:
    # Returns the spans that changed and the number of events whose span was not found.
    spans_by_key = {}
    root_span_ids = {}
    for trace in traces:
        for span in trace.data.spans:
            spans_by_key[(span.trace_id, span.span_id)] = span
            if span.parent_id is None:
                root_span_ids[span.trace_id] = span.span_id

    updated_span_dicts: dict[tuple[str, str], dict[str, Any]] = {}
    unmatched = 0
    for item in pending:
        span_id = item.span_id or root_span_ids.get(item.trace_id)
        key = (item.trace_id, span_id)
        if span_id is None or key not in spans_by_key:
            unmatched += 1
            continue
        span_dict = updated_span_dicts.get(key) or spans_by_key[key].to_dict()
        span_dict["events"].append(item.event)
        updated_span_dicts[key] = span_dict

    return [Span.from_dict(d) for d in updated_span_dicts.values()], unmatched


def _build_response(rejected: int) -> Response:
    response_message = ExportLogsServiceResponse()
    if rejected:
        response_message.partial_success.rejected_log_records = rejected
        response_message.partial_success.error_message = (
            "Log records were rejected because they have no event name, no trace context, or "
            "reference a trace or span that MLflow has not received in this experiment."
        )
    return Response(
        content=response_message.SerializeToString(),
        media_type="application/x-protobuf",
        status_code=200,
    )


@otel_logs_router.post("", status_code=200)
async def export_logs(
    request: Request,
    x_mlflow_experiment_id: str = Header(..., alias=MLFLOW_EXPERIMENT_ID_HEADER),
    content_type: str | None = Header(default=None),
    content_encoding: str | None = Header(default=None),
) -> Response:
    """Attach GenAI events sent as OTLP/HTTP protobuf log records to spans in the experiment."""
    if not x_mlflow_experiment_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The '{MLFLOW_EXPERIMENT_ID_HEADER}' header must not be empty.",
        )

    media_type = content_type.split(";")[0].strip() if content_type else None
    if media_type != "application/x-protobuf":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid Content-Type: {content_type}. Expected: application/x-protobuf",
        )

    body = await request.body()
    if content_encoding:
        body = decompress_otlp_body(body, content_encoding.lower())

    parsed_request = ExportLogsServiceRequest()
    try:
        parsed_request.ParseFromString(body)
    except DecodeError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid OpenTelemetry format"
        )

    max_records = MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST.get()
    num_records = sum(
        len(scope_logs.log_records)
        for resource_logs in parsed_request.resource_logs
        for scope_logs in resource_logs.scope_logs
    )
    if num_records > max_records:
        # OTel exporters don't print response bodies, so log the rejection server-side.
        _logger.warning(
            "Rejecting OTLP log export request to %s: it contains %d log records, which exceeds "
            "the maximum of %d set by %s.",
            OTLP_LOGS_PATH,
            num_records,
            max_records,
            MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST.name,
        )
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"OTLP log export request contains {num_records} log records, which exceeds the "
                f"maximum of {max_records} per request. Send smaller batches or set "
                f"{MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST.name} to raise this limit."
            ),
        )

    pending, rejected = _collect_pending_events(parsed_request)
    if not pending:
        return _build_response(rejected)

    store = _get_tracking_store()
    trace_ids = sorted({item.trace_id for item in pending})
    try:
        # Scoping by experiment keeps senders out of traces in experiments they can't write to.
        trace_infos = await asyncio.to_thread(
            store.batch_get_trace_infos, trace_ids, experiment_ids=[x_mlflow_experiment_id]
        )
        # Legacy (artifact repository) and archived traces can't be updated; reject their events.
        writable_trace_ids = [
            info.trace_id
            for info in trace_infos
            if info.tags.get(TraceTagKey.SPANS_LOCATION) == SpansLocation.TRACKING_STORE.value
        ]
        traces = await asyncio.to_thread(
            store.batch_get_traces, writable_trace_ids, experiment_ids=[x_mlflow_experiment_id]
        )
        updated_spans, unmatched = _attach_events(traces, pending)
        if updated_spans:
            await store.log_spans_async(x_mlflow_experiment_id, updated_spans)
    except NotImplementedError:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"OTLP log ingestion is not supported by {store.__class__.__name__}",
        )
    except MlflowException as e:
        return JSONResponse(
            status_code=e.get_http_status_code(), content=json.loads(e.serialize_as_json())
        )

    return _build_response(rejected + unmatched)
