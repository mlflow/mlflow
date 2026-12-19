"""
OTLP/HTTP logs endpoint that attaches GenAI events sent as log records, such as
``gen_ai.client.inference.operation.details``, as span events on the spans they reference.
The store appends them under the trace row lock and re-translates the spans as ``/v1/traces`` does.
Events that arrive before their span are held until the span is logged.
"""

import asyncio
import base64
import json
import logging
from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse
from google.protobuf.json_format import Error as ProtoJsonError
from google.protobuf.json_format import MessageToDict
from google.protobuf.json_format import Parse as ParseJsonProto
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.logs.v1.logs_pb2 import LogRecord

from mlflow.environment_variables import MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST
from mlflow.exceptions import MlflowException, MlflowNotImplementedException
from mlflow.server.handlers import _get_tracking_store
from mlflow.store.tracing.abstract_store import SpanEventAppend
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
_OTLP_JSON_HEX_ID_FIELDS = ("traceId", "spanId")

_logger = logging.getLogger(__name__)

otel_logs_router = APIRouter(prefix=OTLP_LOGS_PATH, tags=["OpenTelemetry"])


def _convert_otlp_json_log_ids_to_base64(body: bytes) -> bytes:
    # OTLP JSON encodes IDs as hex, but protobuf's JSON mapping expects base64 for bytes fields.
    data = json.loads(body)
    for resource_logs in data.get("resourceLogs", []):
        for scope_logs in resource_logs.get("scopeLogs", []):
            for record in scope_logs.get("logRecords", []):
                for field in _OTLP_JSON_HEX_ID_FIELDS:
                    if hex_val := record.get(field):
                        record[field] = base64.b64encode(bytes.fromhex(hex_val)).decode("ascii")
    return json.dumps(data).encode("utf-8")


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
) -> tuple[list[SpanEventAppend], int]:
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
                    SpanEventAppend(
                        trace_id=generate_mlflow_trace_id_from_otel_trace_id(trace_id),
                        span_id=encode_span_id(span_id) if span_id else None,
                        event=event,
                    )
                )
    return pending, rejected


def _build_response(media_type: str, rejected: int) -> Response:
    response_message = ExportLogsServiceResponse()
    if rejected:
        response_message.partial_success.rejected_log_records = rejected
        response_message.partial_success.error_message = (
            "Log records were rejected because they have no event name, no trace context, or "
            "reference a trace that belongs to another experiment or whose spans are archived."
        )
    # Per the OTLP spec, the response uses the same encoding as the request.
    if media_type == "application/json":
        return JSONResponse(content=MessageToDict(response_message), status_code=200)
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
    """Attach GenAI events sent as OTLP/HTTP log records (protobuf or JSON) to existing spans."""
    if not x_mlflow_experiment_id.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"The '{MLFLOW_EXPERIMENT_ID_HEADER}' header must not be empty.",
        )

    media_type = content_type.split(";")[0].strip() if content_type else None
    if media_type not in ("application/x-protobuf", "application/json"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid Content-Type: {content_type}. "
            "Expected: application/x-protobuf or application/json",
        )

    body = await request.body()
    if content_encoding:
        body = decompress_otlp_body(body, content_encoding.lower())

    parsed_request = ExportLogsServiceRequest()
    try:
        if media_type == "application/json":
            body = _convert_otlp_json_log_ids_to_base64(body)
            ParseJsonProto(body, parsed_request, ignore_unknown_fields=True)
        else:
            parsed_request.ParseFromString(body)
    except (
        DecodeError,
        ProtoJsonError,
        json.JSONDecodeError,
        ValueError,
        AttributeError,
        TypeError,
    ):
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
        return _build_response(media_type, rejected)

    store = _get_tracking_store()
    try:
        unmatched = await asyncio.to_thread(
            store.append_span_events, x_mlflow_experiment_id, pending
        )
    except MlflowNotImplementedException:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail=f"OTLP log ingestion is not supported by {store.__class__.__name__}",
        )
    except MlflowException as e:
        return JSONResponse(
            status_code=e.get_http_status_code(), content=json.loads(e.serialize_as_json())
        )

    return _build_response(media_type, rejected + unmatched)
