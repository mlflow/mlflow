"""
Helpers for serializing archived trace spans as OTLP ``TracesData`` protobuf.
"""

from __future__ import annotations

import shutil
import tempfile
from io import BytesIO
from typing import Any, BinaryIO

from google.protobuf.message import DecodeError
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, TracesData

from mlflow.entities.span import Span
from mlflow.exceptions import MlflowException
from mlflow.tracing.utils.otlp import resource_to_otel_proto

TRACE_ARCHIVAL_FILENAME = "traces.pb"

_MAX_IN_MEMORY_SPANS_BYTES = 8 * 1024 * 1024
# Protobuf messages are limited to 2 GiB. Leave 1 MiB for the resource and the enclosing headers.
_MAX_SPANS_BYTES = 2**31 - 1024 * 1024


def _sort_spans_for_trace_output(spans: list[Span]) -> list[Span]:
    """Normalize archived spans to MLflow's canonical root-first display order."""
    return sorted(
        spans,
        key=lambda span: (
            0 if span.parent_id is None else 1,
            span.start_time_ns,
            span.span_id,
        ),
    )


def normalize_otel_resource_attributes(resource) -> tuple[tuple[str, Any], ...]:
    """Convert resource attributes into an order-insensitive comparable representation."""
    if resource is None:
        return ()

    return tuple(
        (str(key), _normalize_otel_resource_attribute_value(value))
        for key, value in sorted(resource.attributes.items(), key=lambda item: str(item[0]))
    )


def _normalize_otel_resource_attribute_value(value: Any) -> Any:
    if isinstance(value, dict):
        return tuple(
            (str(key), _normalize_otel_resource_attribute_value(nested_value))
            for key, nested_value in sorted(value.items(), key=lambda item: str(item[0]))
        )
    if isinstance(value, (list, tuple)):
        return tuple(_normalize_otel_resource_attribute_value(item) for item in value)
    return value


def _length_delimited_header(field_number: int, length: int) -> bytes:
    """Encode the protobuf tag and length that precede a message or bytes field."""
    header = bytearray([field_number << 3 | 2])
    while length > 0x7F:
        header.append(length & 0x7F | 0x80)
        length >>= 7
    header.append(length)
    return bytes(header)


class TracesDataPbWriter:
    """
    Serialize MLflow spans to OTLP ``TracesData`` protobuf one span at a time.

    The output is byte-identical to serializing a single ``TracesData`` message, but only the span
    being added is held in memory. Protobuf writes the total size of the spans before the spans
    themselves, so they are spooled (to disk once large) until ``write_to`` is called.

    Archived trace payloads must be non-empty and all spans must belong to the same underlying
    OTLP trace and resource.
    """

    def __init__(self) -> None:
        self._spans_file = tempfile.SpooledTemporaryFile(max_size=_MAX_IN_MEMORY_SPANS_BYTES)  # noqa: SIM115
        self._spans_size = 0
        self._otlp_trace_id: str | None = None
        self._normalized_resource: tuple[tuple[str, Any], ...] = ()
        self._resource_pb = b""

    def __enter__(self) -> TracesDataPbWriter:
        return self

    def __exit__(self, *_: object) -> None:
        self._spans_file.close()

    def add(self, span: Span) -> None:
        resource = getattr(span._span, "resource", None)
        normalized_resource = normalize_otel_resource_attributes(resource)
        if self._otlp_trace_id is None:
            self._otlp_trace_id = span._trace_id
            self._normalized_resource = normalized_resource
            self._resource_pb = resource_to_otel_proto(resource).SerializeToString()
        elif span._trace_id != self._otlp_trace_id:
            raise MlflowException.invalid_parameter_value(
                "Archived spans must belong to a single OTLP trace, but got distinct trace IDs: "
                f"{sorted([self._otlp_trace_id, span._trace_id])}"
            )
        elif normalized_resource != self._normalized_resource:
            raise MlflowException.invalid_parameter_value(
                "Archived spans must share the same OTLP resource."
            )

        span_pb = span.to_otel_proto().SerializeToString()
        header = _length_delimited_header(ScopeSpans.SPANS_FIELD_NUMBER, len(span_pb))
        self._spans_size += len(header) + len(span_pb)
        # The archive is parsed as one message on read, so never write one that is too large to
        # read back: the spans are deleted from the tracking store once archived.
        if self._spans_size > _MAX_SPANS_BYTES:
            raise MlflowException.invalid_parameter_value(
                "Archived trace payload exceeds the 2 GiB protobuf message size limit."
            )
        self._spans_file.write(header)
        self._spans_file.write(span_pb)

    def write_to(self, output: BinaryIO) -> None:
        if self._otlp_trace_id is None:
            raise MlflowException.invalid_parameter_value(
                "Archived trace payload must include at least one span."
            )

        resource_spans_head = (
            _length_delimited_header(ResourceSpans.RESOURCE_FIELD_NUMBER, len(self._resource_pb))
            + self._resource_pb
            + _length_delimited_header(ResourceSpans.SCOPE_SPANS_FIELD_NUMBER, self._spans_size)
        )
        output.write(
            _length_delimited_header(
                TracesData.RESOURCE_SPANS_FIELD_NUMBER,
                len(resource_spans_head) + self._spans_size,
            )
        )
        output.write(resource_spans_head)
        self._spans_file.seek(0)
        shutil.copyfileobj(self._spans_file, output)


def spans_to_traces_data_pb(spans: list[Span]) -> bytes:
    """Serialize MLflow spans to OTLP ``TracesData`` protobuf bytes."""
    output = BytesIO()
    with TracesDataPbWriter() as writer:
        for span in spans:
            writer.add(span)
        writer.write_to(output)
    return output.getvalue()


def traces_data_pb_to_spans(data: bytes) -> list[Span]:
    """Deserialize OTLP ``TracesData`` protobuf bytes into MLflow spans."""
    if not data:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must be a non-empty OTLP TracesData protobuf."
        )

    traces_data = TracesData()
    try:
        traces_data.ParseFromString(data)
    except DecodeError as e:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must be a valid OTLP TracesData protobuf."
        ) from e
    # Archived payloads use a single canonical OTLP wrapper shape. MLflow's trace model is a flat
    # list of spans and does not preserve ResourceSpans / ScopeSpans groupings as first-class data.
    if len(traces_data.resource_spans) != 1:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must contain exactly one ResourceSpans group."
        )
    if len(traces_data.resource_spans[0].scope_spans) != 1:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must contain exactly one ScopeSpans group."
        )
    spans = [
        Span.from_otel_proto(otel_span, preserve_request_id=True)
        for resource_spans in traces_data.resource_spans
        for scope_spans in resource_spans.scope_spans
        for otel_span in scope_spans.spans
    ]
    if not spans:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must contain at least one span."
        )
    otlp_trace_ids = {span._trace_id for span in spans}
    if len(otlp_trace_ids) > 1:
        raise MlflowException.invalid_parameter_value(
            "Archived trace payload must contain spans for a single OTLP trace, "
            f"but got distinct trace IDs: {sorted(otlp_trace_ids)}"
        )
    return _sort_spans_for_trace_output(spans)
