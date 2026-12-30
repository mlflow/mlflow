import ast
import base64
import copy
import hashlib
import json
import logging
from dataclasses import dataclass
from functools import cached_property
from typing import Any, NoReturn, Union

from opentelemetry.proto.resource.v1.resource_pb2 import Resource as OTelProtoResource
from opentelemetry.proto.trace.v1.trace_pb2 import Span as OTelProtoSpan
from opentelemetry.proto.trace.v1.trace_pb2 import Status as OTelProtoStatus
from opentelemetry.sdk.resources import Resource as _OTelResource
from opentelemetry.sdk.trace import Event as OTelEvent
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan
from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags
from opentelemetry.trace import Span as OTelSpan
from opentelemetry.trace import SpanKind as OTelSpanKind
from opentelemetry.trace import Status as OTelStatus
from opentelemetry.trace import StatusCode as OTelStatusCode

import mlflow
from mlflow.entities.link import Link
from mlflow.entities.span_event import SpanEvent
from mlflow.entities.span_log_level import SpanLogLevel
from mlflow.entities.span_status import SpanStatus, SpanStatusCode
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE
from mlflow.tracing.attachments import _ATTACHMENT_REF_RE, Attachment, _volume_full_name
from mlflow.tracing.constant import (
    MAX_CHARS_IN_TRACE_INFO_METADATA,
    TRACE_ID_V4_PREFIX,
    TRACE_REQUEST_ID_PREFIX,
    SpanAttributeKey,
    TraceMetadataKey,
)
from mlflow.tracing.utils import (
    build_otel_context,
    construct_trace_id_v4,
    decode_id,
    dump_span_attribute_value,
    encode_span_id,
    encode_trace_id,
    generate_mlflow_trace_id_from_otel_trace_id,
    generate_trace_id_v4_from_otel_trace_id,
    parse_trace_id_v4,
    set_span_cost_attribute,
    should_compute_cost_client_side,
)
from mlflow.tracing.utils.default_log_level import default_log_level_for_span_type
from mlflow.tracing.utils.otlp import (
    _decode_otel_proto_anyvalue,
    _otel_proto_bytes_to_id,
    _set_otel_proto_anyvalue,
)
from mlflow.tracing.utils.processor import apply_span_processors

_logger = logging.getLogger(__name__)

# Inline base64 counts toward the trace ingest limit of 10 MiB per request. Capping each span's
# inline media at 4 MiB of raw bytes (about 5.3 MiB as base64) leaves room in a request for the
# rest of the span, and the store splits each batch of spans into requests that fit.
_UC_INLINE_MEDIA_BUDGET_BYTES = 4 * 1024 * 1024
_uc_inline_media_budget_warning_logged = False
_referenced_volume_name_warning_logged = False
_volume_file_reference_warning_logged = False


@dataclass
class _InlineMediaBudget:
    remaining_bytes: int
    used_bytes: int = 0
    kept_count: int = 0
    dropped_count: int = 0


@dataclass(frozen=True)
class _CapturedMedia:
    """
    Media in a Unity Catalog span that is to be uploaded to the experiment's attachment volume.
    `inline_value` is how the media was written before it was replaced with `ref`, to put it back
    if the upload isn't accepted.
    """

    attachment: Attachment
    ref: str
    volume_path: str
    inline_value: str


# Sentinel for a span whose trace's attachment volume hasn't been looked up yet.
_UNRESOLVED = object()


# Document formats accepted by the Bedrock Converse API.
_BEDROCK_DOCUMENT_CONTENT_TYPES = {
    "pdf": "application/pdf",
    "csv": "text/csv",
    "doc": "application/msword",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "xls": "application/vnd.ms-excel",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "html": "text/html",
    "txt": "text/plain",
    "md": "text/markdown",
}


def _normalize_link_trace_id(link_trace_id: str, source_trace_id: str | None) -> str | None:
    if not isinstance(link_trace_id, str):
        raise MlflowException.invalid_parameter_value("Link trace ID must be a string.")
    source_location, _ = parse_trace_id_v4(source_trace_id)
    link_location, trace_id = parse_trace_id_v4(link_trace_id)
    if link_location:
        return link_trace_id if link_location == source_location else None
    return construct_trace_id_v4(source_location, trace_id) if source_location else link_trace_id


def _otel_proto_kind_to_sdk_kind(proto_kind: int) -> OTelSpanKind:
    # OTLP span kinds are the SDK span kinds plus one, with 0 reserved for SPAN_KIND_UNSPECIFIED.
    # Unspecified and unknown values fall back to INTERNAL, the SDK default.
    try:
        return OTelSpanKind(proto_kind - 1)
    except ValueError:
        return OTelSpanKind.INTERNAL


def _sdk_kind_to_otel_proto_kind(kind: OTelSpanKind) -> int:
    return kind.value + 1


def _dump_otlp_attribute_value(value: Any) -> str:
    # MLflow clients JSON-encode attribute values before export, so a string received over OTLP
    # that holds a JSON str/dict/list is already in its stored form: keep it verbatim rather than
    # encoding it a second time. Everything else is encoded, including strings holding a JSON
    # primitive such as "1" or "true", so that they stay strings.
    # A raw string from a third-party OTel client that happens to be JSON (e.g. '{"a": 1}') is
    # kept verbatim too, so it is stored as a structured value. This is intended: the chat UI
    # relies on it.
    if isinstance(value, str):
        try:
            if isinstance(json.loads(value), (str, dict, list)):
                return value
        except json.JSONDecodeError:
            pass
    return dump_span_attribute_value(value)


def _link_from_otel_link(otel_link, source_trace_id: str | None) -> Link:
    link_trace_id = f"tr-{otel_link.context.trace_id:032x}"
    return Link(
        trace_id=_normalize_link_trace_id(link_trace_id, source_trace_id),
        span_id=f"{otel_link.context.span_id:016x}",
        attributes=dict(otel_link.attributes) if otel_link.attributes else None,
    )


# Not using enum as we want to allow custom span type string.
class SpanType:
    """
    Predefined set of span types.
    """

    LLM = "LLM"
    CHAIN = "CHAIN"
    AGENT = "AGENT"
    TOOL = "TOOL"
    CHAT_MODEL = "CHAT_MODEL"
    RETRIEVER = "RETRIEVER"
    PARSER = "PARSER"
    EMBEDDING = "EMBEDDING"
    RERANKER = "RERANKER"
    MEMORY = "MEMORY"
    UNKNOWN = "UNKNOWN"
    WORKFLOW = "WORKFLOW"
    TASK = "TASK"
    GUARDRAIL = "GUARDRAIL"
    EVALUATOR = "EVALUATOR"


def create_mlflow_span(
    otel_span: Any, trace_id: str, span_type: str | None = None
) -> Union["Span", "LiveSpan", "NoOpSpan"]:
    """
    Factory function to create a span object.

    When creating a MLflow span object from the OpenTelemetry span, the factory function
    should always be used to ensure the correct span object is created.
    """
    if not otel_span or isinstance(otel_span, NonRecordingSpan):
        return NoOpSpan()

    if isinstance(otel_span, OTelSpan):
        return LiveSpan(otel_span, trace_id, span_type)

    if isinstance(otel_span, OTelReadableSpan):
        return Span(otel_span)

    raise MlflowException(
        "The `otel_span` argument must be an instance of one of valid "
        f"OpenTelemetry span classes, but got {type(otel_span)}.",
        INVALID_PARAMETER_VALUE,
    )


class Span:
    """
    A span object. A span represents a unit of work or operation and is the building
    block of Traces.

    This Span class represents immutable span data that is already finished and persisted.
    The "live" span that is being created and updated during the application runtime is
    represented by the :py:class:`LiveSpan <mlflow.entities.LiveSpan>` subclass.
    """

    def __init__(self, otel_span: OTelReadableSpan):
        if not isinstance(otel_span, OTelReadableSpan):
            raise MlflowException(
                "The `otel_span` argument for the Span class must be an instance of ReadableSpan, "
                f"but got {type(otel_span)}.",
                INVALID_PARAMETER_VALUE,
            )

        self._span = otel_span
        # Since the span is immutable, we can cache the attributes to avoid the redundant
        # deserialization of the attribute values.
        self._attributes = _CachedSpanAttributesRegistry(otel_span)
        self._attachments: dict[str, Attachment] = {}
        request_id = self._attributes.get(SpanAttributeKey.REQUEST_ID)
        otel_links = getattr(otel_span, "links", ())
        self._links: list["Link"] = [
            _link_from_otel_link(otel_link, request_id) for otel_link in otel_links
        ]

    @cached_property
    def trace_id(self) -> str:
        """The trace ID of the span, a unique identifier for the trace it belongs to."""
        return self.get_attribute(SpanAttributeKey.REQUEST_ID)

    @property
    def request_id(self) -> str:
        """Deprecated. Use `trace_id` instead."""
        return self.trace_id

    @property
    def span_id(self) -> str:
        """The ID of the span. This is only unique within a trace."""
        return encode_span_id(self._span.context.span_id)

    @property
    def name(self) -> str:
        """The name of the span."""
        return self._span.name

    @property
    def start_time_ns(self) -> int:
        """The start time of the span in nanosecond."""
        return self._span._start_time

    @property
    def end_time_ns(self) -> int | None:
        """The end time of the span in nanosecond."""
        return self._span._end_time

    @property
    def parent_id(self) -> str | None:
        """The span ID of the parent span."""
        if self._span.parent is None:
            return None
        return encode_span_id(self._span.parent.span_id)

    @property
    def status(self) -> SpanStatus:
        """The status of the span."""
        return SpanStatus.from_otel_status(self._span.status)

    @property
    def inputs(self) -> Any:
        """The input values of the span."""
        return self.get_attribute(SpanAttributeKey.INPUTS)

    @property
    def outputs(self) -> Any:
        """The output values of the span."""
        return self.get_attribute(SpanAttributeKey.OUTPUTS)

    @property
    def span_type(self) -> str:
        """The type of the span."""
        return self.get_attribute(SpanAttributeKey.SPAN_TYPE)

    @property
    def log_level(self) -> SpanLogLevel | None:
        """
        The severity level of the span, or ``None`` if it was not classified.

        Set on a :py:class:`LiveSpan <mlflow.entities.LiveSpan>` via
        :py:meth:`set_log_level <mlflow.entities.LiveSpan.set_log_level>`,
        the ``log_level`` argument of :py:func:`mlflow.start_span`,
        :py:func:`mlflow.start_span_no_context`, or :py:func:`mlflow.trace`,
        or by an autologging integration on the user's behalf.
        """
        raw = self.get_attribute(SpanAttributeKey.LOG_LEVEL)
        if raw is None:
            return None
        return SpanLogLevel(raw)

    @property
    def description(self) -> str | None:
        """The description of the span."""
        return self.get_attribute(SpanAttributeKey.DESCRIPTION)

    @property
    def model_name(self) -> str | None:
        """The model name used in the span."""
        return self.get_attribute(SpanAttributeKey.MODEL)

    @property
    def llm_cost(self) -> dict[str, float] | None:
        """The cost information for the span in USD.

        Returns a dictionary with keys:
        - input_cost: Cost of input tokens
        - output_cost: Cost of output tokens
        - total_cost: Total cost (input + output)

        Returns None if cost information is not available.
        """
        return self.get_attribute(SpanAttributeKey.LLM_COST)

    @property
    def _trace_id(self) -> str:
        """
        The OpenTelemetry trace ID of the span. Note that this should not be exposed to
        the user, instead, use trace_id property as an unique identifier for a trace.
        """
        return encode_trace_id(self._span.context.trace_id)

    @property
    def attributes(self) -> dict[str, Any]:
        """
        Get all attributes of the span.

        Returns:
            A dictionary of all attributes of the span.
        """
        return self._attributes.get_all()

    @property
    def events(self) -> list[SpanEvent]:
        """
        Get all events of the span.

        Returns:
            A list of all events of the span.
        """
        return [
            SpanEvent(
                name=event.name,
                timestamp=event.timestamp,
                # Convert from OpenTelemetry's BoundedAttributes class to a simple dict
                # to avoid the serialization issue due to having a lock object.
                attributes=dict(event.attributes),
            )
            for event in self._span.events
        ]

    @property
    def links(self) -> list["Link"]:
        """
        Get all links of the span.

        Returns:
            A list of all links of the span.
        """
        return [
            Link(
                trace_id=link.trace_id,
                span_id=link.span_id,
                attributes=dict(link.attributes) if link.attributes else None,
            )
            for link in self._links
        ]

    def __repr__(self):
        return (
            f"{type(self).__name__}(name={self.name!r}, trace_id={self.trace_id!r}, "
            f"span_id={self.span_id!r}, parent_id={self.parent_id!r})"
        )

    # `__getitem__` alone would enable the legacy sequence protocol, making
    # `iter(span)` and `"x" in span` appear to work and then fail confusingly.
    __iter__ = None

    def __getitem__(self, item: Any) -> NoReturn:
        """Span objects do not support indexing via subscript syntax."""
        hint = ""
        if isinstance(item, str):
            if item.isidentifier() and not item.startswith("_") and item in dir(self):
                hint = f" Use attribute access instead, e.g. `span.{item}`."
            else:
                try:
                    attrs = getattr(self, "attributes", None)
                    if isinstance(attrs, dict) and item in attrs:
                        hint = (
                            f" To access span attributes, use `span.get_attribute({item!r})` "
                            f"or `span.attributes[{item!r}]`."
                        )
                except Exception:
                    pass

        if not hint:
            hint = (
                " Use attribute access instead, e.g. `span.inputs`, `span.outputs`, "
                "or `span.attributes`."
            )

        raise TypeError(f"'{type(self).__name__}' object is not subscriptable.{hint}")

    def __getattr__(self, name: str) -> NoReturn:
        # Only reached when normal lookup fails. Keeps `hasattr(span, "get")`
        # False and makes `span.get` itself raise, unlike defining a real method.
        if name == "get":
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'get'; a span is not a dict. "
                "Use attribute access such as `span.name`, `span.inputs`, `span.outputs`, "
                "or `span.attributes`, or `span.get_attribute(key)` for a span attribute."
            )
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def get_attribute(self, key: str) -> Any | None:
        """
        Get a single attribute value from the span.

        Args:
            key: The key of the attribute to get.

        Returns:
            The value of the attribute if it exists, otherwise None.
        """
        return self._attributes.get(key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": _encode_bytes_to_base64(
                _encode_trace_id_to_byte(self._span.context.trace_id)
            ),
            "span_id": _encode_bytes_to_base64(_encode_span_id_to_byte(self._span.context.span_id)),
            "parent_span_id": _encode_bytes_to_base64(
                _encode_span_id_to_byte(self._span.parent.span_id)
            )
            if self._span.parent
            else None,
            "name": self.name,
            "kind": OTelProtoSpan.SpanKind.Name(_sdk_kind_to_otel_proto_kind(self._span.kind)),
            "start_time_unix_nano": self.start_time_ns,
            "end_time_unix_nano": self.end_time_ns,
            "events": [
                {
                    "name": event.name,
                    "time_unix_nano": event.timestamp,
                    "attributes": event.attributes,
                }
                for event in self.events
            ],
            "status": {
                "code": self.status.status_code.to_otel_proto_status_code_name(),
                "message": self.status.description,
            },
            # save the dumped attributes so they can be loaded correctly when deserializing.
            # Read raw values directly from the OTel span to skip a full json.loads pass
            # over every attribute that self.attributes would trigger via get_all().
            "attributes": dict(self._span.attributes),
            "links": [link.to_dict() for link in self.links],
        }

    def __reduce__(self):
        return (_reconstruct_span, (self.to_dict(), self._attachments))

    def __copy__(self) -> "Span":
        # Shallow copies keep sharing the underlying OTel span, as they did
        # before the copy protocol was defined.
        new_span = type(self).__new__(type(self))
        new_span.__dict__.update(self.__dict__)
        return new_span

    def __deepcopy__(self, memo: dict[int, Any]) -> "Span":
        new_span = Span.from_dict(copy.deepcopy(self.to_dict(), memo))
        new_span._attachments = copy.deepcopy(self._attachments, memo)
        memo[id(self)] = new_span
        return new_span

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Span":
        """Create a Span object from the given dictionary."""
        try:
            # Try to deserialize the span using the v3 schema
            request_id = data.get("attributes", {}).get(SpanAttributeKey.REQUEST_ID)
            if not request_id:
                raise MlflowException(
                    f"The {SpanAttributeKey.REQUEST_ID} attribute is empty or missing.",
                    INVALID_PARAMETER_VALUE,
                )

            if Span._is_span_v2_schema(data):
                return cls.from_dict_v2(data)

            if _is_base64_encoded(data["trace_id"]):
                otel_trace_id = _decode_id_from_byte(data["trace_id"])
                span_id = _decode_id_from_byte(data["span_id"])
                # Parent ID always exists in proto (empty string) even if the span is a root span.
                parent_id = (
                    _decode_id_from_byte(data["parent_span_id"]) if data["parent_span_id"] else None
                )
            else:
                # In 3.5.0, Span.to_dict keeps trace_id and span_id as the object's properties
                # format, so we need special handling for it.
                otel_trace_id = decode_id(
                    parse_trace_id_v4(data["trace_id"])[1].removeprefix(TRACE_REQUEST_ID_PREFIX)
                )
                span_id = decode_id(data["span_id"])
                parent_id = decode_id(data["parent_span_id"]) if data["parent_span_id"] else None

            status_code_str = data["status"]["code"]
            try:
                status_code = SpanStatusCode.from_otel_proto_status_code_name(status_code_str)
            except MlflowException:
                # In 3.5.0 Span.to_dict keeps status code as the SpanStatusCode enum value
                # Fall back to value format (e.g., "OK", "ERROR")
                status_code = SpanStatusCode(status_code_str)
            status = SpanStatus(
                status_code=status_code,
                description=data["status"].get("message", ""),
            )

            end_time_ns = data.get("end_time_unix_nano")
            end_time_ns = int(end_time_ns) if end_time_ns else None

            # Spans stored before the kind was serialized, and spans logged by the TypeScript
            # SDK, have no "kind" key.
            kind_name = data.get("kind")
            kind = (
                _otel_proto_kind_to_sdk_kind(OTelProtoSpan.SpanKind.Value(kind_name))
                if kind_name
                else OTelSpanKind.INTERNAL
            )

            otel_span = OTelReadableSpan(
                name=data["name"],
                context=build_otel_context(otel_trace_id, span_id),
                parent=build_otel_context(otel_trace_id, parent_id) if parent_id else None,
                kind=kind,
                start_time=int(data["start_time_unix_nano"]),
                end_time=end_time_ns,
                attributes=data["attributes"],
                status=status.to_otel_status(),
                # Setting an empty resource explicitly. Otherwise OTel create a new Resource by
                # Resource.create(), which introduces a significant overhead in some environments.
                # https://github.com/mlflow/mlflow/issues/15625
                resource=_OTelResource.get_empty(),
                events=[
                    OTelEvent(
                        name=event["name"],
                        timestamp=int(event["time_unix_nano"]),
                        attributes=event.get("attributes", {}),
                    )
                    for event in data.get("events", [])
                ],
            )
            span = cls(otel_span)

            # Deserialize links if present
            if links_data := data.get("links"):
                span._links = [Link.from_dict(link_dict) for link_dict in links_data]

            return span
        except Exception as e:
            raise MlflowException(
                "Failed to create a Span object from the given dictionary",
                INVALID_PARAMETER_VALUE,
            ) from e

    @staticmethod
    def _is_span_v2_schema(data: dict[str, Any]) -> bool:
        return "context" in data

    @classmethod
    def from_dict_v2(cls, data: dict[str, Any]) -> "Span":
        """Create a Span object from the given dictionary in v2 schema."""
        trace_id = decode_id(data["context"]["trace_id"])
        span_id = decode_id(data["context"]["span_id"])
        parent_id = decode_id(data["parent_id"]) if data["parent_id"] else None

        otel_span = OTelReadableSpan(
            name=data["name"],
            context=build_otel_context(trace_id, span_id),
            parent=build_otel_context(trace_id, parent_id) if parent_id else None,
            start_time=data["start_time"],
            end_time=data["end_time"],
            attributes=data["attributes"],
            status=SpanStatus(data["status_code"], data["status_message"]).to_otel_status(),
            # Setting an empty resource explicitly. Otherwise OTel create a new Resource by
            # Resource.create(), which introduces a significant overhead in some environments.
            # https://github.com/mlflow/mlflow/issues/15625
            resource=_OTelResource.get_empty(),
            events=[
                OTelEvent(
                    name=event["name"],
                    timestamp=event["timestamp"],
                    attributes=event["attributes"],
                )
                for event in data["events"]
            ],
        )
        span = cls(otel_span)

        span._links = [Link.from_dict(d) for d in data.get("links", [])]

        return span

    @classmethod
    def from_otel_proto(
        cls,
        otel_proto_span: OTelProtoSpan,
        location_id: str | None = None,
        *,
        preserve_request_id: bool = False,
        resource: OTelProtoResource | None = None,
        keep_json_string_attributes: bool = False,
    ) -> "Span":
        """
        Create a Span from an OpenTelemetry protobuf span.

        This is an internal method used for receiving spans via OTel protocol. By default,
        MLflow derives the canonical ``mlflow.traceRequestId`` from the OTLP trace ID so server
        ingest does not trust a client-sent request ID. Set ``preserve_request_id=True`` only for
        trusted internal round-trip flows, such as archived trace payload deserialization, where
        the stored MLflow request ID must be preserved exactly if present.

        Set ``keep_json_string_attributes=True`` for spans received over OTLP: a string attribute
        that already holds a JSON string, object, or array is kept as-is instead of being
        JSON-encoded again, because MLflow clients JSON-encode attribute values before export.
        Any other value is JSON-encoded, including a string holding a JSON primitive such as
        ``"1"`` or ``"true"``, so that it stays a string.
        """
        # Validate required fields - empty bytes indicate missing trace_id or span_id
        if not otel_proto_span.trace_id:
            raise ValueError("trace_id is required but was empty")
        if not otel_proto_span.span_id:
            raise ValueError("span_id is required but was empty")

        trace_id = _otel_proto_bytes_to_id(otel_proto_span.trace_id)
        span_id = _otel_proto_bytes_to_id(otel_proto_span.span_id)
        parent_id = None
        if otel_proto_span.parent_span_id:
            parent_id = _otel_proto_bytes_to_id(otel_proto_span.parent_span_id)

        # Convert OTel proto status code directly to OTel SDK status
        if otel_proto_span.status.code == OTelProtoStatus.STATUS_CODE_OK:
            status_code = OTelStatusCode.OK
        elif otel_proto_span.status.code == OTelProtoStatus.STATUS_CODE_ERROR:
            status_code = OTelStatusCode.ERROR
        else:
            status_code = OTelStatusCode.UNSET

        dump_attribute_value = (
            _dump_otlp_attribute_value if keep_json_string_attributes else dump_span_attribute_value
        )
        serialized_attributes = {
            attr.key: dump_attribute_value(_decode_otel_proto_anyvalue(attr.value))
            for attr in otel_proto_span.attributes
        }
        mlflow_trace_id = (
            generate_trace_id_v4_from_otel_trace_id(trace_id, location_id)
            if location_id
            else generate_mlflow_trace_id_from_otel_trace_id(trace_id)
        )
        serialized_request_id = dump_span_attribute_value(mlflow_trace_id)
        if preserve_request_id:
            serialized_request_id = serialized_attributes.get(
                SpanAttributeKey.REQUEST_ID, serialized_request_id
            )
        request_id = json.loads(serialized_request_id)

        # Convert proto Resource to OTel SDK Resource if provided.
        # We avoid _OTelResource.create() which has significant overhead from
        # environment variable reads (see https://github.com/mlflow/mlflow/issues/15625).
        if resource is not None and resource.attributes:
            resource_attrs = {
                attr.key: _decode_otel_proto_anyvalue(attr.value) for attr in resource.attributes
            }
            otel_resource = _OTelResource(resource_attrs)
        else:
            otel_resource = _OTelResource.get_empty()

        links = [Link.from_otel_proto(proto_link) for proto_link in otel_proto_span.links]
        for link in links:
            link.trace_id = _normalize_link_trace_id(link.trace_id, request_id)

        otel_span = OTelReadableSpan(
            name=otel_proto_span.name,
            context=build_otel_context(trace_id, span_id),
            parent=build_otel_context(trace_id, parent_id) if parent_id else None,
            kind=_otel_proto_kind_to_sdk_kind(otel_proto_span.kind),
            start_time=otel_proto_span.start_time_unix_nano,
            end_time=otel_proto_span.end_time_unix_nano,
            # we need to dump the attribute value to be consistent with span.set_attribute behavior
            attributes={
                **serialized_attributes,
                SpanAttributeKey.REQUEST_ID: serialized_request_id,
            },
            status=OTelStatus(status_code, otel_proto_span.status.message or None),
            events=[
                OTelEvent(
                    name=event.name,
                    timestamp=event.time_unix_nano,
                    attributes={
                        attr.key: _decode_otel_proto_anyvalue(attr.value)
                        for attr in event.attributes
                    },
                )
                for event in otel_proto_span.events
            ],
            resource=otel_resource,
        )

        span = cls(otel_span)
        span._links = links
        return span

    def to_otel_proto(self, *, serialize_strings: bool = False) -> OTelProtoSpan:
        """
        Convert to OpenTelemetry protobuf span format for OTLP export.
        This is an internal method used by the REST store for logging spans.

        Args:
            serialize_strings: If True, send string attributes in their serialized form, as the
                OTel exporter does, so that the receiving server (which strips the extra encoding
                layer from OTLP spans) does not parse a JSON-looking string into a dict or list.
                Leave False for a round trip through `Span.from_otel_proto`.

        Returns:
            An OpenTelemetry protobuf Span message.
        """
        otel_span = OTelProtoSpan()
        otel_span.trace_id = bytes.fromhex(self._trace_id)
        otel_span.span_id = bytes.fromhex(self.span_id)

        otel_span.name = self.name
        otel_span.kind = _sdk_kind_to_otel_proto_kind(self._span.kind)
        otel_span.start_time_unix_nano = self.start_time_ns
        if self.end_time_ns:
            otel_span.end_time_unix_nano = self.end_time_ns

        if self.parent_id:
            otel_span.parent_span_id = bytes.fromhex(self.parent_id)

        otel_span.status.CopyFrom(self.status.to_otel_proto_status())

        for key, value in self.attributes.items():
            attr = otel_span.attributes.add()
            attr.key = key
            if serialize_strings and isinstance(value, str):
                value = self._span.attributes[key]
            _set_otel_proto_anyvalue(attr.value, value)

        for event in self.events:
            otel_event = event.to_otel_proto()
            otel_span.events.append(otel_event)

        # Convert links to OTLP proto format
        for link in self.links:
            # Convert MLflow trace ID (tr-xxx or trace:/loc/xxx) back to OTel bytes
            link_trace_id_hex = parse_trace_id_v4(link.trace_id)[1].removeprefix(
                TRACE_REQUEST_ID_PREFIX
            )
            link_trace_id = decode_id(link_trace_id_hex)
            link_span_id = decode_id(link.span_id)
            # Some producers (e.g. Claude Code detailed beta tracing) emit IDs wider than the
            # 16-byte trace / 8-byte span IDs OTLP allows. Drop such links rather than failing
            # the whole trace.
            if link_trace_id.bit_length() > 128 or link_span_id.bit_length() > 64:
                _logger.debug("Skipping link with out-of-range IDs on span '%s'.", self.name)
                continue
            proto_link = otel_span.links.add()
            proto_link.trace_id = link_trace_id.to_bytes(16, "big")
            proto_link.span_id = link_span_id.to_bytes(8, "big")

            # Add link attributes
            if link.attributes:
                for key, value in link.attributes.items():
                    attr = proto_link.attributes.add()
                    attr.key = key
                    _set_otel_proto_anyvalue(attr.value, value)

        return otel_span


def _encode_span_id_to_byte(span_id: int | None) -> bytes:
    # https://github.com/open-telemetry/opentelemetry-python/blob/e01fa0c77a7be0af77d008a888c2b6a707b05c3d/exporter/opentelemetry-exporter-otlp-proto-common/src/opentelemetry/exporter/otlp/proto/common/_internal/__init__.py#L131
    return span_id.to_bytes(length=8, byteorder="big", signed=False)


def _encode_trace_id_to_byte(trace_id: int) -> bytes:
    # https://github.com/open-telemetry/opentelemetry-python/blob/e01fa0c77a7be0af77d008a888c2b6a707b05c3d/exporter/opentelemetry-exporter-otlp-proto-common/src/opentelemetry/exporter/otlp/proto/common/_internal/__init__.py#L135
    return trace_id.to_bytes(length=16, byteorder="big", signed=False)


def _encode_bytes_to_base64(bytes: bytes) -> str:
    return base64.b64encode(bytes).decode("utf-8")


def _decode_media_bytes(data: str) -> bytes | None:
    """
    Decode media written in a span as base64, or as the Python repr of `bytes` (b'...'). Raw bytes
    passed to an SDK, such as boto3 or the Gemini SDK, are recorded in their repr form.
    """
    if data.startswith(("b'", 'b"')):
        try:
            parsed = ast.literal_eval(data)
        except Exception:
            parsed = None
        if isinstance(parsed, bytes):
            return parsed
    try:
        return base64.b64decode(data, validate=True)
    except Exception:
        return None


def _warn_volume_file_reference_outside_uc():
    global _volume_file_reference_warning_logged

    if _volume_file_reference_warning_logged:
        return
    _volume_file_reference_warning_logged = True
    _logger.warning(
        "References to Unity Catalog Volume files (Attachment.from_uc_volume) are for traces "
        "stored in Unity Catalog. The reference is kept in the span, but readers of this trace "
        "may not be able to load the file."
    )


def _warn_referenced_volume_name_too_long(volume: str):
    global _referenced_volume_name_warning_logged

    if _referenced_volume_name_warning_logged:
        return
    _referenced_volume_name_warning_logged = True
    max_length = MAX_CHARS_IN_TRACE_INFO_METADATA - len(TraceMetadataKey.REFERENCED_VOLUME_PREFIX)
    _logger.warning(
        f"The Unity Catalog Volume {volume} isn't recorded in the trace metadata because its full "
        f"name is longer than {max_length} characters, so readers of the trace aren't granted "
        "access to it automatically."
    )


def _find_referenced_volumes(serialized: str) -> set[str]:
    """
    Return the full names of the Unity Catalog Volumes that ``mlflow-attachment://`` references
    in a serialized attribute point to. References are found anywhere in the text, the same way
    readers such as ``get_span_image`` find them, so a reference inside a longer string or a dict
    key counts too.
    """
    volumes = set()
    for ref in _ATTACHMENT_REF_RE.findall(serialized):
        if (parsed := Attachment.parse_ref(ref)) and parsed["volume_path"]:
            if volume := _volume_full_name(parsed["volume_path"]):
                volumes.add(volume)
    return volumes


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024 * 1024:
        return f"{round(num_bytes / 1024, 1):g} KiB"
    return f"{round(num_bytes / (1024 * 1024), 1):g} MiB"


def _decode_id_from_byte(trace_or_span_id_b64: str) -> int:
    # Decoding the base64 encoded trace or span ID to bytes and then converting it to int.
    bytes = base64.b64decode(trace_or_span_id_b64)
    return int.from_bytes(bytes, byteorder="big", signed=False)


def _is_base64_encoded(trace_or_span_id: str) -> bool:
    try:
        base64.b64decode(trace_or_span_id, validate=True)
        return True
    except Exception:
        return False


class LiveSpan(Span):
    """
    A "live" version of the :py:class:`Span <mlflow.entities.Span>` class.

    The live spans are those being created and updated during the application runtime.
    When users start a new span using the tracing APIs within their code, this live span
    object is returned to get and set the span attributes, status, events, and etc.
    """

    def __init__(
        self,
        otel_span: OTelSpan,
        trace_id: str,
        span_type: str = SpanType.UNKNOWN,
    ):
        """
        The `otel_span` argument takes an instance of OpenTelemetry Span class, which is
        indeed a subclass of ReadableSpan. Thanks to this, the getter methods of the Span
        class can be reused without any modification.

        Note that the constructor doesn't call the super().__init__ method, because the Span
        initialization logic is a bit different from the immutable span.
        """
        if not isinstance(otel_span, OTelReadableSpan):
            raise MlflowException(
                "The `otel_span` argument for the LiveSpan class must be an instance of "
                f"trace.Span, but got {type(otel_span)}.",
                INVALID_PARAMETER_VALUE,
            )

        self._span = otel_span
        self._attachments: dict[str, Attachment] = {}
        # Unity Catalog traces with an attachment volume only: media to upload to the volume when
        # the span ends, by attachment ID, and the volume (looked up on first use).
        self._captured_media: dict[str, _CapturedMedia] = {}
        self._attachment_volume: str | None | object = _UNRESOLVED
        # Unity Catalog traces only: inline media per attribute key (inputs, outputs), and the
        # budget being applied while one of them is processed.
        self._inline_media: dict[str, _InlineMediaBudget] = {}
        self._active_inline_media_budget: _InlineMediaBudget | None = None
        # Unity Catalog Volumes that references in each attribute key (inputs, outputs) point to.
        self._referenced_volumes: dict[str, set[str]] = {}
        self._attributes = _SpanAttributesRegistry(otel_span)
        self._attributes.set(SpanAttributeKey.REQUEST_ID, trace_id)
        self._attributes.set(SpanAttributeKey.SPAN_TYPE, span_type)
        otel_links = getattr(otel_span, "links", ())
        self._links: list["Link"] = [
            _link_from_otel_link(otel_link, trace_id) for otel_link in otel_links
        ]
        # Track the original span name for deduplication purposes during span logging.
        # Why: When traces contain multiple spans with identical names (e.g., multiple "LLM"
        # or "query" spans), it's difficult for users to distinguish between them in the UI
        # and logs. As spans are logged, we incrementally add numeric suffixes (_1, _2, etc.) to
        # make each span uniquely identifiable within its trace
        self._original_name = otel_span.name

    def __reduce__(self) -> NoReturn:
        raise TypeError(
            f"'{type(self).__name__}' cannot be pickled while active. "
            "Call `span.to_immutable_span()` to serialize finished span data."
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> NoReturn:
        raise TypeError(
            f"'{type(self).__name__}' cannot be deepcopied while active. "
            "Call `span.to_immutable_span()` to copy finished span data."
        )

    def set_span_type(self, span_type: str):
        """Set the type of the span."""
        self.set_attribute(SpanAttributeKey.SPAN_TYPE, span_type)

    def set_description(self, description: str):
        """Set the description of the span."""
        self.set_attribute(SpanAttributeKey.DESCRIPTION, description)

    def set_log_level(self, level: SpanLogLevel | str):
        """
        Set the severity level of the span.

        Args:
            level: A :py:class:`SpanLogLevel <mlflow.entities.SpanLogLevel>` or
                its name (e.g. ``"INFO"``).
        """
        normalized = SpanLogLevel.from_value(level)
        self.set_attribute(SpanAttributeKey.LOG_LEVEL, int(normalized))

    def _is_recording(self) -> bool:
        return self._span.is_recording()

    def set_inputs(self, inputs: Any):
        """Set the input values to the span."""
        self._set_inputs_or_outputs(SpanAttributeKey.INPUTS, inputs)

    def set_outputs(self, outputs: Any):
        """Set the output values to the span."""
        self._set_inputs_or_outputs(SpanAttributeKey.OUTPUTS, outputs)

    def _set_inputs_or_outputs(self, attr_key: str, value: Any):
        from mlflow.environment_variables import MLFLOW_TRACE_EXTRACT_ATTACHMENTS

        extract_base64 = MLFLOW_TRACE_EXTRACT_ATTACHMENTS.get()
        if self._is_uc_trace() and self._get_attachment_volume() is None:
            # Unity Catalog traces without an attachment volume have nowhere to upload media, so
            # it stays inline. Only explicit Attachment objects are converted here; the budget
            # pass then finds every media item once, in the serialized form.
            value = self._extract_attachments(value, extract_base64=False)
            self.set_attribute(attr_key, value)
            if extract_base64:
                self._apply_uc_inline_media_budget(attr_key)
        else:
            value = self._extract_attachments(value, extract_base64)
            self.set_attribute(attr_key, value)
            # Second pass on the serialized form handles framework objects
            # (e.g., Pydantic models, LangChain BaseMessage) that only become
            # plain dicts after JSON serialization by set_attribute.
            if extract_base64:
                self._extract_attachments_from_serialized(attr_key)
        self._update_referenced_volumes(attr_key)

    def _update_referenced_volumes(self, attr_key: str):
        """Record the Unity Catalog Volumes that references in the attribute point to."""
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        if not self._is_recording():
            return
        serialized = self._span.attributes.get(attr_key)
        # Cheap check on the serialized text first, so values without Volume references aren't
        # scanned.
        if isinstance(serialized, str) and "volume_path=" in serialized:
            volumes = _find_referenced_volumes(serialized)
        else:
            volumes = set()
        if not volumes and attr_key not in self._referenced_volumes:
            return
        # Spans combine every span's references under the trace manager's lock, so this span's
        # are replaced under it too, never leaving a moment where they're missing.
        with InMemoryTraceManager.get_instance().get_trace(self.trace_id):
            previous = self._referenced_volumes.get(attr_key, set())
            if volumes:
                self._referenced_volumes[attr_key] = volumes
            else:
                self._referenced_volumes.pop(attr_key, None)
            if volumes != previous:
                self._update_trace_referenced_volumes()

    def _update_trace_referenced_volumes(self):
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        with InMemoryTraceManager.get_instance().get_trace(self.trace_id) as trace:
            if trace is None:
                return
            # A Volume stays listed while any span of the trace still references it.
            other_spans = (span for span in trace.span_dict.values() if span is not self)
            volumes = set()
            for span in (self, *other_spans):
                for span_volumes in getattr(span, "_referenced_volumes", {}).values():
                    volumes |= span_volumes
            metadata = trace.info.trace_metadata
            keys = {TraceMetadataKey.REFERENCED_VOLUME_PREFIX + volume for volume in volumes}
            for key in [
                k for k in metadata if k.startswith(TraceMetadataKey.REFERENCED_VOLUME_PREFIX)
            ]:
                if key not in keys:
                    del metadata[key]
            for key in keys:
                if len(key) <= MAX_CHARS_IN_TRACE_INFO_METADATA:
                    metadata[key] = "1"
                else:
                    _warn_referenced_volume_name_too_long(
                        key.removeprefix(TraceMetadataKey.REFERENCED_VOLUME_PREFIX)
                    )

    def _apply_uc_inline_media_budget(self, attr_key: str):
        """Keep a Unity Catalog span's inline media within the span's inline media budget.

        Items are kept in order while they fit in what's left of the budget; each one that
        doesn't fit is replaced with a placeholder, and later items are still considered.
        Inputs and outputs share one budget per span.
        """
        if not self._is_recording():
            return
        previous = self._inline_media.pop(attr_key, None)
        used_by_others = sum(media.used_bytes for media in self._inline_media.values())
        budget = _InlineMediaBudget(
            remaining_bytes=max(_UC_INLINE_MEDIA_BUDGET_BYTES - used_by_others, 0)
        )
        serialized = self._attributes.get(attr_key)
        if serialized is not None:
            self._active_inline_media_budget = budget
            try:
                processed = self._extract_attachments(serialized, extract_base64=True)
            finally:
                self._active_inline_media_budget = None
            if processed != serialized:
                self.set_attribute(attr_key, processed)
        if budget.kept_count or budget.dropped_count:
            self._inline_media[attr_key] = budget
        self._update_trace_inline_media_counts(previous, budget)

    def _keep_inline_within_budget(
        self, attachment: Attachment, inline_value: str, budget: _InlineMediaBudget
    ) -> str:
        global _uc_inline_media_budget_warning_logged

        size = len(attachment.content_bytes)
        # The budget is in raw bytes, but what stays in the span is the inline text. Base64 text
        # is about 4/3 of the raw size, so charging 3/4 of the text length matches the raw size;
        # other encodings, such as the Gemini SDK's bytes repr, can be up to 4x the raw size.
        charged = max(size, len(inline_value) * 3 // 4)
        if charged <= budget.remaining_bytes:
            budget.remaining_bytes -= charged
            budget.used_bytes += charged
            budget.kept_count += 1
            return inline_value

        budget.dropped_count += 1
        if not _uc_inline_media_budget_warning_logged:
            _uc_inline_media_budget_warning_logged = True
            _logger.warning(
                "Traces stored in Unity Catalog keep media inline as base64, up to "
                f"{_format_size(_UC_INLINE_MEDIA_BUDGET_BYTES)} per span. Media that didn't fit "
                "was replaced with a placeholder, so the span stays under the trace ingest "
                "request size limit."
            )
        return (
            f"[Attachment not stored: {attachment.content_type}, {_format_size(size)} doesn't "
            f"fit in this span's {_format_size(_UC_INLINE_MEDIA_BUDGET_BYTES)} inline media "
            "budget]"
        )

    def _update_trace_inline_media_counts(
        self, previous: _InlineMediaBudget | None, current: _InlineMediaBudget
    ):
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        deltas = {
            TraceMetadataKey.INLINE_MEDIA_COUNT: current.kept_count
            - (previous.kept_count if previous else 0),
            TraceMetadataKey.INLINE_MEDIA_DROPPED_COUNT: current.dropped_count
            - (previous.dropped_count if previous else 0),
        }
        if not any(deltas.values()):
            return
        with InMemoryTraceManager.get_instance().get_trace(self.trace_id) as trace:
            if trace is None:
                return
            metadata = trace.info.trace_metadata
            for key, delta in deltas.items():
                count = int(metadata.get(key, 0)) + delta
                if count > 0:
                    metadata[key] = str(count)
                else:
                    metadata.pop(key, None)

    def _extract_attachments_from_serialized(self, attr_key: str):
        """Re-extract attachments from the serialized attribute value.

        Handles cases where the first extraction pass couldn't recurse into
        framework-specific objects (e.g., LangChain BaseMessage) that only
        become plain dicts after JSON serialization.
        """
        serialized = self._attributes.get(attr_key)
        if serialized is None:
            return
        attachments_before = len(self._attachments) + len(self._captured_media)
        extracted = self._extract_attachments(serialized, extract_base64=True)
        if len(self._attachments) + len(self._captured_media) > attachments_before:
            self.set_attribute(attr_key, extracted)

    def _extract_attachments(self, value: Any, extract_base64: bool) -> Any:
        if isinstance(value, Attachment):
            return self._store_attachment(value)
        if extract_base64:
            if isinstance(value, str):
                converted = self._try_convert_data_uri(value)
                if converted is not None:
                    return converted
            if isinstance(value, dict):
                converted = self._try_convert_structured_content(value)
                if converted is not None:
                    # Recurse into the converted dict to catch remaining patterns
                    # in sibling keys (e.g. a data URI in another field)
                    if isinstance(converted, dict):
                        return {
                            k: self._extract_attachments(v, extract_base64)
                            for k, v in converted.items()
                        }
                    return converted
        if isinstance(value, dict):
            return {k: self._extract_attachments(v, extract_base64) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._extract_attachments(item, extract_base64) for item in value]
        return value

    def _store_attachment(self, attachment: Attachment, inline_value: str | None = None) -> str:
        """Store an attachment and return the value that replaces it in the span.

        Args:
            attachment: The media to store.
            inline_value: How the media was written in the span, if it came from base64 found
                there. Unity Catalog traces keep media inline, so this value is returned
                unchanged when the media fits in the span's inline media budget. Spans exported
                only to an OTLP endpoint return it unchanged too.
        """
        from mlflow.environment_variables import (
            MLFLOW_TRACE_EXTRACT_ATTACHMENTS,
            MLFLOW_TRACE_MAX_ATTACHMENT_SIZE,
        )
        from mlflow.tracing.provider import _exports_only_to_otlp

        if not self._is_recording():
            _logger.debug("Skipping attachment storage because the span is no longer recording.")
            return attachment.ref(self.trace_id)

        if attachment.volume_path is not None:
            # The file is already in a Volume, so the reference is all the span needs: there's
            # nothing to upload, keep inline or check the size of.
            if not self._is_uc_trace():
                _warn_volume_file_reference_outside_uc()
            return attachment.ref(self.trace_id)

        # An OTLP-only export uploads no attachments, so a reference would point at nothing.
        if _exports_only_to_otlp():
            if inline_value is not None:
                return inline_value
            encoded = _encode_bytes_to_base64(attachment.content_bytes)
            return f"data:{attachment.content_type};base64,{encoded}"

        max_size = MLFLOW_TRACE_MAX_ATTACHMENT_SIZE.get()
        if max_size is not None and max_size > 0 and len(attachment.content_bytes) > max_size:
            size_bytes = len(attachment.content_bytes)
            msg = (
                f"Attachment too large ({size_bytes} bytes > {max_size} bytes limit). "
                f"Content discarded."
            )
            _logger.warning(msg)
            self.record_exception(msg)
            return f"[Attachment too large: {size_bytes} bytes exceeds {max_size} bytes limit]"
        budget = self._active_inline_media_budget
        if budget is not None and inline_value is not None:
            return self._keep_inline_within_budget(attachment, inline_value, budget)
        if self._is_uc_trace():
            if volume := self._get_attachment_volume():
                return self._capture_to_volume(attachment, volume, inline_value)
            # With extraction on, the budget pass that follows may still replace this attachment.
            outcome = (
                "is stored inline in the span as base64 if it fits in the span's "
                f"{_format_size(_UC_INLINE_MEDIA_BUDGET_BYTES)} inline media budget"
                if MLFLOW_TRACE_EXTRACT_ATTACHMENTS.get()
                else "is kept inline in the span as base64"
            )
            _logger.warning(
                "This Unity Catalog trace's experiment has no attachment volume to store media "
                "in, so the "
                f"{attachment.content_type} attachment {outcome}. To store media in a volume, "
                "call `mlflow.tracing.enable_attachments()`. This fails if trace attachments "
                "aren't available in your workspace yet."
            )
            encoded = _encode_bytes_to_base64(attachment.content_bytes)
            return f"data:{attachment.content_type};base64,{encoded}"
        ref = attachment.ref(self.trace_id)
        self._attachments[attachment.id] = attachment
        return ref

    def _is_uc_trace(self) -> bool:
        # Only Unity Catalog trace locations produce V4 trace IDs.
        trace_id = self.trace_id
        return isinstance(trace_id, str) and trace_id.startswith(TRACE_ID_V4_PREFIX)

    def _get_attachment_volume(self) -> str | None:
        """
        The attachment volume (``<catalog>.<schema>.<volume>``) of the experiment a Unity Catalog
        trace is logged to, or None if it has none.
        """
        if self._attachment_volume is _UNRESOLVED:
            from mlflow.tracing.trace_manager import InMemoryTraceManager

            volume = None
            if self._is_uc_trace():
                with InMemoryTraceManager.get_instance().get_trace(self.trace_id) as trace:
                    location = trace.info.trace_location if trace is not None else None
                    if location is not None and location.uc_table_prefix is not None:
                        volume = location.uc_table_prefix.attachment_volume
            self._attachment_volume = volume if volume and volume.count(".") == 2 else None
        return self._attachment_volume

    def _capture_to_volume(
        self, attachment: Attachment, volume: str, inline_value: str | None
    ) -> str:
        """Reference the attachment's file in the attachment volume, uploaded at span end."""
        catalog, schema, volume_name = volume.split(".")
        # Captured files are in the trace's folder, named by their content's hash, so media
        # repeated across a trace's spans is one file.
        trace_folder = self.trace_id.rsplit("/", 1)[-1]
        digest = hashlib.sha256(attachment.content_bytes).hexdigest()
        volume_path = f"/Volumes/{catalog}/{schema}/{volume_name}/{trace_folder}/{digest}"
        ref = attachment.ref(self.trace_id, volume_path=volume_path)
        if inline_value is None:
            encoded = _encode_bytes_to_base64(attachment.content_bytes)
            inline_value = f"data:{attachment.content_type};base64,{encoded}"
        self._captured_media[attachment.id] = _CapturedMedia(
            attachment=attachment, ref=ref, volume_path=volume_path, inline_value=inline_value
        )
        return ref

    def _captured_media_to_upload(self) -> list[_CapturedMedia]:
        """
        The span's captured media that its inputs and outputs still reference, in the order it
        was captured. Media no longer referenced, for example because the inputs were set again
        or a span processor removed it, isn't uploaded.
        """
        if not self._captured_media:
            return []
        serialized = "".join(
            value
            for key in (SpanAttributeKey.INPUTS, SpanAttributeKey.OUTPUTS)
            if isinstance(value := self._span.attributes.get(key), str)
        )
        return [media for media in self._captured_media.values() if media.ref in serialized]

    def _store_captured_media_inline(self, volume_paths: set[str]):
        """
        Put the captured media whose files weren't accepted for upload back inline, within the
        span's inline media budget, the same as on a Unity Catalog trace without an attachment
        volume. Called when the span ends, so the caller lifts the ended span's attribute guard.
        """
        inline = {
            media.ref: media
            for media in self._captured_media.values()
            if media.volume_path in volume_paths
        }
        if not inline:
            return
        budget = _InlineMediaBudget(remaining_bytes=_UC_INLINE_MEDIA_BUDGET_BYTES)
        for attr_key in (SpanAttributeKey.INPUTS, SpanAttributeKey.OUTPUTS):
            value = self._attributes.get(attr_key)
            if value is None:
                continue
            replaced = self._replace_captured_refs(value, inline, budget)
            if replaced != value:
                self.set_attribute(attr_key, replaced)
                self._update_referenced_volumes(attr_key)
        self._update_trace_inline_media_counts(None, budget)

    def _replace_captured_refs(
        self, value: Any, inline: dict[str, _CapturedMedia], budget: _InlineMediaBudget
    ) -> Any:
        if isinstance(value, str):
            if media := inline.get(value):
                return self._keep_inline_within_budget(media.attachment, media.inline_value, budget)
            return value
        if isinstance(value, dict):
            return {k: self._replace_captured_refs(v, inline, budget) for k, v in value.items()}
        if isinstance(value, list):
            return [self._replace_captured_refs(item, inline, budget) for item in value]
        return value

    def _try_convert_data_uri(self, value: str) -> str | None:
        if not value.startswith("data:") or ";base64," not in value:
            return None
        header, _, b64data = value.partition(";base64,")
        mime = header[len("data:") :]
        if not mime:
            return None
        try:
            content_bytes = base64.b64decode(b64data, validate=True)
        except Exception:
            return None
        return self._store_attachment(
            Attachment(content_type=mime, content_bytes=content_bytes), inline_value=value
        )

    def _try_convert_structured_content(self, value: dict[str, Any]) -> dict[str, Any] | str | None:
        # TODO: If this grows unwieldy, consider either (a) splitting into per-provider
        # helpers (parse_openai_audio, parse_anthropic_image, etc.) or (b) moving
        # extraction into individual autolog integrations as post-execution hooks.
        # See: https://github.com/mlflow/mlflow/pull/21955#discussion_r2999432747

        # OpenAI input_audio content part
        if value.get("type") == "input_audio" and isinstance(
            audio := value.get("input_audio"), dict
        ):
            data = audio.get("data")
            fmt = audio.get("format", "wav")
            if isinstance(data, str) and data:
                try:
                    content_bytes = base64.b64decode(data, validate=True)
                except Exception:
                    return None
                content_type = "audio/mpeg" if fmt == "mp3" else f"audio/{fmt}"
                ref = self._store_attachment(
                    Attachment(content_type=content_type, content_bytes=content_bytes),
                    inline_value=data,
                )
                return {
                    **value,
                    "input_audio": {**audio, "data": ref},
                }

        # Anthropic image or document content part
        if value.get("type") in ("image", "document") and isinstance(
            source := value.get("source"), dict
        ):
            if source.get("type") == "base64":
                data = source.get("data")
                default_media_type = "image/png" if value["type"] == "image" else "application/pdf"
                media_type = source.get("media_type", default_media_type)
                if isinstance(data, str) and data:
                    try:
                        content_bytes = base64.b64decode(data, validate=True)
                    except Exception:
                        return None
                    ref = self._store_attachment(
                        Attachment(content_type=media_type, content_bytes=content_bytes),
                        inline_value=data,
                    )
                    return {
                        **value,
                        "source": {**source, "data": ref},
                    }

        # DALL-E output: {"b64_json": "<base64>", ...}
        # DALL-E always returns PNG; other APIs using b64_json are not known
        if isinstance(b64 := value.get("b64_json"), str) and b64:
            try:
                content_bytes = base64.b64decode(b64, validate=True)
            except Exception:
                return None
            ref = self._store_attachment(
                Attachment(content_type="image/png", content_bytes=content_bytes),
                inline_value=b64,
            )
            return {**value, "b64_json": ref}

        # OpenAI audio output: {"audio": {"data": "<base64>", "transcript": "..."}, ...}
        # Returned by gpt-4o-audio-preview with modalities=["text", "audio"]
        if isinstance(audio := value.get("audio"), dict):
            data = audio.get("data")
            if isinstance(data, str) and data and not data.startswith("mlflow-attachment://"):
                try:
                    content_bytes = base64.b64decode(data, validate=True)
                except Exception:
                    return None
                ref = self._store_attachment(
                    Attachment(content_type="audio/wav", content_bytes=content_bytes),
                    inline_value=data,
                )
                return {
                    **value,
                    "audio": {**audio, "data": ref},
                }

        # Bedrock converse API: {"image": {"format": "png", "source": {"bytes": "<base64>"}}}
        # Raw bytes passed to boto3 are recorded as their repr (b'...').
        if isinstance(image := value.get("image"), dict):
            source = image.get("source")
            if isinstance(source, dict):
                data = source.get("bytes")
                fmt = image.get("format", "png")
                if isinstance(data, str) and data and not data.startswith("mlflow-attachment://"):
                    if not isinstance(fmt, str) or not fmt:
                        fmt = "png"
                    if (content_bytes := _decode_media_bytes(data)) is None:
                        return None
                    ref = self._store_attachment(
                        Attachment(content_type=f"image/{fmt}", content_bytes=content_bytes),
                        inline_value=data,
                    )
                    return {
                        **value,
                        "image": {**image, "source": {**source, "bytes": ref}},
                    }

        # Bedrock converse API: {"document": {"format": "pdf", "source": {"bytes": "<base64>"}}}
        # Raw bytes passed to boto3 are recorded as their repr (b'...').
        if isinstance(document := value.get("document"), dict):
            source = document.get("source")
            if isinstance(source, dict):
                data = source.get("bytes")
                fmt = document.get("format")
                if isinstance(data, str) and data and not data.startswith("mlflow-attachment://"):
                    content_type = (
                        _BEDROCK_DOCUMENT_CONTENT_TYPES.get(fmt) if isinstance(fmt, str) else None
                    )
                    if (content_bytes := _decode_media_bytes(data)) is None:
                        return None
                    ref = self._store_attachment(
                        Attachment(
                            content_type=content_type or "application/octet-stream",
                            content_bytes=content_bytes,
                        ),
                        inline_value=data,
                    )
                    return {
                        **value,
                        "document": {**document, "source": {**source, "bytes": ref}},
                    }

        # Google Gemini: {"inline_data": {"mime_type": "image/png", "data": "<base64>"}}
        # The Gemini SDK (Pydantic) may serialize bytes as a Python repr string
        # (e.g., "b'\\x89PNG...'") instead of base64, so we handle both formats.
        if isinstance(inline := value.get("inline_data"), dict):
            data = inline.get("data")
            mime_type = inline.get("mime_type", "application/octet-stream")
            if isinstance(data, str) and data and not data.startswith("mlflow-attachment://"):
                if not isinstance(mime_type, str) or not mime_type:
                    mime_type = "application/octet-stream"
                if (content_bytes := _decode_media_bytes(data)) is None:
                    return None
                ref = self._store_attachment(
                    Attachment(content_type=mime_type, content_bytes=content_bytes),
                    inline_value=data,
                )
                return {
                    **value,
                    "inline_data": {**inline, "data": ref},
                }

        # OpenAI Responses API image generation:
        # {"type": "image_generation_call", "result": "<base64>", "output_format": "png"}
        if value.get("type") == "image_generation_call":
            data = value.get("result")
            fmt = value.get("output_format", "png")
            if isinstance(data, str) and data and not data.startswith("mlflow-attachment://"):
                if not isinstance(fmt, str) or not fmt:
                    fmt = "png"
                try:
                    content_bytes = base64.b64decode(data, validate=True)
                except Exception:
                    return None
                ref = self._store_attachment(
                    Attachment(content_type=f"image/{fmt}", content_bytes=content_bytes),
                    inline_value=data,
                )
                return {**value, "result": ref}

        return None

    def set_attributes(self, attributes: dict[str, Any]):
        """
        Set the attributes to the span. The attributes must be a dictionary of key-value pairs.
        This method is additive, i.e. it will add new attributes to the existing ones. If an
        attribute with the same key already exists, it will be overwritten.
        """
        if not isinstance(attributes, dict):
            _logger.warning(
                f"Attributes must be a dictionary, but got {type(attributes)}. Skipping."
            )
            return

        for key, value in attributes.items():
            self.set_attribute(key, value)

    def set_attribute(self, key: str, value: Any):
        """Set a single attribute to the span."""
        self._attributes.set(key, value)

    def set_status(self, status: SpanStatusCode | str):
        """
        Set the status of the span.

        Args:
            status: The status of the span. This can be a
                :py:class:`SpanStatus <mlflow.entities.SpanStatus>` object or a string representing
                of the status code defined in
                :py:class:`SpanStatusCode <mlflow.entities.SpanStatusCode>`
                e.g. ``"OK"``, ``"ERROR"``.
        """
        if isinstance(status, str):
            status = SpanStatus(status)

        # NB: We need to set the OpenTelemetry native StatusCode, because span's set_status
        #     method only accepts a StatusCode enum in their definition.
        #     https://github.com/open-telemetry/opentelemetry-python/blob/8ed71b15fb8fc9534529da8ce4a21e686248a8f3/opentelemetry-sdk/src/opentelemetry/sdk/trace/__init__.py#L949
        #     Working around this is possible, but requires some hack to handle automatic status
        #     propagation mechanism, so here we just use the native object that meets our
        #     current requirements at least. Nevertheless, declaring the new class extending
        #     the OpenTelemetry Status class so users code doesn't have to import the OTel's
        #     StatusCode object, which makes future migration easier.
        self._span.set_status(status.to_otel_status())

    def add_event(self, event: SpanEvent):
        """
        Add an event to the span.

        Args:
            event: The event to add to the span. This should be a
                :py:class:`SpanEvent <mlflow.entities.SpanEvent>` object.
        """
        self._span.add_event(event.name, event.attributes, event.timestamp)
        # OTel reserves the event name "exception" for exception events
        # (`SpanEvent.from_exception`). Bump the span's level so users with the
        # filter set above DEBUG/INFO still see anything that blew up. Preserve
        # user-set CRITICAL.
        if event.name == "exception":
            current = self._attributes.get(SpanAttributeKey.LOG_LEVEL)
            if current is None or int(current) < SpanLogLevel.ERROR:
                self._attributes.set(SpanAttributeKey.LOG_LEVEL, int(SpanLogLevel.ERROR))

    def add_link(self, link: "Link"):
        """
        Add a link to this span.

        Args:
            link: The link to add to the span. This should be a
                :py:class:`Link <mlflow.entities.Link>` object.
        """
        if not self._is_recording():
            _logger.debug("Skipping link addition because the span is no longer recording.")
            return

        if not isinstance(link, Link):
            raise MlflowException(
                f"The `link` parameter must be a Link instance, but got {type(link)}.",
                INVALID_PARAMETER_VALUE,
            )

        # Validate and forward to the underlying OTel span so external exporters can see links
        try:
            normalized_trace_id = _normalize_link_trace_id(link.trace_id, self.trace_id)
            if normalized_trace_id is None:
                _logger.warning(
                    "Cross-location span links are not supported. The link from trace '%s' "
                    "to trace '%s' will be skipped.",
                    self.trace_id,
                    link.trace_id,
                )
                return
            link_trace_id_hex = parse_trace_id_v4(normalized_trace_id)[1].removeprefix(
                TRACE_REQUEST_ID_PREFIX
            )
            trace_id_int = decode_id(link_trace_id_hex)
            span_id_int = decode_id(link.span_id)
            trace_id_int.to_bytes(16, "big")
            span_id_int.to_bytes(8, "big")
            otel_context = build_otel_context(trace_id_int, span_id_int)
        except (ValueError, OverflowError, AttributeError, MlflowException) as e:
            raise MlflowException(
                f"Invalid link: trace_id={link.trace_id!r}, span_id={link.span_id!r}. "
                "trace_id must be a valid MLflow trace ID or hex string, and "
                "span_id must be a hex string.",
                INVALID_PARAMETER_VALUE,
            ) from e

        self._links.append(
            Link(
                trace_id=normalized_trace_id,
                span_id=link.span_id,
                attributes=dict(link.attributes) if link.attributes else None,
            )
        )
        if hasattr(self._span, "add_link"):
            self._span.add_link(otel_context, link.attributes)

    def record_exception(self, exception: str | Exception):
        """
        Record an exception on the span, adding an exception event and setting span status to ERROR.

        Args:
            exception: The exception to record. Can be an Exception instance or a string
                describing the exception.
        """
        if isinstance(exception, str):
            exception = Exception(exception)

        if isinstance(exception, Exception):
            self.add_event(SpanEvent.from_exception(exception))
        else:
            raise MlflowException(
                "The `exception` parameter must be an Exception instance or a string.",
                INVALID_PARAMETER_VALUE,
            )

        self.set_status(
            SpanStatus(
                status_code=SpanStatusCode.ERROR,
                description=f"{type(exception).__name__}: {exception}",
            )
        )

    def end(
        self,
        outputs: Any | None = None,
        attributes: dict[str, Any] | None = None,
        status: SpanStatus | str | None = None,
        end_time_ns: int | None = None,
    ):
        """
        End the span.

        outputs: Outputs to set on the span.
        attributes: A dictionary of attributes to set on the span. If the span already has
            attributes, the new attributes will be merged with the existing ones. If the same
            key already exists, the new value will overwrite the old one.
        status: The status of the span. This can be a
            :py:class:`SpanStatus <mlflow.entities.SpanStatus>` object or a string
            representing the status code defined in
            :py:class:`SpanStatusCode <mlflow.entities.SpanStatusCode>`
            e.g. ``"OK"``, ``"ERROR"``. The default status is OK.
        end_time_ns: The end time of the span in nano seconds since the UNIX epoch.
            If not provided, the current time will be used.

        :meta private:
        """
        try:
            self.set_attributes(attributes or {})
            if outputs is not None:
                self.set_outputs(outputs)
            if status is not None:
                self.set_status(status)

            # NB: In OpenTelemetry, status code remains UNSET if not explicitly set
            # by the user. However, there is not way to set the status when using
            # @mlflow.trace decorator. Therefore, we just automatically set the status
            # to OK if it is not ERROR.
            if self.status.status_code != SpanStatusCode.ERROR:
                self.set_status(SpanStatus(SpanStatusCode.OK))

            try:
                # Tracking configuration applies to the whole trace regardless
                # of this span's type or final status.
                from mlflow.agent.hint import maybe_warn_local_tracking_for_databricks

                maybe_warn_local_tracking_for_databricks()
            except Exception:
                # Agent hints are advisory and must never prevent span finalization.
                pass

            if self.status.status_code != SpanStatusCode.ERROR and self.span_type in (
                SpanType.LLM,
                SpanType.TOOL,
                SpanType.RETRIEVER,
            ):
                try:
                    # Import lazily: most MLflow users never create GenAI spans, and
                    # agent hints must not add work to their span lifecycle.
                    from mlflow.agent.hint import maybe_warn_agent

                    if self.inputs is None:
                        maybe_warn_agent(
                            "genai-span-missing-inputs",
                            f"The successful {self.span_type} span {self.name!r} has no recorded "
                            "inputs.",
                        )
                    if self.outputs is None:
                        maybe_warn_agent(
                            "genai-span-missing-outputs",
                            f"The successful {self.span_type} span {self.name!r} has no recorded "
                            "outputs.",
                        )
                except Exception:
                    # Agent hints are advisory and must never prevent span finalization.
                    pass

            if should_compute_cost_client_side():
                set_span_cost_attribute(self)

            # Resolve the log level from the final span_type if neither
            # set_log_level nor an exception bump set it during the lifetime.
            # Done here (rather than in __init__/set_span_type) so the
            # resolution sees the canonical span_type without re-stamping
            # logic, and so manual `start_span` and autolog flows behave
            # identically.
            if self._attributes.get(SpanAttributeKey.LOG_LEVEL) is None:
                self._attributes.set(
                    SpanAttributeKey.LOG_LEVEL,
                    int(default_log_level_for_span_type(self.span_type)),
                )

            # Apply span processors
            apply_span_processors(self)

            self._span.end(end_time=end_time_ns)

        except Exception as e:
            _logger.warning(
                f"Failed to end span {self.span_id}: {e}. "
                "For full traceback, set logging level to debug.",
                exc_info=_logger.isEnabledFor(logging.DEBUG),
            )

    def from_dict(cls, data: dict[str, Any]) -> "Span":
        raise NotImplementedError("The `from_dict` method is not supported for the LiveSpan class.")

    def to_immutable_span(self) -> "Span":
        """
        Downcast the live span object to the immutable span.

        :meta private:
        """
        # All state of the live span is already persisted in the OpenTelemetry span object.
        span = Span(self._span)
        # Shallow copies so the immutable span is independent of further LiveSpan mutations
        span._attachments = dict(self._attachments)
        span._links = [
            Link(
                trace_id=link.trace_id,
                span_id=link.span_id,
                attributes=dict(link.attributes) if link.attributes else None,
            )
            for link in self._links
        ]
        return span

    @classmethod
    def from_immutable_span(
        cls,
        span: Span,
        parent_span_id: str | None = None,
        trace_id: str | None = None,
        experiment_id: str | None = None,
        otel_trace_id: str | None = None,
    ) -> "LiveSpan":
        """
        Create a new LiveSpan object from the given immutable span by
        cloning the underlying OpenTelemetry span within current context.

        This is particularly useful when we merging a remote trace into the current trace.
        We cannot merge the remote trace directly, because it is already stored as an immutable
        span, meaning that we cannot update metadata like trace ID, parent span ID,
        which are necessary for merging the trace.

        Args:
            span: The immutable span object to clone.
            parent_span_id: The parent span ID of the new span.
                If it is None, the span will be created as a root span.
            trace_id: The trace ID to be set on the new span. Specify this if you want to
                create the new span with a particular trace ID.
            experiment_id: The experiment ID to be set on the new span. If not specified, the
                experiment ID will be set to the current experiment ID.
            otel_trace_id: The OpenTelemetry trace ID of the new span in hex encoded format.
                If not specified, the newly generated trace ID will be used.

        Returns:
            The new LiveSpan object with the same state as the original span.

        :meta private:
        """
        from mlflow.tracing.trace_manager import InMemoryTraceManager

        trace_manager = InMemoryTraceManager.get_instance()
        parent_span = trace_manager.get_span_from_id(trace_id, parent_span_id)

        # Create a new span with the same name, parent, and start time
        otel_span = mlflow.tracing.provider.start_detached_span(
            name=span.name,
            parent=parent_span._span if parent_span else None,
            start_time_ns=span.start_time_ns,
            experiment_id=experiment_id,
        )

        # The latter one from attributes is the newly generated trace ID by the span processor.
        trace_id = trace_id or json.loads(otel_span.attributes.get(SpanAttributeKey.REQUEST_ID))
        # Span processor registers a new span in the in-memory trace manager, but we want to pop it
        clone_span = trace_manager._traces[trace_id].span_dict.pop(
            encode_span_id(otel_span.context.span_id)
        )

        # Copy all the attributes, inputs, outputs, and events from the original span
        clone_span.set_status(span.status)
        clone_span.set_attributes({
            k: v for k, v in span.attributes.items() if k != SpanAttributeKey.REQUEST_ID
        })
        if span.inputs:
            clone_span.set_inputs(span.inputs)
        if span.outputs:
            clone_span.set_outputs(span.outputs)
        for event in span.events:
            clone_span.add_event(event)
        if span.links:
            _logger.warning(
                "Span links on span '%s' will not be retained when copying to a new trace "
                "because link trace IDs may not resolve in the destination trace context.",
                span.name,
            )

        # Update trace ID and span ID
        context = span._span.get_span_context()
        clone_span._span._context = SpanContext(
            # Override otel_trace_id if provided, otherwise use the new trace ID
            trace_id=decode_id(otel_trace_id) if otel_trace_id else otel_span.context.trace_id,
            # Re-use same span ID as their ID space is local to the trace
            span_id=context.span_id,
            is_remote=context.is_remote,
            # Override trace flag as if it is sampled within current context.
            trace_flags=TraceFlags(TraceFlags.SAMPLED),
        )

        return clone_span


NO_OP_SPAN_TRACE_ID = "MLFLOW_NO_OP_SPAN_TRACE_ID"


class LazySpan(Span):
    """
    A span that keeps its stored dict form and only builds an OTel-backed Span
    when a property or conversion that needs one is accessed.

    TRACKING_STORE rows already persist the span as JSON. Returning ``LazySpan``
    from the store avoids an eager ``json.loads`` → ``Span.from_dict`` →
    ``to_dict``/``to_otel_proto`` round-trip when the consumer only needs the
    dict (for example ``get-trace-artifact`` or ``TraceData.to_dict``).

    When ``raw_json`` is provided and load-time translation did not modify the
    payload, artifact responses can emit that string directly and skip
    ``json.dumps``.
    """

    def __init__(self, span_dict: dict[str, Any], *, raw_json: str | None = None):
        # Skip Span.__init__: we intentionally avoid constructing an OTel span
        # until a caller needs property access or OTLP conversion.
        self.__dict__["_span_dict"] = span_dict
        self.__dict__["_raw_json"] = raw_json
        self.__dict__["_materialized"] = False

    @classmethod
    def from_stored_content(cls, content: str) -> "LazySpan":
        """Build a ``LazySpan`` from a TRACKING_STORE ``spans.content`` value."""
        # Deferred to avoid a circular import with mlflow.tracing.otel.translation.
        from mlflow.tracing.otel.translation import translate_loaded_span_with_status

        span_dict = json.loads(content)
        modified = translate_loaded_span_with_status(span_dict)
        return cls(span_dict, raw_json=None if modified else content)

    def to_dict(self) -> dict[str, Any]:
        # to_dict() returns the live mutable dict. Once a caller can mutate it,
        # raw JSON passthrough is no longer safe for subsequent exports.
        self.__dict__["_raw_json"] = None
        return self.__dict__["_span_dict"]

    def json_for_export(self) -> str:
        """Return JSON text for artifact export without an unnecessary re-dump."""
        raw_json = self.__dict__["_raw_json"]
        if raw_json is not None:
            return raw_json
        return json.dumps(self.__dict__["_span_dict"], separators=(",", ":"))

    def _ensure_materialized(self) -> None:
        if self.__dict__["_materialized"]:
            return
        span = Span.from_dict(self.__dict__["_span_dict"])
        self.__dict__["_span"] = span._span
        self.__dict__["_attributes"] = span._attributes
        self.__dict__["_attachments"] = span._attachments
        self.__dict__["_links"] = span._links
        self.__dict__["_materialized"] = True

    def __getattr__(self, name: str):
        self._ensure_materialized()
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            return super().__getattr__(name)

    def __reduce__(self):
        # Rebuild from the stored dict; the copy materializes on first access.
        return (LazySpan, (self.__dict__["_span_dict"],))

    def __deepcopy__(self, memo: dict[int, Any]) -> "LazySpan":
        new_lazy = LazySpan(
            copy.deepcopy(self.__dict__["_span_dict"], memo),
            raw_json=self.__dict__["_raw_json"],
        )
        memo[id(self)] = new_lazy
        return new_lazy

    def __repr__(self):
        if self.__dict__.get("_materialized"):
            return super().__repr__()
        span_dict = self.__dict__["_span_dict"]
        name = span_dict.get("name")
        attributes = span_dict.get("attributes") or {}
        request_id = attributes.get(SpanAttributeKey.REQUEST_ID)
        # request_id may still be JSON-encoded in persisted attributes.
        if isinstance(request_id, str):
            try:
                request_id = json.loads(request_id)
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        return (
            f"LazySpan(name={name!r}, trace_id={request_id!r}, "
            f"span_id={span_dict.get('span_id')!r}, "
            f"parent_id={span_dict.get('parent_span_id')!r})"
        )


def _reconstruct_span(span_dict: dict[str, Any], attachments: dict[str, Any]) -> Span:
    span = Span.from_dict(span_dict)
    span._attachments = attachments
    return span


class NoOpSpan(Span):
    """
    No-op implementation of the Span interface.

    Returned when span creation fails or when the span is dropped by the
    sampler. An optional ``otel_span`` can be provided to preserve the
    underlying OTel span context so that child spans inherit the same
    trace ID and sampling decision.

    E.g.

    .. code-block:: python

        with mlflow.start_span("span_name") as span:
            # Even if the span creation fails, the following calls should pass.
            span.set_inputs({"x": 1})
            # Do something

    """

    def __init__(self, otel_span=None):
        self._span = otel_span or NonRecordingSpan(context=None)
        self._attributes = {}
        self._links = []

    def __reduce__(self):
        return (NoOpSpan, (self._span,))

    def __deepcopy__(self, memo: dict[int, Any]) -> "NoOpSpan":
        new_noop = NoOpSpan(copy.deepcopy(self._span, memo))
        memo[id(self)] = new_noop
        return new_noop

    @property
    def trace_id(self):
        """
        No-op span returns a special trace ID to distinguish it from the real spans.
        """
        return NO_OP_SPAN_TRACE_ID

    @property
    def span_id(self):
        return None

    @property
    def name(self):
        return None

    @property
    def start_time_ns(self):
        return None

    @property
    def end_time_ns(self):
        return None

    @property
    def context(self):
        return None

    @property
    def parent_id(self):
        return None

    @property
    def status(self):
        return None

    @property
    def _trace_id(self):
        return None

    def set_inputs(self, inputs: dict[str, Any]):
        pass

    def set_outputs(self, outputs: dict[str, Any]):
        pass

    def set_attributes(self, attributes: dict[str, Any]):
        pass

    def set_attribute(self, key: str, value: Any):
        pass

    def set_description(self, description: str):
        pass

    def set_log_level(self, level: SpanLogLevel | int | str):
        pass

    def set_status(self, status: SpanStatus):
        pass

    def add_event(self, event: SpanEvent):
        pass

    def add_link(self, link: Link) -> None:
        pass

    def record_exception(self, exception: str | Exception):
        pass

    def end(
        self,
        outputs: Any | None = None,
        attributes: dict[str, Any] | None = None,
        status: SpanStatus | str | None = None,
        end_time_ns: int | None = None,
    ):
        pass


class _SpanAttributesRegistry:
    """
    A utility class to manage the span attributes.

    In MLflow users can add arbitrary key-value pairs to the span attributes, however,
    OpenTelemetry only allows a limited set of types to be stored in the attribute values.
    Therefore, we serialize all values into JSON string before storing them in the span.
    This class provides simple getter and setter methods to interact with the span attributes
    without worrying about the serde process.
    """

    def __init__(self, otel_span: OTelSpan):
        self._span = otel_span

    def get_all(self) -> dict[str, Any]:
        return {key: self.get(key) for key in self._span.attributes.keys()}

    def get(self, key: str):
        if serialized_value := self._span.attributes.get(key):
            try:
                return json.loads(serialized_value)
            except Exception:
                # If failed to deserialize (e.g., string value is directly set to OTel span),
                # return the original value as is.
                return serialized_value

    def set(self, key: str, value: Any):
        if not isinstance(key, str):
            _logger.warning(f"Attribute key must be a string, but got {type(key)}. Skipping.")
            return

        # NB: OpenTelemetry attribute can store not only string but also a few primitives like
        #   int, float, bool, and list of them. However, we serialize all into JSON string here
        #   for the simplicity in deserialization process.
        self._span.set_attribute(key, dump_span_attribute_value(value))


class _CachedSpanAttributesRegistry(_SpanAttributesRegistry):
    """
    A cache-enabled version of the SpanAttributesRegistry.

    The caching helps to avoid the redundant deserialization of the attribute, however, it does
    not handle the value change well. Therefore, this class should only be used for the persisted
    spans that are immutable, and thus implemented as a subclass of _SpanAttributesRegistry.
    """

    def __init__(self, otel_span: OTelSpan):
        super().__init__(otel_span)
        self._cache: dict[str, Any] = {}

    def get(self, key: str):
        if key not in self._cache:
            self._cache[key] = super().get(key)
        return self._cache[key]

    def set(self, key: str, value: Any):
        raise MlflowException(
            "The attributes of the immutable span must not be updated.", INVALID_PARAMETER_VALUE
        )
