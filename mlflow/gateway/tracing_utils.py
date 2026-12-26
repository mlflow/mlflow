import dataclasses
import functools
import inspect
import json
import logging
import os
from collections.abc import Callable
from typing import Any

import pydantic
from opentelemetry.sdk.trace import Event as OTelEvent
from opentelemetry.trace import Status, StatusCode

import mlflow
from mlflow.entities import LiveSpan, SpanStatus, SpanStatusCode, SpanType
from mlflow.entities.trace_location import MlflowExperimentLocation
from mlflow.gateway.config import GatewayRequestType
from mlflow.gateway.constants import MLFLOW_GATEWAY_CALLER_HEADER, GatewaySpanAttributeKey
from mlflow.gateway.schemas.chat import StreamResponsePayload
from mlflow.gateway.utils import parse_sse_lines
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
from mlflow.tracing.constant import SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.distributed import (
    _get_experiment_id_from_headers,
    _is_caller_tracking_to_requested_server,
    set_tracing_context_from_http_request_headers,
)
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils.processor import register_internal_span_processor

_logger = logging.getLogger(__name__)

# MLflow span attributes that carry raw request/response content. Every other
# `mlflow.*` attribute is metadata (span type, token usage, cost, model, ...) and is kept.
_MLFLOW_CONTENT_ATTRIBUTE_KEYS = frozenset({
    SpanAttributeKey.INPUTS,
    SpanAttributeKey.OUTPUTS,
    SpanAttributeKey.CHAT_TOOLS,
    SpanAttributeKey.INTERMEDIATE_OUTPUTS,
})
# Non-`mlflow.*` attributes known to be metadata: the gateway's own span attributes and the
# user/session IDs copied onto root spans. Anything else (e.g. `gen_ai.input.messages`, which
# MLflow would read back as span inputs, or `proxy_path`, which carries the caller's path and
# query string) is dropped, so redaction fails closed for content it doesn't know about.
_KEPT_NON_MLFLOW_ATTRIBUTE_KEYS = frozenset({
    GatewaySpanAttributeKey.ENDPOINT_ID,
    GatewaySpanAttributeKey.ENDPOINT_NAME,
    GatewaySpanAttributeKey.SERVER_URL,
    GatewaySpanAttributeKey.ACTION,
    GatewaySpanAttributeKey.METHOD,
    GatewaySpanAttributeKey.STREAMING,
    SpanAttributeKey.USER_ID,
    SpanAttributeKey.SESSION_ID,
})

# Only exception events are kept, reduced to these attributes: the message and stack trace
# can echo request content (e.g. a guardrail rationale quoting the prompt). All other events
# (e.g. streaming chunk events) are dropped.
_EXCEPTION_EVENT_NAME = "exception"
_KEPT_EXCEPTION_EVENT_ATTRIBUTES = ("exception.type", "exception.escaped")

# Set on spans redacted by their root's end while still open. Their trace may be exported and
# gone from InMemoryTraceManager by the time they end, so they are redacted again then without
# looking up the flag. (No new spans can start under a trace once it is exported.)
_REDACTED_WHILE_OPEN_MARKER = "_mlflow_gateway_redacted_while_open"


def _is_kept_attribute(key: str) -> bool:
    if key.startswith("mlflow."):
        return key not in _MLFLOW_CONTENT_ATTRIBUTE_KEYS
    return key in _KEPT_NON_MLFLOW_ATTRIBUTE_KEYS


def _drop_content_attributes(span: LiveSpan) -> None:
    # Drop the attributes outright rather than substituting a placeholder, matching how
    # OTel GenAI instrumentations omit content when capture is disabled. There is no
    # public API to remove a span attribute, so mutate the OpenTelemetry mapping, and
    # fall back to blanking the values through the public API if that ever fails.
    try:
        attributes = span._span._attributes
        # Snapshot the keys under the mapping's own lock: the root's end also redacts spans
        # still open in other threads, which may be setting attributes concurrently.
        with attributes._lock:
            keys = list(attributes._dict)
        for key in keys:
            if not _is_kept_attribute(key):
                attributes.pop(key, None)
    except Exception:
        _logger.debug("Falling back to blanking span attributes", exc_info=True)
        for key in [key for key in span.attributes if not _is_kept_attribute(key)]:
            span.set_attribute(key, None)


def _drop_attachments(span: LiveSpan) -> None:
    # Images, audio, and other binary payloads are pulled out of the inputs/outputs into
    # attachments, which are uploaded separately from the span attributes.
    span._attachments.clear()


def _scrub_span_events(span: LiveSpan) -> None:
    # There is no public API to remove or edit span events, so rewrite the underlying
    # OpenTelemetry event list in place. The redaction tests exercise these internals, so an
    # OpenTelemetry upgrade that changes them fails CI instead of leaking content.
    events = span._span._events
    with events._lock:
        scrubbed = [
            OTelEvent(
                _EXCEPTION_EVENT_NAME,
                attributes={
                    key: value
                    for key, value in (event.attributes or {}).items()
                    if key in _KEPT_EXCEPTION_EVENT_ATTRIBUTES
                },
                timestamp=event.timestamp,
            )
            for event in events._dq
            if event.name == _EXCEPTION_EVENT_NAME
        ]
        events._dq.clear()
        events._dq.extend(scrubbed)


def _clear_error_description(span: LiveSpan) -> None:
    # The status description carries the error message, which can echo content too;
    # the ERROR code itself is kept. Assign the OpenTelemetry status directly: since
    # opentelemetry-sdk 1.46.0, `set_status` ignores a same-code update that drops the
    # description (https://github.com/open-telemetry/opentelemetry-python/issues/5661).
    # Read the status once so the check and the replacement see the same value; `set_status`
    # takes no lock, so a concurrent update from a still-open child can't be fully excluded.
    otel_span = span._span
    status = otel_span._status
    if status.status_code is StatusCode.ERROR and status.description:
        otel_span._status = Status(StatusCode.ERROR)


_SCRUB_STEPS = (
    _drop_content_attributes,
    _drop_attachments,
    _scrub_span_events,
    _clear_error_description,
)


def _scrub_span_content(span: LiveSpan) -> None:
    # Steps are independent so one failing (e.g. an OpenTelemetry internals change)
    # doesn't leave the others undone. Never raise: redaction must not fail the request.
    for step in _SCRUB_STEPS:
        try:
            step(span)
        except Exception:
            _logger.warning(
                "Failed to redact content from gateway span %s (%s); it may be exported "
                "with request/response content.",
                span.name,
                step.__name__,
                exc_info=True,
            )


def _exclude_content_span_processor(span: LiveSpan) -> None:
    """Redact content from every span of a content-excluded gateway trace.

    Runs at every span end, before any exporter sees the span, so it covers the gateway
    span itself and the provider model, guardrail, and judge spans nested under it. The
    flag lives in the trace's own metadata, so the decision shares the trace's lifetime
    and never depends on which request's context happens to be active when a span ends.

    Like every MLflow span processor, this only sees spans ended through MLflow's tracing
    APIs; spans a third-party OpenTelemetry instrumentation ends directly bypass it.
    """
    if getattr(span, _REDACTED_WHILE_OPEN_MARKER, False):
        _scrub_span_content(span)
        return

    with InMemoryTraceManager.get_instance().get_trace(span.trace_id) as trace:
        if trace is None or (
            trace.info.trace_metadata.get(TraceMetadataKey.GATEWAY_EXCLUDE_CONTENT) != "true"
        ):
            return
        # The trace is exported when its root span ends, or once spans still open then
        # have ended (e.g. a hung guardrail when the trace times out), so the root also
        # redacts those right away.
        open_spans = (
            [s for s in trace.span_dict.values() if s is not span and s.end_time_ns is None]
            if span.parent_id is None
            else []
        )
    for open_span in open_spans:
        setattr(open_span, _REDACTED_WHILE_OPEN_MARKER, True)
    for s in [span, *open_spans]:
        _scrub_span_content(s)


@dataclasses.dataclass
class _ModelSpanInfo:
    name: str
    attributes: dict[str, Any]
    status: SpanStatus | None = None
    start_time_ns: int | None = None
    end_time_ns: int | None = None


def _extract_caller(request_headers: dict[str, str] | None) -> str | None:
    """Extract a caller identifier from request headers.

    Checks the ``X-MLflow-Gateway-Caller`` header first, then falls back to the
    product token of the ``User-Agent`` header (the part before the first ``/``).
    Returns ``None`` when no useful identifier is found.
    """
    if not request_headers:
        return None
    lower = {k.lower(): v for k, v in request_headers.items()}
    if caller := lower.get(MLFLOW_GATEWAY_CALLER_HEADER.lower()):
        return caller
    if user_agent := lower.get("user-agent", ""):
        if product := user_agent.split("/")[0].strip():
            return product
    return None


def build_gateway_trace_metadata(
    endpoint_config: GatewayEndpointConfig,
    metadata: dict[str, Any] | None = None,
    request_headers: dict[str, str] | None = None,
    request_type: GatewayRequestType | None = None,
) -> dict[str, Any]:
    """Trace metadata recorded for a gateway request: the endpoint, request type and caller,
    on top of ``metadata`` (e.g. auth user info), plus the content-exclusion flag that makes
    the trace's spans be redacted before export.
    """
    combined_metadata = metadata.copy() if metadata else {}
    combined_metadata[TraceMetadataKey.GATEWAY_ENDPOINT_ID] = endpoint_config.endpoint_id
    if endpoint_config.exclude_content:
        # Registered here, by the only code that sets the flag, so a flagged trace can never
        # go out without the processor that redacts it. Done on first use rather than at
        # import, so processes that never serve such an endpoint don't pay a per-span check.
        register_internal_span_processor(_exclude_content_span_processor)
        combined_metadata[TraceMetadataKey.GATEWAY_EXCLUDE_CONTENT] = "true"
    if request_type:
        combined_metadata[TraceMetadataKey.GATEWAY_REQUEST_TYPE] = request_type
    if caller := _extract_caller(request_headers):
        combined_metadata[TraceMetadataKey.GATEWAY_CALLER] = caller
    return combined_metadata


def _record_gateway_trace_metadata(metadata: dict[str, Any]) -> None:
    if span := mlflow.get_current_active_span():
        mlflow.update_current_trace(
            metadata={**metadata, TraceMetadataKey.GATEWAY_SPAN_ID: span.span_id}
        )


def _dump_payload(value: Any) -> Any:
    """Serialize pydantic request payloads without None fields so the trace input
    shows only the fields the caller actually sent, not every optional parameter.
    """
    if isinstance(value, pydantic.BaseModel):
        return value.model_dump(exclude_none=True)
    return value


def _maybe_unwrap_single_arg_input(args: tuple[Any], kwargs: dict[str, Any]):
    """Unwrap inputs so trace shows the request body directly.

    Extracts the payload kwarg if present, otherwise unwraps single-argument inputs.
    """
    span = mlflow.get_current_active_span()
    if not span:
        return

    # For passthrough endpoints with kwargs, extract the payload key
    # This takes precedence to handle cases where functions are called with
    # keyword arguments (e.g., action=..., payload=..., headers=...)
    if "payload" in kwargs:
        span.set_inputs(_dump_payload(kwargs["payload"]))
    # For other endpoints with a single positional argument
    elif len(args) == 1 and not kwargs:
        span.set_inputs(_dump_payload(args[0]))


def _has_traceparent(headers: dict[str, str]) -> bool:
    return "traceparent" in headers or "Traceparent" in headers


def _gateway_span_name(endpoint_config: GatewayEndpointConfig) -> str:
    return f"gateway/{endpoint_config.endpoint_name}"


def _gateway_span_attributes(
    endpoint_config: GatewayEndpointConfig,
    request_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    attrs = {
        GatewaySpanAttributeKey.ENDPOINT_ID: endpoint_config.endpoint_id,
        GatewaySpanAttributeKey.ENDPOINT_NAME: endpoint_config.endpoint_name,
    }
    if request_headers:
        if host := request_headers.get("host") or request_headers.get("Host"):
            attrs[GatewaySpanAttributeKey.SERVER_URL] = host
    return attrs


_MODEL_SPAN_ATTRIBUTE_KEYS = [
    SpanAttributeKey.CHAT_USAGE,
    SpanAttributeKey.LLM_COST,
    SpanAttributeKey.MODEL,
    SpanAttributeKey.MODEL_PROVIDER,
    SpanAttributeKey.MODEL_REGION,
]


def _get_model_span_info(gateway_trace_id: str) -> list[_ModelSpanInfo]:
    """Read name and attributes from non-root model spans within a gateway trace."""
    trace_manager = InMemoryTraceManager.get_instance()
    results: list[_ModelSpanInfo] = []
    with trace_manager.get_trace(gateway_trace_id) as trace:
        if trace is None:
            return results
        for span in trace.span_dict.values():
            if span.parent_id is None:
                continue
            attrs = {}
            for key in _MODEL_SPAN_ATTRIBUTE_KEYS:
                if value := span.get_attribute(key):
                    attrs[key] = value
            if attrs:
                results.append(
                    _ModelSpanInfo(
                        name=span.name,
                        attributes=attrs,
                        status=span.status,
                        start_time_ns=span.start_time_ns,
                        end_time_ns=span.end_time_ns,
                    )
                )
    return results


def _maybe_create_distributed_span(
    request_headers: dict[str, str] | None,
    endpoint_config: GatewayEndpointConfig,
) -> None:
    """Create lightweight mirror spans under the caller's distributed trace.

    When a ``traceparent`` header is present the gateway already records a
    full trace (with payloads) in its own experiment.  This helper attaches a
    *summary* to the caller's trace so that the caller can see gateway
    activity without duplicating large request/response bodies.

    The resulting shape in the caller's trace looks like::

        [caller span]
          └── gateway/<endpoint>          # attributes: endpoint info + linked trace id
                ├── model/<provider>/<m>   # attributes: usage, model, status
                └── model/<provider>/<m>   # (one per non-root gateway span)
    """
    if not request_headers or not _has_traceparent(request_headers):
        return

    # These spans can reach the store before the caller's trace does, and the first write decides
    # the trace's experiment. Without the caller's experiment, they would create the trace in the
    # server's default experiment, and the caller's own trace would then be rejected.
    if _get_experiment_id_from_headers(request_headers) is None:
        _logger.debug("Skipping gateway spans: the request does not hold the caller's experiment")
        return

    # The same experiment ID can refer to an unrelated experiment on this server.
    if not _is_caller_tracking_to_requested_server(
        request_headers, path_prefix=os.environ.get("_MLFLOW_STATIC_PREFIX", "")
    ):
        _logger.debug("Skipping gateway spans: the caller does not track to this server")
        return

    gateway_trace_id = None
    if span := mlflow.get_current_active_span():
        gateway_trace_id = span.trace_id

    model_infos = _get_model_span_info(gateway_trace_id) if gateway_trace_id else []

    try:
        with set_tracing_context_from_http_request_headers(request_headers):
            with mlflow.start_span(
                name=_gateway_span_name(endpoint_config),
                span_type=SpanType.LLM,
            ) as gw_span:
                attrs = _gateway_span_attributes(endpoint_config, request_headers)
                if gateway_trace_id:
                    attrs[SpanAttributeKey.LINKED_GATEWAY_TRACE_ID] = gateway_trace_id
                gw_span.set_attributes(attrs)

                for info in model_infos:
                    model_span = mlflow.start_span_no_context(
                        name=info.name,
                        span_type=SpanType.LLM,
                        parent_span=gw_span,
                        attributes=info.attributes,
                        start_time_ns=info.start_time_ns,
                    )
                    model_span.end(
                        status=info.status,
                        end_time_ns=info.end_time_ns,
                    )
    except Exception:
        _logger.debug("Failed to create distributed trace span for gateway call", exc_info=True)


def _maybe_set_stream_status(
    stream_status_resolver: Callable[[list[Any]], SpanStatus | None],
    chunks: list[Any],
) -> None:
    try:
        if (status := stream_status_resolver(chunks)) and (
            span := mlflow.get_current_active_span()
        ):
            span.set_status(status)
    except Exception:
        _logger.debug("Failed to resolve gateway stream status", exc_info=True)


def maybe_traced_gateway_call(
    func: Callable[..., Any],
    endpoint_config: GatewayEndpointConfig,
    metadata: dict[str, Any] | None = None,
    output_reducer: Callable[[list[Any]], Any] | None = None,
    request_headers: dict[str, str] | None = None,
    request_type: GatewayRequestType | None = None,
    on_complete: Callable[[], None] | None = None,
    message_format: str | None = None,
    stream_status_resolver: Callable[[list[Any]], SpanStatus | None] | None = None,
) -> Callable[..., Any]:
    """
    Wrap a gateway function with tracing.

    When the endpoint is configured with ``exclude_content``, request/response
    content (span inputs/outputs, chat tools, stream chunk events, and error messages)
    is dropped from the gateway span and every span nested under it before export,
    while usage metadata (token usage, cost, model, latency, status code, exception
    type) is kept.

    Args:
        func: The function to trace.
        endpoint_config: The gateway endpoint configuration.
        metadata: Additional metadata to include in the trace (e.g., auth user info).
        output_reducer: A function to aggregate streaming chunks into a single output.
        request_headers: HTTP request headers; if they contain a traceparent header,
            a span will also be created under the agent's distributed trace.
        request_type: The type of gateway request (e.g., GatewayRequestType.CHAT).
        on_complete: A no-arg callback invoked inside the trace context after the
            provider call completes (in ``finally``).
        message_format: Optional message format string (e.g. ``"anthropic"``,
            ``"gemini"``) stored as ``mlflow.message.format`` on the span so the
            UI can render the Chat tab for provider-native response shapes.
        stream_status_resolver: For streaming calls, a function that receives all chunks
            once the stream completes and returns a status to set on the gateway span, or
            ``None`` to keep the default. Use it when a provider reports a failure inside
            the stream rather than through an HTTP error, so nothing raises.

    Returns:
        A traced version of the function.

    Usage:
        result = await traced_gateway_call(provider.chat, endpoint_config)(payload)
    """
    if not endpoint_config.usage_tracking:
        return func

    span_attributes = _gateway_span_attributes(endpoint_config, request_headers)
    if message_format:
        span_attributes[SpanAttributeKey.MESSAGE_FORMAT] = message_format

    trace_kwargs = {
        "name": _gateway_span_name(endpoint_config),
        "attributes": span_attributes,
        "output_reducer": output_reducer,
        "trace_destination": MlflowExperimentLocation(endpoint_config.experiment_id),
    }

    combined_metadata = build_gateway_trace_metadata(
        endpoint_config, metadata, request_headers, request_type
    )

    # Wrap function to set metadata inside the trace context
    if inspect.isasyncgenfunction(func):

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            _record_gateway_trace_metadata(combined_metadata)
            _maybe_unwrap_single_arg_input(args, kwargs)
            chunks = []
            try:
                async for item in func(*args, **kwargs):
                    if stream_status_resolver:
                        chunks.append(item)
                    yield item
                if stream_status_resolver:
                    _maybe_set_stream_status(stream_status_resolver, chunks)
            finally:
                if on_complete:
                    try:
                        on_complete()
                    except Exception:
                        _logger.debug("on_complete callback failed", exc_info=True)
                _maybe_create_distributed_span(request_headers, endpoint_config)

    elif inspect.iscoroutinefunction(func):

        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            _record_gateway_trace_metadata(combined_metadata)
            _maybe_unwrap_single_arg_input(args, kwargs)
            try:
                result = await func(*args, **kwargs)
            finally:
                if on_complete:
                    try:
                        on_complete()
                    except Exception:
                        _logger.debug("on_complete callback failed", exc_info=True)
                _maybe_create_distributed_span(request_headers, endpoint_config)
            return result

    else:

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            _record_gateway_trace_metadata(combined_metadata)
            _maybe_unwrap_single_arg_input(args, kwargs)
            try:
                result = func(*args, **kwargs)
            finally:
                if on_complete:
                    try:
                        on_complete()
                    except Exception:
                        _logger.debug("on_complete callback failed", exc_info=True)
                _maybe_create_distributed_span(request_headers, endpoint_config)
            return result

    return mlflow.trace(wrapper, **trace_kwargs)


def aggregate_chat_stream_chunks(chunks: list[StreamResponsePayload]) -> dict[str, Any] | None:
    """
    Aggregate streaming chat completion chunks into a single ChatCompletion-like response.

    Returns:
        A ChatCompletion-like response.
    """
    if not chunks:
        return None

    # Group state per choice index
    choices_state: dict[int, dict[str, Any]] = {}

    for chunk in chunks:
        for choice in chunk.choices:
            state = choices_state.setdefault(
                choice.index,
                {
                    "role": None,
                    "content_parts": [],
                    "tool_calls_by_index": {},
                    "finish_reason": None,
                },
            )
            delta = choice.delta
            if delta.role and state["role"] is None:
                state["role"] = delta.role
            if delta.content:
                state["content_parts"].append(delta.content)
            if choice.finish_reason:
                state["finish_reason"] = choice.finish_reason
            if delta.tool_calls:
                for tc_delta in delta.tool_calls:
                    tc = state["tool_calls_by_index"].setdefault(
                        tc_delta.index,
                        {"id": None, "type": "function", "name": "", "arguments": ""},
                    )
                    if tc_delta.id:
                        tc["id"] = tc_delta.id
                    if tc_delta.type:
                        tc["type"] = tc_delta.type
                    if tc_delta.function:
                        if tc_delta.function.name:
                            tc["name"] += tc_delta.function.name
                        if tc_delta.function.arguments:
                            tc["arguments"] += tc_delta.function.arguments

    aggregated_choices = []
    for choice_index, state in sorted(choices_state.items()):
        message: dict[str, Any] = {
            "role": state["role"] or "assistant",
            "content": "".join(state["content_parts"]) or None,
        }
        if state["tool_calls_by_index"]:
            message["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": tc["type"],
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for tc in state["tool_calls_by_index"].values()
            ]
        aggregated_choices.append({
            "index": choice_index,
            "message": message,
            "finish_reason": state["finish_reason"] or "stop",
        })

    last_chunk = chunks[-1]
    result = {
        "id": last_chunk.id,
        "object": "chat.completion",
        "created": last_chunk.created,
        "model": last_chunk.model,
        "choices": aggregated_choices,
    }

    if last_chunk.usage:
        result["usage"] = {
            "prompt_tokens": last_chunk.usage.prompt_tokens,
            "completion_tokens": last_chunk.usage.completion_tokens,
            "total_tokens": last_chunk.usage.total_tokens,
        }

    return result


def aggregate_anthropic_messages_stream_chunks(
    chunks: list[bytes],
) -> dict[str, Any] | None:
    """
    Aggregate raw Anthropic Messages API SSE streaming chunks into a single Messages response.

    Processes the following Anthropic streaming event types:
    - ``message_start``: extracts id, model, role, and input token usage
    - ``content_block_start``: initialises text, thinking, redacted_thinking, tool_use, or server
      tool (e.g. ``server_tool_use``, ``web_search_tool_result``) content blocks
    - ``content_block_delta``: appends text, thinking, signature, and tool input JSON deltas
    - ``message_delta``: extracts stop_reason, stop_sequence, and output token usage

    Returns a dict matching the Anthropic Messages API non-streaming response shape::

        {
            "id": "msg_...",
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "text", "text": "..."},
                {"type": "tool_use", "id": "...", "name": "...", "input": {...}},
            ],
            "model": "...",
            "stop_reason": "end_turn",
            "stop_sequence": null,
            "usage": {"input_tokens": N, "cache_read_input_tokens": C, "output_tokens": M},
        }

    Returns ``None`` if *chunks* is empty or contains no parseable events.
    """
    if not chunks:
        return None

    # Concatenate all raw bytes before parsing. The aiohttp streaming iterator
    # yields arbitrary-sized byte chunks that can split a single SSE "data:" line
    # across multiple pieces; parse_sse_lines() requires complete lines. Joining
    # here ensures no events are silently dropped due to mid-line splits.
    combined = b"".join(chunks)

    msg_id: str | None = None
    model: str | None = None
    role: str = "assistant"
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: dict[str, Any] = {}
    # Ordered dict keyed by content block index preserving insertion order
    content_blocks: dict[int, dict[str, Any]] = {}

    for event in parse_sse_lines(combined):
        match event:
            case {"type": "message_start", "message": dict(msg)}:
                msg_id = msg.get("id")
                model = msg.get("model")
                role = msg.get("role", "assistant")
                # Merge all usage fields (input_tokens, cache_read_input_tokens,
                # cache_creation_input_tokens, …) present in message_start.
                if msg_usage := msg.get("usage"):
                    usage.update({k: v for k, v in msg_usage.items() if v is not None})
            case {
                "type": "content_block_start",
                "index": int(index),
                "content_block": dict(block),
            }:
                block_type = block.get("type")
                if block_type == "tool_use":
                    content_blocks[index] = {
                        "type": "tool_use",
                        "id": block.get("id"),
                        "name": block.get("name"),
                        "_input_json": "",
                    }
                else:
                    # Copy the block as-is so text, thinking, and redacted_thinking blocks
                    # keep their type and fields (e.g. redacted_thinking ``data``).
                    content_blocks[index] = dict(block)
            case {
                "type": "content_block_delta",
                "index": int(index),
                "delta": dict(delta),
            }:
                block = content_blocks.get(index)
                if block is None:
                    continue
                match delta.get("type"):
                    case "text_delta":
                        block["text"] = block.get("text", "") + delta.get("text", "")
                    case "thinking_delta":
                        block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
                    case "signature_delta":
                        block["signature"] = block.get("signature", "") + delta.get("signature", "")
                    case "input_json_delta":
                        block["_input_json"] = block.get("_input_json", "") + delta.get(
                            "partial_json", ""
                        )
            case {"type": "message_delta", "delta": dict(delta)}:
                stop_reason = delta.get("stop_reason", stop_reason)
                stop_sequence = delta.get("stop_sequence", stop_sequence)
                # Merge output_tokens (and any extra fields) from message_delta.
                if delta_usage := event.get("usage"):
                    usage.update({k: v for k, v in delta_usage.items() if v is not None})

    if msg_id is None and not content_blocks:
        return None

    # Finalise content blocks: parse accumulated tool input JSON
    content: list[dict[str, Any]] = []
    for block in (content_blocks[i] for i in sorted(content_blocks)):
        # tool_use and server tool blocks (e.g. server_tool_use) stream their input as JSON deltas.
        if (raw_json := block.pop("_input_json", None)) is not None:
            try:
                block["input"] = json.loads(raw_json) if raw_json else {}
            except json.JSONDecodeError:
                block["input"] = {}
        content.append(block)

    result: dict[str, Any] = {
        "id": msg_id,
        "type": "message",
        "role": role,
        "content": content,
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
    }
    if usage:
        result["usage"] = usage

    return result


def aggregate_gemini_stream_generate_content_chunks(
    chunks: list[bytes],
) -> dict[str, Any] | None:
    """
    Aggregate raw Gemini ``streamGenerateContent`` SSE chunks into a single response.

    Each streaming event is a complete JSON object in the Gemini
    ``GenerateContentResponse`` format. Text parts are concatenated across all events;
    function-call parts and metadata (``finishReason``, ``usageMetadata``) are taken
    from the last event that carries them.

    Returns a dict matching the Gemini non-streaming ``generateContent`` response shape::

        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "..."},
                            {"functionCall": {"name": "...", "args": {...}}},
                        ],
                        "role": "model",
                    },
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": N,
                "candidatesTokenCount": M,
                "totalTokenCount": T,
            },
        }

    Returns ``None`` if *chunks* is empty or contains no parseable events.
    """
    if not chunks:
        return None

    # Concatenate before parsing: aiohttp yields arbitrary-sized byte chunks that
    # can split a single SSE "data:" line across multiple pieces.
    combined = b"".join(chunks)

    # candidate index → accumulated state
    candidates_state: dict[int, dict[str, Any]] = {}
    usage_metadata: dict[str, Any] | None = None

    for event in parse_sse_lines(combined):
        for cand_idx, candidate in enumerate(event.get("candidates", [])):
            idx = candidate.get("index", cand_idx)
            state = candidates_state.setdefault(
                idx,
                {
                    "role": "model",
                    "text_parts": [],
                    "function_call_parts": [],
                    "finish_reason": None,
                },
            )
            content = candidate.get("content", {})
            if role := content.get("role"):
                state["role"] = role
            for part in content.get("parts", []):
                if "text" in part:
                    state["text_parts"].append(part["text"])
                elif "functionCall" in part:
                    state["function_call_parts"].append(part["functionCall"])
            if finish_reason := candidate.get("finishReason"):
                state["finish_reason"] = finish_reason
        if um := event.get("usageMetadata"):
            usage_metadata = um

    if not candidates_state:
        return None

    candidates = []
    for idx, state in sorted(candidates_state.items()):
        parts: list[dict[str, Any]] = []
        if text := "".join(state["text_parts"]):
            parts.append({"text": text})
        parts.extend({"functionCall": fc} for fc in state["function_call_parts"])
        candidates.append({
            "content": {"parts": parts, "role": state["role"]},
            "finishReason": state["finish_reason"],
            "index": idx,
        })

    result: dict[str, Any] = {"candidates": candidates}
    if usage_metadata:
        result["usageMetadata"] = usage_metadata
    return result


_OPENAI_RESPONSES_TERMINAL_EVENT_TYPES = frozenset({
    "response.completed",
    "response.incomplete",
    "response.failed",
})


def aggregate_openai_responses_stream_chunks(
    chunks: list[bytes],
) -> dict[str, Any] | None:
    """
    Aggregate raw OpenAI Responses API SSE streaming chunks into a single response object.

    The OpenAI Responses streaming API ends with a terminal event (``response.completed``,
    ``response.incomplete``, or ``response.failed``) that contains the fully-assembled
    response object — including all output items, content parts, status details, and
    token usage. This function locates that event and returns its ``response`` field,
    giving the same shape as a non-streaming Responses API call::

        {
            "id": "resp_...",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "..."}],
                }
            ],
            "usage": {"input_tokens": N, "output_tokens": M, "total_tokens": T},
            ...
        }

    Returns ``None`` if *chunks* is empty or contains no terminal event.
    """
    if not chunks:
        return None

    # Scan chunks incrementally to avoid materializing a second full copy of the
    # stream bytes.  aiohttp yields arbitrary-sized byte chunks that can bisect a
    # ``data:`` line, so we carry any trailing incomplete line into the next
    # iteration rather than joining everything up front.
    leftover = b""
    for chunk in chunks:
        data = leftover + chunk
        # Split on newlines, keeping the last (potentially incomplete) segment.
        lines = data.split(b"\n")
        leftover = lines[-1]
        complete = b"\n".join(lines[:-1]) + b"\n"
        for event in parse_sse_lines(complete):
            if event.get("type") in _OPENAI_RESPONSES_TERMINAL_EVENT_TYPES:
                return event.get("response")

    # Flush any remaining bytes that were not followed by a newline.
    if leftover:
        for event in parse_sse_lines(leftover):
            if event.get("type") in _OPENAI_RESPONSES_TERMINAL_EVENT_TYPES:
                return event.get("response")

    return None


def openai_responses_stream_status(chunks: list[bytes]) -> SpanStatus | None:
    """
    Return an ERROR status if an OpenAI Responses API stream ended with ``response.failed``.

    The upstream request still succeeds with HTTP 200 in that case, so the span would
    otherwise be marked OK. ``response.incomplete`` (e.g. ``max_output_tokens``) is a normal
    outcome, like ``finish_reason="length"`` in Chat Completions, and keeps the default status.
    """
    response = aggregate_openai_responses_stream_chunks(chunks)
    if not response or response.get("status") != "failed":
        return None
    error = response.get("error") or {}
    description = ": ".join(filter(None, (error.get("code"), error.get("message"))))
    return SpanStatus(SpanStatusCode.ERROR, description=description)
