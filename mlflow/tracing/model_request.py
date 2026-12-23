"""Record native model requests at a shared HTTP boundary, independent of framework formats."""

import contextlib
import functools
import json
import logging
import threading
import time
import weakref
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import unquote, urlsplit

from mlflow.environment_variables import (
    MLFLOW_ENABLE_SPAN_REPLAY,
    MLFLOW_SPAN_REPLAY_MAX_TRACE_BYTES,
)
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.utils.import_hooks import register_post_import_hook

_logger = logging.getLogger(__name__)
_last_span = ContextVar("mlflow_model_request_parent", default=None)
_pending_requests = ContextVar("mlflow_pending_model_requests", default=())
_capturing = ContextVar("mlflow_capturing_model_request", default=False)
_lock = threading.RLock()
_installed = False
_responses = weakref.WeakKeyDictionary()
_trace_bytes = weakref.WeakKeyDictionary()
_MAX_PENDING_REQUESTS = 64
_CAPTURE_BYTE_LIMIT_ERROR = "The recorded request exceeds the per-trace replay capture byte limit."


@dataclass
class _CapturedRequest:
    protocol: str
    request_json: str | None
    started_ns: int = field(default_factory=time.time_ns)
    model: str | None = None
    capture_error: str | None = None
    limit_bytes: int = 0
    span: Any | None = None
    ended_ns: int | None = None
    status: int = 0
    response: Any | None = None
    response_complete: bool = False
    error_event: Any | None = None
    error_description: str | None = None
    response_reference: weakref.ReferenceType | None = None
    response_finalizer: weakref.finalize | None = None
    chunks: bytearray = field(default_factory=bytearray)
    exceeded_response_limit: bool = False
    finished: bool = False
    reading: int = 0

    def observe(self, chunk):
        if self.finished or self.exceeded_response_limit:
            return
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        if not isinstance(chunk, (bytes, bytearray)):
            return
        if len(self.chunks) + len(chunk) > self.limit_bytes:
            self.chunks.clear()
            self.exceeded_response_limit = True
        else:
            self.chunks.extend(chunk)


def _request_protocol(path):
    for suffix, protocol, field_name in (
        ("/chat/completions", "openai_chat", "messages"),
        ("/responses", "openai_responses", "input"),
        ("/messages", "anthropic_messages", "messages"),
        (":generateContent", "gemini_generate_content", "contents"),
        (":streamGenerateContent", "gemini_generate_content", "contents"),
        ("/converse", "bedrock_converse", "messages"),
        ("/systemone", "typesafe_system_one", "state"),
    ):
        if path.rstrip("/").endswith(suffix):
            return protocol, field_name
    return None, None


def enable_capture():
    global _installed
    if not MLFLOW_ENABLE_SPAN_REPLAY.get():
        return
    with _lock:
        if _installed:
            return
        _installed = True
        for name in ("httpx", "httpx2"):
            register_post_import_hook(_patch_httpx, name)
        register_post_import_hook(_patch_urllib3_pool, "urllib3.connectionpool")
        register_post_import_hook(_patch_urllib3_response, "urllib3.response")


def on_span_start(span):
    if MLFLOW_ENABLE_SPAN_REPLAY.get() and not _capturing.get():
        if span.parent_id is None:
            _pending_requests.set(
                tuple(
                    item
                    for item in _pending_requests.get()
                    if item.started_ns >= span.start_time_ns
                )
            )
        _last_span.set(weakref.ref(span))
        enable_capture()


def _parent_span():
    from mlflow.tracing.fluent import get_current_active_span

    active = get_current_active_span()
    reference = _last_span.get()
    pending = reference() if reference else None
    if pending is not None and pending._is_recording():
        if active is None or active.trace_id == pending.trace_id:
            return pending
    return active


def _reserve_bytes(parent, size):
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    limit = MLFLOW_SPAN_REPLAY_MAX_TRACE_BYTES.get()
    if size > limit or limit <= 0:
        return False
    if parent is None:
        return True
    with InMemoryTraceManager.get_instance().get_trace(parent.trace_id) as trace:
        root = trace.get_root_span() if trace else None
        if root is None:
            return False
        with _lock:
            used = _trace_bytes.get(root._span, 0)
            if used + size > limit:
                return False
            _trace_bytes[root._span] = used + size
            return True


def _start_captured_span(capture, parent):
    from mlflow.entities import SpanType
    from mlflow.tracing.fluent import start_span_no_context

    envelope = {
        "schema_version": 1,
        "protocol": capture.protocol,
        "encoding": "json",
        "payload_attribute": SpanAttributeKey.INPUTS,
        "provenance": {"capture": "http_body", "method": "POST"},
    }
    if capture.capture_error:
        envelope["capture_error"] = capture.capture_error
    attributes = {SpanAttributeKey.MODEL_REQUEST: envelope}
    if capture.model:
        attributes[SpanAttributeKey.MODEL] = capture.model
    # The JSON text is authoritative. A dict would externalize inline media during
    # normal input serialization, and browser parsing would round large integers.
    capture.span = start_span_no_context(
        name="model_request",
        span_type=SpanType.CHAT_MODEL,
        parent_span=parent,
        inputs=capture.request_json,
        attributes=attributes,
        start_time_ns=capture.started_ns,
    )


def on_span_end(span, end_time_ns=None):
    if not MLFLOW_ENABLE_SPAN_REPLAY.get() or _capturing.get():
        return
    try:
        from mlflow.entities import SpanType

        if span.get_attribute(SpanAttributeKey.MODEL_REQUEST):
            return
        if span.span_type not in (SpanType.LLM, SpanType.CHAT_MODEL):
            return
        pending = _pending_requests.get()
        end = end_time_ns if end_time_ns is not None else time.time_ns()
        linked = []
        consumed = set()
        for capture in pending:
            if capture.ended_ns is None or not (
                span.start_time_ns <= capture.started_ns <= capture.ended_ns <= end
            ):
                continue
            if capture.span is not None:
                if (
                    span.trace_id != capture.span.trace_id
                    or span.parent_id != capture.span.parent_id
                ):
                    continue
            elif span.parent_id is None:
                # Deferred callbacks share the invocation's context and recorded time
                # interval. Framework input projections cannot establish this relation.
                token = _capturing.set(True)
                try:
                    _start_captured_span(capture, span)
                    _publish_capture(capture)
                finally:
                    _capturing.reset(token)
            else:
                continue
            linked.append(capture.span.span_id)
            consumed.add(id(capture))
        if linked:
            span.set_attribute(SpanAttributeKey.MODEL_REQUEST_SPAN_IDS, linked)
            _pending_requests.set(tuple(item for item in pending if id(item) not in consumed))
    except Exception:
        _logger.debug("Failed to associate a deferred model request", exc_info=True)
    finally:
        if span.parent_id is None:
            _pending_requests.set(
                tuple(
                    item
                    for item in _pending_requests.get()
                    if item.span is None or item.span.trace_id != span.trace_id
                )
            )


@contextlib.contextmanager
def _capture_request(method, url, body):
    capture = None
    token = None
    context = contextlib.nullcontext()
    try:
        if MLFLOW_ENABLE_SPAN_REPLAY.get() and not _capturing.get() and method.upper() == "POST":
            from mlflow.tracing.provider import is_tracing_enabled, with_active_span
            from mlflow.utils import autologging_utils
            from mlflow.utils.autologging_utils import AUTOLOGGING_INTEGRATIONS

            if not autologging_utils._AUTOLOGGING_GLOBALLY_DISABLED and is_tracing_enabled():
                path = urlsplit(str(url)).path
                protocol, field_name = _request_protocol(path)
                parent = _parent_span() if protocol else None
                enabled = parent is not None or any(
                    config.get("log_traces") and not config.get("disable")
                    for config in AUTOLOGGING_INTEGRATIONS.values()
                )
                if protocol and enabled and isinstance(body, (str, bytes, bytearray)):
                    encoded = body.encode("utf-8") if isinstance(body, str) else body
                    limit = MLFLOW_SPAN_REPLAY_MAX_TRACE_BYTES.get()
                    error = None
                    if len(encoded) > limit or limit <= 0:
                        text, payload = None, None
                        error = _CAPTURE_BYTE_LIMIT_ERROR
                    else:
                        text = bytes(encoded).decode("utf-8")
                        payload = json.loads(text)
                    if payload is None or isinstance(payload, dict) and field_name in payload:
                        pending = _pending_requests.get()
                        deferred_bytes = sum(
                            len(item.request_json.encode("utf-8"))
                            for item in pending
                            if item.span is None and item.request_json is not None
                        )
                        if text is not None and (
                            not _reserve_bytes(parent, len(encoded))
                            or parent is None
                            and deferred_bytes + len(encoded) > limit
                        ):
                            text = None
                            error = _CAPTURE_BYTE_LIMIT_ERROR
                        token = _capturing.set(True)
                        model = payload.get("model") if payload else None
                        if not model and "/models/" in path:
                            model = unquote(path.split("/models/", 1)[1].rsplit(":", 1)[0])
                        elif not model and "/model/" in path:
                            model = unquote(path.split("/model/", 1)[1].rsplit("/", 1)[0])
                        capture = _CapturedRequest(
                            protocol, text, model=model, capture_error=error, limit_bytes=limit
                        )
                        _pending_requests.set((*pending[-(_MAX_PENDING_REQUESTS - 1) :], capture))
                        if parent is not None and parent._is_recording():
                            _start_captured_span(capture, parent)
                            context = with_active_span(capture.span)
    except Exception:
        _logger.debug("Failed to capture a model request", exc_info=True)
    try:
        with context:
            try:
                yield capture
            except BaseException as error:
                if capture:
                    _finish_capture(capture, complete=False, error=error)
                raise
    finally:
        if token is not None:
            _capturing.reset(token)


def _publish_capture(capture):
    from mlflow.entities import SpanStatus, SpanStatusCode

    span = capture.span
    if span is None:
        return
    if capture.response is not None:
        span.set_outputs(capture.response)
    span.set_attribute("mlflow.model.response_buffered", capture.response_complete)
    if capture.error_event is not None:
        span.add_event(capture.error_event)
        span.set_status(SpanStatus(SpanStatusCode.ERROR, description=capture.error_description))
    elif capture.status >= 400:
        span.set_status(SpanStatus(SpanStatusCode.ERROR, description=f"HTTP {capture.status}"))
    span.end(end_time_ns=capture.ended_ns)


def _finish_capture(capture, complete=False, error=None):
    try:
        with _lock:
            if capture.finished:
                return
            capture.finished = True
            capture.ended_ns = time.time_ns()
        if error is not None and not isinstance(error, GeneratorExit):
            from mlflow.entities import SpanEvent

            # Keeping the exception itself would retain its traceback and response,
            # preventing weak response observers from ever being collected.
            capture.error_event = SpanEvent.from_exception(error)
            capture.error_description = str(error)
        capture.response_complete = complete and not capture.exceeded_response_limit
        if capture.chunks:
            text = capture.chunks.decode("utf-8", errors="replace")
            try:
                capture.response = json.loads(text)
            except ValueError:
                events = []
                for line in text.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        try:
                            events.append(json.loads(line[5:]))
                        except ValueError:
                            pass
                capture.response = events or text
            capture.chunks.clear()
        _publish_capture(capture)
        response = capture.response_reference() if capture.response_reference else None
        if response is not None:
            with _lock:
                _responses.pop(response, None)
        if capture.response_finalizer is not None:
            capture.response_finalizer.detach()
            capture.response_finalizer = None
    except Exception:
        _logger.debug("Failed to finish a model request capture", exc_info=True)


def _response_capture(response):
    try:
        with _lock:
            return _responses.get(response)
    except TypeError:
        return None


def _register_response(response, capture):
    if capture is None:
        return
    try:
        capture.status = getattr(response, "status_code", None) or getattr(response, "status", 0)
        with _lock:
            _responses[response] = capture
        capture.response_reference = weakref.ref(response)
        capture.response_finalizer = weakref.finalize(response, _finish_capture, capture)
        content = getattr(response, "_content", None)
        if content is None:
            content = getattr(response, "_body", None)
        if isinstance(content, (bytes, bytearray)):
            capture.observe(content)
            _finish_capture(capture, complete=True)
    except Exception:
        _logger.debug("Failed to observe a model response", exc_info=True)
        _finish_capture(capture)


def _wrap_method(cls, name, factory):
    original = getattr(cls, name, None)
    if original is None:
        return
    if getattr(original, "_mlflow_model_request_capture", False):
        return
    wrapped = functools.wraps(original)(factory(original))
    wrapped._mlflow_model_request_capture = True
    setattr(cls, name, wrapped)


def _patch_stream_reader(cls, name, asynchronous=False):
    def factory(original):
        def read(self, *args, **kwargs):
            capture = _response_capture(self)
            if capture is None or capture.finished:
                yield from original(self, *args, **kwargs)
                return
            owns_observation = capture.reading == 0
            iterator = iter(original(self, *args, **kwargs))
            complete = False
            try:
                while True:
                    capture.reading += 1
                    try:
                        chunk = next(iterator)
                    except StopIteration:
                        complete = True
                        break
                    finally:
                        capture.reading -= 1
                    if owns_observation:
                        capture.observe(chunk)
                    yield chunk
            except BaseException as error:
                if owns_observation:
                    _finish_capture(capture, error=error)
                raise
            finally:
                if owns_observation:
                    _finish_capture(capture, complete=complete)

        async def read_async(self, *args, **kwargs):
            capture = _response_capture(self)
            if capture is None or capture.finished:
                async for chunk in original(self, *args, **kwargs):
                    yield chunk
                return
            owns_observation = capture.reading == 0
            iterator = original(self, *args, **kwargs).__aiter__()
            complete = False
            try:
                while True:
                    capture.reading += 1
                    try:
                        chunk = await iterator.__anext__()
                    except StopAsyncIteration:
                        complete = True
                        break
                    finally:
                        capture.reading -= 1
                    if owns_observation:
                        capture.observe(chunk)
                    yield chunk
            except BaseException as error:
                if owns_observation:
                    _finish_capture(capture, error=error)
                raise
            finally:
                if owns_observation:
                    _finish_capture(capture, complete=complete)

        return read_async if asynchronous else read

    _wrap_method(cls, name, factory)


def _patch_close(cls, name, asynchronous=False):
    def factory(original):
        def close(self, *args, **kwargs):
            try:
                return original(self, *args, **kwargs)
            finally:
                capture = _response_capture(self)
                if capture is not None and not capture.reading:
                    _finish_capture(capture)

        async def close_async(self, *args, **kwargs):
            try:
                return await original(self, *args, **kwargs)
            finally:
                capture = _response_capture(self)
                if capture is not None and not capture.reading:
                    _finish_capture(capture)

        return close_async if asynchronous else close

    _wrap_method(cls, name, factory)


def _patch_httpx(module):
    def request_body(request):
        # An event hook may replace the byte stream without updating the content cache.
        stream = getattr(request, "stream", None)
        body = getattr(stream, "_stream", None)
        return body if isinstance(body, (bytes, bytearray)) else None

    def factory(original):
        def send(self, request, *args, **kwargs):
            with _capture_request(request.method, request.url, request_body(request)) as capture:
                response = original(self, request, *args, **kwargs)
                _register_response(response, capture)
                return response

        return send

    def async_factory(original):
        async def send(self, request, *args, **kwargs):
            with _capture_request(request.method, request.url, request_body(request)) as capture:
                response = await original(self, request, *args, **kwargs)
                _register_response(response, capture)
                return response

        return send

    # Authentication and request hooks run before this per-attempt boundary.
    _wrap_method(module.Client, "_send_single_request", factory)
    _wrap_method(module.AsyncClient, "_send_single_request", async_factory)
    _patch_stream_reader(module.Response, "iter_bytes")
    _patch_stream_reader(module.Response, "aiter_bytes", asynchronous=True)
    _patch_close(module.Response, "close")
    _patch_close(module.Response, "aclose", asynchronous=True)


def _patch_urllib3_pool(module):
    def factory(original):
        def make_request(self, connection, method, url, body=None, *args, **kwargs):
            with _capture_request(method, url, body) as capture:
                response = original(self, connection, method, url, body, *args, **kwargs)
                _register_response(response, capture)
                return response

        return make_request

    _wrap_method(module.HTTPConnectionPool, "_make_request", factory)


def _patch_urllib3_response(module):
    def factory(original, read_all_on_none):
        def read(self, amt=None, *args, **kwargs):
            capture = _response_capture(self)
            if capture is None or capture.finished:
                return original(self, amt, *args, **kwargs)
            owns_observation = capture.reading == 0
            capture.reading += 1
            try:
                data = original(self, amt, *args, **kwargs)
                if owns_observation:
                    capture.observe(data)
            except BaseException as error:
                if owns_observation:
                    _finish_capture(capture, error=error)
                raise
            finally:
                capture.reading -= 1
            if owns_observation and (
                read_all_on_none
                and amt is None
                or not data
                or getattr(self, "length_remaining", None) == 0
            ):
                _finish_capture(capture, complete=True)
            return data

        return read

    _wrap_method(module.HTTPResponse, "read", lambda original: factory(original, True))
    _wrap_method(module.HTTPResponse, "read1", lambda original: factory(original, False))
    _patch_stream_reader(module.HTTPResponse, "read_chunked")
    _patch_close(module.HTTPResponse, "close")
