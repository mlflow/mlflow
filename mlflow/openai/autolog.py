import functools
import inspect
import json
import logging
import weakref
from typing import Any, AsyncIterator, Callable, Iterator

import mlflow
from mlflow.entities import SpanType
from mlflow.entities.span import LiveSpan
from mlflow.entities.span_event import SpanEvent
from mlflow.entities.span_status import SpanStatusCode
from mlflow.openai.constant import FLAVOR_NAME
from mlflow.openai.utils.chat_schema import _parse_chat_completion_usage, set_span_chat_attributes
from mlflow.telemetry.events import AutologgingEvent
from mlflow.telemetry.track import _record_event
from mlflow.tracing.constant import (
    STREAM_CHUNK_EVENT_NAME_FORMAT,
    STREAM_CHUNK_EVENT_VALUE_KEY,
    SpanAttributeKey,
    TraceMetadataKey,
)
from mlflow.tracing.distributed import _get_tracing_headers_from_span
from mlflow.tracing.fluent import start_span_no_context
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import TraceJSONEncoder
from mlflow.utils.autologging_utils import autologging_integration
from mlflow.utils.autologging_utils.config import AutoLoggingConfig
from mlflow.utils.autologging_utils.safety import safe_patch

_logger = logging.getLogger(__name__)


def autolog(
    disable=False,
    exclusive=False,
    disable_for_unsupported_versions=False,
    silent=False,
    log_traces=True,
    disable_openai_agent_tracer=True,
):
    """
    Enables (or disables) and configures autologging from OpenAI to MLflow.

    Args:
        disable: If ``True``, disables the OpenAI autologging integration. If ``False``,
            enables the OpenAI autologging integration.
        exclusive: If ``True``, autologged content is not logged to user-created fluent runs.
            If ``False``, autologged content is logged to the active fluent run,
            which may be user-created.
        disable_for_unsupported_versions: If ``True``, disable autologging for versions of
            OpenAI that have not been tested against this version of the MLflow
            client or are incompatible.
        silent: If ``True``, suppress all event logs and warnings from MLflow during OpenAI
            autologging. If ``False``, show all events and warnings during OpenAI
            autologging.
        log_traces: If ``True``, traces are logged for OpenAI models. If ``False``, no traces are
            collected during inference. Default to ``True``.
        disable_openai_agent_tracer: If ``True``, disable the OpenAI Agent SDK tracer. If ``False``,
            enable the OpenAI Agent SDK tracer. Default to ``True``.
    """
    # This needs to be called before doing any safe-patching (otherwise safe-patch will be no-op).
    # TODO: since this implementation is inconsistent, explore a universal way to solve the issue.
    _autolog(
        disable=disable,
        exclusive=exclusive,
        disable_for_unsupported_versions=disable_for_unsupported_versions,
        silent=silent,
        log_traces=log_traces,
    )

    # Tracing OpenAI Agent SDK. This has to be done outside the function annotated with
    # `@autologging_integration` because the function is not executed when `disable=True`.
    try:
        from agents.run import AgentRunner

        from mlflow.openai._agent_tracer import _patched_agent_run, _patched_agent_run_streamed

        # NB: The OpenAI's built-in tracer does not capture inputs/outputs of the
        # root span, which is not inconvenient. Therefore, we add a patch for the
        # runner.run() method instead.
        safe_patch(FLAVOR_NAME, AgentRunner, "run", _patched_agent_run)
        safe_patch(FLAVOR_NAME, AgentRunner, "run_streamed", _patched_agent_run_streamed)

        from mlflow.openai._agent_tracer import (
            add_mlflow_trace_processor,
            clear_trace_processors,
            remove_mlflow_trace_processor,
        )

        if disable or not log_traces:
            remove_mlflow_trace_processor()
        else:
            if disable_openai_agent_tracer:
                clear_trace_processors()
            add_mlflow_trace_processor()
    except ImportError:
        pass

    _record_event(
        AutologgingEvent, {"flavor": FLAVOR_NAME, "log_traces": log_traces, "disable": disable}
    )


# This is required by mlflow.autolog()
autolog.integration_name = FLAVOR_NAME


# NB: The @autologging_integration annotation must be applied here, and the callback injection
# needs to happen outside the annotated function. This is because the annotated function is NOT
# executed when disable=True is passed. This prevents us from removing our callback and patching
# when autologging is turned off.
@autologging_integration(FLAVOR_NAME)
def _autolog(
    disable=False,
    exclusive=False,
    disable_for_unsupported_versions=False,
    silent=False,
    log_traces=True,
):
    from openai.resources.chat.completions import AsyncCompletions as AsyncChatCompletions
    from openai.resources.chat.completions import Completions as ChatCompletions
    from openai.resources.completions import AsyncCompletions, Completions
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings

    for task in (ChatCompletions, Completions, Embeddings):
        safe_patch(FLAVOR_NAME, task, "create", patched_call)

    if hasattr(ChatCompletions, "parse"):
        # In openai>=1.92.0, `ChatCompletions` has a `parse` method:
        # https://github.com/openai/openai-python/commit/0e358ed66b317038705fb38958a449d284f3cb88
        safe_patch(FLAVOR_NAME, ChatCompletions, "parse", patched_call)

    for task in (AsyncChatCompletions, AsyncCompletions, AsyncEmbeddings):
        safe_patch(FLAVOR_NAME, task, "create", async_patched_call)

    try:
        from openai.resources.images import AsyncImages, Images

        safe_patch(FLAVOR_NAME, Images, "generate", patched_call)
        safe_patch(FLAVOR_NAME, AsyncImages, "generate", async_patched_call)
    except ImportError:
        pass

    if hasattr(AsyncChatCompletions, "parse"):
        # In openai>=1.92.0, `AsyncChatCompletions` has a `parse` method:
        # https://github.com/openai/openai-python/commit/0e358ed66b317038705fb38958a449d284f3cb88
        safe_patch(FLAVOR_NAME, AsyncChatCompletions, "parse", async_patched_call)

    try:
        from openai.resources.beta.chat.completions import AsyncCompletions, Completions
    except ImportError:
        pass
    else:
        safe_patch(FLAVOR_NAME, Completions, "parse", patched_call)
        safe_patch(FLAVOR_NAME, AsyncCompletions, "parse", async_patched_call)

    try:
        from openai.resources.responses import AsyncResponses, Responses
    except ImportError:
        pass
    else:
        safe_patch(FLAVOR_NAME, Responses, "create", patched_call)
        safe_patch(FLAVOR_NAME, AsyncResponses, "create", async_patched_call)
        safe_patch(FLAVOR_NAME, AsyncResponses, "parse", async_patched_call)
        safe_patch(FLAVOR_NAME, Responses, "parse", patched_call)

    try:
        from openai.resources.decisions import AsyncDecisions, Decisions
    except ImportError:
        pass
    else:
        safe_patch(FLAVOR_NAME, Decisions, "create", patched_call)
        safe_patch(FLAVOR_NAME, AsyncDecisions, "create", async_patched_call)


def _is_decisions_api(task: type) -> bool:
    try:
        from openai.resources.decisions import AsyncDecisions, Decisions
    except ImportError:
        return False
    return issubclass(task, (Decisions, AsyncDecisions))


def _get_span_type(task: type) -> str:
    from openai.resources.chat.completions import AsyncCompletions as AsyncChatCompletions
    from openai.resources.chat.completions import Completions as ChatCompletions
    from openai.resources.completions import AsyncCompletions, Completions
    from openai.resources.embeddings import AsyncEmbeddings, Embeddings

    span_type_mapping = {
        ChatCompletions: SpanType.CHAT_MODEL,
        AsyncChatCompletions: SpanType.CHAT_MODEL,
        Completions: SpanType.LLM,
        AsyncCompletions: SpanType.LLM,
        Embeddings: SpanType.EMBEDDING,
        AsyncEmbeddings: SpanType.EMBEDDING,
    }

    try:
        from openai.resources.images import AsyncImages, Images

        span_type_mapping[Images] = SpanType.TOOL
        span_type_mapping[AsyncImages] = SpanType.TOOL
    except ImportError:
        pass

    try:
        # Only available in openai>=1.40.0
        from openai.resources.beta.chat.completions import (
            AsyncCompletions as BetaAsyncChatCompletions,
        )
        from openai.resources.beta.chat.completions import Completions as BetaChatCompletions

        span_type_mapping[BetaChatCompletions] = SpanType.CHAT_MODEL
        span_type_mapping[BetaAsyncChatCompletions] = SpanType.CHAT_MODEL
    except ImportError:
        _logger.debug(
            "Failed to import `BetaChatCompletions` or `BetaAsyncChatCompletions`", exc_info=True
        )

    try:
        # Responses API only available in openai>=1.66.0
        from openai.resources.responses import AsyncResponses, Responses

        span_type_mapping[Responses] = SpanType.CHAT_MODEL
        span_type_mapping[AsyncResponses] = SpanType.CHAT_MODEL
    except ImportError:
        pass

    if _is_decisions_api(task):
        return SpanType.LLM

    # Walk the MRO so subclasses (e.g. third-party wrappers like
    # `DatabricksOpenAI`'s `ChatCompletions`) resolve to the right type.
    for base_cls, span_type in span_type_mapping.items():
        if issubclass(task, base_cls):
            return span_type
    return SpanType.UNKNOWN


def _try_parse_raw_response(response: Any) -> Any:
    """
    As documented at https://github.com/openai/openai-python/tree/52357cff50bee57ef442e94d78a0de38b4173fc2?tab=readme-ov-file#accessing-raw-response-data-eg-headers,
    a `LegacyAPIResponse` (https://github.com/openai/openai-python/blob/52357cff50bee57ef442e94d78a0de38b4173fc2/src/openai/_legacy_response.py#L45)
    object is returned when the `create` method is invoked with `with_raw_response`.
    """
    try:
        from openai._legacy_response import LegacyAPIResponse
    except ImportError:
        _logger.debug("Failed to import `LegacyAPIResponse` from `openai._legacy_response`")
        return response
    if isinstance(response, LegacyAPIResponse):
        try:
            # `parse` returns either a `pydantic.BaseModel` or a `openai.Stream` object
            # depending on whether the request has a `stream` parameter set to `True`.
            return response.parse()
        except Exception as e:
            _logger.debug(f"Failed to parse {response} (type: {response.__class__}): {e}")

    return response


def _is_responses_api(original: Any) -> bool:
    match getattr(original, "__qualname__", "").split("."):
        case [class_name, _]:
            return class_name in {"Responses", "AsyncResponses"}
        case _:
            return False


def patched_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.openai.FLAVOR_NAME)
    active_run = mlflow.active_run()
    run_id = active_run.info.run_id if active_run else None

    if config.log_traces:
        span = _start_span(self, kwargs, run_id)
        _inject_tracing_headers(kwargs, span)

    # Execute the original function
    try:
        raw_result = original(self, *args, **kwargs)
    except Exception as e:
        if config.log_traces:
            _end_span_on_exception(span, e)
        raise

    if config.log_traces:
        _end_span_on_success(span, kwargs, raw_result, is_responses_api=_is_responses_api(original))

    return raw_result


async def async_patched_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.openai.FLAVOR_NAME)
    active_run = mlflow.active_run()
    run_id = active_run.info.run_id if active_run else None

    if config.log_traces:
        span = _start_span(self, kwargs, run_id)
        _inject_tracing_headers(kwargs, span)

    # Execute the original function
    try:
        raw_result = await original(self, *args, **kwargs)
    except Exception as e:
        if config.log_traces:
            _end_span_on_exception(span, e)
        raise

    if config.log_traces:
        _end_span_on_success(span, kwargs, raw_result, is_responses_api=_is_responses_api(original))

    return raw_result


def _start_span(
    instance: Any,
    inputs: dict[str, Any],
    run_id: str,
):
    span_type = _get_span_type(instance.__class__)
    # Record input parameters to attributes
    attributes = {k: v for k, v in inputs.items() if k not in ("messages", "input")}
    if _is_decisions_api(instance.__class__):
        attributes[SpanAttributeKey.MESSAGE_FORMAT] = "openai_decisions"
    elif span_type in (SpanType.CHAT_MODEL, SpanType.LLM):
        attributes[SpanAttributeKey.MESSAGE_FORMAT] = "openai"

    # If there is an active span, create a child span under it, otherwise create a new trace
    span = start_span_no_context(
        name=instance.__class__.__name__,
        span_type=span_type,
        inputs=inputs,
        attributes=attributes,
    )

    # Associate run ID to the trace manually, because if a new run is created by
    # autologging, it is not set as the active run thus not automatically
    # associated with the trace.
    if run_id is not None:
        tm = InMemoryTraceManager().get_instance()
        tm.set_trace_metadata(span.trace_id, TraceMetadataKey.SOURCE_RUN, run_id)

    return span


def _weak_method(method: Callable[..., Any]) -> Callable[[], Callable[..., Any] | None]:
    # `WeakMethod` rejects plain functions, which `method` is if another library has patched it.
    return weakref.WeakMethod(method) if inspect.ismethod(method) else lambda: method


def _end_span_on_success(
    span: LiveSpan,
    inputs: dict[str, Any],
    raw_result: Any,
    is_responses_api: bool,
):
    from openai import APIResponse, AsyncAPIResponse, AsyncStream, Stream

    result = _try_parse_raw_response(raw_result)

    if isinstance(result, (APIResponse, AsyncAPIResponse)):
        _end_span_on_api_response_parse(span, inputs, result, is_responses_api)
        return

    if isinstance(result, (Stream, AsyncStream)):
        output = []
        finished = False

        def _finish_stream(error=None):
            nonlocal finished
            if finished:
                return
            finished = True
            if error is not None:
                _end_span_on_exception(span, error)
            else:
                chunk = output[-1] if output else None
                _process_last_chunk(span, chunk, inputs, output, is_responses_api)

        original_close = result.close

    if isinstance(result, Stream):
        # If the output is a stream, we add a hook to store the intermediate chunks
        # and then log the outputs as a single artifact when the stream ends
        def _stream_output_logging_hook(stream: Iterator) -> Iterator:
            try:
                for i, chunk in enumerate(stream):
                    _add_span_event(span, i, chunk)
                    output.append(chunk)
                    yield chunk
            except Exception as e:
                # The SDK raises mid-stream (e.g. an error event from the server). End the
                # span with an error status, otherwise the trace is never exported.
                _finish_stream(e)
                raise
            finally:
                # Release the SDK's iterator, which closes the response, before ending the span.
                # A synchronous trace export can keep this frame, and so the iterator, alive.
                del stream
                _finish_stream()

        # The hooks below are stored on the stream and its response, so they must not own either
        # object. Otherwise, a stream that is dropped without being closed keeps its connection
        # open until the cyclic garbage collector runs. `functools.wraps` is not used because it
        # stores the original bound method in `__wrapped__`.
        response = result.response
        close_ref = _weak_method(original_close)

        def _close():
            # A caller can hold `stream.close` longer than the stream. `Stream.close()` closes the
            # response, so do the same if the stream is gone.
            close = close_ref() or response.close
            try:
                close_result = close()
            except BaseException as e:
                _finish_stream(e)
                raise
            _finish_stream()
            return close_result

        # `ChatCompletionStream.close()` (the `chat.completions.stream()` helper) closes the
        # underlying HTTP response directly instead of calling `Stream.close()`. The SDK also
        # closes the response while iterating (e.g. before re-raising a mid-stream error), so
        # only finish here when the close comes from outside the iteration.
        response_close_ref = _weak_method(response.close)
        byte_stream = response.stream
        logging_iterator = _stream_output_logging_hook(result._iterator)
        logging_iterator_ref = weakref.ref(logging_iterator)

        def _is_iterating():
            iterator = logging_iterator_ref()
            return iterator is not None and iterator.gi_running

        def _response_close():
            # The original method is gone if the caller kept only `response.close`, or if the cyclic
            # garbage collector frees the stream, because it clears weak references before it
            # finalizes the SDK's iterator. Close the byte stream to release the connection.
            response_close = response_close_ref() or byte_stream.close
            try:
                close_result = response_close()
            except BaseException as e:
                if not _is_iterating():
                    _finish_stream(e)
                raise
            if not _is_iterating():
                _finish_stream()
            return close_result

        result._iterator = logging_iterator
        result.close = _close
        response.close = _response_close
    elif isinstance(result, AsyncStream):
        closing = False

        async def _stream_output_logging_hook(stream: AsyncIterator) -> AsyncIterator:
            try:
                async for chunk in stream:
                    _add_span_event(span, len(output), chunk)
                    output.append(chunk)
                    yield chunk
            except GeneratorExit:
                raise
            except BaseException as e:
                _finish_stream(e)
                raise
            finally:
                # `AsyncStream.close()` closes this iterator before re-raising a close error.
                # Let `_close` finish the span so that the error is recorded.
                if not closing:
                    _finish_stream()

        @functools.wraps(original_close)
        async def _close():
            nonlocal closing
            closing = True
            try:
                close_result = await original_close()
            except BaseException as e:
                _finish_stream(e)
                raise
            _finish_stream()
            return close_result

        # `AsyncChatCompletionStream.close()` (the `chat.completions.stream()` helper) closes
        # the underlying HTTP response directly instead of calling `AsyncStream.close()`. See
        # the sync branch above for why the close is ignored while iterating.
        original_response_aclose = result.response.aclose
        logging_iterator = _stream_output_logging_hook(result._iterator)

        @functools.wraps(original_response_aclose)
        async def _response_aclose():
            try:
                close_result = await original_response_aclose()
            except BaseException as e:
                if not logging_iterator.ag_running:
                    _finish_stream(e)
                raise
            if not logging_iterator.ag_running:
                _finish_stream()
            return close_result

        result._iterator = logging_iterator
        result.close = _close
        result.response.aclose = _response_aclose
    else:
        try:
            set_span_chat_attributes(span, inputs, result)
        except Exception as e:
            _logger.warning(f"Failed to set chat attributes on span: {e}", exc_info=True)

        # End the span even if setting the attributes failed, otherwise the trace is never exported
        try:
            span.end(outputs=result)
        except Exception as e:
            _logger.warning(f"Encountered unexpected error when ending trace: {e}", exc_info=True)


def _end_span_on_api_response_parse(
    span: LiveSpan,
    inputs: dict[str, Any],
    response: Any,
    is_responses_api: bool,
) -> None:
    """
    `with_streaming_response` (used by the OpenAI Agents SDK for streamed calls) returns an
    `APIResponse` / `AsyncAPIResponse` whose body has not been read yet. Reading it here would
    consume the stream, so defer ending the span until the caller parses the response, and fall
    back to ending it without outputs if the caller closes the response without parsing it.
    """
    from openai import AsyncAPIResponse

    finished = False

    def _finish(outputs=None, error=None):
        nonlocal finished
        if finished:
            return
        finished = True
        if error is not None:
            _end_span_on_exception(span, error)
        else:
            _end_span_on_success(span, inputs, outputs, is_responses_api)

    original_parse = response.parse
    original_close = response.close

    if isinstance(response, AsyncAPIResponse):

        @functools.wraps(original_parse)
        async def _parse(*args, **kwargs):
            try:
                parsed = await original_parse(*args, **kwargs)
            except BaseException as e:
                _finish(error=e)
                raise
            _finish(parsed)
            return parsed

        @functools.wraps(original_close)
        async def _close():
            try:
                close_result = await original_close()
            except BaseException as e:
                _finish(error=e)
                raise
            _finish()
            return close_result

    else:

        @functools.wraps(original_parse)
        def _parse(*args, **kwargs):
            try:
                parsed = original_parse(*args, **kwargs)
            except BaseException as e:
                _finish(error=e)
                raise
            _finish(parsed)
            return parsed

        @functools.wraps(original_close)
        def _close():
            try:
                close_result = original_close()
            except BaseException as e:
                _finish(error=e)
                raise
            _finish()
            return close_result

    response.parse = _parse
    response.close = _close


def _process_last_chunk(
    span: LiveSpan,
    chunk: Any,
    inputs: dict[str, Any],
    output: list[Any],
    is_responses_api: bool,
) -> None:
    try:
        if _is_responses_final_event(chunk):
            output = chunk.response
        elif not output:
            output = None
        elif is_responses_api:
            output = _reconstruct_response_from_stream(output)
        elif completion_chunks := _filter_completion_stream_chunks(output):
            try:
                # Reconstruct a completion object from streaming chunks
                output = _reconstruct_completion_from_stream(completion_chunks)
            finally:
                # Set usage information on span if available, even if the reconstruction failed
                if usage := _get_completion_stream_usage(completion_chunks):
                    span.set_attribute(
                        SpanAttributeKey.CHAT_USAGE, _parse_chat_completion_usage(usage)
                    )
    except Exception as e:
        _logger.warning(
            f"Encountered unexpected error when autologging processes the chunks in response: {e}"
        )

    # End the span even if the reconstruction failed, otherwise the trace is never exported. In
    # that case, `output` is still the list of raw chunks.
    _end_span_on_success(span, inputs, output, is_responses_api)


def _filter_completion_stream_chunks(chunks: list[Any]) -> list[Any]:
    return [
        chunk
        for chunk in chunks
        if getattr(chunk, "object", None) in {"text_completion", "chat.completion.chunk"}
    ]


def _get_completion_stream_usage(chunks: list[Any]) -> Any:
    for chunk in reversed(chunks):
        if usage := getattr(chunk, "usage", None):
            return usage
    return None


def _reconstruct_completion_from_stream(chunks: list[Any]) -> Any:
    """
    Reconstruct a completion object from streaming chunks.

    This preserves the structure and metadata that would be present in a non-streaming
    completion response, including ID, model, timestamps, usage, etc.
    """
    chunks = _filter_completion_stream_chunks(chunks)
    if not chunks:
        return None

    if chunks[0].object == "text_completion":
        # Handling for the deprecated Completions API. Keep the legacy behavior for now.
        def _extract_content(chunk: Any) -> str:
            if not chunk.choices:
                return ""
            return chunk.choices[0].text or ""

        return "".join(map(_extract_content, chunks))

    from openai.types.chat import ChatCompletion
    from openai.types.chat.chat_completion import Choice
    from openai.types.chat.chat_completion_message import ChatCompletionMessage

    # Build the base message
    def _extract_content(chunk: Any) -> str:
        if not chunk.choices:
            return ""
        content = chunk.choices[0].delta.content
        if content is None:
            return ""
        # Handle Databricks streaming format where content can be a list of content items
        # See https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/api-reference#content-item
        if isinstance(content, list):
            # Extract text from text items only.
            text_parts = [
                item["text"]
                for item in content
                if isinstance(item, dict) and item.get("type") == "text" and "text" in item
            ]
            return "".join(text_parts)
        return content

    indexed_tool_calls: list[tuple[int, dict[str, Any]]] = []
    # The tool call that is currently being streamed for each `index`
    current_tool_calls: dict[int | None, dict[str, Any]] = {}
    finish_reason = "stop"
    for chunk in chunks:
        if not chunk.choices:
            continue
        chunk_choice = chunk.choices[0]
        if chunk_choice.finish_reason:
            finish_reason = chunk_choice.finish_reason
        for tool_call_delta in getattr(chunk_choice.delta, "tool_calls", None) or []:
            tool_call = current_tool_calls.get(tool_call_delta.index)
            if tool_call is None or _starts_new_tool_call(tool_call_delta, tool_call["id"]):
                tool_call = {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                }
                indexed_tool_calls.append((tool_call_delta.index or 0, tool_call))
                current_tool_calls[tool_call_delta.index] = tool_call
            if tool_call_delta.id:
                tool_call["id"] = tool_call_delta.id
            if function := tool_call_delta.function:
                tool_call["function"]["name"] += function.name or ""
                tool_call["function"]["arguments"] += function.arguments or ""

    # The sort is stable, so tool calls with a missing or repeated `index` stay in arrival order
    indexed_tool_calls.sort(key=lambda indexed: indexed[0])
    tool_calls = [tool_call for _, tool_call in indexed_tool_calls]

    content = "".join(map(_extract_content, chunks))
    message = ChatCompletionMessage(
        role="assistant",
        content=None if tool_calls and not content else content,
        tool_calls=tool_calls or None,
    )

    last_chunk = chunks[-1]

    # Use `construct` to skip validation, as the SDK does for the chunks, because OpenAI-compatible
    # providers can omit required fields (e.g. `id` is null) or return values that OpenAI doesn't
    # define (e.g. `finish_reason` is "error").
    choice = Choice.construct(index=0, message=message, finish_reason=finish_reason)

    # Build the completion dict
    return ChatCompletion.construct(
        id=last_chunk.id,
        choices=[choice],
        created=last_chunk.created,
        model=last_chunk.model,
        object="chat.completion",
        system_fingerprint=last_chunk.system_fingerprint,
        usage=last_chunk.usage,
    )


def _starts_new_tool_call(tool_call_delta: Any, current_id: str) -> bool:
    """
    Check whether a delta starts a new tool call instead of continuing the current one with the
    same `index`. OpenAI gives each tool call its own `index`, but some OpenAI-compatible providers
    (e.g. Gemini) stream whole tool calls without `index`, or with the same `index` for all of them.
    """
    function = tool_call_delta.function
    # A delta without a name only has more arguments, even if the provider gives it a new `id`
    if not (function and function.name):
        return False
    if tool_call_delta.id and current_id:
        return tool_call_delta.id != current_id
    return tool_call_delta.index is None


def _reconstruct_response_from_stream(chunks: list[Any]) -> Any:
    from openai.types.responses import ResponseOutputItemDoneEvent

    from mlflow.types.responses_helpers import OutputItem, Response

    # Use `model_construct` to skip validation, because `OutputItem` rejects the item types that
    # `ResponsesAgent` does not support (e.g. `image_generation_call` and `mcp_call`)
    output = [
        OutputItem.model_construct(**chunk.item.to_dict())
        for chunk in chunks
        if isinstance(chunk, ResponseOutputItemDoneEvent)
    ]

    return Response.model_construct(output=output)


def _is_responses_final_event(chunk: Any) -> bool:
    try:
        from openai.types.responses import (
            ResponseCompletedEvent,
            ResponseFailedEvent,
            ResponseIncompleteEvent,
        )

        return isinstance(
            chunk, (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent)
        )
    except ImportError:
        return False


def _is_response_output_item_done_event(chunk: Any) -> bool:
    try:
        from openai.types.responses import ResponseOutputItemDoneEvent

        return isinstance(chunk, ResponseOutputItemDoneEvent)
    except ImportError:
        return False


def _inject_tracing_headers(kwargs: dict[str, Any], span: LiveSpan):
    try:
        if tracing_headers := _get_tracing_headers_from_span(span):
            existing = kwargs.get("extra_headers") or {}
            kwargs["extra_headers"] = tracing_headers | existing
    except Exception:
        _logger.debug("Failed to inject tracing headers", exc_info=True)


def _end_span_on_exception(span: LiveSpan, e: Exception):
    try:
        span.add_event(SpanEvent.from_exception(e))
        span.end(status=SpanStatusCode.ERROR)
    except Exception as inner_e:
        _logger.warning(f"Encountered unexpected error when ending trace: {inner_e}")


def _add_span_event(span: LiveSpan, index: int, chunk: Any):
    span.add_event(
        SpanEvent(
            name=STREAM_CHUNK_EVENT_NAME_FORMAT.format(index=index),
            # OpenTelemetry SpanEvent only support str-str key-value pairs for attributes
            attributes={STREAM_CHUNK_EVENT_VALUE_KEY: json.dumps(chunk, cls=TraceJSONEncoder)},
        )
    )
