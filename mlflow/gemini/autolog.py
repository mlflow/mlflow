import copy
import functools
import inspect
import logging
import re
from typing import Any

import mlflow
import mlflow.gemini
from mlflow.entities import SpanEvent, SpanStatus, SpanStatusCode, SpanType
from mlflow.entities.span import LiveSpan
from mlflow.gemini.chat import (
    convert_gemini_func_to_mlflow_chat_tool,
)
from mlflow.gemini.interactions import (
    construct_streaming_interaction,
    convert_interaction_tools,
    flatten_interaction_inputs,
    parse_interaction_usage,
)
from mlflow.gemini.stream import (
    AsyncStreamWrapper,
    SyncStreamWrapper,
    construct_streaming_response,
)
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
from mlflow.tracing.distributed import _get_tracing_headers_from_span
from mlflow.tracing.provider import detach_span_from_context, set_span_in_context
from mlflow.tracing.utils import (
    construct_full_inputs,
    set_span_chat_tools,
    set_span_model_attribute,
)
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)


# The Google SDKs are imported lazily. Importing them at module load would fire the
# `mlflow.autolog()` post-import hook for `google.genai` while `mlflow.gemini` is still
# partially initialized, causing a circular import.
@functools.cache
def _get_generativeai():
    try:
        # This is for supporting the previous Google GenAI SDK
        # https://github.com/google-gemini/generative-ai-python
        from google import generativeai

        return generativeai
    except ImportError:
        return None


@functools.cache
def _get_genai():
    try:
        from google import genai

        return genai
    except ImportError:
        return None


def patched_class_call(original, self, *args, **kwargs):
    """
    This method is used for patching class methods of gemini SDKs.
    This patch creates a span and set input and output of the original method to the span.
    """
    with _create_tracing_session(original, self, args, kwargs) as manager:
        if manager.span:
            manager.inject_tracing_headers(kwargs)
        output = original(self, *args, **kwargs)
        if manager.span and hasattr(output, "__next__"):
            return manager.wrap_stream(output, is_async=False)
        manager.output = output
        return output


async def async_patched_class_call(original, self, *args, **kwargs):
    """
    This method is used for patching async class methods of gemini SDKs.
    This patch creates a span and set input and output of the original method to the span.
    """
    async with _create_tracing_session(original, self, args, kwargs) as manager:
        if manager.span:
            manager.inject_tracing_headers(kwargs)
        output = await original(self, *args, **kwargs)
        if manager.span and hasattr(output, "__aiter__"):
            return manager.wrap_stream(output, is_async=True)
        manager.output = output
        return output


class TracingSession:
    """Context manager for handling MLflow spans in both sync and async contexts."""

    def __init__(self, original, instance, args, kwargs):
        self.original = original
        self.instance = instance
        self.inputs = construct_full_inputs(original, instance, *args, **kwargs)

        # These attributes are set outside the constructor.
        self.span = None
        self.token = None
        self.output = None
        self.defer_end = False

    def __enter__(self):
        return self._enter_impl()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._exit_impl(exc_type, exc_val, exc_tb)

    async def __aenter__(self):
        return self._enter_impl()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._exit_impl(exc_type, exc_val, exc_tb)

    def _enter_impl(self):
        config = AutoLoggingConfig.init(flavor_name=mlflow.gemini.FLAVOR_NAME)
        if not config.log_traces:
            return self

        self.span = mlflow.start_span_no_context(
            name=self._get_span_name(),
            span_type=_get_span_type(self.original.__name__),
            inputs=self.inputs,
            attributes={SpanAttributeKey.MESSAGE_FORMAT: "gemini"},
        )
        self._log_tool_definition()

        # Attach the span to the current context. This is necessary because single Gemini
        # SDK call might create multiple child spans.
        self.token = set_span_in_context(self.span)
        return self

    def inject_tracing_headers(self, kwargs: dict[str, Any]) -> None:
        if _is_genai_model_or_chat(self.instance) and _should_inject_headers(self.original):
            _inject_tracing_headers_genai(kwargs, self.span)

    def _get_span_name(self) -> str:
        return f"{self.instance.__class__.__name__}.{self.original.__name__}"

    def _log_tool_definition(self) -> None:
        generativeai = _get_generativeai()
        if generativeai and isinstance(self.instance, generativeai.GenerativeModel):
            _log_generativeai_tool_definition(self.instance, self.span)

        if _is_genai_model_or_chat(self.instance):
            _log_genai_tool_definition(self.instance, self.inputs, self.span)

    def _get_provider_and_region(self) -> tuple[str, str | None]:
        api_client = getattr(self.instance, "_api_client", None)
        if api_client is None and (modules := getattr(self.instance, "_modules", None)):
            api_client = getattr(modules, "_api_client", None)
        if api_client is not None and api_client.vertexai:
            return "vertex_ai", api_client.location
        return "gemini", None

    def _construct_streaming_response(self, chunks: list[Any]) -> Any:
        return construct_streaming_response(chunks)

    def _parse_usage(self) -> dict[str, int] | None:
        return _parse_usage(self.output)

    def _exit_impl(self, exc_type, exc_val, exc_tb) -> None:
        if not self.span:
            return

        # Detach span from the context at first. This must not be interrupted by any exception,
        # otherwise the span context will leak and pollute other traces created next.
        detach_span_from_context(self.token)

        if not self.defer_end:
            self._end_span(exc_val)

    def wrap_stream(self, stream, is_async: bool):
        self.defer_end = True
        wrapper_cls = AsyncStreamWrapper if is_async else SyncStreamWrapper
        return wrapper_cls(stream, self.span, self._on_stream_end)

    def _on_stream_end(self, chunks, error):
        try:
            self.output = self._construct_streaming_response(chunks)
        except Exception as e:
            _logger.warning(
                f"Failed to reconstruct Gemini streaming response for span {self.span.name}: {e}",
                exc_info=True,
            )
            self.output = chunks
        self._end_span(error)

    def _end_span(self, exc: BaseException | None):
        if exc:
            # Not `record_exception`, which rejects `BaseException`s such as the
            # `asyncio.CancelledError` that ends a stream when the caller's task is cancelled.
            self.span.add_event(SpanEvent.from_exception(exc))
            self.span.set_status(
                SpanStatus(SpanStatusCode.ERROR, description=f"{type(exc).__name__}: {exc}")
            )

        try:
            # Chat instances store model in _model attribute
            if model := (self.inputs.get("model") or getattr(self.instance, "_model", None)):
                self.span.set_attribute(SpanAttributeKey.MODEL, model)
                provider, region = self._get_provider_and_region()
                self.span.set_attribute(SpanAttributeKey.MODEL_PROVIDER, provider)
                if region:
                    self.span.set_attribute(SpanAttributeKey.MODEL_REGION, region)
        except Exception as e:
            _logger.debug(f"Failed to extract model for span {self.span.name}: {e}", exc_info=True)

        try:
            if usage := self._parse_usage():
                self.span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage)
        except Exception as e:
            _logger.warning(
                f"Failed to extract token usage for span {self.span.name}: {e}", exc_info=True
            )

        # need to convert the response of generate_content for better visualization
        outputs = self.output.to_dict() if hasattr(self.output, "to_dict") else self.output
        self.span.end(outputs=outputs)


class InteractionsTracingSession(TracingSession):
    """
    Tracing session for `Interactions.create`, whose request and response schemas differ from those
    of the `generate_content` family.
    """

    def __init__(self, original, instance, args, kwargs):
        super().__init__(original, instance, args, kwargs)
        self.inputs = flatten_interaction_inputs(self.inputs)

    def inject_tracing_headers(self, kwargs: dict[str, Any]) -> None:
        try:
            if tracing_headers := _get_tracing_headers_from_span(self.span):
                existing = kwargs.get("extra_headers") or {}
                kwargs["extra_headers"] = tracing_headers | dict(existing)
        except Exception:
            _logger.debug("Failed to inject tracing headers for Gemini", exc_info=True)

    def _get_span_name(self) -> str:
        # The class name carries an SDK-internal codename, e.g. `AsyncGeminiNextGenInteractions`
        return super()._get_span_name().replace("GeminiNextGen", "")

    def _log_tool_definition(self) -> None:
        try:
            if tools := convert_interaction_tools(self.inputs.get("tools") or []):
                set_span_chat_tools(self.span, tools)
        except Exception as e:
            _logger.warning(f"Failed to set tool definitions for {self.span}. Error: {e}")

    def _get_provider_and_region(self) -> tuple[str, str | None]:
        if hasattr(self.instance, "_api_client"):
            return super()._get_provider_and_region()
        # Older SDK versions don't keep the API client. Only Vertex AI requests have a location in
        # the API version, e.g. `v1beta1/projects/my-project/locations/us-central1`.
        api_version = self.instance.sdk_configuration.globals.api_version or ""
        if match := re.search(r"/locations/([^/]+)$", api_version):
            return "vertex_ai", match.group(1)
        return "gemini", None

    def _construct_streaming_response(self, chunks: list[Any]) -> dict[str, Any] | None:
        return construct_streaming_interaction(chunks)

    def _parse_usage(self) -> dict[str, int] | None:
        return parse_interaction_usage(self.output)


def _create_tracing_session(original, instance, args, kwargs) -> TracingSession:
    # `Interactions.create` is the only patched method with this name
    session_cls = InteractionsTracingSession if original.__name__ == "create" else TracingSession
    return session_cls(original, instance, args, kwargs)


def _is_genai_model_or_chat(instance) -> bool:
    genai = _get_genai()
    return genai is not None and isinstance(
        instance,
        (
            genai.models.Models,
            genai.chats.Chat,
            genai.models.AsyncModels,
            genai.chats.AsyncChat,
        ),
    )


def patched_module_call(original, *args, **kwargs):
    """
    This method is used for patching standalone functions of the google.generativeai module.
    This patch creates a span and set input and output of the original function to the span.
    """
    config = AutoLoggingConfig.init(flavor_name=mlflow.gemini.FLAVOR_NAME)
    if not config.log_traces:
        return original(*args, **kwargs)

    with mlflow.start_span(
        name=f"{original.__name__}",
        span_type=_get_span_type(original.__name__),
    ) as span:
        inputs = _construct_full_inputs(original, *args, **kwargs)
        span.set_inputs(inputs)
        span.set_attribute(SpanAttributeKey.MESSAGE_FORMAT, "gemini")
        result = original(*args, **kwargs)
        set_span_model_attribute(span, inputs)
        try:
            if usage := _parse_usage(result):
                span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage)
        except Exception as e:
            _logger.warning(
                f"Failed to extract token usage for span {span.name}: {e}", exc_info=True
            )
        # need to convert the response of generate_content for better visualization
        outputs = result.to_dict() if hasattr(result, "to_dict") else result
        span.set_outputs(outputs)

    return result


def _get_keys(dic, keys):
    for key in keys:
        if key in dic:
            return dic[key]

    return None


def _log_generativeai_tool_definition(model, span):
    """
    This method extract tool definition from generativeai tool type.
    """
    # when tools are not passed
    if not getattr(model, "_tools", None):
        return

    try:
        set_span_chat_tools(
            span,
            [
                convert_gemini_func_to_mlflow_chat_tool(func)
                for func in model._tools.to_proto()[0].function_declarations
            ],
        )
    except Exception as e:
        _logger.warning(f"Failed to set tool definitions for {span}. Error: {e}")


def _log_genai_tool_definition(model, inputs, span):
    """
    This method extract tool definition from genai tool type.
    """
    config = inputs.get("config")
    tools = getattr(config, "tools", None)
    if not tools:
        return
    # Here, we use an internal function of gemini library to convert callable to Tool schema to
    # avoid having the same logic on mlflow side and there is no public attribute for Tool schema.
    # https://github.com/googleapis/python-genai/blob/01b15e32d3823a58d25534bb6eea93f30bf82219/google/genai/_transformers.py#L662
    tools = _get_genai()._transformers.t_tools(model._api_client, tools)

    try:
        set_span_chat_tools(
            span,
            [
                convert_gemini_func_to_mlflow_chat_tool(function_declaration)
                for tool in tools
                for function_declaration in tool.function_declarations
            ],
        )
    except Exception as e:
        _logger.warning(f"Failed to set tool definitions for {span}. Error: {e}")


_HEADER_INJECTION_METHODS = {
    "_generate_content",
    "_generate_content_stream",
    "send_message",
    "count_tokens",
    "embed_content",
}


def _should_inject_headers(original) -> bool:
    return getattr(original, "__name__", "") in _HEADER_INJECTION_METHODS


def _inject_tracing_headers_genai(kwargs: dict[str, Any], span: LiveSpan):
    genai = _get_genai()
    if genai is None:
        return
    try:
        tracing_headers = _get_tracing_headers_from_span(span)
        if not tracing_headers or "config" not in kwargs:
            return

        # Inject into copies, never into the caller's config: users and the SDK reuse one config
        # across requests (e.g. every automatic function calling round), and a traceparent left
        # in a shared config would take precedence over the next request's own.
        config = kwargs["config"]
        if config is None:
            kwargs["config"] = {"http_options": {"headers": tracing_headers}}
        elif isinstance(config, dict):
            http_options = config.get("http_options") or {}
            kwargs["config"] = config | {
                "http_options": _with_tracing_headers(http_options, tracing_headers)
            }
        else:
            http_options = getattr(config, "http_options", None) or genai.types.HttpOptions()
            config = copy.copy(config)
            config.http_options = _with_tracing_headers(http_options, tracing_headers)
            kwargs["config"] = config
    except Exception:
        _logger.debug("Failed to inject tracing headers for Gemini", exc_info=True)


def _with_tracing_headers(http_options, tracing_headers: dict[str, str]):
    # Headers the user set take precedence over the injected tracing headers
    if isinstance(http_options, dict):
        existing_headers = http_options.get("headers") or {}
        return http_options | {"headers": tracing_headers | existing_headers}
    existing_headers = getattr(http_options, "headers", None) or {}
    http_options = copy.copy(http_options)
    http_options.headers = tracing_headers | existing_headers
    return http_options


def _get_span_type(task_name: str) -> str:
    span_type_mapping = {
        "generate_content": SpanType.LLM,
        "_generate_content": SpanType.LLM,
        "generate_content_stream": SpanType.LLM,
        "_generate_content_stream": SpanType.LLM,
        "send_message": SpanType.CHAT_MODEL,
        "send_message_stream": SpanType.CHAT_MODEL,
        "count_tokens": SpanType.LLM,
        "embed_content": SpanType.EMBEDDING,
        "create": SpanType.CHAT_MODEL,
    }
    return span_type_mapping.get(task_name, SpanType.UNKNOWN)


def _construct_full_inputs(func, *args, **kwargs):
    signature = inspect.signature(func)
    # this method does not create copy. So values should not be mutated directly
    arguments = signature.bind_partial(*args, **kwargs).arguments

    if "self" in arguments:
        arguments.pop("self")

    return arguments


def _parse_usage(output):
    usage = None
    if hasattr(output, "usage_metadata"):
        usage = output.usage_metadata
    elif isinstance(output, dict):
        usage = output.get("usage_metadata")
    else:
        return None

    usage_dict = {}
    prompt_tokens = usage.prompt_token_count
    # Content fetched by built-in tools (Google Search, URL context) is part of the input but
    # reported separately from the prompt tokens. The legacy google-generativeai SDK lacks
    # the field.
    tool_use_tokens = getattr(usage, "tool_use_prompt_token_count", None)
    if prompt_tokens is not None or tool_use_tokens is not None:
        usage_dict[TokenUsageKey.INPUT_TOKENS] = (prompt_tokens or 0) + (tool_use_tokens or 0)
    candidate_tokens = usage.candidates_token_count
    # Thinking tokens are billed as output but reported separately from candidate tokens
    thoughts_tokens = getattr(usage, "thoughts_token_count", None)
    if candidate_tokens is not None or thoughts_tokens is not None:
        usage_dict[TokenUsageKey.OUTPUT_TOKENS] = (candidate_tokens or 0) + (thoughts_tokens or 0)
    if (total_tokens := usage.total_token_count) is not None:
        usage_dict[TokenUsageKey.TOTAL_TOKENS] = total_tokens
    if (cached_tokens := getattr(usage, "cached_content_token_count", None)) is not None:
        usage_dict[TokenUsageKey.CACHE_READ_INPUT_TOKENS] = cached_tokens

    return usage_dict or None
