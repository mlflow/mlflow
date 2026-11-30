import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import mlflow.anthropic
from mlflow.anthropic.chat import convert_tool_to_mlflow_chat_tool
from mlflow.entities import SpanType
from mlflow.entities.span import LiveSpan
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
from mlflow.tracing.distributed import _get_tracing_headers_from_span
from mlflow.tracing.fluent import start_span_no_context
from mlflow.tracing.utils import (
    construct_full_inputs,
    set_span_chat_tools,
    set_span_model_attribute,
)
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)


@dataclass
class _ClaudeSdkConnection:
    """
    What autologging tracks for one connection of a ``ClaudeSDKClient``.
    """

    # One entry per user prompt sent whose turn hasn't ended yet, oldest first. Prompts
    # without text content are kept too, so each prompt stays aligned with the turn that
    # answers it.
    pending_prompts: deque[Any] = field(default_factory=deque)
    # Messages received so far for the turn in progress
    turn_messages: list[Any] = field(default_factory=list)

    def discard_prompt(self, entry: Any) -> None:
        # Remove by identity: equal prompts sent by different queries are separate entries
        for i, pending in enumerate(self.pending_prompts):
            if pending is entry:
                del self.pending_prompts[i]
                return

    def drop_unanswered(self) -> None:
        self.pending_prompts.clear()
        self.turn_messages.clear()


def patched_claude_sdk_init(original, self, *args, **kwargs):
    try:
        from claude_agent_sdk.types import ResultMessage, UserMessage

        result = original(self, *args, **kwargs)
        # connect() replaces this instead of emptying it, so a query() or a message stream
        # left over from an earlier connection can only change that connection's state.
        connection = _ClaudeSdkConnection()

        # query() sends the user prompt but doesn't echo it through receive_messages()
        original_query = self.query

        async def wrapped_query(prompt, *args, **kwargs):
            conn = connection
            # Prompts this call queued that the SDK hasn't finished sending. If query()
            # raises, they're dropped so they don't shift every later turn's prompt.
            unsent = []
            if isinstance(prompt, str):
                entry = UserMessage(content=prompt)
                conn.pending_prompts.append(entry)
                unsent.append(entry)
            elif hasattr(prompt, "__aiter__"):
                # prompt is an async generator yielding message dicts — wrap it
                # to capture the user content while passing items through to the SDK
                original_prompt = prompt

                async def capturing_prompt():
                    async for item in original_prompt:
                        if isinstance(item, dict) and item.get("type") == "user":
                            entry = UserMessage(content=item.get("message", {}).get("content", ""))
                            conn.pending_prompts.append(entry)
                            unsent.append(entry)
                        yield item
                        # The SDK asks for the next item only after sending this one
                        unsent.clear()

                prompt = capturing_prompt()
            try:
                return await original_query(prompt, *args, **kwargs)
            except BaseException:
                for entry in unsent:
                    conn.discard_prompt(entry)
                raise

        self.query = wrapped_query

        def end_turn(conn):
            messages = list(conn.turn_messages)
            conn.turn_messages.clear()
            if conn.pending_prompts:
                prompt = conn.pending_prompts.popleft()
                if isinstance(prompt.content, str) and prompt.content.strip():
                    messages.insert(0, prompt)
            try:
                from mlflow.utils.autologging_utils import autologging_is_disabled

                if not autologging_is_disabled("anthropic"):
                    from mlflow.claude_code.tracing import process_sdk_messages

                    process_sdk_messages(messages)
            except Exception as e:
                _logger.debug("Error building SDK trace: %s", e, exc_info=True)

        original_connect = self.connect

        async def wrapped_connect(*args, **kwargs):
            nonlocal connection
            # A new connection answers nothing sent on the previous one. A turn left
            # unfinished at disconnect() would otherwise leak into its first trace.
            connection = _ClaudeSdkConnection()
            return await original_connect(*args, **kwargs)

        self.connect = wrapped_connect

        original_receive_messages = self.receive_messages

        async def wrapped_receive_messages(*args, **kwargs):
            # Turns are tracked here because every message passes through receive_messages():
            # receive_response() reads through it too. A turn ends at its ResultMessage and
            # answers the oldest pending prompt, whichever method reads it and however many
            # streams it is read across. The trace is built before the ResultMessage is
            # yielded, because a caller that stops there never resumes this generator.
            conn = connection
            try:
                async for msg in original_receive_messages(*args, **kwargs):
                    conn.turn_messages.append(msg)
                    if isinstance(msg, ResultMessage):
                        end_turn(conn)
                    yield msg
            except Exception:
                # The message stream failed, so nothing sent on its connection will be
                # answered. Drop it so it can't shift the prompts of later turns.
                conn.drop_unanswered()
                raise
            # The message stream ended. If that cut a turn short, trace what arrived of it.
            # Whatever else was sent stays unanswered and is dropped like above.
            if conn.pending_prompts and conn.turn_messages:
                end_turn(conn)
            conn.drop_unanswered()

        self.receive_messages = wrapped_receive_messages
        return result
    except Exception as e:
        _logger.debug("Error in patched_claude_sdk_init: %s", e, exc_info=True)
        return original(self, *args, **kwargs)


def patched_class_call(original, self, *args, **kwargs):
    with TracingSession(original, self, args, kwargs) as manager:
        _inject_tracing_headers(kwargs, manager.span)
        output = original(self, *args, **kwargs)
        manager.output = output
        return output


async def async_patched_class_call(original, self, *args, **kwargs):
    async with TracingSession(original, self, args, kwargs) as manager:
        _inject_tracing_headers(kwargs, manager.span)
        output = await original(self, *args, **kwargs)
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
        self.output = None

    def __enter__(self):
        return self._enter_impl()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._exit_impl(exc_type, exc_val, exc_tb)

    async def __aenter__(self):
        return self._enter_impl()

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self._exit_impl(exc_type, exc_val, exc_tb)

    def _enter_impl(self):
        config = AutoLoggingConfig.init(flavor_name=mlflow.anthropic.FLAVOR_NAME)

        if config.log_traces:
            self.span = start_span_no_context(
                name=f"{self.instance.__class__.__name__}.{self.original.__name__}",
                span_type=_get_span_type(self.original.__name__),
                inputs=self.inputs,
                attributes={SpanAttributeKey.MESSAGE_FORMAT: "anthropic"},
            )
            _set_tool_attribute(self.span, self.inputs)

        return self

    def _exit_impl(self, exc_type, exc_val, exc_tb) -> None:
        if self.span:
            if exc_val:
                self.span.record_exception(exc_val)

            set_span_model_attribute(self.span, self.inputs)
            # Client-side cost computation (used for Databricks backends) resolves
            # litellm pricing by provider; without it, Claude model names don't
            # match and cost is silently dropped while token usage is still
            # recorded. This autolog patches the Anthropic SDK, so the provider
            # is always Anthropic.
            self.span.set_attribute(SpanAttributeKey.MODEL_PROVIDER, "anthropic")
            _set_token_usage_attribute(self.span, self.output)
            self.span.end(outputs=self.output)


def _inject_tracing_headers(kwargs: dict[str, Any], span: LiveSpan | None):
    if span is None:
        return
    try:
        if tracing_headers := _get_tracing_headers_from_span(span):
            existing = kwargs.get("extra_headers") or {}
            kwargs["extra_headers"] = tracing_headers | existing
    except Exception:
        _logger.debug("Failed to inject tracing headers", exc_info=True)


def _get_span_type(task_name: str) -> str:
    # Anthropic has a few APIs in beta, e.g., count_tokens.
    # Once they are stable, we can add them to the mapping.
    span_type_mapping = {
        "create": SpanType.CHAT_MODEL,
    }
    return span_type_mapping.get(task_name, SpanType.UNKNOWN)


def _set_tool_attribute(span: LiveSpan, inputs: dict[str, Any]):
    if (tools := inputs.get("tools")) is not None:
        try:
            tools = [convert_tool_to_mlflow_chat_tool(tool) for tool in tools]
            set_span_chat_tools(span, tools)
        except Exception as e:
            _logger.debug(f"Failed to set tools for {span}. Error: {e}")


def _set_token_usage_attribute(span: LiveSpan, output: Any):
    try:
        if usage := _parse_usage(output):
            span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage)
    except Exception as e:
        _logger.debug(f"Failed to set token usage for {span}. Error: {e}")


def _parse_usage(output: Any) -> dict[str, int] | None:
    try:
        if usage := getattr(output, "usage", None):
            usage_dict = {
                TokenUsageKey.INPUT_TOKENS: usage.input_tokens,
                TokenUsageKey.OUTPUT_TOKENS: usage.output_tokens,
                TokenUsageKey.TOTAL_TOKENS: usage.input_tokens + usage.output_tokens,
            }
            if (cached := getattr(usage, "cache_read_input_tokens", None)) is not None:
                usage_dict[TokenUsageKey.CACHE_READ_INPUT_TOKENS] = cached
            if (created := getattr(usage, "cache_creation_input_tokens", None)) is not None:
                usage_dict[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] = created
            # cache_creation carries a per-TTL breakdown; capture the 1-hour portion (a subset
            # of cache_creation_input_tokens) so cost can price it at the 1-hour rate.
            if (cache_creation_details := getattr(usage, "cache_creation", None)) is not None:
                if (
                    above_1hr := getattr(cache_creation_details, "ephemeral_1h_input_tokens", None)
                ) is not None:
                    usage_dict[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS_ABOVE_1HR] = above_1hr
            # Anthropic reports input_tokens excluding cache tokens. Normalize to
            # include them, consistent with OpenAI/Gemini and cost_per_token().
            # Same logic as _normalize_anthropic_input_tokens in gateway/providers/anthropic.py.
            if cache_total := (cached or 0) + (created or 0):
                usage_dict[TokenUsageKey.INPUT_TOKENS] += cache_total
                usage_dict[TokenUsageKey.TOTAL_TOKENS] += cache_total
            return usage_dict
    except Exception as e:
        _logger.debug(f"Failed to parse token usage from output: {e}")
    return None
