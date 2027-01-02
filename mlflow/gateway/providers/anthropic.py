import json
import logging
import re
import time
from typing import Any, AsyncIterable

from mlflow.gateway.config import AnthropicConfig, EndpointConfig
from mlflow.gateway.constants import (
    MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
    MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS,
)
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.base import (
    BaseProvider,
    PassthroughAction,
    ProviderAdapter,
    _client_provides_auth,
    _drop_basic_auth_header,
    _drop_client_auth_headers,
)
from mlflow.gateway.providers.utils import (
    _error_detail,
    clamp_reasoning_effort,
    parse_base64_data_url,
    proxy_root_url,
    rename_payload_keys,
    send_proxy_request,
    send_request,
    send_stream_request,
)
from mlflow.gateway.schemas import chat, completions
from mlflow.gateway.utils import parse_sse_lines
from mlflow.tracing.constant import TokenUsageKey
from mlflow.types.chat import Function, ToolCallDelta

_logger = logging.getLogger(__name__)


def _get_supported_efforts(model_name: str) -> tuple[str, ...]:
    # https://platform.claude.com/docs/en/build-with-claude/effort
    model_name = model_name.lower()
    if re.search(r"claude-opus-4[-.]5", model_name):
        return ("low", "medium", "high")
    if re.search(r"claude-((opus|sonnet)-4[-.]6|mythos-preview)", model_name):
        return ("low", "medium", "high", "max")
    # Claude 4.7 and later support every level.
    return ("low", "medium", "high", "xhigh", "max")


def _to_anthropic_content_parts(content: list[Any]) -> list[dict[str, Any]]:
    """Translate OpenAI-format multimodal content parts to Anthropic's shape.

    ``image_url`` base64 data URLs become Anthropic ``image`` blocks with a base64
    ``source``; text parts pass through. Non-base64 image URLs are left as a text note
    since the judge image tool only ever emits base64 data URLs.
    """
    parts: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "image_url":
            url = part.get("image_url", {}).get("url", "")
            if parsed := parse_base64_data_url(url):
                mime, data = parsed
                converted = {
                    "type": "image",
                    "source": {"type": "base64", "media_type": mime, "data": data},
                }
            else:
                converted = {"type": "text", "text": f"[unsupported image reference: {url}]"}
            # Keep the prompt caching marker on the converted block.
            if cache_control := part.get("cache_control"):
                converted["cache_control"] = cache_control
            parts.append(converted)
        else:
            parts.append(part)
    return parts


def _to_anthropic_system(system_messages: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Build Anthropic's ``system`` field from the system messages.

    String contents are joined with newlines into one string. If any system message has a
    list of content parts, ``system`` becomes a list of text blocks instead, so a
    ``cache_control`` marker on a part reaches Anthropic.
    """
    contents = [m["content"] for m in system_messages]
    if all(isinstance(content, str) for content in contents):
        return "\n".join(contents)

    blocks: list[dict[str, Any]] = []
    for content in contents:
        if isinstance(content, str):
            # Anthropic rejects empty text blocks, and an empty string adds nothing.
            if content:
                blocks.append({"type": "text", "text": content})
            continue
        for part in content:
            if part.get("type") != "text":
                raise AIGatewayException(
                    status_code=422,
                    detail=(
                        "System messages for Anthropic models only support text content parts, "
                        f"but received a '{part.get('type')}' part."
                    ),
                )
            blocks.append(part)
    return blocks


def _normalize_anthropic_input_tokens(
    token_usage: dict[str, int] | None,
) -> dict[str, int] | None:
    """Anthropic's input_tokens excludes cache tokens. Add them so input_tokens
    represents the total input (consistent with OpenAI/Gemini).
    """
    if not token_usage or TokenUsageKey.INPUT_TOKENS not in token_usage:
        return token_usage
    cache_read = token_usage.get(TokenUsageKey.CACHE_READ_INPUT_TOKENS, 0)
    cache_creation = token_usage.get(TokenUsageKey.CACHE_CREATION_INPUT_TOKENS, 0)
    if cache_read or cache_creation:
        token_usage[TokenUsageKey.INPUT_TOKENS] += cache_read + cache_creation
        if TokenUsageKey.TOTAL_TOKENS in token_usage:
            token_usage[TokenUsageKey.TOTAL_TOKENS] += cache_read + cache_creation
    return token_usage


def _extract_anthropic_passthrough_token_usage(result: dict[str, Any]) -> dict[str, int] | None:
    """
    Extract token usage from an Anthropic Messages response body.

    Anthropic response format:
    {
        "usage": {
            "input_tokens": int,
            "output_tokens": int,
            "cache_read_input_tokens": int,
            "cache_creation_input_tokens": int,
            "cache_creation": {"ephemeral_1h_input_tokens": int, ...}
        }
    }
    """
    token_usage = BaseProvider._extract_token_usage_from_dict(
        result.get("usage"),
        "input_tokens",
        "output_tokens",
        cache_read_key="cache_read_input_tokens",
        cache_creation_key="cache_creation_input_tokens",
    )
    if token_usage:
        _collect_anthropic_1h_cache_creation(result["usage"], token_usage)
    return _normalize_anthropic_input_tokens(token_usage)


def _get_anthropic_1h_cache_creation(usage: dict[str, Any]) -> int | None:
    """Return the 1-hour TTL part of the cache-write tokens, a subset of
    ``cache_creation_input_tokens`` that is priced higher than 5-minute writes.
    """
    match usage.get("cache_creation"):
        case {"ephemeral_1h_input_tokens": int(above_1hr)}:
            return above_1hr
    return None


def _collect_anthropic_input_usage(source: dict[str, Any], usage: dict[str, int]) -> None:
    """Copy the input and cache token counts that `source` reports into `usage`."""
    if isinstance(input_tokens := source.get("input_tokens"), int):
        usage[TokenUsageKey.INPUT_TOKENS] = input_tokens
    if isinstance(cached := source.get("cache_read_input_tokens"), int):
        usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] = cached
    if isinstance(created := source.get("cache_creation_input_tokens"), int):
        usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] = created


def _collect_anthropic_1h_cache_creation(source: dict[str, Any], usage: dict[str, int]) -> None:
    # Kept out of `_collect_anthropic_input_usage`, which the chat stream also uses, so the chat
    # usage does not gain a key that its non-streaming counterpart lacks.
    if (above_1hr := _get_anthropic_1h_cache_creation(source)) is not None:
        usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS_ABOVE_1HR] = above_1hr


def _extract_anthropic_streaming_token_usage(chunk: bytes) -> dict[str, int]:
    """
    Extract token usage from an Anthropic Messages streaming chunk.

    Anthropic streaming format:
    - message_start event: {"message": {"usage": {"input_tokens": X, ...}}}; the usage may
      include {"cache_creation": {"ephemeral_1h_input_tokens": Z, ...}}
    - message_delta event: {"usage": {"output_tokens": Y}}; the usage is cumulative, and with
      server tools it also carries the final input and cache token counts

    Returns:
        A dictionary with raw token usage found in this chunk.
        Normalization and total calculation happen after accumulation.
    """
    usage: dict[str, int] = {}
    for data in parse_sse_lines(chunk):
        match data:
            case {
                "type": "message_start",
                "message": {"usage": dict(msg_usage)},
            }:
                _collect_anthropic_input_usage(msg_usage, usage)
                _collect_anthropic_1h_cache_creation(msg_usage, usage)
            case {"type": "message_delta", "usage": dict(delta_usage)}:
                # The usage of message_delta is cumulative and replaces the one from
                # message_start: with server tools it holds the final input and cache counts.
                _collect_anthropic_input_usage(delta_usage, usage)
                _collect_anthropic_1h_cache_creation(delta_usage, usage)
                if isinstance(output_tokens := delta_usage.get("output_tokens"), int):
                    usage[TokenUsageKey.OUTPUT_TOKENS] = output_tokens
    return usage


class _UnsupportedSchemaError(Exception):
    """Schema contains constructs that Anthropic structured outputs cannot represent."""


def _enforce_strict_schema(schema: dict[str, Any]) -> None:
    """Recursively set ``additionalProperties: false`` on object types that have ``properties``.

    Anthropic's structured outputs require every object node to explicitly set
    ``additionalProperties: false``. Pydantic-generated schemas often violate
    this — for example, ``dict[str, str]`` produces:

        // Rejected by Anthropic (400)
        {"type": "object", "additionalProperties": {"type": "string"}}

    This function rewrites it to:

        // Accepted by Anthropic
        {"type": "object", "additionalProperties": false}

    Objects without ``properties`` (i.e. free-form dicts like ``dict[str, str]``)
    are left unchanged so the model can still populate them with arbitrary keys.
    """
    if not isinstance(schema, dict):
        return
    if schema.get("type") == "object":
        if "properties" not in schema:
            raise _UnsupportedSchemaError(
                "Object type without 'properties' (free-form dict) cannot be represented "
                "with Anthropic structured outputs, which require additionalProperties: false."
            )
        schema["additionalProperties"] = False
    for value in schema.values():
        match value:
            case dict():
                _enforce_strict_schema(value)
            case list():
                for item in value:
                    if isinstance(item, dict):
                        _enforce_strict_schema(item)


class AnthropicAdapter(ProviderAdapter):
    @classmethod
    def chat_to_model(cls, payload, config):
        key_mapping = {"stop": "stop_sequences"}
        payload["model"] = config.model.name
        payload = rename_payload_keys(payload, key_mapping)

        if "top_p" in payload and "temperature" in payload:
            raise AIGatewayException(
                status_code=422, detail="Cannot set both 'temperature' and 'top_p' parameters."
            )

        max_completion_tokens = payload.pop("max_completion_tokens", None)
        max_tokens = payload.get("max_tokens") or max_completion_tokens
        if max_tokens is None:
            max_tokens = MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS
        if max_tokens > MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS:
            raise AIGatewayException(
                status_code=422,
                detail="Invalid value for max_tokens: cannot exceed "
                f"{MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS}.",
            )
        payload["max_tokens"] = max_tokens

        n = payload.pop("n", 1)
        if n != 1:
            raise AIGatewayException(
                status_code=422,
                detail=f"'n' must be '1' for the Anthropic provider. Received value: '{n}'.",
            )

        # Anthropic uses `system` to set the system message. String system messages are
        # concatenated with a newline; content parts become a list of text blocks.
        if system_messages := [m for m in payload["messages"] if m["role"] == "system"]:
            payload["system"] = _to_anthropic_system(system_messages)

        # remaining messages are chat history
        # we want to include only user, assistant or tool messages
        # Anthropic format of tool related messages example
        # https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview#tool-use-examples
        converted_messages = []
        for m in payload["messages"]:
            if m["role"] == "system":
                continue
            elif m["role"] == "user":
                # Translate multimodal list content (e.g. an image_url part) to Anthropic's
                # native blocks; string content passes through unchanged.
                if isinstance(m.get("content"), list):
                    m = {**m, "content": _to_anthropic_content_parts(m["content"])}
                converted_messages.append(m)
            elif m["role"] == "assistant":
                if tool_calls := m.pop("tool_calls", None):
                    content = m.get("content") or []
                    if isinstance(content, str):
                        content = [{"type": "text", "text": content}]
                    # Anthropic rejects `reasoning` and image parts in assistant turns.
                    content_parts = [
                        part for part in content if part.get("type") == "text" and part.get("text")
                    ]
                    tool_use_contents = [
                        {
                            "type": "tool_use",
                            "id": tool_call["id"],
                            "name": tool_call["function"]["name"],
                            "input": json.loads(tool_call["function"]["arguments"]),
                        }
                        for tool_call in tool_calls
                    ]
                    m["content"] = content_parts + tool_use_contents
                converted_messages.append(m)
            elif m["role"] == "tool":
                converted_messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": m["tool_call_id"],
                            "content": m["content"],
                        }
                    ],
                })
            else:
                _logger.debug(f"Skipping message with unhandled role '{m['role']}'")

        payload["messages"] = converted_messages

        # The range of Anthropic's temperature is 0-1, but ours is 0-2, so we halve it
        if "temperature" in payload:
            payload["temperature"] = 0.5 * payload["temperature"]

        # convert tool definition to Anthropic format
        if tools := payload.pop("tools", None):
            converted_tools = []
            for tool in tools:
                if tool["type"] != "function":
                    raise AIGatewayException(
                        status_code=422,
                        detail=(
                            "Only function calling tool is supported, but received tool type "
                            f"{tool['type']}"
                        ),
                    )

                tool_function = tool["function"]
                # `description` and `parameters` are optional in OpenAI tool definitions,
                # but Anthropic requires `input_schema`, so default to a no-argument schema.
                converted_tool = {
                    "name": tool_function["name"],
                    "input_schema": tool_function.get("parameters")
                    or {"type": "object", "properties": {}},
                }
                if description := tool_function.get("description"):
                    converted_tool["description"] = description
                converted_tools.append(converted_tool)

            payload["tools"] = converted_tools

        # convert tool_choice to Anthropic format
        # OpenAI format: "none", "auto", "required", {"type": "...", "function": {"name": "..."}}
        # Anthropic format: {"type": "auto"}, {"type": "tool", "name": "..."}
        if tool_choice := payload.pop("tool_choice", None):
            match tool_choice:
                case "none":
                    payload["tool_choice"] = {"type": "none"}
                case "auto":
                    payload["tool_choice"] = {"type": "auto"}
                case "required":
                    payload["tool_choice"] = {"type": "any"}
                case {"type": "function", "function": {"name": name}}:
                    payload["tool_choice"] = {"type": "tool", "name": name}

        # Anthropic controls parallel tool use through tool_choice, not a top-level field.
        if payload.pop("parallel_tool_calls", None) is False:
            tool_choice = payload.get("tool_choice")
            if isinstance(tool_choice, dict) and tool_choice.get("type") in ("auto", "any", "tool"):
                tool_choice["disable_parallel_tool_use"] = True

        # The Messages API rejects `reasoning_effort`; its counterpart is `output_config.effort`,
        # whose supported levels depend on the model.
        if (reasoning_effort := payload.pop("reasoning_effort", None)) is not None:
            effort = clamp_reasoning_effort(
                reasoning_effort, _get_supported_efforts(config.model.name or "")
            )
            payload.setdefault("output_config", {})["effort"] = effort

        # Transform response_format for Anthropic structured outputs
        # Anthropic uses output_config.format with {"type": "json_schema", "schema": {...}}
        if response_format := payload.pop("response_format", None):
            response_format_type = response_format.get("type")
            if response_format_type == "json_schema" and "json_schema" in response_format:
                json_schema = response_format["json_schema"]
                schema = json_schema.get("schema", {})
                try:
                    _enforce_strict_schema(schema)
                except _UnsupportedSchemaError:
                    # Schema contains free-form dicts (objects without properties)
                    # which Anthropic cannot represent. Skip structured output and
                    # let the model respond in plain text.
                    _logger.debug(
                        "Schema contains constructs unsupported by Anthropic structured "
                        "outputs (e.g. free-form dict). Falling back to plain text."
                    )
                else:
                    payload.setdefault("output_config", {})["format"] = {
                        "type": "json_schema",
                        "schema": schema,
                    }
            elif response_format_type == "json_object":
                # Anthropic has no schema-less JSON mode (its output_config.format
                # requires a schema), so steer the model to emit JSON via a system
                # instruction. This is best-effort rather than a hard constraint.
                json_instruction = (
                    "Respond with only a single valid JSON object. Do not include any "
                    "explanatory text, markdown, or code fences before or after the JSON object."
                )
                existing_system = payload.get("system")
                if isinstance(existing_system, list):
                    payload["system"] = [
                        *existing_system,
                        {"type": "text", "text": json_instruction},
                    ]
                elif existing_system:
                    payload["system"] = f"{existing_system}\n{json_instruction}"
                else:
                    payload["system"] = json_instruction

        return payload

    @classmethod
    def model_to_chat(cls, resp, config):
        # API reference: https://docs.anthropic.com/en/api/messages#body-messages
        #
        # Example response:
        # ```
        # {
        #   "content": [
        #     {
        #       "text": "Blue is often seen as a calming and soothing color.",
        #       "type": "text"
        #     },
        #     {
        #       "type": "tool_use",
        #       "id": "toolu_011UYCoc...",
        #       "name": "get_weather",
        #       "input": { "city": "Singapore" }
        #     },
        #     {
        #       "source": {
        #       "type": "base64",
        #       "media_type": "image/jpeg",
        #       "data": "/9j/4AAQSkZJRg...",
        #       "type": "image",
        #       }
        #     }
        #   ],
        #   "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
        #   "model": "claude-2.1",
        #   "role": "assistant",
        #   "stop_reason": "end_turn",
        #   "stop_sequence": null,
        #   "type": "message",
        #   "usage": {
        #     "input_tokens": 10,
        #     "output_tokens": 25
        #   }
        # }
        # ```
        from mlflow.anthropic.chat import convert_message_to_mlflow_chat
        from mlflow.types.chat import TextContentPart

        stop_reason = cls._to_finish_reason(resp["stop_reason"])

        message = convert_message_to_mlflow_chat(resp)

        # Normalize content to OpenAI wire format: `content` must be a str or null,
        # never a list. Anthropic returns a list of content blocks; we collapse all
        # TextContentPart entries into a single string. Non-text parts (images, etc.)
        # are dropped here since they have no OpenAI chat.completion equivalent.
        # For tool-call-only responses the list will be empty, so content becomes None.
        if isinstance(message.content, list):
            text = "".join(
                part.text for part in message.content if isinstance(part, TextContentPart)
            )
            message.content = text or None

        return chat.ResponsePayload(
            id=resp["id"],
            created=int(time.time()),
            object="chat.completion",
            model=resp["model"],
            choices=[
                chat.Choice(
                    index=0,
                    message=chat.ResponseMessage(**message.model_dump()),
                    finish_reason=stop_reason,
                )
            ],
            usage=cls._build_chat_usage(resp["usage"]),
        )

    @classmethod
    def _build_chat_usage(cls, usage_data: dict[str, Any]) -> chat.ChatUsage:
        # Anthropic's input_tokens excludes cache tokens, but we normalize prompt_tokens
        # to include them (consistent with OpenAI/Gemini) so cost calculation works uniformly.
        # Ref: https://platform.claude.com/docs/en/build-with-claude/prompt-caching
        input_tokens = usage_data.get("input_tokens")
        output_tokens = usage_data.get("output_tokens")
        cache_read = usage_data.get("cache_read_input_tokens")
        cache_creation = usage_data.get("cache_creation_input_tokens")

        prompt_tokens = input_tokens
        if prompt_tokens is not None:
            prompt_tokens += (cache_read or 0) + (cache_creation or 0)

        total_tokens = None
        if prompt_tokens is not None and output_tokens is not None:
            total_tokens = prompt_tokens + output_tokens

        prompt_tokens_details = None
        if cache_read is not None:
            prompt_tokens_details = chat.PromptTokensDetails(cached_tokens=cache_read)
        extra = {
            key: value
            for key, value in usage_data.items()
            if key
            not in {
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            }
        }
        if cache_creation is not None:
            extra["cache_creation_input_tokens"] = cache_creation
        return chat.ChatUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=prompt_tokens_details,
            **extra,
        )

    @classmethod
    def _to_finish_reason(cls, stop_reason):
        return {
            "max_tokens": "length",
            "model_context_window_exceeded": "length",
            "tool_use": "tool_calls",
            "refusal": "content_filter",
        }.get(stop_reason, "stop")

    @classmethod
    def chat_streaming_to_model(cls, payload, config):
        return cls.chat_to_model(payload, config)

    @classmethod
    def model_to_chat_streaming(cls, resp, config):
        content = resp.get("delta") or resp.get("content_block") or {}
        if (stop_reason := content.get("stop_reason")) is not None:
            stop_reason = cls._to_finish_reason(stop_reason)

        # example of function calling delta message format:
        # https://platform.openai.com/docs/guides/function-calling#streaming
        if content.get("type") == "tool_use":
            delta = chat.StreamDelta(
                tool_calls=[
                    ToolCallDelta(
                        index=resp.get("_tool_index", 0),
                        id=content.get("id"),
                        type="function",
                        function=Function(name=content.get("name")),
                    )
                ]
            )
        elif content.get("type") == "input_json_delta":
            delta = chat.StreamDelta(
                tool_calls=[
                    ToolCallDelta(
                        index=resp.get("_tool_index", 0),
                        function=Function(arguments=content.get("partial_json")),
                    )
                ]
            )
        else:
            delta = chat.StreamDelta(
                role=None,
                content=content.get("text"),
            )

        # Extract usage from accumulated usage data (message_delta events)
        usage = None
        if usage_data := resp.get("_usage_data"):
            usage = cls._build_chat_usage(usage_data)

        return chat.StreamResponsePayload(
            id=resp["id"],
            created=int(time.time()),
            model=resp["model"],
            choices=[
                chat.StreamChoice(
                    index=0,
                    finish_reason=stop_reason,
                    delta=delta,
                )
            ],
            usage=usage,
        )

    @classmethod
    def model_to_completions(cls, resp, config):
        stop_reason = "stop" if resp["stop_reason"] == "stop_sequence" else "length"

        return completions.ResponsePayload(
            created=int(time.time()),
            object="text_completion",
            model=resp["model"],
            choices=[
                completions.Choice(
                    index=0,
                    text=resp["completion"],
                    finish_reason=stop_reason,
                )
            ],
            usage=completions.CompletionsUsage(
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
            ),
        )

    @classmethod
    def completions_to_model(cls, payload, config):
        key_mapping = {"max_tokens": "max_tokens_to_sample", "stop": "stop_sequences"}

        payload["model"] = config.model.name

        if "top_p" in payload:
            raise AIGatewayException(
                status_code=422,
                detail="Cannot set both 'temperature' and 'top_p' parameters. "
                "Please use only the temperature parameter for your query.",
            )
        max_tokens = payload.get("max_tokens", MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS)

        if max_tokens > MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS:
            raise AIGatewayException(
                status_code=422,
                detail="Invalid value for max_tokens: cannot exceed "
                f"{MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS}.",
            )

        payload["max_tokens"] = max_tokens

        if payload.get("stream", False):
            raise AIGatewayException(
                status_code=422,
                detail="Setting the 'stream' parameter to 'true' is not supported with the MLflow "
                "Gateway.",
            )
        n = payload.pop("n", 1)
        if n != 1:
            raise AIGatewayException(
                status_code=422,
                detail=f"'n' must be '1' for the Anthropic provider. Received value: '{n}'.",
            )

        payload = rename_payload_keys(payload, key_mapping)

        if payload["prompt"].startswith("Human: "):
            payload["prompt"] = "\n\n" + payload["prompt"]

        if not payload["prompt"].startswith("\n\nHuman: "):
            payload["prompt"] = "\n\nHuman: " + payload["prompt"]

        if not payload["prompt"].endswith("\n\nAssistant:"):
            payload["prompt"] = payload["prompt"] + "\n\nAssistant:"

        # The range of Anthropic's temperature is 0-1, but ours is 0-2, so we halve it
        if "temperature" in payload:
            payload["temperature"] = 0.5 * payload["temperature"]

        return payload

    @classmethod
    def embeddings_to_model(cls, payload, config):
        raise NotImplementedError

    @classmethod
    def model_to_embeddings(cls, resp, config):
        raise NotImplementedError


class AnthropicProvider(BaseProvider, AnthropicAdapter):
    DISPLAY_NAME = "Anthropic"
    CONFIG_TYPE = AnthropicConfig
    SUPPORTS_CACHE_CONTROL = True

    PASSTHROUGH_PROVIDER_PATHS = {
        PassthroughAction.ANTHROPIC_MESSAGES: "messages",
    }

    def __init__(self, config: EndpointConfig, enable_tracing: bool = False) -> None:
        super().__init__(config, enable_tracing=enable_tracing)
        if config.model.config is None or not isinstance(config.model.config, AnthropicConfig):
            raise TypeError(f"Invalid config type {config.model.config}")
        self.anthropic_config: AnthropicConfig = config.model.config

    @property
    def headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.anthropic_config.anthropic_api_key,
            "anthropic-version": self.anthropic_config.anthropic_version,
        }

    @property
    def base_url(self) -> str:
        return self.anthropic_config.anthropic_api_base

    @property
    def adapter_class(self) -> type[ProviderAdapter]:
        return AnthropicAdapter

    def _get_headers(
        self,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        """
        Generate headers for Anthropic API requests.

        Args:
            payload: Request payload (used for conditional headers like anthropic-beta)
            headers: Optional headers from client request to propagate

        Returns:
            Merged headers with provider headers taking precedence
        """
        result_headers = self.headers.copy()

        if headers:
            client_headers = _drop_basic_auth_header(headers)
            client_headers.pop("host", None)
            client_headers.pop("content-length", None)
            if _client_provides_auth(client_headers):
                # Preserve the client's own credentials for subscription-based tools
                # (e.g. Claude Code, Codex, Gemini CLI) instead of using the server key.
                result_headers.pop("x-api-key", None)
            else:
                # Never forward client auth headers: they would be sent alongside the
                # provider credential (e.g. Vertex AI's OAuth bearer token) and shadow it.
                client_headers = _drop_client_auth_headers(client_headers)
            result_headers = client_headers | result_headers

        return result_headers

    def get_endpoint_url(self, route_type: str) -> str:
        if route_type == "llm/v1/chat":
            return f"{self.base_url}/messages"
        elif route_type == "llm/v1/completions":
            return f"{self.base_url}/complete"
        else:
            raise ValueError(f"Invalid route type {route_type}")

    def _get_chat_path(self) -> str:
        return "messages"

    def _get_chat_stream_path(self) -> str:
        return "messages"

    def _prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        return payload

    async def _chat_stream(
        self, payload: chat.RequestPayload
    ) -> AsyncIterable[chat.StreamResponsePayload]:
        from fastapi.encoders import jsonable_encoder

        payload = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload)
        payload = AnthropicAdapter.chat_streaming_to_model(payload, self.config)
        payload = self._prepare_payload(payload)

        headers = self._get_headers(payload)

        stream = send_stream_request(
            headers=headers,
            base_url=self.base_url,
            path=self._get_chat_stream_path(),
            payload=payload,
        )

        tool_indices: dict[int, int] = {}  # content block index -> tool call index
        metadata = {}
        usage_data = {}  # Track usage across events
        async for chunk in stream:
            chunk = chunk.strip()
            if not chunk:
                continue

            # No handling on "event" lines
            prefix, content = chunk.split(b":", 1)
            if prefix != b"data":
                continue

            # See https://docs.anthropic.com/claude/reference/messages-streaming
            resp = json.loads(content.decode("utf-8"))

            # Anthropic can report an error, such as `overloaded_error`, inside a stream that
            # already returned 200. Raise it so the stream ends with an error instead of
            # looking complete.
            if resp["type"] == "error":
                raise AIGatewayException(
                    status_code=502,
                    detail=f"{self.DISPLAY_NAME} returned {resp.get('error', {}).get('type')} "
                    "while streaming: "
                    f"{_error_detail(resp)}",
                )

            # response id and model are only present in `message_start`
            # Also extract input_tokens from message_start
            if resp["type"] == "message_start":
                metadata["id"] = resp["message"]["id"]
                metadata["model"] = resp["message"]["model"]
                # Capture input_tokens and cache tokens from message_start
                if message_usage := resp["message"].get("usage"):
                    _collect_anthropic_input_usage(message_usage, usage_data)
                continue

            if resp["type"] not in (
                "message_delta",
                "content_block_start",
                "content_block_delta",
            ):
                continue

            block_index = resp.get("index")
            if resp["type"] == "content_block_start" and (
                resp["content_block"].get("type") == "tool_use"
            ):
                tool_indices[block_index] = len(tool_indices)
            if block_index in tool_indices:
                resp["_tool_index"] = tool_indices[block_index]

            resp.update(metadata)
            if resp["type"] == "message_delta":
                # message_delta usage is cumulative: take output_tokens, and the final input and
                # cache counts, which with server tools only arrive here
                if delta_usage := resp.get("usage"):
                    usage_data["output_tokens"] = delta_usage.get("output_tokens")
                    _collect_anthropic_input_usage(delta_usage, usage_data)
                # Include accumulated usage in the response
                resp["_usage_data"] = usage_data
                yield AnthropicAdapter.model_to_chat_streaming(resp, self.config)
            else:
                yield AnthropicAdapter.model_to_chat_streaming(resp, self.config)

    async def _chat(self, payload: chat.RequestPayload) -> chat.ResponsePayload:
        from fastapi.encoders import jsonable_encoder

        payload = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload)
        payload = AnthropicAdapter.chat_to_model(payload, self.config)
        payload = self._prepare_payload(payload)

        headers = self._get_headers(payload)

        resp = await send_request(
            headers=headers,
            base_url=self.base_url,
            path=self._get_chat_path(),
            payload=payload,
        )
        return AnthropicAdapter.model_to_chat(resp, self.config)

    async def _completions(
        self, payload: completions.RequestPayload
    ) -> completions.ResponsePayload:
        from fastapi.encoders import jsonable_encoder

        payload = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload)

        resp = await send_request(
            headers=self._get_headers(payload),
            base_url=self.base_url,
            path="complete",
            payload=AnthropicAdapter.completions_to_model(payload, self.config),
        )

        # Example response:
        # Documentation: https://docs.anthropic.com/claude/reference/complete_post
        # ```
        # {
        #     "completion": " Hello! My name is Claude."
        #     "stop_reason": "stop_sequence",
        #     "model": "claude-instant-1.1",
        #     "truncated": False,
        #     "stop": None,
        #     "log_id": "dee173f87ddf1357da639dee3c38d833",
        #     "exception": None,
        # }
        # ```

        return AnthropicAdapter.model_to_completions(resp, self.config)

    def _extract_passthrough_token_usage(
        self, action: PassthroughAction | None, result: dict[str, Any]
    ) -> dict[str, int] | None:
        return _extract_anthropic_passthrough_token_usage(result)

    def _extract_streaming_token_usage(self, chunk: bytes) -> dict[str, int]:
        return _extract_anthropic_streaming_token_usage(chunk)

    def _normalize_streaming_token_usage(self, token_usage: dict[str, int]) -> dict[str, int]:
        return _normalize_anthropic_input_tokens(token_usage)

    async def _proxy(
        self,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        gen = send_proxy_request(
            self._get_headers(payload, headers), proxy_root_url(self.base_url), path, payload
        )
        meta = await gen.__anext__()
        if meta["is_streaming"]:
            return self._stream_passthrough_with_usage(gen)
        body = await gen.__anext__()
        await gen.aclose()
        return body

    async def _passthrough(
        self,
        action: PassthroughAction,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        provider_path = self._validate_passthrough_action(action)

        # Add model name from config
        payload["model"] = self.config.model.name

        request_headers = self._get_headers(payload, headers)

        if payload.get("stream"):
            stream = send_stream_request(
                headers=request_headers,
                base_url=self.base_url,
                path=provider_path,
                payload=payload,
            )
            return self._stream_passthrough_with_usage(stream)
        else:
            return await send_request(
                headers=request_headers,
                base_url=self.base_url,
                path=provider_path,
                payload=payload,
            )
