"""
Translation utilities for GenAI (Generic AI) semantic conventions.

Reference: https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/
"""

import json
from collections.abc import Mapping
from typing import Any

from mlflow.entities.span import SpanType
from mlflow.tracing.otel.translation.base import OtelSchemaTranslator


class GenAiTranslator(OtelSchemaTranslator):
    """
    Translator for GenAI semantic conventions.

    Only defines the attribute keys. All translation logic is inherited from the base class.

    Note: GenAI semantic conventions don't define a total_tokens field,
    so TOTAL_TOKEN_KEY is left as None (inherited from base).
    """

    # OpenTelemetry GenAI semantic conventions span kind attribute key
    # Reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/#inference
    SPAN_KIND_ATTRIBUTE_KEY = "gen_ai.operation.name"

    # Mapping from OpenTelemetry GenAI semantic conventions span kinds to MLflow span types
    SPAN_KIND_TO_MLFLOW_TYPE = {
        "chat": SpanType.CHAT_MODEL,
        "create_agent": SpanType.AGENT,
        "embeddings": SpanType.EMBEDDING,
        "execute_tool": SpanType.TOOL,
        "generate_content": SpanType.LLM,
        "invoke_agent": SpanType.AGENT,
        "text_completion": SpanType.LLM,
        "response": SpanType.LLM,
    }

    # Token usage attribute keys from OTEL GenAI semantic conventions
    # Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md
    INPUT_TOKEN_KEY = "gen_ai.usage.input_tokens"
    OUTPUT_TOKEN_KEY = "gen_ai.usage.output_tokens"
    CACHE_READ_INPUT_TOKEN_KEY = "gen_ai.usage.cache_read.input_tokens"
    CACHE_CREATION_INPUT_TOKEN_KEY = "gen_ai.usage.cache_write.input_tokens"
    # Name in the previous registry (https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/),
    # read when the current key is absent.
    _LEGACY_CACHE_CREATION_INPUT_TOKEN_KEY = "gen_ai.usage.cache_creation.input_tokens"

    # Input/Output attribute keys from OTEL GenAI semantic conventions
    # Reference: https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/#gen-ai-input-messages
    INPUT_MESSAGES_KEY = "gen_ai.input.messages"
    MEMORY_QUERY_KEY = "gen_ai.memory.query.text"
    INPUT_VALUE_KEYS = [INPUT_MESSAGES_KEY, "gen_ai.tool.call.arguments", MEMORY_QUERY_KEY]
    OUTPUT_VALUE_KEYS = ["gen_ai.output.messages", "gen_ai.tool.call.result"]
    # Pre-1.28 keys, still sent by older OpenLLMetry and Datadog senders. The caller reads them
    # only after every other translator and event source, so they never hide richer inputs.
    LEGACY_INPUT_VALUE_KEYS = ["gen_ai.prompt"]
    LEGACY_OUTPUT_VALUE_KEYS = ["gen_ai.completion"]
    # Memory records are what `search_memory` returns and what the write operations store.
    # Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md#gen-ai-memory-records
    MEMORY_RECORDS_KEY = "gen_ai.memory.records"
    MEMORY_READ_OPERATIONS = {"search_memory"}
    MEMORY_WRITE_OPERATIONS = {"create_memory", "update_memory", "upsert_memory"}
    # Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/registry/attributes/gen-ai.md#gen-ai-system-instructions
    SYSTEM_INSTRUCTIONS_KEY = "gen_ai.system_instructions"

    # Model name attribute keys from OTEL GenAI semantic conventions
    # Reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/
    MODEL_NAME_KEYS = ["gen_ai.response.model", "gen_ai.request.model"]
    LLM_PROVIDER_KEY = "gen_ai.provider.name"
    TOOL_DEFINITION_KEYS = ["gen_ai.tool.definitions"]

    # Breakdowns of the input/output token totals. They are stored in the usage dict under the
    # attribute name without the `gen_ai.usage.` prefix, e.g. `reasoning_output_tokens`.
    USAGE_DETAIL_KEYS = [
        "gen_ai.usage.reasoning.output_tokens",
        *(
            f"gen_ai.usage.{modality}.{kind}"
            for modality in ("text", "image", "audio")
            for kind in ("input_tokens", "output_tokens", "cache_read.input_tokens")
        ),
    ]
    # Not in the spec, but sent by instrumentations that price the call themselves (USD).
    COST_KEY = "gen_ai.usage.cost"

    def get_cache_creation_input_tokens(self, attributes: dict[str, Any]) -> int | None:
        if (value := super().get_cache_creation_input_tokens(attributes)) is not None:
            return value
        return attributes.get(self._LEGACY_CACHE_CREATION_INPUT_TOKEN_KEY)

    def get_input_value(self, attributes: dict[str, Any]) -> Any:
        """
        Get input messages, with `gen_ai.system_instructions` prepended as a system message.

        The spec records system instructions separately from `gen_ai.input.messages`, so
        without merging them the system prompt would be missing from the span inputs. They are
        merged only into a non-empty message list; otherwise other input sources are tried, and
        `get_system_instructions_input` is the caller's last resort.
        """
        messages = self._decode_json_value(attributes.get(self.INPUT_MESSAGES_KEY))
        system = self._get_system_instructions(attributes)
        if not (system and isinstance(messages, list) and messages):
            return super().get_input_value(attributes) or self._get_memory_records(
                attributes, self.MEMORY_WRITE_OPERATIONS
            )
        first = messages[0]
        if not (isinstance(first, dict) and first.get("role") == "system"):
            messages = [{"role": "system", "parts": system}, *messages]
        return json.dumps(messages)

    def get_output_value(self, attributes: dict[str, Any]) -> Any:
        return super().get_output_value(attributes) or self._get_memory_records(
            attributes, self.MEMORY_READ_OPERATIONS
        )

    def _get_memory_records(self, attributes: Mapping[str, Any], operations: set[str]) -> Any:
        operation = self._try_decode_if_json(attributes.get(self.SPAN_KIND_ATTRIBUTE_KEY))
        return attributes.get(self.MEMORY_RECORDS_KEY) if operation in operations else None

    def get_system_instructions_input(self, attributes: Mapping[str, Any]) -> str | None:
        """Get `gen_ai.system_instructions` alone as a single system message."""
        if system := self._get_system_instructions(attributes):
            return json.dumps([{"role": "system", "parts": system}])
        return None

    def _get_system_instructions(self, attributes: Mapping[str, Any]) -> list[Any] | None:
        system = self._decode_json_value(attributes.get(self.SYSTEM_INSTRUCTIONS_KEY))
        if isinstance(system, str) and system:
            return [{"type": "text", "content": system}]
        if isinstance(system, list) and system:
            return system
        return None

    def get_tool_definitions(self, attributes: Mapping[str, Any]) -> Any:
        """
        Get tool definitions in the nested OpenAI shape that `mlflow.chat.tools` uses.

        The spec records flat definitions (`{"type": "function", "name": ...}`), which are
        nested under `function`; definitions already in the nested shape pass through.
        """
        tools = super().get_tool_definitions(attributes)
        decoded = self._decode_json_value(tools)
        if not isinstance(decoded, list):
            return tools
        return json.dumps([self._to_openai_tool(tool) for tool in decoded])

    @staticmethod
    def _to_openai_tool(tool: Any) -> Any:
        # Provider-hosted tools such as `{"type": "web_search"}` keep their own shape.
        if (
            not isinstance(tool, dict)
            or "function" in tool
            or "name" not in tool
            or tool.get("type", "function") != "function"
        ):
            return tool
        function = {k: tool[k] for k in ("name", "description", "parameters") if k in tool}
        return {"type": "function", "function": function}

    def _get_tool_calls(self, attributes: Mapping[str, Any]) -> list[Any] | None:
        # Malformed tool calls are dropped rather than passed through to the chat view.
        tool_calls = self._decode_json_value(attributes.get("tool_calls"))
        return tool_calls if isinstance(tool_calls, list) and tool_calls else None

    def _decode_json_value(self, value: Any) -> Any:
        """Decode JSON-serialized string values."""
        if isinstance(value, str):
            try:
                return json.loads(value)
            except (json.JSONDecodeError, TypeError):
                pass
        return value

    def get_input_value_from_events(
        self, events: list[dict[str, Any]], attributes: dict[str, Any] | None = None
    ) -> Any:
        """
        Get input value from GenAI semantic convention events.

        GenAI semantic convention events for LLM messages:
        - gen_ai.system.message
        - gen_ai.user.message
        - gen_ai.assistant.message (including `tool_calls`)
        - gen_ai.tool.message

        Args:
            events: List of span events
            attributes: Span attributes (unused)

        Returns:
            JSON-serialized list of input messages or None if not found
        """
        messages = []

        for event in events:
            event_name = event.get("name", "")
            event_attrs = event.get("attributes", {})

            if event_name == "gen_ai.system.message":
                if content := event_attrs.get("content"):
                    messages.append({"role": "system", "content": self._decode_json_value(content)})

            elif event_name == "gen_ai.user.message":
                if content := event_attrs.get("content"):
                    messages.append({"role": "user", "content": self._decode_json_value(content)})

            elif event_name == "gen_ai.assistant.message":
                content = event_attrs.get("content")
                tool_calls = self._get_tool_calls(event_attrs)
                if content or tool_calls:
                    message = {"role": "assistant", "content": self._decode_json_value(content)}
                    if tool_calls:
                        message["tool_calls"] = tool_calls
                    messages.append(message)

            elif event_name == "gen_ai.tool.message":
                if content := event_attrs.get("content"):
                    message = {"role": "tool", "content": self._decode_json_value(content)}
                    if tool_call_id := event_attrs.get("id"):
                        message["tool_call_id"] = self._decode_json_value(tool_call_id)
                    messages.append(message)

        return json.dumps(messages) if messages else None

    def get_output_value_from_events(
        self, events: list[dict[str, Any]], attributes: dict[str, Any] | None = None
    ) -> Any:
        """
        Get output value from GenAI semantic convention events.

        GenAI semantic convention events for LLM responses:
        - gen_ai.choice

        Args:
            events: List of span events
            attributes: Span attributes (unused)

        Returns:
            JSON-serialized list of output messages or None if not found
        """
        messages = []

        for event in events:
            event_name = event.get("name", "")
            event_attrs = event.get("attributes", {})

            if event_name == "gen_ai.choice":
                # The deprecated spec nests the content and tool calls under `message`, while
                # some instrumentations put them directly on the event.
                body = self._decode_json_value(event_attrs.get("message"))
                if not isinstance(body, dict):
                    body = event_attrs
                content = body.get("content")
                tool_calls = self._get_tool_calls(body)
                if content or tool_calls:
                    role = body.get("role") or event_attrs.get("role", "assistant")
                    message = {
                        "role": self._decode_json_value(role),
                        "content": self._decode_json_value(content),
                    }
                    if tool_calls:
                        message["tool_calls"] = tool_calls
                    if finish_reason := event_attrs.get("finish_reason"):
                        message["finish_reason"] = self._decode_json_value(finish_reason)
                    messages.append(message)

        return json.dumps(messages) if messages else None
