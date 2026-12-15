"""
Translation utilities for GenAI (Generic AI) semantic conventions.

Reference: https://opentelemetry.io/docs/specs/semconv/registry/attributes/gen-ai/
"""

import json
from typing import Any

from mlflow.entities.span import SpanType
from mlflow.tracing.constant import GenAiSemconvKey
from mlflow.tracing.otel.translation.base import OtelSchemaTranslator
from mlflow.tracing.utils import dump_span_attribute_value


class GenAiTranslator(OtelSchemaTranslator):
    """
    Translator for GenAI semantic conventions.

    Note: GenAI semantic conventions don't define a total_tokens field,
    so TOTAL_TOKEN_KEY is left as None (inherited from base).
    """

    # OpenTelemetry GenAI semantic conventions span kind attribute key
    # Reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/#inference
    SPAN_KIND_ATTRIBUTE_KEY = GenAiSemconvKey.OPERATION_NAME

    # Mapping from OpenTelemetry GenAI semantic conventions span kinds to MLflow span types
    SPAN_KIND_TO_MLFLOW_TYPE = {
        "chat": SpanType.CHAT_MODEL,
        "create_agent": SpanType.AGENT,
        "create_memory": SpanType.MEMORY,
        "create_memory_store": SpanType.MEMORY,
        "delete_memory": SpanType.MEMORY,
        "delete_memory_store": SpanType.MEMORY,
        "embeddings": SpanType.EMBEDDING,
        "execute_tool": SpanType.TOOL,
        "fetch_response": SpanType.TASK,
        "generate_content": SpanType.LLM,
        "invoke_agent": SpanType.AGENT,
        "invoke_runner": SpanType.CHAIN,
        "invoke_workflow": SpanType.WORKFLOW,
        "plan": SpanType.TASK,
        "realtime_inference": SpanType.CHAT_MODEL,
        "response": SpanType.LLM,
        "retrieval": SpanType.RETRIEVER,
        "search_memory": SpanType.MEMORY,
        "text_completion": SpanType.LLM,
        "update_memory": SpanType.MEMORY,
        "upsert_memory": SpanType.MEMORY,
        "user_speech": SpanType.TASK,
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
    INPUT_VALUE_KEYS = ["gen_ai.input.messages", "gen_ai.tool.call.arguments"]
    OUTPUT_VALUE_KEYS = ["gen_ai.output.messages", "gen_ai.tool.call.result"]

    # Model name attribute keys from OTEL GenAI semantic conventions
    # Reference: https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/
    MODEL_NAME_KEYS = ["gen_ai.response.model", "gen_ai.request.model"]
    LLM_PROVIDER_KEY = "gen_ai.provider.name"
    TOOL_DEFINITION_KEYS = ["gen_ai.tool.definitions"]

    def get_input_value(self, attributes: dict[str, Any]) -> Any:
        if (query := attributes.get(GenAiSemconvKey.RETRIEVAL_QUERY_TEXT)) is not None:
            operation = attributes.get(self.SPAN_KIND_ATTRIBUTE_KEY)
            if self._try_decode_if_json(operation) == "retrieval":
                # OTLP ingestion keeps strings containing JSON objects and arrays verbatim.
                # Encode the original text so the span input is decoded as a string.
                if isinstance(query, str) and isinstance(
                    self._try_decode_if_json(query), (dict, list)
                ):
                    return dump_span_attribute_value(query)
                return query
        return super().get_input_value(attributes)

    def get_output_value(self, attributes: dict[str, Any]) -> Any:
        if (documents := attributes.get(GenAiSemconvKey.RETRIEVAL_DOCUMENTS)) is not None:
            operation = attributes.get(self.SPAN_KIND_ATTRIBUTE_KEY)
            if self._try_decode_if_json(operation) == "retrieval":
                return documents
        return super().get_output_value(attributes)

    def get_model_provider(self, attributes: dict[str, Any]) -> str | None:
        provider = super().get_model_provider(attributes)
        return "mistral" if provider == "mistral_ai" else provider

    def get_cache_creation_input_tokens(self, attributes: dict[str, Any]) -> int | None:
        if (value := super().get_cache_creation_input_tokens(attributes)) is not None:
            return value
        return attributes.get(self._LEGACY_CACHE_CREATION_INPUT_TOKEN_KEY)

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
        - gen_ai.assistant.message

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
                if content := event_attrs.get("content"):
                    messages.append({
                        "role": "assistant",
                        "content": self._decode_json_value(content),
                    })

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
                if content := event_attrs.get("content"):
                    role = event_attrs.get("role", "assistant")
                    messages.append({
                        "role": self._decode_json_value(role),
                        "content": self._decode_json_value(content),
                    })

        return json.dumps(messages) if messages else None
