"""
Translator for Gemini CLI OTEL spans.

Gemini CLI (google-gemini/gemini-cli) emits OTLP traces using `gen_ai.operation.name`
for span kind (same key as the GenAI semantic conventions), but with its own operation
names that don't match the standard GenAI values.  This translator maps those
Gemini-specific names to MLflow span types.

Gemini CLI operation names:
- ``llm_call``            → LLM span
- ``tool_call``           → TOOL span
- ``agent_call``          → AGENT span
- ``user_prompt``         → (no MLflow equivalent, left as UNKNOWN)
- ``system_prompt``       → (no MLflow equivalent, left as UNKNOWN)
- ``schedule_tool_calls`` → (no MLflow equivalent, left as UNKNOWN)

Additionally, this translator wraps ``gen_ai.input.messages`` and
``gen_ai.output.messages`` into the Gemini SDK format so the MLflow UI's
existing Gemini chat renderer can display them correctly:
- inputs  → ``{"contents": [...]}``
- outputs → ``{"candidates": [{"content": ...}]}``

References:
- Gemini CLI telemetry: github.com/google-gemini/gemini-cli/blob/main/docs/cli/telemetry.md
- Gemini CLI OTLP source: github.com/google-gemini/gemini-cli packages/core/src/telemetry/sdk.ts
"""

import json
from typing import Any

from mlflow.entities.span import SpanType
from mlflow.tracing.constant import GenAiSemconvKey, SpanAttributeKey
from mlflow.tracing.otel.translation.genai_semconv import GenAiTranslator

_GEMINI_CLI_AGENT_NAME = "gemini-cli"
_GEMINI_CLI_AGENT_NAMES = {_GEMINI_CLI_AGENT_NAME, json.dumps(_GEMINI_CLI_AGENT_NAME)}

_GEMINI_OPERATION_NAME_TO_MLFLOW_TYPE: dict[str, str] = {
    "llm_call": SpanType.LLM,
    "tool_call": SpanType.TOOL,
    "agent_call": SpanType.AGENT,
}
_OPERATION_NAMES = {
    value: name
    for name in (
        GenAiTranslator.SPAN_KIND_TO_MLFLOW_TYPE.keys()
        | _GEMINI_OPERATION_NAME_TO_MLFLOW_TYPE.keys()
        | {"user_prompt", "system_prompt", "schedule_tool_calls"}
    )
    for value in (name, json.dumps(name))
}

# Message format identifier that tells the MLflow UI to use the Gemini
# chat renderer (mlflow/server/js chat-utils/gemini.ts).
_MESSAGE_FORMAT = "gemini"


class GeminiCliTranslator(GenAiTranslator):
    """
    Translator for Gemini CLI OTEL spans.

    Extends GenAiTranslator to reuse token-usage and model-name handling. The generic
    translator maps standard operation names to span types. Gemini SDK messages use
    the Gemini chat format regardless of which operation name the CLI sends.
    """

    SPAN_KIND_TO_MLFLOW_TYPE = _GEMINI_OPERATION_NAME_TO_MLFLOW_TYPE

    def _get_gemini_cli_operation(self, attributes: dict[str, Any]) -> tuple[bool, str | None]:
        """Return whether the span uses Gemini CLI conventions and its optional operation."""
        agent_name = attributes.get(GenAiSemconvKey.AGENT_NAME)
        if not isinstance(agent_name, str) or (
            agent_name not in _GEMINI_CLI_AGENT_NAMES
            and self._try_decode_if_json(agent_name) != _GEMINI_CLI_AGENT_NAME
        ):
            return False, None
        operation = attributes.get(self.SPAN_KIND_ATTRIBUTE_KEY)
        if isinstance(operation, str):
            operation = _OPERATION_NAMES.get(operation) or self._try_decode_if_json(operation)
        elif (
            self._try_decode_if_json(attributes.get(SpanAttributeKey.SPAN_TYPE))
            == SpanType.WORKFLOW
        ):
            operation = "invoke_workflow"
        return True, operation if isinstance(operation, str) else None

    def translate_span_type(self, attributes: dict[str, Any]) -> str | None:
        is_gemini_cli, operation = self._get_gemini_cli_operation(attributes)
        if is_gemini_cli and operation is not None:
            return self.SPAN_KIND_TO_MLFLOW_TYPE.get(operation)
        return None

    def get_message_format(self, attributes: dict[str, Any]) -> str | None:
        is_gemini_cli, operation = self._get_gemini_cli_operation(attributes)
        if not is_gemini_cli:
            return None
        if operation not in GenAiTranslator.SPAN_KIND_TO_MLFLOW_TYPE or any(
            self._has_gemini_message_format(
                attributes[key] if key in attributes else get_value(attributes), wrapper_key
            )
            for key, get_value, wrapper_key in (
                (SpanAttributeKey.INPUTS, self.get_input_value, "contents"),
                (SpanAttributeKey.OUTPUTS, self.get_output_value, "candidates"),
            )
        ):
            return _MESSAGE_FORMAT
        return None

    def _has_gemini_message_format(self, value: Any, wrapper_key: str) -> bool:
        # A serialized wrapper starts with its format key, while standard GenAI messages
        # remain arrays.
        if isinstance(value, str):
            value = value.lstrip()
            if value.startswith(f'{{"{wrapper_key}":'):
                return True
            if not value.startswith("{"):
                return False
            value = self._try_decode_if_json(value)
        return isinstance(value, dict) and wrapper_key in value

    def get_input_value(self, attributes: dict[str, Any]) -> Any:
        """Wrap gen_ai.input.messages in Gemini SDK format {contents: [...]}.

        Gemini CLI sets gen_ai.input.messages as either:
        - A list of GeminiContent objects: [{role, parts}, ...]
        - A flat list of Gemini parts and strings
        - A plain string (for simple user prompts)

        For system_prompt spans, we rewrite role "user" → "system" so the
        Chat UI renders them with the correct role badge.
        """
        is_gemini_cli, operation = self._get_gemini_cli_operation(attributes)
        if not is_gemini_cli:
            return None
        if (
            operation == "retrieval"
            and attributes.get(GenAiSemconvKey.RETRIEVAL_QUERY_TEXT) is not None
        ):
            return None
        standard_operation = operation in GenAiTranslator.SPAN_KIND_TO_MLFLOW_TYPE
        if value := super().get_input_value(attributes):
            decoded = self._try_decode_if_json(value)
            if not standard_operation or self._is_gemini_messages(decoded, "contents"):
                return self._try_wrap_input(value, decoded, operation)
        return None

    def get_output_value(self, attributes: dict[str, Any]) -> Any:
        """Wrap gen_ai.output.messages in Gemini SDK format {candidates: [{content: ...}]}.

        Gemini CLI sets gen_ai.output.messages as a list of GeminiContent
        objects: [{role: "model", parts: [...]}, ...]

        The MLflow UI Gemini renderer (gemini.ts normalizeGeminiChatOutput)
        expects {candidates: [{content: {role, parts}}, ...]}.
        """
        is_gemini_cli, operation = self._get_gemini_cli_operation(attributes)
        if not is_gemini_cli:
            return None
        if (
            operation == "retrieval"
            and attributes.get(GenAiSemconvKey.RETRIEVAL_DOCUMENTS) is not None
        ):
            return None
        standard_operation = operation in GenAiTranslator.SPAN_KIND_TO_MLFLOW_TYPE
        if value := super().get_output_value(attributes):
            decoded = self._try_decode_if_json(value)
            if not standard_operation or self._is_gemini_messages(decoded, "candidates"):
                return self._try_wrap_output(value, decoded)
        return None

    def _is_gemini_messages(self, value: Any, wrapper_key: str) -> bool:
        if isinstance(value, dict):
            return wrapper_key in value
        if isinstance(value, str):
            return wrapper_key == "contents" and bool(value)
        if not isinstance(value, list):
            return False
        if wrapper_key == "contents" and any(
            isinstance(part, str) or self._is_gemini_part(part) for part in value
        ):
            return True

        has_parts = False
        for message in value:
            if not isinstance(message, dict):
                return False
            parts = message.get("parts")
            if parts is None and wrapper_key == "candidates":
                # Streaming chunks without content are skipped when wrapping output.
                continue
            if not isinstance(parts, list):
                return False
            for part in parts:
                if not self._is_gemini_part(part):
                    return False
                has_parts = True
        return has_parts

    @staticmethod
    def _is_gemini_part(part: Any) -> bool:
        match part:
            # Standard GenAI parts can carry extra fields alongside their required fields.
            case (
                {"type": "text", "content": str()}
                | {"type": "tool_call", "name": str()}
                | {"type": "tool_call_response", "response": _}
            ):
                return False
            case (
                {"text": str()}
                | {"function_call": dict()}
                | {"function_response": dict()}
                | {"inline_data": {"data": str(), "mime_type": str()}}
                | {"file_data": {"file_uri": str(), "mime_type": str()}}
            ):
                return True
            case _:
                return False

    @staticmethod
    def _try_wrap_input(value: Any, decoded: Any, operation: str | None) -> Any:
        # Already wrapped
        if isinstance(decoded, dict) and "contents" in decoded:
            return value
        # For system_prompt spans, Gemini CLI sets role="user" on the content
        # but the Chat UI should render it as "system". Rewrite the role so
        # the system prompt gets the correct role badge.
        if operation == "system_prompt" and isinstance(decoded, list):
            decoded = [
                {**item, "role": "system"}
                if isinstance(item, dict) and item.get("role") == "user"
                else item
                for item in decoded
            ]
        # List of GeminiContent or a plain string → wrap
        if isinstance(decoded, (list, str)):
            return json.dumps({"contents": decoded})
        return value

    @staticmethod
    def _try_wrap_output(value: Any, decoded: Any) -> Any:
        # Already wrapped
        if isinstance(decoded, dict) and "candidates" in decoded:
            return value
        # List of GeminiContent objects → merge all parts into a single candidate.
        # Gemini CLI emits one content object per streaming chunk/step, but the
        # UI expects a single candidate with all parts combined.
        if isinstance(decoded, list):
            all_parts = []
            for item in decoded:
                if isinstance(item, dict) and isinstance(item.get("parts"), list):
                    all_parts.extend(item["parts"])
            if all_parts:
                return json.dumps({
                    "candidates": [{"content": {"role": "model", "parts": all_parts}}]
                })
        return value
