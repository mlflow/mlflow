from __future__ import annotations

from typing import Any

from pydantic import BaseModel

# Keywords whose values are literal data, not schemas.
_JSON_SCHEMA_LITERAL_KEYWORDS = {"enum", "const", "examples", "default"}

_JSON_SCHEMA_MAP_KEYWORDS = {
    "$defs",
    "definitions",
    "dependencies",
    "dependentSchemas",
    "patternProperties",
    "properties",
}


def serialize_messages_to_prompts(
    messages: list[Any],
) -> tuple[str, str | None]:
    """
    Serialize messages to user_prompt and system_prompt strings.

    Handles both litellm Message objects and message dicts with 'role' and 'content' keys.
    This is needed because call_chat_completions only accepts string prompts.

    Args:
        messages: List of message objects or dicts.

    Returns:
        Tuple of (user_prompt, system_prompt). system_prompt may be None.
    """
    system_prompt = None
    user_parts = []

    for msg in messages:
        # Handle both object attributes and dict keys
        if isinstance(msg, dict):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            tool_calls = msg.get("tool_calls")
            name = msg.get("name")
        else:
            role = getattr(msg, "role", "user")
            content = getattr(msg, "content", "")
            tool_calls = getattr(msg, "tool_calls", None)
            name = getattr(msg, "name", None)

        if role == "system":
            system_prompt = content
        elif role == "user":
            user_parts.append(content)
        elif role == "assistant":
            if tool_calls:
                user_parts.append("Assistant: [Called tools]")
            elif content:
                user_parts.append(f"Assistant: {content}")
        elif role == "tool":
            if name:
                user_parts.append(f"Tool {name}: {content}")
            else:
                user_parts.append(f"tool: {content}")
        else:
            user_parts.append(f"{role}: {content}")

    user_prompt = "\n\n".join(user_parts)
    return user_prompt, system_prompt


# Backwards compatibility aliases
def serialize_messages_to_databricks_prompts(
    messages: list[Any],
) -> tuple[str, str | None]:
    return serialize_messages_to_prompts(messages)


def serialize_chat_messages_to_prompts(
    messages: list[dict[str, Any]],
) -> tuple[str, str | None]:
    return serialize_messages_to_prompts(messages)


def _enforce_strict_json_schema(node: Any) -> None:
    """Recursively set ``additionalProperties: false`` on every object schema.

    OpenAI's strict structured output API (used by the MLflow AI Gateway and the
    ``openai``/``azure`` providers) rejects a ``json_schema`` response format
    unless every object - including those nested under ``$defs``, ``properties``,
    array ``items``, or combinators like ``anyOf`` - declares
    ``additionalProperties: false``. Pydantic's ``model_json_schema()`` does not
    emit this field, so we add it in place before sending the request. Strict mode
    also requires every property in ``required`` and rejects ``default``.

    An object node is detected by the presence of ``properties``. Free-form
    dicts (``dict[str, X]``) emit ``type: object`` with a schema-valued
    ``additionalProperties`` and no ``properties``; those are left untouched so
    their value schema is preserved.
    """
    if isinstance(node, list):
        for item in node:
            _enforce_strict_json_schema(item)
        return
    if not isinstance(node, dict):
        return
    if "$ref" in node:
        # OpenAI strict mode rejects sibling keywords alongside a $ref.
        ref = node["$ref"]
        node.clear()
        node["$ref"] = ref
        return

    if "properties" in node:
        node["additionalProperties"] = False
        # Strict mode also requires every property to be listed in ``required``; optional
        # fields stay optional through their ``anyOf`` null branch.
        node["required"] = list(node["properties"])
    node.pop("default", None)

    for key, value in node.items():
        if key in _JSON_SCHEMA_LITERAL_KEYWORDS:
            # Literal data, not schemas; rewriting it would change the values.
            continue
        if key in _JSON_SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            # These values are name-to-schema maps, not schema nodes themselves.
            for schema in value.values():
                _enforce_strict_json_schema(schema)
        else:
            _enforce_strict_json_schema(value)


def pydantic_to_response_format(cls: type[BaseModel]) -> dict[str, Any]:
    schema = cls.model_json_schema()
    _enforce_strict_json_schema(schema)
    return {
        "type": "json_schema",
        "json_schema": {
            "name": cls.__name__,
            "schema": schema,
            "strict": True,
        },
    }
