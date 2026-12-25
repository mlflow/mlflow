"""
Rule-based routing for gateway endpoints.

A ``RULE_BASED`` endpoint puts its PRIMARY models into named routing groups. For each request,
the attributes in ``RoutingAttribute`` are read from the payload and the endpoint's rules are
evaluated in order; the first rule whose conditions all hold picks the group, and requests that
match no rule go to the default group.

Attributes are normalized across the payload formats the gateway accepts (OpenAI Chat
Completions and Responses, Anthropic Messages, Gemini generateContent, embeddings), so one rule
behaves the same regardless of which gateway route a client calls.
"""

from __future__ import annotations

import json
import logging
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol

from mlflow.entities.gateway_endpoint import (
    GatewayModelLinkageType,
    RoutingAttribute,
    RoutingCondition,
    RoutingConfig,
    RoutingOperator,
    RoutingStrategy,
)
from mlflow.exceptions import MlflowException

_logger = logging.getLogger(__name__)

# Rough characters-per-token ratio for English text with common BPE tokenizers. Routing only
# needs an order-of-magnitude size signal, so a provider-agnostic estimate is preferred over
# pulling in a tokenizer per provider.
_CHARS_PER_TOKEN = 4

MAX_ROUTING_RULES = 50
MAX_ROUTING_CONDITION_VALUES = 100
MAX_ROUTING_GROUP_NAME_LENGTH = 64

_NUMERIC_ATTRIBUTES = frozenset({
    RoutingAttribute.ESTIMATED_INPUT_TOKENS,
    RoutingAttribute.MESSAGE_COUNT,
    RoutingAttribute.MAX_OUTPUT_TOKENS,
})
_BOOLEAN_ATTRIBUTES = frozenset({
    RoutingAttribute.HAS_TOOLS,
    RoutingAttribute.HAS_IMAGES,
    RoutingAttribute.STREAM,
})
_STRING_ATTRIBUTES = frozenset({RoutingAttribute.RESPONSE_FORMAT})
_TEXT_ATTRIBUTES = frozenset({RoutingAttribute.LAST_USER_MESSAGE})

_NUMERIC_OPERATORS = frozenset({
    RoutingOperator.EQ,
    RoutingOperator.NE,
    RoutingOperator.GT,
    RoutingOperator.GTE,
    RoutingOperator.LT,
    RoutingOperator.LTE,
})
_EQUALITY_OPERATORS = frozenset({RoutingOperator.EQ, RoutingOperator.NE})
_LIST_OPERATORS = frozenset({RoutingOperator.IN, RoutingOperator.NOT_IN})

_SYSTEM_ROLES = frozenset({"system", "developer"})
_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image"})
_IMAGE_PART_KEYS = ("inline_data", "inlineData", "file_data", "fileData")

DEFAULT_RULE_NAME = "default"


@dataclass(frozen=True)
class RoutingDecision:
    group: str
    rule: str


# ---------------------------------------------------------------------------------------------
# Attribute extraction
# ---------------------------------------------------------------------------------------------


def _iter_parts(content: Any) -> Iterator[Any]:
    if isinstance(content, list):
        yield from content
    elif content is not None:
        yield content


def _part_text(part: Any) -> str | None:
    if isinstance(part, str):
        return part
    if isinstance(part, dict) and isinstance(part.get("text"), str):
        return part["text"]
    return None


def _is_image_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    return part.get("type") in _IMAGE_PART_TYPES or any(k in part for k in _IMAGE_PART_KEYS)


def _message_content(message: dict[str, Any]) -> Any:
    # OpenAI/Anthropic messages and Responses items use "content"; Gemini contents use "parts".
    return message["content"] if "content" in message else message.get("parts")


def _message_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if not isinstance(message, dict):
        return ""
    texts = (_part_text(p) for p in _iter_parts(_message_content(message)))
    return "\n".join(t for t in texts if t)


def _conversation(payload: dict[str, Any]) -> list[Any] | None:
    for key in ("messages", "contents"):
        if isinstance(payload.get(key), list):
            return payload[key]
    # OpenAI Responses: `input` is a string or a list of items. Embeddings also use `input`,
    # but those payloads never reach this function (see extract_routing_attributes).
    match payload.get("input"):
        case str() as text:
            return [{"role": "user", "content": text}]
        case list() as items:
            return items
    return None


def _system_texts(payload: dict[str, Any]) -> Iterator[str]:
    for key in ("system", "instructions", "systemInstruction", "system_instruction"):
        value = payload.get(key)
        if isinstance(value, str):
            yield value
        elif isinstance(value, dict):
            yield _message_text(value)
        elif isinstance(value, list):
            yield from (t for p in value if (t := _part_text(p)))


def _max_output_tokens(payload: dict[str, Any]) -> int | None:
    for key in ("max_tokens", "max_completion_tokens", "max_output_tokens"):
        if isinstance(payload.get(key), int):
            return payload[key]
    for config_key, field in (
        ("generationConfig", "maxOutputTokens"),
        ("generation_config", "max_output_tokens"),
    ):
        config = payload.get(config_key)
        if isinstance(config, dict) and isinstance(config.get(field), int):
            return config[field]
    return None


def _response_format(payload: dict[str, Any]) -> str | None:
    # OpenAI Chat Completions
    if isinstance(fmt := payload.get("response_format"), dict) and fmt.get("type"):
        return fmt["type"]
    # OpenAI Responses
    if isinstance(text := payload.get("text"), dict):
        if isinstance(fmt := text.get("format"), dict) and fmt.get("type"):
            return fmt["type"]
    # Gemini
    for config_key in ("generationConfig", "generation_config"):
        if isinstance(config := payload.get(config_key), dict):
            if config.get("responseSchema") or config.get("response_schema"):
                return "json_schema"
            mime = config.get("responseMimeType") or config.get("response_mime_type")
            if mime == "application/json":
                return "json_object"
    return None


def _estimate_tokens(texts: Iterable[str]) -> int:
    return math.ceil(sum(len(t) for t in texts) / _CHARS_PER_TOKEN)


def extract_routing_attributes(
    payload: dict[str, Any] | None,
    *,
    stream: bool | None = None,
    embeddings: bool = False,
) -> dict[RoutingAttribute, Any]:
    """
    Read routing attributes from a request payload.

    Attributes that the payload doesn't carry are left out of the returned dict, so conditions
    on them evaluate to False.

    Args:
        payload: Request body, as a dict, in any of the gateway's supported formats.
        stream: Overrides the ``stream`` flag for formats where streaming is chosen by the
            route rather than the body (Gemini ``streamGenerateContent``).
        embeddings: Whether the payload is an embeddings request. Only
            ``ESTIMATED_INPUT_TOKENS`` is extracted for embeddings.
    """
    if not isinstance(payload, dict):
        return {}

    if embeddings:
        inputs = payload.get("input")
        texts = [inputs] if isinstance(inputs, str) else inputs if isinstance(inputs, list) else []
        return {
            RoutingAttribute.ESTIMATED_INPUT_TOKENS: _estimate_tokens(
                t for t in texts if isinstance(t, str)
            )
        }

    attributes: dict[RoutingAttribute, Any] = {}
    texts = list(_system_texts(payload))
    if isinstance(payload.get("prompt"), str):
        texts.append(payload["prompt"])

    if (conversation := _conversation(payload)) is not None:
        has_images = False
        message_count = 0
        last_user_text = None
        for message in conversation:
            texts.append(_message_text(message))
            role = message.get("role") if isinstance(message, dict) else "user"
            if role not in _SYSTEM_ROLES:
                message_count += 1
            if role == "user" and (text := _message_text(message)):
                last_user_text = text
            if isinstance(message, dict):
                has_images = has_images or any(
                    _is_image_part(p) for p in _iter_parts(_message_content(message))
                )
        attributes[RoutingAttribute.MESSAGE_COUNT] = message_count
        attributes[RoutingAttribute.HAS_IMAGES] = has_images
        if last_user_text is not None:
            attributes[RoutingAttribute.LAST_USER_MESSAGE] = last_user_text

    tools = payload.get("tools") or payload.get("functions")
    attributes[RoutingAttribute.HAS_TOOLS] = bool(tools)
    if tools:
        texts.append(json.dumps(tools, default=str))

    attributes[RoutingAttribute.ESTIMATED_INPUT_TOKENS] = _estimate_tokens(texts)
    attributes[RoutingAttribute.STREAM] = (
        stream if stream is not None else payload.get("stream") is True
    )
    if (max_tokens := _max_output_tokens(payload)) is not None:
        attributes[RoutingAttribute.MAX_OUTPUT_TOKENS] = max_tokens
    if (response_format := _response_format(payload)) is not None:
        attributes[RoutingAttribute.RESPONSE_FORMAT] = response_format
    return attributes


# ---------------------------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------------------------


def _condition_holds(condition: RoutingCondition, attributes: dict[RoutingAttribute, Any]) -> bool:
    if condition.attribute not in attributes:
        return False
    actual = attributes[condition.attribute]
    match condition.operator:
        case RoutingOperator.EQ:
            return actual == _scalar_value(condition)
        case RoutingOperator.NE:
            return actual != _scalar_value(condition)
        case RoutingOperator.GT:
            return actual > condition.number_value
        case RoutingOperator.GTE:
            return actual >= condition.number_value
        case RoutingOperator.LT:
            return actual < condition.number_value
        case RoutingOperator.LTE:
            return actual <= condition.number_value
        case RoutingOperator.IN:
            return actual in condition.string_values
        case RoutingOperator.NOT_IN:
            return actual not in condition.string_values
        case RoutingOperator.CONTAINS_ANY:
            text = actual.lower()
            return any(value.lower() in text for value in condition.string_values)
    return False


def _scalar_value(condition: RoutingCondition) -> Any:
    if condition.attribute in _NUMERIC_ATTRIBUTES:
        return condition.number_value
    if condition.attribute in _BOOLEAN_ATTRIBUTES:
        return condition.bool_value
    return condition.string_value


def select_routing_group(
    routing_config: RoutingConfig,
    attributes: dict[RoutingAttribute, Any],
    available_groups: Iterable[str] | None = None,
) -> RoutingDecision:
    """
    Pick the routing group for a request.

    Args:
        routing_config: The endpoint's routing configuration.
        attributes: Attributes returned by :func:`extract_routing_attributes`.
        available_groups: Groups that currently have a usable model. Rules that route to any
            other group are skipped, so a group whose API keys were all removed doesn't fail
            requests that the default group could serve.
    """
    available = set(available_groups) if available_groups is not None else None
    for index, rule in enumerate(routing_config.rules):
        if available is not None and rule.route_to not in available:
            continue
        if all(_condition_holds(c, attributes) for c in rule.conditions):
            return RoutingDecision(group=rule.route_to, rule=rule.name or f"rule-{index}")
    return RoutingDecision(group=routing_config.default_group, rule=DEFAULT_RULE_NAME)


# ---------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------


class _ModelLinkage(Protocol):
    linkage_type: Any
    routing_group: str | None


def _invalid(message: str) -> MlflowException:
    return MlflowException.invalid_parameter_value(message)


def _linkage_type(model: _ModelLinkage) -> GatewayModelLinkageType:
    return GatewayModelLinkageType(model.linkage_type)


def _allowed_operators(attribute: RoutingAttribute) -> frozenset[RoutingOperator]:
    if attribute in _NUMERIC_ATTRIBUTES:
        return _NUMERIC_OPERATORS
    if attribute in _BOOLEAN_ATTRIBUTES:
        return _EQUALITY_OPERATORS
    if attribute in _STRING_ATTRIBUTES:
        return _EQUALITY_OPERATORS | _LIST_OPERATORS
    return frozenset({RoutingOperator.CONTAINS_ANY})


def _required_value_field(attribute: RoutingAttribute, operator: RoutingOperator) -> str:
    if attribute in _NUMERIC_ATTRIBUTES:
        return "number_value"
    if attribute in _BOOLEAN_ATTRIBUTES:
        return "bool_value"
    if operator in _EQUALITY_OPERATORS:
        return "string_value"
    return "string_values"


def _validate_condition(condition: RoutingCondition, location: str) -> None:
    attribute = condition.attribute
    operator = condition.operator
    if attribute is None or operator is None:
        raise _invalid(f"{location}: 'attribute' and 'operator' are required.")

    allowed = _allowed_operators(attribute)
    required = _required_value_field(attribute, operator)
    if operator not in allowed:
        names = ", ".join(sorted(o.value for o in allowed))
        raise _invalid(
            f"{location}: operator {operator.value} is not supported for attribute "
            f"{attribute.value}. Supported operators: {names}."
        )

    value_fields = ("number_value", "bool_value", "string_value", "string_values")
    set_fields = [f for f in value_fields if getattr(condition, f) is not None]
    if set_fields != [required]:
        raise _invalid(
            f"{location}: attribute {attribute.value} with operator {operator.value} requires "
            f"exactly one value field, '{required}'; got {set_fields or 'none'}."
        )

    if required == "number_value" and not math.isfinite(condition.number_value):
        raise _invalid(f"{location}: 'number_value' must be finite.")
    if required == "string_values":
        values = condition.string_values
        if not values or any(not isinstance(v, str) or not v for v in values):
            raise _invalid(f"{location}: 'string_values' must be a non-empty list of strings.")
        if len(values) > MAX_ROUTING_CONDITION_VALUES:
            raise _invalid(
                f"{location}: at most {MAX_ROUTING_CONDITION_VALUES} 'string_values' are allowed."
            )


def _validate_group_name(name: str | None, location: str) -> None:
    if not name or not isinstance(name, str):
        raise _invalid(f"{location}: routing group name must be a non-empty string.")
    if len(name) > MAX_ROUTING_GROUP_NAME_LENGTH:
        raise _invalid(
            f"{location}: routing group name must be at most "
            f"{MAX_ROUTING_GROUP_NAME_LENGTH} characters."
        )


def get_routing_groups(models: Iterable[_ModelLinkage]) -> dict[str, list[_ModelLinkage]]:
    """Group PRIMARY models by routing group, preserving their order."""
    groups: dict[str, list[_ModelLinkage]] = {}
    for model in models:
        if _linkage_type(model) == GatewayModelLinkageType.PRIMARY and model.routing_group:
            groups.setdefault(model.routing_group, []).append(model)
    return groups


def validate_routing(
    routing_strategy: RoutingStrategy | str | None,
    routing_config: RoutingConfig | None,
    models: list[_ModelLinkage],
) -> None:
    """
    Validate an endpoint's rule-based routing settings against its model linkages.

    Runs whenever the strategy, routing config or model linkages change, on the endpoint's
    resulting state.

    Raises:
        MlflowException: With ``INVALID_PARAMETER_VALUE`` if the settings are inconsistent.
    """
    is_rule_based = routing_strategy == RoutingStrategy.RULE_BASED

    if not is_rule_based:
        if routing_config is not None:
            raise _invalid("'routing_config' can only be set when routing_strategy is RULE_BASED.")
        if any(m.routing_group for m in models):
            raise _invalid(
                "'routing_group' can only be set on models when routing_strategy is RULE_BASED."
            )
        return

    if routing_config is None:
        raise _invalid("'routing_config' is required when routing_strategy is RULE_BASED.")

    for model in models:
        location = f"Model '{getattr(model, 'model_definition_id', '?')}'"
        if _linkage_type(model) == GatewayModelLinkageType.FALLBACK:
            if model.routing_group:
                raise _invalid(
                    f"{location}: FALLBACK models cannot have a 'routing_group'; the fallback "
                    "chain is shared by all routing groups."
                )
        else:
            _validate_group_name(model.routing_group, location)

    groups = get_routing_groups(models)
    if len(routing_config.rules) > MAX_ROUTING_RULES:
        raise _invalid(f"At most {MAX_ROUTING_RULES} routing rules are allowed.")

    _validate_group_name(routing_config.default_group, "'default_group'")
    if routing_config.default_group not in groups:
        raise _invalid(
            f"'default_group' '{routing_config.default_group}' has no PRIMARY models. "
            f"Routing groups: {sorted(groups)}."
        )

    rule_names = Counter(r.name for r in routing_config.rules if r.name)
    if duplicates := sorted(n for n, c in rule_names.items() if c > 1):
        raise _invalid(f"Routing rule names must be unique; duplicated: {duplicates}.")

    for index, rule in enumerate(routing_config.rules):
        location = f"Routing rule {rule.name or index!r}"
        if rule.name == DEFAULT_RULE_NAME:
            raise _invalid(f"{location}: the name '{DEFAULT_RULE_NAME}' is reserved.")
        _validate_group_name(rule.route_to, location)
        if rule.route_to not in groups:
            raise _invalid(
                f"{location}: 'route_to' '{rule.route_to}' has no PRIMARY models. "
                f"Routing groups: {sorted(groups)}."
            )
        if not rule.conditions:
            raise _invalid(
                f"{location}: at least one condition is required. Use 'default_group' to "
                "route requests that match no rule."
            )
        for c_index, condition in enumerate(rule.conditions):
            _validate_condition(condition, f"{location}, condition {c_index}")

    targeted = {routing_config.default_group} | {r.route_to for r in routing_config.rules}
    if unused := sorted(set(groups) - targeted):
        _logger.warning("Routing groups %s are not targeted by any routing rule.", unused)
