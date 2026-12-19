"""
Utilities for translating OTEL span attributes to MLflow span format.

This module provides functions to translate span attributes from various
OTEL semantic conventions (OpenInference, Traceloop, GenAI) to MLflow span types.
It uses modular translator classes for each OTEL schema for better organization
and performance.
"""

import json
import logging
import math
from collections.abc import Callable, Mapping
from typing import Any

from mlflow.entities.span import Span, SpanType
from mlflow.tracing.constant import CostKey, SpanAttributeKey, TokenUsageKey
from mlflow.tracing.otel.translation.base import OtelSchemaTranslator
from mlflow.tracing.otel.translation.claude_code import ClaudeCodeTranslator
from mlflow.tracing.otel.translation.gemini_cli import GeminiCliTranslator
from mlflow.tracing.otel.translation.genai_semconv import GenAiTranslator
from mlflow.tracing.otel.translation.google_adk import GoogleADKTranslator
from mlflow.tracing.otel.translation.laminar import LaminarTranslator
from mlflow.tracing.otel.translation.langfuse import LangfuseTranslator
from mlflow.tracing.otel.translation.livekit import LiveKitTranslator
from mlflow.tracing.otel.translation.open_inference import OpenInferenceTranslator
from mlflow.tracing.otel.translation.spring_ai import SpringAiTranslator
from mlflow.tracing.otel.translation.traceloop import TraceloopTranslator
from mlflow.tracing.otel.translation.vercel_ai import VercelAITranslator
from mlflow.tracing.otel.translation.voltagent import VoltAgentTranslator
from mlflow.tracing.utils import (
    calculate_cost_by_model_and_token_usage,
    dump_span_attribute_value,
    try_json_loads,
)

_logger = logging.getLogger(__name__)

_GENAI_TRANSLATOR = GenAiTranslator()

_TRANSLATORS: list[OtelSchemaTranslator] = [
    OpenInferenceTranslator(),
    GeminiCliTranslator(),
    ClaudeCodeTranslator(),
    _GENAI_TRANSLATOR,
    SpringAiTranslator(),
    TraceloopTranslator(),
    GoogleADKTranslator(),
    VercelAITranslator(),
    VoltAgentTranslator(),
    LiveKitTranslator(),
    LaminarTranslator(),
    LangfuseTranslator(),
]

# Event-based translators (for frameworks that use events for input/output)
_EVENT_TRANSLATORS = [
    SpringAiTranslator(),
    LiveKitTranslator(),
    ClaudeCodeTranslator(),
]


# Reference: https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/gen-ai-events.md
_GENAI_OPERATION_DETAILS_EVENT = "gen_ai.client.inference.operation.details"


def _get_operation_details(events: list[dict[str, Any]]) -> Mapping[str, Any]:
    """
    GenAI senders can record content and request details on the
    `gen_ai.client.inference.operation.details` event instead of the span attributes.
    """
    return next(
        (
            event["attributes"]
            for event in events
            if event.get("name") == _GENAI_OPERATION_DETAILS_EVENT and event.get("attributes")
        ),
        {},
    )


def _span_then_details(
    getter: Callable[[Mapping[str, Any]], Any],
    attributes: Mapping[str, Any],
    details: Mapping[str, Any],
) -> Any:
    # Each getter reads one field group (model, usage, ...), so the span wins per group: a span's
    # `request.model` is never replaced by the event's `response.model`, and usage is never
    # mixed from the two.
    return getter(attributes) or (getter(details) if details else None)


def _get_input_value_with_details(
    attributes: Mapping[str, Any], events: list[dict[str, Any]], details: Mapping[str, Any]
) -> Any:
    if value := _get_input_value(attributes, events):
        return value
    if details:
        # Senders may put the system instructions on the span and the messages on the event.
        system_key = GenAiTranslator.SYSTEM_INSTRUCTIONS_KEY
        if system_key not in details and system_key in attributes:
            details = {**details, system_key: attributes[system_key]}
        if value := _get_input_value(details):
            return value
    if value := _get_legacy_value(GenAiTranslator.LEGACY_INPUT_VALUE_KEYS, attributes, details):
        return value
    # System instructions alone are the last resort, so they never hide other inputs.
    return _GENAI_TRANSLATOR.get_system_instructions_input(
        attributes
    ) or _GENAI_TRANSLATOR.get_system_instructions_input(details)


def _get_output_value_with_details(
    attributes: Mapping[str, Any], events: list[dict[str, Any]], details: Mapping[str, Any]
) -> Any:
    return (
        _get_output_value(attributes, events)
        or (_get_output_value(details) if details else None)
        or _get_legacy_value(GenAiTranslator.LEGACY_OUTPUT_VALUE_KEYS, attributes, details)
    )


def _get_legacy_value(
    keys: list[str], attributes: Mapping[str, Any], details: Mapping[str, Any]
) -> Any:
    return _GENAI_TRANSLATOR.get_attribute_value(
        attributes, keys
    ) or _GENAI_TRANSLATOR.get_attribute_value(details, keys)


def translate_span_when_storing(span: Span) -> dict[str, Any]:
    """
    Apply attributes translations to a span's dictionary when storing.

    Supported translations:
    - Token usage attributes from various OTEL schemas
    - Inputs and outputs attributes from various OTEL schemas (including from events)
    - Message format for chat UI rendering

    These attributes translation need to happen when storing spans because we need
    to update TraceInfo accordingly.

    Args:
        span: Span object

    Returns:
        Translated span dictionary
    """
    span_dict = span.to_dict()
    attributes = span_dict.get("attributes", {})
    events = span_dict.get("events", [])
    details = _get_operation_details(events)

    # Override UNKNOWN (the LiveSpan default) with the translator-determined type.
    span_type_raw = attributes.get(SpanAttributeKey.SPAN_TYPE)
    span_type = try_json_loads(span_type_raw) if span_type_raw else None
    if span_type in (None, SpanType.UNKNOWN) and (
        mlflow_type := _span_then_details(translate_span_type_from_otel, attributes, details)
    ):
        span_type = mlflow_type
        attributes[SpanAttributeKey.SPAN_TYPE] = dump_span_attribute_value(mlflow_type)

    # Translate inputs and outputs (check both attributes and events)
    if SpanAttributeKey.INPUTS not in attributes and (
        input_value := _get_input_value_with_details(attributes, events, details)
    ):
        attributes[SpanAttributeKey.INPUTS] = input_value

    if SpanAttributeKey.OUTPUTS not in attributes and (
        output_value := _get_output_value_with_details(attributes, events, details)
    ):
        attributes[SpanAttributeKey.OUTPUTS] = output_value

    # Translate token usage
    if SpanAttributeKey.CHAT_USAGE not in attributes and (
        token_usage := _span_then_details(_get_token_usage, attributes, details)
    ):
        attributes[SpanAttributeKey.CHAT_USAGE] = dump_span_attribute_value(token_usage)

    # Set message format for chat UI rendering
    if SpanAttributeKey.MESSAGE_FORMAT not in attributes and (
        message_format := _span_then_details(_get_message_format, attributes, details)
    ):
        attributes[SpanAttributeKey.MESSAGE_FORMAT] = dump_span_attribute_value(message_format)

    # Translate tool definitions for chat UI rendering
    if SpanAttributeKey.CHAT_TOOLS not in attributes and (
        tools := _span_then_details(_get_tool_definitions, attributes, details)
    ):
        attributes[SpanAttributeKey.CHAT_TOOLS] = tools

    # Extract and normalize model name from various sources
    if SpanAttributeKey.MODEL not in attributes and (
        model_name := _span_then_details(_get_model_name, attributes, details)
    ):
        attributes[SpanAttributeKey.MODEL] = dump_span_attribute_value(model_name)

    if SpanAttributeKey.MODEL_PROVIDER not in attributes and (
        model_provider := _span_then_details(_get_model_provider, attributes, details)
    ):
        attributes[SpanAttributeKey.MODEL_PROVIDER] = dump_span_attribute_value(model_provider)

    # A cost reported by the sender wins over the one computed from token usage and the model.
    if SpanAttributeKey.LLM_COST not in attributes and (
        (cost := _get_sender_cost(attributes)) or (cost := _get_sender_cost(details))
    ):
        attributes[SpanAttributeKey.LLM_COST] = dump_span_attribute_value(cost)

    # Calculate cost if both token usage and model are available. Agent spans are skipped:
    # their usage is a rollup of the run (possibly several models, no cache breakdown), and a
    # priced agent span would hide its LLM call spans when the trace cost is aggregated.
    if (
        SpanAttributeKey.LLM_COST not in attributes
        and span_type != SpanType.AGENT
        and SpanAttributeKey.CHAT_USAGE in attributes
        and SpanAttributeKey.MODEL in attributes
    ):
        try:
            token_usage = json.loads(attributes[SpanAttributeKey.CHAT_USAGE])
            model_name = json.loads(attributes[SpanAttributeKey.MODEL])
            model_provider = (
                json.loads(attributes[SpanAttributeKey.MODEL_PROVIDER])
                if SpanAttributeKey.MODEL_PROVIDER in attributes
                else None
            )
            region = try_json_loads(attributes.get(SpanAttributeKey.MODEL_REGION))
            region_kwargs = {"model_region": region} if region else {}
            if cost := calculate_cost_by_model_and_token_usage(
                model_name, token_usage, model_provider, **region_kwargs
            ):
                attributes[SpanAttributeKey.LLM_COST] = dump_span_attribute_value(cost)
        except Exception:
            _logger.debug("Failed to calculate cost during OTEL translation", exc_info=True)

    span_dict["attributes"] = attributes
    return span_dict


def _parse_int_attribute(value: Any) -> int | None:
    """
    Parse an attribute value as an integer.

    Handles both native Python types and JSON-encoded strings (from OTLP).
    For example, both 26 and '"26"' should return 26.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        # Try to parse as JSON first (handles '"26"' -> "26" -> 26)
        try:
            parsed = json.loads(value)
            if isinstance(parsed, int):
                return parsed
            if isinstance(parsed, str):
                return int(parsed)
        except (json.JSONDecodeError, ValueError):
            pass
        # Try direct int conversion
        try:
            return int(value)
        except ValueError:
            pass
    return None


def _get_token_usage(attributes: dict[str, Any]) -> dict[str, Any]:
    """
    Get token usage from various OTEL semantic conventions.
    """
    for translator in _TRANSLATORS:
        input_tokens = _parse_int_attribute(translator.get_input_tokens(attributes))
        output_tokens = _parse_int_attribute(translator.get_output_tokens(attributes))
        total_tokens = _parse_int_attribute(translator.get_total_tokens(attributes))

        # Calculate total tokens if not provided but both input and output are available
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens

        if input_tokens is not None or output_tokens is not None or total_tokens is not None:
            usage = {}
            if input_tokens is not None:
                usage[TokenUsageKey.INPUT_TOKENS] = input_tokens
            if output_tokens is not None:
                usage[TokenUsageKey.OUTPUT_TOKENS] = output_tokens
            if total_tokens is not None:
                usage[TokenUsageKey.TOTAL_TOKENS] = total_tokens

            cache_read = _parse_int_attribute(translator.get_cache_read_input_tokens(attributes))
            if cache_read is not None:
                usage[TokenUsageKey.CACHE_READ_INPUT_TOKENS] = cache_read

            cache_creation = _parse_int_attribute(
                translator.get_cache_creation_input_tokens(attributes)
            )
            if cache_creation is not None:
                usage[TokenUsageKey.CACHE_CREATION_INPUT_TOKENS] = cache_creation

            return usage | _get_usage_details(attributes)


def _get_usage_details(attributes: Mapping[str, Any]) -> dict[str, int]:
    return {
        key.removeprefix("gen_ai.usage.").replace(".", "_"): value
        for key in GenAiTranslator.USAGE_DETAIL_KEYS
        if (value := _parse_int_attribute(attributes.get(key))) is not None
    }


def _get_sender_cost(attributes: Mapping[str, Any]) -> dict[str, float] | None:
    # OTLP values arrive JSON-encoded, and some senders send the number as a string.
    cost = try_json_loads(attributes.get(GenAiTranslator.COST_KEY))
    if isinstance(cost, bool) or not isinstance(cost, (int, float, str)):
        return None
    try:
        cost = float(cost)
    except ValueError:
        return None
    return {CostKey.TOTAL_COST: cost} if math.isfinite(cost) and cost >= 0 else None


def _get_input_value(attributes: dict[str, Any], events: list[dict[str, Any]] | None = None) -> Any:
    """
    Get input value from various OTEL semantic conventions.

    Checks both span attributes and events (for frameworks like Spring AI
    that store prompt content in events).

    Args:
        attributes: Dictionary of span attributes
        events: Optional list of span events

    Returns:
        Input value or None if not found
    """
    # First check attributes
    for translator in _TRANSLATORS:
        if value := translator.get_input_value(attributes):
            return value

    # Then check events for frameworks that use event-based input/output
    if events:
        for translator in _EVENT_TRANSLATORS:
            if hasattr(translator, "get_input_value_from_events"):
                if value := translator.get_input_value_from_events(events, attributes):
                    return value


def _get_output_value(
    attributes: dict[str, Any], events: list[dict[str, Any]] | None = None
) -> Any:
    """
    Get output value from various OTEL semantic conventions.

    Checks both span attributes and events (for frameworks like Spring AI
    that store completion content in events).

    Args:
        attributes: Dictionary of span attributes
        events: Optional list of span events

    Returns:
        Output value or None if not found
    """
    # First check attributes
    for translator in _TRANSLATORS:
        if value := translator.get_output_value(attributes):
            return value

    # Then check events for frameworks that use event-based input/output
    if events:
        for translator in _EVENT_TRANSLATORS:
            if hasattr(translator, "get_output_value_from_events"):
                if value := translator.get_output_value_from_events(events, attributes):
                    return value


def _get_message_format(attributes: dict[str, Any]) -> str | None:
    """
    Get message format from span attributes for chat UI rendering.

    Args:
        attributes: Dictionary of span attributes

    Returns:
        Message format string or None if not found
    """
    for translator in _TRANSLATORS:
        if message_format := translator.get_message_format(attributes):
            return message_format
    return None


def _get_tool_definitions(attributes: dict[str, Any]) -> Any:
    for translator in _TRANSLATORS:
        if value := translator.get_tool_definitions(attributes):
            return value
    return None


def _get_model_name(attributes: dict[str, Any]) -> str | None:
    """
    Get model name from span attributes.

    Args:
        attributes: Dictionary of span attributes

    Returns:
        Model name or None if not found
    """
    for translator in _TRANSLATORS:
        if model_name := translator.get_model_name(attributes):
            return model_name

    # Check inputs for model field
    if inputs := attributes.get(SpanAttributeKey.INPUTS):
        try:
            if isinstance(inputs, str):
                inputs = json.loads(inputs)
            if isinstance(inputs, dict) and (model := inputs.get("model")):
                return model if isinstance(model, str) else None
        except Exception:
            _logger.debug("Failed to parse inputs for model name", exc_info=True)

    # Check outputs for model field
    if outputs := attributes.get(SpanAttributeKey.OUTPUTS):
        try:
            if isinstance(outputs, str):
                outputs = json.loads(outputs)
            if isinstance(outputs, dict) and (model := outputs.get("model")):
                return model if isinstance(model, str) else None
        except Exception:
            _logger.debug("Failed to parse outputs for model name", exc_info=True)

    return None


def _get_model_provider(attributes: dict[str, Any]) -> str | None:
    """
    Get model provider from span attributes.

    Args:
        attributes: Dictionary of span attributes

    Returns:
        model provider or None if not found
    """
    for translator in _TRANSLATORS:
        if model_provider := translator.get_model_provider(attributes):
            return model_provider
    return None


def translate_span_type_from_otel(attributes: dict[str, Any]) -> str | None:
    """
    Translate OTEL span kind attributes to MLflow span type.

    This function checks for span kind attributes from various OTEL semantic
    conventions (OpenInference, Traceloop) and maps them to MLflow span types.

    Args:
        attributes: Dictionary of span attributes

    Returns:
        MLflow span type string or None if no mapping found
    """
    for translator in _TRANSLATORS:
        if mlflow_type := translator.translate_span_type(attributes):
            return mlflow_type


def translate_loaded_span(span_dict: dict[str, Any]) -> dict[str, Any]:
    """
    Apply attributes translations to a span dictionary when loading.

    Supported translations:
    - OTEL span kind attributes

    Args:
        span_dict: Span dictionary (will be modified in-place)

    Returns:
        Modified span dictionary
    """
    translate_loaded_span_with_status(span_dict)
    return span_dict


def translate_loaded_span_with_status(span_dict: dict[str, Any]) -> bool:
    """
    Apply load-time span translations and report whether the dict changed.

    Returns:
        True if ``span_dict`` was modified, False otherwise.
    """
    attributes = span_dict.get("attributes")
    created_attributes = attributes is None
    if created_attributes:
        attributes = {}

    modified = False
    try:
        if current_raw := attributes.get(SpanAttributeKey.SPAN_TYPE):
            current_type = try_json_loads(current_raw)
        else:
            current_type = None
        if current_type in (None, SpanType.UNKNOWN):
            if mlflow_type := translate_span_type_from_otel(attributes):
                attributes[SpanAttributeKey.SPAN_TYPE] = dump_span_attribute_value(mlflow_type)
                modified = True
    except Exception:
        _logger.debug("Failed to translate span type", exc_info=True)

    # Avoid injecting an empty attributes object when nothing changed so stored
    # JSON can be passed through unchanged for artifact responses.
    if modified or not created_attributes:
        span_dict["attributes"] = attributes
    return modified


def update_token_usage(
    current_token_usage: str | dict[str, Any], new_token_usage: str | dict[str, Any]
) -> str | dict[str, Any]:
    """
    Update current token usage in-place by adding the new token usage.

    Args:
        current_token_usage: Current token usage, dictionary or JSON string
        new_token_usage: New token usage, dictionary or JSON string

    Returns:
        Updated token usage dictionary or JSON string
    """
    try:
        if isinstance(current_token_usage, str):
            current_token_usage = json.loads(current_token_usage) or {}
        if isinstance(new_token_usage, str):
            new_token_usage = json.loads(new_token_usage) or {}
        if new_token_usage:
            for key in TokenUsageKey.all_keys():
                if key in new_token_usage or key in current_token_usage:
                    current_token_usage[key] = current_token_usage.get(
                        key, 0
                    ) + new_token_usage.get(key, 0)
    except Exception:
        _logger.debug(
            f"Failed to update token usage with current_token_usage: {current_token_usage}, "
            f"new_token_usage: {new_token_usage}",
            exc_info=True,
        )

    return current_token_usage


def update_cost(
    current_cost: str | dict[str, Any], new_cost: str | dict[str, Any]
) -> str | dict[str, Any]:
    """
    Update current cost in-place by adding the new cost.

    Args:
        current_cost: Current cost, dictionary or JSON string
        new_cost: New cost, dictionary or JSON string

    Returns:
        Updated cost dictionary or JSON string
    """
    try:
        if isinstance(current_cost, str):
            current_cost = json.loads(current_cost) or {}
        if isinstance(new_cost, str):
            new_cost = json.loads(new_cost) or {}
        if new_cost:
            for key in [
                CostKey.INPUT_COST,
                CostKey.OUTPUT_COST,
                CostKey.TOTAL_COST,
            ]:
                current_cost[key] = current_cost.get(key, 0.0) + new_cost.get(key, 0.0)
    except Exception:
        _logger.debug(
            f"Failed to update cost with current_cost: {current_cost}, new_cost: {new_cost}",
            exc_info=True,
        )

    return current_cost
