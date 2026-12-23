import json
from typing import Any

import pytest

from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.otel.translation import translate_span_when_storing

from tests.tracing.helper import create_otlp_ingested_span

_SYSTEM_PARTS = [{"type": "text", "content": "You are a weather bot."}]
_USER_MESSAGE = {"role": "user", "parts": [{"type": "text", "content": "Weather in Paris?"}]}
_PARAMETERS = {"type": "object", "properties": {"city": {"type": "string"}}}


def _translate(
    attributes: dict[str, Any], events: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    span = create_otlp_ingested_span(attributes, events)
    return translate_span_when_storing(span)["attributes"]


def test_flat_tool_definitions_are_nested_in_openai_shape():
    flat = {
        "type": "function",
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": _PARAMETERS,
    }
    nested = {"type": "function", "function": {"name": "get_time"}}
    hosted = {"type": "web_search", "name": "web_search"}
    attributes = _translate({
        "gen_ai.operation.name": "chat",
        "gen_ai.tool.definitions": json.dumps([flat, nested, hosted]),
    })
    assert json.loads(attributes[SpanAttributeKey.CHAT_TOOLS]) == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": _PARAMETERS,
            },
        },
        nested,
        hosted,
    ]


def test_span_system_instructions_merged_into_operation_details_messages():
    event = {
        "name": "gen_ai.client.inference.operation.details",
        "attributes": {"gen_ai.input.messages": json.dumps([_USER_MESSAGE])},
    }
    attributes = _translate(
        {"gen_ai.operation.name": "chat", "gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS)},
        [event],
    )
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == [
        {"role": "system", "parts": _SYSTEM_PARTS},
        _USER_MESSAGE,
    ]


_RECORDS = [{"id": "mem-1", "content": "User prefers metric units", "score": 0.8}]


def test_search_memory_reads_query_and_returns_records():
    attributes = _translate({
        "gen_ai.operation.name": "search_memory",
        "gen_ai.memory.query.text": "unit preferences",
        "gen_ai.memory.records": json.dumps(_RECORDS),
    })
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == "unit preferences"
    assert json.loads(attributes[SpanAttributeKey.OUTPUTS]) == _RECORDS


@pytest.mark.parametrize("operation", ["create_memory", "update_memory", "upsert_memory"])
def test_memory_writes_take_records_as_input(operation):
    attributes = _translate({
        "gen_ai.operation.name": operation,
        "gen_ai.memory.records": json.dumps(_RECORDS),
    })
    assert json.loads(attributes[SpanAttributeKey.INPUTS]) == _RECORDS
    assert SpanAttributeKey.OUTPUTS not in attributes


def test_memory_records_ignored_outside_memory_operations():
    attributes = _translate({
        "gen_ai.operation.name": "chat",
        "gen_ai.memory.records": json.dumps(_RECORDS),
    })
    assert SpanAttributeKey.INPUTS not in attributes
    assert SpanAttributeKey.OUTPUTS not in attributes
