import json
from typing import Any

import pytest

from mlflow.entities.span import SpanType
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.otel.translation import translate_span_when_storing
from mlflow.tracing.utils import try_json_loads

from tests.tracing.helper import create_otlp_ingested_span

_USER_MESSAGE = {"role": "user", "parts": [{"type": "text", "content": "Weather in Paris?"}]}
_ASSISTANT_MESSAGE = {"role": "assistant", "parts": [{"type": "text", "content": "Sunny."}]}
_SYSTEM_PARTS = [{"type": "text", "content": "You are a weather bot."}]


def _translate(
    attributes: dict[str, Any], events: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    span = create_otlp_ingested_span({"gen_ai.operation.name": "chat", **attributes}, events)
    return translate_span_when_storing(span)["attributes"]


def _inputs(attributes: dict[str, Any]) -> Any:
    return json.loads(attributes[SpanAttributeKey.INPUTS])


def _outputs(attributes: dict[str, Any]) -> Any:
    return json.loads(attributes[SpanAttributeKey.OUTPUTS])


@pytest.mark.parametrize(
    "system_instructions",
    [json.dumps(_SYSTEM_PARTS), "You are a weather bot."],
)
def test_system_instructions_prepended_to_input_messages(system_instructions):
    attributes = _translate({
        "gen_ai.system_instructions": system_instructions,
        "gen_ai.input.messages": json.dumps([_USER_MESSAGE]),
    })
    assert _inputs(attributes) == [{"role": "system", "parts": _SYSTEM_PARTS}, _USER_MESSAGE]


def test_system_instructions_without_input_messages():
    attributes = _translate({"gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS)})
    assert _inputs(attributes) == [{"role": "system", "parts": _SYSTEM_PARTS}]


def test_system_instructions_not_duplicated_when_messages_have_system_message():
    messages = [{"role": "system", "parts": _SYSTEM_PARTS}, _USER_MESSAGE]
    attributes = _translate({
        "gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS),
        "gen_ai.input.messages": json.dumps(messages),
    })
    assert _inputs(attributes) == messages


def test_operation_details_event_provides_content_and_model():
    event = {
        "name": "gen_ai.client.inference.operation.details",
        "attributes": {
            "gen_ai.request.model": "gpt-4o",
            "gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS),
            "gen_ai.input.messages": json.dumps([_USER_MESSAGE]),
            "gen_ai.output.messages": json.dumps([_ASSISTANT_MESSAGE]),
            "gen_ai.usage.input_tokens": 12,
            "gen_ai.usage.output_tokens": 3,
        },
    }
    attributes = _translate({}, [event])

    assert json.loads(attributes[SpanAttributeKey.SPAN_TYPE]) == SpanType.CHAT_MODEL
    assert _inputs(attributes) == [{"role": "system", "parts": _SYSTEM_PARTS}, _USER_MESSAGE]
    assert _outputs(attributes) == [_ASSISTANT_MESSAGE]
    assert json.loads(attributes[SpanAttributeKey.MODEL]) == "gpt-4o"
    assert json.loads(attributes[SpanAttributeKey.CHAT_USAGE])["input_tokens"] == 12
    # Event attributes are only read, not copied onto the span.
    assert "gen_ai.input.messages" not in attributes


def test_span_attributes_take_precedence_over_operation_details_event():
    event = {
        "name": "gen_ai.client.inference.operation.details",
        "attributes": {"gen_ai.input.messages": json.dumps([_ASSISTANT_MESSAGE])},
    }
    attributes = _translate({"gen_ai.input.messages": json.dumps([_USER_MESSAGE])}, [event])
    assert _inputs(attributes) == [_USER_MESSAGE]


def test_legacy_events_keep_tool_calls_tool_messages_and_finish_reason():
    tool_calls = [
        {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
    ]
    events = [
        {"name": "gen_ai.user.message", "attributes": {"content": "Weather in Paris?"}},
        {"name": "gen_ai.assistant.message", "attributes": {"tool_calls": json.dumps(tool_calls)}},
        {"name": "gen_ai.tool.message", "attributes": {"content": "Sunny", "id": "call_1"}},
        {
            "name": "gen_ai.choice",
            "attributes": {
                "finish_reason": "stop",
                "message": json.dumps({"role": "assistant", "content": "It's sunny."}),
            },
        },
    ]
    attributes = _translate({}, events)

    assert _inputs(attributes) == [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        {"role": "tool", "content": "Sunny", "tool_call_id": "call_1"},
    ]
    assert _outputs(attributes) == [
        {"role": "assistant", "content": "It's sunny.", "finish_reason": "stop"}
    ]


def test_legacy_choice_event_with_flat_content():
    events = [{"name": "gen_ai.choice", "attributes": {"content": "Hi", "role": "assistant"}}]
    assert _outputs(_translate({}, events)) == [{"role": "assistant", "content": "Hi"}]


def test_legacy_prompt_and_completion_attributes():
    attributes = _translate({"gen_ai.prompt": "Weather in Paris?", "gen_ai.completion": "Sunny."})
    assert _inputs(attributes) == "Weather in Paris?"
    assert _outputs(attributes) == "Sunny."


@pytest.mark.parametrize(
    ("attributes", "events", "expected_inputs"),
    [
        pytest.param(
            {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.call.arguments": '{"x": 1}'},
            None,
            {"x": 1},
            id="tool_call_arguments",
        ),
        pytest.param({"gen_ai.prompt": "Weather?"}, None, "Weather?", id="legacy_prompt"),
        pytest.param(
            {"traceloop.entity.input": json.dumps({"q": "Weather?"})},
            None,
            {"q": "Weather?"},
            id="traceloop",
        ),
        pytest.param({"lk.user_input": "Weather?"}, None, "Weather?", id="livekit"),
        pytest.param(
            {},
            [{"name": "gen_ai.user.message", "attributes": {"content": "Weather?"}}],
            [{"role": "user", "content": "Weather?"}],
            id="legacy_user_message_event",
        ),
        pytest.param(
            {},
            [{"name": "gen_ai.content.prompt", "attributes": {"gen_ai.prompt": "Weather?"}}],
            "Weather?",
            id="spring_ai_prompt_event",
        ),
    ],
)
def test_system_instructions_do_not_hide_other_inputs(attributes, events, expected_inputs):
    result = _translate(
        {"gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS), **attributes}, events
    )
    # Some translators (e.g. Spring AI) store plain-string inputs without JSON encoding.
    assert try_json_loads(result[SpanAttributeKey.INPUTS]) == expected_inputs


def test_system_instructions_with_empty_input_messages_fall_back_to_system_only():
    attributes = _translate({
        "gen_ai.system_instructions": json.dumps(_SYSTEM_PARTS),
        "gen_ai.input.messages": "[]",
    })
    assert _inputs(attributes) == [{"role": "system", "parts": _SYSTEM_PARTS}]


def test_span_wins_over_operation_details_per_field_group():
    event = {
        "name": "gen_ai.client.inference.operation.details",
        "attributes": {
            "gen_ai.response.model": "gpt-4o-2024-08-06",
            "gen_ai.usage.input_tokens": 100,
            "gen_ai.usage.output_tokens": 50,
        },
    }
    attributes = _translate(
        {"gen_ai.request.model": "gpt-4o", "gen_ai.usage.input_tokens": 12}, [event]
    )

    # The span's request.model is kept even though the event has the higher-priority
    # response.model, and usage comes from the span alone rather than being mixed.
    assert json.loads(attributes[SpanAttributeKey.MODEL]) == "gpt-4o"
    assert json.loads(attributes[SpanAttributeKey.CHAT_USAGE]) == {"input_tokens": 12}


@pytest.mark.parametrize("tool_calls", ["not json", json.dumps({"id": "call_1"}), "[]"])
def test_malformed_legacy_tool_calls_are_dropped(tool_calls):
    events = [
        {"name": "gen_ai.user.message", "attributes": {"content": "Weather?"}},
        {"name": "gen_ai.assistant.message", "attributes": {"tool_calls": tool_calls}},
        {"name": "gen_ai.choice", "attributes": {"content": "Sunny.", "tool_calls": tool_calls}},
    ]
    attributes = _translate({}, events)
    assert _inputs(attributes) == [{"role": "user", "content": "Weather?"}]
    assert _outputs(attributes) == [{"role": "assistant", "content": "Sunny."}]


@pytest.mark.parametrize(
    ("attributes", "events", "expected_inputs"),
    [
        pytest.param(
            {"langfuse.observation.input": json.dumps({"q": "Weather?"})},
            None,
            {"q": "Weather?"},
            id="langfuse",
        ),
        pytest.param(
            {"traceloop.entity.input": json.dumps({"q": "Weather?"})},
            None,
            {"q": "Weather?"},
            id="traceloop",
        ),
        pytest.param(
            {"ai.prompt": json.dumps({"prompt": "Weather?"})},
            None,
            {"prompt": "Weather?"},
            id="vercel_ai",
        ),
        pytest.param(
            {},
            [{"name": "gen_ai.content.prompt", "attributes": {"gen_ai.prompt": "Weather?"}}],
            "Weather?",
            id="spring_ai_prompt_event",
        ),
    ],
)
def test_legacy_prompt_does_not_hide_other_inputs(attributes, events, expected_inputs):
    result = _translate({"gen_ai.prompt": "legacy prompt", **attributes}, events)
    assert try_json_loads(result[SpanAttributeKey.INPUTS]) == expected_inputs


def test_legacy_completion_does_not_hide_other_outputs():
    attributes = _translate({
        "gen_ai.completion": "legacy completion",
        "langfuse.observation.output": json.dumps({"a": "Sunny."}),
    })
    assert _outputs(attributes) == {"a": "Sunny."}
