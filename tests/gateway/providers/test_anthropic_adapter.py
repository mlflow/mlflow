import json
from types import SimpleNamespace

import pytest

from mlflow.gateway.providers.anthropic import AnthropicAdapter
from mlflow.gateway.providers.bedrock import AmazonBedrockAnthropicAdapter
from mlflow.gateway.providers.vertex_ai import _VertexAIClaudeAdapter


@pytest.mark.parametrize(
    ("tool_choice", "parallel_tool_calls", "expected_tool_choice"),
    [
        ("auto", False, {"type": "auto", "disable_parallel_tool_use": True}),
        ("required", False, {"type": "any", "disable_parallel_tool_use": True}),
        (
            {"type": "function", "function": {"name": "extract"}},
            False,
            {"type": "tool", "name": "extract", "disable_parallel_tool_use": True},
        ),
        ("auto", True, {"type": "auto"}),
        ("none", False, {"type": "none"}),
        (None, False, None),
    ],
)
def test_chat_parallel_tool_calls(tool_choice, parallel_tool_calls, expected_tool_choice):
    config = SimpleNamespace(model=SimpleNamespace(name="claude-sonnet-4-6"))
    payload = {
        "messages": [{"role": "user", "content": "extract the fields"}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "extract",
                    "description": "extract",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        "parallel_tool_calls": parallel_tool_calls,
    }
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice

    result = AnthropicAdapter.chat_to_model(payload, config)

    assert "parallel_tool_calls" not in result
    assert result.get("tool_choice") == expected_tool_choice


@pytest.mark.parametrize(
    "adapter", [AnthropicAdapter, AmazonBedrockAnthropicAdapter, _VertexAIClaudeAdapter]
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("num_tool_calls", [1, 2])
@pytest.mark.parametrize(
    ("content_fields", "expected_content"),
    [
        ({"content": "Let me check."}, [{"type": "text", "text": "Let me check."}]),
        ({"content": " "}, [{"type": "text", "text": " "}]),
        (
            {"content": [{"type": "text", "text": "Let me check."}]},
            [{"type": "text", "text": "Let me check."}],
        ),
        (
            {
                "content": [
                    {"type": "text", "text": "First."},
                    {"type": "text", "text": ""},
                    {
                        "type": "text",
                        "text": "Then.",
                        "cache_control": {"type": "ephemeral"},
                    },
                ]
            },
            [
                {"type": "text", "text": "First."},
                {
                    "type": "text",
                    "text": "Then.",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        ),
        ({"content": ""}, []),
        ({"content": None}, []),
        ({}, []),
        ({"content": []}, []),
        ({"content": [{"type": "text", "text": ""}]}, []),
    ],
)
def test_chat_tool_call_history_preserves_content(
    content_fields, expected_content, num_tool_calls, stream, adapter
):
    config = SimpleNamespace(model=SimpleNamespace(name="claude-sonnet-4-6"))
    tool_calls = [
        {
            "id": f"toolu_{index}",
            "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
        }
        for index, city in enumerate(["Paris", "London"][:num_tool_calls])
    ]
    payload = {
        "messages": [
            {"role": "user", "content": "Check the weather."},
            {"role": "assistant", **content_fields, "tool_calls": tool_calls},
            *[
                {"role": "tool", "tool_call_id": tool_call["id"], "content": "Sunny"}
                for tool_call in tool_calls
            ],
        ]
    }
    convert = adapter.chat_streaming_to_model if stream else adapter.chat_to_model

    result = convert(payload, config)

    assert result["messages"] == [
        {"role": "user", "content": "Check the weather."},
        {
            "role": "assistant",
            "content": expected_content
            + [
                {
                    "type": "tool_use",
                    "id": tool_call["id"],
                    "name": "get_weather",
                    "input": json.loads(tool_call["function"]["arguments"]),
                }
                for tool_call in tool_calls
            ],
        },
        *[
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": tool_call["id"], "content": "Sunny"}
                ],
            }
            for tool_call in tool_calls
        ],
    ]


@pytest.mark.parametrize("tool_call_fields", [{}, {"tool_calls": None}, {"tool_calls": []}])
@pytest.mark.parametrize(
    "content", ["Text without a tool call.", [{"type": "text", "text": "Text content part."}]]
)
def test_chat_without_tool_calls_preserves_content(content, tool_call_fields):
    config = SimpleNamespace(model=SimpleNamespace(name="claude-sonnet-4-6"))
    payload = {"messages": [{"role": "assistant", "content": content, **tool_call_fields}]}

    result = AnthropicAdapter.chat_to_model(payload, config)

    assert result["messages"] == [{"role": "assistant", "content": content}]


def test_chat_mixed_response_can_be_replayed():
    config = SimpleNamespace(model=SimpleNamespace(name="claude-sonnet-4-6"))
    content = [
        {"type": "text", "text": "Let me check the weather."},
        {
            "type": "tool_use",
            "id": "toolu_001",
            "name": "get_weather",
            "input": {"city": "Paris"},
        },
    ]
    response = AnthropicAdapter.model_to_chat(
        {
            "id": "msg_001",
            "model": config.model.name,
            "role": "assistant",
            "stop_reason": "tool_use",
            "content": content,
            "usage": {"input_tokens": 10, "output_tokens": 20},
        },
        config,
    )
    message = response.choices[0].message.model_dump(exclude_none=True)
    assert message["content"] == "Let me check the weather."

    result = AnthropicAdapter.chat_to_model({"messages": [message]}, config)

    assert result["messages"] == [{"role": "assistant", "content": content}]
