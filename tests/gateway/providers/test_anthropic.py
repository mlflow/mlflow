import json
from unittest import mock

import pytest
from aiohttp import ClientTimeout
from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError

from mlflow.environment_variables import MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS
from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.constants import (
    MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
    MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS,
)
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.anthropic import (
    AnthropicAdapter,
    AnthropicProvider,
    _enforce_strict_schema,
    _UnsupportedSchemaError,
)
from mlflow.gateway.providers.base import PassthroughAction, _client_provides_auth
from mlflow.gateway.schemas import chat, completions, embeddings

from tests.gateway.tools import MockAsyncResponse, MockAsyncStreamingResponse, mock_http_client


def completions_response():
    return {
        "completion": "Here is a basic overview of how a car works:\n\n1. The engine. "
        "The engine is the power source that makes the car move.",
        "stop_reason": "max_tokens",
        "model": "claude-instant-1.1",
        "truncated": False,
        "stop": None,
        "log_id": "dee173f87ddf1357da639dee3c38d833",
        "exception": None,
        "headers": {"Content-Type": "application/json"},
    }


def completions_config():
    return {
        "name": "completions",
        "endpoint_type": "llm/v1/completions",
        "model": {
            "provider": "anthropic",
            "name": "claude-instant-1",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }


def parsed_completions_response():
    return {
        "id": None,
        "object": "text_completion",
        "created": 1677858242,
        "model": "claude-instant-1.1",
        "choices": [
            {
                "text": "Here is a basic overview of how a car works:\n\n1. The engine. "
                "The engine is the power source that makes the car move.",
                "index": 0,
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
    }


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        # Known CLI tools with auth header → True
        ({"user-agent": "claude-cli/2.0.37 (external, cli)", "x-api-key": "key"}, True),
        # Codex TUI variant
        (
            {
                "user-agent": "codex-tui/0.1.0 (darwin; arm64) iTerm.app",
                "authorization": "Bearer key",
            },
            True,
        ),
        # Codex non-interactive (Rust CLI) variant
        (
            {"user-agent": "codex_cli_rs/0.1.0 (darwin; arm64)", "authorization": "Bearer key"},
            True,
        ),
        # Codex VS Code variant
        (
            {"user-agent": "codex_vscode/0.1.0 (darwin; arm64)", "authorization": "Bearer key"},
            True,
        ),
        (
            {
                "user-agent": "GeminiCLI/0.39.0/gemini-2.0-pro (darwin; x64)",
                "x-goog-api-key": "key",
            },
            True,
        ),
        # Known CLI tool but no auth header → False
        ({"user-agent": "claude-cli/2.0.37 (external, cli)"}, False),
        # Unknown user-agent with auth header → False
        ({"user-agent": "python-httpx/0.27.0", "authorization": "Bearer key"}, False),
        # Empty / missing headers → False
        ({}, False),
        (None, False),
    ],
)
def test_client_provides_auth(headers, expected):
    assert _client_provides_auth(headers) == expected


def test_get_headers_uses_server_key_by_default():
    provider = AnthropicProvider(EndpointConfig(**completions_config()))
    merged = provider._get_headers(headers={"x-api-key": "client-key", "X-Custom": "value"})
    assert merged["x-api-key"] == "key"
    assert merged["X-Custom"] == "value"


def test_get_headers_drops_client_auth_headers():
    provider = AnthropicProvider(EndpointConfig(**completions_config()))
    merged = provider._get_headers(
        headers={
            "authorization": "Bearer client-token",
            "x-api-key": "client-key",
            "X-Custom": "value",
        }
    )
    assert merged["x-api-key"] == "key"
    assert "authorization" not in merged
    assert merged["X-Custom"] == "value"


@pytest.mark.parametrize(
    "user_agent",
    [
        "claude-cli/2.0.37 (external, cli)",
        "Codex-Desktop/26.422.2437.0",
        "GeminiCLI/0.39.0/gemini-2.0-pro (darwin; x64)",
    ],
)
def test_get_headers_preserves_client_key_for_credential_agents(user_agent):
    provider = AnthropicProvider(EndpointConfig(**completions_config()))
    merged = provider._get_headers(headers={"x-api-key": "client-key", "user-agent": user_agent})
    assert merged["x-api-key"] == "client-key"


@pytest.mark.parametrize(
    "basic_auth",
    ["Basic dXNlcjpwYXNz", "basic dXNlcjpwYXNz", "BASIC\tdXNlcjpwYXNz"],
)
def test_get_headers_never_forwards_basic_auth_for_credential_agents(basic_auth):
    provider = AnthropicProvider(EndpointConfig(**completions_config()))
    user_agent = "claude-cli/2.0.37 (external, cli)"
    merged = provider._get_headers(headers={"authorization": basic_auth, "user-agent": user_agent})
    assert merged["x-api-key"] == "key"
    assert "authorization" not in merged

    merged = provider._get_headers(
        headers={"authorization": basic_auth, "x-api-key": "client-key", "user-agent": user_agent}
    )
    assert merged["x-api-key"] == "client-key"
    assert "authorization" not in merged


@pytest.mark.asyncio
async def test_completions():
    resp = completions_response()
    config = completions_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "prompt": "How does a car work?",
            "max_tokens": 200,
            "stop": ["foobazbardiddly"],
            "temperature": 1.0,
        }
        response = await provider.completions(completions.RequestPayload(**payload))
        assert jsonable_encoder(response) == parsed_completions_response()
        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/complete",
            json={
                "model": "claude-instant-1",
                "temperature": 0.5,
                "max_tokens_to_sample": 200,
                "prompt": "\n\nHuman: How does a car work?\n\nAssistant:",
                "stop_sequences": ["foobazbardiddly"],
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


@pytest.mark.asyncio
async def test_completions_with_default_max_tokens():
    resp = completions_response()
    config = completions_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {"prompt": "How does a car work?"}
        response = await provider.completions(completions.RequestPayload(**payload))
        assert jsonable_encoder(response) == parsed_completions_response()
        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/complete",
            json={
                "model": "claude-instant-1",
                "max_tokens_to_sample": 8192,
                "prompt": "\n\nHuman: How does a car work?\n\nAssistant:",
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


@pytest.mark.asyncio
async def test_completions_throws_with_invalid_max_tokens_too_large():
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {"prompt": "Would Fozzie or Kermet win in a fight?", "max_tokens": 1000001}
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.completions(completions.RequestPayload(**payload))
    assert (
        "Invalid value for max_tokens: cannot exceed "
        f"{MLFLOW_AI_GATEWAY_ANTHROPIC_MAXIMUM_MAX_TOKENS}" in e.value.detail
    )
    assert e.value.status_code == 422


@pytest.mark.asyncio
async def test_completions_throws_with_unsupported_n():
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {
        "prompt": "Would Fozzie or Kermet win in a fight?",
        "n": 5,
        "max_tokens": 10,
    }
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.completions(completions.RequestPayload(**payload))
    assert e.value.detail == "'n' must be '1' for the Anthropic provider. Received value: '5'."
    assert e.value.status_code == 422


@pytest.mark.asyncio
async def test_completions_throws_with_top_p_defined():
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {"prompt": "Would Fozzie or Kermet win in a fight?", "max_tokens": 500, "top_p": 0.6}
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.completions(completions.RequestPayload(**payload))
    assert "Cannot set both 'temperature' and 'top_p' parameters. Please" in e.value.detail
    assert e.value.status_code == 422


@pytest.mark.asyncio
async def test_completions_throws_with_stream_set_to_true():
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {
        "prompt": "Could the Millennium Falcon fight a Borg Cube and win?",
        "max_tokens": 5000,
        "stream": "true",
    }
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.completions(completions.RequestPayload(**payload))
    assert "Setting the 'stream' parameter to 'true' is not supported" in e.value.detail
    assert e.value.status_code == 422


def chat_config():
    return {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "anthropic",
            "name": "claude-2.1",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }


def chat_response():
    # see https://docs.anthropic.com/claude/reference/messages_post
    return {
        "content": [{"text": "Response message", "type": "text"}],
        "id": "test-id",
        "model": "claude-2.1",
        "role": "assistant",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "type": "message",
        "usage": {"input_tokens": 10, "output_tokens": 25},
    }


def chat_payload(stream: bool = False):
    payload = {
        "messages": [
            {"role": "system", "content": "System message"},
            {"role": "user", "content": "Message 1"},
            {"role": "assistant", "content": "Message 2"},
            {"role": "user", "content": "Message 3"},
        ],
        "temperature": 0.5,
    }
    if stream:
        payload["stream"] = True
    return payload


def chat_stream_response():
    return [
        b"event: message_start\n",
        b'data: {"type": "message_start", "message": {"id": "test-id", "type": "message", '
        b'"role": "assistant", "content": [], "model": "claude-2.1", "stop_reason": null, '
        b'"stop_sequence": null, "usage": {"input_tokens": 25, "output_tokens": 1}}}\n',
        b"\n",
        b"event: content_block_start\n",
        b'data: {"type": "content_block_start", "index":0, "content_block": {"type": "text", '
        b'"text": ""}}\n',
        b"\n",
        b"event: ping\n",
        b'data: {"type": "ping"}\n',
        b"\n",
        b"event: content_block_delta\n",
        b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", '
        b'"text": "Hello"}}\n',
        b"\n",
        b"event: content_block_delta\n",
        b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", '
        b'"text": "!"}}\n',
        b"\n",
        b"event: content_block_stop\n",
        b'data: {"type": "content_block_stop", "index": 0}\n',
        b"\n",
        b"event: message_delta\n",
        b'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn", '
        b'"stop_sequence":null}, "usage":{"output_tokens": 15}}\n',
        b"\n",
        b"event: message_stop\n",
        b'data: {"type": "message_stop"}\n',
    ]


@pytest.mark.asyncio
async def test_chat():
    resp = chat_response()
    config = chat_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_payload()
        response = await provider.chat(chat.RequestPayload(**payload))
        assert jsonable_encoder(response) == {
            "id": "test-id",
            "object": "chat.completion",
            "created": 1677858242,
            "model": "claude-2.1",
            "provider": "anthropic",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Response message",
                        "tool_calls": None,
                        "refusal": None,
                    },
                    "finish_reason": "stop",
                    "index": 0,
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 25,
                "total_tokens": 35,
            },
        }
        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "model": "claude-2.1",
                "messages": [
                    {"role": "user", "content": "Message 1"},
                    {"role": "assistant", "content": "Message 2"},
                    {"role": "user", "content": "Message 3"},
                ],
                "system": "System message",
                "max_tokens": MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
                "temperature": 0.25,
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


@pytest.mark.asyncio
async def test_chat_with_max_completion_tokens():
    resp = chat_response()
    config = chat_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_completion_tokens": 500,
        }
        await provider.chat(chat.RequestPayload(**payload))

        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["json"]["max_tokens"] == 500
        assert "max_completion_tokens" not in call_kwargs["json"]


@pytest.mark.asyncio
async def test_chat_throws_with_unsupported_n():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    payload = {"messages": [{"role": "user", "content": "Hello"}], "n": 3}
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.chat(chat.RequestPayload(**payload))
    assert e.value.detail == "'n' must be '1' for the Anthropic provider. Received value: '3'."
    assert e.value.status_code == 422


def chat_function_calling_payload(stream: bool = False):
    payload = {
        "messages": [
            {"role": "user", "content": "What's the weather like in Singapore today?"},
        ],
        "temperature": 0.5,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current temperature for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "The name of a city"}
                        },
                        "required": ["location"],
                    },
                },
            }
        ],
    }
    if stream:
        payload["stream"] = True
    return payload


def chat_function_calling_response():
    # see https://docs.anthropic.com/claude/reference/messages_post
    return {
        "id": "test-id",
        "model": "claude-2.1",
        "type": "message",
        "role": "assistant",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_001",
                "name": "get_weather",
                "input": {"location": "Singapore"},
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 25},
    }


@pytest.mark.asyncio
async def test_chat_function_calling():
    resp = chat_function_calling_response()
    config = chat_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_function_calling_payload()
        response = await provider.chat(chat.RequestPayload(**payload))

        assert jsonable_encoder(response) == {
            "id": "test-id",
            "object": "chat.completion",
            "created": 1677858242,
            "model": "claude-2.1",
            "provider": "anthropic",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "toolu_001",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "Singapore"}',
                                },
                            }
                        ],
                        "refusal": None,
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 25, "total_tokens": 35},
        }

        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "model": "claude-2.1",
                "messages": [
                    {"role": "user", "content": "What's the weather like in Singapore today?"}
                ],
                "max_tokens": MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
                "temperature": 0.25,
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get current temperature for a given location.",
                        "input_schema": {
                            "properties": {
                                "location": {"type": "string", "description": "The name of a city"}
                            },
                            "type": "object",
                            "required": ["location"],
                        },
                    }
                ],
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


@pytest.mark.parametrize(
    ("openai_tool_choice", "anthropic_tool_choice"),
    [
        ("none", {"type": "none"}),
        ("auto", {"type": "auto"}),
        ("required", {"type": "any"}),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"type": "tool", "name": "get_weather"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_function_calling_with_tool_choice(openai_tool_choice, anthropic_tool_choice):
    resp = chat_function_calling_response()
    config = chat_config()
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_function_calling_payload()
        payload["tool_choice"] = openai_tool_choice
        await provider.chat(chat.RequestPayload(**payload))

        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["json"]["tool_choice"] == anthropic_tool_choice


def test_model_to_chat_content_normalization():
    config = chat_config()
    provider = AnthropicProvider(EndpointConfig(**config))

    # 1. Pure-text response → content collapsed to a plain string
    text_only_resp = {
        "id": "msg-1",
        "model": "claude-2.1",
        "role": "assistant",
        "stop_reason": "end_turn",
        "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}],
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }
    result = provider.adapter_class.model_to_chat(text_only_resp, provider.config)
    assert result.choices[0].message.content == "Hello world"
    assert result.choices[0].message.tool_calls is None

    # 2. Tool-only response → content is None (empty text after filtering)
    tool_only_resp = {
        "id": "msg-2",
        "model": "claude-2.1",
        "role": "assistant",
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_001",
                "name": "get_weather",
                "input": {"location": "Singapore"},
            }
        ],
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }
    result = provider.adapter_class.model_to_chat(tool_only_resp, provider.config)
    assert result.choices[0].message.content is None
    assert len(result.choices[0].message.tool_calls) == 1

    # 3. Mixed text + tool call → content is the text preamble, tool_calls populated
    mixed_resp = {
        "id": "msg-3",
        "model": "claude-2.1",
        "role": "assistant",
        "stop_reason": "tool_use",
        "content": [
            {"type": "text", "text": "Sure, let me check that."},
            {
                "type": "tool_use",
                "id": "toolu_002",
                "name": "get_weather",
                "input": {"location": "Tokyo"},
            },
        ],
        "usage": {"input_tokens": 5, "output_tokens": 5},
    }
    result = provider.adapter_class.model_to_chat(mixed_resp, provider.config)
    assert result.choices[0].message.content == "Sure, let me check that."
    assert len(result.choices[0].message.tool_calls) == 1


@pytest.mark.asyncio
async def test_chat_stream():
    resp = chat_stream_response()
    config = chat_config()

    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch(
            "aiohttp.ClientSession.post", return_value=MockAsyncStreamingResponse(resp)
        ) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_payload(stream=True)
        response = provider.chat_stream(chat.RequestPayload(**payload))
        chunks = [jsonable_encoder(chunk) async for chunk in response]
        assert chunks == [
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": "",
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": "Hello",
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": "!",
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "delta": {
                            "role": None,
                            "content": None,
                            "tool_calls": None,
                        },
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 15,
                    "total_tokens": 40,
                },
            },
        ]
        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "model": "claude-2.1",
                "messages": [
                    {"role": "user", "content": "Message 1"},
                    {"role": "assistant", "content": "Message 2"},
                    {"role": "user", "content": "Message 3"},
                ],
                "system": "System message",
                "max_tokens": MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
                "temperature": 0.25,
                "stream": True,
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


def chat_function_calling_stream_response():
    return [
        b"event: message_start\n",
        b'data: {"type": "message_start", "message": {"id": "test-id", "type": "message", '
        b'"role": "assistant", "content": [], "model": "claude-2.1", "stop_reason": null, '
        b'"stop_sequence": null, "usage": {"input_tokens": 25, "output_tokens": 1}}}\n',
        b"\n",
        b"event: content_block_start\n",
        b'data: {"type": "content_block_start", "index":0, "content_block":{"type":"tool_use",'
        b'"id":"toolu_001","name":"get_weather","input":{}}}\n',
        b"\n",
        b"event: ping\n",
        b'data: {"type": "ping"}\n',
        b"\n",
        b"event: content_block_delta\n",
        b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", '
        b'"partial_json": "{\\"location\\":"}}\n',
        b"\n",
        b'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", '
        b'"partial_json": "\\"Singapore\\"}"}}\n',
        b"\n",
        b"event: content_block_stop\n",
        b'data: {"type": "content_block_stop", "index": 0}\n',
        b"\n",
        b"event: message_delta\n",
        b'data: {"type": "message_delta", "delta": {"stop_reason": "tool_use", '
        b'"stop_sequence":null}, "usage":{"output_tokens": 15}}\n',
        b"\n",
        b"event: message_stop\n",
        b'data: {"type": "message_stop"}\n',
    ]


@pytest.mark.asyncio
async def test_chat_function_calling_stream():
    resp = chat_function_calling_stream_response()
    config = chat_config()

    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch(
            "aiohttp.ClientSession.post", return_value=MockAsyncStreamingResponse(resp)
        ) as mock_post,
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_function_calling_payload(stream=True)
        response = provider.chat_stream(chat.RequestPayload(**payload))
        chunks = [jsonable_encoder(chunk) async for chunk in response]
        assert chunks == [
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "toolu_001",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": None},
                                }
                            ],
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": None,
                                    "type": None,
                                    "function": {"name": None, "arguments": '{"location":'},
                                }
                            ],
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": None,
                        "delta": {
                            "role": None,
                            "content": None,
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": None,
                                    "type": None,
                                    "function": {"name": None, "arguments": '"Singapore"}'},
                                }
                            ],
                        },
                    }
                ],
                "usage": None,
            },
            {
                "id": "test-id",
                "object": "chat.completion.chunk",
                "created": 1677858242,
                "model": "claude-2.1",
                "provider": "anthropic",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "delta": {"role": None, "content": None, "tool_calls": None},
                    }
                ],
                "usage": {
                    "prompt_tokens": 25,
                    "completion_tokens": 15,
                    "total_tokens": 40,
                },
            },
        ]
        mock_post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "model": "claude-2.1",
                "messages": [
                    {"role": "user", "content": "What's the weather like in Singapore today?"}
                ],
                "max_tokens": MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
                "temperature": 0.25,
                "tools": [
                    {
                        "name": "get_weather",
                        "description": "Get current temperature for a given location.",
                        "input_schema": {
                            "properties": {
                                "location": {"type": "string", "description": "The name of a city"}
                            },
                            "type": "object",
                            "required": ["location"],
                        },
                    }
                ],
                "stream": True,
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )


def _sse(event):
    return [b"data: " + json.dumps(event).encode() + b"\n", b"\n"]


def _tool_use_stream(blocks):
    """blocks: list of ("text", str) or ("tool", id, name, partial_json)."""
    events = [
        {
            "type": "message_start",
            "message": {
                "id": "test-id",
                "model": "claude-2.1",
                "usage": {"input_tokens": 25, "output_tokens": 1},
            },
        }
    ]
    for i, block in enumerate(blocks):
        if block[0] == "text":
            start = {"type": "text", "text": ""}
            delta = {"type": "text_delta", "text": block[1]}
        else:
            start = {"type": "tool_use", "id": block[1], "name": block[2], "input": {}}
            delta = {"type": "input_json_delta", "partial_json": block[3]}
        events += [
            {"type": "content_block_start", "index": i, "content_block": start},
            {"type": "content_block_delta", "index": i, "delta": delta},
            {"type": "content_block_stop", "index": i},
        ]
    events.append({
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
        "usage": {"output_tokens": 15},
    })
    return [line for e in events for line in _sse(e)]


async def _stream_tool_calls(blocks):
    config = chat_config()
    with mock.patch(
        "aiohttp.ClientSession.post",
        return_value=MockAsyncStreamingResponse(_tool_use_stream(blocks)),
    ):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = chat_function_calling_payload(stream=True)
        return [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]


def _merge_tool_calls(chunks):
    calls = {}
    for chunk in chunks:
        assert [c.index for c in chunk.choices] == [0]
        for tc in chunk.choices[0].delta.tool_calls or []:
            call = calls.setdefault(tc.index, {"name": None, "arguments": ""})
            call["name"] = call["name"] or tc.function.name
            call["arguments"] += tc.function.arguments or ""
    return calls


@pytest.mark.asyncio
async def test_chat_stream_raises_on_in_band_error():
    resp = [
        *chat_stream_response()[:3],
        b"event: error\n",
        b'data: {"type": "error", "error": {"type": "overloaded_error", '
        b'"message": "Overloaded"}}\n',
        b"\n",
    ]
    with mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncStreamingResponse(resp)):
        provider = AnthropicProvider(EndpointConfig(**chat_config()))
        response = provider.chat_stream(chat.RequestPayload(**chat_payload(stream=True)))
        with pytest.raises(
            AIGatewayException,
            match="Anthropic returned overloaded_error while streaming: Overloaded",
        ) as exc_info:
            [chunk async for chunk in response]
    assert exc_info.value.status_code == 502


@pytest.mark.asyncio
async def test_chat_stream_parallel_tool_calls():
    chunks = await _stream_tool_calls([
        ("tool", "toolu_1", "get_weather", '{"city": "Paris"}'),
        ("tool", "toolu_2", "get_time", '{"tz": "UTC"}'),
    ])
    assert _merge_tool_calls(chunks) == {
        0: {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        1: {"name": "get_time", "arguments": '{"tz": "UTC"}'},
    }
    assert len([c for c in chunks if c.choices[0].finish_reason]) == 1


@pytest.mark.asyncio
async def test_chat_stream_three_parallel_tool_calls():
    chunks = await _stream_tool_calls([
        ("tool", "toolu_1", "get_weather", '{"city": "Paris"}'),
        ("tool", "toolu_2", "get_time", '{"tz": "UTC"}'),
        ("tool", "toolu_3", "get_weather", '{"city": "Tokyo"}'),
    ])
    assert _merge_tool_calls(chunks) == {
        0: {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        1: {"name": "get_time", "arguments": '{"tz": "UTC"}'},
        2: {"name": "get_weather", "arguments": '{"city": "Tokyo"}'},
    }
    assert len([c for c in chunks if c.choices[0].finish_reason]) == 1


@pytest.mark.asyncio
async def test_chat_stream_text_then_tool_call():
    chunks = await _stream_tool_calls([
        ("text", "Let me check."),
        ("tool", "toolu_1", "get_weather", '{"city": "Paris"}'),
    ])
    assert _merge_tool_calls(chunks) == {
        0: {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    assert len([c for c in chunks if c.choices[0].finish_reason]) == 1


@pytest.mark.asyncio
async def test_chat_stream_text_between_tool_calls():
    chunks = await _stream_tool_calls([
        ("tool", "toolu_1", "get_weather", '{"city": "Paris"}'),
        ("text", "Also checking the time."),
        ("tool", "toolu_2", "get_time", '{"tz": "UTC"}'),
    ])
    assert _merge_tool_calls(chunks) == {
        0: {"name": "get_weather", "arguments": '{"city": "Paris"}'},
        1: {"name": "get_time", "arguments": '{"tz": "UTC"}'},
    }
    assert len([c for c in chunks if c.choices[0].finish_reason]) == 1


def embedding_config():
    return {
        "name": "embeddings",
        "endpoint_type": "llm/v1/embeddings",
        "model": {
            "provider": "anthropic",
            "name": "claude-1.3-100k",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }


@pytest.mark.asyncio
async def test_embeddings_are_not_supported_for_anthropic():
    config = embedding_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {"input": "give me that sweet, sweet vector, please."}

    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.embeddings(embeddings.RequestPayload(**payload))
    assert "The embeddings route is not implemented for Anthropic models" in e.value.detail
    assert e.value.status_code == 501


@pytest.mark.asyncio
async def test_param_model_is_not_permitted():
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {
        "prompt": "This should fail",
        "max_tokens": 5000,
        "model": "something-else",
    }
    with pytest.raises(AIGatewayException, match=r".*") as e:
        await provider.completions(completions.RequestPayload(**payload))
    assert "The parameter 'model' is not permitted" in e.value.detail
    assert e.value.status_code == 422


@pytest.mark.parametrize("prompt", [{"set1", "set2"}, ["list1"], [1], ["list1", "list2"], [1, 2]])
@pytest.mark.asyncio
async def test_completions_throws_if_prompt_contains_non_string(prompt):
    config = completions_config()
    provider = AnthropicProvider(EndpointConfig(**config))
    payload = {"prompt": prompt}
    with pytest.raises(ValidationError, match=r"prompt"):
        await provider.completions(completions.RequestPayload(**payload))


def passthrough_messages_response():
    return {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello! How can I assist you today?"}],
        "model": "claude-3-5-sonnet-20241022",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }


def passthrough_messages_stream_response():
    return [
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_01XFDUDYJgAACzvnptvVoYEL","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":0}}}\n\n',  # noqa: E501
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',  # noqa: E501
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}\n\n',  # noqa: E501
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"!"}}\n\n',  # noqa: E501
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":20}}\n\n',  # noqa: E501
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]


@pytest.mark.asyncio
async def test_passthrough_anthropic_messages():
    resp = passthrough_messages_response()
    config = chat_config()

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "temperature": 0.7,
        }
        custom_headers = {
            "X-Custom-Header": "custom-value",
            "X-Request-ID": "req-789",
            "host": "example.com",
            "content-length": "100",
        }
        response = await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES, payload, headers=custom_headers
        )

        assert payload["model"] == "claude-2.1"

        assert response == resp

        mock_session_client.post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 1024,
                "temperature": 0.7,
                "model": "claude-2.1",
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )

        # Verify provider headers are propagated correctly
        assert captured_session_headers["x-api-key"] == "key"
        assert captured_session_headers["anthropic-version"] == "2023-06-01"

        # Verify custom headers are propagated correctly
        assert captured_session_headers["X-Custom-Header"] == "custom-value"
        assert captured_session_headers["X-Request-ID"] == "req-789"

        # Verify gateway specific headers are not propagated
        assert "host" not in captured_session_headers
        assert "content-length" not in captured_session_headers


@pytest.mark.asyncio
async def test_passthrough_anthropic_messages_streaming():
    resp = passthrough_messages_stream_response()
    config = chat_config()

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncStreamingResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "stream": True,
        }
        custom_headers = {"X-Stream-ID": "stream-123"}
        response = await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES, payload, headers=custom_headers
        )

        assert payload["model"] == "claude-2.1"

        chunks = [chunk async for chunk in response]
        assert len(chunks) == 7
        assert b"message_start" in chunks[0]
        assert b"content_block_start" in chunks[1]
        assert b"content_block_delta" in chunks[2]
        assert b"Hello" in chunks[2]
        assert b"content_block_delta" in chunks[3]
        assert b"!" in chunks[3]
        assert b"content_block_stop" in chunks[4]
        assert b"message_delta" in chunks[5]
        assert b"message_stop" in chunks[6]

        mock_session_client.post.assert_called_once_with(
            "https://api.anthropic.com/v1/messages",
            json={
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 1024,
                "stream": True,
                "model": "claude-2.1",
            },
            timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
            allow_redirects=False,
        )

        # Verify provider headers are propagated correctly
        assert captured_session_headers["x-api-key"] == "key"
        assert captured_session_headers["anthropic-version"] == "2023-06-01"

        # Verify custom headers are propagated correctly
        assert captured_session_headers["X-Stream-ID"] == "stream-123"


@pytest.mark.asyncio
async def test_proxy_anthropic_non_streaming():
    resp = passthrough_messages_response()
    config = chat_config()

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "model": "claude-2.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
        }
        response = await provider.proxy(
            path="v1/messages",
            payload=payload,
            headers={"X-Request-ID": "req-001", "host": "ignored"},
        )

    assert response == resp
    mock_session_client.post.assert_called_once_with(
        "https://api.anthropic.com/v1/messages",
        json=payload,
        timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
        allow_redirects=False,
    )
    assert captured_session_headers["x-api-key"] == "key"
    assert captured_session_headers["X-Request-ID"] == "req-001"
    assert "host" not in captured_session_headers


@pytest.mark.asyncio
async def test_proxy_anthropic_streaming():
    resp = passthrough_messages_stream_response()
    config = chat_config()

    captured_session_headers = {}
    mock_session_client = mock_http_client(
        MockAsyncStreamingResponse(resp, headers={"Content-Type": "text/event-stream"})
    )

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "model": "claude-2.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "stream": True,
        }
        response = await provider.proxy(path="v1/messages", payload=payload)
        chunks = [chunk async for chunk in response]

    assert len(chunks) == 7
    assert b"message_start" in chunks[0]


@pytest.mark.asyncio
async def test_proxy_anthropic_streaming_detected_from_content_type():
    resp = passthrough_messages_stream_response()
    config = chat_config()

    mock_session_client = mock_http_client(
        MockAsyncStreamingResponse(resp, headers={"Content-Type": "text/event-stream"})
    )

    with mock.patch("aiohttp.ClientSession", return_value=mock_session_client):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "model": "claude-2.1",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            # no "stream" flag
        }
        response = await provider.proxy(path="v1/messages", payload=payload)
        chunks = [chunk async for chunk in response]

    assert len(chunks) == 7
    assert b"message_start" in chunks[0]


@pytest.mark.asyncio
async def test_chat_with_structured_output():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "anthropic",
            "name": "claude-sonnet-4-5",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }

    json_schema = {
        "name": "user_info",
        "schema": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
            "required": ["name", "email"],
            "additionalProperties": False,
        },
    }

    resp = {
        "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": '{"name": "John Doe", "email": "john@example.com"}'}],
        "model": "claude-sonnet-4-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 25},
    }

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Extract user info"}],
            "response_format": {"type": "json_schema", "json_schema": json_schema},
        }
        response = await provider.chat(chat.RequestPayload(**payload))

        assert (
            response.choices[0].message.content
            == '{"name": "John Doe", "email": "john@example.com"}'
        )
        assert response.choices[0].finish_reason == "stop"

        call_kwargs = mock_session_client.post.call_args[1]
        assert call_kwargs["json"]["output_config"] == {
            "format": {
                "type": "json_schema",
                "schema": json_schema["schema"],
            }
        }

        assert captured_session_headers["x-api-key"] == "key"
        assert captured_session_headers["anthropic-version"] == "2023-06-01"
        assert "anthropic-beta" not in captured_session_headers


@pytest.mark.asyncio
async def test_chat_with_structured_output_sanitizes_schema():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "anthropic",
            "name": "claude-sonnet-4-5",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }

    # Schema with dict-like additionalProperties (as Pydantic generates for dict[str, str])
    json_schema = {
        "name": "result",
        "schema": {
            "type": "object",
            "properties": {
                "metadata": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                }
            },
            "required": ["metadata"],
            "additionalProperties": {"type": "string"},
        },
    }

    resp = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": '{"metadata": {}}'}],
        "model": "claude-sonnet-4-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    with mock.patch("aiohttp.ClientSession", return_value=mock_session_client):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Extract metadata"}],
            "response_format": {"type": "json_schema", "json_schema": json_schema},
        }
        await provider.chat(chat.RequestPayload(**payload))

        # Schema contains a free-form dict (metadata without properties),
        # so output_config should NOT be set (falls back to plain text)
        call_kwargs = mock_session_client.post.call_args[1]
        assert "output_config" not in call_kwargs["json"]


@pytest.mark.asyncio
async def test_chat_with_json_object_response_format():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "anthropic",
            "name": "claude-sonnet-4-5",
            "config": {
                "anthropic_api_key": "key",
            },
        },
    }

    resp = {
        "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": '{"answer": 42}'}],
        "model": "claude-sonnet-4-5",
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }

    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    with mock.patch("aiohttp.ClientSession", return_value=mock_session_client):
        provider = AnthropicProvider(EndpointConfig(**config))
        payload = {
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Give me JSON"},
            ],
            "response_format": {"type": "json_object"},
        }
        await provider.chat(chat.RequestPayload(**payload))

        # Anthropic has no schema-less JSON mode, so json_object is steered via a
        # system instruction appended to the existing system message.
        call_kwargs = mock_session_client.post.call_args[1]
        body = call_kwargs["json"]
        assert "output_config" not in body
        assert body["system"].startswith("You are helpful.")
        assert "valid JSON object" in body["system"]


def test_enforce_strict_schema_sets_additional_properties_false():
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "nested": {
                "type": "object",
                "properties": {"key": {"type": "string"}},
            },
        },
    }
    _enforce_strict_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["nested"]["additionalProperties"] is False


def test_enforce_strict_schema_raises_on_free_form_dict():
    # Object with properties containing a free-form dict (no properties defined)
    schema = {
        "type": "object",
        "properties": {
            "tags": {
                "type": "object",
                "additionalProperties": {"type": "integer"},
            }
        },
    }
    with pytest.raises(_UnsupportedSchemaError, match="free-form dict"):
        _enforce_strict_schema(schema)


def test_enforce_strict_schema_raises_on_top_level_free_form_dict():
    schema = {
        "type": "object",
        "additionalProperties": {"type": "string"},
    }
    with pytest.raises(_UnsupportedSchemaError, match="free-form dict"):
        _enforce_strict_schema(schema)


def test_enforce_strict_schema_handles_arrays_with_object_items():
    schema = {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}},
                },
            }
        },
    }
    _enforce_strict_schema(schema)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["items"]["items"]["additionalProperties"] is False


def test_enforce_strict_schema_handles_anyof():
    schema = {
        "type": "object",
        "properties": {
            "value": {
                "anyOf": [
                    {"type": "string"},
                    {
                        "type": "object",
                        "properties": {"x": {"type": "number"}},
                    },
                ]
            }
        },
    }
    _enforce_strict_schema(schema)
    assert schema["additionalProperties"] is False
    # The object inside anyOf should also get sanitized
    assert schema["properties"]["value"]["anyOf"][1]["additionalProperties"] is False


def test_anthropic_extract_passthrough_token_usage():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "msg_123",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, result
    )
    assert token_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }


def test_anthropic_extract_passthrough_token_usage_no_usage():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    result = {"id": "msg_123", "content": [{"type": "text", "text": "Hello"}]}
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, result
    )
    assert token_usage is None


def test_anthropic_extract_passthrough_token_usage_partial():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "msg_123",
        "usage": {
            "input_tokens": 100,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, result
    )
    assert token_usage == {"input_tokens": 100}


def test_anthropic_extract_streaming_token_usage_message_start():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":100}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {"input_tokens": 100}


def test_anthropic_extract_streaming_token_usage_message_delta():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":50}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {"output_tokens": 50}


def test_anthropic_extract_streaming_token_usage_full_stream():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    accumulated_usage = {}

    # First chunk: message_start with input_tokens
    chunk1 = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":100}}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk1))
    assert accumulated_usage == {"input_tokens": 100}

    # Middle chunk: content_block_delta (no usage)
    chunk2 = (
        b"event: content_block_delta\n"
        b'data: {"type":"content_block_delta","delta":{"text":"Hello"}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk2))
    assert accumulated_usage == {"input_tokens": 100}

    # Final chunk: message_delta with output_tokens
    chunk3 = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":50}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk3))
    # Total is calculated by base class _stream_passthrough_with_usage, not this method
    assert accumulated_usage == {"input_tokens": 100, "output_tokens": 50}


def test_anthropic_extract_streaming_token_usage_empty_chunk():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = b""
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_anthropic_extract_streaming_token_usage_non_data_line():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = b"event: ping\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_anthropic_extract_streaming_token_usage_invalid_json():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = b"data: {invalid json}\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_anthropic_extract_streaming_token_usage_done_chunk():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = b"data: [DONE]\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_anthropic_extract_passthrough_token_usage_with_cached_tokens():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "msg_123",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 25,
            "cache_creation_input_tokens": 15,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, result
    )
    # Anthropic's input_tokens (100) excludes cache tokens, so after normalization
    # input_tokens = 100 + 25 + 15 = 140
    assert token_usage == {
        "input_tokens": 140,
        "output_tokens": 50,
        "total_tokens": 190,
        "cache_read_input_tokens": 25,
        "cache_creation_input_tokens": 15,
    }


def test_anthropic_extract_passthrough_token_usage_with_1h_cache_creation():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "msg_123",
        "usage": {
            "input_tokens": 11,
            "output_tokens": 4,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 5411,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 5411},
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, result
    )
    assert token_usage == {
        "input_tokens": 5422,
        "output_tokens": 4,
        "total_tokens": 5426,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 5411,
        "cache_creation_input_tokens_above_1hr": 5411,
    }


def test_anthropic_extract_streaming_token_usage_with_1h_cache_creation():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":11,"cache_read_input_tokens":0,'
        b'"cache_creation_input_tokens":5411,"cache_creation":'
        b'{"ephemeral_5m_input_tokens":0,"ephemeral_1h_input_tokens":5411}}}}\n'
    )
    assert provider._extract_streaming_token_usage(chunk) == {
        "input_tokens": 11,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 5411,
        "cache_creation_input_tokens_above_1hr": 5411,
    }


def test_anthropic_extract_streaming_token_usage_message_start_with_cached_tokens():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    chunk = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":100,"cache_read_input_tokens":25,'
        b'"cache_creation_input_tokens":15}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    # Cache tokens are added to input_tokens after the full stream is accumulated.
    assert result == {
        "input_tokens": 100,
        "cache_read_input_tokens": 25,
        "cache_creation_input_tokens": 15,
    }


def test_anthropic_extract_streaming_full_stream_with_cached_tokens():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    accumulated_usage = {}

    # message_start with input_tokens and cached tokens
    # Keep input_tokens separate from cache counts until the full stream is accumulated.
    chunk1 = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":100,"cache_read_input_tokens":25}}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk1))
    assert accumulated_usage == {"input_tokens": 100, "cache_read_input_tokens": 25}

    # message_delta with output_tokens
    chunk2 = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"output_tokens":50}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk2))
    assert accumulated_usage == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_input_tokens": 25,
    }


def test_anthropic_extract_streaming_token_usage_message_delta_final_counts():
    # With server tools, message_delta carries the final cumulative input and cache counts
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    accumulated_usage = {}
    chunk1 = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":10,"cache_read_input_tokens":0,'
        b'"cache_creation_input_tokens":0,"output_tokens":1}}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk1))

    chunk2 = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"input_tokens":120,"cache_read_input_tokens":100,'
        b'"cache_creation_input_tokens":20,"output_tokens":50}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk2))

    # Raw counts are merged before normalization adds the cache tokens.
    assert accumulated_usage == {
        "input_tokens": 120,
        "output_tokens": 50,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 20,
    }


def test_anthropic_extract_streaming_token_usage_message_delta_1h_cache_creation():
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    accumulated_usage = {}
    chunk1 = (
        b"event: message_start\n"
        b'data: {"type":"message_start","message":{"id":"msg_123",'
        b'"usage":{"input_tokens":10,"cache_read_input_tokens":0,'
        b'"cache_creation_input_tokens":30,"cache_creation":'
        b'{"ephemeral_5m_input_tokens":10,"ephemeral_1h_input_tokens":20}}}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk1))

    # The cumulative message_delta breakdown replaces the one from message_start
    chunk2 = (
        b"event: message_delta\n"
        b'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
        b'"usage":{"input_tokens":120,"cache_read_input_tokens":100,'
        b'"cache_creation_input_tokens":50,"cache_creation":'
        b'{"ephemeral_5m_input_tokens":10,"ephemeral_1h_input_tokens":40},"output_tokens":50}}\n'
    )
    accumulated_usage.update(provider._extract_streaming_token_usage(chunk2))

    assert accumulated_usage == {
        "input_tokens": 120,
        "output_tokens": 50,
        "cache_read_input_tokens": 100,
        "cache_creation_input_tokens": 50,
        "cache_creation_input_tokens_above_1hr": 40,
    }


@pytest.mark.asyncio
async def test_chat_stream_usage_omits_1h_cache_creation():
    resp = chat_stream_response()
    delta_index = next(
        i for i, line in enumerate(resp) if line.startswith(b'data: {"type": "message_delta"')
    )
    resp[delta_index] = (
        b'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn", '
        b'"stop_sequence":null}, "usage":{"input_tokens": 10, "cache_creation_input_tokens": 20, '
        b'"cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 20}, '
        b'"output_tokens": 15}}\n'
    )

    with mock.patch("aiohttp.ClientSession.post", return_value=MockAsyncStreamingResponse(resp)):
        provider = AnthropicProvider(EndpointConfig(**chat_config()))
        response = provider.chat_stream(chat.RequestPayload(**chat_payload(stream=True)))
        chunks = [jsonable_encoder(chunk) async for chunk in response]

    usage = chunks[-1]["usage"]
    assert usage["cache_creation_input_tokens"] == 20
    assert "cache_creation_input_tokens_above_1hr" not in usage


@pytest.mark.asyncio
async def test_chat_stream_usage_takes_final_counts_from_message_delta():
    resp = chat_stream_response()
    delta_index = next(
        i for i, line in enumerate(resp) if line.startswith(b'data: {"type": "message_delta"')
    )
    resp[delta_index] = (
        b'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn", '
        b'"stop_sequence":null}, "usage":{"input_tokens": 120, "cache_read_input_tokens": 100, '
        b'"cache_creation_input_tokens": 20, "output_tokens": 15}}\n'
    )

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncStreamingResponse(resp)
    ) as mock_post:
        provider = AnthropicProvider(EndpointConfig(**chat_config()))
        response = provider.chat_stream(chat.RequestPayload(**chat_payload(stream=True)))
        chunks = [jsonable_encoder(chunk) async for chunk in response]

    mock_post.assert_called_once()
    usage = chunks[-1]["usage"]
    # input_tokens (120) excludes the cache tokens: 120 + 100 + 20
    assert usage["prompt_tokens"] == 240
    assert usage["completion_tokens"] == 15
    assert usage["total_tokens"] == 255
    assert usage["prompt_tokens_details"]["cached_tokens"] == 100


def test_anthropic_adapter_build_chat_usage_with_cached_tokens():
    usage_data = {
        "input_tokens": 50,
        "output_tokens": 20,
        "cache_read_input_tokens": 30,
        "cache_creation_input_tokens": 10,
    }
    usage = AnthropicAdapter._build_chat_usage(usage_data)
    # Anthropic's input_tokens (50) excludes cache tokens, so prompt_tokens = 50 + 30 + 10 = 90
    assert usage.prompt_tokens == 90
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 110
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 30
    assert getattr(usage, "cache_creation_input_tokens") == 10


def test_anthropic_adapter_build_chat_usage_without_cached_tokens():
    usage_data = {
        "input_tokens": 50,
        "output_tokens": 20,
    }
    usage = AnthropicAdapter._build_chat_usage(usage_data)
    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 70
    assert usage.prompt_tokens_details is None
    assert not hasattr(usage, "cache_creation_input_tokens")


def test_anthropic_adapter_build_chat_usage_preserves_provider_specific_fields():
    usage_data = {
        "input_tokens": 50,
        "output_tokens": 20,
        "server_tool_use": {"web_search_requests": 1},
        "service_tier": "standard_only",
    }
    usage = AnthropicAdapter._build_chat_usage(usage_data)

    assert usage.model_dump()["server_tool_use"] == {"web_search_requests": 1}
    assert usage.model_dump()["service_tier"] == "standard_only"
    assert "input_tokens" not in usage.model_dump()


def test_chat_to_model_translates_multimodal_image_content():
    # A user message with OpenAI-format multimodal content (text + an image_url base64
    # data URL) must be translated to Anthropic's native image block; the gateway path
    # is how native anthropic:/ judge URIs reach the model.
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what color?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,QUJD"},
                    },
                ],
            }
        ],
    }

    result = AnthropicAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert result["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "what color?"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
                },
            ],
        }
    ]


def test_chat_to_model_string_content_unchanged():
    # String content must remain a no-op (shared with non-judge gateway traffic).
    payload = {"messages": [{"role": "user", "content": "just text"}]}

    result = AnthropicAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert result["messages"] == [{"role": "user", "content": "just text"}]


_TOOL_PARAMS = {"type": "object", "properties": {"city": {"type": "string"}}}


@pytest.mark.parametrize(
    ("function", "expected_tool"),
    [
        (
            {"name": "get_weather", "parameters": _TOOL_PARAMS},
            {"name": "get_weather", "input_schema": _TOOL_PARAMS},
        ),
        (
            {"name": "get_time", "description": "Get the time"},
            {
                "name": "get_time",
                "description": "Get the time",
                "input_schema": {"type": "object", "properties": {}},
            },
        ),
        (
            {"name": "get_time"},
            {"name": "get_time", "input_schema": {"type": "object", "properties": {}}},
        ),
        (
            {"name": "get_weather", "description": "Get weather", "parameters": _TOOL_PARAMS},
            {"name": "get_weather", "description": "Get weather", "input_schema": _TOOL_PARAMS},
        ),
    ],
    ids=["no-description", "no-parameters", "name-only", "all-fields"],
)
def test_chat_to_model_tool_optional_fields(function, expected_tool):
    payload = chat.RequestPayload(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": function}],
    )

    result = AnthropicAdapter.chat_to_model(
        jsonable_encoder(payload, exclude_none=True), EndpointConfig(**chat_config())
    )

    assert result["tools"] == [expected_tool]


def test_chat_finish_reason_tool_use_is_tool_calls():
    resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [
            {"type": "tool_use", "id": "toolu_A", "name": "get_weather", "input": {"city": "Paris"}}
        ],
        "stop_reason": "tool_use",
        "stop_sequence": None,
        "usage": {"input_tokens": 30, "output_tokens": 40},
    }

    result = AnthropicAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].finish_reason == "tool_calls"


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
    ],
)
def test_chat_finish_reason(stop_reason, expected):
    resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": [{"type": "text", "text": "hi"}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    result = AnthropicAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].finish_reason == expected


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "redacted_thinking", "data": "opaque"}, {"type": "text", "text": "hi"}], "hi"),
        ([{"type": "redacted_thinking", "data": "opaque"}], None),
    ],
)
def test_model_to_chat_skips_redacted_thinking(content, expected):
    resp = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5",
        "content": content,
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }

    result = AnthropicAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].message.content == expected


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("tool_use", "tool_calls"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("refusal", "content_filter"),
        ("end_turn", "stop"),
    ],
)
def test_chat_stream_finish_reason(stop_reason, expected):
    resp = {
        "type": "message_delta",
        "id": "msg_1",
        "model": "claude-sonnet-5",
        "index": 0,
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
    }

    result = AnthropicAdapter.model_to_chat_streaming(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].finish_reason == expected


async def _chat_request_body(payload, stream=False):
    provider = AnthropicProvider(EndpointConfig(**chat_config()))
    if stream:
        mock_client = mock_http_client(MockAsyncStreamingResponse(chat_stream_response()))
        with mock.patch("aiohttp.ClientSession", return_value=mock_client):
            [chunk async for chunk in provider.chat_stream(chat.RequestPayload(**payload))]
    else:
        mock_client = mock_http_client(MockAsyncResponse(chat_response()))
        with mock.patch("aiohttp.ClientSession", return_value=mock_client):
            await provider.chat(chat.RequestPayload(**payload))
    return mock_client.post.call_args[1]["json"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.asyncio
async def test_chat_keeps_cache_control_on_content_parts(stream):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Long document",
                        "cache_control": {"type": "ephemeral"},
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    },
                    {"type": "text", "text": "Question"},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Answer", "cache_control": {"type": "ephemeral"}}
                ],
            },
        ],
    }
    if stream:
        payload["stream"] = True

    body = await _chat_request_body(payload, stream=stream)

    assert body["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Long document",
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="},
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                },
                {"type": "text", "text": "Question"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Answer", "cache_control": {"type": "ephemeral"}}],
        },
    ]


@pytest.mark.asyncio
async def test_chat_without_cache_control_sends_content_parts_unchanged():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                    },
                ],
            }
        ],
    }

    body = await _chat_request_body(payload)

    assert body == {
        "model": "claude-2.1",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this"},
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "iVBORw0KGgo=",
                        },
                    },
                ],
            }
        ],
        "max_tokens": MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("cache_control", "expected_block"),
    [
        (None, {"type": "text", "text": "Long instructions"}),
        (
            {"type": "ephemeral"},
            {
                "type": "text",
                "text": "Long instructions",
                "cache_control": {"type": "ephemeral"},
            },
        ),
        (
            {"type": "ephemeral", "ttl": "1h"},
            {
                "type": "text",
                "text": "Long instructions",
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            },
        ),
    ],
)
@pytest.mark.asyncio
async def test_chat_sends_list_system_content_as_system_blocks(
    cache_control, expected_block, stream
):
    part = {"type": "text", "text": "Long instructions"}
    if cache_control is not None:
        part["cache_control"] = cache_control
    payload = {
        "messages": [
            {"role": "system", "content": [part]},
            {"role": "user", "content": "Hello"},
        ],
    }
    if stream:
        payload["stream"] = True

    body = await _chat_request_body(payload, stream=stream)

    assert body["system"] == [expected_block]
    assert body["messages"] == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_chat_joins_multiple_string_system_messages():
    payload = {
        "messages": [
            {"role": "system", "content": "First"},
            {"role": "system", "content": "Second"},
            {"role": "user", "content": "Hello"},
        ],
    }

    body = await _chat_request_body(payload)

    assert body["system"] == "First\nSecond"


@pytest.mark.asyncio
async def test_chat_mixes_string_and_list_system_messages_into_blocks():
    payload = {
        "messages": [
            {"role": "system", "content": "First"},
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Second", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Third"},
                ],
            },
            {"role": "user", "content": "Hello"},
        ],
    }

    body = await _chat_request_body(payload)

    assert body["system"] == [
        {"type": "text", "text": "First"},
        {"type": "text", "text": "Second", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Third"},
    ]


@pytest.mark.asyncio
async def test_chat_rejects_non_text_parts_in_system_message():
    payload = {
        "messages": [
            {
                "role": "system",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com"}}],
            },
            {"role": "user", "content": "Hello"},
        ],
    }

    with pytest.raises(AIGatewayException, match="only support text content parts") as e:
        await _chat_request_body(payload)
    assert e.value.status_code == 422


@pytest.mark.asyncio
async def test_chat_json_object_response_format_appends_to_list_system():
    payload = {
        "messages": [
            {
                "role": "system",
                "content": [
                    {"type": "text", "text": "Rules", "cache_control": {"type": "ephemeral"}}
                ],
            },
            {"role": "user", "content": "Give me JSON"},
        ],
        "response_format": {"type": "json_object"},
    }

    body = await _chat_request_body(payload)

    assert body["system"][0] == {
        "type": "text",
        "text": "Rules",
        "cache_control": {"type": "ephemeral"},
    }
    assert body["system"][1]["type"] == "text"
    assert "valid JSON object" in body["system"][1]["text"]
    assert len(body["system"]) == 2


@pytest.mark.asyncio
async def test_chat_forwards_unknown_cache_control_ttl_as_is():
    part = {"type": "text", "text": "Doc", "cache_control": {"type": "ephemeral", "ttl": "24h"}}
    payload = {"messages": [{"role": "user", "content": [part]}]}

    body = await _chat_request_body(payload)

    assert body["messages"] == [{"role": "user", "content": [part]}]


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_effort"),
    [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
    ],
)
def test_chat_to_model_translates_reasoning_effort(reasoning_effort, expected_effort):
    payload = chat.RequestPayload(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort=reasoning_effort,
    )

    result = AnthropicAdapter.chat_to_model(
        jsonable_encoder(payload, exclude_none=True), EndpointConfig(**chat_config())
    )

    assert result["output_config"] == {"effort": expected_effort}
    assert "reasoning_effort" not in result


@pytest.mark.parametrize(
    ("model_name", "reasoning_effort", "expected_effort"),
    [
        ("claude-opus-4-5", "none", "low"),
        ("claude-opus-4-5", "high", "high"),
        ("claude-opus-4-5", "xhigh", "high"),
        ("claude-opus-4-5", "max", "high"),
        ("claude-opus-4-5@20251101", "max", "high"),
        ("us.anthropic.claude-opus-4-5-20251101-v1:0", "max", "high"),
        ("claude-opus-4-6", "xhigh", "max"),
        ("claude-sonnet-4-6", "high", "high"),
        ("claude-sonnet-4-6", "xhigh", "max"),
        ("claude-sonnet-4-6", "max", "max"),
        ("claude-opus-4-7", "xhigh", "xhigh"),
        ("claude-opus-4-7", "max", "max"),
        ("claude-sonnet-5", "xhigh", "xhigh"),
    ],
)
def test_chat_to_model_clamps_reasoning_effort_to_supported_levels(
    model_name, reasoning_effort, expected_effort
):
    config = chat_config()
    config["model"]["name"] = model_name
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": reasoning_effort,
    }

    result = AnthropicAdapter.chat_to_model(payload, EndpointConfig(**config))

    assert result["output_config"] == {"effort": expected_effort}


def test_chat_to_model_merges_reasoning_effort_with_response_format():
    schema = {"type": "object", "properties": {"label": {"type": "string"}}}
    payload = chat.RequestPayload(
        messages=[{"role": "user", "content": "hi"}],
        reasoning_effort="high",
        response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": schema}},
    )

    result = AnthropicAdapter.chat_to_model(
        jsonable_encoder(payload, exclude_none=True), EndpointConfig(**chat_config())
    )

    assert result["output_config"] == {
        "effort": "high",
        "format": {
            "type": "json_schema",
            "schema": {**schema, "additionalProperties": False},
        },
    }
    assert "reasoning_effort" not in result


def test_chat_to_model_without_reasoning_effort_omits_output_config():
    payload = {"messages": [{"role": "user", "content": "hi"}]}

    result = AnthropicAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert "output_config" not in result
