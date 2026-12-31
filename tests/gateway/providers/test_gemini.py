import json
from unittest import mock

import pytest
from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError

from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.base import PassthroughAction
from mlflow.gateway.providers.gemini import GeminiAdapter, GeminiProvider
from mlflow.gateway.schemas import chat, completions, embeddings

from tests.gateway.tools import (
    MockAsyncResponse,
    MockAsyncStreamingResponse,
    mock_http_client,
)


def completions_config():
    return {
        "name": "completions",
        "endpoint_type": "llm/v1/completions",
        "model": {
            "provider": "gemini",
            "name": "gemini-2.0-flash",
            "config": {
                "gemini_api_key": "key",
            },
        },
    }


def chat_config():
    return {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "gemini",
            "name": "gemini-2.0-flash",
            "config": {
                "gemini_api_key": "key",
            },
        },
    }


def embedding_config():
    return {
        "name": "embeddings",
        "endpoint_type": "llm/v1/embeddings",
        "model": {
            "provider": "gemini",
            "name": "text-embedding-004",
            "config": {
                "gemini_api_key": "key",
            },
        },
    }


@pytest.fixture(params=[None, "https://gemini.example.com/relay/v1beta/models"])
def api_base(request):
    return request.param


@pytest.mark.parametrize(
    ("api_base", "expected_base"),
    [
        ("https://gemini.example.com", "https://gemini.example.com/v1beta/models"),
        ("https://gemini.example.com/", "https://gemini.example.com/v1beta/models"),
        ("https://gemini.example.com/relay/", "https://gemini.example.com/relay/v1beta/models"),
        ("https://gemini.example.com/relay/v1/", "https://gemini.example.com/relay/v1/models"),
        ("https://gemini.example.com/v1alpha", "https://gemini.example.com/v1alpha/models"),
        ("https://gemini.example.com/v1beta/", "https://gemini.example.com/v1beta/models"),
        ("https://gemini.example.com/v1/models/", "https://gemini.example.com/v1/models"),
        ("https://gemini.example.com/v1alpha/models", "https://gemini.example.com/v1alpha/models"),
        ("https://gemini.example.com/v1beta/models/", "https://gemini.example.com/v1beta/models"),
        (
            "https://gemini.example.com/v1beta1",
            "https://gemini.example.com/v1beta1/v1beta/models",
        ),
        (
            "https://gemini.example.com/relay/v1beta/?tenant=acme",
            "https://gemini.example.com/relay/v1beta/models?tenant=acme",
        ),
        (
            "https://gemini.example.com/relay/v1beta/models/?tenant=acme",
            "https://gemini.example.com/relay/v1beta/models?tenant=acme",
        ),
    ],
)
def test_gemini_base_url(api_base, expected_base):
    config = chat_config()
    config["model"]["config"]["gemini_api_base"] = api_base
    provider = GeminiProvider(EndpointConfig(**config))

    assert provider.base_url == expected_base
    base_path, _, query = expected_base.partition("?")
    query_suffix = f"?{query}" if query else ""
    assert (
        provider.get_endpoint_url("llm/v1/chat")
        == f"{base_path}/gemini-2.0-flash:generateContent{query_suffix}"
    )
    assert (
        provider.get_endpoint_url("llm/v1/embeddings")
        == f"{base_path}/gemini-2.0-flash:embedContent{query_suffix}"
    )


@pytest.mark.parametrize(
    "api_base",
    [
        "https://gemini.example.com/models",
        "https://gemini.example.com/gemini/models",
        "https://gemini.example.com/gemini/models///?flag=&tenant=acme",
        "https://gemini.example.com/v1beta1/models",
    ],
)
def test_gemini_api_base_rejects_unversioned_models(api_base):
    config = chat_config()
    config["model"]["config"]["gemini_api_base"] = api_base

    with pytest.raises(
        ValidationError,
        match="gemini_api_base ending in /models must include a supported API version",
    ):
        EndpointConfig(**config)


def fake_single_embedding_response():
    return {"embeddings": [{"values": [0.1, 0.2, 0.3]}]}


def fake_batch_embedding_response():
    return {"embeddings": [{"values": [0.1, 0.2, 0.3]}, {"values": [0.4, 0.5, 0.6]}]}


def fake_completion_response():
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Why did the chicken cross the road? To get to the other side."}
                    ]
                },
                "finishReason": "stop",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 10,
            "totalTokenCount": 15,
        },
    }


def fake_chat_response():
    return {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "Why did the chicken cross the road? To get to the other side."}
                    ]
                },
                "finishReason": "stop",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 6,
            "candidatesTokenCount": 12,
            "totalTokenCount": 18,
        },
    }


def test_get_headers_uses_server_key_by_default():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    merged = provider._get_headers(headers={"x-goog-api-key": "client-key", "X-Custom": "value"})
    assert merged["x-goog-api-key"] == "key"
    assert merged["X-Custom"] == "value"


def test_get_headers_drops_client_auth_headers():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    merged = provider._get_headers(
        headers={
            "authorization": "Bearer client-token",
            "x-goog-api-key": "client-key",
            "X-Custom": "value",
        }
    )
    assert merged["x-goog-api-key"] == "key"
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
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    merged = provider._get_headers(
        headers={"x-goog-api-key": "client-key", "user-agent": user_agent}
    )
    assert merged["x-goog-api-key"] == "client-key"


@pytest.mark.asyncio
async def test_gemini_single_embedding(api_base):
    config = embedding_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {"input": "This is a test embedding."}

    expected_payload = {"content": {"parts": [{"text": "This is a test embedding."}]}}
    expected_base = api_base or "https://generativelanguage.googleapis.com/v1beta/models"
    expected_url = f"{expected_base}/text-embedding-004:embedContent"

    with mock.patch(
        "aiohttp.ClientSession.post",
        return_value=MockAsyncResponse(fake_single_embedding_response()),
    ) as mock_post:
        response = await provider.embeddings(embeddings.RequestPayload(**payload))

    expected_data = [embeddings.EmbeddingObject(embedding=[0.1, 0.2, 0.3], index=0)]
    expected_response = {
        "object": "list",
        "data": jsonable_encoder(expected_data),
        "model": "text-embedding-004",
        "usage": {"prompt_tokens": None, "total_tokens": None},
    }
    assert jsonable_encoder(response) == expected_response

    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_gemini_batch_embedding():
    config = embedding_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {"input": ["Test embedding 1.", "Test embedding 2."]}

    expected_payload = {
        "requests": [
            {
                "model": "models/text-embedding-004",
                "content": {"parts": [{"text": "Test embedding 1."}]},
            },
            {
                "model": "models/text-embedding-004",
                "content": {"parts": [{"text": "Test embedding 2."}]},
            },
        ]
    }
    expected_url = "https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:batchEmbedContents"

    with mock.patch(
        "aiohttp.ClientSession.post",
        return_value=MockAsyncResponse(fake_batch_embedding_response()),
    ) as mock_post:
        response = await provider.embeddings(embeddings.RequestPayload(**payload))

    expected_data = [
        embeddings.EmbeddingObject(embedding=[0.1, 0.2, 0.3], index=0),
        embeddings.EmbeddingObject(embedding=[0.4, 0.5, 0.6], index=1),
    ]
    expected_response = {
        "object": "list",
        "data": jsonable_encoder(expected_data),
        "model": "text-embedding-004",
        "usage": {"prompt_tokens": None, "total_tokens": None},
    }

    assert jsonable_encoder(response) == expected_response

    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_gemini_completions(api_base):
    config = completions_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {
        "prompt": "Tell me a joke",
        "temperature": 0.1,
        "top_p": 1,
        "stop": ["\n"],
        "n": 1,
        "max_tokens": 50,
        "top_k": 40,
    }

    expected_payload = {
        "contents": [{"role": "user", "parts": [{"text": "Tell me a joke"}]}],
        "generationConfig": {
            "temperature": 0.1,
            "topP": 1,
            "stopSequences": ["\n"],
            "candidateCount": 1,
            "maxOutputTokens": 50,
            "topK": 40,
        },
    }
    expected_base = api_base or "https://generativelanguage.googleapis.com/v1beta/models"
    expected_url = f"{expected_base}/gemini-2.0-flash:generateContent"

    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(fake_completion_response()),
        ) as mock_post,
    ):
        response = await provider.completions(completions.RequestPayload(**payload))

    expected_choices = [
        completions.Choice(
            index=0,
            text="Why did the chicken cross the road? To get to the other side.",
            finish_reason="stop",
        )
    ]
    expected_response = {
        "id": None,
        "created": 1234567890,
        "object": "text_completion",
        "model": "gemini-2.0-flash",
        "choices": jsonable_encoder(expected_choices),
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 10,
            "total_tokens": 15,
        },
    }

    assert jsonable_encoder(response) == expected_response
    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "exclude_keys", "expected_msg"),
    [
        ({"stopSequences": ["\n"]}, ["stop"], "Invalid parameter stopSequences. Use stop instead."),
        ({"candidateCount": 1}, [], "Invalid parameter candidateCount. Use n instead."),
        ({"maxOutputTokens": 50}, [], "Invalid parameter maxOutputTokens. Use max_tokens instead."),
        ({"topK": 40}, [], "Invalid parameter topK. Use top_k instead."),
    ],
)
async def test_invalid_parameters_completions(override, exclude_keys, expected_msg):
    config = completions_config()
    provider = GeminiProvider(EndpointConfig(**config))

    base_payload = {
        "prompt": "Tell me a joke",
        "temperature": 0.1,
        "top_p": 0.9,
        "stop": ["\n"],
        "n": 1,
        "max_tokens": 50,
        "top_k": 40,
    }

    payload = {k: v for k, v in base_payload.items() if k not in exclude_keys}
    payload.update(override)

    with pytest.raises(AIGatewayException, match=expected_msg):
        await provider.completions(completions.RequestPayload(**payload))


@pytest.mark.asyncio
async def test_gemini_chat():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {
        "messages": [
            {"role": "system", "content": "You are a helpful assistant"},
            {"role": "user", "content": "Tell me a joke"},
        ],
        "temperature": 0.1,
        "top_p": 1,
        "stop": ["\n"],
        "n": 1,
        "max_tokens": 100,
        "top_k": 40,
    }

    expected_payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "Tell me a joke"}]},
        ],
        "system_instruction": {"parts": [{"text": "You are a helpful assistant"}]},
        "generationConfig": {
            "temperature": 0.1,
            "topP": 1,
            "stopSequences": ["\n"],
            "candidateCount": 1,
            "maxOutputTokens": 100,
            "topK": 40,
        },
    }
    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    )

    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(fake_chat_response()),
        ) as mock_post,
    ):
        response = await provider.chat(chat.RequestPayload(**payload))

    expected_choices = [
        chat.Choice(
            index=0,
            message=chat.ResponseMessage(
                role="assistant",
                content="Why did the chicken cross the road? To get to the other side.",
            ),
            finish_reason="stop",
        )
    ]
    expected_response = {
        "id": "gemini-chat-1234567890",
        "created": 1234567890,
        "object": "chat.completion",
        "model": "gemini-2.0-flash",
        "provider": "gemini",
        "choices": jsonable_encoder(expected_choices),
        "usage": {
            "prompt_tokens": 6,
            "completion_tokens": 12,
            "total_tokens": 18,
        },
    }

    assert jsonable_encoder(response) == expected_response
    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_gemini_chat_with_max_completion_tokens():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 500,
    }

    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(fake_chat_response()),
        ) as mock_post,
    ):
        await provider.chat(chat.RequestPayload(**payload))

    call_kwargs = mock_post.call_args[1]
    assert call_kwargs["json"]["generationConfig"]["maxOutputTokens"] == 500


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("override", "exclude_keys", "expected_msg"),
    [
        ({"stopSequences": ["\n"]}, ["stop"], "Invalid parameter stopSequences. Use stop instead."),
        ({"candidateCount": 1}, [], "Invalid parameter candidateCount. Use n instead."),
        (
            {"maxOutputTokens": 100},
            [],
            "Invalid parameter maxOutputTokens. Use max_tokens instead.",
        ),
        ({"topK": 40}, [], "Invalid parameter topK. Use top_k instead."),
    ],
)
async def test_invalid_parameters_chat(override, exclude_keys, expected_msg):
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))

    base_payload = {
        "messages": [{"role": "user", "content": "Tell me a joke"}],
        "temperature": 0.1,
        "top_p": 0.9,
        "stop": ["\n"],
        "n": 1,
        "max_tokens": 100,
        "top_k": 40,
    }

    payload = {k: v for k, v in base_payload.items() if k not in exclude_keys}
    payload.update(override)

    with pytest.raises(AIGatewayException, match=expected_msg):
        await provider.chat(chat.RequestPayload(**payload))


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


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("tool_choice", "expected_config"),
    [
        (None, None),
        ("auto", None),
        ("none", {"mode": "NONE"}),
        ("required", {"mode": "ANY"}),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"mode": "ANY", "allowedFunctionNames": ["get_weather"]},
        ),
    ],
)
@pytest.mark.asyncio
async def test_gemini_chat_tool_choice(tool_choice, expected_config, stream):
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=stream)
    payload["tool_choice"] = tool_choice
    payload["tools"].append({
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get a weather forecast.",
            "parameters": {"type": "object", "properties": {}},
        },
    })
    response = (
        MockAsyncStreamingResponse(chat_stream_response())
        if stream
        else MockAsyncResponse(fake_chat_response())
    )
    mock_client = mock_http_client(response)
    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        request = chat.RequestPayload(**payload)
        if stream:
            chunks = [chunk async for chunk in provider.chat_stream(request)]
            assert chunks
        else:
            await provider.chat(request)

    mock_client.post.assert_called_once()
    sent_payload = mock_client.post.call_args.kwargs["json"]
    assert len(sent_payload["tools"][0]["functionDeclarations"]) == 2
    assert "tool_choice" not in sent_payload
    if expected_config is None:
        assert "toolConfig" not in sent_payload
    else:
        assert sent_payload["toolConfig"] == {"functionCallingConfig": expected_config}


@pytest.mark.parametrize("tools", [None, []])
@pytest.mark.parametrize(
    "tool_choice",
    ["auto", "none", "required", {"type": "function", "function": {"name": "get_weather"}}],
)
def test_gemini_tool_choice_without_tools(tools, tool_choice):
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": tools,
        "tool_choice": tool_choice,
    }
    config = EndpointConfig(**chat_config())
    result = GeminiAdapter.chat_to_model(payload, config)
    assert "tools" not in result
    assert "toolConfig" not in result


@pytest.mark.asyncio
async def test_gemini_chat_function_calling():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = chat_function_calling_payload()

    expected_payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "What's the weather like in Singapore today?"}]}
        ],
        "generationConfig": {"temperature": 0.5, "candidateCount": 1},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get current temperature for a given location.",
                        "parametersJsonSchema": {
                            "properties": {
                                "location": {"type": "string", "description": "The name of a city"}
                            },
                            "type": "object",
                            "required": ["location"],
                        },
                    }
                ]
            }
        ],
    }

    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    )

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"location": "Singapore"},
                            },
                        },
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ]
    }

    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(resp),
        ) as mock_post,
    ):
        response = await provider.chat(chat.RequestPayload(**payload))

    expected_response = {
        "id": "gemini-chat-1234567890",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gemini-2.0-flash",
        "provider": "gemini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_c8800a29b7c6d0e92541b3fa793048ab",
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
        "usage": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        },
    }

    assert jsonable_encoder(response) == expected_response
    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_gemini_chat_multi_function_calling():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {
        "messages": [
            {"role": "user", "content": "What's the temperature and humidity in Singapore today?"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_temperature",
                    "description": "Get current temperature for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "The name of a city"}
                        },
                        "required": ["location"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_humidity",
                    "description": "Get current humidity for a given location.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "The name of a city"}
                        },
                        "required": ["location"],
                    },
                },
            },
        ],
    }
    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    )

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_temperature",
                                "args": {"location": "Singapore"},
                            },
                        },
                        {
                            "functionCall": {
                                "name": "get_humidity",
                                "args": {"location": "Singapore"},
                            },
                        },
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ]
    }

    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(resp),
        ) as mock_post,
    ):
        response = await provider.chat(chat.RequestPayload(**payload))

    expected_response = {
        "id": "gemini-chat-1234567890",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gemini-2.0-flash",
        "provider": "gemini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_e03eff58ce9e84e7ee3153e687f71dd3",
                            "type": "function",
                            "function": {
                                "name": "get_temperature",
                                "arguments": '{"location": "Singapore"}',
                            },
                        },
                        {
                            "id": "call_de04a6aa496c33afdd792f8424259d12",
                            "type": "function",
                            "function": {
                                "name": "get_humidity",
                                "arguments": '{"location": "Singapore"}',
                            },
                        },
                    ],
                    "refusal": None,
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
    }

    assert jsonable_encoder(response) == expected_response
    mock_post.assert_called_once_with(
        expected_url,
        json=mock.ANY,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_gemini_chat_function_calling_second_turn():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = chat_function_calling_payload()

    payload["messages"].extend([
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_001",
                    "function": {
                        "arguments": '{"location": "Singapore"}',
                        "name": "get_weather",
                    },
                    "type": "function",
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": '{"temperature": 31.2, "condition": "sunny"}',
        },
    ])

    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    )

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": (
                                "The weather in Singapore today is sunny with a "
                                "temperature of 31.2 degrees."
                            )
                        }
                    ]
                },
                "finishReason": "stop",
            }
        ]
    }
    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(resp),
        ) as mock_post,
    ):
        response = await provider.chat(chat.RequestPayload(**payload))

    assert jsonable_encoder(response) == {
        "id": "gemini-chat-1234567890",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gemini-2.0-flash",
        "provider": "gemini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": (
                        "The weather in Singapore today is sunny with "
                        "a temperature of 31.2 degrees."
                    ),
                    "tool_calls": None,
                    "refusal": None,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        },
    }

    expected_payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "What's the weather like in Singapore today?"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call_001",
                            "name": "get_weather",
                            "args": {"location": "Singapore"},
                        }
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call_001",
                            "name": "get_weather",
                            "response": {"temperature": 31.2, "condition": "sunny"},
                        }
                    }
                ],
            },
        ],
        "generationConfig": {"temperature": 0.5, "candidateCount": 1},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get current temperature for a given location.",
                        "parametersJsonSchema": {
                            "properties": {
                                "location": {"type": "string", "description": "The name of a city"}
                            },
                            "type": "object",
                            "required": ["location"],
                        },
                    }
                ]
            }
        ],
    }

    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    ("content", "expected_response"),
    [
        (
            "Status: 200 OK\nThe page loaded fine.",
            {"result": "Status: 200 OK\nThe page loaded fine."},
        ),
        ("", {"result": ""}),
        ('{"temperature": 31.2}', {"temperature": 31.2}),
        ("42", {"result": 42}),
        ('["sunny", "windy"]', {"result": ["sunny", "windy"]}),
        ([{"type": "text", "text": "sunny"}], {"result": [{"type": "text", "text": "sunny"}]}),
    ],
)
@pytest.mark.asyncio
async def test_gemini_chat_function_calling_tool_result_content(content, expected_response):
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload()
    payload["messages"].extend([
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_001",
                    "function": {"arguments": '{"location": "Singapore"}', "name": "get_weather"},
                    "type": "function",
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_001", "content": content},
    ])
    resp = {"candidates": [{"content": {"parts": [{"text": "Sunny."}]}, "finishReason": "stop"}]}

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        await provider.chat(chat.RequestPayload(**payload))

    mock_post.assert_called_once()
    assert mock_post.call_args.kwargs["json"]["contents"][-1] == {
        "role": "user",
        "parts": [
            {
                "functionResponse": {
                    "id": "call_001",
                    "name": "get_weather",
                    "response": expected_response,
                }
            }
        ],
    }


def _weather_tool_call(call_id, location):
    return {
        "id": call_id,
        "function": {"arguments": json.dumps({"location": location}), "name": "get_weather"},
        "type": "function",
    }


@pytest.mark.asyncio
async def test_gemini_chat_function_calling_parallel_calls():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload()
    payload["messages"].extend([
        {
            "role": "assistant",
            "tool_calls": [
                _weather_tool_call("call_001", "Singapore"),
                _weather_tool_call("call_002", "Tokyo"),
            ],
        },
        {"role": "tool", "tool_call_id": "call_001", "content": '{"temperature": 31.2}'},
        {"role": "tool", "tool_call_id": "call_002", "content": '{"temperature": 18.0}'},
    ])
    resp = {"candidates": [{"content": {"parts": [{"text": "Sunny."}]}, "finishReason": "stop"}]}

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        await provider.chat(chat.RequestPayload(**payload))

    mock_post.assert_called_once()
    # Gemini returns 400 unless a turn with N function calls is answered by one user turn
    # holding N function responses.
    assert mock_post.call_args.kwargs["json"]["contents"][1:] == [
        {
            "role": "model",
            "parts": [
                {
                    "functionCall": {
                        "id": "call_001",
                        "name": "get_weather",
                        "args": {"location": "Singapore"},
                    }
                },
                {
                    "functionCall": {
                        "id": "call_002",
                        "name": "get_weather",
                        "args": {"location": "Tokyo"},
                    }
                },
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_001",
                        "name": "get_weather",
                        "response": {"temperature": 31.2},
                    }
                },
                {
                    "functionResponse": {
                        "id": "call_002",
                        "name": "get_weather",
                        "response": {"temperature": 18.0},
                    }
                },
            ],
        },
    ]


@pytest.mark.asyncio
async def test_gemini_chat_function_calling_sequential_calls_keep_separate_response_turns():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload()
    payload["messages"].extend([
        {"role": "assistant", "tool_calls": [_weather_tool_call("call_001", "Singapore")]},
        {"role": "tool", "tool_call_id": "call_001", "content": '{"temperature": 31.2}'},
        {"role": "assistant", "tool_calls": [_weather_tool_call("call_002", "Tokyo")]},
        {"role": "tool", "tool_call_id": "call_002", "content": '{"temperature": 18.0}'},
    ])
    resp = {"candidates": [{"content": {"parts": [{"text": "Sunny."}]}, "finishReason": "stop"}]}

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        await provider.chat(chat.RequestPayload(**payload))

    mock_post.assert_called_once()
    contents = mock_post.call_args.kwargs["json"]["contents"]
    assert [(c["role"], len(c["parts"])) for c in contents] == [
        ("user", 1),
        ("model", 1),
        ("user", 1),
        ("model", 1),
        ("user", 1),
    ]


@pytest.mark.parametrize("tool_message", [{"tool_call_id": "call_002"}, {}])
@pytest.mark.asyncio
async def test_gemini_chat_function_calling_unmatched_tool_call_id(tool_message):
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload()
    payload["messages"].extend([
        {"role": "assistant", "tool_calls": [_weather_tool_call("call_001", "Singapore")]},
        {"role": "tool", "content": '{"temperature": 31.2}', **tool_message},
    ])

    with pytest.raises(AIGatewayException, match="does not match any tool call") as exc_info:
        await provider.chat(chat.RequestPayload(**payload))
    assert exc_info.value.status_code == 422


@pytest.mark.asyncio
async def test_gemini_chat_function_calling_thought_signature():
    config = chat_config()
    provider = GeminiProvider(EndpointConfig(**config))
    payload = chat_function_calling_payload()

    payload["messages"].extend([
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_001",
                    "function": {
                        "arguments": '{"location": "Singapore"}',
                        "name": "get_weather",
                    },
                    "type": "function",
                    "thought_signature": "opaque_thought_sig_token",
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_001",
            "content": '{"temperature": 31.2, "condition": "sunny"}',
        },
    ])

    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    )

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "functionCall": {
                                "name": "get_weather",
                                "args": {"location": "Kuala Lumpur"},
                                "id": "call_002",
                            },
                            "thoughtSignature": "new_thought_sig_token",
                        },
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ]
    }
    with (
        mock.patch("time.time", return_value=1234567890),
        mock.patch(
            "aiohttp.ClientSession.post",
            return_value=MockAsyncResponse(resp),
        ) as mock_post,
    ):
        response = await provider.chat(chat.RequestPayload(**payload))

    assert response.choices[0].message.tool_calls[0].thought_signature == "new_thought_sig_token"

    expected_payload = {
        "contents": [
            {"role": "user", "parts": [{"text": "What's the weather like in Singapore today?"}]},
            {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {
                            "id": "call_001",
                            "name": "get_weather",
                            "args": {"location": "Singapore"},
                        },
                        "thoughtSignature": "opaque_thought_sig_token",
                    }
                ],
            },
            {
                "role": "user",
                "parts": [
                    {
                        "functionResponse": {
                            "id": "call_001",
                            "name": "get_weather",
                            "response": {"temperature": 31.2, "condition": "sunny"},
                        }
                    }
                ],
            },
        ],
        "generationConfig": {"temperature": 0.5, "candidateCount": 1},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Get current temperature for a given location.",
                        "parametersJsonSchema": {
                            "properties": {
                                "location": {"type": "string", "description": "The name of a city"}
                            },
                            "type": "object",
                            "required": ["location"],
                        },
                    }
                ]
            }
        ],
    }

    mock_post.assert_called_once_with(
        expected_url,
        json=expected_payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"location": "Paris"},
                    "id": "call_001",
                },
                "thoughtSignature": "sig_token",
            },
            id="sibling-of-functionCall",
        ),
        pytest.param(
            {
                "functionCall": {
                    "name": "get_weather",
                    "args": {"location": "Paris"},
                    "id": "call_001",
                    "thoughtSignature": "sig_token",
                },
            },
            id="nested-in-functionCall",
        ),
    ],
)
def test_gemini_function_call_thought_signature_response(part):
    # thoughtSignature is documented as a sibling of functionCall on the Part, but some
    # responses have been observed with it nested inside functionCall instead. The adapter
    # must not silently drop the signature in either case.
    choice = GeminiAdapter._convert_function_call_to_openai_choice(
        content_parts=[part],
        finish_reason="stop",
        choice_idx=0,
        stream=False,
    )
    assert choice.message.tool_calls[0].thought_signature == "sig_token"


def _mixed_parts_response(parts):
    return {
        "candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
    }


_TEXT_PART = {"text": "Let me look that up."}
_CALL_PART = {"functionCall": {"name": "get_weather", "args": {"city": "Baku"}, "id": "call_1"}}


@pytest.mark.parametrize(
    "parts",
    [[_TEXT_PART, _CALL_PART], [_CALL_PART, _TEXT_PART]],
    ids=["text-then-call", "call-then-text"],
)
def test_gemini_chat_mixed_text_and_function_call_parts(parts):
    config = EndpointConfig(**chat_config())
    resp = GeminiAdapter.model_to_chat(_mixed_parts_response(parts), config)

    message = resp.choices[0].message
    assert message.content == "Let me look that up."
    assert [(c.id, c.function.name, c.function.arguments) for c in message.tool_calls] == [
        ("call_1", "get_weather", '{"city": "Baku"}')
    ]


@pytest.mark.parametrize(
    "parts",
    [[_TEXT_PART, _CALL_PART], [_CALL_PART, _TEXT_PART]],
    ids=["text-then-call", "call-then-text"],
)
def test_gemini_chat_streaming_mixed_text_and_function_call_parts(parts):
    config = EndpointConfig(**chat_config())
    resp = GeminiAdapter.model_to_chat_streaming(_mixed_parts_response(parts), config)

    delta = resp.choices[0].delta
    assert delta.content == "Let me look that up."
    assert [(c.id, c.function.name, c.function.arguments) for c in delta.tool_calls] == [
        ("call_1", "get_weather", '{"city": "Baku"}')
    ]


def chat_stream_response():
    return [
        b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}],"'
        b'id":"test-id","object":"chat.completion.chunk","created":1,"model":"test"}\n',
        b"\n",
        b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"stop"}],"'
        b'id":"test-id","object":"chat.completion.chunk","created":1,"model":"test"}\n',
        b"\n",
        b"data: [DONE]\n",
    ]


def chat_stream_response_incomplete():
    return [
        b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}],"'
        b'id":"test-id","object":"chat.completion.chunk",',
        b'"created":1,"model":"test"}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"stop"}],"'
        b'id":"test-id","object":"chat.completion.chunk","created":1,"model":"test"}\n',
        b"\n",
        b"data: [DONE]\n",
    ]


@pytest.mark.asyncio
async def test_gemini_chat_stream_raises_on_in_band_error():
    resp = [
        *chat_stream_response()[:2],
        b'data: {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}}\n',
        b"\n",
    ]
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = {"messages": [{"role": "user", "content": "Tell me a joke"}]}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        stream = provider.chat_stream(chat.RequestPayload(**payload))
        first = await anext(stream)
        with pytest.raises(
            AIGatewayException, match="Gemini returned INTERNAL while streaming: Internal error"
        ) as exc_info:
            await anext(stream)
    assert first.choices[0].delta.content == "a"
    assert exc_info.value.status_code == 502


@pytest.mark.parametrize("resp", [chat_stream_response(), chat_stream_response_incomplete()])
@pytest.mark.asyncio
async def test_gemini_chat_stream(resp, api_base):
    config = chat_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {"messages": [{"role": "user", "content": "Tell me a joke"}]}

    with (
        mock.patch("time.time", return_value=1),
        mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_build_client,
    ):
        stream = provider.chat_stream(chat.RequestPayload(**payload))
        chunks = [jsonable_encoder(chunk) async for chunk in stream]

    assert chunks == [
        {
            "id": "gemini-chat-stream-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-2.0-flash",
            "provider": "gemini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": None,
                    "delta": {
                        "role": "assistant",
                        "content": "a",
                        "tool_calls": None,
                    },
                }
            ],
            "usage": None,
        },
        {
            "id": "gemini-chat-stream-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-2.0-flash",
            "provider": "gemini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "delta": {
                        "role": "assistant",
                        "content": "b",
                        "tool_calls": None,
                    },
                }
            ],
            "usage": None,
        },
    ]

    mock_build_client.assert_called_once()

    expected_base = api_base or "https://generativelanguage.googleapis.com/v1beta/models"
    expected_url = f"{expected_base}/gemini-2.0-flash:streamGenerateContent?alt=sse"

    mock_client.post.assert_called_once_with(
        expected_url,
        json=mock.ANY,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("split_across_chunks", [False, True])
async def test_gemini_chat_stream_parallel_tool_calls_get_distinct_indices(split_across_chunks):
    call_a = {"functionCall": {"name": "get_weather", "args": {"city": "Baku"}}}
    call_b = {"functionCall": {"name": "get_time", "args": {"tz": "UTC"}}}
    part_groups = [[call_a], [call_b]] if split_across_chunks else [[call_a, call_b]]
    resp = [
        line
        for parts in part_groups
        for line in (
            b"data: "
            + json.dumps({"candidates": [{"content": {"parts": parts}}]}).encode()
            + b"\n",
            b"\n",
        )
    ] + [b"data: [DONE]\n"]
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=True)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_session.assert_called_once()
    mock_client.post.assert_called_once()
    calls = [tc for c in chunks for tc in c.choices[0].delta.tool_calls]
    assert [(tc.index, tc.function.name) for tc in calls] == [(0, "get_weather"), (1, "get_time")]
    assert [json.loads(tc.function.arguments) for tc in calls] == [
        {"city": "Baku"},
        {"tz": "UTC"},
    ]


@pytest.mark.asyncio
async def test_gemini_chat_stream_tool_call_indices_are_per_candidate():
    call_a = {"functionCall": {"name": "get_weather", "args": {}}}
    call_b = {"functionCall": {"name": "get_time", "args": {}}}
    call_c = {"functionCall": {"name": "get_date", "args": {}}}
    chunks_in = [
        {
            "candidates": [
                {"content": {"parts": [call_a]}},
                {"content": {"parts": [call_a, call_b]}},
            ]
        },
        {"candidates": [{"content": {"parts": [call_c]}}, {"content": {"parts": [call_c]}}]},
    ]
    resp = [line for c in chunks_in for line in (b"data: " + json.dumps(c).encode() + b"\n", b"\n")]
    resp.append(b"data: [DONE]\n")
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=True)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_session.assert_called_once()
    mock_client.post.assert_called_once()
    by_candidate = {0: [], 1: []}
    for c in chunks:
        for choice in c.choices:
            by_candidate[choice.index] += [tc.index for tc in choice.delta.tool_calls]
    assert by_candidate == {0: [0, 1], 1: [0, 1, 2]}


@pytest.mark.asyncio
async def test_gemini_chat_stream_tool_call_indices_use_candidate_api_index():
    call_a = {"functionCall": {"name": "get_weather", "args": {}}}
    call_b = {"functionCall": {"name": "get_time", "args": {}}}
    # Each chunk carries a single candidate, so list position differs from the API index.
    chunks_in = [
        {"candidates": [{"index": 1, "content": {"parts": [call_a]}}]},
        {"candidates": [{"index": 0, "content": {"parts": [call_a]}}]},
        {"candidates": [{"index": 1, "content": {"parts": [call_b]}}]},
    ]
    resp = [line for c in chunks_in for line in (b"data: " + json.dumps(c).encode() + b"\n", b"\n")]
    resp.append(b"data: [DONE]\n")
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=True)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_session.assert_called_once()
    mock_client.post.assert_called_once()
    by_candidate = {0: [], 1: []}
    for c in chunks:
        for choice in c.choices:
            by_candidate[choice.index] += [
                (tc.index, tc.function.name) for tc in choice.delta.tool_calls
            ]
    assert by_candidate == {0: [(0, "get_weather")], 1: [(0, "get_weather"), (1, "get_time")]}


def chat_function_calling_stream_response():
    return [
        b'data: {"candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", '
        b'"args": {"location": "Singapore"}}}],"role": "model"},"finishReason": "STOP","index": 0'
        b"}]}\n",
        b"\n",
        b"data: [DONE]\n",
    ]


@pytest.mark.asyncio
async def test_gemini_chat_function_calling_stream():
    config = chat_config()
    resp = chat_function_calling_stream_response()
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**config))
    payload = chat_function_calling_payload(stream=True)

    with (
        mock.patch("time.time", return_value=1),
        mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_build_client,
    ):
        stream = provider.chat_stream(chat.RequestPayload(**payload))
        chunks = [jsonable_encoder(chunk) async for chunk in stream]

    assert chunks == [
        {
            "id": "gemini-chat-stream-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gemini-2.0-flash",
            "provider": "gemini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "delta": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_c8800a29b7c6d0e92541b3fa793048ab",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"location": "Singapore"}',
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": None,
        }
    ]

    mock_build_client.assert_called_once()

    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:streamGenerateContent?alt=sse"
    )

    mock_client.post.assert_called_once_with(
        expected_url,
        json=mock.ANY,
        timeout=mock.ANY,
        allow_redirects=False,
    )


def completions_stream_response():
    return [
        b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}],"'
        b'id":"test-id","object":"text_completion.chunk","created":1,"model":"test"}\n',
        b"\n",
        b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"stop"}],"'
        b'id":"test-id","object":"text_completion.chunk","created":1,"model":"test"}\n',
        b"\n",
        b"data: [DONE]\n",
    ]


def completions_stream_response_incomplete():
    return [
        b'data: {"candidates":[{"content":{"parts":[{"text":"a"}]},"finishReason":null}],"'
        b'id":"test-id","object":"text_completion.chunk",',
        b'"created":1,"model":"test"}\n\n'
        b'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"stop"}],"'
        b'id":"test-id","object":"text_completion.chunk",',
        b'"created":1,"model":"test"}\n\n',
        b"data: [DONE]\n",
    ]


@pytest.mark.asyncio
async def test_gemini_completions_stream_raises_on_in_band_error():
    resp = [
        *completions_stream_response()[:2],
        b'data: {"error": {"code": 500, "message": "Internal error", "status": "INTERNAL"}}\n',
        b"\n",
    ]
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**completions_config()))
    payload = {"prompt": "Recite the song jhony jhony yes papa"}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        stream = provider.completions_stream(completions.RequestPayload(**payload))
        first = await anext(stream)
        with pytest.raises(
            AIGatewayException, match="Gemini returned INTERNAL while streaming: Internal error"
        ) as exc_info:
            await anext(stream)
    assert first.choices[0].text == "a"
    assert exc_info.value.status_code == 502


@pytest.mark.parametrize(
    "resp", [completions_stream_response(), completions_stream_response_incomplete()]
)
@pytest.mark.asyncio
async def test_gemini_completions_stream(resp):
    config = completions_config()
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))

    provider = GeminiProvider(EndpointConfig(**config))
    payload = {"prompt": "Recite the song jhony jhony yes papa"}

    with (
        mock.patch("time.time", return_value=1),
        mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_build_client,
    ):
        stream = provider.completions_stream(completions.RequestPayload(**payload))
        chunks = [jsonable_encoder(chunk) async for chunk in stream]

    assert chunks == [
        {
            "id": "gemini-completions-stream-1",
            "object": "text_completion.chunk",
            "created": 1,
            "model": "gemini-2.0-flash",
            "choices": [{"index": 0, "finish_reason": None, "text": "a"}],
            "usage": None,
        },
        {
            "id": "gemini-completions-stream-1",
            "object": "text_completion.chunk",
            "created": 1,
            "model": "gemini-2.0-flash",
            "choices": [{"index": 0, "finish_reason": "stop", "text": "b"}],
            "usage": None,
        },
    ]

    mock_build_client.assert_called_once()

    expected_url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-2.0-flash:streamGenerateContent?alt=sse"
    )

    mock_client.post.assert_called_once_with(
        expected_url,
        json=mock.ANY,
        timeout=mock.ANY,
        allow_redirects=False,
    )


def passthrough_generate_content_response():
    return {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello! How can I assist you today?"}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 5,
            "candidatesTokenCount": 10,
            "totalTokenCount": 15,
        },
    }


def passthrough_stream_generate_content_response():
    return [
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]}\n\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":"!"}],"role":"model"}}]}\n\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":" How can I help you?"}],"role":"model"},"finishReason":"STOP"}]}\n\n',  # noqa: E501
    ]


@pytest.mark.asyncio
async def test_passthrough_gemini_generate_content(api_base):
    resp = passthrough_generate_content_response()
    config = chat_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello"}],
                }
            ]
        }
        custom_headers = {
            "X-Custom-Header": "gemini-custom",
            "X-Request-ID": "gemini-req-456",
            "host": "example.com",
            "content-length": "100",
        }
        response = await provider.passthrough(
            PassthroughAction.GEMINI_GENERATE_CONTENT, payload, headers=custom_headers
        )

        assert response == resp

        mock_session_client.post.assert_called_once()
        call_args = mock_session_client.post.call_args
        expected_base = api_base or "https://generativelanguage.googleapis.com/v1beta/models"
        assert call_args[0][0] == f"{expected_base}/gemini-2.0-flash:generateContent"
        assert call_args[1]["json"]["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]

        # Verify provider headers are propagated correctly
        assert captured_session_headers["x-goog-api-key"] == "key"

        # Verify custom headers are propagated correctly
        assert captured_session_headers["X-Custom-Header"] == "gemini-custom"
        assert captured_session_headers["X-Request-ID"] == "gemini-req-456"

        # Verify gateway specific headers are not propagated
        assert "host" not in captured_session_headers
        assert "content-length" not in captured_session_headers


@pytest.mark.asyncio
async def test_passthrough_gemini_stream_generate_content(api_base):
    resp = passthrough_stream_generate_content_response()
    config = chat_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncStreamingResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello"}],
                }
            ]
        }
        custom_headers = {"X-Stream-Context": "gemini-stream"}
        response = await provider.passthrough(
            PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT, payload, headers=custom_headers
        )

        chunks = [chunk async for chunk in response]

        assert len(chunks) == 3
        assert b"Hello" in chunks[0]
        assert b"!" in chunks[1]
        assert b"How can I help you?" in chunks[2]
        assert b"STOP" in chunks[2]

        mock_session_client.post.assert_called_once()
        call_args = mock_session_client.post.call_args
        expected_base = api_base or "https://generativelanguage.googleapis.com/v1beta/models"
        assert call_args[0][0] == f"{expected_base}/gemini-2.0-flash:streamGenerateContent?alt=sse"
        assert call_args[1]["json"]["contents"] == [{"role": "user", "parts": [{"text": "Hello"}]}]

        # Verify provider headers are propagated correctly
        assert captured_session_headers["x-goog-api-key"] == "key"

        # Verify custom headers are propagated correctly
        assert captured_session_headers["X-Stream-Context"] == "gemini-stream"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    ("api_base", "expected_root"),
    [
        (None, "https://generativelanguage.googleapis.com"),
        ("https://gemini.example.com/", "https://gemini.example.com"),
        ("https://gemini.example.com/relay/", "https://gemini.example.com/relay"),
        ("https://gemini.example.com/relay/v1/", "https://gemini.example.com/relay"),
        ("https://gemini.example.com/relay/v1beta/models/", "https://gemini.example.com/relay"),
        (
            "https://gemini.example.com/relay/v1beta/?tenant=acme",
            "https://gemini.example.com/relay?tenant=acme",
        ),
    ],
)
async def test_gemini_proxy(api_base, expected_root, streaming):
    config = chat_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base
    provider = GeminiProvider(EndpointConfig(**config))
    payload = {"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}
    response_body = passthrough_generate_content_response()
    chunks = passthrough_stream_generate_content_response()
    upstream_response = (
        MockAsyncStreamingResponse(chunks, headers={"Content-Type": "text/event-stream"})
        if streaming
        else MockAsyncResponse(response_body)
    )
    mock_client = mock_http_client(upstream_response)
    path = (
        "v1beta/models/gemini-2.0-flash:streamGenerateContent?alt=sse"
        if streaming
        else "v1beta/models/gemini-2.0-flash:generateContent"
    )

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        response = await provider.proxy(path, payload)
        if streaming:
            assert [chunk async for chunk in response] == chunks
        else:
            assert response == response_body

    mock_session.assert_called_once()
    root_path, _, query = expected_root.partition("?")
    request_path, _, request_query = path.partition("?")
    expected_url = f"{root_path}/{request_path}"
    if combined_query := "&".join(filter(None, [query, request_query])):
        expected_url += f"?{combined_query}"
    mock_client.post.assert_called_once_with(
        expected_url,
        json=payload,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("passthrough", [False, True])
async def test_gemini_query_parameters(streaming, passthrough):
    config = chat_config()
    config["model"]["config"]["gemini_api_base"] = (
        "https://gemini.example.com/relay/v1beta?flag=&tenant=acme"
    )
    provider = GeminiProvider(EndpointConfig(**config))
    response_body = fake_chat_response()
    chunks = passthrough_stream_generate_content_response()
    upstream_response = (
        MockAsyncStreamingResponse(chunks, headers={"Content-Type": "text/event-stream"})
        if streaming
        else MockAsyncResponse(response_body)
    )
    mock_client = mock_http_client(upstream_response)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        if passthrough:
            action = (
                PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT
                if streaming
                else PassthroughAction.GEMINI_GENERATE_CONTENT
            )
            response = await provider.passthrough(action, {"contents": []})
        else:
            payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
            response = provider.chat_stream(payload) if streaming else await provider.chat(payload)
        if streaming:
            assert [chunk async for chunk in response]
        else:
            assert response

    mock_session.assert_called_once()
    action_name = "streamGenerateContent" if streaming else "generateContent"
    query = "flag=&tenant=acme&alt=sse" if streaming else "flag=&tenant=acme"
    mock_client.post.assert_called_once_with(
        f"https://gemini.example.com/relay/v1beta/models/gemini-2.0-flash:{action_name}?{query}",
        json=mock.ANY,
        timeout=mock.ANY,
        allow_redirects=False,
    )


@pytest.mark.asyncio
async def test_chat_with_structured_output():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "gemini",
            "name": "gemini-2.0-flash",
            "config": {
                "gemini_api_key": "test-key",
            },
        },
    }

    json_schema = {
        "type": "object",
        "properties": {"location": {"type": "string"}, "temperature": {"type": "number"}},
        "required": ["location", "temperature"],
    }

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": '{"location": "San Francisco", "temperature": 72}'}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 15,
            "totalTokenCount": 25,
        },
    }

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": json_schema, "name": "weather_response"},
            },
        }
        response = await provider.chat(chat.RequestPayload(**payload))

        assert (
            response.choices[0].message.content
            == '{"location": "San Francisco", "temperature": 72}'
        )
        assert response.choices[0].finish_reason == "stop"

        call_kwargs = mock_post.call_args[1]
        assert call_kwargs["json"]["generationConfig"]["responseJsonSchema"] == json_schema
        assert call_kwargs["json"]["generationConfig"]["responseMimeType"] == "application/json"


@pytest.mark.asyncio
async def test_chat_with_json_object_response_format():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "gemini",
            "name": "gemini-2.0-flash",
            "config": {
                "gemini_api_key": "test-key",
            },
        },
    }

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": '{"answer": 42}'}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 5,
            "totalTokenCount": 15,
        },
    }

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Give me JSON"}],
            "response_format": {"type": "json_object"},
        }
        response = await provider.chat(chat.RequestPayload(**payload))

        assert response.choices[0].message.content == '{"answer": 42}'

        call_kwargs = mock_post.call_args[1]
        generation_config = call_kwargs["json"]["generationConfig"]
        assert generation_config["responseMimeType"] == "application/json"
        assert "responseJsonSchema" not in generation_config


@pytest.mark.asyncio
async def test_chat_with_top_k_and_penalties():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "gemini",
            "name": "gemini-2.0-flash",
            "config": {
                "gemini_api_key": "test-key",
            },
        },
    }

    resp = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello! How can I help you today?"}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 15,
            "totalTokenCount": 25,
        },
    }

    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "top_k": 40,
            "top_p": 0.95,
            "frequency_penalty": 0.5,
            "presence_penalty": 0.3,
        }
        response = await provider.chat(chat.RequestPayload(**payload))

        assert response.choices[0].message.content == "Hello! How can I help you today?"
        assert response.choices[0].finish_reason == "stop"

        call_kwargs = mock_post.call_args[1]
        generation_config = call_kwargs["json"]["generationConfig"]
        assert generation_config["topK"] == 40
        assert generation_config["topP"] == 0.95
        assert generation_config["frequencyPenalty"] == 0.5
        assert generation_config["presencePenalty"] == 0.3


def test_gemini_extract_passthrough_token_usage():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    result = {
        "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 20,
            "totalTokenCount": 30,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.GEMINI_GENERATE_CONTENT, result
    )
    assert token_usage == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_gemini_extract_passthrough_token_usage_cached():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    result = {
        "usageMetadata": {
            "promptTokenCount": 50,
            "candidatesTokenCount": 20,
            "totalTokenCount": 70,
            "cachedContentTokenCount": 30,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.GEMINI_GENERATE_CONTENT, result
    )
    assert token_usage == {
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
        "cache_read_input_tokens": 30,
    }


def test_gemini_extract_passthrough_token_usage_no_usage():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    result = {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]}
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.GEMINI_GENERATE_CONTENT, result
    )
    assert token_usage is None


def test_gemini_extract_passthrough_token_usage_partial():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    result = {
        "usageMetadata": {
            "promptTokenCount": 10,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.GEMINI_GENERATE_CONTENT, result
    )
    assert token_usage == {"input_tokens": 10}


def test_gemini_extract_streaming_token_usage():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}],'
        b'"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":20,'
        b'"totalTokenCount":30}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_gemini_extract_streaming_token_usage_cached():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}],'
        b'"usageMetadata":{"promptTokenCount":50,"candidatesTokenCount":20,'
        b'"totalTokenCount":70,"cachedContentTokenCount":30}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
        "cache_read_input_tokens": 30,
    }


def test_gemini_extract_streaming_token_usage_no_usage_in_chunk():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}\n'
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_gemini_extract_streaming_token_usage_empty_chunk():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = b""
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_gemini_extract_streaming_token_usage_non_data_line():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = b"event: message\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_gemini_extract_streaming_token_usage_invalid_json():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = b"data: {invalid json}\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_gemini_extract_streaming_token_usage_done_chunk():
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    chunk = b"data: [DONE]\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_gemini_adapter_build_chat_usage_with_cached_tokens():
    usage_metadata = {
        "promptTokenCount": 50,
        "candidatesTokenCount": 20,
        "totalTokenCount": 70,
        "cachedContentTokenCount": 30,
    }
    usage = GeminiAdapter._build_chat_usage(usage_metadata)
    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 70
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 30


def test_gemini_adapter_build_chat_usage_without_cached_tokens():
    usage_metadata = {
        "promptTokenCount": 50,
        "candidatesTokenCount": 20,
        "totalTokenCount": 70,
    }
    usage = GeminiAdapter._build_chat_usage(usage_metadata)
    assert usage.prompt_tokens == 50
    assert usage.completion_tokens == 20
    assert usage.total_tokens == 70
    assert usage.prompt_tokens_details is None


def test_gemini_adapter_build_chat_usage_preserves_provider_specific_fields():
    usage_metadata = {
        "promptTokenCount": 50,
        "candidatesTokenCount": 20,
        "totalTokenCount": 82,
        "thoughtsTokenCount": 12,
        "trafficType": "ON_DEMAND",
    }
    usage = GeminiAdapter._build_chat_usage(usage_metadata)

    assert usage.completion_tokens == 32
    assert usage.model_dump()["thoughtsTokenCount"] == 12
    assert usage.model_dump()["trafficType"] == "ON_DEMAND"
    assert "promptTokenCount" not in usage.model_dump()


@pytest.mark.parametrize("endpoint", ["chat", "chat_streaming", "completions"])
@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"candidatesTokenCount": 2, "thoughtsTokenCount": 300}, 302),
        ({"candidatesTokenCount": 2, "thoughtsTokenCount": 0}, 2),
        ({"candidatesTokenCount": 2}, 2),
        ({"thoughtsTokenCount": 300}, 300),
        ({"candidatesTokenCount": 0, "thoughtsTokenCount": 300}, 300),
        ({"candidatesTokenCount": None, "thoughtsTokenCount": 300}, 300),
        ({"candidatesTokenCount": 2, "thoughtsTokenCount": None}, 2),
        ({}, None),
    ],
)
def test_gemini_adapter_completion_tokens_include_thoughts(endpoint, counts, expected):
    config = EndpointConfig(
        **(completions_config() if endpoint == "completions" else chat_config())
    )
    usage_metadata = {"promptTokenCount": 10, "totalTokenCount": 10 + (expected or 0), **counts}
    response = getattr(GeminiAdapter, f"model_to_{endpoint}")(
        {"usageMetadata": usage_metadata}, config
    )

    assert response.usage.prompt_tokens == 10
    assert response.usage.completion_tokens == expected
    assert response.usage.total_tokens == usage_metadata["totalTokenCount"]
    if endpoint != "completions" and "thoughtsTokenCount" in counts:
        assert response.usage.model_dump()["thoughtsTokenCount"] == counts["thoughtsTokenCount"]


@pytest.mark.parametrize("endpoint", ["chat", "chat_streaming", "completions"])
@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        # Live gemini-3.5-flash-lite response with the URL context tool
        ({"promptTokenCount": 27, "toolUsePromptTokenCount": 2420}, 2447),
        ({"promptTokenCount": 27, "toolUsePromptTokenCount": 0}, 27),
        ({"promptTokenCount": 27}, 27),
        ({"promptTokenCount": 27, "toolUsePromptTokenCount": None}, 27),
        ({"toolUsePromptTokenCount": 2420}, 2420),
        ({"promptTokenCount": None, "toolUsePromptTokenCount": 2420}, 2420),
        ({"promptTokenCount": 0, "toolUsePromptTokenCount": 2420}, 2420),
        ({}, None),
    ],
)
def test_gemini_adapter_prompt_tokens_include_tool_use(endpoint, counts, expected):
    config = EndpointConfig(
        **(completions_config() if endpoint == "completions" else chat_config())
    )
    usage_metadata = {
        "candidatesTokenCount": 73,
        "totalTokenCount": (expected or 0) + 73,
        **counts,
    }
    response = getattr(GeminiAdapter, f"model_to_{endpoint}")(
        {"usageMetadata": usage_metadata}, config
    )

    assert response.usage.prompt_tokens == expected
    assert response.usage.completion_tokens == 73
    assert response.usage.total_tokens == usage_metadata["totalTokenCount"]
    if endpoint != "completions" and counts.get("toolUsePromptTokenCount") is not None:
        assert (
            response.usage.model_dump()["toolUsePromptTokenCount"]
            == counts["toolUsePromptTokenCount"]
        )


@pytest.mark.parametrize("streaming", [False, True])
def test_gemini_passthrough_token_usage_includes_tool_use(streaming):
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    # Live gemini-3.5-flash-lite response with the URL context tool
    usage_metadata = {
        "promptTokenCount": 27,
        "toolUsePromptTokenCount": 2420,
        "candidatesTokenCount": 77,
        "totalTokenCount": 2524,
    }
    original_usage_metadata = usage_metadata.copy()
    response = {"usageMetadata": usage_metadata}

    if streaming:
        token_usage = provider._extract_streaming_token_usage(
            f"data: {json.dumps(response)}\n".encode()
        )
    else:
        token_usage = provider._extract_passthrough_token_usage(
            PassthroughAction.GEMINI_GENERATE_CONTENT, response
        )

    assert token_usage == {"input_tokens": 2447, "output_tokens": 77, "total_tokens": 2524}
    assert response["usageMetadata"] == original_usage_metadata


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("include_total", [False, True])
@pytest.mark.parametrize("counts", [{"candidatesTokenCount": 2}, {}])
def test_gemini_passthrough_token_usage_includes_thoughts(streaming, include_total, counts):
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    usage_metadata = {
        "promptTokenCount": 10,
        "thoughtsTokenCount": 300,
        "cachedContentTokenCount": 5,
        **counts,
    }
    output_tokens = 300 + counts.get("candidatesTokenCount", 0)
    if include_total:
        usage_metadata["totalTokenCount"] = 10 + output_tokens
    original_usage_metadata = usage_metadata.copy()
    response = {"usageMetadata": usage_metadata}

    if streaming:
        token_usage = provider._extract_streaming_token_usage(
            f"data: {json.dumps(response)}\n".encode()
        )
    else:
        token_usage = provider._extract_passthrough_token_usage(
            PassthroughAction.GEMINI_GENERATE_CONTENT, response
        )

    assert token_usage == {
        "input_tokens": 10,
        "output_tokens": output_tokens,
        "total_tokens": 10 + output_tokens,
        "cache_read_input_tokens": 5,
    }
    assert response["usageMetadata"] == original_usage_metadata


def test_chat_to_model_translates_multimodal_image_content():
    # A user message with OpenAI-format multimodal content (text + an image_url base64
    # data URL) must be translated to Gemini inlineData parts; the gateway path is how
    # native gemini:/ judge URIs reach the model.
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

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert result["contents"] == [
        {
            "role": "user",
            "parts": [
                {"text": "what color?"},
                {"inlineData": {"mimeType": "image/png", "data": "QUJD"}},
            ],
        }
    ]


def test_chat_to_model_string_content_unchanged():
    # String content must remain a no-op (shared with non-judge gateway traffic).
    payload = {"messages": [{"role": "user", "content": "just text"}]}

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert result["contents"] == [{"role": "user", "parts": [{"text": "just text"}]}]


_TOOL_PARAMS = {"type": "object", "properties": {"city": {"type": "string"}}}


@pytest.mark.parametrize(
    ("function", "expected_declaration"),
    [
        (
            {"name": "get_weather", "parameters": _TOOL_PARAMS},
            {"name": "get_weather", "parametersJsonSchema": _TOOL_PARAMS},
        ),
        (
            {"name": "get_time", "description": "Get the time"},
            {"name": "get_time", "description": "Get the time"},
        ),
        ({"name": "get_time"}, {"name": "get_time"}),
        (
            {"name": "get_weather", "description": "Get weather", "parameters": _TOOL_PARAMS},
            {
                "name": "get_weather",
                "description": "Get weather",
                "parametersJsonSchema": _TOOL_PARAMS,
            },
        ),
    ],
    ids=["no-description", "no-parameters", "name-only", "all-fields"],
)
def test_chat_to_model_tool_optional_fields(function, expected_declaration):
    payload = chat.RequestPayload(
        messages=[{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": function}],
    )

    result = GeminiAdapter.chat_to_model(
        jsonable_encoder(payload, exclude_none=True), EndpointConfig(**chat_config())
    )

    assert result["tools"] == [{"functionDeclarations": [expected_declaration]}]


def test_chat_to_model_unknown_content_part_passed_through():
    # A non-text, non-image_url part (e.g. input_audio) must be preserved, not coerced to
    # an empty {"text": ""} part which would silently drop its content.
    audio_part = {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}
    payload = {
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "transcribe"}, audio_part]}
        ]
    }

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert result["contents"] == [{"role": "user", "parts": [{"text": "transcribe"}, audio_part]}]


@pytest.mark.parametrize("stream", [False, True])
def test_gemini_finish_reason_is_tool_calls_for_function_call(stream):
    resp = {
        "candidates": [
            {
                "content": {
                    "role": "model",
                    "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}],
                },
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
        "modelVersion": "gemini-2.0-flash",
    }
    config = EndpointConfig(**chat_config())
    convert = GeminiAdapter.model_to_chat_streaming if stream else GeminiAdapter.model_to_chat

    assert convert(resp, config).choices[0].finish_reason == "tool_calls"


def test_gemini_finish_reason_stays_stop_for_text():
    resp = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "hi"}]},
                "finishReason": "STOP",
                "index": 0,
            }
        ],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
        "modelVersion": "gemini-2.0-flash",
    }

    result = GeminiAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].finish_reason == "stop"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_chunks", "stop_candidate"),
    [
        (1, {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP"}),
        (1, {"finishReason": "STOP"}),
        (3, {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "STOP"}),
    ],
    ids=["single_call_empty_text", "single_call_no_content", "parallel_calls_empty_text"],
)
async def test_gemini_chat_stream_finish_reason_is_tool_calls_for_trailing_stop_chunk(
    call_chunks, stop_candidate
):
    # Live Gemini streams send each functionCall in its own chunk and STOP in a final chunk
    # that has no functionCall.
    call = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
    chunks_in = [
        {"candidates": [{"content": {"role": "model", "parts": [call]}, "index": 0}]}
    ] * call_chunks + [{"candidates": [{**stop_candidate, "index": 0}]}]
    resp = [line for c in chunks_in for line in (b"data: " + json.dumps(c).encode() + b"\n", b"\n")]
    resp.append(b"data: [DONE]\n")
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=True)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_session.assert_called_once()
    mock_client.post.assert_called_once()
    assert [c.choices[0].finish_reason for c in chunks] == [None] * call_chunks + ["tool_calls"]


@pytest.mark.asyncio
async def test_gemini_chat_stream_trailing_stop_finish_reason_is_per_candidate():
    call = {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}
    chunks_in = [
        {
            "candidates": [
                {"content": {"parts": [call]}, "index": 0},
                {"content": {"parts": [{"text": "Sunny."}]}, "index": 1},
            ]
        },
        {
            "candidates": [
                {"content": {"parts": [{"text": ""}]}, "finishReason": "STOP", "index": 0},
                {"content": {"parts": [{"text": ""}]}, "finishReason": "STOP", "index": 1},
            ]
        },
    ]
    resp = [line for c in chunks_in for line in (b"data: " + json.dumps(c).encode() + b"\n", b"\n")]
    resp.append(b"data: [DONE]\n")
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
    provider = GeminiProvider(EndpointConfig(**chat_config()))
    payload = chat_function_calling_payload(stream=True)

    with mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session:
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_session.assert_called_once()
    mock_client.post.assert_called_once()
    finish_reasons = {choice.index: choice.finish_reason for choice in chunks[-1].choices}
    assert finish_reasons == {0: "tool_calls", 1: "stop"}


@pytest.mark.parametrize(
    ("method", "config_fn", "get_text"),
    [
        ("model_to_chat", chat_config, lambda r: r.choices[0].message.content),
        ("model_to_chat_streaming", chat_config, lambda r: r.choices[0].delta.content),
        ("model_to_completions", completions_config, lambda r: r.choices[0].text),
        ("model_to_completions_streaming", completions_config, lambda r: r.choices[0].text),
    ],
)
def test_gemini_multiple_text_parts_are_joined(method, config_fn, get_text):
    config = EndpointConfig(**config_fn())
    resp = _mixed_parts_response([{"text": "Hello, "}, {"text": "world."}])

    assert get_text(getattr(GeminiAdapter, method)(resp, config)) == "Hello, world."


_ALL_CONVERTERS = [
    ("model_to_chat", chat_config),
    ("model_to_chat_streaming", chat_config),
    ("model_to_completions", completions_config),
    ("model_to_completions_streaming", completions_config),
]


@pytest.mark.parametrize(
    "gemini_reason",
    [
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
        "IMAGE_RECITATION",
        "ESCALATION",
    ],
)
@pytest.mark.parametrize(("method", "config_fn"), _ALL_CONVERTERS)
def test_gemini_filtered_candidate_is_content_filter(method, config_fn, gemini_reason):
    # Gemini omits `content` for a candidate its filters blocked.
    resp = {
        "candidates": [{"finishReason": gemini_reason, "index": 0}],
        "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3},
    }

    result = getattr(GeminiAdapter, method)(resp, EndpointConfig(**config_fn()))

    assert [(c.index, c.finish_reason) for c in result.choices] == [(0, "content_filter")]


@pytest.mark.parametrize(("method", "config_fn"), _ALL_CONVERTERS)
def test_gemini_filtered_candidate_with_empty_text_part_is_content_filter(method, config_fn):
    resp = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "SAFETY"}
        ],
        "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3},
    }

    result = getattr(GeminiAdapter, method)(resp, EndpointConfig(**config_fn()))

    assert [(c.index, c.finish_reason) for c in result.choices] == [(0, "content_filter")]


def test_gemini_filtered_candidate_with_empty_text_part_chat_message_has_no_content():
    resp = {
        "candidates": [
            {"content": {"role": "model", "parts": [{"text": ""}]}, "finishReason": "SAFETY"}
        ]
    }

    result = GeminiAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].message.content is None


def test_gemini_filtered_candidate_chat_message_has_no_content():
    resp = {"candidates": [{"finishReason": "SAFETY", "index": 0}]}

    result = GeminiAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].message.role == "assistant"
    assert result.choices[0].message.content is None


def test_gemini_partially_filtered_candidate_keeps_text():
    resp = {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "Once upon"}]},
                "finishReason": "RECITATION",
                "index": 0,
            }
        ]
    }

    result = GeminiAdapter.model_to_chat(resp, EndpointConfig(**chat_config()))

    assert result.choices[0].message.content == "Once upon"
    assert result.choices[0].finish_reason == "content_filter"


@pytest.mark.parametrize(("method", "config_fn"), _ALL_CONVERTERS)
def test_gemini_blocked_prompt_returns_content_filter_choice(method, config_fn):
    resp = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3},
    }

    result = getattr(GeminiAdapter, method)(resp, EndpointConfig(**config_fn()))

    assert [(c.index, c.finish_reason) for c in result.choices] == [(0, "content_filter")]


@pytest.mark.parametrize(("method", "config_fn"), _ALL_CONVERTERS)
def test_gemini_chunk_without_candidates_or_block_reason_has_no_choices(method, config_fn):
    resp = {"usageMetadata": {"promptTokenCount": 3, "totalTokenCount": 3}}

    result = getattr(GeminiAdapter, method)(resp, EndpointConfig(**config_fn()))

    assert result.choices == []


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_level"),
    [
        ("none", "minimal"),
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "high"),
        ("max", "high"),
    ],
)
def test_chat_to_model_translates_reasoning_effort(reasoning_effort, expected_level):
    config = chat_config()
    config["model"]["name"] = "gemini-3-flash-preview"
    payload = chat.RequestPayload(
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=100,
        reasoning_effort=reasoning_effort,
    )

    result = GeminiAdapter.chat_to_model(
        jsonable_encoder(payload, exclude_none=True), EndpointConfig(**config)
    )

    assert result["generationConfig"]["maxOutputTokens"] == 100
    assert result["generationConfig"]["thinkingConfig"] == {"thinkingLevel": expected_level}
    assert "reasoning_effort" not in result


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_level"),
    [
        ("none", "low"),
        ("minimal", "low"),
        ("low", "low"),
        ("high", "high"),
        ("xhigh", "high"),
    ],
)
def test_chat_to_model_reasoning_effort_on_pro_model(reasoning_effort, expected_level):
    config = chat_config()
    config["model"]["name"] = "gemini-3.1-pro-preview"
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": reasoning_effort,
    }

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**config))

    assert result["generationConfig"]["thinkingConfig"] == {"thinkingLevel": expected_level}


@pytest.mark.parametrize(
    ("model_name", "reasoning_effort", "expected_level"),
    [
        ("gemini-3.6-flash", "none", "minimal"),
        ("gemini-3.6-flash", "minimal", "minimal"),
        ("gemini-3.5-flash-lite", "minimal", "minimal"),
        ("system.ai.gemini-3-6-flash", "minimal", "minimal"),
        ("gemini-3.7-flash", "minimal", "low"),
        ("gemini-3.8-flash", "none", "low"),
        ("gemini-3.8-flash", "medium", "medium"),
        ("gemini-3.8-flash", "max", "high"),
        ("gemini-4-argon", "minimal", "low"),
        ("gemini-4-argon", "xhigh", "high"),
        ("gemini-4-hydrogen", "none", "low"),
        ("gemini-4-hydrogen", "high", "high"),
        ("gemini-4-hydrogen", "xhigh", "xhigh"),
        ("gemini-4-hydrogen", "max", "xhigh"),
        ("gemini-4-neon", "xhigh", "xhigh"),
        ("gemini-helium", "minimal", "minimal"),
        ("gemini-helium", "xhigh", "xhigh"),
        ("gemini-99-unknown", "none", "low"),
        ("gemini-99-unknown", "max", "high"),
    ],
)
def test_chat_to_model_clamps_reasoning_effort_to_supported_levels(
    model_name, reasoning_effort, expected_level
):
    config = chat_config()
    config["model"]["name"] = model_name
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": reasoning_effort,
    }

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**config))

    assert result["generationConfig"]["thinkingConfig"] == {"thinkingLevel": expected_level}


@pytest.mark.parametrize(
    ("model_name", "reasoning_effort", "expected_budget"),
    [
        ("gemini-2.5-flash", "none", 0),
        ("gemini-2.5-flash", "minimal", 1024),
        ("gemini-2.5-flash", "low", 1024),
        ("gemini-2.5-flash", "medium", 8192),
        ("gemini-2.5-flash", "high", 24576),
        ("gemini-2.5-flash-lite", "xhigh", 24576),
        ("gemini-2.5-pro", "none", 128),
        ("gemini-2.5-pro", "max", 24576),
    ],
)
def test_chat_to_model_reasoning_effort_on_gemini_2_5(
    model_name, reasoning_effort, expected_budget
):
    config = chat_config()
    config["model"]["name"] = model_name
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": reasoning_effort,
    }

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**config))

    assert result["generationConfig"]["thinkingConfig"] == {"thinkingBudget": expected_budget}


@pytest.mark.parametrize("model_name", ["gemini-2.0-flash", "gemini-1.5-pro"])
def test_chat_to_model_reasoning_effort_ignored_on_non_thinking_models(model_name):
    config = chat_config()
    config["model"]["name"] = model_name
    payload = {
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "high",
    }

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**config))

    assert "generationConfig" not in result
    assert "reasoning_effort" not in result


def test_chat_to_model_without_reasoning_effort_omits_thinking_config():
    payload = {"messages": [{"role": "user", "content": "hi"}]}

    result = GeminiAdapter.chat_to_model(payload, EndpointConfig(**chat_config()))

    assert "generationConfig" not in result


@pytest.mark.asyncio
async def test_passthrough_gemini_decisions(api_base):
    resp = {
        "answers": {"q": {"type": "noul", "noul": 0.9, "confidence": 0.9}},
        "usage": {"total_input_tokens": 100, "total_output_tokens": 0, "total_tokens": 100},
    }
    config = chat_config()
    config["model"]["name"] = "gemini-decision-2"
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base

    captured_session_headers = {}
    mock_session_client = mock_http_client(MockAsyncResponse(resp))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_session_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        provider = GeminiProvider(EndpointConfig(**config))
        payload = {"input": "x", "questions": {"q": {"type": "noul", "instructions": "?"}}}
        response = await provider.passthrough(
            PassthroughAction.GEMINI_DECISIONS,
            payload,
            headers={"x-goog-api-key": "caller-key", "X-Custom-Header": "caller"},
        )

    assert response == resp
    call_args = mock_session_client.post.call_args
    expected_root = (api_base or "https://generativelanguage.googleapis.com/v1beta/models").rsplit(
        "/models", 1
    )[0]
    assert call_args[0][0] == f"{expected_root}/decisions"
    assert call_args[1]["json"] == {**payload, "model": "gemini-decision-2"}
    assert captured_session_headers["x-goog-api-key"] == "key"
    assert "X-Custom-Header" not in captured_session_headers
    assert provider._extract_passthrough_token_usage(PassthroughAction.GEMINI_DECISIONS, resp) == {
        "input_tokens": 100,
        "output_tokens": 0,
        "total_tokens": 100,
    }


@pytest.mark.parametrize(
    ("api_base", "expected"),
    [
        (None, "https://generativelanguage.googleapis.com/v1beta"),
        ("https://example.com/prefix/v1/models", "https://example.com/prefix/v1beta"),
        ("https://example.com/prefix/v1alpha", "https://example.com/prefix/v1beta"),
        ("https://example.com/prefix", "https://example.com/prefix/v1beta"),
        ("https://example.com/p/v1beta/models?key=x", "https://example.com/p/v1beta?key=x"),
    ],
)
def test_decisions_base_url_always_uses_v1beta(api_base, expected):
    config = chat_config()
    if api_base is not None:
        config["model"]["config"]["gemini_api_base"] = api_base
    assert GeminiProvider(EndpointConfig(**config))._decisions_base_url == expected
