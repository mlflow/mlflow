from unittest import mock

import pytest

from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.provider_registry import provider_registry
from mlflow.gateway.schemas import chat, embeddings

from tests.gateway.tools import MockAsyncResponse, MockAsyncStreamingResponse, mock_http_client


def _provider(endpoint_type, model, **config):
    endpoint = EndpointConfig(
        name="greenpt-endpoint",
        endpoint_type=endpoint_type,
        model={"provider": "greenpt", "name": model, "config": {"api_key": "test-key", **config}},
    )
    return provider_registry.get("greenpt")(endpoint)


@pytest.mark.asyncio
async def test_embeddings():
    provider = _provider("llm/v1/embeddings", "green-embedding")
    client = mock_http_client(
        MockAsyncResponse({
            "data": [{"index": 0, "embedding": [0.1]}, {"index": 1, "embedding": [0.2]}],
            "model": "green-embedding",
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        })
    )
    with mock.patch("aiohttp.ClientSession", return_value=client) as session:
        response = await provider.embeddings(embeddings.RequestPayload(input=["a", "b"]))

    assert [item.embedding for item in response.data] == [[0.1], [0.2]]
    assert client.post.call_args.args[0] == "https://api.greenpt.ai/v1/embeddings"
    assert session.call_args.kwargs["headers"]["Authorization"] == "Bearer test-key"


@pytest.mark.asyncio
async def test_chat_stream():
    provider = _provider("llm/v1/chat", "glm-5.3-flash")
    chunks = [
        b'data: {"id":"chat-1","object":"chat.completion.chunk","created":1,'
        b'"model":"glm-5.3-flash","choices":[{"index":0,"delta":{"role":"assistant",'
        b'"content":"Hi"},"finish_reason":null}]}\n\n',
        b"data: [DONE]\n\n",
    ]
    client = mock_http_client(MockAsyncStreamingResponse(chunks))
    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
    with mock.patch("aiohttp.ClientSession", return_value=client):
        responses = [chunk async for chunk in provider.chat_stream(payload)]

    assert responses[0].choices[0].delta.content == "Hi"
    assert client.post.call_args.args[0] == "https://api.greenpt.ai/v1/chat/completions"


@pytest.mark.asyncio
async def test_chat_api_base_override():
    provider = _provider("llm/v1/chat", "glm-5.3-flash", api_base="https://regional.example.com/v1")
    client = mock_http_client(
        MockAsyncResponse({
            "id": "chat-1",
            "object": "chat.completion",
            "created": 1,
            "model": "glm-5.3-flash",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })
    )
    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}])
    with mock.patch("aiohttp.ClientSession", return_value=client):
        response = await provider.chat(payload)

    assert response.choices[0].message.content == "Hello"
    assert client.post.call_args.args[0] == "https://regional.example.com/v1/chat/completions"
