from typing import Any
from unittest import mock

import pytest
from fastapi import HTTPException

from mlflow.entities.gateway_endpoint import FallbackStrategy
from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.exceptions import AIGatewayException, AIGatewayRequestRefusedException
from mlflow.gateway.providers.base import FallbackProvider, PassthroughAction
from mlflow.gateway.schemas import chat, embeddings

from tests.gateway.providers.test_openai import (
    _run_test_chat,
    _run_test_chat_stream,
    _run_test_completions,
    _run_test_completions_stream,
    _run_test_embeddings,
    chat_config,
    chat_response,
    chat_stream_response,
    chat_stream_response_incomplete,
    completions_config,
    completions_response,
    completions_stream_response,
    completions_stream_response_incomplete,
    embedding_config,
)
from tests.gateway.tools import MockAsyncResponse, MockAsyncStreamingResponse, mock_http_client


def _get_fallback_provider(
    endpoint_configs: list[dict[str, Any]], max_attempts: int | None = None
) -> FallbackProvider:
    from mlflow.gateway.providers import get_provider

    providers = [
        get_provider(config["model"]["provider"])(EndpointConfig(**config))
        for config in endpoint_configs
    ]
    return FallbackProvider(
        providers=providers,
        strategy=FallbackStrategy.SEQUENTIAL,
        max_attempts=max_attempts,
    )


@pytest.mark.asyncio
async def test_fallback_chat_first_provider_succeeds():
    config = chat_config()
    provider = _get_fallback_provider([config])
    await _run_test_chat(provider)


@pytest.mark.asyncio
async def test_fallback_chat_second_provider_succeeds():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    resp = chat_response()
    mock_client = mock_http_client(MockAsyncResponse(resp))

    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncResponse(resp),
        ]

        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Tell me a joke"}],
            temperature=0.5,
        )

        response = await provider.chat(payload)
        assert response.choices[0].message.content == "\n\nThis is a test!"
        # Verify we tried twice (first failed, second succeeded)
        assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_fallback_chat_all_providers_fail():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    # Mock both providers to fail
    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_client = mock_http_client(MockAsyncResponse({}))
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            Exception("Second provider failed"),
        ]

        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Tell me a joke"}],
            temperature=0.5,
        )

        with pytest.raises(Exception, match="All 2 fallback attempts failed"):
            await provider.chat(payload)

        # Verify we tried both providers
        assert mock_client.post.call_count == 2


@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.parametrize("error", ["quota exhausted", None])
@pytest.mark.asyncio
async def test_fallback_chat_preserves_last_provider_http_status(status_code, error):
    primary_config = chat_config()
    fallback_config = chat_config()
    fallback_config["name"] = "chat-fallback"
    provider = _get_fallback_provider([primary_config, fallback_config])
    error_body = {"error": error}
    mock_client = mock_http_client(MockAsyncResponse({}))
    mock_client.post.side_effect = [
        MockAsyncResponse({"error": {"message": "primary unavailable"}}, status=503),
        MockAsyncResponse(error_body, status=status_code),
    ]

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        pytest.raises(AIGatewayException, match="All 2 fallback attempts failed") as exc_info,
    ):
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    assert exc_info.value.status_code == status_code
    assert exc_info.value.detail == (
        f"All 2 fallback attempts failed. Last error: {status_code}: {error_body}"
    )


@pytest.mark.asyncio
async def test_fallback_chat_max_attempts():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback2"
    config3 = chat_config()
    config3["name"] = "chat-fallback3"

    # Set max_attempts to 2, even though we have 3 providers
    provider = _get_fallback_provider([config1, config2, config3], max_attempts=2)

    # Mock all providers to fail
    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_client = mock_http_client(MockAsyncResponse({}))
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            Exception("Second provider failed"),
            Exception("Third provider failed"),
        ]

        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Tell me a joke"}],
            temperature=0.5,
        )

        with pytest.raises(Exception, match="All 2 fallback attempts failed"):
            await provider.chat(payload)

        # Verify we only tried 2 providers (max_attempts=2)
        assert mock_client.post.call_count == 2


@pytest.mark.parametrize("resp", [chat_stream_response(), chat_stream_response_incomplete()])
@pytest.mark.asyncio
async def test_fallback_chat_stream(resp):
    config = chat_config()
    provider = _get_fallback_provider([config])
    await _run_test_chat_stream(resp, provider)


@pytest.mark.asyncio
async def test_fallback_chat_stream_with_fallback():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    resp = chat_stream_response()
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))

    # Mock the first provider to fail and second to succeed
    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncStreamingResponse(resp),
        ]

        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Tell me a joke"}],
            temperature=0.5,
            stream=True,
        )

        chunks = [chunk async for chunk in provider.chat_stream(payload)]

        assert len(chunks) > 0
        assert mock_client.post.call_count == 2


@pytest.mark.parametrize("resp", [completions_response(), chat_response()])
@pytest.mark.asyncio
async def test_fallback_completions(resp):
    config = completions_config()
    provider = _get_fallback_provider([config])
    await _run_test_completions(resp, provider)


@pytest.mark.parametrize(
    "resp", [completions_stream_response(), completions_stream_response_incomplete()]
)
@pytest.mark.asyncio
async def test_fallback_completions_stream(resp):
    config = completions_config()
    provider = _get_fallback_provider([config])
    await _run_test_completions_stream(resp, provider)


@pytest.mark.asyncio
async def test_fallback_embeddings():
    config = embedding_config()
    provider = _get_fallback_provider([config])
    await _run_test_embeddings(provider)


@pytest.mark.asyncio
async def test_fallback_embeddings_with_fallback():
    config1 = embedding_config()
    config2 = embedding_config()
    config2["name"] = "embeddings-fallback"

    provider = _get_fallback_provider([config1, config2])

    embedding_response = {
        "object": "list",
        "data": [
            {
                "object": "embedding",
                "embedding": [0.1, 0.2, 0.3],
                "index": 0,
            }
        ],
        "model": "text-embedding-ada-002",
        "usage": {
            "prompt_tokens": 8,
            "total_tokens": 8,
        },
    }

    mock_client = mock_http_client(MockAsyncResponse(embedding_response))

    # Mock the first provider to fail and second to succeed
    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncResponse(embedding_response),
        ]

        payload = embeddings.RequestPayload(input="Test input")
        response = await provider.embeddings(payload)

        assert response.data[0].embedding == [0.1, 0.2, 0.3]
        # Verify we tried twice (first failed, second succeeded)
        assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_fallback_provider_empty_providers():
    with pytest.raises(Exception, match="must contain at least one provider"):
        FallbackProvider(providers=[], max_attempts=None, strategy=FallbackStrategy.SEQUENTIAL)


@pytest.mark.asyncio
async def test_fallback_provider_passthrough():
    config = chat_config()
    provider = _get_fallback_provider([config])

    passthrough_response = {"id": "test-id", "result": "success"}
    mock_client = mock_http_client(MockAsyncResponse(passthrough_response))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        from mlflow.gateway.providers.base import PassthroughAction

        action = PassthroughAction.OPENAI_CHAT
        payload = {"messages": [{"role": "user", "content": "Hello"}]}

        headers = {
            "X-Custom-Header": "custom-value",
            "X-Request-ID": "req-123",
            "host": "example.com",
            "content-length": "100",
        }

        response = await provider.passthrough(action, payload, headers=headers)
        assert response["result"] == "success"


@pytest.mark.asyncio
async def test_fallback_passthrough_stream_first_provider_succeeds():
    config = chat_config()
    provider = _get_fallback_provider([config])

    resp = chat_stream_response()
    mock_client = mock_http_client(MockAsyncStreamingResponse(resp))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        from mlflow.gateway.providers.base import PassthroughAction

        action = PassthroughAction.OPENAI_CHAT
        payload = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}

        result = await provider.passthrough(action, payload)
        chunks = [chunk async for chunk in result]
        assert len(chunks) > 0
        assert mock_client.post.call_count == 1


@pytest.mark.asyncio
async def test_fallback_passthrough_stream_second_provider_succeeds():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    resp = chat_stream_response()

    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_client = mock_http_client(MockAsyncStreamingResponse(resp))
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncStreamingResponse(resp),
        ]

        from mlflow.gateway.providers.base import PassthroughAction

        action = PassthroughAction.OPENAI_CHAT
        payload = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}

        result = await provider.passthrough(action, payload)
        chunks = [chunk async for chunk in result]
        assert len(chunks) > 0
        assert mock_client.post.call_count == 2


@pytest.mark.asyncio
async def test_fallback_passthrough_stream_all_providers_fail():
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_client = mock_http_client(MockAsyncResponse({}))
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            Exception("Second provider failed"),
        ]

        from mlflow.gateway.providers.base import PassthroughAction

        action = PassthroughAction.OPENAI_CHAT
        payload = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}

        result = await provider.passthrough(action, payload)
        with pytest.raises(Exception, match="All 2 fallback attempts failed"):
            [chunk async for chunk in result]

        assert mock_client.post.call_count == 2


@pytest.mark.parametrize(
    ("exception", "expected_status"),
    [
        pytest.param(
            AIGatewayException(status_code=503, detail="Service unavailable"),
            503,
        ),
        pytest.param(
            HTTPException(status_code=403, detail="Forbidden"),
            403,
        ),
    ],
)
@pytest.mark.asyncio
async def test_fallback_provider_propagates_http_status(exception, expected_status):
    config1 = chat_config()
    config2 = chat_config()
    config2["name"] = "chat-fallback"

    provider = _get_fallback_provider([config1, config2])

    with mock.patch("aiohttp.ClientSession") as mock_session:
        mock_client = mock_http_client(MockAsyncResponse({}))
        mock_session.return_value = mock_client
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            exception,
        ]

        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Tell me a joke"}],
            temperature=0.5,
        )

        with pytest.raises(Exception, match="All 2 fallback attempts failed") as exc_info:
            await provider.chat(payload)

        assert exc_info.value.status_code == expected_status


@pytest.mark.asyncio
async def test_fallback_chat_keeps_cache_control_for_next_provider():
    from tests.gateway.providers.test_anthropic import chat_config as anthropic_chat_config
    from tests.gateway.providers.test_anthropic import chat_response as anthropic_chat_response

    # OpenAI does not get the markers, but the Anthropic provider it falls back to does.
    provider = _get_fallback_provider([chat_config(), anthropic_chat_config()])
    mock_client = mock_http_client(MockAsyncResponse(chat_response()))
    marked_part = {"type": "text", "text": "Doc", "cache_control": {"type": "ephemeral"}}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncResponse(anthropic_chat_response()),
        ]
        await provider.chat(
            chat.RequestPayload(messages=[{"role": "user", "content": [marked_part]}])
        )

    first_call, second_call = mock_client.post.call_args_list
    assert first_call.kwargs["json"]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Doc"}]}
    ]
    assert second_call.kwargs["json"]["messages"] == [{"role": "user", "content": [marked_part]}]


@pytest.mark.asyncio
async def test_fallback_chat_keeps_thought_signature_for_next_provider():
    from tests.gateway.providers.test_gemini import chat_config as gemini_chat_config
    from tests.gateway.providers.test_gemini import fake_chat_response as gemini_chat_response

    # OpenAI does not get the signature, but the Gemini provider it falls back to does.
    provider = _get_fallback_provider([chat_config(), gemini_chat_config()])
    mock_client = mock_http_client(MockAsyncResponse(chat_response()))
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        mock_client.post.side_effect = [
            Exception("First provider failed"),
            MockAsyncResponse(gemini_chat_response()),
        ]
        await provider.chat(
            chat.RequestPayload(
                messages=[
                    {"role": "user", "content": "What's the weather in Paris?"},
                    {
                        "role": "assistant",
                        "tool_calls": [{**tool_call, "thought_signature": "sig_1"}],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature": 20}'},
                ]
            )
        )

    first_call, second_call = mock_client.post.call_args_list
    assert first_call.kwargs["json"]["messages"][1] == {
        "role": "assistant",
        "tool_calls": [tool_call],
    }
    assert second_call.kwargs["json"]["contents"][1] == {
        "role": "model",
        "parts": [
            {
                "functionCall": {"id": "call_1", "name": "get_weather", "args": {"city": "Paris"}},
                "thoughtSignature": "sig_1",
            }
        ],
    }


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("operation", ["chat", "passthrough"])
@pytest.mark.parametrize("key", ["oci_key", "oci_region"])
@pytest.mark.asyncio
async def test_fallback_does_not_retry_refused_request_fields(key, operation, stream):
    litellm_config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "litellm",
            "name": "meta.llama-3.3-70b-instruct",
            "config": {"litellm_provider": "oci", "litellm_auth_config": {"oci_user": "user"}},
        },
    }
    provider = _get_fallback_provider([litellm_config, chat_config()])
    body = {"messages": [{"role": "user", "content": "Hello"}], key: "caller-value"}

    async def call():
        if operation == "passthrough":
            result = await provider.passthrough(
                PassthroughAction.OPENAI_CHAT, body | {"stream": stream}
            )
        elif stream:
            result = provider.chat_stream(chat.RequestPayload(**body))
        else:
            result = await provider.chat(chat.RequestPayload(**body))
        if stream:
            async for _ in result:
                pass

    mock_client = mock_http_client(
        MockAsyncStreamingResponse(chat_stream_response())
        if stream
        else MockAsyncResponse(chat_response())
    )
    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client) as mock_session,
        mock.patch("litellm.acompletion") as mock_completion,
    ):
        with pytest.raises(
            AIGatewayRequestRefusedException, match=f"^The request must not set '{key}'"
        ) as exc:
            await call()

    assert exc.value.status_code == 400
    mock_completion.assert_not_called()
    mock_session.assert_not_called()
    mock_client.post.assert_not_called()
