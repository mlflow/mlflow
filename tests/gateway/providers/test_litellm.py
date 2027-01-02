import asyncio
import contextlib
from unittest import mock

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from mlflow.exceptions import MlflowException
from mlflow.gateway.config import EndpointConfig, LiteLLMConfig
from mlflow.gateway.providers.base import PassthroughAction
from mlflow.gateway.providers.litellm import LiteLLMAdapter, LiteLLMProvider
from mlflow.gateway.schemas import chat, embeddings
from mlflow.gateway.ssrf import stored_model_check, upstream_ssrf_protection
from mlflow.utils.validation import (
    GATEWAY_REGION_KEYS,
    GATEWAY_VERTEX_CREDENTIAL_KEYS,
    _validate_gateway_secret_auth_config,
    _validate_gateway_secret_value,
)

from tests.helper_functions import service_account_key

TEST_MESSAGE = "This is a test"


def chat_config():
    return {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "litellm",
            "name": "claude-3-5-sonnet-20241022",
            "config": {
                "litellm_auth_config": {"api_key": "test-key"},
            },
        },
    }


def chat_config_with_api_base():
    return {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "litellm",
            "name": "custom-model",
            "config": {
                "litellm_auth_config": {
                    "api_key": "test-key",
                    "api_base": "https://custom-api.example.com",
                },
            },
        },
    }


def chat_config_with_provider():
    return {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "litellm",
            "name": "claude-3-5-sonnet-20241022",
            "config": {
                "litellm_provider": "anthropic",
                "litellm_auth_config": {"api_key": "test-key"},
            },
        },
    }


def embeddings_config():
    return {
        "name": "embeddings",
        "endpoint_type": "llm/v1/embeddings",
        "model": {
            "provider": "litellm",
            "name": "text-embedding-3-small",
            "config": {
                "litellm_auth_config": {"api_key": "test-key"},
            },
        },
    }


def mock_litellm_chat_response():
    """Create a mock LiteLLM chat response object."""
    response = mock.MagicMock()
    response.id = "litellm-chat-id"
    response.object = "chat.completion"
    response.created = 1234567890
    response.model = "claude-3-5-sonnet-20241022"

    choice = mock.MagicMock()
    choice.index = 0
    choice.message = mock.MagicMock()
    choice.message.role = "assistant"
    choice.message.content = TEST_MESSAGE
    choice.message.tool_calls = None
    choice.finish_reason = "stop"

    response.choices = [choice]
    response.usage = mock.MagicMock()
    response.usage.prompt_tokens = 10
    response.usage.completion_tokens = 20
    response.usage.total_tokens = 30
    response.usage.prompt_tokens_details = None

    return response


def mock_litellm_embeddings_response():
    """Create a mock LiteLLM embeddings response object."""
    response = mock.MagicMock()
    response.model = "text-embedding-3-small"

    data = mock.MagicMock()
    data.__getitem__ = lambda self, key: [0.1, 0.2, 0.3] if key == "embedding" else None
    response.data = [data]

    response.usage = mock.MagicMock()
    response.usage.prompt_tokens = 5
    response.usage.total_tokens = 5

    return response


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
def test_litellm_config_accepts_region_names(key):
    config = LiteLLMConfig(litellm_provider="sagemaker", litellm_auth_config={key: "us-east-1"})
    assert config.litellm_auth_config[key] == "us-east-1"


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
@pytest.mark.parametrize("value", ["evil.example", "evil.example/#", "US-EAST-1", 1, 0, False, []])
def test_litellm_config_rejects_non_region_names(key, value):
    with pytest.raises(ValidationError, match=f"{key} must contain only") as exc:
        LiteLLMConfig(
            litellm_provider="sagemaker",
            litellm_auth_config={key: value, "aws_secret_access_key": "TOPSECRET"},
        )
    assert "TOPSECRET" not in str(exc.value)
    if isinstance(value, str):
        assert value not in str(exc.value)


@pytest.mark.parametrize("key", sorted(GATEWAY_REGION_KEYS))
def test_endpoint_config_hides_litellm_secrets_in_region_errors(key):
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "litellm",
            "name": "sagemaker/my-endpoint",
            "config": {
                "litellm_provider": "sagemaker",
                "litellm_auth_config": {
                    key: "evil.example/#",
                    "aws_secret_access_key": "TOPSECRET",
                },
            },
        },
    }
    with pytest.raises(ValidationError, match=f"{key} must contain only") as exc:
        EndpointConfig(**config)
    assert "TOPSECRET" not in str(exc.value)


@pytest.mark.parametrize("value", ["myorg-myaccount", "xy12345.us-east-1.aws"])
def test_litellm_config_accepts_snowflake_account_ids(value):
    config = LiteLLMConfig(
        litellm_provider="snowflake", litellm_auth_config={"account_id": value, "api_key": "k"}
    )
    assert config.litellm_auth_config["account_id"] == value


@pytest.mark.parametrize("value", ["127.0.0.1:8443/x#", "user@example.com", "xy12345\n", 1])
def test_litellm_config_rejects_invalid_snowflake_account_ids(value):
    with pytest.raises(ValidationError, match="account_id must contain only") as exc:
        LiteLLMConfig(
            litellm_provider="snowflake",
            litellm_auth_config={"account_id": value, "api_key": "TOPSECRET"},
        )
    assert "TOPSECRET" not in str(exc.value)
    if isinstance(value, str):
        assert value not in str(exc.value)


def test_litellm_not_installed():
    config = chat_config()
    with mock.patch("importlib.util.find_spec", return_value=None):
        with pytest.raises(MlflowException, match="pip install litellm"):
            LiteLLMProvider(EndpointConfig(**config))


@pytest.mark.asyncio
async def test_chat():
    config = chat_config()
    mock_response = mock_litellm_chat_response()

    with mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": TEST_MESSAGE}],
            "temperature": 0.7,
            "max_tokens": 100,
        }
        response = await provider.chat(chat.RequestPayload(**payload))

        assert response.id == "litellm-chat-id"
        assert response.object == "chat.completion"
        assert response.model == "claude-3-5-sonnet-20241022"
        assert len(response.choices) == 1
        assert response.choices[0].message.content == TEST_MESSAGE
        assert response.usage.prompt_tokens == 10
        assert response.usage.completion_tokens == 20
        assert response.usage.total_tokens == 30

        # Verify litellm was called with correct parameters
        mock_completion.assert_called_once()
        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["model"] == "claude-3-5-sonnet-20241022"
        assert call_kwargs["messages"] == [{"role": "user", "content": TEST_MESSAGE}]
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_tokens"] == 100
        assert call_kwargs["api_key"] == "test-key"


@pytest.mark.asyncio
async def test_chat_with_api_base():
    config = chat_config_with_api_base()
    mock_response = mock_litellm_chat_response()

    with mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

        # Verify API base is passed
        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["api_base"] == "https://custom-api.example.com"


@pytest.mark.asyncio
async def test_chat_with_provider_prefix():
    config = chat_config_with_provider()
    mock_response = mock_litellm_chat_response()

    with mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

        # Verify model name includes provider prefix
        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["model"] == "anthropic/claude-3-5-sonnet-20241022"


@pytest.mark.asyncio
async def test_chat_stream():
    config = chat_config()

    # Create mock streaming chunks
    async def mock_stream():
        chunk1 = mock.MagicMock()
        chunk1.id = "chunk-1"
        chunk1.object = "chat.completion.chunk"
        chunk1.created = 1234567890
        chunk1.model = "claude-3-5-sonnet-20241022"
        chunk1.usage = None
        choice1 = mock.MagicMock()
        choice1.index = 0
        choice1.delta = mock.MagicMock(spec=["role", "content"])
        choice1.delta.role = "assistant"
        choice1.delta.content = "Hello"
        choice1.finish_reason = None
        chunk1.choices = [choice1]
        yield chunk1

        chunk2 = mock.MagicMock()
        chunk2.id = "chunk-2"
        chunk2.object = "chat.completion.chunk"
        chunk2.created = 1234567890
        chunk2.model = "claude-3-5-sonnet-20241022"
        chunk2.usage = None
        choice2 = mock.MagicMock()
        choice2.index = 0
        choice2.delta = mock.MagicMock(spec=["content"])
        choice2.delta.content = " world"
        choice2.finish_reason = "stop"
        chunk2.choices = [choice2]
        yield chunk2

        # Final usage-only chunk (litellm emits this when include_usage is set).
        chunk3 = mock.MagicMock()
        chunk3.id = "chunk-3"
        chunk3.object = "chat.completion.chunk"
        chunk3.created = 1234567890
        chunk3.model = "claude-3-5-sonnet-20241022"
        chunk3.choices = []
        chunk3.usage = mock.MagicMock()
        chunk3.usage.prompt_tokens = 10
        chunk3.usage.completion_tokens = 20
        chunk3.usage.total_tokens = 30
        chunk3.usage.prompt_tokens_details = None
        yield chunk3

    with mock.patch("litellm.acompletion", return_value=mock_stream()) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config), enable_tracing=True)
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }

        chunks = [chunk async for chunk in provider.chat_stream(chat.RequestPayload(**payload))]

        assert len(chunks) == 3
        assert chunks[0].choices[0].delta.content == "Hello"
        assert chunks[1].choices[0].delta.content == " world"
        assert chunks[1].choices[0].finish_reason == "stop"
        # Final chunk forwards token usage instead of content.
        assert chunks[2].usage.prompt_tokens == 10
        assert chunks[2].usage.completion_tokens == 20
        assert chunks[2].usage.total_tokens == 30
        # No cache details reported by the provider => field is omitted.
        assert chunks[2].usage.prompt_tokens_details is None

        # Verify stream parameter was set
        call_kwargs = mock_completion.call_args[1]
        assert call_kwargs["stream"] is True
        assert call_kwargs["stream_options"]["include_usage"] is True


@pytest.mark.asyncio
async def test_chat_stream_keeps_parallel_tool_call_indices():
    def make_chunk(*tool_calls):
        chunk = mock.MagicMock()
        chunk.id = "chunk"
        chunk.object = "chat.completion.chunk"
        chunk.created = 1234567890
        chunk.model = "gpt-4o"
        chunk.usage = None
        choice = mock.MagicMock()
        choice.index = 0
        choice.finish_reason = None
        choice.delta = mock.MagicMock(spec=["role", "content", "tool_calls"])
        choice.delta.role = None
        choice.delta.content = None
        choice.delta.tool_calls = [
            mock.MagicMock(index=i, id=id_, type="function", function=mock.MagicMock())
            for i, id_, _, _ in tool_calls
        ]
        for tc, (_, _, name, args) in zip(choice.delta.tool_calls, tool_calls):
            tc.function.name = name
            tc.function.arguments = args
        chunk.choices = [choice]
        return chunk

    async def mock_stream():
        yield make_chunk((0, "call_a", "get_weather", ""))
        yield make_chunk((1, "call_b", "get_time", ""))
        # A later chunk carries arguments for call 1 only.
        yield make_chunk((1, None, None, '{"tz": "UTC"}'))
        yield make_chunk((0, None, None, '{"city": "Baku"}'))

    with mock.patch("litellm.acompletion", return_value=mock_stream()) as mock_acompletion:
        provider = LiteLLMProvider(EndpointConfig(**chat_config()), enable_tracing=True)
        payload = {"messages": [{"role": "user", "content": "Hi"}], "stream": True}
        chunks = [c async for c in provider.chat_stream(chat.RequestPayload(**payload))]

    mock_acompletion.assert_called_once()
    calls = [tc for c in chunks for tc in c.choices[0].delta.tool_calls]
    assert [tc.index for tc in calls] == [0, 1, 1, 0]
    args = {}
    for tc in calls:
        args[tc.index] = args.get(tc.index, "") + (tc.function.arguments or "")
    assert args == {0: '{"city": "Baku"}', 1: '{"tz": "UTC"}'}


@pytest.mark.asyncio
async def test_chat_stream_forwards_zero_token_usage():
    config = chat_config()

    async def mock_stream():
        chunk = mock.MagicMock()
        chunk.id = "chunk-1"
        chunk.object = "chat.completion.chunk"
        chunk.created = 1234567890
        chunk.model = "claude-3-5-sonnet-20241022"
        chunk.choices = []
        chunk.usage = mock.MagicMock()
        chunk.usage.prompt_tokens = 0
        chunk.usage.completion_tokens = 0
        chunk.usage.total_tokens = 0
        chunk.usage.prompt_tokens_details = None
        yield chunk

    with mock.patch("litellm.acompletion", return_value=mock_stream()):
        provider = LiteLLMProvider(EndpointConfig(**config), enable_tracing=True)
        payload = {"messages": [{"role": "user", "content": "Hi"}], "stream": True}
        chunks = [chunk async for chunk in provider.chat_stream(chat.RequestPayload(**payload))]

    # A valid all-zero usage payload must still be forwarded, not dropped.
    assert chunks[-1].usage.total_tokens == 0


@pytest.mark.asyncio
async def test_chat_stream_forwards_cached_tokens():
    config = chat_config()

    async def mock_stream():
        chunk = mock.MagicMock()
        chunk.id = "chunk-1"
        chunk.object = "chat.completion.chunk"
        chunk.created = 1234567890
        chunk.model = "claude-3-5-sonnet-20241022"
        chunk.choices = []
        chunk.usage = mock.MagicMock()
        chunk.usage.prompt_tokens = 100
        chunk.usage.completion_tokens = 10
        chunk.usage.total_tokens = 110
        chunk.usage.prompt_tokens_details = mock.MagicMock()
        chunk.usage.prompt_tokens_details.cached_tokens = 80
        yield chunk

    with mock.patch("litellm.acompletion", return_value=mock_stream()):
        provider = LiteLLMProvider(EndpointConfig(**config), enable_tracing=True)
        payload = {"messages": [{"role": "user", "content": "Hi"}], "stream": True}
        chunks = [chunk async for chunk in provider.chat_stream(chat.RequestPayload(**payload))]

    # Cache-read tokens (a subset of prompt_tokens) are forwarded so clients can price cache hits.
    assert chunks[-1].usage.prompt_tokens == 100
    assert chunks[-1].usage.prompt_tokens_details.cached_tokens == 80


@pytest.mark.asyncio
async def test_embeddings():
    config = embeddings_config()
    mock_response = mock_litellm_embeddings_response()

    with mock.patch("litellm.aembedding", return_value=mock_response) as mock_embedding:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"input": "Hello world"}
        response = await provider.embeddings(embeddings.RequestPayload(**payload))

        assert response.model == "text-embedding-3-small"
        assert len(response.data) == 1
        assert response.data[0].embedding == [0.1, 0.2, 0.3]
        assert response.usage.prompt_tokens == 5
        assert response.usage.total_tokens == 5

        # Verify litellm was called with correct parameters
        mock_embedding.assert_called_once()
        call_kwargs = mock_embedding.call_args[1]
        assert call_kwargs["model"] == "text-embedding-3-small"
        assert call_kwargs["input"] == "Hello world"
        assert call_kwargs["api_key"] == "test-key"


@pytest.mark.asyncio
async def test_embeddings_batch():
    config = embeddings_config()

    # Create mock response for batch
    response = mock.MagicMock()
    response.model = "text-embedding-3-small"

    data1 = mock.MagicMock()
    data1.__getitem__ = lambda self, key: [0.1, 0.2, 0.3] if key == "embedding" else None
    data2 = mock.MagicMock()
    data2.__getitem__ = lambda self, key: [0.4, 0.5, 0.6] if key == "embedding" else None
    response.data = [data1, data2]

    response.usage = mock.MagicMock()
    response.usage.prompt_tokens = 10
    response.usage.total_tokens = 10

    with mock.patch("litellm.aembedding", return_value=response):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"input": ["Hello", "World"]}
        response_payload = await provider.embeddings(embeddings.RequestPayload(**payload))

        assert len(response_payload.data) == 2
        assert response_payload.data[0].embedding == [0.1, 0.2, 0.3]
        assert response_payload.data[1].embedding == [0.4, 0.5, 0.6]


def test_adapter_chat_to_model():
    config = EndpointConfig(**chat_config())
    payload = {
        "messages": [{"role": "user", "content": TEST_MESSAGE}],
        "temperature": 0.7,
    }

    result = LiteLLMAdapter.chat_to_model(payload, config)

    assert result["model"] == "claude-3-5-sonnet-20241022"
    assert result["messages"] == [{"role": "user", "content": TEST_MESSAGE}]
    assert result["temperature"] == 0.7


def test_adapter_embeddings_to_model():
    config = EndpointConfig(**embeddings_config())
    payload = {"input": TEST_MESSAGE}

    result = LiteLLMAdapter.embeddings_to_model(payload, config)

    assert result["model"] == "text-embedding-3-small"
    assert result["input"] == TEST_MESSAGE


def test_adapter_chat_to_model_with_provider():
    config = EndpointConfig(**chat_config_with_provider())
    payload = {
        "messages": [{"role": "user", "content": TEST_MESSAGE}],
        "temperature": 0.7,
    }

    result = LiteLLMAdapter.chat_to_model(payload, config)

    assert result["model"] == "anthropic/claude-3-5-sonnet-20241022"
    assert result["messages"] == [{"role": "user", "content": TEST_MESSAGE}]
    assert result["temperature"] == 0.7


def test_adapter_model_to_chat():
    config = EndpointConfig(**chat_config())
    resp = {
        "id": "test-id",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": TEST_MESSAGE, "tool_calls": None},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
    }

    result = LiteLLMAdapter.model_to_chat(resp, config)

    assert result.id == "test-id"
    assert result.model == "test-model"
    assert len(result.choices) == 1
    assert result.choices[0].message.content == TEST_MESSAGE
    assert result.usage.prompt_tokens == 10


def test_adapter_model_to_embeddings():
    config = EndpointConfig(**embeddings_config())
    resp = {
        "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}],
        "model": "test-model",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }

    result = LiteLLMAdapter.model_to_embeddings(resp, config)

    assert result.model == "test-model"
    assert len(result.data) == 1
    assert result.data[0].embedding == [0.1, 0.2, 0.3]
    assert result.data[0].index == 0
    assert result.usage.prompt_tokens == 5


# Passthrough tests


def mock_response_with_model_dump():
    """Create a mock response object that supports model_dump()."""
    response = mock.MagicMock()
    response.model_dump.return_value = {
        "id": "test-response-id",
        "output": "Test response output",
        "model": "test-model",
    }
    return response


@pytest.mark.asyncio
async def test_passthrough_openai_responses():
    config = chat_config()
    mock_response = mock_response_with_model_dump()

    with mock.patch("litellm.aresponses", return_value=mock_response) as mock_aresponses:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"input": "Hello, world!"}

        result = await provider.passthrough(
            PassthroughAction.OPENAI_RESPONSES,
            payload,
            headers=None,
        )

        assert result["id"] == "test-response-id"
        assert result["output"] == "Test response output"
        mock_aresponses.assert_called_once()
        call_kwargs = mock_aresponses.call_args[1]
        assert call_kwargs["model"] == "claude-3-5-sonnet-20241022"
        assert call_kwargs["input"] == "Hello, world!"


@pytest.mark.asyncio
async def test_passthrough_openai_responses_streaming():
    config = chat_config()

    async def mock_stream():
        for i in range(2):
            chunk = mock.MagicMock()
            chunk.model_dump.return_value = {"chunk": i, "content": f"part{i}"}
            yield chunk

    with mock.patch("litellm.aresponses", return_value=mock_stream()):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"input": "Hello, world!", "stream": True}

        result = await provider.passthrough(
            PassthroughAction.OPENAI_RESPONSES,
            payload,
            headers=None,
        )

        chunks = [chunk async for chunk in result]
        assert len(chunks) == 2
        assert b"data:" in chunks[0]


@pytest.mark.asyncio
async def test_passthrough_anthropic_messages():
    config = chat_config_with_provider()
    mock_response = mock.MagicMock()
    mock_response.model_dump.return_value = {
        "id": "msg-test-id",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
    }

    with mock.patch(
        "litellm.anthropic.messages.acreate", return_value=mock_response
    ) as mock_acreate:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 100,
        }

        result = await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES,
            payload,
            headers=None,
        )

        assert result["id"] == "msg-test-id"
        assert result["type"] == "message"
        mock_acreate.assert_called_once()
        call_kwargs = mock_acreate.call_args[1]
        assert call_kwargs["model"] == "anthropic/claude-3-5-sonnet-20241022"
        assert call_kwargs["max_tokens"] == 100


@pytest.mark.asyncio
async def test_passthrough_anthropic_messages_streaming():
    config = chat_config_with_provider()

    async def mock_stream():
        # LiteLLM returns raw SSE bytes for Anthropic streaming
        yield b'event: message_start\ndata: {"type":"message_start"}\n\n'
        yield b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"text":"Hello"}}\n\n'  # noqa: E501
        yield b'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    with mock.patch(
        "litellm.anthropic.messages.acreate", return_value=mock_stream()
    ) as mock_acreate:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 100,
            "stream": True,
        }

        result = await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES,
            payload,
            headers=None,
        )

        chunks = [chunk async for chunk in result]
        assert len(chunks) == 3
        assert b"message_start" in chunks[0]
        assert b"content_block_delta" in chunks[1]
        assert b"message_stop" in chunks[2]

        mock_acreate.assert_called_once()
        call_kwargs = mock_acreate.call_args[1]
        assert call_kwargs["stream"] is True
        assert call_kwargs["model"] == "anthropic/claude-3-5-sonnet-20241022"


_ADVISOR_TOOL = {"type": "advisor_20260301", "name": "advisor", "model": "claude-opus-4-6"}
_FUNCTION_TOOL = {"name": "advisor", "input_schema": {"type": "object"}}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tools", [[_ADVISOR_TOOL], [_FUNCTION_TOOL, _ADVISOR_TOOL]])
async def test_passthrough_anthropic_messages_refuses_advisor_tool_by_default(tools, stream):
    provider = LiteLLMProvider(EndpointConfig(**chat_config_with_provider()))
    payload = {"messages": [], "max_tokens": 100, "tools": tools, "stream": stream}

    with mock.patch("litellm.anthropic.messages.acreate") as mock_acreate:
        with pytest.raises(
            HTTPException, match="set MLFLOW_GATEWAY_ALLOW_LITELLM_ADVISOR_TOOL=true"
        ) as exc:
            await provider.passthrough(PassthroughAction.ANTHROPIC_MESSAGES, payload, headers=None)

    assert exc.value.status_code == 400
    mock_acreate.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "target", "tools", "allow_advisor_tool"),
    [
        (
            PassthroughAction.ANTHROPIC_MESSAGES,
            "litellm.anthropic.messages.acreate",
            [_FUNCTION_TOOL, _ADVISOR_TOOL],
            True,
        ),
        (
            PassthroughAction.ANTHROPIC_MESSAGES,
            "litellm.anthropic.messages.acreate",
            [_FUNCTION_TOOL],
            False,
        ),
        (PassthroughAction.OPENAI_CHAT, "litellm.acompletion", [_ADVISOR_TOOL], False),
        (PassthroughAction.OPENAI_RESPONSES, "litellm.aresponses", [_ADVISOR_TOOL], False),
        (
            PassthroughAction.GEMINI_GENERATE_CONTENT,
            "litellm.google_genai.agenerate_content",
            [_ADVISOR_TOOL],
            False,
        ),
    ],
)
async def test_passthrough_forwards_other_tools_and_routes(
    monkeypatch, action, target, tools, allow_advisor_tool
):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOW_LITELLM_ADVISOR_TOOL", str(allow_advisor_tool))
    provider = LiteLLMProvider(EndpointConfig(**chat_config_with_provider()))
    mock_response = mock.MagicMock()
    mock_response.model_dump.return_value = {}

    with mock.patch(target, return_value=mock_response) as mock_call:
        await provider.passthrough(action, {"tools": tools}, headers=None)

    assert mock_call.call_args.kwargs["tools"] == tools


@pytest.mark.asyncio
async def test_passthrough_gemini_generate_content():
    config = chat_config()
    mock_response = mock.MagicMock()
    mock_response.model_dump.return_value = {
        "candidates": [{"content": {"parts": [{"text": "Generated content"}]}}],
    }

    with mock.patch(
        "litellm.google_genai.agenerate_content", return_value=mock_response
    ) as mock_agenerate:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "contents": [{"parts": [{"text": "Generate something"}]}],
        }

        result = await provider.passthrough(
            PassthroughAction.GEMINI_GENERATE_CONTENT,
            payload,
            headers=None,
        )

        assert "candidates" in result
        mock_agenerate.assert_called_once()


@pytest.mark.asyncio
async def test_passthrough_gemini_stream_generate_content():
    config = chat_config()

    async def mock_stream():
        for i in range(2):
            chunk = mock.MagicMock()
            chunk.model_dump.return_value = {
                "candidates": [{"content": {"parts": [{"text": f"chunk{i}"}]}}]
            }
            yield chunk

    # agenerate_content is called with stream=True for streaming
    with mock.patch("litellm.google_genai.agenerate_content", return_value=mock_stream()):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "contents": [{"parts": [{"text": "Generate something"}]}],
        }

        result = provider._passthrough_gemini_stream_generate_content({
            "model": "claude-3-5-sonnet-20241022",
            **payload,
        })

        chunks = [chunk async for chunk in result]
        assert len(chunks) == 2
        assert chunks[0].model_dump() == {
            "candidates": [{"content": {"parts": [{"text": "chunk0"}]}}]
        }


@pytest.mark.asyncio
async def test_passthrough_openai_chat():
    config = chat_config()
    mock_response = mock_response_with_model_dump()
    mock_response.model_dump.return_value = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"message": {"role": "assistant", "content": "Hello!"}}],
    }

    with mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
        }

        result = await provider.passthrough(
            PassthroughAction.OPENAI_CHAT,
            payload,
            headers=None,
        )

        assert result["id"] == "chatcmpl-test"
        assert result["object"] == "chat.completion"
        mock_completion.assert_called_once()


@pytest.mark.asyncio
async def test_passthrough_openai_chat_streaming_ends_with_done():
    config = chat_config()

    async def mock_stream():
        chunk = mock.MagicMock()
        chunk.model_dump.return_value = {"id": "chatcmpl-test", "choices": []}
        yield chunk

    with mock.patch("litellm.acompletion", return_value=mock_stream()):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}

        result = await provider.passthrough(PassthroughAction.OPENAI_CHAT, payload, headers=None)

        chunks = [chunk async for chunk in result]
        assert chunks == [
            b'data: {"id": "chatcmpl-test", "choices": []}\n\n',
            b"data: [DONE]\n\n",
        ]


@pytest.mark.asyncio
async def test_passthrough_openai_embeddings():
    config = embeddings_config()
    mock_response = mock.MagicMock()
    mock_response.model_dump.return_value = {
        "object": "list",
        "data": [{"embedding": [0.1, 0.2, 0.3], "index": 0}],
        "model": "text-embedding-3-small",
    }

    with mock.patch("litellm.aembedding", return_value=mock_response) as mock_embedding:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"input": "Hello, world!"}

        result = await provider.passthrough(
            PassthroughAction.OPENAI_EMBEDDINGS,
            payload,
            headers=None,
        )

        assert result["object"] == "list"
        assert len(result["data"]) == 1
        mock_embedding.assert_called_once()


def test_response_to_dict_with_model_dump():
    config = chat_config()
    provider = LiteLLMProvider(EndpointConfig(**config))

    response = mock.MagicMock()
    response.model_dump.return_value = {"key": "value"}

    result = provider._response_to_dict(response)
    assert result == {"key": "value"}


def test_response_to_dict_with_dict_input():
    config = chat_config()
    provider = LiteLLMProvider(EndpointConfig(**config))

    result = provider._response_to_dict({"key": "value"})
    assert result == {"key": "value"}


def test_response_to_dict_with_unknown_type_raises():
    config = chat_config()
    provider = LiteLLMProvider(EndpointConfig(**config))

    with pytest.raises(TypeError, match="Unexpected response type"):
        provider._response_to_dict("string value")


# Token extraction tests


def test_litellm_extract_passthrough_token_usage_openai_format():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "chatcmpl-123",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(PassthroughAction.OPENAI_CHAT, result)
    assert token_usage == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_litellm_extract_passthrough_token_usage_anthropic_format():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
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


def test_litellm_extract_passthrough_token_usage_gemini_format():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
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


def test_litellm_extract_passthrough_token_usage_gemini_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    result = {
        "candidates": [{"content": {"parts": [{"text": "Hello"}]}}],
        "usageMetadata": {
            "promptTokenCount": 10,
            "candidatesTokenCount": 20,
            "totalTokenCount": 30,
            "cachedContentTokenCount": 5,
        },
    }
    token_usage = provider._extract_passthrough_token_usage(
        PassthroughAction.GEMINI_GENERATE_CONTENT, result
    )
    assert token_usage == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "cache_read_input_tokens": 5,
    }


def test_litellm_extract_passthrough_token_usage_no_usage():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    result = {"id": "chatcmpl-123", "choices": []}
    token_usage = provider._extract_passthrough_token_usage(PassthroughAction.OPENAI_CHAT, result)
    assert token_usage is None


def test_litellm_extract_streaming_token_usage_openai_format():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"id":"chatcmpl-123","usage":'
        b'{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_litellm_extract_streaming_token_usage_anthropic_message_start():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = b'data: {"type":"message_start","message":{"usage":{"input_tokens":100}}}\n'
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {"input_tokens": 100}


def test_litellm_extract_streaming_token_usage_anthropic_message_delta():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = b'data: {"type":"message_delta","usage":{"output_tokens":50}}\n'
    result = provider._extract_streaming_token_usage(chunk)
    # Method only returns chunk's usage; total is calculated by _stream_passthrough_with_usage
    assert result == {"output_tokens": 50}


def test_litellm_extract_streaming_token_usage_gemini_format():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"candidates":[{"content":{}}],"usageMetadata":'
        b'{"promptTokenCount":10,"candidatesTokenCount":20,"totalTokenCount":30}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
    }


def test_litellm_extract_streaming_token_usage_gemini_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"candidates":[{"content":{}}],"usageMetadata":'
        b'{"promptTokenCount":10,"candidatesTokenCount":20,"totalTokenCount":30,"cachedContentTokenCount":5}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 10,
        "output_tokens": 20,
        "total_tokens": 30,
        "cache_read_input_tokens": 5,
    }


def test_litellm_extract_streaming_token_usage_empty_chunk():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = b""
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_litellm_extract_streaming_token_usage_done_chunk():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = b"data: [DONE]\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_litellm_extract_streaming_token_usage_invalid_json():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = b"data: {invalid json}\n"
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {}


def test_litellm_extract_streaming_token_usage_responses_api():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    # Responses API returns usage in data.response.usage with input_tokens/output_tokens
    chunk = (
        b'data: {"type":"response.completed","response":{"id":"resp_123",'
        b'"usage":{"input_tokens":9,"output_tokens":65,"total_tokens":74}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 9,
        "output_tokens": 65,
        "total_tokens": 74,
    }


def test_litellm_extract_passthrough_token_usage_openai_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    result = {
        "id": "chatcmpl-123",
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 20,
            "total_tokens": 70,
            "prompt_tokens_details": {"cached_tokens": 30},
        },
    }
    token_usage = provider._extract_passthrough_token_usage(PassthroughAction.OPENAI_CHAT, result)
    assert token_usage == {
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
        "cache_read_input_tokens": 30,
    }


def test_litellm_extract_passthrough_token_usage_anthropic_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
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
    assert token_usage == {
        "input_tokens": 140,
        "output_tokens": 50,
        "total_tokens": 190,
        "cache_read_input_tokens": 25,
        "cache_creation_input_tokens": 15,
    }


def test_litellm_extract_streaming_token_usage_openai_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"id":"chatcmpl-123","usage":'
        b'{"prompt_tokens":50,"completion_tokens":20,"total_tokens":70,'
        b'"prompt_tokens_details":{"cached_tokens":30}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 50,
        "output_tokens": 20,
        "total_tokens": 70,
        "cache_read_input_tokens": 30,
    }


def test_litellm_extract_streaming_token_usage_anthropic_message_start_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"type":"message_start","message":{"usage":'
        b'{"input_tokens":100,"cache_read_input_tokens":25}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 100,
        "cache_read_input_tokens": 25,
    }


def test_litellm_extract_streaming_token_usage_responses_api_with_cached_tokens():
    provider = LiteLLMProvider(EndpointConfig(**chat_config()))
    chunk = (
        b'data: {"type":"response.completed","response":{"id":"resp_123",'
        b'"usage":{"input_tokens":100,"output_tokens":50,"total_tokens":150,'
        b'"input_tokens_details":{"cached_tokens":40}}}}\n'
    )
    result = provider._extract_streaming_token_usage(chunk)
    assert result == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "cache_read_input_tokens": 40,
    }


def _addrinfo(*ips: str):
    return [(None, None, None, None, (ip, 0)) for ip in ips]


@pytest.fixture
def protected_request():
    # Simulates a tracking-server request, where the middleware turns the upstream guard on.
    token = upstream_ssrf_protection.set(True)
    try:
        yield
    finally:
        upstream_ssrf_protection.reset(token)


@pytest.mark.asyncio
async def test_chat_blocks_private_api_base_when_upstream_protection_is_on(protected_request):
    # LiteLLM uses its own HTTP client, so the aiohttp connect-time guard never sees this
    # request; the provider must check the host itself before handing the URL to LiteLLM.
    config = chat_config_with_api_base()
    with (
        mock.patch("litellm.acompletion") as mock_completion,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo", mock.AsyncMock(return_value=_addrinfo("10.0.0.1"))
        ),
    ):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        with pytest.raises(HTTPException, match="not a public IP address") as exc:
            await provider.chat(chat.RequestPayload(**payload))

    assert exc.value.status_code == 502
    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_chat_reaches_public_api_base_when_upstream_protection_is_on(protected_request):
    config = chat_config_with_api_base()
    mock_response = mock_litellm_chat_response()
    with (
        mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo", mock.AsyncMock(return_value=_addrinfo("8.8.8.8"))
        ),
    ):
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

    assert mock_completion.call_args[1]["api_base"] == "https://custom-api.example.com"


@pytest.mark.asyncio
async def test_embeddings_block_private_api_base_when_upstream_protection_is_on(
    protected_request,
):
    config = chat_config_with_api_base()
    config["endpoint_type"] = "llm/v1/embeddings"
    with (
        mock.patch("litellm.aembedding") as mock_embedding,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo",
            mock.AsyncMock(return_value=_addrinfo("169.254.169.254")),
        ),
    ):
        provider = LiteLLMProvider(EndpointConfig(**config))
        with pytest.raises(HTTPException, match="not a public IP address"):
            await provider.embeddings(embeddings.RequestPayload(input="hello"))

    mock_embedding.assert_not_called()


def chat_config_with_base_url_alias():
    config = chat_config()
    config["model"]["config"]["litellm_auth_config"] = {
        "api_key": "test-key",
        "base_url": "https://custom-api.example.com",
    }
    return config


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("api_base", "http://127.0.0.1:11434/v1"),
        ("base_url", "http://127.0.0.1:11434/v1"),
        ("model_list", [{"model_name": "m", "litellm_params": {"api_base": "http://10.0.0.1/"}}]),
        ("fallbacks", [{"model": "m", "api_base": "http://10.0.0.1/"}]),
        ("custom_llm_provider", "ollama"),
        ("aws_bedrock_runtime_endpoint", "http://127.0.0.1:11434"),
        ("aws_sts_endpoint", "http://127.0.0.1:11434"),
        ("sagemaker_base_url", "http://127.0.0.1:11434/invocations"),
        ("gigachat_auth_url", "https://oauth.example.com/token"),
        ("oauth_token_url", "http://127.0.0.1:8080/token"),
        ("anthropic_keycloak_token_url", "https://127.0.0.1:8443/token"),
        ("token_exchange_endpoint", "http://127.0.0.1:8080/token"),
        ("url", "http://127.0.0.1:8080"),
        ("wx_credentials", {"url": "http://127.0.0.1:8080", "api_key": "k"}),
        ("watsonx_credentials", {"url": "http://127.0.0.1:8080", "api_key": "k"}),
        ("context_window_fallback_dict", {"m": "big"}),
        ("aws_region_name", "evil.example/invocations?x="),
        ("vertex_location", "evil.example/#"),
        ("vertex_ai_location", "evil.example/#"),
        ("aws_region_name", "us-east-1"),
        ("oci_region", "x@127.0.0.1:8443/y#"),
        ("account_id", "127.0.0.1:8443/x#"),
        ("account_id", "myorg-myaccount"),
    ],
)
@pytest.mark.asyncio
async def test_chat_rejects_destination_override_in_request_payload(key, value):
    # Request models allow extra fields, and this endpoint has no custom api_base so upstream
    # protection is not armed; the caller still must not be able to steer LiteLLM's target.
    assert upstream_ssrf_protection.get() is False
    with mock.patch("litellm.acompletion") as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**chat_config()))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}], key: value}
        with pytest.raises(HTTPException, match=f"The request must not set '{key}'") as exc:
            await provider.chat(chat.RequestPayload(**payload))

    assert exc.value.status_code == 400
    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_embeddings_reject_destination_override_in_request_payload():
    config = chat_config()
    config["endpoint_type"] = "llm/v1/embeddings"
    with mock.patch("litellm.aembedding") as mock_embedding:
        provider = LiteLLMProvider(EndpointConfig(**config))
        with pytest.raises(HTTPException, match="The request must not set 'api_base'"):
            await provider.embeddings(
                embeddings.RequestPayload(input="hello", api_base="http://127.0.0.1:11434/v1")
            )

    mock_embedding.assert_not_called()


@pytest.mark.asyncio
async def test_passthrough_rejects_destination_override_in_request_payload():
    with mock.patch("litellm.acompletion") as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**chat_config()))
        payload = {
            "messages": [{"role": "user", "content": "Hello"}],
            "base_url": "http://169.254.169.254/latest/meta-data/",
        }
        with pytest.raises(HTTPException, match="The request must not set 'base_url'") as exc:
            await provider.passthrough(PassthroughAction.OPENAI_CHAT, payload, headers=None)

    assert exc.value.status_code == 400
    mock_completion.assert_not_called()


@pytest.fixture
def stored_endpoint_request():
    # Simulates a request to an endpoint stored through the tracking server's API.
    token = stored_model_check.set(True)
    try:
        yield
    finally:
        stored_model_check.reset(token)


@pytest.mark.parametrize("operation", ["chat", "chat_stream", "embeddings", "passthrough"])
@pytest.mark.parametrize(
    ("provider_name", "name", "secret", "error"),
    [
        ("oobabooga", "http://127.0.0.1:9999/a", {}, "must be a model name, not a URL"),
        ("huggingface", "HTTPS://127.0.0.1:9999/a", {}, "must be a model name, not a URL"),
        # LiteLLM reads the two halves as one string.
        ("http:", "/127.0.0.1:9999/a", {}, "must be a model name, not a URL"),
        ("openai", "m", {"model": "oobabooga/http://127.0.0.1:9999/a"}, "secret sets 'model'"),
        ("openai", "m", {"model": "gpt-4o"}, "secret sets 'model'"),
    ],
)
@pytest.mark.asyncio
async def test_provider_rejects_stored_model_that_replaces_the_upstream(
    stored_endpoint_request, operation, provider_name, name, secret, error
):
    config = chat_config()
    config["model"]["name"] = name
    config["model"]["config"]["litellm_provider"] = provider_name
    config["model"]["config"]["litellm_auth_config"] = {"api_key": "k", **secret}
    if operation == "embeddings":
        config["endpoint_type"] = "llm/v1/embeddings"
    messages = [{"role": "user", "content": TEST_MESSAGE}]
    with (
        mock.patch("litellm.acompletion") as mock_completion,
        mock.patch("litellm.aembedding") as mock_embedding,
    ):
        provider = LiteLLMProvider(EndpointConfig(**config))
        match operation:
            case "chat":
                call = provider.chat(chat.RequestPayload(messages=messages))
            case "chat_stream":
                call = anext(provider.chat_stream(chat.RequestPayload(messages=messages)))
            case "embeddings":
                call = provider.embeddings(embeddings.RequestPayload(input="hello"))
            case "passthrough":
                call = provider.passthrough(
                    PassthroughAction.OPENAI_CHAT, {"messages": messages}, headers=None
                )
        with pytest.raises(HTTPException, match=error) as exc:
            await call

    assert exc.value.status_code == 502
    assert "127.0.0.1" not in exc.value.detail
    mock_completion.assert_not_called()
    mock_embedding.assert_not_called()


# Option: the provider that reads it, a model of that provider, and a path.
_CREDENTIAL_FILES = {
    "oci_key_file": ("oci", "cohere.command-r-plus", "/made/up/oci_api_key.pem"),
    "chatgpt_auth_file": ("chatgpt", "gpt-5.4", "/made/up/chatgpt/auth.json"),
}
_LITELLM_ENTRY_POINTS = [
    "litellm.acompletion",
    "litellm.aembedding",
    "litellm.aresponses",
    "litellm.anthropic.messages.acreate",
    "litellm.google_genai.agenerate_content",
]


def _credential_file_config(key, endpoint_type="llm/v1/chat"):
    provider, model, path = _CREDENTIAL_FILES[key]
    config = chat_config()
    config["endpoint_type"] = endpoint_type
    config["model"]["name"] = model
    config["model"]["config"] = {
        "litellm_provider": provider,
        "litellm_auth_config": {key: path},
    }
    return config


@pytest.mark.parametrize(
    "operation",
    [
        "chat",
        "chat_stream",
        "embeddings",
        PassthroughAction.OPENAI_CHAT,
        PassthroughAction.OPENAI_EMBEDDINGS,
        PassthroughAction.OPENAI_RESPONSES,
        PassthroughAction.ANTHROPIC_MESSAGES,
        PassthroughAction.GEMINI_GENERATE_CONTENT,
        PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT,
    ],
)
@pytest.mark.parametrize("key", _CREDENTIAL_FILES)
@pytest.mark.asyncio
async def test_provider_rejects_stored_credential_file_without_opt_in(
    stored_endpoint_request, operation, key, monkeypatch
):
    # A secret saved before file paths were refused on write must not make the server read one.
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    messages = [{"role": "user", "content": TEST_MESSAGE}]
    with contextlib.ExitStack() as stack:
        entry_points = [stack.enter_context(mock.patch(name)) for name in _LITELLM_ENTRY_POINTS]
        match operation:
            case "chat":
                provider = LiteLLMProvider(EndpointConfig(**_credential_file_config(key)))
                call = provider.chat(chat.RequestPayload(messages=messages))
            case "chat_stream":
                provider = LiteLLMProvider(EndpointConfig(**_credential_file_config(key)))
                call = anext(provider.chat_stream(chat.RequestPayload(messages=messages)))
            case "embeddings":
                provider = LiteLLMProvider(
                    EndpointConfig(**_credential_file_config(key, "llm/v1/embeddings"))
                )
                call = provider.embeddings(embeddings.RequestPayload(input="hello"))
            case _:
                provider = LiteLLMProvider(EndpointConfig(**_credential_file_config(key)))
                # The caller asking LiteLLM to drop unknown options doesn't lift the check.
                payload = {"messages": messages, "drop_params": True, "stream": True}
                call = provider.passthrough(operation, payload, headers=None)
        with pytest.raises(
            HTTPException, match=f"The endpoint's secret must not contain '{key}'"
        ) as exc:
            await call

    assert exc.value.status_code == 502
    assert _CREDENTIAL_FILES[key][2] not in exc.value.detail
    for entry_point in entry_points:
        entry_point.assert_not_called()


@pytest.mark.parametrize("key", _CREDENTIAL_FILES)
@pytest.mark.asyncio
async def test_provider_checks_credential_file_only_in_stored_secrets_without_opt_in(
    key, monkeypatch
):
    path = _CREDENTIAL_FILES[key][2]

    async def chat_kwargs(stored):
        token = stored_model_check.set(stored)
        try:
            with mock.patch(
                "litellm.acompletion", return_value=mock_litellm_chat_response()
            ) as mock_completion:
                provider = LiteLLMProvider(EndpointConfig(**_credential_file_config(key)))
                await provider.chat(
                    chat.RequestPayload(messages=[{"role": "user", "content": TEST_MESSAGE}])
                )
        finally:
            stored_model_check.reset(token)
        return mock_completion.call_args.kwargs

    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    with pytest.raises(HTTPException, match=f"must not contain '{key}'"):
        await chat_kwargs(stored=True)
    # A YAML gateway config belongs to the operator and is not checked.
    assert (await chat_kwargs(stored=False))[key] == path

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    assert (await chat_kwargs(stored=True))[key] == path


@pytest.mark.asyncio
async def test_provider_keeps_url_model_name_from_operator_config():
    # A YAML gateway config belongs to the operator, who may point a model at a URL.
    assert stored_model_check.get() is False
    config = chat_config()
    config["model"]["name"] = "http://127.0.0.1:9999/a"
    config["model"]["config"]["litellm_provider"] = "oobabooga"
    with mock.patch(
        "litellm.acompletion", return_value=mock_litellm_chat_response()
    ) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

    assert mock_completion.call_args[1]["model"] == "oobabooga/http://127.0.0.1:9999/a"


@pytest.mark.parametrize("operation", ["chat", "chat_stream", "embeddings", "passthrough"])
@pytest.mark.parametrize(
    "key",
    [
        "aws_profile_name",
        "vertex_credentials",
        "oauth_client_credentials",
        "oauth_scope",
        "anthropic_keycloak_client_secret_ref",
        "anthropic_identity_token_file",
        "openai_identity_token_file",
    ],
)
@pytest.mark.asyncio
async def test_provider_rejects_credential_overrides(operation, key):
    config = chat_config()
    if operation == "embeddings":
        config["endpoint_type"] = "llm/v1/embeddings"
    with (
        mock.patch("litellm.acompletion") as completion,
        mock.patch("litellm.aembedding") as embedding,
    ):
        provider = LiteLLMProvider(EndpointConfig(**config))
        extra = {key: "caller-credential-source"}
        if operation == "embeddings":
            call = provider.embeddings(embeddings.RequestPayload(input="hello", **extra))
        elif operation == "chat_stream":
            call = anext(
                provider.chat_stream(
                    chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}], **extra)
                )
            )
        elif operation == "passthrough":
            call = provider.passthrough(
                PassthroughAction.OPENAI_CHAT,
                {"messages": [{"role": "user", "content": "Hello"}], **extra},
                headers=None,
            )
        else:
            call = provider.chat(
                chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}], **extra)
            )
        with pytest.raises(HTTPException, match=f"The request must not set '{key}'") as exc:
            await call
    assert exc.value.status_code == 400
    completion.assert_not_called()
    embedding.assert_not_called()


@pytest.mark.asyncio
async def test_chat_rejects_oauth_client_credentials_in_request_payload(protected_request):
    # litellm's client-credentials flow posts to oauth_token_url (any https host, or http on
    # loopback) before the model call, so a caller must not be able to switch it on.
    config = chat_config_with_api_base()
    config["model"]["config"]["litellm_provider"] = "custom_openai"
    payload = {
        "messages": [{"role": "user", "content": TEST_MESSAGE}],
        "oauth_client_credentials": True,
        "oauth_token_url": "http://127.0.0.1:8080/token",
        "oauth_client_id": "id",
        "oauth_client_secret": "secret",
    }
    with mock.patch("litellm.acompletion") as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        with pytest.raises(
            HTTPException, match="The request must not set 'oauth_token_url'"
        ) as exc:
            await provider.chat(chat.RequestPayload(**payload))

    assert exc.value.status_code == 400
    mock_completion.assert_not_called()


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.asyncio
async def test_chat_rejects_anthropic_workload_identity_options_in_request_payload(protected):
    # litellm's Anthropic workload identity federation reads the Keycloak client secret from
    # the server and posts it to the token endpoint before the model call.
    config = chat_config()
    config["model"]["config"]["litellm_provider"] = "anthropic"
    payload = {
        "messages": [{"role": "user", "content": TEST_MESSAGE}],
        "anthropic_federation_rule_id": "fdrl_test",
        "anthropic_organization_id": "org_test",
        "anthropic_identity_source": "keycloak",
        "anthropic_keycloak_client_id": "id",
        "anthropic_keycloak_auth_method": "client_secret_post",
        "anthropic_keycloak_client_secret_ref": "os.environ/SOME_VAR",
    }
    token = upstream_ssrf_protection.set(protected)
    try:
        with mock.patch("litellm.acompletion") as mock_completion:
            provider = LiteLLMProvider(EndpointConfig(**config))
            with pytest.raises(HTTPException, match="provider credentials are fixed") as exc:
                await provider.chat(chat.RequestPayload(**payload))
    finally:
        upstream_ssrf_protection.reset(token)

    assert exc.value.status_code == 400
    assert "SOME_VAR" not in exc.value.detail
    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_chat_blocks_private_base_url_alias_when_upstream_protection_is_on(
    protected_request,
):
    # litellm treats base_url as api_base, so a stored alias must hit the same check.
    with (
        mock.patch("litellm.acompletion") as mock_completion,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo",
            mock.AsyncMock(return_value=_addrinfo("169.254.169.254")),
        ),
    ):
        provider = LiteLLMProvider(EndpointConfig(**chat_config_with_base_url_alias()))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        with pytest.raises(HTTPException, match="not a public IP address") as exc:
            await provider.chat(chat.RequestPayload(**payload))

    assert exc.value.status_code == 502
    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_chat_folds_public_base_url_alias_into_api_base_when_upstream_protection_is_on(
    protected_request,
):
    mock_response = mock_litellm_chat_response()
    with (
        mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo", mock.AsyncMock(return_value=_addrinfo("8.8.8.8"))
        ),
    ):
        provider = LiteLLMProvider(EndpointConfig(**chat_config_with_base_url_alias()))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

    call_kwargs = mock_completion.call_args[1]
    assert call_kwargs["api_base"] == "https://custom-api.example.com"
    assert "base_url" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "value"),
    [
        (
            "model_list",
            [{"model_name": "m", "litellm_params": {"api_base": "http://10.0.0.1/"}}],
        ),
        ("aws_bedrock_runtime_endpoint", "http://10.0.0.1/"),
        ("aws_sts_endpoint", "http://10.0.0.1/"),
        ("sagemaker_base_url", "http://10.0.0.1/invocations"),
        ("gigachat_auth_url", "https://oauth.example.com/token"),
        ("oauth_token_url", "https://oauth.example.com/token"),
        ("anthropic_keycloak_token_url", "https://oauth.example.com/token"),
        ("token_exchange_endpoint", "https://oauth.example.com/token"),
        ("url", "http://10.0.0.1/"),
        ("wx_credentials", {"url": "http://10.0.0.1/", "api_key": "k"}),
        ("watsonx_credentials", {"url": "http://10.0.0.1/", "api_key": "k"}),
        ("context_window_fallback_dict", {"m": "big"}),
    ],
)
async def test_chat_rejects_stored_destination_keys_when_upstream_protection_is_on(
    protected_request, key, value
):
    config = chat_config()
    config["model"]["config"]["litellm_auth_config"] = {"api_key": "test-key", key: value}
    with mock.patch("litellm.acompletion") as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**config))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        with pytest.raises(HTTPException, match=f"secret sets '{key}'") as exc:
            await provider.chat(chat.RequestPayload(**payload))

    assert exc.value.status_code == 502
    mock_completion.assert_not_called()


@pytest.mark.asyncio
async def test_chat_passes_stored_base_url_through_when_upstream_protection_is_off():
    # The standalone gateway's config file is operator-owned, so LiteLLM keeps its own
    # handling of base_url there.
    assert upstream_ssrf_protection.get() is False
    mock_response = mock_litellm_chat_response()
    with mock.patch("litellm.acompletion", return_value=mock_response) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**chat_config_with_base_url_alias()))
        payload = {"messages": [{"role": "user", "content": TEST_MESSAGE}]}
        await provider.chat(chat.RequestPayload(**payload))

    assert mock_completion.call_args[1]["base_url"] == "https://custom-api.example.com"


def _prepare_litellm_kwargs(payload, auth_config, protected):
    # The kwargs policy only needs configuration, not the optional transport runtime.
    provider = LiteLLMProvider.__new__(LiteLLMProvider)
    provider.litellm_config = LiteLLMConfig(litellm_auth_config=auth_config)
    token = upstream_ssrf_protection.set(protected)
    try:
        return asyncio.run(provider._prepare_litellm_kwargs(payload))
    finally:
        upstream_ssrf_protection.reset(token)


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize("value", ["caller-value", None])
@pytest.mark.parametrize(
    "key",
    [
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "aws_session_name",
        "aws_profile_name",
        "aws_role_name",
        "aws_web_identity_token",
        "aws_external_id",
        "aws_session_tags",
        "vertex_credentials",
        "vertex_ai_credentials",
        "oci_key_file",
        "chatgpt_auth_file",
        "anthropic_federation_rule_id",
        "anthropic_keycloak_client_secret_ref",
        "anthropic_issuer_signing_key_ref",
        "openai_identity_token_file",
    ],
)
def test_credential_request_guard(key, value, protected):
    with pytest.raises(HTTPException, match=f"The request must not set '{key}'") as exc:
        _prepare_litellm_kwargs({key: value}, {key: "configured-value"}, protected)
    assert exc.value.status_code == 400
    assert "caller-value" not in exc.value.detail
    assert "configured-value" not in exc.value.detail


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize(
    ("payload", "auth_config"),
    [
        (
            {"aws_profile_name": "caller-profile"},
            {"aws_access_key_id": "configured-key", "aws_secret_access_key": "configured-secret"},
        ),
        ({"vertex_credentials": "caller-credentials"}, {"vertex_ai_credentials": "configured"}),
        ({"vertex_ai_credentials": "caller-credentials"}, {"vertex_credentials": "configured"}),
    ],
)
def test_credential_selector_guard_precedes_configuration_merge(payload, auth_config, protected):
    with pytest.raises(HTTPException, match="provider credentials are fixed") as exc:
        _prepare_litellm_kwargs(payload, auth_config, protected)
    assert exc.value.status_code == 400


@pytest.mark.parametrize("protected", [False, True])
@pytest.mark.parametrize(
    "auth_config",
    [
        {"aws_access_key_id": "configured-key", "aws_secret_access_key": "configured-secret"},
        {"aws_session_token": "configured-token"},
        {"aws_profile_name": "configured-profile"},
        {"aws_role_name": "configured-role", "aws_session_name": "configured-session"},
        {"aws_web_identity_token": "configured-token", "aws_external_id": "configured-id"},
        {"aws_session_tags": [{"Key": "team", "Value": "configured-team"}]},
        {"vertex_credentials": service_account_key()},
        {"vertex_ai_credentials": service_account_key()},
        {
            "anthropic_federation_rule_id": "fdrl_configured",
            "anthropic_organization_id": "org_configured",
            "anthropic_identity_token_file": "/var/run/secrets/token",
        },
    ],
)
def test_credential_guard_preserves_stored_configuration(auth_config, protected):
    # A Vertex AI service account key is only accepted in secret_value on write.
    if not GATEWAY_VERTEX_CREDENTIAL_KEYS & set(auth_config):
        assert _validate_gateway_secret_auth_config(auth_config) == auth_config
    _validate_gateway_secret_value(auth_config)
    payload = {"messages": [], "temperature": 0.5, "top_k": 2}
    assert _prepare_litellm_kwargs(payload, auth_config, protected) == payload | auth_config
    assert payload == {"messages": [], "temperature": 0.5, "top_k": 2}


def test_credential_request_guard_with_private_upstream_opt_out(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    with pytest.raises(HTTPException, match="The request must not set 'aws_profile_name'") as exc:
        _prepare_litellm_kwargs({"aws_profile_name": "caller-profile"}, None, protected=True)
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_chat_sends_cache_control():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Doc", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Question"},
            ],
        }
    ]

    with mock.patch(
        "litellm.acompletion", return_value=mock_litellm_chat_response()
    ) as mock_completion:
        provider = LiteLLMProvider(EndpointConfig(**chat_config()))
        await provider.chat(chat.RequestPayload(messages=messages))

    assert mock_completion.call_args.kwargs["messages"] == messages
