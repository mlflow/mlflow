import contextlib
import json
from unittest import mock

import pytest
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder

from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.base import PassthroughAction
from mlflow.gateway.providers.databricks import DatabricksConfig, DatabricksProvider
from mlflow.gateway.schemas import chat, embeddings
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracking.fluent import _get_experiment_id

from tests.gateway.tools import (
    MockAsyncResponse,
    MockAsyncStreamingResponse,
    is_under,
    mock_http_client,
    requested_proxy_paths,
)


def _mock_workspace_client(host="https://my-workspace.databricks.com"):
    client = mock.Mock()
    client.config.host = host
    client.config.authenticate.return_value = {"Authorization": "Bearer mock-token"}
    return client


def _make_provider(
    *,
    host: str = "https://my-workspace.databricks.com",
    model_name: str = "databricks-dbrx-instruct",
    enable_tracing: bool = False,
) -> DatabricksProvider:
    endpoint_config = EndpointConfig(
        name="databricks-endpoint",
        endpoint_type="llm/v1/chat",
        model={
            "provider": "databricks",
            "name": model_name,
            "config": {"host": host, "token": "dapi-test-key"},
        },
    )
    provider = DatabricksProvider(endpoint_config, enable_tracing=enable_tracing)
    provider._workspace_client = _mock_workspace_client(host)
    return provider


def _chat_response():
    return {
        "id": "chatcmpl-db-123",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "databricks-dbrx-instruct",
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 20,
            "total_tokens": 30,
        },
        "choices": [
            {
                "message": {"role": "assistant", "content": "Hello from Databricks!"},
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "headers": {"Content-Type": "application/json"},
    }


def _embeddings_response():
    return {
        "object": "list",
        "data": [{"object": "embedding", "embedding": [0.1, 0.2, 0.3], "index": 0}],
        "model": "bge-large-en",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
        "headers": {"Content-Type": "application/json"},
    }


def test_api_base_normalization():
    provider = _make_provider(host="https://my-workspace.databricks.com")
    assert provider._api_base == "https://my-workspace.databricks.com/serving-endpoints"


@pytest.mark.parametrize(
    ("model_name", "expected_base"),
    [
        # Serving endpoint names (simple, no dots) → /serving-endpoints
        ("databricks-dbrx-instruct", "https://my-workspace.databricks.com/serving-endpoints"),
        ("my-custom-endpoint", "https://my-workspace.databricks.com/serving-endpoints"),
        # UC model service FQNs (three-level) → /ai-gateway/mlflow/v1
        (
            "catalog_ml.schema_ml.my-opus5",
            "https://my-workspace.databricks.com/ai-gateway/mlflow/v1",
        ),
        ("system.ai.claude-haiku-4-5", "https://my-workspace.databricks.com/ai-gateway/mlflow/v1"),
        (
            "my_catalog.my_schema.my_model",
            "https://my-workspace.databricks.com/ai-gateway/mlflow/v1",
        ),
    ],
)
def test_api_base_routes_uc_model_to_ai_gateway(model_name, expected_base):
    provider = _make_provider(model_name=model_name)
    assert provider._api_base == expected_base


def test_get_endpoint_url_uc_model():
    provider = _make_provider(model_name="catalog.schema.my-model")
    assert (
        provider.get_endpoint_url("llm/v1/chat")
        == "https://my-workspace.databricks.com/ai-gateway/mlflow/v1/chat/completions"
    )


def test_headers_from_sdk():
    provider = _make_provider()
    assert provider.headers == {"Authorization": "Bearer mock-token"}
    provider._workspace_client.config.authenticate.assert_called_once()


def test_name():
    provider = _make_provider()
    assert provider.DISPLAY_NAME == "Databricks"


def test_sdk_receives_explicit_credentials():
    endpoint_config = EndpointConfig(
        name="databricks-endpoint",
        endpoint_type="llm/v1/chat",
        model={
            "provider": "databricks",
            "name": "databricks-dbrx-instruct",
            "config": {
                "host": "https://my-workspace.databricks.com",
                "token": "dapi-explicit-key",
            },
        },
    )
    provider = DatabricksProvider(endpoint_config)
    with mock.patch("databricks.sdk.WorkspaceClient") as mock_ws:
        mock_ws.return_value = _mock_workspace_client()
        provider._get_workspace_client()
        mock_ws.assert_called_once_with(
            host="https://my-workspace.databricks.com",
            token="dapi-explicit-key",
        )


def test_sdk_oauth_m2m_credentials():
    endpoint_config = EndpointConfig(
        name="databricks-endpoint",
        endpoint_type="llm/v1/chat",
        model={
            "provider": "databricks",
            "name": "databricks-dbrx-instruct",
            "config": {
                "host": "https://my-workspace.databricks.com",
                "client_id": "my-client-id",
                "client_secret": "my-client-secret",
            },
        },
    )
    provider = DatabricksProvider(endpoint_config)
    with mock.patch("databricks.sdk.WorkspaceClient") as mock_ws:
        mock_ws.return_value = _mock_workspace_client()
        provider._get_workspace_client()
        mock_ws.assert_called_once_with(
            host="https://my-workspace.databricks.com",
            client_id="my-client-id",
            client_secret="my-client-secret",
        )


def test_sdk_default_credentials():
    endpoint_config = EndpointConfig(
        name="databricks-endpoint",
        endpoint_type="llm/v1/chat",
        model={
            "provider": "databricks",
            "name": "databricks-dbrx-instruct",
            "config": {},
        },
    )
    provider = DatabricksProvider(endpoint_config)
    with mock.patch("databricks.sdk.WorkspaceClient") as mock_ws:
        mock_ws.return_value = _mock_workspace_client()
        provider._get_workspace_client()
        mock_ws.assert_called_once_with()


@pytest.mark.asyncio
async def test_chat():
    provider = _make_provider()
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Hello"}],
        )
        response = await provider.chat(payload)

    result = jsonable_encoder(response)
    assert result["id"] == "chatcmpl-db-123"
    assert result["choices"][0]["message"]["content"] == "Hello from Databricks!"


def _chat_stream_chunk(content):
    chunk = {
        "id": "chatcmpl-db-123",
        "object": "chat.completion.chunk",
        "created": 1700000000,
        "model": "databricks-gpt-oss-120b",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}}],
    }
    return f"data: {json.dumps(chunk)}\n\n".encode()


_REASONING_PART = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]}
_IMAGE_PART = {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([{"type": "text", "text": "hi"}], "hi"),
        ([{"type": "text", "text": "Hello, "}, {"type": "text", "text": "world"}], "Hello, world"),
        ([_REASONING_PART], None),
        ([_REASONING_PART, {"type": "text", "text": "hi"}], "hi"),
        ([_IMAGE_PART], None),
        ([{"type": "text", "text": "hi"}, _IMAGE_PART], "hi"),
    ],
    ids=["text", "multi-text", "reasoning", "reasoning-then-text", "image", "text-and-image"],
)
@pytest.mark.asyncio
async def test_chat_stream_normalizes_list_content(content, expected):
    provider = _make_provider()
    chunks = [_chat_stream_chunk(content), _chat_stream_chunk("!"), b"data: [DONE]\n\n"]
    mock_client = mock_http_client(MockAsyncStreamingResponse(chunks))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )
        responses = [jsonable_encoder(r) async for r in provider.chat_stream(payload)]

    assert [r["choices"][0]["delta"]["content"] for r in responses] == [expected, "!"]


@pytest.mark.asyncio
async def test_embeddings():
    provider = _make_provider()
    mock_client = mock_http_client(MockAsyncResponse(_embeddings_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        payload = embeddings.RequestPayload(input="Test text")
        response = await provider.embeddings(payload)

    result = jsonable_encoder(response)
    assert result["data"][0]["embedding"] == [0.1, 0.2, 0.3]


def test_config_all_optional():
    config = DatabricksConfig()
    assert config.host is None
    assert config.token is None
    assert config.client_id is None
    assert config.client_secret is None


@pytest.mark.parametrize(
    ("route_type", "expected_suffix"),
    [
        ("llm/v1/chat", "chat/completions"),
        ("llm/v1/completions", "completions"),
        ("llm/v1/embeddings", "embeddings"),
    ],
)
def test_get_endpoint_url(route_type: str, expected_suffix: str):
    provider = _make_provider()
    url = provider.get_endpoint_url(route_type)
    assert url == f"https://my-workspace.databricks.com/serving-endpoints/{expected_suffix}"


def test_get_endpoint_url_unsupported():
    provider = _make_provider()
    with pytest.raises(ValueError, match="Unsupported route_type"):
        provider.get_endpoint_url("llm/v1/unsupported")


@pytest.mark.asyncio
async def test_passthrough_openai_chat():
    provider = _make_provider()
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.OPENAI_CHAT,
            payload={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert result["id"] == "chatcmpl-db-123"
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args[0][0] == (
        "https://my-workspace.databricks.com/serving-endpoints/chat/completions"
    )


@pytest.mark.asyncio
async def test_passthrough_openai_chat_streaming():
    provider = _make_provider()
    chunk_data = (
        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        b'"model":"databricks-dbrx-instruct","choices":[{"index":0,"delta":{"content":"Hi"},'
        b'"finish_reason":null}]}\n\n'
    )
    chunks = [chunk_data, b"data: [DONE]\n\n"]
    mock_client = mock_http_client(MockAsyncStreamingResponse(chunks))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.OPENAI_CHAT,
            payload={
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
        collected = [chunk async for chunk in result]

    assert len(collected) > 0
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args[0][0] == (
        "https://my-workspace.databricks.com/serving-endpoints/chat/completions"
    )


@pytest.mark.asyncio
async def test_passthrough_openai_embeddings():
    provider = _make_provider()
    mock_client = mock_http_client(MockAsyncResponse(_embeddings_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.OPENAI_EMBEDDINGS,
            payload={"input": "Test text"},
        )

    assert result["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args[0][0] == ("https://my-workspace.databricks.com/serving-endpoints/embeddings")


@pytest.mark.asyncio
async def test_passthrough_anthropic_messages():
    provider = _make_provider()
    anthropic_response = {
        "id": "msg-123",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-3-5-sonnet",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "headers": {"Content-Type": "application/json"},
    }
    mock_client = mock_http_client(MockAsyncResponse(anthropic_response))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.ANTHROPIC_MESSAGES,
            payload={"messages": [{"role": "user", "content": "Hello"}]},
        )

    assert result["id"] == "msg-123"
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args[0][0] == (
        "https://my-workspace.databricks.com/serving-endpoints/anthropic/v1/messages"
    )


@pytest.mark.asyncio
async def test_passthrough_gemini_generate_content():
    provider = _make_provider()
    gemini_response = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Hello!"}], "role": "model"},
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3},
        "headers": {"Content-Type": "application/json"},
    }
    mock_client = mock_http_client(MockAsyncResponse(gemini_response))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.GEMINI_GENERATE_CONTENT,
            payload={"contents": [{"parts": [{"text": "Hello"}]}]},
        )

    assert result["candidates"][0]["content"]["parts"][0]["text"] == "Hello!"
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    # {model} should be formatted with the actual model name
    assert call_args[0][0] == (
        "https://my-workspace.databricks.com/serving-endpoints/"
        "gemini/v1beta/models/databricks-dbrx-instruct:generateContent"
    )


@pytest.mark.asyncio
async def test_passthrough_gemini_streaming():
    provider = _make_provider()
    chunk_data = b'data: {"candidates":[{"content":{"parts":[{"text":"Hi"}],"role":"model"}}]}\n\n'
    chunks = [chunk_data, b"data: [DONE]\n\n"]
    mock_client = mock_http_client(MockAsyncStreamingResponse(chunks))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.passthrough(
            action=PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT,
            payload={"contents": [{"parts": [{"text": "Hello"}]}]},
        )
        collected = [chunk async for chunk in result]

    assert len(collected) > 0
    mock_client.post.assert_called_once()
    call_args = mock_client.post.call_args
    assert call_args[0][0] == (
        "https://my-workspace.databricks.com/serving-endpoints/"
        "gemini/v1beta/models/databricks-dbrx-instruct:streamGenerateContent"
    )


@pytest.mark.parametrize(
    "action",
    [PassthroughAction.GEMINI_GENERATE_CONTENT, PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT],
)
@pytest.mark.parametrize(
    "model_name",
    [
        "%2e%2e/%2e%2e/%2e%2e/%2e%2e/api/2.0/token/create?comment=",
        "../../../../api/2.0/token/create?comment=",
    ],
)
@pytest.mark.asyncio
async def test_passthrough_gemini_rejects_dot_segments_in_model_name(model_name, action):
    provider = _make_provider(model_name=model_name)
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    async def call():
        result = await provider.passthrough(action=action, payload={"contents": []})
        if action == PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT:
            [chunk async for chunk in result]

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        pytest.raises(HTTPException, match="segments are not allowed"),
    ):
        await call()

    mock_client.post.assert_not_called()


@pytest.mark.parametrize(
    ("model_name", "path", "expected_url"),
    [
        (
            "databricks-dbrx-instruct",
            "chat/completions",
            "https://my-workspace.databricks.com/serving-endpoints/chat/completions",
        ),
        (
            "databricks-dbrx-instruct",
            "/serving-endpoints/chat/completions",
            "https://my-workspace.databricks.com/serving-endpoints/chat/completions",
        ),
        (
            "databricks-dbrx-instruct",
            "api/2.0/token/create",
            "https://my-workspace.databricks.com/serving-endpoints/api/2.0/token/create",
        ),
        (
            "main.default.my_model",
            "v1/chat/completions",
            "https://my-workspace.databricks.com/ai-gateway/mlflow/v1/chat/completions",
        ),
    ],
)
@pytest.mark.asyncio
async def test_proxy_posts_under_api_root(model_name, path, expected_url):
    provider = _make_provider(model_name=model_name)
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))
    payload = {"messages": [{"role": "user", "content": "Hello"}]}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        result = await provider.proxy(path, payload)

    assert result["id"] == "chatcmpl-db-123"
    mock_client.post.assert_called_once_with(
        expected_url, json=payload, timeout=mock.ANY, allow_redirects=False
    )


@pytest.mark.parametrize("payload", [{}, {"model": "x"}])
@pytest.mark.parametrize(
    ("path", "expected_model"),
    [
        ("databricks-dbrx-instruct/invocations", "databricks-dbrx-instruct"),
        ("/serving-endpoints/databricks-dbrx-instruct/invocations", "databricks-dbrx-instruct"),
        ("databricks-dbrx-instruct/invocations?a=b/c", "databricks-dbrx-instruct"),
        ("Databricks%2Ddbrx-instruct/invo\tcations/", "databricks-dbrx-instruct"),
        (
            "databricks-dbrx-instruct/served-models/my-model/invocations",
            "databricks-dbrx-instruct",
        ),
        ("databricks-claude-opus-4-1/invocations", "databricks-claude-opus-4-1"),
    ],
)
@pytest.mark.asyncio
async def test_proxy_records_model_of_serving_endpoint_in_path(payload, path, expected_model):
    provider = _make_provider(enable_tracing=True)
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.proxy(path, payload)

    mock_client.post.assert_called_once()
    [trace] = TracingClient().search_traces(locations=[_get_experiment_id()])
    [span] = trace.data.spans
    assert span.attributes[SpanAttributeKey.MODEL] == expected_model


@pytest.mark.asyncio
async def test_proxy_records_requested_model_when_path_has_no_serving_endpoint():
    provider = _make_provider(enable_tracing=True)
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.proxy("chat/completions", {"model": "databricks-claude-opus-4-1"})

    mock_client.post.assert_called_once()
    [trace] = TracingClient().search_traces(locations=[_get_experiment_id()])
    [span] = trace.data.spans
    assert span.attributes[SpanAttributeKey.MODEL] == "databricks-claude-opus-4-1"


@pytest.mark.parametrize("model_name", ["databricks-dbrx-instruct", "main.default.my_model"])
@pytest.mark.parametrize(
    "path",
    [
        "../api/2.0/token/create",
        "chat/../../api/2.0/token/create",
        "./chat/completions",
        "%2e%2e/api/2.0/token/create",
        ".%2E/api/2.0/token/create",
        "chat%2f..%2f..%2fapi/2.0/token/create",
        "chat\\..\\..\\api",
        "..?x=1",
        "..#x",
        ".\t./api/2.0/token/create",
        ".%09./api/2.0/token/create",
        "chat/.\r\n./api",
        ".%2\tE/api/2.0/token/create",
        "%2\re%2\ne/api/2.0/token/create",
    ],
)
@pytest.mark.asyncio
async def test_proxy_rejects_dot_segments(model_name, path):
    provider = _make_provider(model_name=model_name)
    mock_client = mock_http_client(MockAsyncResponse(_chat_response()))

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        pytest.raises(AIGatewayException, match="must not contain"),
    ):
        await provider.proxy(path, {})

    mock_client.post.assert_not_called()


@pytest.mark.parametrize(
    ("model_name", "root_path"),
    [
        ("databricks-dbrx-instruct", "/serving-endpoints"),
        ("main.default.my_model", "/ai-gateway/mlflow"),
    ],
)
@pytest.mark.parametrize("shared_guard", [True, False])
@pytest.mark.asyncio
async def test_proxy_keeps_every_request_under_api_root(model_name, root_path, shared_guard):
    provider = _make_provider(model_name=model_name)

    with contextlib.ExitStack() as stack:
        if not shared_guard:
            # Disable the guard in send_proxy_request so only the Databricks guard is exercised.
            mock_check = stack.enter_context(
                mock.patch("mlflow.gateway.providers.utils._has_dot_segment", return_value=False)
            )
        requested = await requested_proxy_paths(lambda path: provider.proxy(path, {}))
    if not shared_guard:
        mock_check.assert_called()

    assert ("a/a", f"{root_path}/a/a") in requested
    assert [(path, url) for path, url in requested if not is_under(url, root_path)] == []
