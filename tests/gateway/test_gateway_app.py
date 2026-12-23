import json
from unittest import mock

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk._logs import LoggerProvider

from mlflow.exceptions import MlflowException
from mlflow.gateway.app import create_app_from_config, create_app_from_env
from mlflow.gateway.config import GatewayConfig
from mlflow.gateway.constants import (
    MLFLOW_GATEWAY_CRUD_ENDPOINT_V3_BASE,
    MLFLOW_GATEWAY_CRUD_ROUTE_BASE,
    MLFLOW_GATEWAY_CRUD_ROUTE_V3_BASE,
    MLFLOW_GATEWAY_ROUTE_BASE,
)
from mlflow.gateway.exceptions import AIGatewayException

from tests.gateway.tools import MockAsyncResponse


@pytest.fixture
def client() -> TestClient:
    config = GatewayConfig(**{
        "endpoints": [
            {
                "name": "completions-gpt4",
                "endpoint_type": "llm/v1/completions",
                "model": {
                    "name": "gpt-4",
                    "provider": "openai",
                    "config": {
                        "openai_api_key": "mykey",
                        "openai_api_base": "https://api.openai.com/v1",
                        "openai_api_version": "2023-05-10",
                        "openai_api_type": "openai",
                    },
                },
            },
            {
                "name": "chat-gpt4",
                "endpoint_type": "llm/v1/chat",
                "model": {
                    "name": "gpt-4",
                    "provider": "openai",
                    "config": {
                        "openai_api_key": "MY_API_KEY",
                    },
                },
            },
            {
                "name": "chat-gpt5",
                "endpoint_type": "llm/v1/chat",
                "model": {
                    "name": "gpt-5",
                    "provider": "openai",
                    "config": {
                        "openai_api_key": "MY_API_KEY",
                    },
                },
            },
        ],
        "routes": [
            {
                "name": "traffic_route1",
                "task_type": "llm/v1/chat",
                "destinations": [
                    {
                        "name": "chat-gpt4",
                        "traffic_percentage": 80,
                    },
                    {
                        "name": "chat-gpt5",
                        "traffic_percentage": 20,
                    },
                ],
            },
        ],
    })
    app = create_app_from_config(config)
    return TestClient(app)


def test_index(client: TestClient):
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["Location"] == "/docs"


def test_health(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "OK"}


def test_health_with_keyword_only_otel_get_logger():
    # Mimics the keyword-only signature introduced in opentelemetry-api 1.46.0
    def get_logger(name, *, version=None, logger_provider=None, schema_url=None, attributes=None):
        pass

    with (
        mock.patch("opentelemetry._logs.get_logger_provider", return_value=LoggerProvider()),
        mock.patch("opentelemetry._logs.get_logger", autospec=get_logger) as mock_get_logger,
    ):
        app = create_app_from_config(GatewayConfig(endpoints=[]))
        response = TestClient(app).get("/health")
    assert response.status_code == 200
    mock_get_logger.assert_not_called()


def test_runtime_feature_toggle_does_not_disable_legacy_standalone_app(
    client: TestClient, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", "false")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "OK"}


def test_favicon(client: TestClient):
    response = client.get("/favicon.ico")
    assert response.status_code == 200


def test_docs(client: TestClient):
    response = client.get("/docs")
    assert response.status_code == 200


def test_search_routes(client: TestClient):
    response = client.get(MLFLOW_GATEWAY_CRUD_ROUTE_BASE)
    assert response.status_code == 200
    assert response.json()["routes"] == [
        {
            "name": "completions-gpt4",
            "route_type": "llm/v1/completions",
            "route_url": "/gateway/completions-gpt4/invocations",
            "model": {
                "name": "gpt-4",
                "provider": "openai",
            },
            "limit": None,
        },
        {
            "name": "chat-gpt4",
            "route_type": "llm/v1/chat",
            "route_url": "/gateway/chat-gpt4/invocations",
            "model": {
                "name": "gpt-4",
                "provider": "openai",
            },
            "limit": None,
        },
        {
            "name": "chat-gpt5",
            "route_type": "llm/v1/chat",
            "route_url": "/gateway/chat-gpt5/invocations",
            "model": {
                "name": "gpt-5",
                "provider": "openai",
            },
            "limit": None,
        },
    ]


def test_get_route(client: TestClient):
    response = client.get(f"{MLFLOW_GATEWAY_CRUD_ROUTE_BASE}chat-gpt4")
    assert response.status_code == 200
    assert response.json() == {
        "name": "chat-gpt4",
        "route_type": "llm/v1/chat",
        "route_url": "/gateway/chat-gpt4/invocations",
        "model": {
            "name": "gpt-4",
            "provider": "openai",
        },
        "limit": None,
    }


def test_get_endpoint_v3(client: TestClient):
    response = client.get(f"{MLFLOW_GATEWAY_CRUD_ENDPOINT_V3_BASE}chat-gpt4")
    assert response.status_code == 200
    assert response.json() == {
        "name": "chat-gpt4",
        "endpoint_type": "llm/v1/chat",
        "model": {"name": "gpt-4", "provider": "openai"},
        "endpoint_url": "/gateway/chat-gpt4/invocations",
        "limit": None,
    }


def test_get_route_v3(client: TestClient):
    response = client.get(f"{MLFLOW_GATEWAY_CRUD_ROUTE_V3_BASE}traffic_route1")
    assert response.status_code == 200
    assert response.json() == {
        "name": "traffic_route1",
        "task_type": "llm/v1/chat",
        "destinations": [
            {"name": "chat-gpt4", "traffic_percentage": 80},
            {"name": "chat-gpt5", "traffic_percentage": 20},
        ],
        "routing_strategy": "TRAFFIC_SPLIT",
    }


def test_dynamic_route():
    config = GatewayConfig(**{
        "endpoints": [
            {
                "name": "chat",
                "endpoint_type": "llm/v1/chat",
                "model": {
                    "name": "gpt-4",
                    "provider": "openai",
                    "config": {
                        "openai_api_key": "mykey",
                        "openai_api_base": "https://api.openai.com/v1",
                    },
                },
                "limit": None,
            }
        ],
        "routes": [
            {
                "name": "traffic_route",
                "task_type": "llm/v1/chat",
                "destinations": [
                    {
                        "name": "chat",
                        "traffic_percentage": 100,
                    }
                ],
            }
        ],
    })
    app = create_app_from_config(config)
    client = TestClient(app)

    resp = {
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1677858242,
        "model": "gpt-4o-mini",
        "usage": {
            "prompt_tokens": 13,
            "completion_tokens": 7,
            "total_tokens": 20,
        },
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "\n\nThis is a test!",
                    "refusal": None,
                },
                "finish_reason": "stop",
                "index": 0,
            }
        ],
        "headers": {"Content-Type": "application/json"},
    }
    with mock.patch(
        "aiohttp.ClientSession.post", return_value=MockAsyncResponse(resp)
    ) as mock_post:
        for name in ["chat", "traffic_route"]:
            resp = client.post(
                f"{MLFLOW_GATEWAY_ROUTE_BASE}{name}/invocations",
                json={"messages": [{"role": "user", "content": "Tell me a joke"}]},
            )
            mock_post.assert_called_once()
            assert resp.status_code == 200
            assert resp.json() == {
                "id": "chatcmpl-abc123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "gpt-4o-mini",
                "provider": "openai",
                "usage": {
                    "prompt_tokens": 13,
                    "completion_tokens": 7,
                    "total_tokens": 20,
                },
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "\n\nThis is a test!",
                            "tool_calls": None,
                            "refusal": None,
                        },
                        "finish_reason": "stop",
                        "index": 0,
                    }
                ],
            }

            mock_post.reset_mock()


@pytest.fixture
def litellm_client() -> TestClient:
    model = {
        "provider": "litellm",
        "name": "meta.llama-3.3-70b-instruct",
        "config": {"litellm_provider": "oci", "litellm_auth_config": {"oci_user": "user"}},
    }
    config = GatewayConfig(**{
        "endpoints": [
            {"name": "chat", "endpoint_type": "llm/v1/chat", "model": model},
            {"name": "embeddings", "endpoint_type": "llm/v1/embeddings", "model": model},
        ]
    })
    return TestClient(create_app_from_config(config))


@pytest.mark.parametrize("key", ["oci_key_file", "oci_region"])
@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/chat/completions",
            {"model": "chat", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        ("/gateway/chat/invocations", {"messages": [{"role": "user", "content": "Hi"}]}),
        ("/v1/embeddings", {"model": "embeddings", "input": "Hi"}),
        ("/gateway/embeddings/invocations", {"input": "Hi"}),
    ],
)
def test_refused_request_field_returns_400(litellm_client: TestClient, path, body, key):
    with (
        mock.patch("litellm.acompletion") as mock_completion,
        mock.patch("litellm.aembedding") as mock_embedding,
    ):
        resp = litellm_client.post(path, json=body | {key: "caller-value"})

    assert resp.status_code == 400
    assert resp.json()["detail"].startswith(f"The request must not set '{key}'")
    mock_completion.assert_not_called()
    mock_embedding.assert_not_called()


@pytest.mark.parametrize("key", ["oci_key_file", "oci_region"])
@pytest.mark.parametrize(
    ("path", "body"),
    [("/v1/chat/completions", {"model": "chat"}), ("/gateway/chat/invocations", {})],
)
def test_refused_request_field_streams_error_event(litellm_client: TestClient, path, body, key):
    body = body | {
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
        key: "caller-value",
    }
    with mock.patch("litellm.acompletion") as mock_completion:
        resp = litellm_client.post(path, json=body)

    assert resp.status_code == 200
    error = json.loads(resp.text.removeprefix("data: "))["error"]
    assert error["type"] == "AIGatewayRequestRefusedException"
    assert error["message"].startswith(f"The request must not set '{key}'")
    mock_completion.assert_not_called()


def test_openai_completions_translates_gateway_exception(client: TestClient):
    with mock.patch(
        "mlflow.gateway.providers.openai.OpenAIProvider.completions",
        side_effect=AIGatewayException(status_code=422, detail="Unsupported"),
    ) as mock_completions:
        resp = client.post("/v1/completions", json={"model": "completions-gpt4", "prompt": "Hi"})

    assert resp.status_code == 422
    assert resp.json() == {"detail": "Unsupported"}
    mock_completions.assert_called_once()


def test_create_app_from_env_fails_if_MLFLOW_GATEWAY_CONFIG_is_not_set(monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_CONFIG", raising=False)
    with pytest.raises(MlflowException, match="'MLFLOW_GATEWAY_CONFIG' is not set"):
        create_app_from_env()
