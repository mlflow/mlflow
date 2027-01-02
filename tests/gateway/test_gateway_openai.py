from unittest import mock

import pytest
from fastapi.testclient import TestClient

from mlflow.gateway.app import create_app_from_config
from mlflow.gateway.config import EndpointType, GatewayConfig
from mlflow.gateway.exceptions import AIGatewayException


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/chat/completions", {"messages": [{"role": "user", "content": "test"}]}),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "test"}], "stream": True},
        ),
        ("/v1/completions", {"prompt": "test"}),
        ("/v1/completions", {"prompt": "test", "stream": True}),
        ("/v1/embeddings", {"input": ["test"]}),
    ],
)
def test_openai_unknown_model(path, payload):
    app = create_app_from_config(GatewayConfig(endpoints=[]))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(path, json={"model": "synthetic-unconfigured", **payload})

    assert response.status_code == 400
    assert response.json() == {
        "detail": {
            "error_code": "INVALID_PARAMETER_VALUE",
            "message": "Invalid endpoint / route name: 'synthetic-unconfigured'",
        }
    }


@pytest.mark.parametrize("status_code", [429, 503])
@pytest.mark.parametrize(
    ("path", "payload", "endpoint_type", "method"),
    [
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "test"}]},
            EndpointType.LLM_V1_CHAT,
            "chat",
        ),
        (
            "/v1/completions",
            {"prompt": "test"},
            EndpointType.LLM_V1_COMPLETIONS,
            "completions",
        ),
        (
            "/v1/embeddings",
            {"input": ["test"]},
            EndpointType.LLM_V1_EMBEDDINGS,
            "embeddings",
        ),
    ],
)
def test_openai_provider_error(path, payload, endpoint_type, method, status_code):
    app = create_app_from_config(GatewayConfig(endpoints=[]))
    provider = mock.Mock()
    provider_method = mock.AsyncMock(
        side_effect=AIGatewayException(status_code=status_code, detail="Synthetic provider error")
    )
    setattr(provider, method, provider_method)

    with (
        mock.patch.object(app, "_get_provider_by_name", return_value=(provider, endpoint_type)),
        TestClient(app, raise_server_exceptions=False) as client,
    ):
        response = client.post(path, json={"model": "synthetic-endpoint", **payload})

    provider_method.assert_awaited_once()
    assert response.status_code == status_code
    assert response.json() == {"detail": "Synthetic provider error"}
