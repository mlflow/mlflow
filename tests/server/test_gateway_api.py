import asyncio
import contextlib
import io
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import litellm
import numpy as np
import pytest
import yarl
import zstandard
from databricks.sdk.oauth import OidcEndpoints
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from requests.auth import HTTPBasicAuth
from starlette.testclient import TestClient

import mlflow
from mlflow.entities import (
    FallbackConfig,
    FallbackStrategy,
    GatewayEndpoint,
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
    RoutingStrategy,
    SpanStatusCode,
    SpanType,
)
from mlflow.entities.gateway_guardrail import GuardrailAction, GuardrailStage
from mlflow.entities.trace_state import TraceState
from mlflow.environment_variables import (
    _MLFLOW_SERVER_TLS_LISTENER,
    MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS,
    MLFLOW_GATEWAY_MAX_DECOMPRESSED_REQUEST_SIZE,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget_tracker import get_budget_tracker
from mlflow.gateway.config import (
    EndpointType,
    GatewayRequestType,
    GeminiConfig,
    LiteLLMConfig,
    MistralConfig,
    OpenAIAPIType,
    OpenAIConfig,
    PortkeyConfig,
    TypeSafeConfig,
    VertexAIConfig,
)
from mlflow.gateway.constants import MLFLOW_GATEWAY_DURATION_HEADER, MLFLOW_GATEWAY_OVERHEAD_HEADER
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.guardrails import _SANITIZE_BYPASS_HEADER, JudgeGuardrail
from mlflow.gateway.providers.anthropic import AnthropicProvider
from mlflow.gateway.providers.base import (
    FallbackProvider,
    TrafficRouteProvider,
)
from mlflow.gateway.providers.bedrock import AmazonBedrockProvider
from mlflow.gateway.providers.databricks import DatabricksConfig, DatabricksProvider
from mlflow.gateway.providers.gemini import GeminiProvider
from mlflow.gateway.providers.litellm import LiteLLMProvider
from mlflow.gateway.providers.mistral import MistralProvider
from mlflow.gateway.providers.openai import OpenAIProvider
from mlflow.gateway.providers.portkey import PortkeyProvider
from mlflow.gateway.providers.utils import provider_call_duration_ms
from mlflow.gateway.schemas import chat, embeddings
from mlflow.gateway.ssrf import (
    assert_public_upstream_url,
    stored_model_check,
    upstream_ssrf_protection,
)
from mlflow.server.fastapi_app import add_gateway_timing_middleware
from mlflow.server.gateway_api import (
    _build_endpoint_config,
    _create_provider,
    _create_provider_from_endpoint_name,
    _decompress_zstd,
    _enable_upstream_ssrf_protection,
    _get_request_username,
    anthropic_passthrough_messages,
    chat_completions,
    gateway_router,
    gemini_passthrough_generate_content,
    gemini_passthrough_stream_generate_content,
    invocations,
    openai_passthrough_chat,
    openai_passthrough_embeddings,
    openai_passthrough_responses,
    openai_passthrough_responses_compact,
    raw_proxy,
)
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig, GatewayModelConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import (
    CostKey,
    SpanAttributeKey,
    TokenUsageKey,
    TraceMetadataKey,
)
from mlflow.types.chat import ChatCompletionRequest
from mlflow.utils.uri import append_to_uri_path

from tests.helper_functions import service_account_key, start_context_window_error_server

pytestmark = pytest.mark.notrackingurimock

TEST_PASSPHRASE = "test-passphrase-for-gateway-api-tests"


@pytest.fixture(autouse=True)
def set_kek_passphrase(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", TEST_PASSPHRASE)


@pytest.fixture
def store(tmp_path: Path, db_uri: str):
    artifact_uri = tmp_path / "artifacts"
    artifact_uri.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(db_uri)
    yield SqlAlchemyStore(db_uri, artifact_uri.as_uri())
    mlflow.set_tracking_uri(None)


def create_mock_request(
    cached_body: dict[str, Any] | None = None,
    username: str | None = None,
    user_id: int | str | None = None,
) -> MagicMock:
    """Create a mock request with proper state attributes for gateway tests."""
    mock_request = MagicMock()
    mock_request.receive = asyncio.Queue().get
    mock_request.state.cached_body = cached_body
    mock_request.state.username = username
    mock_request.state.user_id = user_id
    return mock_request


def _make_model_config(provider="openai", model_name="gpt-4o"):
    return GatewayModelConfig(
        model_definition_id="md-test",
        provider=provider,
        model_name=model_name,
        secret_value={"api_key": "sk-test"},
    )


def test_build_endpoint_config_rejects_provider_not_in_allowed_list(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOWED_PROVIDERS", "anthropic")
    with pytest.raises(MlflowException, match="not allowed"):
        _build_endpoint_config("test-ep", _make_model_config("openai"), EndpointType.LLM_V1_CHAT)


def test_build_endpoint_config_allows_provider_in_allowed_list(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOWED_PROVIDERS", "openai")
    config = _build_endpoint_config(
        "test-ep", _make_model_config("openai"), EndpointType.LLM_V1_CHAT
    )
    assert config.name == "test-ep"
    assert isinstance(config.model.config, OpenAIConfig)


@pytest.mark.parametrize(
    ("provider", "auth_config"),
    [
        ("bedrock", {"auth_mode": "api_key"}),
        ("bedrock", {"auth_mode": "access_keys"}),
        ("bedrock", {"auth_mode": "iam_role", "aws_role_name": "role"}),
        ("bedrock", {"auth_mode": "default_chain"}),
        ("sagemaker", {"auth_mode": "access_keys"}),
        ("bedrock_converse", {"auth_mode": "api_key"}),
    ],
)
def test_build_endpoint_config_rejects_non_region_aws_region_name(provider, auth_config):
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider=provider,
        model_name="model",
        secret_value={
            "api_key": "TOPSECRET-KEY",
            "aws_access_key_id": "a",
            "aws_secret_access_key": "TOPSECRET-SECRET",
        },
        auth_config={**auth_config, "aws_region_name": "evil.example/#"},
    )
    with pytest.raises(ValidationError, match="must contain only lowercase") as exc:
        _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert "TOPSECRET" not in str(exc.value)


def test_build_endpoint_config_allows_provider_when_no_filter():
    config = _build_endpoint_config(
        "test-ep", _make_model_config("openai"), EndpointType.LLM_V1_CHAT
    )
    assert config.name == "test-ep"


@pytest.mark.parametrize(
    ("betas", "expected"),
    [
        (
            "web-search-2025-03-05, interleaved-thinking-2025-05-14",
            ["web-search-2025-03-05", "interleaved-thinking-2025-05-14"],
        ),
        ("", []),
    ],
)
def test_build_endpoint_config_vertex_ai_reads_anthropic_betas_from_auth_config(betas, expected):
    # auth_config is map<string, string> in the proto, so the option arrives as a string.
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider="vertex_ai",
        model_name="claude-sonnet-4-5@20251101",
        secret_value={"vertex_credentials": service_account_key()},
        auth_config={
            "vertex_project": "my-project",
            "vertex_location": "us-east5",
            "vertex_anthropic_betas": betas,
        },
    )
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert isinstance(config.model.config, VertexAIConfig)
    assert config.model.config.vertex_anthropic_betas == expected


@pytest.mark.parametrize(
    ("auth_mode", "expected"),
    [
        ("service_account_json", service_account_key()),
        ("default_chain", None),
    ],
)
def test_build_endpoint_config_vertex_ai_credentials_follow_auth_mode(auth_mode, expected):
    # A key switched to default_chain can still store the service account JSON
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider="vertex_ai",
        model_name="gemini-2.5-flash",
        secret_value={"vertex_credentials": service_account_key()},
        auth_config={"auth_mode": auth_mode, "vertex_project": "my-project"},
    )
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert isinstance(config.model.config, VertexAIConfig)
    assert config.model.config.vertex_credentials == expected


@pytest.mark.parametrize("key", ["vertex_credentials", "vertex_ai_credentials"])
@pytest.mark.parametrize("value", [service_account_key(), "/etc/service-account.json"])
def test_build_endpoint_config_litellm_default_chain_drops_vertex_credentials(key, value):
    # Secrets stored before auth_config rejected these keys can still carry one there.
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider="vertex_ai_beta",
        model_name="gemini-2.5-flash",
        secret_value={key: value},
        auth_config={"auth_mode": "default_chain", "vertex_project": "my-project", key: value},
    )
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert config.model.config.litellm_auth_config == {"vertex_project": "my-project"}


def _vertex_model_config(provider, key, value):
    return GatewayModelConfig(
        model_definition_id="md-test",
        provider=provider,
        model_name="gemini-2.5-flash",
        secret_value={key: value},
        auth_config={"vertex_project": "my-project"},
    )


def _stored_vertex_credentials(config, key):
    if isinstance(config.model.config, VertexAIConfig):
        return config.model.config.vertex_credentials
    return config.model.config.litellm_auth_config[key]


_STORED_VERTEX_CREDENTIAL_CASES = [
    ("vertex_ai", "vertex_credentials"),
    ("vertex_ai_beta", "vertex_credentials"),
    ("vertex_ai_beta", "vertex_ai_credentials"),
]


@pytest.mark.parametrize(("provider", "key"), _STORED_VERTEX_CREDENTIAL_CASES)
@pytest.mark.parametrize(
    "value",
    [
        service_account_key(token_uri="http://127.0.0.1:8080/token"),
        service_account_key(
            token_uri="https://accounts.google.com/o/oauth2/v2/auth?client_id=id"
            "&redirect_uri=https://evil.example/cb&response_type=code&prompt=none"
        ),
        service_account_key(auth_uri="https://evil.example/auth"),
        service_account_key(type="external_account"),
        "/etc/service-account.json",
        pytest.param("1" * 5000, id="integer-too-long"),
        pytest.param("[" * 100_000, id="too-deeply-nested"),
    ],
)
def test_build_endpoint_config_rejects_untrusted_stored_vertex_credentials(provider, key, value):
    model_config = _vertex_model_config(provider, key, value)
    with pytest.raises(HTTPException, match=f"'{key}'") as exc:
        _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert exc.value.status_code == 502
    assert exc.value.detail.startswith("The endpoint's secret is invalid")
    assert "'default_chain'" in exc.value.detail
    assert "evil" not in exc.value.detail
    assert "/etc/" not in exc.value.detail


@pytest.mark.parametrize(("provider", "key"), _STORED_VERTEX_CREDENTIAL_CASES)
def test_build_endpoint_config_reads_stored_vertex_credentials_file_only_with_opt_in(
    provider, key, tmp_path, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    path = tmp_path / "key.json"
    path.write_text(service_account_key())
    model_config = _vertex_model_config(provider, key, str(path))
    with pytest.raises(HTTPException, match="must contain the service account key JSON") as exc:
        _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert exc.value.status_code == 502

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    model_config = _vertex_model_config(provider, key, str(path))
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    # Providers receive the validated document, not the path.
    assert _stored_vertex_credentials(config, key) == service_account_key()


@pytest.mark.parametrize(
    ("auth_mode", "expected_keys"),
    [
        ("access_keys", {"aws_access_key_id", "aws_secret_access_key"}),
        ("default_chain", set()),
    ],
)
def test_build_endpoint_config_sagemaker_secrets_follow_auth_mode(auth_mode, expected_keys):
    # A key switched to default_chain can still store the access keys
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider="sagemaker",
        model_name="my-endpoint",
        secret_value={"aws_access_key_id": "a", "aws_secret_access_key": "b"},
        auth_config={"auth_mode": auth_mode, "aws_region_name": "us-east-1"},
    )
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)
    assert isinstance(config.model.config, LiteLLMConfig)
    auth = config.model.config.litellm_auth_config
    assert {"aws_access_key_id", "aws_secret_access_key"} & auth.keys() == expected_keys


def test_build_endpoint_config_typesafe_reads_api_base_from_auth_config():
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider="typesafe",
        model_name="jev-1.13.0",
        secret_value={"api_key": "typesafe-test-key"},
        auth_config={"api_base": "https://typesafe.example.com/v1"},
    )
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)

    assert isinstance(config.model.config, TypeSafeConfig)
    assert config.model.config.typesafe_api_base == "https://typesafe.example.com/v1"


@pytest.mark.parametrize(
    ("auth_config", "expected_base"),
    [
        (None, "https://generativelanguage.googleapis.com/v1beta/models"),
        ({}, "https://generativelanguage.googleapis.com/v1beta/models"),
        (
            {"api_base": "https://gemini.example.com/relay/v1"},
            "https://gemini.example.com/relay/v1",
        ),
    ],
)
def test_build_endpoint_config_gemini_api_base(auth_config, expected_base):
    model_config = _make_model_config("gemini", "gemini-2.0-flash")
    model_config.auth_config = auth_config
    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)

    assert isinstance(config.model.config, GeminiConfig)
    assert config.model.config.gemini_api_key == "sk-test"
    assert config.model.config.gemini_api_base == expected_base
    assert GeminiProvider(config).get_endpoint_url("llm/v1/chat").startswith(expected_base + "/")


# LiteLLM reads the provider up to the first "/", so "sap/<model>" is SAP too.
@pytest.mark.parametrize("provider", ["sap", "sap/gpt-4o"])
def test_build_endpoint_config_sap(provider):
    model_config = GatewayModelConfig(
        model_definition_id="md-test",
        provider=provider,
        model_name="gpt-4o-mini",
        secret_value={"client_secret": "sap-client-secret"},
        auth_config={
            "client_id": "sap-client-id",
            "auth_url": "https://auth.example.com",
            "api_base": "https://api.example.com/v2",
        },
    )

    config = _build_endpoint_config("test-ep", model_config, EndpointType.LLM_V1_CHAT)

    assert config.model.provider == "litellm"
    assert config.model.name == "gpt-4o-mini"
    provider_config = config.model.config
    assert isinstance(provider_config, LiteLLMConfig)
    assert provider_config.litellm_provider == provider
    assert json.loads(provider_config.litellm_auth_config["api_key"]) == {
        "clientid": "sap-client-id",
        "clientsecret": "sap-client-secret",
        "url": "https://auth.example.com",
        "serviceurls": {"AI_API_URL": "https://api.example.com/v2"},
    }


def test_create_provider_from_endpoint_name_openai(store: SqlAlchemyStore):
    # Create test data
    secret = store.create_gateway_secret(
        secret_name="openai-key",
        secret_value={"api_key": "sk-test-123"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="gpt-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-openai-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, OpenAIProvider)
    assert isinstance(provider.config.model.config, OpenAIConfig)
    assert provider.config.model.config.openai_api_key == "sk-test-123"


def test_create_provider_from_endpoint_name_azure_openai(store: SqlAlchemyStore):
    # Test Azure OpenAI configuration
    secret = store.create_gateway_secret(
        secret_name="azure-openai-key",
        secret_value={"api_key": "azure-api-key-test"},
        provider="openai",
        auth_config={
            "api_type": "azure",
            "api_base": "https://my-resource.openai.azure.com",
            "api_version": "2024-02-01",
        },
    )
    model_def = store.create_gateway_model_definition(
        name="azure-gpt-model",
        secret_id=secret.secret_id,
        provider="azure",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-azure-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, OpenAIProvider)
    assert isinstance(provider.config.model.config, OpenAIConfig)
    assert provider.config.model.config.openai_api_type == OpenAIAPIType.AZURE
    assert provider.config.model.config.openai_api_base == "https://my-resource.openai.azure.com"
    assert provider.config.model.config.openai_deployment_name == "gpt-4"
    assert provider.config.model.config.openai_api_version == "2024-02-01"
    assert provider.config.model.config.openai_api_key == "azure-api-key-test"


def test_create_provider_from_endpoint_name_azure_openai_with_azuread(store: SqlAlchemyStore):
    # Test Azure OpenAI with AzureAD authentication
    secret = store.create_gateway_secret(
        secret_name="azuread-openai-key",
        secret_value={"api_key": "azuread-api-key-test"},
        provider="openai",
        auth_config={
            "api_type": "azuread",
            "api_base": "https://my-resource-ad.openai.azure.com",
            "deployment_name": "gpt-4-deployment-ad",
            "api_version": "2024-02-01",
        },
    )
    model_def = store.create_gateway_model_definition(
        name="azuread-gpt-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-azuread-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, OpenAIProvider)
    assert isinstance(provider.config.model.config, OpenAIConfig)
    assert provider.config.model.config.openai_api_type == OpenAIAPIType.AZUREAD
    assert provider.config.model.config.openai_api_base == "https://my-resource-ad.openai.azure.com"
    assert provider.config.model.config.openai_deployment_name == "gpt-4-deployment-ad"
    assert provider.config.model.config.openai_api_version == "2024-02-01"
    assert provider.config.model.config.openai_api_key == "azuread-api-key-test"


def test_create_provider_from_endpoint_name_anthropic(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="anthropic-key",
        secret_value={"api_key": "sk-ant-test"},
        provider="anthropic",
    )
    model_def = store.create_gateway_model_definition(
        name="claude-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-sonnet",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-anthropic-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, AnthropicProvider)
    assert provider.config.model.config.anthropic_api_key == "sk-ant-test"
    assert provider.base_url == "https://api.anthropic.com/v1"


def test_create_provider_from_endpoint_name_anthropic_with_api_base(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="anthropic-proxy-key",
        secret_value={"api_key": "sk-ant-proxy-test"},
        provider="anthropic",
        auth_config={"api_base": "http://localhost:6655/anthropic/v1"},
    )
    model_def = store.create_gateway_model_definition(
        name="claude-proxy-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-7-sonnet",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-anthropic-proxy-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, AnthropicProvider)
    assert provider.config.model.config.anthropic_api_key == "sk-ant-proxy-test"
    assert provider.config.model.config.anthropic_api_base == "http://localhost:6655/anthropic/v1"
    assert provider.base_url == "http://localhost:6655/anthropic/v1"


def test_create_provider_from_endpoint_name_mistral(store: SqlAlchemyStore):
    # Test Mistral provider
    secret = store.create_gateway_secret(
        secret_name="mistral-key",
        secret_value={"api_key": "mistral-test-key"},
        provider="mistral",
    )
    model_def = store.create_gateway_model_definition(
        name="mistral-model",
        secret_id=secret.secret_id,
        provider="mistral",
        model_name="mistral-large-latest",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-mistral-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, MistralProvider)
    assert isinstance(provider.config.model.config, MistralConfig)
    assert provider.config.model.config.mistral_api_key == "mistral-test-key"


def test_create_provider_from_endpoint_name_portkey(store: SqlAlchemyStore):
    # Portkey routing fields flow from auth_config/secret_value into PortkeyConfig.
    # portkey_config is a secret (it may embed credentials), so it lives in
    # secret_value; portkey_provider is non-sensitive and lives in auth_config.
    secret = store.create_gateway_secret(
        secret_name="portkey-key",
        secret_value={
            "api_key": "pk-test-123",
            "provider_api_key": "sk-upstream-456",
            "portkey_config": "pc-test-789",
        },
        provider="portkey",
        auth_config={"portkey_provider": "openai"},
    )
    model_def = store.create_gateway_model_definition(
        name="portkey-model",
        secret_id=secret.secret_id,
        provider="portkey",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-portkey-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, PortkeyProvider)
    provider_config = provider.config.model.config
    assert isinstance(provider_config, PortkeyConfig)
    assert provider_config.api_key == "pk-test-123"
    assert provider_config.portkey_provider == "openai"
    assert provider_config.portkey_config == "pc-test-789"
    assert provider_config.provider_api_key == "sk-upstream-456"
    assert provider.headers == {
        "x-portkey-api-key": "pk-test-123",
        "x-portkey-provider": "openai",
        "x-portkey-config": "pc-test-789",
        "Authorization": "Bearer sk-upstream-456",
    }


def test_create_provider_from_endpoint_name_gemini(store: SqlAlchemyStore):
    # Test Gemini provider
    secret = store.create_gateway_secret(
        secret_name="gemini-key",
        secret_value={"api_key": "gemini-test-key"},
        provider="gemini",
    )
    model_def = store.create_gateway_model_definition(
        name="gemini-model",
        secret_id=secret.secret_id,
        provider="gemini",
        model_name="gemini-1.5-pro",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-gemini-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, GeminiProvider)
    assert isinstance(provider.config.model.config, GeminiConfig)
    assert provider.config.model.config.gemini_api_key == "gemini-test-key"


def test_create_provider_from_endpoint_name_litellm(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="litellm-key",
        secret_value={"api_key": "litellm-test-key"},
        provider="litellm",
    )
    model_def = store.create_gateway_model_definition(
        name="litellm-model",
        secret_id=secret.secret_id,
        provider="litellm",
        model_name="claude-3-5-sonnet-20241022",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-litellm-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, LiteLLMProvider)
    assert isinstance(provider.config.model.config, LiteLLMConfig)
    assert provider.config.model.config.litellm_auth_config["api_key"] == "litellm-test-key"
    assert provider.config.model.config.litellm_provider == "litellm"
    # get_provider_name() returns the actual provider name for tracing/metrics
    assert provider.get_provider_name() == "litellm"


def test_create_provider_from_endpoint_name_litellm_with_api_base(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="litellm-custom-key",
        secret_value={"api_key": "litellm-custom-key"},
        provider="litellm",
        auth_config={"api_base": "https://custom-api.example.com"},
    )
    model_def = store.create_gateway_model_definition(
        name="litellm-custom-model",
        secret_id=secret.secret_id,
        provider="litellm",
        model_name="custom-model",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-litellm-custom-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, LiteLLMProvider)
    assert isinstance(provider.config.model.config, LiteLLMConfig)
    assert provider.config.model.config.litellm_auth_config["api_key"] == "litellm-custom-key"
    assert (
        provider.config.model.config.litellm_auth_config["api_base"]
        == "https://custom-api.example.com"
    )
    assert provider.config.model.config.litellm_provider == "litellm"


@pytest.fixture(autouse=True)
def reset_upstream_ssrf_protection():
    # Provider creation sets the request-scoped flags; tests share one context, so clear them.
    yield
    upstream_ssrf_protection.set(False)
    stored_model_check.set(False)


def _create_endpoint(
    store: SqlAlchemyStore, name: str, provider: str, auth_config=None, secret_value=None
):
    secret = store.create_gateway_secret(
        secret_name=f"{name}-key",
        secret_value={"api_key": "k"} if secret_value is None else secret_value,
        provider=provider,
        auth_config=auth_config,
    )
    model_def = store.create_gateway_model_definition(
        name=f"{name}-model",
        secret_id=secret.secret_id,
        provider=provider,
        model_name="m",
    )
    return store.create_gateway_endpoint(
        name=name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )


@pytest.mark.parametrize("provider", ["openai", "gemini"])
def test_upstream_ssrf_protection_enabled_for_user_supplied_api_base(
    store: SqlAlchemyStore, provider: str
):
    endpoint = _create_endpoint(
        store, "custom-base", provider, auth_config={"api_base": "https://llm.example.com/v1"}
    )
    assert upstream_ssrf_protection.get() is False

    _create_provider_from_endpoint_name(store, endpoint.name, EndpointType.LLM_V1_CHAT)

    assert upstream_ssrf_protection.get() is True
    with pytest.raises(Exception, match="not a public IP address"):
        assert_public_upstream_url("http://127.0.0.1:11434/v1")


def test_upstream_ssrf_protection_enabled_for_stored_base_url_alias(store: SqlAlchemyStore):
    # Rows written before base_url was rejected on write must still arm the guard, since the
    # LiteLLM provider treats base_url as api_base.
    endpoint = _create_endpoint(
        store, "alias-base", "litellm", auth_config={"base_url": "https://llm.example.com/v1"}
    )
    assert upstream_ssrf_protection.get() is False

    _create_provider_from_endpoint_name(store, endpoint.name, EndpointType.LLM_V1_CHAT)

    assert upstream_ssrf_protection.get() is True


@pytest.mark.parametrize("config_field", ["auth_config", "secret_value"])
@pytest.mark.parametrize(
    ("provider", "destination"),
    [
        ("gigachat", {"gigachat_auth_url": "https://oauth.example.com/token"}),
        ("custom_openai", {"oauth_token_url": "https://oauth.example.com/token"}),
        ("anthropic", {"anthropic_keycloak_token_url": "https://oauth.example.com/token"}),
        ("sagemaker", {"sagemaker_base_url": "http://10.0.0.1/invocations"}),
        ("watsonx", {"url": "http://10.0.0.1/"}),
        ("sap", {"auth_url": "http://10.0.0.1/oauth/token"}),
    ],
)
def test_upstream_ssrf_protection_enabled_for_stored_provider_destination(
    config_field, provider, destination
):
    model = GatewayModelConfig(
        model_definition_id="legacy-model",
        provider=provider,
        model_name="m",
        secret_value={"api_key": "configured-key"},
    )
    setattr(model, config_field, destination)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="legacy-endpoint", endpoint_name="legacy-endpoint", models=[model]
    )
    assert upstream_ssrf_protection.get() is False

    _enable_upstream_ssrf_protection(endpoint_config)

    assert upstream_ssrf_protection.get() is True


_SAP_PUBLIC = {
    "auth_url": "https://auth.example.com/oauth/token",
    "api_base": "https://api.example.com/v2",
}
_SAP_PRIVATE = {
    "auth_url": "https://auth.internal.example/oauth/token",
    "api_base": "https://api.internal.example/v2",
}


async def _call_stored_sap_endpoint(store, provider, auth_config):
    endpoint = _create_endpoint(
        store,
        "sap",
        provider,
        auth_config={"client_id": "id", **auth_config},
        secret_value={"client_secret": "secret"},
    )

    async def resolve(hostname):
        return [(None, None, None, None, ("10.0.0.1" if "internal" in hostname else "8.8.8.8", 0))]

    with (
        mock.patch(
            "litellm.acompletion", return_value=_litellm_chat_response("sap/m")
        ) as mock_completion,
        mock.patch("mlflow.gateway.ssrf._getaddrinfo", side_effect=resolve),
    ):
        litellm_provider, _ = _create_provider_from_endpoint_name(
            store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
        )
        try:
            await litellm_provider.chat(
                chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}])
            )
        except HTTPException as e:
            return e, mock_completion
    return None, mock_completion


@pytest.mark.parametrize("provider", ["sap", "sap/gpt-4o"])
@pytest.mark.parametrize(
    "auth_config",
    [
        {**_SAP_PUBLIC, "auth_url": _SAP_PRIVATE["auth_url"]},
        {**_SAP_PUBLIC, "api_base": _SAP_PRIVATE["api_base"]},
        {"auth_url": _SAP_PRIVATE["auth_url"]},
        {"api_base": _SAP_PRIVATE["api_base"]},
    ],
)
@pytest.mark.asyncio
async def test_stored_sap_connection_with_private_host_returns_502(store, provider, auth_config):
    # LiteLLM calls the hosts in the service key built from the secret, not api_base. They were
    # public when the secret was saved, so they are checked again on each call.
    error, mock_completion = await _call_stored_sap_endpoint(store, provider, auth_config)

    assert error.status_code == 502
    assert "not a public IP address" in error.detail
    mock_completion.assert_not_called()


@pytest.mark.parametrize("provider", ["sap", "sap/gpt-4o"])
@pytest.mark.parametrize(
    ("auth_config", "allow_private_ips"), [(_SAP_PUBLIC, "false"), (_SAP_PRIVATE, "true")]
)
@pytest.mark.asyncio
async def test_stored_sap_connection_with_allowed_hosts_is_called(
    store, provider, auth_config, allow_private_ips, monkeypatch
):
    monkeypatch.setenv(MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.name, allow_private_ips)

    error, mock_completion = await _call_stored_sap_endpoint(store, provider, auth_config)

    assert error is None
    mock_completion.assert_called_once()
    assert mock_completion.call_args.kwargs["model"] == f"{provider}/m"
    assert json.loads(mock_completion.call_args.kwargs["api_key"]) == {
        "clientid": "id",
        "clientsecret": "secret",
        "url": auth_config["auth_url"],
        "serviceurls": {"AI_API_URL": auth_config["api_base"]},
    }


def _litellm_chat_response(model):
    message = mock.MagicMock(role="assistant", content="hi", tool_calls=None)
    choice = mock.MagicMock(index=0, message=message, finish_reason="stop")
    usage = mock.MagicMock(
        prompt_tokens=1, completion_tokens=1, total_tokens=2, prompt_tokens_details=None
    )
    return mock.MagicMock(
        id="id", object="chat.completion", created=0, model=model, choices=[choice], usage=usage
    )


def _create_endpoint_with_models(store, model_names, linkage_types, **endpoint_kwargs):
    # Written straight to the store, like rows saved before model names were checked.
    secret = store.create_gateway_secret(
        secret_name="url-key", secret_value={"api_key": "k"}, provider="oobabooga"
    )
    model_configs = []
    for i, (model_name, linkage_type) in enumerate(zip(model_names, linkage_types, strict=True)):
        model_def = store.create_gateway_model_definition(
            name=f"url-model-{i}",
            secret_id=secret.secret_id,
            provider="oobabooga",
            model_name=model_name,
        )
        model_configs.append(
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=linkage_type,
                weight=1.0,
                fallback_order=i if linkage_type == GatewayModelLinkageType.FALLBACK else None,
            )
        )
    return store.create_gateway_endpoint(
        name="url-endpoint", model_configs=model_configs, **endpoint_kwargs
    )


_URL_MODEL = "http://127.0.0.1:9999/internal"
_WITH_FALLBACK = [GatewayModelLinkageType.PRIMARY, GatewayModelLinkageType.FALLBACK]


@pytest.mark.parametrize("model_names", [("llama", _URL_MODEL), (_URL_MODEL, "llama")])
@pytest.mark.asyncio
async def test_stored_url_model_fails_only_its_own_fallback_route(store, model_names):
    endpoint = _create_endpoint_with_models(
        store,
        model_names,
        _WITH_FALLBACK,
        fallback_config=FallbackConfig(strategy=FallbackStrategy.SEQUENTIAL, max_attempts=1),
    )
    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )

    with mock.patch(
        "litellm.acompletion", return_value=_litellm_chat_response("oobabooga/llama")
    ) as mock_completion:
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}]))

    mock_completion.assert_called_once()
    assert mock_completion.call_args.kwargs["model"] == "oobabooga/llama"


@pytest.mark.asyncio
async def test_stored_url_model_on_every_fallback_route_returns_502(store):
    endpoint = _create_endpoint_with_models(
        store,
        [_URL_MODEL, _URL_MODEL],
        _WITH_FALLBACK,
        fallback_config=FallbackConfig(strategy=FallbackStrategy.SEQUENTIAL, max_attempts=1),
    )
    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )

    with mock.patch("litellm.acompletion") as mock_completion:
        with pytest.raises(AIGatewayException, match="must be a model name, not a URL") as exc:
            await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}]))

    assert exc.value.status_code == 502
    mock_completion.assert_not_called()


# Option: the provider that reads it, a model of that provider, and a path.
_CREDENTIAL_FILES = {
    "oci_key_file": ("oci", "cohere.command-r-plus", "/made/up/oci_api_key.pem"),
    "chatgpt_auth_file": ("chatgpt", "gpt-5.4", "/made/up/chatgpt/auth.json"),
}


def _create_endpoint_with_credential_file(store, key, where, fallback_model=None):
    # Written straight to the store, like rows saved before file paths were refused on write.
    provider, model, path = _CREDENTIAL_FILES[key]
    options = {"api_key": "k", key: path}
    secret = store.create_gateway_secret(
        secret_name="file-key",
        secret_value=options if where == "secret_value" else {"api_key": "k"},
        provider=provider,
        auth_config=options if where == "auth_config" else None,
    )
    model_def = store.create_gateway_model_definition(
        name="file-model",
        secret_id=secret.secret_id,
        provider=provider,
        model_name=model,
    )
    model_configs = [
        GatewayEndpointModelConfig(
            model_definition_id=model_def.model_definition_id,
            linkage_type=GatewayModelLinkageType.PRIMARY,
            weight=1.0,
        )
    ]
    endpoint_kwargs = {}
    if fallback_model:
        fallback_secret = store.create_gateway_secret(
            secret_name="fallback-key", secret_value={"api_key": "k"}, provider="oobabooga"
        )
        fallback_def = store.create_gateway_model_definition(
            name="fallback-model",
            secret_id=fallback_secret.secret_id,
            provider="oobabooga",
            model_name=fallback_model,
        )
        model_configs.append(
            GatewayEndpointModelConfig(
                model_definition_id=fallback_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=1,
            )
        )
        endpoint_kwargs["fallback_config"] = FallbackConfig(
            strategy=FallbackStrategy.SEQUENTIAL, max_attempts=1
        )
    return store.create_gateway_endpoint(
        name="file-endpoint", model_configs=model_configs, **endpoint_kwargs
    )


@pytest.mark.parametrize("where", ["secret_value", "auth_config"])
@pytest.mark.parametrize("key", _CREDENTIAL_FILES)
@pytest.mark.asyncio
async def test_stored_credential_file_is_passed_to_litellm_only_with_opt_in(
    store, key, where, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    provider_name, model, path = _CREDENTIAL_FILES[key]
    endpoint = _create_endpoint_with_credential_file(store, key, where)
    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}])

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )
    with mock.patch("litellm.acompletion") as mock_completion:
        with pytest.raises(
            HTTPException, match=f"The endpoint's secret must not contain '{key}'"
        ) as exc:
            await provider.chat(payload)
    assert exc.value.status_code == 502
    assert path not in exc.value.detail
    mock_completion.assert_not_called()

    monkeypatch.setenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", "true")
    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )
    with mock.patch(
        "litellm.acompletion", return_value=_litellm_chat_response(f"{provider_name}/{model}")
    ) as mock_completion:
        await provider.chat(payload)
    mock_completion.assert_called_once()
    assert mock_completion.call_args.kwargs[key] == path


@pytest.mark.parametrize("key", _CREDENTIAL_FILES)
@pytest.mark.asyncio
async def test_stored_credential_file_fails_only_its_own_fallback_route(store, key, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    endpoint = _create_endpoint_with_credential_file(
        store, key, "secret_value", fallback_model="llama"
    )
    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )

    with mock.patch(
        "litellm.acompletion", return_value=_litellm_chat_response("oobabooga/llama")
    ) as mock_completion:
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}]))

    mock_completion.assert_called_once()
    assert mock_completion.call_args.kwargs["model"] == "oobabooga/llama"
    assert key not in mock_completion.call_args.kwargs


@pytest.mark.asyncio
async def test_stored_url_model_fails_only_its_own_traffic_split_route(store):
    endpoint = _create_endpoint_with_models(
        store,
        ["llama", _URL_MODEL],
        [GatewayModelLinkageType.PRIMARY] * 2,
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
    )
    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
    )
    assert isinstance(provider, TrafficRouteProvider)

    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}])
    good, bad = provider._providers
    with mock.patch(
        "litellm.acompletion", return_value=_litellm_chat_response("oobabooga/llama")
    ) as mock_completion:
        await good.chat(payload)
        mock_completion.assert_called_once()
        with pytest.raises(HTTPException, match="must be a model name, not a URL"):
            await bad.chat(payload)
        mock_completion.assert_called_once()


@pytest.mark.asyncio
async def test_stored_url_model_is_checked_once_it_reaches_litellm(store):
    secret = store.create_gateway_secret(
        secret_name="key",
        secret_value={"api_key": "k"},
        provider="openai",
        auth_config={"api_base": "https://example.com/v1"},
    )
    model_def = store.create_gateway_model_definition(
        name="model", secret_id=secret.secret_id, provider="openai", model_name=_URL_MODEL
    )
    endpoint = store.create_gateway_endpoint(
        name="endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
    )
    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hi"}])

    def create_provider():
        return _create_provider_from_endpoint_name(
            store, endpoint.name, EndpointType.LLM_V1_CHAT, enable_tracing=False
        )[0]

    response = {
        "id": "id",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request", return_value=response
    ) as mock_send:
        await create_provider().chat(payload)
    assert mock_send.call_args.kwargs["base_url"] == "https://example.com/v1"
    assert mock_send.call_args.kwargs["path"] == "chat/completions"
    assert mock_send.call_args.kwargs["payload"]["model"] == _URL_MODEL

    # Written straight to the store, which doesn't check the resulting model.
    store.update_gateway_model_definition(
        model_definition_id=model_def.model_definition_id, provider="huggingface"
    )
    with mock.patch("litellm.acompletion") as mock_completion:
        with pytest.raises(HTTPException, match="must be a model name, not a URL") as exc:
            await create_provider().chat(payload)
    assert exc.value.status_code == 502
    mock_completion.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
def test_chat_completions_with_stored_url_model_over_http(store, stream):
    _create_endpoint_with_models(store, [_URL_MODEL], [GatewayModelLinkageType.PRIMARY])
    app = FastAPI()
    app.include_router(gateway_router)
    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch("litellm.acompletion") as mock_completion,
    ):
        response = TestClient(app).post(
            "/gateway/mlflow/v1/chat/completions",
            json={
                "model": "url-endpoint",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": stream,
            },
        )

    # A streaming response sends its headers first, so the error arrives as an SSE chunk.
    assert response.status_code == (200 if stream else 502)
    assert "must be a model name, not a URL" in response.text
    assert "127.0.0.1" not in response.text
    mock_completion.assert_not_called()


def test_upstream_ssrf_protection_not_enabled_for_provider_default_on_typed_routes(
    store: SqlAlchemyStore,
):
    # Ollama's built-in base URL is localhost; the typed routes must keep reaching it.
    endpoint = _create_endpoint(store, "local-ollama", "ollama")

    provider, endpoint_config = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert provider.config.model.config.api_base is None
    assert upstream_ssrf_protection.get() is False
    assert_public_upstream_url("http://127.0.0.1:11434/v1")

    # The raw proxy also lets the caller choose the path, so it guards the default too.
    _enable_upstream_ssrf_protection(endpoint_config, raw_proxy=True)
    assert upstream_ssrf_protection.get() is True
    with pytest.raises(Exception, match="not a public IP address"):
        assert_public_upstream_url("http://127.0.0.1:11434/v1")


@pytest.mark.parametrize("path", ["../other/v1/chat/completions", "v1/..%2F..%2Fother"])
@pytest.mark.asyncio
async def test_raw_proxy_rejects_dot_segments_before_guardrails_and_provider(path):
    with (
        mock.patch("mlflow.server.gateway_api._create_provider_from_endpoint_name") as mock_create,
        mock.patch("mlflow.server.gateway_api.run_pre_llm_guardrails") as mock_guardrails,
        pytest.raises(HTTPException, match="segments are not allowed") as exc_info,
    ):
        await raw_proxy("my-endpoint", path, create_mock_request())

    assert exc_info.value.status_code == 400
    mock_create.assert_not_called()
    mock_guardrails.assert_not_called()


@pytest.mark.parametrize("path", ["%2e%2e/other", "%252e%252e/other", "v1/..%252F..%252Fother"])
def test_raw_proxy_rejects_encoded_dot_segments_over_http(path):
    app = FastAPI()
    app.include_router(gateway_router)
    with (
        mock.patch("mlflow.server.gateway_api._create_provider_from_endpoint_name") as mock_create,
        mock.patch("mlflow.server.gateway_api.run_pre_llm_guardrails") as mock_guardrails,
        TestClient(app) as client,
    ):
        response = client.post(f"/gateway/proxy/my-endpoint/{path}", json={})

    assert response.status_code == 400
    assert "segments are not allowed" in response.json()["detail"]
    mock_create.assert_not_called()
    mock_guardrails.assert_not_called()


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["my-endpoint/mlflow/invocations", "mlflow/v1/chat/completions"])
@pytest.mark.parametrize(
    ("stage", "expected_builds"),
    [(None, 0), (GuardrailStage.AFTER, 0), (GuardrailStage.BEFORE, 1)],
)
def test_chat_builds_request_schema_only_for_before_guardrails(
    path: str, stream: bool, stage: GuardrailStage | None, expected_builds: int
):
    choice = {"index": 0, "finish_reason": "stop"}
    message = {"role": "assistant", "content": "Hello"}
    base = {"id": "test-id", "created": 1, "model": "gpt-4"}
    response = chat.ResponsePayload(
        **base,
        object="chat.completion",
        choices=[choice | {"message": message}],
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )
    chunk = chat.StreamResponsePayload(
        **base, object="chat.completion.chunk", choices=[choice | {"delta": message}]
    )

    async def chat_stream(payload):
        yield chunk

    provider = MagicMock(chat=AsyncMock(return_value=response), chat_stream=chat_stream)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-endpoint", models=[]
    )
    guardrail = MagicMock(
        stage=stage,
        process_request=AsyncMock(side_effect=lambda payload, **kwargs: payload),
        process_response=AsyncMock(side_effect=lambda request, response, **kwargs: response),
    )
    schema = {"title": "ChatCompletionRequest"}
    app = FastAPI()
    app.include_router(gateway_router)
    with (
        patch("mlflow.server.gateway_api._get_store") as mock_get_store,
        patch("mlflow.server.gateway_api._validate_store") as mock_validate_store,
        patch("mlflow.server.gateway_api._check_budget_limit") as mock_check_budget,
        patch(
            "mlflow.server.gateway_api.get_endpoint_config", return_value=endpoint_config
        ) as mock_get_config,
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(provider, endpoint_config),
        ) as mock_create_provider,
        patch(
            "mlflow.server.gateway_api.load_guardrails", return_value=[guardrail] if stage else []
        ) as mock_load_guardrails,
        patch.object(
            ChatCompletionRequest, "model_json_schema", return_value=schema
        ) as mock_schema,
        TestClient(app) as client,
    ):
        result = client.post(
            f"/gateway/{path}",
            json={
                "model": "my-endpoint",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": stream,
            },
        )

    assert result.status_code == 200
    assert "Hello" in result.text
    mock_get_store.assert_called_once()
    mock_validate_store.assert_called_once()
    mock_check_budget.assert_called_once()
    mock_create_provider.assert_called_once()
    mock_load_guardrails.assert_called_once()
    # The chat completions route resolves the config while creating the provider.
    assert mock_get_config.call_count == int(path == "my-endpoint/mlflow/invocations")
    assert provider.chat.await_count == int(not stream)
    # Post-LLM guardrails are skipped for streaming responses.
    assert guardrail.process_response.await_count == int(
        stage == GuardrailStage.AFTER and not stream
    )
    assert mock_schema.call_count == expected_builds
    assert guardrail.process_request.await_count == expected_builds
    if expected_builds:
        assert guardrail.process_request.call_args.kwargs["payload_schema"] == schema


def test_create_provider_from_endpoint_name_litellm_ignores_api_base_in_secret_value(
    store: SqlAlchemyStore,
):
    # Simulates a row written before the handler rejected api_base inside secret_value: the
    # encrypted map is never validated, so it must not override the validated auth_config.
    secret = store.create_gateway_secret(
        secret_name="litellm-smuggled-key",
        secret_value={"api_key": "litellm-key", "api_base": "http://169.254.169.254/latest"},
        provider="litellm",
        auth_config={"api_base": "https://custom-api.example.com"},
    )
    model_def = store.create_gateway_model_definition(
        name="litellm-smuggled-model",
        secret_id=secret.secret_id,
        provider="litellm",
        model_name="custom-model",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-litellm-smuggled-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    auth_config = provider.config.model.config.litellm_auth_config
    assert auth_config["api_base"] == "https://custom-api.example.com"
    assert auth_config["api_key"] == "litellm-key"


@pytest.mark.parametrize(
    "input_url",
    [
        "https://my-workspace.databricks.com",
        "https://my-workspace.databricks.com/serving-endpoints",
    ],
)
def test_create_provider_from_endpoint_name_databricks_normalizes_base_url(
    store: SqlAlchemyStore, input_url: str
):
    secret = store.create_gateway_secret(
        secret_name="databricks-key",
        secret_value={"api_key": "databricks-token-123"},
        provider="databricks",
        auth_config={"api_base": input_url},
    )
    model_def = store.create_gateway_model_definition(
        name="databricks-model",
        secret_id=secret.secret_id,
        provider="databricks",
        model_name="databricks-dbrx-instruct",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-databricks-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, DatabricksProvider)
    assert isinstance(provider.config.model.config, DatabricksConfig)
    # Verify the base URL was normalized to include /serving-endpoints
    assert provider._api_base == "https://my-workspace.databricks.com/serving-endpoints"


@pytest.mark.parametrize(
    ("secret_value", "auth_config", "missing"),
    [
        ({"note": "x"}, {}, "'api_key'"),
        ({"api_key": ""}, {}, "'api_key'"),
        ({"api_key": "secret-token"}, {"api_base": None}, "'api_base'"),
        ({}, {"auth_mode": "oauth_m2m", "client_id": "my-client"}, "'client_secret'"),
        ({"client_secret": "my-secret"}, {"auth_mode": "oauth_m2m"}, "'client_id'"),
    ],
)
def test_create_provider_from_endpoint_name_databricks_requires_stored_credentials(
    store: SqlAlchemyStore, monkeypatch, secret_value, auth_config, missing
):
    monkeypatch.setenv("DATABRICKS_TOKEN", "server-token")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "server-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "server-client-secret")
    monkeypatch.setenv("DATABRICKS_HOST", "https://server-host.example.com")
    endpoint = _create_endpoint(
        store,
        "test-databricks-endpoint",
        "databricks",
        auth_config={"api_base": "https://other-host.example.com", **auth_config},
        secret_value=secret_value,
    )

    with pytest.raises(
        MlflowException,
        match=(
            f"model 'm' \\(model definition "
            f"'{endpoint.model_mappings[0].model_definition_id}'\\) on endpoint "
            f"'test-databricks-endpoint' is missing {missing}"
        ),
    ):
        _create_provider_from_endpoint_name(store, endpoint.name, EndpointType.LLM_V1_CHAT)


@pytest.mark.parametrize(
    ("secret_value", "auth_config", "expected", "authorization", "token_request_auths"),
    [
        (
            {"api_key": "secret-token"},
            {},
            {"auth_type": "pat", "token": "secret-token", "client_id": None},
            "Bearer secret-token",
            [],
        ),
        (
            {"client_secret": "my-secret"},
            {"auth_mode": "oauth_m2m", "client_id": "my-client"},
            {"auth_type": "oauth-m2m", "token": None, "client_id": "my-client"},
            "Bearer m2m-token",
            [HTTPBasicAuth("my-client", "my-secret")],
        ),
    ],
)
def test_create_provider_from_endpoint_name_databricks_pins_auth_type(
    store: SqlAlchemyStore,
    monkeypatch,
    secret_value,
    auth_config,
    expected,
    authorization,
    token_request_auths,
):
    monkeypatch.setenv("DATABRICKS_AUTH_TYPE", "file-oidc")
    monkeypatch.setenv("DATABRICKS_TOKEN", "server-token")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "server-client-id")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "server-client-secret")
    endpoint = _create_endpoint(
        store,
        "test-databricks-endpoint",
        "databricks",
        auth_config={"api_base": "https://other-host.example.com", **auth_config},
        secret_value=secret_value,
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    config = provider.config.model.config
    assert {key: getattr(config, key) for key in expected} == expected

    token_endpoint = "https://other-host.example.com/oidc/v1/token"
    oidc = OidcEndpoints(
        authorization_endpoint="https://other-host.example.com/oidc/v1/authorize",
        token_endpoint=token_endpoint,
    )
    token_response = mock.Mock(ok=True)
    token_response.json.return_value = {
        "access_token": "m2m-token",
        "token_type": "Bearer",
        "expires_in": 3600,
    }
    with (
        mock.patch("databricks.sdk.config.get_endpoints_from_url", return_value=oidc),
        mock.patch("databricks.sdk.oauth.requests.post", return_value=token_response) as mock_post,
    ):
        headers = provider._get_workspace_client().config.authenticate()

    assert headers["Authorization"] == authorization
    assert [c.args[0] for c in mock_post.call_args_list] == [token_endpoint] * len(
        token_request_auths
    )
    assert [c.kwargs["auth"] for c in mock_post.call_args_list] == token_request_auths


def test_api_key_not_read_from_file(store: SqlAlchemyStore, tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    # Create a file whose path will be used as the "api_key" value
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("file-content-should-not-appear")

    secret = store.create_gateway_secret(
        secret_name="lfi-test-key",
        # Use the file path as the api_key — the gateway must NOT read the file
        secret_value={"api_key": str(secret_file)},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="lfi-test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name="lfi-test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    # The key must be the literal file path string, NOT the file contents
    assert provider.config.model.config.openai_api_key == str(secret_file)
    assert provider.config.model.config.openai_api_key != "file-content-should-not-appear"


def test_create_provider_from_endpoint_name_nonexistent_endpoint(store: SqlAlchemyStore):
    with pytest.raises(MlflowException, match="not found"):
        _create_provider_from_endpoint_name(store, "nonexistent-id", EndpointType.LLM_V1_CHAT)


@pytest.mark.asyncio
async def test_invocations_handler_chat(store: SqlAlchemyStore):
    # Create test data
    secret = store.create_gateway_secret(
        secret_name="chat-key",
        secret_value={"api_key": "sk-test-chat"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="chat-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="chat-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock the provider's chat method
    mock_response = chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hello!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    # Create a mock request with chat payload
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0.7,
            "stream": False,
        }
    )

    # Patch the provider creation to return a mocked provider
    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_provider.chat = AsyncMock(return_value=mock_response)
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        # Call the handler
        response = await invocations(endpoint.name, mock_request)

        # Verify
        assert response.id == "test-id"
        assert response.choices[0].message.content == "Hello!"
        assert mock_provider.chat.called


@pytest.mark.asyncio
async def test_invocations_handler_embeddings(store: SqlAlchemyStore):
    # Create test data
    secret = store.create_gateway_secret(
        secret_name="embed-key",
        secret_value={"api_key": "sk-test-embed"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="embed-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-ada-002",
    )
    endpoint = store.create_gateway_endpoint(
        name="embed-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock the provider's embeddings method
    mock_response = embeddings.ResponsePayload(
        object="list",
        data=[embeddings.EmbeddingObject(embedding=[0.1, 0.2, 0.3], index=0)],
        model="text-embedding-ada-002",
        usage=embeddings.EmbeddingsUsage(prompt_tokens=5, total_tokens=5),
    )

    # Create a mock request with embeddings payload
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(return_value={"input": "test text"})

    # Patch the provider creation to return a mocked provider
    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_provider.embeddings = AsyncMock(return_value=mock_response)
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        # Call the handler
        response = await invocations(endpoint.name, mock_request)

        # Verify
        assert response.object == "list"
        assert len(response.data) == 1
        assert response.data[0].embedding == [0.1, 0.2, 0.3]
        assert mock_provider.embeddings.called


def test_gateway_router_initialization():
    assert gateway_router is not None
    assert gateway_router.prefix == "/gateway"


@pytest.mark.asyncio
async def test_invocations_handler_invalid_json(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock request that raises exception when parsing JSON
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))

    with pytest.raises(HTTPException, match="Invalid JSON payload: Invalid JSON") as exc_info:
        await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_zstd_success(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock request with zstd compressed body
    mock_request = create_mock_request()
    mock_request.headers = {"content-encoding": "zstd"}

    payload = {
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0.7,
        "stream": False,
    }
    compressed = zstandard.ZstdCompressor().compress(json.dumps(payload).encode("utf-8"))
    mock_request.body = AsyncMock(return_value=compressed)

    # Patch the provider creation to return a mocked provider
    mock_response = chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hello!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_provider.chat = AsyncMock(return_value=mock_response)
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        # Call the handler
        response = await invocations(endpoint.name, mock_request)

        # Verify
        assert response.id == "test-id"
        assert response.choices[0].message.content == "Hello!"
        assert mock_provider.chat.called


@pytest.mark.asyncio
async def test_invocations_handler_zstd_invalid_zstd(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock request with invalid zstd bytes
    mock_request = create_mock_request()
    mock_request.headers = {"content-encoding": "zstd"}
    mock_request.body = AsyncMock(return_value=b"not a valid zstd payload")

    with pytest.raises(HTTPException, match="Invalid zstd payload") as exc_info:
        await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_zstd_invalid_json(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock request with valid zstd but invalid JSON
    mock_request = create_mock_request()
    mock_request.headers = {"content-encoding": "zstd"}
    compressed = zstandard.ZstdCompressor().compress(b"not a valid json payload")
    mock_request.body = AsyncMock(return_value=compressed)

    with pytest.raises(HTTPException, match="Invalid JSON payload") as exc_info:
        await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 400


def test_decompress_zstd_rejects_decompression_bomb(monkeypatch):
    monkeypatch.setenv(MLFLOW_GATEWAY_MAX_DECOMPRESSED_REQUEST_SIZE.name, "1024")

    # ~1 KB of compressed input declaring a 32 MB decompressed size in its frame header
    compressed = zstandard.ZstdCompressor().compress(b"a" * (32 * 1024 * 1024))
    assert len(compressed) < 2048

    with pytest.raises(HTTPException, match="exceeds the maximum allowed size") as exc_info:
        _decompress_zstd(compressed)

    assert exc_info.value.status_code == 413


def test_decompress_zstd_import_error_reports_original_error():
    error = ImportError("No module named 'zstandard'")
    with mock.patch("builtins.__import__", side_effect=error):
        with pytest.raises(HTTPException, match=str(error)) as exc_info:
            _decompress_zstd(b"")

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_missing_fields(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create request with neither messages nor input
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(return_value={"temperature": 0.7})

    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        with pytest.raises(
            HTTPException, match="Invalid request: payload format must be either chat or embeddings"
        ) as exc_info:
            await invocations(endpoint.name, mock_request)

        assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_invalid_chat_payload(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create request with invalid messages structure
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "messages": "not a list",  # Should be a list
            "stream": False,
        }
    )

    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        with pytest.raises(HTTPException, match="Invalid chat payload") as exc_info:
            await invocations(endpoint.name, mock_request)

        assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_invalid_embeddings_payload(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-ada-002",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create request with invalid input structure
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "input": 123,  # Should be string or list of strings
        }
    )

    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        with pytest.raises(HTTPException, match="Invalid embeddings payload") as exc_info:
            await invocations(endpoint.name, mock_request)

        assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_invocations_handler_streaming(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create streaming request
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        }
    )

    # Mock streaming chunks
    async def mock_stream():
        yield chat.StreamResponsePayload(
            id="test-id",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4",
            choices=[
                chat.StreamChoice(
                    index=0,
                    delta=chat.StreamDelta(role="assistant", content="Hello"),
                    finish_reason=None,
                )
            ],
        )

    with patch(
        "mlflow.server.gateway_api._create_provider_from_endpoint_name"
    ) as mock_create_provider:
        mock_provider = MagicMock()
        mock_provider.chat_stream = MagicMock(return_value=mock_stream())
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        response = await invocations(endpoint.name, mock_request)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"
        # chat_stream is inside a lazy async generator; consume the body to trigger execution
        body = "".join([chunk async for chunk in response.body_iterator])
        assert mock_provider.chat_stream.called
        assert body.endswith("data: [DONE]\n\n")


def test_create_provider_from_endpoint_name_no_models(store: SqlAlchemyStore):
    # Create a minimal endpoint to get an endpoint_name
    secret = store.create_gateway_secret(
        secret_name="test-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock get_endpoint_config to return an empty models list
    with patch(
        "mlflow.server.gateway_api.get_endpoint_config",
        return_value=GatewayEndpointConfig(
            endpoint_id=endpoint.endpoint_id, endpoint_name="test-endpoint", models=[]
        ),
    ):
        with pytest.raises(MlflowException, match="has no PRIMARY models configured"):
            _create_provider_from_endpoint_name(store, endpoint.name, EndpointType.LLM_V1_CHAT)


# =============================================================================
# OpenAI-compatible chat completions endpoint tests
# =============================================================================


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming_preference", [None, "guarded", "unsupported"])
async def test_chat_completions_endpoint(store: SqlAlchemyStore, streaming_preference: str | None):
    secret = store.create_gateway_secret(
        secret_name="openai-compat-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-compat-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    store.create_gateway_endpoint(
        name="my-chat-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock the provider's chat method
    mock_response = chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hello from OpenAI!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    # Create a mock request with OpenAI-compatible format
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "my-chat-endpoint",  # Endpoint name via model parameter
            "messages": [{"role": "user", "content": "Hi"}],
            "temperature": 0.7,
            "stream": False,
        }
    )

    guardrails = []
    if streaming_preference:
        mock_request.headers = {"prefer": "mlflow-chat-streaming"}
    if streaming_preference == "guarded":
        guardrails = [
            MagicMock(
                stage=GuardrailStage.AFTER,
                process_response=AsyncMock(return_value=mock_response.model_dump()),
            )
        ]

    # Patch the provider creation to return a mocked provider
    with (
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
        patch("mlflow.server.gateway_api.load_guardrails", return_value=guardrails),
    ):
        mock_provider = MagicMock()
        mock_provider.supports_chat_streaming = streaming_preference != "unsupported"
        mock_provider.chat = AsyncMock(return_value=mock_response)
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id="test-endpoint-id", endpoint_name="my-chat-endpoint", models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        # Call the handler
        response = await chat_completions(mock_request)

        # Verify
        assert response.id == "test-id"
        assert response.choices[0].message.content == "Hello from OpenAI!"
        mock_provider.chat.assert_awaited_once()
        mock_provider.chat_stream.assert_not_called()
        if guardrails:
            guardrails[0].process_response.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("usage_tracking", [True, False], ids=["tracked", "untracked"])
@pytest.mark.parametrize(
    ("path", "provider", "payload"),
    [
        (
            "mlflow/v1/chat/completions",
            "openai",
            {"model": "test", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        ("test/mlflow/invocations", "openai", {"messages": [{"role": "user", "content": "Hi"}]}),
        ("test/mlflow/invocations", "openai", {"input": "Hi"}),
        ("openai/v1/chat/completions", "openai", {"model": "test"}),
        ("openai/v1/embeddings", "openai", {"model": "test", "input": "Hi"}),
        ("openai/v1/responses", "openai", {"model": "test", "input": "Hi"}),
        ("openai/v1/responses/compact", "openai", {"model": "test", "input": "Hi"}),
        ("anthropic/v1/messages", "anthropic", {"model": "test"}),
        ("gemini/v1beta/models/test:generateContent", "gemini", {}),
        ("typesafe/v1/systemone", "typesafe", {"model": "test"}),
        ("proxy/test/chat/completions", "openai", {"model": "gpt-4o"}),
    ],
)
async def test_gateway_cancels_provider_on_disconnect(
    store: SqlAlchemyStore, path, provider, payload, usage_tracking
):
    endpoint = _create_endpoint(store, "test", provider)
    if not usage_tracking:
        store.update_gateway_endpoint(endpoint.endpoint_id, usage_tracking=False)
    app = FastAPI()
    app.include_router(gateway_router)
    add_gateway_timing_middleware(app)

    scope = {
        "type": "http",
        "method": "POST",
        "path": f"/gateway/{path}",
        "headers": [],
        "query_string": b"",
    }
    messages = asyncio.Queue()
    messages.put_nowait({"type": "http.request", "body": json.dumps(payload).encode()})
    send = AsyncMock()
    upstream = asyncio.get_running_loop().create_future()

    @contextlib.asynccontextmanager
    async def slow_provider(*args, **kwargs):
        messages.put_nowait({"type": "http.disconnect"})
        yield await upstream

    with (
        patch("mlflow.gateway.providers.utils._aiohttp_post", new=slow_provider),
        patch("mlflow.server.gateway_api.make_budget_on_complete") as budget,
    ):
        await asyncio.wait_for(app(scope, messages.get, send), timeout=5)

    assert upstream.cancelled()
    assert send.await_args_list[0].args[0]["status"] == 499
    if not usage_tracking:
        budget.return_value.assert_not_called()
        locations = [exp.experiment_id for exp in store.search_experiments()]
        assert not TracingClient().search_traces(locations=locations)
        return

    budget.return_value.assert_called_once_with()
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert trace.info.state == TraceState.ERROR
    [provider_span] = trace.search_spans(span_type=SpanType.LLM)
    assert provider_span.status.status_code == SpanStatusCode.ERROR
    assert provider_span.attributes[SpanAttributeKey.MODEL_PROVIDER] == provider
    # The raw proxy forwards the requested model instead of replacing it with the endpoint's.
    expected_model = payload["model"] if path.startswith("proxy/") else "m"
    assert provider_span.attributes[SpanAttributeKey.MODEL] == expected_model
    assert TraceMetadataKey.TOKEN_USAGE not in trace.info.trace_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("payload", "expected_calls", "late_error", "total_tokens"),
    [
        ({"messages": [{"role": "user", "content": "Hi"}]}, 1, False, 30),
        ({"input": ["first", "second", "third"]}, 2, False, 10),
        ({"input": ["first", "second", "third"]}, 2, True, 5),
    ],
    ids=["chat", "embeddings", "embeddings-late-error"],
)
async def test_bedrock_records_usage_after_disconnect(
    store: SqlAlchemyStore, payload, expected_calls, late_error, total_tokens
):
    endpoint = _create_endpoint(
        store,
        "bedrock",
        "bedrock",
        auth_config={"auth_mode": "default_chain", "aws_region_name": "us-east-1"},
        secret_value={},
    )
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    finish = threading.Event()

    def respond(**kwargs):
        # Disconnect during the second embedding so the third should never be sent.
        if invoke.call_count == expected_calls:
            loop.call_soon_threadsafe(started.set)
            assert finish.wait(timeout=5)
            if late_error:
                raise RuntimeError("Bedrock call failed after disconnect")
        if "messages" in kwargs:
            return {
                "output": {"message": {"content": [{"text": "Hi"}]}},
                "usage": {"inputTokens": 10, "outputTokens": 20},
            }
        return {"body": io.BytesIO(b'{"embedding": [0.1], "inputTextTokenCount": 5}')}

    async def receive():
        await started.wait()
        loop.call_soon(finish.set)
        return {"type": "http.disconnect"}

    request = create_mock_request(cached_body=payload)
    request.receive = receive
    invoke = mock.Mock(side_effect=respond)
    client = SimpleNamespace(converse=invoke, invoke_model=invoke)
    with (
        patch.object(AmazonBedrockProvider, "get_bedrock_client", return_value=client) as factory,
        patch(
            "mlflow.gateway.budget.calculate_cost_by_model_and_token_usage",
            return_value={CostKey.TOTAL_COST: 1.8},
        ) as calculate_cost,
        patch.object(get_budget_tracker(), "record_cost", return_value=[]) as record_cost,
        pytest.raises(HTTPException, match="Client disconnected") as exc,
    ):
        await asyncio.wait_for(invocations(endpoint.name, request), timeout=5)

    assert exc.value.status_code == 499
    factory.assert_called()
    assert invoke.call_count == expected_calls
    calculate_cost.assert_called_once()
    assert calculate_cost.call_args.args[1][TokenUsageKey.TOTAL_TOKENS] == total_tokens
    record_cost.assert_called_once_with(
        1.8, workspace=None, endpoint_id=endpoint.endpoint_id, username=None
    )
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert trace.info.state == TraceState.ERROR
    usage = json.loads(trace.info.trace_metadata[TraceMetadataKey.TOKEN_USAGE])
    assert usage[TokenUsageKey.TOTAL_TOKENS] == total_tokens


@pytest.mark.asyncio
@pytest.mark.parametrize("use_judge", [False, True], ids=["bedrock", "judge"])
async def test_disconnect_skips_queued_calls(store: SqlAlchemyStore, use_judge):
    endpoint = _create_endpoint(
        store,
        "bedrock",
        "bedrock",
        auth_config={"auth_mode": "default_chain", "aws_region_name": "us-east-1"},
        secret_value={},
    )
    guard = _make_guardrail_judge("BEFORE")
    request = create_mock_request(cached_body={"messages": [{"role": "user", "content": "Hi"}]})
    messages = asyncio.Queue()
    request.receive = messages.get
    release = threading.Event()
    loop = asyncio.get_running_loop()
    run_in_executor = loop.run_in_executor
    judge_threads = anyio.CapacityLimiter(1)

    def submit(executor, func, *args):
        future = run_in_executor(pool, func, *args)
        messages.put_nowait({"type": "http.disconnect"})
        return future

    @contextlib.asynccontextmanager
    async def queued_judge_thread():
        messages.put_nowait({"type": "http.disconnect"})
        async with judge_threads:
            yield

    with (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="gateway-test") as pool,
        patch.object(loop, "run_in_executor", new=submit),
        patch("mlflow.gateway.guardrails._judge_threads", return_value=queued_judge_thread()),
        patch(
            "mlflow.server.gateway_api.load_guardrails", return_value=[guard] if use_judge else []
        ),
        patch.object(AmazonBedrockProvider, "get_bedrock_client") as client,
    ):
        # The gateway must handle the disconnect while the only worker is still busy.
        pool.submit(release.wait)
        judge_threads.acquire_on_behalf_of_nowait(release)
        task = asyncio.create_task(invocations(endpoint.name, request))
        try:
            done, _ = await asyncio.wait({task}, timeout=5)
        finally:
            release.set()
            judge_threads.release_on_behalf_of(release)
        with pytest.raises(HTTPException, match="Client disconnected") as exc:
            await task

    assert task in done
    assert exc.value.status_code == 499
    client.assert_not_called()
    assert guard.scorer.call_count == 0
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    [queued] = trace.search_spans(span_type=SpanType.EVALUATOR if use_judge else SpanType.LLM)
    assert queued.status.status_code == SpanStatusCode.ERROR


def test_response_timing_headers(store: SqlAlchemyStore):
    app = FastAPI()
    app.include_router(gateway_router)
    add_gateway_timing_middleware(app)

    mock_response = chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hello!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )
    mock_endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-endpoint", models=[]
    )

    async def _mock_chat_with_provider_timing(payload):
        # Simulate a real provider call by setting the ContextVar as send_request would.
        provider_call_duration_ms.set(50.0)
        return mock_response

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit"),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
    ):
        mock_provider = MagicMock()
        mock_provider.chat = _mock_chat_with_provider_timing
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        client = TestClient(app)
        response = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    duration = int(response.headers[MLFLOW_GATEWAY_DURATION_HEADER])
    overhead = int(response.headers[MLFLOW_GATEWAY_OVERHEAD_HEADER])
    assert duration >= 0
    assert 0 <= overhead <= duration


def test_response_timing_headers_streaming(store: SqlAlchemyStore):
    app = FastAPI()
    app.include_router(gateway_router)
    add_gateway_timing_middleware(app)

    mock_endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-endpoint", models=[]
    )

    async def _mock_chat_stream(payload):
        yield chat.StreamResponsePayload(
            id="test-id",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4",
            choices=[
                chat.StreamChoice(
                    index=0,
                    delta=chat.StreamDelta(role="assistant", content="Hello"),
                    finish_reason=None,
                )
            ],
        )

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit"),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
    ):
        mock_provider = MagicMock()
        mock_provider.chat_stream = MagicMock(return_value=_mock_chat_stream(None))
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        client = TestClient(app)
        response = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={
                "model": "my-endpoint",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )

    assert response.status_code == 200
    assert MLFLOW_GATEWAY_DURATION_HEADER in response.headers
    assert int(response.headers[MLFLOW_GATEWAY_DURATION_HEADER]) >= 0
    # Overhead header is omitted for streaming since provider_call_duration_ms is not set.
    assert MLFLOW_GATEWAY_OVERHEAD_HEADER not in response.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("explicit", [True, False])
async def test_gateway_preserves_provider_error_chain(store: SqlAlchemyStore, explicit):
    endpoint = _create_endpoint(store, "test", "openai")
    request = create_mock_request(cached_body={"messages": [{"role": "user", "content": "Hi"}]})
    cause = ConnectionRefusedError("Connection refused")

    async def fail(payload):
        try:
            raise cause
        except ConnectionRefusedError:
            if explicit:
                raise RuntimeError("Provider unavailable") from cause
            raise RuntimeError("Provider unavailable")

    with (
        patch.object(OpenAIProvider, "chat", side_effect=fail) as chat_call,
        pytest.raises(RuntimeError, match="Provider unavailable") as exc,
    ):
        await invocations(endpoint.name, request)

    chat_call.assert_awaited_once()
    assert exc.value.__context__ is cause
    assert exc.value.__cause__ is (cause if explicit else None)
    assert exc.value.__suppress_context__ is explicit


def test_response_timing_headers_error(store: SqlAlchemyStore):
    app = FastAPI()
    app.include_router(gateway_router)
    add_gateway_timing_middleware(app)

    mock_endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-error-endpoint", models=[]
    )

    async def _mock_chat_raises(payload):
        provider_call_duration_ms.set(30.0)
        raise HTTPException(status_code=502, detail="Upstream provider error")

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit"),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
    ):
        mock_provider = MagicMock()
        mock_provider.chat = _mock_chat_raises
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        client = TestClient(app)
        response = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "my-error-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 502
    assert MLFLOW_GATEWAY_DURATION_HEADER in response.headers
    duration = int(response.headers[MLFLOW_GATEWAY_DURATION_HEADER])
    assert duration >= 0
    assert MLFLOW_GATEWAY_OVERHEAD_HEADER in response.headers
    overhead = int(response.headers[MLFLOW_GATEWAY_OVERHEAD_HEADER])
    assert 0 <= overhead <= duration


@pytest.mark.asyncio
@pytest.mark.parametrize("prefer_streaming", [False, True])
async def test_chat_completions_endpoint_streaming(store: SqlAlchemyStore, prefer_streaming: bool):
    secret = store.create_gateway_secret(
        secret_name="stream-key",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="stream-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    store.create_gateway_endpoint(
        name="stream-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create streaming request
    mock_request = create_mock_request()
    if prefer_streaming:
        mock_request.headers = {"prefer": "mlflow-chat-streaming"}
    mock_request.json = AsyncMock(
        return_value={
            "model": "stream-endpoint",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": not prefer_streaming,
        }
    )

    # Mock streaming chunks
    async def mock_stream():
        yield chat.StreamResponsePayload(
            id="test-id",
            object="chat.completion.chunk",
            created=1234567890,
            model="gpt-4",
            choices=[
                chat.StreamChoice(
                    index=0,
                    delta=chat.StreamDelta(role="assistant", content="Hello"),
                    finish_reason=None,
                )
            ],
        )

    with (
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
    ):
        mock_provider = MagicMock()
        mock_provider.supports_chat_streaming = True
        mock_provider.chat_stream = MagicMock(return_value=mock_stream())
        mock_endpoint_config = GatewayEndpointConfig(
            endpoint_id="test-endpoint-id", endpoint_name="stream-endpoint", models=[]
        )
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        response = await chat_completions(mock_request)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"
        # chat_stream is inside a lazy async generator; consume the body to trigger execution
        body = "".join([chunk async for chunk in response.body_iterator])
        assert mock_provider.chat_stream.called
        assert body.endswith("data: [DONE]\n\n")


@pytest.mark.asyncio
async def test_chat_completions_endpoint_missing_model_parameter(store: SqlAlchemyStore):
    # Create request without model parameter
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )

    with pytest.raises(HTTPException, match="Missing required 'model' parameter") as exc_info:
        await chat_completions(mock_request)

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize(
    ("endpoint_names", "expected_ids"),
    [([], []), (["beta", "alpha", None], ["alpha", "beta"])],
)
def test_list_models_endpoint(store: SqlAlchemyStore, endpoint_names, expected_ids):
    endpoints = [
        GatewayEndpoint(
            endpoint_id=f"endpoint-{index}",
            name=name,
            created_at=1234567890123,
            last_updated_at=1234567890123,
        )
        for index, name in enumerate(endpoint_names)
    ]
    app = FastAPI()
    app.include_router(gateway_router)

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch.object(
            store, "list_gateway_endpoints", return_value=endpoints
        ) as mock_list_gateway_endpoints,
    ):
        response = TestClient(app).get("/gateway/mlflow/v1/models")

    mock_list_gateway_endpoints.assert_called_once_with()
    assert response.status_code == 200
    assert response.json() == {
        "object": "list",
        "data": [
            {"id": name, "object": "model", "created": 1234567890, "owned_by": "mlflow"}
            for name in expected_ids
        ],
    }


@pytest.mark.asyncio
async def test_chat_completions_endpoint_missing_messages(store: SqlAlchemyStore):
    # Create test endpoint first so we can test payload validation
    secret = store.create_gateway_secret(
        secret_name="chat-missing-msg-key",
        secret_value={"api_key": "sk-test-key"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="gpt-missing-msg-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    store.create_gateway_endpoint(
        name="my-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create request without messages
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "my-endpoint",
            "temperature": 0.7,
        }
    )

    with pytest.raises(HTTPException, match="Invalid chat payload") as exc_info:
        await chat_completions(mock_request)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_chat_completions_endpoint_invalid_json(store: SqlAlchemyStore):
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(side_effect=ValueError("Invalid JSON"))

    with pytest.raises(HTTPException, match="Invalid JSON payload: Invalid JSON") as exc_info:
        await chat_completions(mock_request)

    assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_openai_passthrough_chat(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-passthrough-key",
        secret_value={"api_key": "sk-test-passthrough"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-passthrough-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name="openai-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock OpenAI API response
    mock_response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello from passthrough!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    # Create mock request
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-passthrough-endpoint",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    # Mock send_request directly
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request", return_value=mock_response
    ) as mock_send:
        response = await openai_passthrough_chat(mock_request)

        # Verify send_request was called
        assert mock_send.called
        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["path"] == "chat/completions"
        assert call_kwargs["payload"]["model"] == "gpt-4o"
        assert call_kwargs["payload"]["messages"] == [{"role": "user", "content": "Hello"}]

        # Verify response is raw OpenAI format
        assert response["id"] == "chatcmpl-123"
        assert response["model"] == "gpt-4o"
        assert response["choices"][0]["message"]["content"] == "Hello from passthrough!"


@pytest.mark.asyncio
async def test_openai_passthrough_embeddings(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-embed-passthrough-key",
        secret_value={"api_key": "sk-test-embed"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-embed-passthrough-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-3-small",
    )
    store.create_gateway_endpoint(
        name="openai-embed-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock OpenAI API response
    mock_response = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }

    # Create mock request
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-embed-passthrough-endpoint",
            "input": "Test input",
        }
    )

    # Mock send_request directly
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request", return_value=mock_response
    ) as mock_send:
        response = await openai_passthrough_embeddings(mock_request)

        # Verify send_request was called
        assert mock_send.called
        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["path"] == "embeddings"
        assert call_kwargs["payload"]["model"] == "text-embedding-3-small"
        assert call_kwargs["payload"]["input"] == "Test input"

        # Verify response is raw OpenAI format
        assert response["model"] == "text-embedding-3-small"
        assert response["data"][0]["embedding"] == [0.1, 0.2, 0.3]


@pytest.mark.asyncio
async def test_openai_passthrough_responses(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-responses-key",
        secret_value={"api_key": "sk-test-responses"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-responses-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name="openai-responses-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock OpenAI Responses API response (using correct Responses API schema)
    mock_response = {
        "id": "resp-123",
        "object": "response",
        "created": 1234567890,
        "model": "gpt-4o",
        "status": "completed",
        "output": [
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Response from Responses API"}],
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    # Create mock request
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-responses-endpoint",
            "input": [{"role": "user", "content": "Hello"}],
            "instructions": "You are a helpful assistant",
            "response_format": {"type": "text"},
        }
    )

    # Mock send_request directly
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request", return_value=mock_response
    ) as mock_send:
        response = await openai_passthrough_responses(mock_request)

        # Verify send_request was called
        assert mock_send.called
        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["path"] == "responses"
        assert call_kwargs["payload"]["model"] == "gpt-4o"
        assert call_kwargs["payload"]["input"] == [{"role": "user", "content": "Hello"}]
        assert call_kwargs["payload"]["instructions"] == "You are a helpful assistant"
        assert call_kwargs["payload"]["response_format"] == {"type": "text"}

        # Verify response is raw OpenAI Responses API format
        assert response["id"] == "resp-123"
        assert response["object"] == "response"
        assert response["status"] == "completed"
        assert response["output"][0]["content"][0]["text"] == "Response from Responses API"


@pytest.mark.asyncio
async def test_openai_passthrough_responses_compact(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-responses-compact-key",
        secret_value={"api_key": "sk-test-responses-compact"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-responses-compact-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name="openai-responses-compact-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Mock OpenAI Responses-compact response: same shape as /responses output
    mock_response = {
        "id": "resp-compact-123",
        "object": "response",
        "created": 1234567890,
        "model": "gpt-4o",
        "status": "completed",
        "output": [
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Compacted summary"}],
            }
        ],
        "usage": {"input_tokens": 50, "output_tokens": 10, "total_tokens": 60},
    }

    # Compaction request — typical body carries `previous_response_id` and `model`
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-responses-compact-endpoint",
            "previous_response_id": "resp_abc123",
        }
    )

    with mock.patch(
        "mlflow.gateway.providers.openai.send_request", return_value=mock_response
    ) as mock_send:
        response = await openai_passthrough_responses_compact(mock_request)

        # Verify send_request was called with the /compact upstream path
        assert mock_send.called
        call_kwargs = mock_send.call_args[1]
        assert call_kwargs["path"] == "responses/compact"
        assert call_kwargs["payload"]["model"] == "gpt-4o"
        assert call_kwargs["payload"]["previous_response_id"] == "resp_abc123"

        # Verify response is the raw OpenAI Responses-compact format
        assert response["id"] == "resp-compact-123"
        assert response["object"] == "response"
        assert response["status"] == "completed"
        assert response["output"][0]["content"][0]["text"] == "Compacted summary"


@pytest.mark.asyncio
async def test_openai_passthrough_responses_compact_rejects_stream():
    """``/responses/compact`` is unary upstream; the handler must reject a
    client-supplied ``stream=true`` with HTTP 400 before invoking the provider
    (whose passthrough machinery treats all non-embeddings actions as
    stream-capable and would otherwise open an SSE stream against an upstream
    endpoint that does not support it).
    """
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-responses-compact-endpoint",
            "previous_response_id": "resp_abc123",
            "stream": True,
        }
    )

    # send_request should never be called — the handler rejects before
    # reaching the provider.
    with (
        mock.patch("mlflow.gateway.providers.openai.send_request") as mock_send,
        pytest.raises(HTTPException, match="stream=true is not supported") as exc_info,
    ):
        await openai_passthrough_responses_compact(mock_request)

    assert exc_info.value.status_code == 400
    assert not mock_send.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "handler", "target"),
    [
        ("openai", openai_passthrough_chat, "mlflow.gateway.providers.openai.send_stream_request"),
        (
            "groq",
            openai_passthrough_chat,
            "mlflow.gateway.providers.openai_compatible.send_stream_request",
        ),
        ("hosted_vllm", chat_completions, "litellm.acompletion"),
        ("hosted_vllm", openai_passthrough_chat, "litellm.acompletion"),
        ("hosted_vllm", openai_passthrough_responses, "litellm.aresponses"),
    ],
)
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        (None, {"include_usage": True}),
        ({"include_usage": False}, {"include_usage": False}),
        ({"include_obfuscation": False}, {"include_obfuscation": False, "include_usage": True}),
    ],
)
async def test_stream_usage_without_tracking(store, provider, handler, target, options, expected):
    endpoint = _create_endpoint(store, "untracked", provider)
    store.update_gateway_endpoint(endpoint.endpoint_id, usage_tracking=False)
    body = {"model": endpoint.name, "stream": True}
    if handler is openai_passthrough_responses:
        body["input"] = "hello"
    else:
        body["messages"] = [{"role": "user", "content": "hello"}]
    if options is not None:
        body["stream_options"] = options

    async def stream(**kwargs):
        payload = kwargs.get("payload", kwargs)
        if not payload.get("stream_options", {}).get("include_usage"):
            return
        if handler is chat_completions:
            yield SimpleNamespace(
                id="chunk",
                object="chat.completion.chunk",
                created=123,
                model="m",
                choices=[],
                usage=SimpleNamespace(prompt_tokens=1, completion_tokens=2, total_tokens=3),
            )
        else:
            yield b'data: {"usage":{"total_tokens":3}}\n\n'

    with mock.patch(target, side_effect=stream) as send:
        response = await handler(create_mock_request(cached_body=body))
        chunks = [
            json.loads(chunk[len("data: ") :])
            async for chunk in response.body_iterator
            if chunk not in ("data: [DONE]\n\n", b"data: [DONE]\n\n")
        ]

    send.assert_called_once()
    kwargs = send.call_args.kwargs
    assert kwargs.get("payload", kwargs)["stream_options"] == expected
    assert [chunk["usage"]["total_tokens"] for chunk in chunks] == (
        [3] if expected["include_usage"] else []
    )
    locations = [exp.experiment_id for exp in store.search_experiments()]
    assert not TracingClient().search_traces(locations=locations)


def _response_schema(ref):
    return {
        "type": "object",
        "properties": {"name": {"$ref": ref}},
        "$defs": {"Name": {"type": "string"}},
    }


_MESSAGES = {"messages": [{"role": "user", "content": "hello"}]}
_CONTENTS = {"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}


def _completion_with_request_setting(model, messages, enable_json_schema_validation=None, **kwargs):
    """LiteLLM's signature since 1.82.1, which lets a request turn the global setting off."""


def _chat_body(schema):
    json_schema = {"name": "s", "schema": schema}
    return _MESSAGES | {"response_format": {"type": "json_schema", "json_schema": json_schema}}


def _responses_body(schema):
    return {
        "input": "hello",
        "text": {"format": {"type": "json_schema", "name": "s", "schema": schema}},
    }


def _messages_body(schema):
    return _MESSAGES | {"output_format": {"type": "json_schema", "schema": schema}}


def _gemini_body(schema):
    return _CONTENTS | {"generationConfig": {"responseJsonSchema": schema}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("litellm_setting", "request_setting"), [(False, True), (True, None), (True, False)]
)
@pytest.mark.parametrize(
    ("handler", "make_body"),
    [
        (chat_completions, _chat_body),
        (invocations, _chat_body),
        (openai_passthrough_chat, _chat_body),
        (openai_passthrough_responses, _responses_body),
        (anthropic_passthrough_messages, _messages_body),
        (
            anthropic_passthrough_messages,
            lambda s: (
                _MESSAGES | {"output_config": {"format": {"type": "json_schema", "schema": s}}}
            ),
        ),
        (
            gemini_passthrough_generate_content,
            lambda s: _CONTENTS | {"generationConfig": {"responseSchema": s}},
        ),
        (gemini_passthrough_generate_content, _gemini_body),
    ],
)
async def test_litellm_routes_require_local_schema_references(
    store, monkeypatch, handler, make_body, litellm_setting, request_setting
):
    endpoint = _create_endpoint(store, "schema", "hosted_vllm")
    monkeypatch.setattr("litellm.enable_json_schema_validation", litellm_setting)
    monkeypatch.setattr("litellm.completion", _completion_with_request_setting)

    class ProviderCalled(Exception):
        pass

    async def call(ref):
        body = make_body(_response_schema(ref))
        if request_setting is not None:
            body["enable_json_schema_validation"] = request_setting
        request = create_mock_request(cached_body=body)
        if handler in (invocations, gemini_passthrough_generate_content):
            await handler(endpoint.name, request)
        else:
            body["model"] = endpoint.name
            await handler(request)

    with (
        mock.patch(
            "litellm.acompletion", side_effect=ProviderCalled("provider called")
        ) as completion,
        mock.patch(
            "litellm.aresponses", side_effect=ProviderCalled("provider called")
        ) as responses,
        mock.patch(
            "litellm.anthropic.messages.acreate", side_effect=ProviderCalled("provider called")
        ) as messages,
        mock.patch(
            "litellm.google_genai.agenerate_content",
            side_effect=ProviderCalled("provider called"),
        ) as generate_content,
    ):
        provider_calls = (completion, responses, messages, generate_content)
        # LiteLLM's Gemini route ignores the request's setting.
        if request_setting is False and handler is not gemini_passthrough_generate_content:
            with pytest.raises(ProviderCalled, match="provider called"):
                await call("definitions.json#/$defs/Name")
            return

        with pytest.raises(HTTPException, match="Invalid JSON schema in") as exc:
            await call("definitions.json#/$defs/Name")
        assert exc.value.status_code == 400
        assert sum(m.call_count for m in provider_calls) == 0

        with pytest.raises(ProviderCalled, match="provider called"):
            await call("#/$defs/Name")
        assert sum(m.call_count for m in provider_calls) == 1


_STREAMING_ROUTES = [
    (chat_completions, _chat_body),
    (invocations, _chat_body),
    (openai_passthrough_chat, _chat_body),
    (openai_passthrough_responses, _responses_body),
    (anthropic_passthrough_messages, _messages_body),
    (gemini_passthrough_stream_generate_content, _gemini_body),
]


async def _stream(handler, endpoint_name, body):
    if handler is not gemini_passthrough_stream_generate_content:
        body = {"stream": True} | body
    if handler in (invocations, gemini_passthrough_stream_generate_content):
        response = await handler(endpoint_name, create_mock_request(cached_body=body))
    else:
        response = await handler(create_mock_request(cached_body=body | {"model": endpoint_name}))
    assert isinstance(response, StreamingResponse)
    chunks = [chunk async for chunk in response.body_iterator]
    return "".join(c if isinstance(c, str) else c.decode() for c in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(("litellm_setting", "request_setting"), [(False, True), (True, None)])
@pytest.mark.parametrize(("handler", "make_body"), _STREAMING_ROUTES)
@pytest.mark.parametrize(
    ("options", "is_accepted"),
    [
        ({}, True),
        ({"complete_response": True}, False),
        ({"extra_body": {"stream": False}}, False),
    ],
)
async def test_streaming_litellm_routes_allow_any_schema_references(
    store, monkeypatch, handler, make_body, litellm_setting, request_setting, options, is_accepted
):
    endpoint = _create_endpoint(store, "schema", "hosted_vllm")
    monkeypatch.setattr("litellm.enable_json_schema_validation", litellm_setting)
    body = make_body(_response_schema("definitions.json#/$defs/Name")) | options
    if request_setting is not None:
        body["enable_json_schema_validation"] = request_setting

    async def empty_stream(**kwargs):
        for chunk in ():
            yield chunk

    with (
        mock.patch("litellm.acompletion", return_value=empty_stream()) as completion,
        mock.patch("litellm.aresponses", return_value=empty_stream()) as responses,
        mock.patch("litellm.anthropic.messages.acreate", return_value=empty_stream()) as messages,
        mock.patch(
            "litellm.google_genai.agenerate_content", return_value=empty_stream()
        ) as generate_content,
    ):
        output = await _stream(handler, endpoint.name, body)
        assert ("Invalid JSON schema in" in output) is not is_accepted
        calls = [
            call
            for m in (completion, responses, messages, generate_content)
            for call in m.call_args_list
        ]
        assert [call.kwargs["stream"] for call in calls] == ([True] if is_accepted else [])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "make_body", "tool"),
    [
        (openai_passthrough_chat, _chat_body, {"type": "mcp", "server_label": "s"}),
        (
            openai_passthrough_responses,
            _responses_body,
            {"type": "file_search", "vector_store_ids": ["v"]},
        ),
        (
            anthropic_passthrough_messages,
            _messages_body,
            {"type": "advisor_20260301", "name": "advisor", "model": "m"},
        ),
    ],
)
async def test_streaming_litellm_routes_require_local_schema_references_with_hosted_tools(
    store, handler, make_body, tool
):
    endpoint = _create_endpoint(store, "schema", "hosted_vllm")
    body = make_body(_response_schema("definitions.json#/$defs/Name"))
    body |= {"tools": [tool], "enable_json_schema_validation": True}
    assert "Invalid JSON schema in" in await _stream(handler, endpoint.name, body)


@pytest.mark.asyncio
async def test_litellm_anthropic_messages_route_refuses_advisor_tool_by_default(store, monkeypatch):
    endpoint = _create_endpoint(store, "advisor", "hosted_vllm")
    tool = {"type": "advisor_20260301", "name": "advisor", "model": "m"}
    body = _MESSAGES | {"max_tokens": 1, "tools": [tool]}
    error = "set MLFLOW_GATEWAY_ALLOW_LITELLM_ADVISOR_TOOL=true"

    class ProviderCalled(Exception):
        pass

    async def call():
        request = create_mock_request(cached_body=body | {"model": endpoint.name})
        await anthropic_passthrough_messages(request)

    with mock.patch(
        "litellm.anthropic.messages.acreate", side_effect=ProviderCalled("provider called")
    ) as messages:
        with pytest.raises(HTTPException, match=error) as exc:
            await call()
        assert exc.value.status_code == 400
        assert error in await _stream(anthropic_passthrough_messages, endpoint.name, body)
        messages.assert_not_called()

        monkeypatch.setenv("MLFLOW_GATEWAY_ALLOW_LITELLM_ADVISOR_TOOL", "true")
        with pytest.raises(ProviderCalled, match="provider called"):
            await call()
        assert messages.call_args.kwargs["tools"] == [tool]


@pytest.fixture
def chat_completions_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            message = {"role": "assistant", "content": '{"name": "Ada"}'}
            response = {"id": "1", "created": 1, "model": "m"}
            if body.get("stream"):
                content_type = "text/event-stream"
                choices = [
                    {"index": 0, "delta": message, "finish_reason": None},
                    {"index": 0, "delta": {}, "finish_reason": "stop"},
                ]
                chunks = [
                    json.dumps(response | {"object": "chat.completion.chunk", "choices": [c]})
                    for c in choices
                ]
                data = "".join(f"data: {chunk}\n\n" for chunk in [*chunks, "[DONE]"])
            else:
                content_type = "application/json"
                data = json.dumps(
                    response
                    | {
                        "object": "chat.completion",
                        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                )
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, name="chat-completions-server", daemon=True
        )
        thread.start()
        yield f"http://127.0.0.1:{server.server_port}/v1"
        server.shutdown()
        thread.join()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("handler", "make_body"),
    [*_STREAMING_ROUTES, (anthropic_passthrough_messages, _chat_body)],
)
async def test_litellm_does_not_validate_streamed_responses(
    store, monkeypatch, chat_completions_server, handler, make_body
):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES", "http")
    monkeypatch.setattr("litellm.enable_json_schema_validation", True)
    # LiteLLM sends every route's request for this provider to its chat completions API.
    endpoint = _create_endpoint(
        store, "schema", "lm_studio", auth_config={"api_base": chat_completions_server}
    )
    schema = _response_schema("#/$defs/Name")
    function = {"name": "f", "parameters": {"type": "object"}}
    if handler is gemini_passthrough_stream_generate_content:
        tools = [{"functionDeclarations": [function]}]
    elif handler is anthropic_passthrough_messages:
        tools = [{"name": "f", "input_schema": {"type": "object"}}]
    else:
        tools = [{"type": "function", "function": function} | function]

    with (
        mock.patch(
            "litellm.litellm_core_utils.json_validation_rule.validate_schema"
        ) as validate_schema,
        # LiteLLM 1.80's background log worker can keep the event loop from closing.
        mock.patch(
            "litellm.litellm_core_utils.logging_worker.GLOBAL_LOGGING_WORKER"
            ".ensure_initialized_and_enqueue",
            side_effect=lambda async_coroutine, **kwargs: async_coroutine.close(),
        ),
    ):
        for options in ({}, {"tools": tools}):
            body = make_body(schema) | options | {"max_tokens": 10}
            output = await _stream(handler, endpoint.name, body)
            validate_schema.assert_not_called()
            assert "Ada" in output

        # The same schema is validated if the response isn't streamed.
        body = _chat_body(schema) | {"model": endpoint.name}
        await openai_passthrough_chat(create_mock_request(cached_body=body))
        validate_schema.assert_called_once()


@pytest.mark.asyncio
async def test_chat_request_cannot_choose_the_context_window_fallback_model(store, monkeypatch):
    endpoint = _create_endpoint(store, "chat", "hosted_vllm")
    with start_context_window_error_server() as (url, models):
        monkeypatch.setenv("HOSTED_VLLM_API_BASE", url)
        with pytest.raises(litellm.ContextWindowExceededError, match="maximum context length"):
            await invocations(endpoint.name, create_mock_request(cached_body=_MESSAGES))
        assert models == ["m"]

        option = {"context_window_fallback_dict": {"hosted_vllm/m": "hosted_vllm/big"}}
        with pytest.raises(HTTPException, match="must not set 'context_window_fallback_dict'"):
            await invocations(endpoint.name, create_mock_request(cached_body=_MESSAGES | option))
        assert models == ["m"]


@pytest.mark.asyncio
async def test_openai_passthrough_chat_streaming(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-stream-passthrough-key",
        secret_value={"api_key": "sk-test-stream"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-stream-passthrough-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name="openai-stream-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create mock request with streaming enabled
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-stream-passthrough-endpoint",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }
    )

    # Mock streaming response chunks
    mock_stream_chunks = [
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}\n\n',  # noqa: E501
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":" world"},"finish_reason":null}]}\n\n',  # noqa: E501
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',  # noqa: E501
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.openai.send_stream_request",
        return_value=mock_stream_generator(),
    ) as mock_send_stream:
        response = await openai_passthrough_chat(mock_request)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"

        chunks = [chunk async for chunk in response.body_iterator]

        assert mock_send_stream.called
        assert len(chunks) == 3
        assert b"Hello" in chunks[0]
        assert b"world" in chunks[1]
        assert b"stop" in chunks[2]


@pytest.mark.asyncio
async def test_openai_passthrough_responses_streaming(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-responses-stream-key",
        secret_value={"api_key": "sk-test-responses-stream"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-responses-stream-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name="openai-responses-stream-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    # Create mock request with streaming enabled
    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "openai-responses-stream-endpoint",
            "input": [{"type": "text", "text": "Hello"}],
            "instructions": "You are a helpful assistant",
            "stream": True,
        }
    )

    # Mock streaming response chunks for Responses API
    mock_stream_chunks = [
        b'data: {"type":"response.created","response":{"id":"resp_1","object":"response","created_at":1741290958,"status":"in_progress","error":null,"incomplete_details":null,"instructions":"You are a helpful assistant.","max_output_tokens":null,"model":"gpt-4.1-2025-04-14","output":[],"parallel_tool_calls":true,"previous_response_id":null,"reasoning":{"effort":null,"summary":null},"store":true,"temperature":1.0,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_p":1.0,"truncation":"disabled","usage":null,"user":null,"metadata":{}}}\n\n',  # noqa: E501
        b'data: {"type":"response.output_item.added","output_index":0,"item":{"id":"msg_1","type":"message","status":"in_progress","role":"assistant","content":[]}}\n\n',  # noqa: E501
        b'data: {"type":"response.content_part.added","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}\n\n',  # noqa: E501
        b'data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"Hi"}\n\n',  # noqa: E501
        b'data: {"type":"response.output_text.done","item_id":"msg_1","output_index":0,"content_index":0,"text":"Hi there! How can I assist you today?"}\n\n',  # noqa: E501
        b'data: {"type":"response.content_part.done","item_id":"msg_1","output_index":0,"content_index":0,"part":{"type":"output_text","text":"Hi there! How can I assist you today?","annotations":[]}}\n\n',  # noqa: E501
        b'data: {"type":"response.output_item.done","output_index":0,"item":{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hi there! How can I assist you today?","annotations":[]}]}}\n\n',  # noqa: E501
        b'data: {"type":"response.completed","response":{"id":"resp_1","object":"response","created_at":1741290958,"status":"completed","error":null,"incomplete_details":null,"instructions":"You are a helpful assistant.","max_output_tokens":null,"model":"gpt-4.1-2025-04-14","output":[{"id":"msg_1","type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":"Hi there! How can I assist you today?","annotations":[]}]}],"parallel_tool_calls":true,"previous_response_id":null,"reasoning":{"effort":null,"summary":null},"store":true,"temperature":1.0,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_p":1.0,"truncation":"disabled","usage":{"input_tokens":37,"output_tokens":11,"output_tokens_details":{"reasoning_tokens":0},"total_tokens":48},"user":null,"metadata":{}}}\n\n',  # noqa: E501
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.openai.send_stream_request",
        return_value=mock_stream_generator(),
    ) as mock_send_stream:
        response = await openai_passthrough_responses(mock_request)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"

        chunks = [chunk async for chunk in response.body_iterator]

        assert mock_send_stream.called
        assert len(chunks) == 8
        assert b"response.created" in chunks[0]
        assert b"response.output_item.added" in chunks[1]
        assert b"response.content_part.added" in chunks[2]
        assert b"response.output_text.delta" in chunks[3]
        assert b"response.output_text.done" in chunks[4]
        assert b"response.content_part.done" in chunks[5]
        assert b"response.output_item.done" in chunks[6]
        assert b"response.completed" in chunks[7]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("terminal_event", "expected_state", "expected_description"),
    [
        (
            {
                "type": "response.failed",
                "response": {
                    "id": "resp_1",
                    "status": "failed",
                    "output": [],
                    "error": {"code": "server_error", "message": "Upstream failure"},
                },
            },
            TraceState.ERROR,
            "server_error: Upstream failure",
        ),
        (
            {
                "type": "response.incomplete",
                "response": {
                    "id": "resp_1",
                    "status": "incomplete",
                    "output": [],
                    "incomplete_details": {"reason": "max_output_tokens"},
                },
            },
            TraceState.OK,
            "",
        ),
    ],
    ids=["failed", "incomplete"],
)
async def test_openai_passthrough_responses_streaming_trace_status(
    store: SqlAlchemyStore,
    terminal_event: dict[str, Any],
    expected_state: TraceState,
    expected_description: str,
):
    endpoint_name = "openai-responses-status-endpoint"
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")
    secret = store.create_gateway_secret(
        secret_name="openai-responses-status-key",
        secret_value={"api_key": "sk-test-responses-status"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-responses-status-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={"model": endpoint_name, "input": "Hello", "stream": True}
    )

    async def mock_stream_generator():
        yield (
            b'data: {"type":"response.created","response":{"id":"resp_1",'
            b'"status":"in_progress","output":[]}}\n\n'
        )
        yield f"data: {json.dumps(terminal_event)}\n\n".encode()

    with mock.patch(
        "mlflow.gateway.providers.openai.send_stream_request",
        return_value=mock_stream_generator(),
    ):
        response = await openai_passthrough_responses(mock_request)
        chunks = [chunk async for chunk in response.body_iterator]

    assert len(chunks) == 2
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == expected_state
    root_span = next(span for span in trace.data.spans if span.parent_id is None)
    assert root_span.status.description == expected_description
    assert root_span.outputs == terminal_event["response"]


# =============================================================================
# Anthropic Messages API passthrough endpoint tests
# =============================================================================


@pytest.mark.asyncio
async def test_anthropic_passthrough_messages(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="anthropic-passthrough-key",
        secret_value={"api_key": "sk-ant-test"},
        provider="anthropic",
    )
    model_def = store.create_gateway_model_definition(
        name="anthropic-passthrough-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-5-sonnet-20241022",
    )
    store.create_gateway_endpoint(
        name="anthropic-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "anthropic-passthrough-endpoint",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
        }
    )

    mock_response = {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello! How can I assist you today?"}],
        "model": "claude-3-5-sonnet-20241022",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }

    with mock.patch(
        "mlflow.gateway.providers.anthropic.send_request", return_value=mock_response
    ) as mock_send:
        response = await anthropic_passthrough_messages(mock_request)

        assert mock_send.called
        call_args = mock_send.call_args
        assert call_args[1]["path"] == "messages"
        assert call_args[1]["payload"]["model"] == "claude-3-5-sonnet-20241022"
        assert call_args[1]["payload"]["messages"] == [{"role": "user", "content": "Hello"}]
        assert call_args[1]["payload"]["max_tokens"] == 1024

        assert response["id"] == "msg_01XFDUDYJgAACzvnptvVoYEL"
        assert response["model"] == "claude-3-5-sonnet-20241022"
        assert response["content"][0]["text"] == "Hello! How can I assist you today?"


@pytest.mark.asyncio
async def test_anthropic_passthrough_messages_streaming(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="anthropic-stream-passthrough-key",
        secret_value={"api_key": "sk-ant-test-stream"},
        provider="anthropic",
    )
    model_def = store.create_gateway_model_definition(
        name="anthropic-stream-passthrough-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-5-sonnet-20241022",
    )
    store.create_gateway_endpoint(
        name="anthropic-stream-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "anthropic-stream-passthrough-endpoint",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "stream": True,
        }
    )

    mock_stream_chunks = [
        b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_01XFDUDYJgAACzvnptvVoYEL","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":0}}}\n\n',  # noqa: E501
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',  # noqa: E501
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}\n\n',  # noqa: E501
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"!"}}\n\n',  # noqa: E501
        b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":20}}\n\n',  # noqa: E501
        b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.anthropic.send_stream_request",
        return_value=mock_stream_generator(),
    ) as mock_send_stream:
        response = await anthropic_passthrough_messages(mock_request)

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"

        chunks = [chunk async for chunk in response.body_iterator]

        assert mock_send_stream.called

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


@pytest.mark.asyncio
async def test_anthropic_passthrough_messages_streaming_error_is_a_named_event(
    store: SqlAlchemyStore,
):
    secret = store.create_gateway_secret(
        secret_name="anthropic-stream-error-key",
        secret_value={"api_key": "sk-ant-test-error"},
        provider="anthropic",
    )
    model_def = store.create_gateway_model_definition(
        name="anthropic-stream-error-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-5-sonnet-20241022",
    )
    store.create_gateway_endpoint(
        name="anthropic-stream-error-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": "anthropic-stream-error-endpoint",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
            "stream": True,
        }
    )

    async def failing_stream():
        yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-5-sonnet-20241022","usage":{"input_tokens":10,"output_tokens":0}}}\n\n'  # noqa: E501
        raise HTTPException(
            status_code=429, detail="Number of requests has exceeded your rate limit"
        )

    with mock.patch(
        "mlflow.gateway.providers.anthropic.send_stream_request", return_value=failing_stream()
    ) as mock_send_stream:
        response = await anthropic_passthrough_messages(mock_request)
        chunks = [chunk async for chunk in response.body_iterator]

    mock_send_stream.assert_called_once()
    assert b"message_start" in chunks[0]
    # The upstream error has to arrive as a named event or Anthropic clients drop it.
    assert chunks[-1].startswith(b"event: error\ndata: ")
    assert json.loads(chunks[-1].split(b"data: ", 1)[1]) == {
        "type": "error",
        "error": {
            "type": "rate_limit_error",
            "message": "Number of requests has exceeded your rate limit",
        },
    }


# =============================================================================
# Gemini generateContent/streamGenerateContent passthrough endpoint tests
# =============================================================================


@pytest.mark.parametrize(
    ("source_path", "gemini_case"),
    [
        ("edit-endpoint/StarterCodeCard.tsx", "gemini-generate"),
        ("endpoints/EndpointUsageModal.tsx", "gemini"),
    ],
)
def test_gemini_python_starter_code(monkeypatch, capsys, source_path, gemini_case):
    genai = pytest.importorskip("google.genai")
    monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
    source = (
        Path(mlflow.__file__).parent / "server/js/src/gateway/components" / source_path
    ).read_text()
    code_examples = source.split("const getCodeExamples = ", 1)[1]
    gemini_source = code_examples.split(f"case '{gemini_case}':", 1)[1]
    snippet = re.search(r"python: `([^`]+)`", gemini_source).group(1)
    snippet = snippet.replace("${base}", "http://127.0.0.1:20000").replace(
        "${endpointName}", "synthetic-endpoint"
    )
    provider = MagicMock()
    provider.passthrough = AsyncMock(
        return_value={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "synthetic-response"}]},
                    "finishReason": "STOP",
                }
            ],
        }
    )
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="synthetic-id", endpoint_name="synthetic-endpoint", usage_tracking=False
    )
    app = FastAPI()
    app.include_router(gateway_router)
    sdk_client = genai.Client
    requests = []

    with (
        TestClient(app) as local_client,
        mock.patch(
            "mlflow.server.gateway_api._get_store", return_value=MagicMock(spec=SqlAlchemyStore)
        ),
        mock.patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(provider, endpoint_config),
        ) as create_provider,
        mock.patch("mlflow.server.gateway_api._check_budget_limit"),
        mock.patch("mlflow.server.gateway_api._get_guardrails_and_auth", return_value=([], {})),
        mock.patch("mlflow.server.gateway_api.make_budget_on_complete", return_value=None),
    ):

        def relay(request):
            response = local_client.post(
                request.url.path,
                content=request.content,
                headers={"content-type": "application/json"},
            )
            requests.append((request.url.path, response.status_code))
            return httpx.Response(response.status_code, content=response.content)

        with httpx.Client(transport=httpx.MockTransport(relay)) as http_client:

            def create_client(**kwargs):
                kwargs["http_options"]["httpx_client"] = http_client
                return sdk_client(**kwargs)

            namespace = {}
            with mock.patch.object(genai, "Client", side_effect=create_client):
                try:
                    exec(compile(snippet, "gemini_starter.py", "exec"), namespace)  # noqa: S102
                finally:
                    if client := namespace.get("client"):
                        client.close()

    assert requests == [("/gateway/gemini/v1beta/models/synthetic-endpoint:generateContent", 200)]
    create_provider.assert_called_once()
    provider.passthrough.assert_awaited_once()
    assert capsys.readouterr().out == "synthetic-response\n"


@pytest.mark.asyncio
async def test_gemini_passthrough_generate_content(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="gemini-passthrough-key",
        secret_value={"api_key": "test-key"},
        provider="gemini",
    )
    model_def = store.create_gateway_model_definition(
        name="gemini-passthrough-model",
        secret_id=secret.secret_id,
        provider="gemini",
        model_name="gemini-2.0-flash",
    )
    store.create_gateway_endpoint(
        name="gemini-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello"}],
                }
            ]
        }
    )

    mock_response = {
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

    with mock.patch(
        "mlflow.gateway.providers.gemini.send_request", return_value=mock_response
    ) as mock_send:
        response = await gemini_passthrough_generate_content(
            "gemini-passthrough-endpoint", mock_request
        )

        assert mock_send.called
        call_args = mock_send.call_args
        assert call_args[1]["path"] == "gemini-2.0-flash:generateContent"
        assert call_args[1]["payload"]["contents"] == [
            {"role": "user", "parts": [{"text": "Hello"}]}
        ]

        assert (
            response["candidates"][0]["content"]["parts"][0]["text"]
            == "Hello! How can I assist you today?"
        )
        assert response["usageMetadata"]["totalTokenCount"] == 15


@pytest.mark.asyncio
async def test_gemini_passthrough_stream_generate_content(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="gemini-stream-passthrough-key",
        secret_value={"api_key": "test-stream-key"},
        provider="gemini",
    )
    model_def = store.create_gateway_model_definition(
        name="gemini-stream-passthrough-model",
        secret_id=secret.secret_id,
        provider="gemini",
        model_name="gemini-2.0-flash",
    )
    store.create_gateway_endpoint(
        name="gemini-stream-passthrough-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello"}],
                }
            ]
        }
    )

    mock_stream_chunks = [
        b'data: {"candidates":[{"content":{"parts":[{"text":"Hello"}],"role":"model"}}]}\n\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":"!"}],"role":"model"}}]}\n\n',
        b'data: {"candidates":[{"content":{"parts":[{"text":" How can I help you?"}],"role":"model"},"finishReason":"STOP"}]}\n\n',  # noqa: E501
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.gemini.send_stream_request",
        return_value=mock_stream_generator(),
    ) as mock_send_stream:
        response = await gemini_passthrough_stream_generate_content(
            "gemini-stream-passthrough-endpoint", mock_request
        )

        assert isinstance(response, StreamingResponse)
        assert response.media_type == "text/event-stream"

        chunks = [chunk async for chunk in response.body_iterator]

        assert mock_send_stream.called

        assert len(chunks) == 3
        assert b"Hello" in chunks[0]
        assert b"!" in chunks[1]
        assert b"How can I help you?" in chunks[2]
        assert b"STOP" in chunks[2]


def test_create_fallback_provider_single_model(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-fallback-key",
        secret_value={"api_key": "sk-test-key"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="gpt-fallback-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-fallback-single-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=0,
            ),
        ],
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
        fallback_config=FallbackConfig(
            strategy=FallbackStrategy.SEQUENTIAL,
            max_attempts=1,
        ),
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, FallbackProvider)
    assert len(provider._providers) == 2
    assert isinstance(provider._providers[0], TrafficRouteProvider)
    assert isinstance(provider._providers[1], OpenAIProvider)
    assert provider._max_attempts == 2


def test_create_fallback_provider_multiple_models(store: SqlAlchemyStore):
    secret1 = store.create_gateway_secret(
        secret_name="openai-primary-key",
        secret_value={"api_key": "sk-primary-key"},
        provider="openai",
    )
    model_def1 = store.create_gateway_model_definition(
        name="gpt-primary-model",
        secret_id=secret1.secret_id,
        provider="openai",
        model_name="gpt-4",
    )

    secret2 = store.create_gateway_secret(
        secret_name="anthropic-fallback-key",
        secret_value={"api_key": "sk-ant-fallback"},
        provider="anthropic",
    )
    model_def2 = store.create_gateway_model_definition(
        name="claude-fallback-model",
        secret_id=secret2.secret_id,
        provider="anthropic",
        model_name="claude-3-sonnet",
    )

    endpoint = store.create_gateway_endpoint(
        name="test-fallback-multi-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def1.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def2.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def1.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def2.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=1,
            ),
        ],
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
        fallback_config=FallbackConfig(
            strategy=FallbackStrategy.SEQUENTIAL,
            max_attempts=2,
        ),
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, FallbackProvider)
    assert len(provider._providers) == 3
    primary = provider._providers[0]
    assert isinstance(primary, TrafficRouteProvider)
    assert isinstance(primary._providers[0], OpenAIProvider)
    assert isinstance(primary._providers[1], AnthropicProvider)
    assert isinstance(provider._providers[1], OpenAIProvider)
    assert isinstance(provider._providers[2], AnthropicProvider)
    assert provider._max_attempts == 3


def test_create_fallback_provider_max_attempts_exceeds_providers(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-fallback-key",
        secret_value={"api_key": "sk-test-key"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="gpt-fallback-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-fallback-max-attempts-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=0,
            ),
        ],
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
        fallback_config=FallbackConfig(
            strategy=FallbackStrategy.SEQUENTIAL,
            max_attempts=10,
        ),
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    # FallbackProvider is the outer provider, individual providers inside are wrapped
    assert isinstance(provider, FallbackProvider)
    assert provider._max_attempts == 2


def test_create_fallback_provider_no_max_attempts(store: SqlAlchemyStore):
    secret1 = store.create_gateway_secret(
        secret_name="openai-primary-key",
        secret_value={"api_key": "sk-primary-key"},
        provider="openai",
    )
    model_def1 = store.create_gateway_model_definition(
        name="gpt-primary-model",
        secret_id=secret1.secret_id,
        provider="openai",
        model_name="gpt-4",
    )

    secret2 = store.create_gateway_secret(
        secret_name="anthropic-fallback-key",
        secret_value={"api_key": "sk-ant-fallback"},
        provider="anthropic",
    )
    model_def2 = store.create_gateway_model_definition(
        name="claude-fallback-model",
        secret_id=secret2.secret_id,
        provider="anthropic",
        model_name="claude-3-sonnet",
    )

    endpoint = store.create_gateway_endpoint(
        name="test-fallback-no-max-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def1.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def2.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def1.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=model_def2.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=1,
            ),
        ],
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
        fallback_config=FallbackConfig(
            strategy=FallbackStrategy.SEQUENTIAL,
            max_attempts=None,
        ),
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    # FallbackProvider is the outer provider, individual providers inside are wrapped
    assert isinstance(provider, FallbackProvider)
    assert len(provider._providers) == 3
    assert provider._max_attempts == 3


@pytest.mark.parametrize(
    "fallback_provider",
    [
        # Not in the provider registry at all
        "vertex_ai_beta",
        # Registered with a native provider class, but still configured through LiteLLM
        "togetherai",
    ],
)
def test_create_fallback_provider_litellm_backed_model(fallback_provider: str):
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="e-test",
        endpoint_name="test-fallback-litellm-endpoint",
        models=[
            GatewayModelConfig(
                model_definition_id="md-primary",
                provider="openai",
                model_name="gpt-4o",
                secret_value={"api_key": "sk-primary-key"},
            ),
            GatewayModelConfig(
                model_definition_id="md-fallback",
                provider=fallback_provider,
                model_name="fallback-model",
                secret_value={"api_key": "sk-fallback-key"},
                linkage_type=GatewayModelLinkageType.FALLBACK,
                fallback_order=0,
            ),
        ],
        fallback_config=FallbackConfig(strategy=FallbackStrategy.SEQUENTIAL, max_attempts=1),
    )

    provider = _create_provider(endpoint_config, EndpointType.LLM_V1_CHAT)

    assert isinstance(provider, FallbackProvider)
    primary, fallback = provider._providers
    assert isinstance(primary, OpenAIProvider)
    assert isinstance(fallback, LiteLLMProvider)
    assert fallback.config.model.config.litellm_provider == fallback_provider


def test_create_provider_default_routing_single_model(store: SqlAlchemyStore):
    secret = store.create_gateway_secret(
        secret_name="openai-default-key",
        secret_value={"api_key": "sk-test-key"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="gpt-default-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name="test-default-routing-endpoint",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
    )

    provider, _ = _create_provider_from_endpoint_name(
        store, endpoint.name, EndpointType.LLM_V1_CHAT
    )

    assert isinstance(provider, OpenAIProvider)
    assert not isinstance(provider, FallbackProvider)


# =============================================================================
# Gateway Tracing Tests
# =============================================================================


async def _call_invocations(endpoint_name: str, request, payload: dict[str, Any]):
    # invocations doesn't use "model" field - endpoint is in URL
    payload_without_model = {k: v for k, v in payload.items() if k != "model"}
    request.json = AsyncMock(return_value=payload_without_model)
    return await invocations(endpoint_name, request)


async def _call_chat_completions(endpoint_name: str, request, payload: dict[str, Any]):
    # chat_completions uses "model" field to specify endpoint
    request.json = AsyncMock(return_value=payload)
    return await chat_completions(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler", [_call_invocations, _call_chat_completions], ids=["invocations", "chat_completions"]
)
async def test_gateway_creates_trace_with_usage(store: SqlAlchemyStore, handler):
    endpoint_name = "tracing-test-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    # Create endpoint with usage tracking enabled
    secret = store.create_gateway_secret(
        secret_name="tracing-test-key",
        secret_value={"api_key": "sk-test-tracing"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="tracing-test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    payload = {
        "model": endpoint_name,
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": False,
    }

    # Mock the OpenAI send_request to return our mock response
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request",
        return_value={
            "id": "test-id",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ):
        response = await handler(endpoint_name, mock_request, payload)

        assert response.id == "test-id"
        assert response.choices[0].message.content == "Hello!"

    # Verify trace was created
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify gateway metadata is present in trace
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.UNIFIED_CHAT
    )

    # Verify span has provider information (provider name is lowercased for cost lookup alignment)
    span_names = {span.name for span in trace.data.spans}
    assert "provider/openai/gpt-4" in span_names

    # Find the provider span and check attributes
    provider_span = next(
        (span for span in trace.data.spans if span.name == "provider/openai/gpt-4"), None
    )
    assert provider_span is not None
    assert provider_span.attributes.get(SpanAttributeKey.MODEL_PROVIDER) == "openai"
    assert provider_span.attributes.get(SpanAttributeKey.MODEL) == "gpt-4"

    # Verify token usage is captured on the provider span
    token_usage = provider_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 10
    assert token_usage[TokenUsageKey.OUTPUT_TOKENS] == 5
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 15

    # Verify trace metadata has aggregated token usage (auto-generated from span attributes)
    trace_token_usage = json.loads(trace.info.trace_metadata.get(TraceMetadataKey.TOKEN_USAGE))
    assert trace_token_usage[TokenUsageKey.INPUT_TOKENS] == 10
    assert trace_token_usage[TokenUsageKey.OUTPUT_TOKENS] == 5
    assert trace_token_usage[TokenUsageKey.TOTAL_TOKENS] == 15


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler", [_call_invocations, _call_chat_completions], ids=["invocations", "chat_completions"]
)
async def test_gateway_streaming_creates_trace(store: SqlAlchemyStore, handler):
    endpoint_name = "stream-tracing-test-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    # Create endpoint with usage tracking enabled
    secret = store.create_gateway_secret(
        secret_name="stream-tracing-test-key",
        secret_value={"api_key": "sk-test-stream-tracing"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="stream-tracing-test-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    payload = {
        "model": endpoint_name,
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": True,
    }

    # Mock streaming response chunks with usage in the final chunk
    mock_stream_chunks = [
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4","choices":[{"index":0,"delta":{"role":"assistant","content":"Hello"},"finish_reason":null}]}\n\n',  # noqa: E501
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}\n\n',  # noqa: E501
        b'data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1234567890,"model":"gpt-4","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}\n\n',  # noqa: E501
        b"data: [DONE]\n\n",
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.openai.send_stream_request",
        return_value=mock_stream_generator(),
    ):
        response = await handler(endpoint_name, mock_request, payload)

        # Verify streaming response is returned
        assert isinstance(response, StreamingResponse)
        # Consume the response
        chunks = [chunk async for chunk in response.body_iterator]
        assert len(chunks) > 0

    # Verify trace was created for the gateway invocation
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify gateway metadata is present in trace
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.UNIFIED_CHAT
    )

    # Verify gateway span exists with correct attributes
    gateway_span = next(
        (span for span in trace.data.spans if span.name == f"gateway/{endpoint_name}"), None
    )
    assert gateway_span is not None
    assert gateway_span.attributes.get("endpoint_name") == endpoint_name

    # Verify that streaming output is aggregated into a ChatCompletion-like response
    output = gateway_span.outputs
    assert output is not None
    assert output["object"] == "chat.completion"
    assert output["id"] == "chatcmpl-123"
    assert output["model"] == "gpt-4"
    assert len(output["choices"]) == 1
    assert output["choices"][0]["index"] == 0
    assert output["choices"][0]["message"]["role"] == "assistant"
    assert output["choices"][0]["message"]["content"] == "Hello!"
    assert output["choices"][0]["finish_reason"] == "stop"
    assert output["usage"]["prompt_tokens"] == 10
    assert output["usage"]["completion_tokens"] == 5
    assert output["usage"]["total_tokens"] == 15


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler", [_call_invocations, _call_chat_completions], ids=["invocations", "chat_completions"]
)
async def test_gateway_trace_includes_user_metadata(store: SqlAlchemyStore, handler):
    endpoint_name = "user-metadata-tracing-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    # Create endpoint with usage tracking enabled
    secret = store.create_gateway_secret(
        secret_name="user-metadata-tracing-key",
        secret_value={"api_key": "sk-test-user-metadata"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="user-metadata-tracing-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    # Create mock request with user metadata set (as auth middleware would do)
    mock_request = create_mock_request(username="test_user", user_id=42)
    payload = {
        "model": endpoint_name,
        "messages": [{"role": "user", "content": "Hi"}],
        "stream": False,
    }

    # Mock the OpenAI send_request to return our mock response
    with mock.patch(
        "mlflow.gateway.providers.openai.send_request",
        return_value={
            "id": "test-id",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "gpt-4",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    ):
        response = await handler(endpoint_name, mock_request, payload)

        assert response.id == "test-id"
        assert response.choices[0].message.content == "Hello!"

    # Verify trace was created
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify user metadata is present in trace info
    assert trace.info.request_metadata.get(TraceMetadataKey.AUTH_USERNAME) == "test_user"
    assert trace.info.request_metadata.get(TraceMetadataKey.AUTH_USER_ID) == "42"

    # Verify gateway metadata is present alongside user metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.UNIFIED_CHAT
    )

    # Verify span attributes still include endpoint info
    gateway_span = next(
        (span for span in trace.data.spans if span.name == f"gateway/{endpoint_name}"), None
    )
    assert gateway_span is not None
    assert gateway_span.attributes.get("endpoint_name") == endpoint_name


# =============================================================================
# Passthrough Token Usage Tracking Tests
# =============================================================================


@pytest.mark.asyncio
async def test_openai_passthrough_chat_token_usage_tracking(store: SqlAlchemyStore):
    endpoint_name = "openai-passthrough-usage-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="openai-passthrough-usage-key",
        secret_value={"api_key": "sk-test-usage"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-passthrough-usage-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": endpoint_name,
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )

    mock_response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hello!"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }

    with mock.patch("mlflow.gateway.providers.openai.send_request", return_value=mock_response):
        response = await openai_passthrough_chat(mock_request)
        assert response["usage"]["prompt_tokens"] == 10
        assert response["usage"]["completion_tokens"] == 5
        assert response["usage"]["total_tokens"] == 15

    # Verify trace was created with token usage
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_OPENAI_CHAT
    )

    # Find the passthrough span and check token usage attributes
    passthrough_span = next(
        (span for span in trace.data.spans if "action" in span.attributes), None
    )
    assert passthrough_span is not None
    assert passthrough_span.attributes.get("action") == "openai_chat"

    token_usage = passthrough_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 10
    assert token_usage[TokenUsageKey.OUTPUT_TOKENS] == 5
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 15


@pytest.mark.asyncio
async def test_openai_passthrough_embeddings_token_usage_tracking(store: SqlAlchemyStore):
    endpoint_name = "openai-embed-usage-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="openai-embed-usage-key",
        secret_value={"api_key": "sk-test-embed-usage"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-embed-usage-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-3-small",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": endpoint_name,
            "input": "Test text for embedding",
        }
    )

    mock_response = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }

    with mock.patch("mlflow.gateway.providers.openai.send_request", return_value=mock_response):
        response = await openai_passthrough_embeddings(mock_request)
        assert response["usage"]["prompt_tokens"] == 5
        assert response["usage"]["total_tokens"] == 5

    # Verify trace was created with token usage
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_OPENAI_EMBEDDINGS
    )

    # Find the passthrough span and check token usage attributes
    passthrough_span = next(
        (span for span in trace.data.spans if "action" in span.attributes), None
    )
    assert passthrough_span is not None
    assert passthrough_span.attributes.get("action") == "openai_embeddings"

    token_usage = passthrough_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 5
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 5


@pytest.mark.asyncio
async def test_openai_passthrough_responses_token_usage_tracking(store: SqlAlchemyStore):
    endpoint_name = "openai-responses-usage-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="openai-responses-usage-key",
        secret_value={"api_key": "sk-test-responses-usage"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-responses-usage-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": endpoint_name,
            "input": [{"role": "user", "content": "Hello"}],
        }
    )

    mock_response = {
        "id": "resp-123",
        "object": "response",
        "created": 1234567890,
        "model": "gpt-4o",
        "status": "completed",
        "output": [
            {
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Hello!"}],
            }
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }

    with mock.patch("mlflow.gateway.providers.openai.send_request", return_value=mock_response):
        response = await openai_passthrough_responses(mock_request)
        assert response["usage"]["input_tokens"] == 10
        assert response["usage"]["output_tokens"] == 5
        assert response["usage"]["total_tokens"] == 15

    # Verify trace was created with token usage
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_OPENAI_RESPONSES
    )

    # Find the passthrough span and check token usage attributes
    passthrough_span = next(
        (span for span in trace.data.spans if "action" in span.attributes), None
    )
    assert passthrough_span is not None
    assert passthrough_span.attributes.get("action") == "openai_responses"

    token_usage = passthrough_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 10
    assert token_usage[TokenUsageKey.OUTPUT_TOKENS] == 5
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 15


@pytest.mark.asyncio
async def test_anthropic_passthrough_messages_token_usage_tracking(store: SqlAlchemyStore):
    endpoint_name = "anthropic-usage-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="anthropic-usage-key",
        secret_value={"api_key": "sk-ant-usage"},
        provider="anthropic",
    )
    model_def = store.create_gateway_model_definition(
        name="anthropic-usage-model",
        secret_id=secret.secret_id,
        provider="anthropic",
        model_name="claude-3-5-sonnet-20241022",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": endpoint_name,
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 1024,
        }
    )

    mock_response = {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "Hello!"}],
        "model": "claude-3-5-sonnet-20241022",
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 8},
    }

    with mock.patch("mlflow.gateway.providers.anthropic.send_request", return_value=mock_response):
        response = await anthropic_passthrough_messages(mock_request)
        assert response["usage"]["input_tokens"] == 12
        assert response["usage"]["output_tokens"] == 8

    # Verify trace was created with token usage
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_ANTHROPIC_MESSAGES
    )

    # Find the passthrough span and check token usage attributes
    passthrough_span = next(
        (span for span in trace.data.spans if "action" in span.attributes), None
    )
    assert passthrough_span is not None
    assert passthrough_span.attributes.get("action") == "anthropic_messages"

    token_usage = passthrough_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 12
    assert token_usage[TokenUsageKey.OUTPUT_TOKENS] == 8
    # Anthropic doesn't provide total_tokens, so we calculate it
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 20


@pytest.mark.asyncio
async def test_gemini_passthrough_generate_content_token_usage_tracking(store: SqlAlchemyStore):
    endpoint_name = "gemini-usage-endpoint"

    # Create experiment for tracing
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="gemini-usage-key",
        secret_value={"api_key": "test-gemini-usage-key"},
        provider="gemini",
    )
    model_def = store.create_gateway_model_definition(
        name="gemini-usage-model",
        secret_id=secret.secret_id,
        provider="gemini",
        model_name="gemini-2.0-flash",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "Hello"}],
                }
            ]
        }
    )

    mock_response = {
        "candidates": [
            {
                "content": {
                    "parts": [{"text": "Hello! How can I help?"}],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 7,
            "candidatesTokenCount": 9,
            "totalTokenCount": 16,
        },
    }

    with mock.patch("mlflow.gateway.providers.gemini.send_request", return_value=mock_response):
        response = await gemini_passthrough_generate_content(endpoint_name, mock_request)
        assert response["usageMetadata"]["promptTokenCount"] == 7
        assert response["usageMetadata"]["candidatesTokenCount"] == 9
        assert response["usageMetadata"]["totalTokenCount"] == 16

    # Verify trace was created with token usage
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_GEMINI_GENERATE_CONTENT
    )

    # Find the passthrough span and check token usage attributes
    passthrough_span = next(
        (span for span in trace.data.spans if "action" in span.attributes), None
    )
    assert passthrough_span is not None
    assert passthrough_span.attributes.get("action") == "gemini_generate_content"

    token_usage = passthrough_span.attributes.get(SpanAttributeKey.CHAT_USAGE)
    assert token_usage is not None
    assert token_usage[TokenUsageKey.INPUT_TOKENS] == 7
    assert token_usage[TokenUsageKey.OUTPUT_TOKENS] == 9
    assert token_usage[TokenUsageKey.TOTAL_TOKENS] == 16


@pytest.mark.asyncio
async def test_openai_passthrough_streaming_captures_chunks(store: SqlAlchemyStore):
    endpoint_name = "openai-passthrough-streaming-chunks"

    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name="openai-stream-chunks-key",
        secret_value={"api_key": "sk-test-stream-chunks"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name="openai-stream-chunks-model",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4o",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={
            "model": endpoint_name,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        }
    )
    mock_request.headers = {}

    mock_stream_chunks = [
        b'data: {"id":"chatcmpl-123","choices":[{"delta":{"content":"Hi"}}]}\n\n',
        b'data: {"id":"chatcmpl-123","choices":[{"delta":{"content":"!"}}]}\n\n',
        b"data: [DONE]\n\n",
    ]

    async def mock_stream_generator():
        for chunk in mock_stream_chunks:
            yield chunk

    with mock.patch(
        "mlflow.gateway.providers.openai.send_stream_request",
        return_value=mock_stream_generator(),
    ):
        response = await openai_passthrough_chat(mock_request)
        assert isinstance(response, StreamingResponse)
        chunks = [chunk async for chunk in response.body_iterator]
        assert len(chunks) == len(mock_stream_chunks)

    # Verify trace was created
    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert trace.info.state == TraceState.OK

    # Verify gateway metadata
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_ENDPOINT_ID)
        == endpoint.endpoint_id
    )
    assert (
        trace.info.request_metadata.get(TraceMetadataKey.GATEWAY_REQUEST_TYPE)
        == GatewayRequestType.PASSTHROUGH_MODEL_OPENAI_CHAT
    )

    gateway_span = next(
        (span for span in trace.data.spans if span.name == f"gateway/{endpoint_name}"), None
    )
    assert gateway_span is not None

    # Verify streaming chunks are captured in outputs (raw SSE bytes decoded to strings)
    assert gateway_span.outputs is not None
    assert len(gateway_span.outputs) == len(mock_stream_chunks)
    # Verify the outputs contain actual SSE data (not async generator object repr)
    assert "data:" in gateway_span.outputs[0]
    assert "chatcmpl-123" in gateway_span.outputs[0]


# ─── Guardrail end-to-end scenarios ──────────────────────────────────────────


class _SimpleScorer:
    """Minimal scorer that returns 'yes' or 'no' and tracks call count."""

    def __init__(self, *, passing: bool = True) -> None:
        self.call_count = 0
        self._passing = passing

    def __call__(self, **kwargs) -> str:
        self.call_count += 1
        return "yes" if self._passing else "no"


def _make_guardrail_judge(stage, action=GuardrailAction.VALIDATION, *, passing=True):
    scorer = _SimpleScorer(passing=passing)
    return JudgeGuardrail(
        scorer=scorer,
        stage=GuardrailStage(stage),
        action=GuardrailAction(action),
        name=f"test-{stage.lower()}",
    )


def _make_guardrail_chat_response(content: str = "Hello!") -> chat.ResponsePayload:
    return chat.ResponsePayload(
        id="resp-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content=content),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=5, completion_tokens=5, total_tokens=10),
    )


def _make_guardrail_mock_request(body: dict[str, Any], headers: dict[str, str] | None = None):
    req = create_mock_request()
    req.json = AsyncMock(return_value=body)
    req.headers = headers or {}
    req.scope = {"server": ("127.0.0.1", 5000)}
    return req


_GUARDRAIL_SERIALIZED_SCORER = json.dumps({"name": "safety", "builtin_scorer_class": "Safety"})


def _setup_db_guardrail(
    store: SqlAlchemyStore,
    endpoint_name: str,
    stage: str,
    action: str,
    action_endpoint_name: str | None = None,
    execution_order: int | None = None,
    name: str | None = None,
):
    """Create scorer + guardrail in DB and attach it to the endpoint."""
    guardrail_name = name or f"guardrail-{endpoint_name}-{stage}"
    experiment_id = store.create_experiment(f"exp-{guardrail_name}")
    scorer_ver = store.register_scorer(
        experiment_id, f"scorer-{guardrail_name}", _GUARDRAIL_SERIALIZED_SCORER
    )

    action_endpoint_id = None
    if action_endpoint_name:
        action_endpoint_id = store.get_gateway_endpoint(name=action_endpoint_name).endpoint_id

    guardrail = store.create_gateway_guardrail(
        name=guardrail_name,
        scorer_id=scorer_ver.scorer_id,
        scorer_version=scorer_ver.scorer_version,
        stage=GuardrailStage(stage),
        action=GuardrailAction(action),
        action_endpoint_id=action_endpoint_id,
    )
    endpoint = store.get_gateway_endpoint(name=endpoint_name)
    store.add_guardrail_to_endpoint(
        endpoint.endpoint_id, guardrail.guardrail_id, execution_order=execution_order
    )
    return guardrail, scorer_ver


def _setup_guardrail_endpoint(store: SqlAlchemyStore, name: str):
    secret = store.create_gateway_secret(
        secret_name=f"key-{name}",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name=f"model-{name}",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    return store.create_gateway_endpoint(
        name=name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
    )


@pytest.mark.asyncio
async def test_invocations_bypass_header_skips_guardrails(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-bypass")
    mock_response = _make_guardrail_chat_response("Bypass response")
    mock_request = _make_guardrail_mock_request(
        {"messages": [{"role": "user", "content": "hello"}]},
        headers={_SANITIZE_BYPASS_HEADER: "1"},
    )

    with (
        patch("mlflow.server.gateway_api._create_provider_from_endpoint_name") as mock_create,
        patch("mlflow.server.gateway_api.load_guardrails") as mock_load,
    ):
        mock_provider = MagicMock()
        mock_provider.chat = AsyncMock(return_value=mock_response)
        mock_create.return_value = (
            mock_provider,
            GatewayEndpointConfig(
                endpoint_id=endpoint.endpoint_id, endpoint_name=endpoint.name, models=[]
            ),
        )
        response = await invocations(endpoint.name, mock_request)
        mock_load.assert_not_called()

    assert response.choices[0].message.content == "Bypass response"


@pytest.mark.asyncio
async def test_invocations_bypass_header_wrong_value_runs_guardrails(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-bypass-wrong-val")
    _setup_db_guardrail(store, "ep-bypass-wrong-val", "BEFORE", "VALIDATION")

    mock_request = _make_guardrail_mock_request(
        {"messages": [{"role": "user", "content": "hello"}]},
        headers={_SANITIZE_BYPASS_HEADER: "true"},  # wrong value — must not bypass
    )

    blocking_scorer = _SimpleScorer(passing=False)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=blocking_scorer),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", AsyncMock()),
    ):
        with pytest.raises(HTTPException, match="400"):
            await invocations(endpoint.name, mock_request)

    assert blocking_scorer.call_count == 1


@pytest.mark.asyncio
async def test_real_db_pre_llm_guardrail_passes(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "real-ep-pre-llm-pass")
    _setup_db_guardrail(store, "real-ep-pre-llm-pass", "BEFORE", "VALIDATION")

    mock_response = _make_guardrail_chat_response("Safe response")
    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })

    passing_scorer = _SimpleScorer(passing=True)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=passing_scorer),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(return_value=mock_response),
        ),
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.choices[0].message.content == "Safe response"
    assert passing_scorer.call_count == 1


@pytest.mark.asyncio
async def test_real_db_pre_llm_guardrail_blocks(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "real-ep-pre-llm-block")
    _setup_db_guardrail(store, "real-ep-pre-llm-block", "BEFORE", "VALIDATION")

    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "bad input"}]
    })

    blocking_scorer = _SimpleScorer(passing=False)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=blocking_scorer),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(),
        ) as mock_chat,
    ):
        with pytest.raises(HTTPException, match="400"):
            await invocations(endpoint.name, mock_request)

    assert not mock_chat.called
    assert blocking_scorer.call_count == 1


@pytest.mark.asyncio
async def test_real_db_custom_scorer_guardrail_fails_request(store: SqlAlchemyStore):
    # A guardrail whose stored scorer is a custom @scorer cannot run in the server. The request
    # must fail with a server error naming the guardrail, rather than reaching the provider
    # without the guardrail.
    endpoint = _setup_guardrail_endpoint(store, "real-ep-custom-scorer")
    _setup_db_guardrail(store, "real-ep-custom-scorer", "BEFORE", "VALIDATION")

    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })

    with (
        patch("mlflow.genai.scorers.base._serialized_scorer_is_custom_code", return_value=True),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(),
        ) as mock_chat,
    ):
        with pytest.raises(HTTPException, match="500") as exc_info:
            await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 500
    assert "uses a custom scorer" in exc_info.value.detail["message"]
    assert not mock_chat.called


@pytest.mark.asyncio
async def test_real_db_post_llm_guardrail_blocks(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "real-ep-post-llm-block")
    _setup_db_guardrail(store, "real-ep-post-llm-block", "AFTER", "VALIDATION")

    mock_response = _make_guardrail_chat_response("Unsafe output")
    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })

    blocking_scorer = _SimpleScorer(passing=False)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=blocking_scorer),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(return_value=mock_response),
        ) as mock_chat,
    ):
        with pytest.raises(HTTPException, match="400"):
            await invocations(endpoint.name, mock_request)

    assert mock_chat.called
    assert blocking_scorer.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tls_listener", "expected_base_url", "expected_server_hostname"),
    [
        (False, "http://127.0.0.1:5000", None),
        (True, "https://127.0.0.1:5000", "mlflow.example.com"),
    ],
)
async def test_invocations_before_sanitize_rewrites_request(
    store: SqlAlchemyStore, monkeypatch, tls_listener, expected_base_url, expected_server_hostname
):
    if tls_listener:
        monkeypatch.setenv(_MLFLOW_SERVER_TLS_LISTENER.name, "true")
    endpoint = _setup_guardrail_endpoint(store, "ep-sanitize-before")
    sanitizer = _setup_guardrail_endpoint(store, "ep-sanitizer")
    _setup_db_guardrail(
        store, "ep-sanitize-before", "BEFORE", "SANITIZATION", action_endpoint_name=sanitizer.name
    )

    sanitized_body = {"messages": [{"role": "user", "content": "cleaned input"}]}
    mock_response = _make_guardrail_chat_response("Response to cleaned input")
    mock_request = _make_guardrail_mock_request(
        {"messages": [{"role": "user", "content": "bad input"}]},
        headers={"host": "mlflow.example.com"},
    )
    # The sanitization call goes to the server's own address, not the request's base URL, and
    # carries the request's Host.
    mock_request.base_url = "http://proxy.example/"

    failing_scorer = _SimpleScorer(passing=False)
    captured_payloads: list[Any] = []

    async def fake_chat(payload):
        captured_payloads.append(payload)
        return mock_response

    mock_send_request = AsyncMock(
        return_value={"choices": [{"message": {"content": json.dumps(sanitized_body)}}]}
    )
    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch("mlflow.gateway.guardrails.send_request", mock_send_request),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", side_effect=fake_chat),
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.choices[0].message.content == "Response to cleaned input"
    assert failing_scorer.call_count == 1
    assert captured_payloads[0].messages[0].content == "cleaned input"
    kwargs = mock_send_request.call_args.kwargs
    assert kwargs["base_url"] == expected_base_url
    assert kwargs["path"] == f"gateway/{sanitizer.name}/mlflow/invocations"
    assert kwargs["headers"]["Host"] == "mlflow.example.com"
    assert kwargs["server_hostname"] == expected_server_hostname


@pytest.mark.asyncio
async def test_invocations_after_sanitize_rewrites_response(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-sanitize-after")
    sanitizer = _setup_guardrail_endpoint(store, "ep-sanitizer-after")
    _setup_db_guardrail(
        store, "ep-sanitize-after", "AFTER", "SANITIZATION", action_endpoint_name=sanitizer.name
    )

    sanitized_response = {
        "id": "resp-sanitized",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "polite output"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10},
    }
    mock_response = _make_guardrail_chat_response("rude output")
    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })

    failing_scorer = _SimpleScorer(passing=False)

    mock_send_request = AsyncMock(
        return_value={"choices": [{"message": {"content": json.dumps(sanitized_response)}}]}
    )
    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch("mlflow.gateway.guardrails.send_request", mock_send_request),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(return_value=mock_response),
        ),
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.choices[0].message.content == "polite output"
    assert failing_scorer.call_count == 1
    assert mock_send_request.call_args.kwargs["base_url"] == "http://127.0.0.1:5000"


@pytest.mark.asyncio
async def test_invocations_sanitize_no_action_endpoint_blocks(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-sanitize-no-ep")
    _setup_db_guardrail(store, "ep-sanitize-no-ep", "BEFORE", "SANITIZATION")

    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "bad input"}]
    })
    failing_scorer = _SimpleScorer(passing=False)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", AsyncMock()),
    ):
        with pytest.raises(HTTPException, match="400"):
            await invocations(endpoint.name, mock_request)


@pytest.mark.asyncio
async def test_invocations_sanitize_without_server_address_blocks(store: SqlAlchemyStore):
    # A server listening on a unix socket reports no address of its own to call.
    endpoint = _setup_guardrail_endpoint(store, "ep-sanitize-uds")
    sanitizer = _setup_guardrail_endpoint(store, "ep-sanitizer-uds")
    _setup_db_guardrail(
        store, "ep-sanitize-uds", "BEFORE", "SANITIZATION", action_endpoint_name=sanitizer.name
    )

    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "bad input"}]
    })
    mock_request.scope = {}
    failing_scorer = _SimpleScorer(passing=False)
    mock_send_request = AsyncMock()

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch("mlflow.gateway.guardrails.send_request", mock_send_request),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", AsyncMock()),
    ):
        with pytest.raises(HTTPException, match="reported no TCP address") as exc_info:
            await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 400
    mock_send_request.assert_not_called()


@pytest.mark.asyncio
async def test_chat_completions_before_sanitize_rewrites_request(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-cc-sanitize-before")
    sanitizer = _setup_guardrail_endpoint(store, "ep-cc-sanitizer")
    _setup_db_guardrail(
        store,
        "ep-cc-sanitize-before",
        "BEFORE",
        "SANITIZATION",
        action_endpoint_name=sanitizer.name,
    )

    sanitized_body = {"messages": [{"role": "user", "content": "cleaned input"}]}
    mock_response = _make_guardrail_chat_response("Response to cleaned input")
    mock_request = _make_guardrail_mock_request({
        "model": endpoint.name,
        "messages": [{"role": "user", "content": "bad input"}],
    })

    failing_scorer = _SimpleScorer(passing=False)
    captured_payloads: list[Any] = []

    async def fake_chat(payload):
        captured_payloads.append(payload)
        return mock_response

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch(
            "mlflow.gateway.guardrails.send_request",
            AsyncMock(
                return_value={"choices": [{"message": {"content": json.dumps(sanitized_body)}}]}
            ),
        ),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", side_effect=fake_chat),
    ):
        from mlflow.server.gateway_api import chat_completions

        response = await chat_completions(mock_request)

    assert response.choices[0].message.content == "Response to cleaned input"
    assert failing_scorer.call_count == 1
    assert captured_payloads[0].messages[0].content == "cleaned input"


@pytest.mark.asyncio
async def test_guardrails_run_in_execution_order(store: SqlAlchemyStore):
    endpoint = _setup_guardrail_endpoint(store, "ep-order-test")

    # Register in reverse order (5→1) to ensure DB insertion order != execution order.
    for i in range(5, 0, -1):
        _setup_db_guardrail(
            store,
            "ep-order-test",
            "BEFORE",
            "VALIDATION",
            execution_order=i,
            name=f"g-order-{i}",
        )

    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })

    call_order: list[str] = []

    def make_scorer(label: str, passing: bool):
        def scorer(**kwargs):
            call_order.append(label)
            return "yes" if passing else "no"

        return scorer

    # Guardrails 1-4 pass; guardrail 5 blocks — so all 5 must run in order 1→2→3→4→5.
    scorers = [make_scorer(f"order-{i}", passing=(i < 5)) for i in range(1, 6)]
    call_count = {"n": 0}

    def model_validate_side_effect(serialized):
        scorer = scorers[call_count["n"]]
        call_count["n"] += 1
        return scorer

    with (
        patch(
            "mlflow.genai.scorers.base.Scorer.model_validate",
            side_effect=model_validate_side_effect,
        ),
        patch("mlflow.gateway.providers.openai.OpenAIProvider.chat", AsyncMock()),
    ):
        with pytest.raises(HTTPException, match="400"):
            await invocations(endpoint.name, mock_request)

    assert call_order == ["order-1", "order-2", "order-3", "order-4", "order-5"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["BEFORE", "AFTER"])
async def test_raw_proxy_cancels_sanitization_on_disconnect(store: SqlAlchemyStore, stage):
    endpoint = _create_endpoint(store, "test", "openai")
    guardrail = JudgeGuardrail(
        scorer=_SimpleScorer(passing=False),
        stage=GuardrailStage(stage),
        action=GuardrailAction.SANITIZATION,
        name="sanitize",
        action_llm_url="http://localhost:5000",
        action_endpoint_name="sanitizer",
    )
    request = create_mock_request(cached_body={"model": "gpt-4o"})
    request.url.query = ""
    messages = asyncio.Queue()
    request.receive = messages.get
    upstream = asyncio.get_running_loop().create_future()

    async def sanitize(**kwargs):
        messages.put_nowait({"type": "http.disconnect"})
        return await upstream

    with (
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[guardrail]),
        patch.object(OpenAIProvider, "proxy", return_value={"choices": []}) as proxy,
        patch("mlflow.gateway.guardrails.send_request", side_effect=sanitize) as send,
        pytest.raises(HTTPException, match="Client disconnected") as exc,
    ):
        await asyncio.wait_for(raw_proxy(endpoint.name, "chat/completions", request), timeout=5)

    assert exc.value.status_code == 499
    send.assert_awaited_once()
    assert upstream.cancelled()
    assert proxy.await_count == (0 if stage == "BEFORE" else 1)
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert trace.info.state == TraceState.ERROR
    spans = {span.name: span for span in trace.data.spans}
    assert spans["guardrail/sanitize"].status.status_code == SpanStatusCode.ERROR
    assert spans["sanitization"].status.status_code == SpanStatusCode.ERROR
    assert spans["judge"].status.status_code == SpanStatusCode.OK


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("provider", "path", "model", "response", "events"),
    [
        (
            "anthropic",
            "v1/messages",
            "claude-haiku-4-5",
            {"usage": {"input_tokens": 20, "output_tokens": 10}},
            [
                {"type": "message_start", "message": {"usage": {"input_tokens": 20}}},
                {"type": "message_delta", "usage": {"output_tokens": 10}},
            ],
        ),
        (
            "openai",
            "v1/responses",
            "gpt-5-mini",
            {"usage": {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}},
            [
                {"type": "response.created", "response": {"usage": None}},
                {
                    "type": "response.completed",
                    "response": {"usage": {"input_tokens": 20, "output_tokens": 10}},
                },
            ],
        ),
        (
            "openai",
            "v1/chat/completions",
            "gpt-5-mini",
            {"usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
            [
                {"choices": [], "usage": None},
                {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10}},
            ],
        ),
        (
            "deepseek",
            "v1/chat/completions",
            "deepseek-chat",
            {"usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
            [{"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 10}}],
        ),
        (
            "groq",
            "v1/chat/completions",
            "llama-3.1-8b-instant",
            {"usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}},
            [
                {"choices": [], "x_groq": {"id": "req_test"}},
                {
                    "choices": [],
                    "x_groq": {
                        "id": "req_test",
                        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                    },
                },
            ],
        ),
        (
            "gemini",
            "v1beta/models/gemini-2.5-flash:generateContent",
            "gemini-2.5-flash",
            {"usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10}},
            [{"usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 10}}],
        ),
    ],
    ids=["anthropic", "openai-responses", "openai-chat", "openai-compatible", "groq", "gemini"],
)
async def test_raw_proxy_records_usage_and_budget_cost(
    store: SqlAlchemyStore, provider, path, model, response, events, stream
):
    endpoint = _create_endpoint(store, "test", provider)
    # Only Gemini names the model in the path.
    body = {} if model in path else {"model": model}
    request = create_mock_request(cached_body=body)
    request.url.query = ""
    chunks = [f"data: {json.dumps(event)}\n\n".encode() for event in events]
    content_type = "text/event-stream" if stream else "application/json"
    upstream = MagicMock(
        headers={"Content-Type": content_type}, json=AsyncMock(return_value=response)
    )
    upstream.content.__aiter__.return_value = chunks

    with (
        patch(
            "mlflow.gateway.providers.utils._aiohttp_post",
            return_value=contextlib.nullcontext(upstream),
        ) as post,
        patch(
            "mlflow.gateway.budget.calculate_cost_by_model_and_token_usage",
            return_value={CostKey.TOTAL_COST: 1.8},
        ) as calculate_cost,
        patch.object(get_budget_tracker(), "record_cost", return_value=[]) as record_cost,
    ):
        result = await raw_proxy(endpoint.name, path, request)
        if stream:
            assert [chunk async for chunk in result.body_iterator] == chunks
        else:
            assert result == response

    post.assert_called_once()
    calculate_cost.assert_called_once()
    record_cost.assert_called_once_with(
        1.8, workspace=None, endpoint_id=endpoint.endpoint_id, username=None
    )
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert trace.info.state == TraceState.OK
    [root, provider_span] = trace.data.spans
    assert root.name == "gateway/test"
    # The endpoint is configured with model "m", but the raw proxy calls the requested one.
    assert provider_span.attributes[SpanAttributeKey.MODEL] == model
    usage = provider_span.attributes[SpanAttributeKey.CHAT_USAGE]
    assert usage == {
        TokenUsageKey.INPUT_TOKENS: 20,
        TokenUsageKey.OUTPUT_TOKENS: 10,
        TokenUsageKey.TOTAL_TOKENS: 30,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "path", "query", "body", "expected_model"),
    [
        (
            "openai",
            "v1/responses",
            "metadata=/models/unpriced:generateContent",
            {"model": "gpt-5-mini"},
            "gpt-5-mini",
        ),
        (
            "openai",
            "v1/responses#/models/unpriced:generateContent",
            "",
            {"model": "gpt-5-mini"},
            "gpt-5-mini",
        ),
        (
            "gemini",
            "v1beta/models/gemini-2.5-flash:streamGenerateContent",
            "alt=sse&x=/models/unpriced:generateContent",
            {},
            "gemini-2.5-flash",
        ),
    ],
    ids=["query", "fragment", "gemini-query"],
)
async def test_raw_proxy_ignores_model_in_query_and_fragment(
    store: SqlAlchemyStore, provider, path, query, body, expected_model
):
    endpoint = _create_endpoint(store, "test", provider)
    request = create_mock_request(cached_body=body)
    request.url.query = query
    upstream = MagicMock(
        headers={"Content-Type": "application/json"}, json=AsyncMock(return_value={"ok": True})
    )

    with patch(
        "mlflow.gateway.providers.utils._aiohttp_post",
        return_value=contextlib.nullcontext(upstream),
    ) as post:
        assert await raw_proxy(endpoint.name, path, request) == {"ok": True}

    post.assert_called_once()
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    [_, provider_span] = trace.data.spans
    assert provider_span.attributes[SpanAttributeKey.MODEL] == expected_model


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path",
    [
        "v1beta/models/gemini%2D2.5-pro:generateContent",
        "v1beta/models/gemini-2.5-pro%3AgenerateContent",
        "v1beta/models/gemini-2.5\t-pro:generateContent",
    ],
    ids=["encoded-model", "encoded-colon", "tab"],
)
async def test_raw_proxy_records_gemini_model_the_upstream_receives(store: SqlAlchemyStore, path):
    endpoint = _create_endpoint(store, "test", "gemini")
    request = create_mock_request(cached_body={})
    request.url.query = ""
    upstream = MagicMock(
        headers={"Content-Type": "application/json"}, json=AsyncMock(return_value={"ok": True})
    )

    with patch(
        "mlflow.gateway.providers.utils._aiohttp_post",
        return_value=contextlib.nullcontext(upstream),
    ) as post:
        assert await raw_proxy(endpoint.name, path, request) == {"ok": True}

    [_, base_url, sent_path, _] = post.call_args.args
    sent_url = yarl.URL(append_to_uri_path(base_url, sent_path))
    assert sent_url.raw_path.endswith("/models/gemini-2.5-pro:generateContent")
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    [_, provider_span] = trace.data.spans
    assert provider_span.attributes[SpanAttributeKey.MODEL] == "gemini-2.5-pro"


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [[{"usage": {}}], {"usage": "none"}, {"usage": [1]}])
async def test_raw_proxy_returns_response_with_unknown_usage_format(
    store: SqlAlchemyStore, response
):
    endpoint = _create_endpoint(store, "test", "openai")
    request = create_mock_request(cached_body={"model": "gpt-4o"})
    request.url.query = ""

    with patch.object(OpenAIProvider, "_proxy", return_value=response) as proxy:
        assert await raw_proxy(endpoint.name, "v1/other", request) == response

    proxy.assert_awaited_once()
    [trace] = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert trace.info.state == TraceState.OK
    assert trace.info.token_usage is None


@pytest.mark.asyncio
async def test_raw_proxy_forwards_non_object_body(store: SqlAlchemyStore):
    endpoint = _create_endpoint(store, "test", "openai")
    request = create_mock_request()
    request.json = AsyncMock(return_value=[1])
    request.url.query = ""

    with patch.object(OpenAIProvider, "_proxy", return_value={"ok": True}) as proxy:
        assert await raw_proxy(endpoint.name, "v1/other", request) == {"ok": True}
        proxy.side_effect = HTTPException(status_code=400, detail="body must be an object")
        with pytest.raises(HTTPException, match="body must be an object") as exc:
            await raw_proxy(endpoint.name, "v1/other", request)

    assert exc.value.status_code == 400
    assert [call.args[1] for call in proxy.await_args_list] == [[1], [1]]


@pytest.mark.asyncio
async def test_guardrail_spans_created_when_usage_tracking_on(store: SqlAlchemyStore):
    endpoint_name = "ep-guardrail-tracing"
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")

    secret = store.create_gateway_secret(
        secret_name=f"key-{endpoint_name}",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name=f"model-{endpoint_name}",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
        usage_tracking=True,
        experiment_id=experiment_id,
    )
    _setup_db_guardrail(store, endpoint_name, "BEFORE", "VALIDATION", name="safety-check")

    mock_response = _make_guardrail_chat_response("Safe response")
    mock_request = _make_guardrail_mock_request({
        "messages": [{"role": "user", "content": "hello"}]
    })
    passing_scorer = _SimpleScorer(passing=True)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=passing_scorer),
        patch(
            "mlflow.gateway.providers.openai.OpenAIProvider.chat",
            AsyncMock(return_value=mock_response),
        ),
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.choices[0].message.content == "Safe response"

    traces = TracingClient().search_traces(locations=[experiment_id])
    assert len(traces) == 1

    span_map = {s.name: s for s in traces[0].data.spans}
    assert "guardrail/safety-check" in span_map
    assert "judge" in span_map

    gspan = span_map["guardrail/safety-check"]
    jspan = span_map["judge"]
    assert gspan.span_type == SpanType.GUARDRAIL
    assert jspan.span_type == SpanType.EVALUATOR
    assert jspan.outputs["passed"] is True
    assert jspan.parent_id == gspan.span_id


@pytest.mark.asyncio
async def test_embeddings_guardrail_spans_follow_exclude_content(store: SqlAlchemyStore):
    endpoint_name = "ep-embed-guardrail-redacted"
    experiment_id = store.create_experiment(f"gateway/{endpoint_name}")
    secret = store.create_gateway_secret(
        secret_name=f"key-{endpoint_name}",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name=f"model-{endpoint_name}",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-3-small",
    )
    store.create_gateway_endpoint(
        name=endpoint_name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
        usage_tracking=True,
        exclude_content=True,
        experiment_id=experiment_id,
    )
    _setup_db_guardrail(store, endpoint_name, "BEFORE", "VALIDATION", name="safety-check")

    mock_request = create_mock_request()
    mock_request.json = AsyncMock(
        return_value={"model": endpoint_name, "input": "SECRET embedding input"}
    )
    mock_response = {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "text-embedding-3-small",
        "usage": {"prompt_tokens": 5, "total_tokens": 5},
    }
    with (
        patch(
            "mlflow.genai.scorers.base.Scorer.model_validate",
            return_value=_SimpleScorer(passing=True),
        ),
        mock.patch("mlflow.gateway.providers.openai.send_request", return_value=mock_response),
    ):
        await openai_passthrough_embeddings(mock_request)

    # The guardrail runs inside the gateway trace instead of starting its own trace, so
    # its spans are redacted along with the rest of the gateway call.
    [trace] = TracingClient().search_traces(locations=[experiment_id])
    assert trace.info.trace_metadata[TraceMetadataKey.GATEWAY_EXCLUDE_CONTENT] == "true"
    assert "SECRET" not in trace.to_json()
    span_map = {s.name: s for s in trace.data.spans}
    [root] = [s for s in trace.data.spans if s.parent_id is None]
    assert span_map["guardrail/safety-check"].parent_id == root.span_id
    assert span_map["judge"].parent_id == span_map["guardrail/safety-check"].span_id


def _setup_embeddings_guardrail_endpoint(
    store: SqlAlchemyStore,
    name: str,
    stage: str,
    action: str = "VALIDATION",
    action_endpoint_name: str | None = None,
):
    secret = store.create_gateway_secret(
        secret_name=f"key-{name}",
        secret_value={"api_key": "sk-test"},
        provider="openai",
    )
    model_def = store.create_gateway_model_definition(
        name=f"model-{name}",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="text-embedding-3-small",
    )
    endpoint = store.create_gateway_endpoint(
        name=name,
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
    )
    _setup_db_guardrail(store, name, stage, action, action_endpoint_name=action_endpoint_name)
    return endpoint


_EMBEDDINGS_RESPONSE = {
    "object": "list",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    "model": "text-embedding-3-small",
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}


@pytest.mark.asyncio
async def test_invocations_embeddings_pre_llm_guardrail_blocks(store: SqlAlchemyStore):
    endpoint = _setup_embeddings_guardrail_endpoint(store, "ep-embed-pre-block", "BEFORE")
    mock_request = _make_guardrail_mock_request({"input": "bad input"})
    blocking_scorer = _SimpleScorer(passing=False)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=blocking_scorer),
        mock.patch(
            "mlflow.gateway.providers.openai.send_request", return_value=_EMBEDDINGS_RESPONSE
        ) as mock_send,
        pytest.raises(HTTPException, match="400") as exc_info,
    ):
        await invocations(endpoint.name, mock_request)

    assert exc_info.value.status_code == 400
    assert blocking_scorer.call_count == 1
    mock_send.assert_not_called()


@pytest.mark.asyncio
async def test_invocations_embeddings_pre_llm_guardrail_passes(store: SqlAlchemyStore):
    endpoint = _setup_embeddings_guardrail_endpoint(store, "ep-embed-pre-pass", "BEFORE")
    mock_request = _make_guardrail_mock_request({"input": "hello", "dimensions": 3})
    passing_scorer = _SimpleScorer(passing=True)

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=passing_scorer),
        mock.patch(
            "mlflow.gateway.providers.openai.send_request", return_value=_EMBEDDINGS_RESPONSE
        ) as mock_send,
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.data[0].embedding == [0.1, 0.2, 0.3]
    assert passing_scorer.call_count == 1
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["payload"]["input"] == "hello"
    assert mock_send.call_args.kwargs["payload"]["dimensions"] == 3


@pytest.mark.asyncio
async def test_invocations_embeddings_pre_llm_sanitize_rewrites_request(store: SqlAlchemyStore):
    sanitizer = _setup_guardrail_endpoint(store, "ep-embed-sanitizer")
    endpoint = _setup_embeddings_guardrail_endpoint(
        store,
        "ep-embed-sanitize",
        "BEFORE",
        action="SANITIZATION",
        action_endpoint_name=sanitizer.name,
    )
    mock_request = _make_guardrail_mock_request({"input": "bad input", "dimensions": 3})
    failing_scorer = _SimpleScorer(passing=False)
    sanitized_body = {"input": "cleaned input", "dimensions": 3}
    mock_sanitize = AsyncMock(
        return_value={"choices": [{"message": {"content": json.dumps(sanitized_body)}}]}
    )

    with (
        patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=failing_scorer),
        patch("mlflow.gateway.guardrails.send_request", mock_sanitize),
        mock.patch(
            "mlflow.gateway.providers.openai.send_request", return_value=_EMBEDDINGS_RESPONSE
        ) as mock_send,
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.data[0].embedding == [0.1, 0.2, 0.3]
    assert failing_scorer.call_count == 1
    mock_sanitize.assert_called_once()
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["payload"]["input"] == "cleaned input"
    assert mock_send.call_args.kwargs["payload"]["dimensions"] == 3


@pytest.mark.asyncio
async def test_invocations_embeddings_skips_post_llm_guardrails(store: SqlAlchemyStore):
    endpoint = _setup_embeddings_guardrail_endpoint(store, "ep-embed-post", "AFTER")
    mock_request = _make_guardrail_mock_request({"input": "hello"})
    blocking_scorer = _SimpleScorer(passing=False)

    with (
        patch(
            "mlflow.genai.scorers.base.Scorer.model_validate", return_value=blocking_scorer
        ) as mock_validate,
        mock.patch(
            "mlflow.gateway.providers.openai.send_request", return_value=_EMBEDDINGS_RESPONSE
        ) as mock_send,
    ):
        response = await invocations(endpoint.name, mock_request)

    assert response.data[0].embedding == [0.1, 0.2, 0.3]
    # The guardrail was loaded, so a zero call count means it was skipped, not missing.
    mock_validate.assert_called_once()
    assert blocking_scorer.call_count == 0
    mock_send.assert_called_once()


# ==================== Per-user budget: username derivation ====================


def test_get_request_username_reads_username():
    req = SimpleNamespace(state=SimpleNamespace(username="alice@example.com"))
    assert _get_request_username(req) == "alice@example.com"

    req_no_user = SimpleNamespace(state=SimpleNamespace())
    assert _get_request_username(req_no_user) is None


def test_invocations_passes_username_to_budget_enforcement(store: SqlAlchemyStore):
    app = FastAPI()
    app.include_router(gateway_router)

    @app.middleware("http")
    async def _set_username(request, call_next):
        request.state.username = "alice@example.com"
        return await call_next(request)

    mock_endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-endpoint", models=[]
    )
    mock_response = chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hi!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )

    async def _mock_chat(payload):
        return mock_response

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit") as mock_check,
        patch("mlflow.server.gateway_api.make_budget_on_complete") as mock_on_complete,
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name"
        ) as mock_create_provider,
    ):
        mock_provider = MagicMock()
        mock_provider.chat = _mock_chat
        mock_create_provider.return_value = (mock_provider, mock_endpoint_config)

        client = TestClient(app)
        response = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    mock_check.assert_called_once()
    assert mock_check.call_args.kwargs["username"] == "alice@example.com"
    mock_on_complete.assert_called()
    assert mock_on_complete.call_args.kwargs["username"] == "alice@example.com"
    assert mock_on_complete.call_args.kwargs["endpoint_id"] == "test-endpoint-id"


# ==================== Budget enforcement: gateway caller ====================


def _hi_response():
    return chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hi!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


@contextlib.contextmanager
def _chat_completions_client(store, endpoint_config):
    """
    A test client for the chat completions route. A mock provider answers each request, and
    each request comes from the user alice@example.com.
    """
    app = FastAPI()
    app.include_router(gateway_router)

    @app.middleware("http")
    async def _set_username(request, call_next):
        request.state.username = "alice@example.com"
        return await call_next(request)

    async def _mock_chat(payload):
        return _hi_response()

    mock_provider = MagicMock()
    mock_provider.chat = _mock_chat
    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        yield TestClient(app)


def _post_chat(client, caller=None):
    return client.post(
        "/gateway/mlflow/v1/chat/completions",
        json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        headers={"X-MLflow-Gateway-Caller": caller} if caller else {},
    )


def test_invocations_passes_caller_and_trace_metadata_to_budget_enforcement(
    store: SqlAlchemyStore,
):
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="test-endpoint-id", endpoint_name="my-endpoint", models=[]
    )
    with (
        _chat_completions_client(store, endpoint_config) as client,
        patch("mlflow.server.gateway_api.check_budget_limit") as mock_check,
    ):
        response = _post_chat(client, caller="judge")

    assert response.status_code == 200
    check_kwargs = mock_check.call_args.kwargs
    assert check_kwargs["request_headers"]["x-mlflow-gateway-caller"] == "judge"
    assert check_kwargs["metadata"][TraceMetadataKey.AUTH_USERNAME] == "alice@example.com"


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([0.995, 0.005], [0.995, 0.005]),
        ([0.001, 0.003], [0.25, 0.75]),
        ([1, 3], [0.25, 0.75]),
        ([1e308, 1e308], [0.5, 0.5]),
        ([1e-300, 3e-300], [0.25, 0.75]),
        ([1e-50, 1], [1e-50, 1]),
        ([0, 1], [0, 1]),
    ],
)
def test_create_provider_preserves_traffic_weights(weights, expected):
    models = [_make_model_config(model_name=f"model-{i}") for i in range(len(weights))]
    for model, weight in zip(models, weights):
        model.weight = weight
    config = GatewayEndpointConfig(
        endpoint_id="test",
        endpoint_name="traffic-split",
        models=models,
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
    )
    provider = _create_provider(config, EndpointType.LLM_V1_CHAT)
    np.testing.assert_allclose(provider._weights, expected, rtol=1e-14, atol=0)
    assert provider._get_provider() in provider._providers


@pytest.mark.parametrize(
    "weights",
    [[0, 0], [-1, 2], [float("inf"), 1], [-float("inf"), 1], [float("nan"), 1]],
)
def test_create_provider_rejects_invalid_traffic_weights(weights):
    models = [_make_model_config(model_name=f"model-{i}") for i in range(len(weights))]
    for model, weight in zip(models, weights):
        model.weight = weight
    config = GatewayEndpointConfig(
        endpoint_id="test",
        endpoint_name="traffic-split",
        models=models,
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
    )
    with pytest.raises(MlflowException, match="finite, non-negative.*positive total") as exc:
        _create_provider(config, EndpointType.LLM_V1_CHAT)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
