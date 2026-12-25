from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from mlflow.environment_variables import MLFLOW_GATEWAY_URI
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import MLFLOW_GATEWAY_CALLER_HEADER, GatewayCaller
from mlflow.tracking import get_tracking_uri
from mlflow.utils.credentials import read_mlflow_creds
from mlflow.utils.uri import append_to_uri_path, is_http_uri

# Set while the MLflow server runs a judge in-process (e.g. a gateway guardrail), where the
# tracking URI is the backend store (e.g. sqlite://) and cannot be used to reach the gateway.
_server_gateway_uri: ContextVar[str | None] = ContextVar("_server_gateway_uri", default=None)

# The built-in feature that owns the LLM calls made in this context. Features set it around the
# calls themselves rather than at their entry point, because they fan calls out to worker threads,
# and a new thread does not inherit context variables.
_gateway_caller: ContextVar[GatewayCaller | None] = ContextVar("_gateway_caller", default=None)


@dataclass
class GatewayConfig:
    """Generic gateway endpoint configuration for direct HTTP calls."""

    api_base: str
    endpoint_name: str
    extra_headers: dict[str, str] | None


@dataclass
class GatewayLiteLLMConfig:
    """Gateway configuration with LiteLLM-specific fields (api_key, model format)."""

    api_base: str
    api_key: str
    model: str
    extra_headers: dict[str, str] | None


def get_gateway_config(endpoint_name: str) -> GatewayConfig:
    """
    Get the gateway configuration for invoking an MLflow Gateway endpoint directly.

    This is the generic version that returns the raw gateway config without
    LiteLLM-specific fields. Use this for direct HTTP calls to the gateway.

    Args:
        endpoint_name: The name of the gateway endpoint (e.g., "chat" from "gateway:/chat").

    Returns:
        A GatewayConfig with api_base, endpoint_name, and extra_headers.

    Raises:
        MlflowException: If the gateway URI is not a valid HTTP(S) URL.
    """
    gateway_uri = _resolve_gateway_uri()
    extra_headers = {**(_build_auth_headers() or {}), **get_gateway_caller_headers()}

    return GatewayConfig(
        api_base=append_to_uri_path(gateway_uri, "gateway/mlflow/v1/"),
        endpoint_name=endpoint_name,
        extra_headers=extra_headers or None,
    )


def get_gateway_litellm_config(endpoint_name: str) -> GatewayLiteLLMConfig:
    """
    Get the LiteLLM configuration for invoking an MLflow Gateway endpoint.

    Wraps ``get_gateway_config`` with LiteLLM-specific fields: a dummy api_key
    (required by LiteLLM) and an ``openai/`` model prefix (LiteLLM routing format).

    Args:
        endpoint_name: The name of the gateway endpoint (e.g., "chat" from "gateway:/chat").

    Returns:
        A GatewayLiteLLMConfig with api_base, api_key, model, and extra_headers
        configured for LiteLLM.

    Raises:
        MlflowException: If the gateway URI is not a valid HTTP(S) URL.
    """
    config = get_gateway_config(endpoint_name)

    return GatewayLiteLLMConfig(
        api_base=config.api_base,
        # Static dummy key to satisfy LiteLLM's requirement for a non-empty api_key.
        api_key="mlflow-gateway-auth",
        # Use openai/ prefix for LiteLLM to use OpenAI-compatible format.
        # LiteLLM strips the prefix, so gateway receives endpoint_name as the model.
        model=f"openai/{endpoint_name}",
        extra_headers=config.extra_headers,
    )


def _resolve_gateway_uri() -> str:
    """Resolve the gateway URI from environment or tracking URI."""
    # MLFLOW_GATEWAY_URI takes precedence over tracking URI for gateway routing.
    # This is needed for async job workers: the job infrastructure passes the HTTP
    # tracking URI (e.g., http://127.0.0.1:5000) to workers, but _get_tracking_store()
    # overwrites MLFLOW_TRACKING_URI with the backend store URI (e.g., sqlite://).
    # Job workers set MLFLOW_GATEWAY_URI to preserve the HTTP URI for gateway calls.
    gateway_uri = MLFLOW_GATEWAY_URI.get() or _server_gateway_uri.get() or get_tracking_uri()

    if not is_http_uri(gateway_uri):
        raise MlflowException(
            f"Gateway provider requires an HTTP(S) tracking URI, but got: '{gateway_uri}'. "
            "The gateway provider routes requests through the MLflow tracking server. "
            "Please set MLFLOW_TRACKING_URI to a valid HTTP(S) URL "
            "(e.g., 'http://localhost:5000' or 'https://your-mlflow-server.com'). "
            "On Databricks, use a 'databricks:/<endpoint-name>' model instead of 'gateway:/'."
        )

    return gateway_uri


def _build_auth_headers() -> dict[str, str] | None:
    """Build authentication headers from MLflow credentials if available."""
    creds = read_mlflow_creds()
    if creds.username and creds.password:
        encoded = base64.b64encode(f"{creds.username}:{creds.password}".encode()).decode("ascii")
        return {"Authorization": f"Basic {encoded}"}
    return None


@contextmanager
def server_gateway_uri(uri: str | None):
    """Route ``gateway:/`` model calls made in this context to the MLflow server at ``uri``."""
    token = _server_gateway_uri.set(uri)
    try:
        yield
    finally:
        _server_gateway_uri.reset(token)


@contextmanager
def gateway_caller(caller: GatewayCaller | None):
    """
    Attribute ``gateway:/`` model calls made in this context to a built-in MLflow feature.

    The gateway records the caller on each trace, which is what breaks gateway usage down by
    feature. ``None`` leaves the current attribution unchanged.
    """
    if caller is None:
        yield
        return
    token = _gateway_caller.set(caller)
    try:
        yield
    finally:
        _gateway_caller.reset(token)


def get_gateway_caller_headers(default: GatewayCaller | None = None) -> dict[str, str]:
    """The caller header for the feature set by ``gateway_caller``, or for ``default``."""
    if caller := _gateway_caller.get() or default:
        return {MLFLOW_GATEWAY_CALLER_HEADER: caller.value}
    return {}
