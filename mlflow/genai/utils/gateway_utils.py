from __future__ import annotations

import base64
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import requests

from mlflow.environment_variables import MLFLOW_GATEWAY_URI
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import (
    MLFLOW_GATEWAY_CALLER_HEADER,
    MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER,
    GatewayCaller,
)
from mlflow.tracking import get_tracking_uri
from mlflow.utils.credentials import read_mlflow_creds
from mlflow.utils.uri import append_to_uri_path, is_http_uri

# Set while the MLflow server runs a judge in-process (e.g. a gateway guardrail), where the
# tracking URI is the backend store (e.g. sqlite://) and cannot be used to reach the gateway.
_server_gateway_uri: ContextVar[str | None] = ContextVar("_server_gateway_uri", default=None)

# Credential headers of the request the server is handling, presented on calls to
# ``_server_gateway_uri`` so that they run as that request's caller.
_server_gateway_auth_headers: ContextVar[dict[str, str] | None] = ContextVar(
    "_server_gateway_auth_headers", default=None
)

# Number of guardrail judges above the calls made in this context, which the server uses to stop
# guardrails whose judges call each other's endpoints in a cycle.
_guardrail_depth: ContextVar[int | None] = ContextVar("_guardrail_depth", default=None)

# The built-in feature that owns the LLM calls made in this context. Features set it around the
# calls themselves rather than at their entry point, because they fan calls out to worker threads,
# and a new thread does not inherit context variables.
_gateway_caller: ContextVar[GatewayCaller | None] = ContextVar("_gateway_caller", default=None)


class _PreserveAuthorizationHeaderAuth(requests.auth.AuthBase):
    """Prevent Requests from replacing the selected Authorization header with .netrc auth."""

    def __call__(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        return request


PRESERVE_AUTHORIZATION_HEADER_AUTH = _PreserveAuthorizationHeaderAuth()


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
    auth_headers = _build_auth_headers() or get_server_gateway_auth_headers()
    extra_headers = {**auth_headers, **get_gateway_caller_headers()}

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


def get_server_gateway_auth_headers() -> dict[str, str]:
    """
    The credential headers set by ``server_gateway_uri``, or an empty dict when the gateway call
    does not go to that server.
    """
    auth_headers = _server_gateway_auth_headers.get()
    # MLFLOW_GATEWAY_URI overrides the server's own address, and may name another host.
    if auth_headers is None or MLFLOW_GATEWAY_URI.get() or not _server_gateway_uri.get():
        return {}
    # HTTP sessions are shared between callers and keep the cookies that an auth app sets. An
    # explicit Cookie header, even an empty one, stops one caller's cookies from being sent on
    # another caller's request.
    return {"cookie": "", **auth_headers}


def get_server_gateway_request_auth() -> requests.auth.AuthBase | None:
    """
    The ``auth`` for a ``requests`` call to the gateway. Without it, a ``.netrc`` entry for the
    server's own address replaces the ``Authorization`` set by ``server_gateway_uri``.
    """
    return PRESERVE_AUTHORIZATION_HEADER_AUTH if get_server_gateway_auth_headers() else None


@contextmanager
def server_gateway_uri(
    uri: str | None,
    auth_headers: dict[str, str] | None = None,
    guardrail_depth: int | None = None,
):
    """
    Route ``gateway:/`` model calls made in this context to the MLflow server at ``uri``.

    Args:
        uri: URL at which the server reaches itself.
        auth_headers: Credential headers (lowercase names) of the request being handled. Calls to
            ``uri`` present them unless the server has MLflow credentials of its own.
        guardrail_depth: Guardrail nesting depth sent on the calls, when they are made by a
            guardrail judge.
    """
    uri_token = _server_gateway_uri.set(uri)
    headers_token = _server_gateway_auth_headers.set(auth_headers)
    depth_token = _guardrail_depth.set(guardrail_depth)
    try:
        yield
    finally:
        _guardrail_depth.reset(depth_token)
        _server_gateway_auth_headers.reset(headers_token)
        _server_gateway_uri.reset(uri_token)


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
    """
    The caller header for the feature set by ``gateway_caller``, or for ``default``, and the
    guardrail depth set by ``server_gateway_uri``.
    """
    headers = {}
    if caller := _gateway_caller.get() or default:
        headers[MLFLOW_GATEWAY_CALLER_HEADER] = caller.value
    if (depth := _guardrail_depth.get()) is not None:
        headers[MLFLOW_GATEWAY_GUARDRAIL_DEPTH_HEADER] = str(depth)
    return headers
