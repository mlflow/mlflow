"""
Vertex AI provider for MLflow AI Gateway.

Extends the Gemini provider to use Vertex AI endpoints with Google Cloud
authentication (Application Default Credentials or service account JSON).

Three model types are supported:

- **Google models** (gemini-*, medlm-*, text-embedding-*, etc.):
  Gemini API format with :generateContent/:streamGenerateContent endpoints.

- **Anthropic Claude models** (claude-*):
  Anthropic Messages API format with :rawPredict/:streamRawPredict endpoints,
  routed through publishers/anthropic.

- **OpenAI-compatible MaaS models** (Meta/Llama, Mistral, DeepSeek,
  AI21 Jamba, xAI Grok, Qwen, etc.):
  OpenAI Chat Completions format via the shared /endpoints/openapi endpoint.
"""

import json
from enum import Enum
from pathlib import Path
from typing import Any, AsyncIterable

from mlflow.gateway.config import EndpointConfig, VertexAIConfig
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.anthropic import AnthropicAdapter, AnthropicProvider
from mlflow.gateway.providers.base import (
    BaseProvider,
    PassthroughAction,
    ProviderAdapter,
    _drop_client_auth_headers,
)
from mlflow.gateway.providers.gemini import GeminiAdapter, GeminiProvider
from mlflow.gateway.providers.openai_compatible import OpenAICompatibleProvider
from mlflow.gateway.providers.utils import send_proxy_request, send_request, send_stream_request
from mlflow.tracing.constant import SpanAttributeKey

_DEFAULT_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

# Version string required by Vertex AI for Anthropic models
_VERTEX_ANTHROPIC_VERSION = "vertex-2023-10-16"

# No-slash model name prefixes that belong to the MaaS (OpenAI-compatible) type
# rather than the Google (Gemini API) type.
_MAAS_PREFIXES = ("mistral", "codestral", "jamba")

# Locations that span several regions instead of naming one. They are served from a
# dedicated host rather than the "{location}-" prefixed regional one.
_MULTI_REGION_LOCATIONS = frozenset({"eu", "us"})


def _get_vertex_ai_host(location: str) -> str:
    """Return the Vertex AI API host serving ``location``.

    Vertex AI exposes three host shapes:

    - global:       https://aiplatform.googleapis.com
    - multi-region: https://aiplatform.{eu,us}.rep.googleapis.com
    - regional:     https://{location}-aiplatform.googleapis.com

    https://docs.cloud.google.com/vertex-ai/docs/general/googleapi-access-methods#regional-global-endpoints
    """
    if location == "global":
        return "https://aiplatform.googleapis.com"
    if location in _MULTI_REGION_LOCATIONS:
        return f"https://aiplatform.{location}.rep.googleapis.com"
    return f"https://{location}-aiplatform.googleapis.com"


def _strip_function_call_ids(gemini_payload: dict[str, Any]) -> dict[str, Any]:
    """Remove ``id`` from functionCall/functionResponse parts of a Gemini request body.

    The shared GeminiAdapter targets the Developer Gemini API
    (generativelanguage.googleapis.com), which uses ``functionCall``/``functionResponse``
    ``id`` to correlate parallel tool calls. Vertex AI's generateContent proto rejects
    that field with ``400 INVALID_ARGUMENT`` at ``contents[].parts[].function_call.id``,
    so strip it while leaving ``name`` and ``thoughtSignature`` intact. Mutates and
    returns ``gemini_payload``.
    """
    for content in gemini_payload.get("contents") or []:
        for part in content.get("parts") or []:
            if function_call := part.get("functionCall"):
                function_call.pop("id", None)
            if function_response := part.get("functionResponse"):
                function_response.pop("id", None)
    return gemini_payload


def _filter_anthropic_betas(headers: dict[str, str], allowed: list[str]) -> dict[str, str]:
    """Keep only ``allowed`` values in the ``anthropic-beta`` header, dropping it if none remain."""
    filtered = {}
    for name, value in headers.items():
        if name.lower() != "anthropic-beta":
            filtered[name] = value
            continue
        if kept := [beta for beta in map(str.strip, value.split(",")) if beta in allowed]:
            filtered[name] = ",".join(kept)
    return filtered


class _VertexGeminiAdapter(GeminiAdapter):
    """GeminiAdapter for Gemini models on Vertex AI, which strips the Vertex-illegal
    ``functionCall``/``functionResponse`` ``id`` from the translated request.
    """

    @classmethod
    def chat_to_model(cls, payload, config):
        return _strip_function_call_ids(super().chat_to_model(payload, config))


def _classify_model(model_name: str) -> str:
    """Return the model type for a Vertex AI model name: 'gemini', 'claude', or 'maas'."""
    name = model_name.lower()
    if name.startswith("claude"):
        return "claude"
    if "/" in name or name.startswith(_MAAS_PREFIXES) or name.endswith("-maas"):
        return "maas"
    return "gemini"


class _VertexAIClaudeAdapter(AnthropicAdapter):
    """AnthropicAdapter for Claude on Vertex AI.

    Adds ``anthropic_version`` and drops ``model`` from the body, like
    ``AmazonBedrockAnthropicAdapter`` does for Bedrock, so callers that format
    through ``adapter_class`` alone still get a Vertex-valid payload.
    """

    @classmethod
    def _apply_vertex_fields(cls, payload: dict[str, Any]) -> dict[str, Any]:
        payload.pop("model", None)
        payload["anthropic_version"] = _VERTEX_ANTHROPIC_VERSION
        return payload

    @classmethod
    def chat_to_model(cls, payload: dict[str, Any], config) -> dict[str, Any]:
        return cls._apply_vertex_fields(super().chat_to_model(payload, config))

    # No `chat_streaming_to_model` override: `AnthropicAdapter.chat_streaming_to_model`
    # delegates to `cls.chat_to_model`, which already applies the Vertex fields above.
    # Overriding it here too would apply them twice.


class _VertexAIClaudeProvider(AnthropicProvider):
    """AnthropicProvider adapted for Claude models hosted on Vertex AI.

    Uses Vertex AI Bearer-token auth and :rawPredict/:streamRawPredict endpoints
    instead of the standard Anthropic API key and /messages endpoint.
    """

    DISPLAY_NAME = "Vertex AI"
    CONFIG_TYPE = VertexAIConfig

    def __init__(
        self,
        config: EndpointConfig,
        vertex_config: VertexAIConfig,
        get_credentials_fn,
        enable_tracing: bool = False,
    ):
        # Call BaseProvider.__init__ directly — AnthropicProvider.__init__ would reject
        # VertexAIConfig since it expects AnthropicConfig.
        BaseProvider.__init__(self, config, enable_tracing=enable_tracing)
        self.vertex_config = vertex_config
        self._get_creds = get_credentials_fn

    @property
    def headers(self) -> dict[str, str]:
        creds = self._get_creds()
        return {"Authorization": f"Bearer {creds.token}"}

    @property
    def base_url(self) -> str:
        project = self.vertex_config.vertex_project
        location = self.vertex_config.vertex_location or "global"
        host = _get_vertex_ai_host(location)
        path = f"/v1/projects/{project}/locations/{location}/publishers/anthropic/models"
        return f"{host}{path}"

    def _get_headers(
        self,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        # AnthropicProvider keeps a credential agent's own auth header in place of the
        # server key. A client's Anthropic credential is never valid on Vertex, and Google
        # rejects a request carrying two Authorization headers, so always drop it.
        if headers:
            headers = _drop_client_auth_headers(headers)
        # Vertex validates `anthropic-beta` against the betas it supports and rejects the
        # whole request on a value it does not know, where the Anthropic API ignores it.
        # The endpoint config decides which client betas get through.
        if headers and (allowed := self.vertex_config.vertex_anthropic_betas) is not None:
            headers = _filter_anthropic_betas(headers, allowed)
        return super()._get_headers(payload, headers)

    def get_endpoint_url(self, route_type: str) -> str:
        if route_type == "llm/v1/chat":
            return f"{self.base_url}/{self.config.model.name}:rawPredict"
        raise ValueError(f"Unsupported route type for Vertex AI Claude: {route_type}")

    def _get_chat_path(self) -> str:
        return f"{self.config.model.name}:rawPredict"

    def _get_chat_stream_path(self) -> str:
        return f"{self.config.model.name}:streamRawPredict"

    @property
    def adapter_class(self) -> type[ProviderAdapter]:
        return _VertexAIClaudeAdapter

    def _prepare_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Still needed: `_chat`/`_chat_stream` format via `AnthropicAdapter` directly,
        # not `self.adapter_class`.
        return _VertexAIClaudeAdapter._apply_vertex_fields(payload)

    def _get_passthrough_path(self, payload: dict[str, Any]) -> str:
        return self._get_chat_stream_path() if payload.get("stream") else self._get_chat_path()

    async def _passthrough(
        self,
        action: PassthroughAction,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        # AnthropicProvider._passthrough posts to base_url + "messages" with the model in the
        # body. Vertex addresses the model in the URL (:rawPredict / :streamRawPredict) and
        # takes `anthropic_version` in the body instead, so reuse the hooks `_chat` uses.
        self._validate_passthrough_action(action)
        payload = self._prepare_payload(payload)
        request_headers = self._get_headers(payload, headers)
        path = self._get_passthrough_path(payload)

        if payload.get("stream"):
            stream = send_stream_request(
                headers=request_headers,
                base_url=self.base_url,
                path=path,
                payload=payload,
            )
            return self._stream_passthrough_with_usage(stream)
        return await send_request(
            headers=request_headers,
            base_url=self.base_url,
            path=path,
            payload=payload,
        )

    async def _proxy(
        self,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        # Vertex exposes Claude only through the Messages API, at a per-model
        # :rawPredict / :streamRawPredict path, so the caller's path cannot be appended to
        # base_url the way AnthropicProvider._proxy does. Accept the Anthropic API path and
        # pick the streaming variant from the body.
        if path.split("?", 1)[0].strip("/") not in ("v1/messages", "messages"):
            raise AIGatewayException(
                status_code=501,
                detail=(
                    f"The proxy path '{path}' is not supported for {self.config.model.name} on "
                    "Vertex AI, which only exposes the Messages API. Use 'v1/messages'."
                ),
            )
        payload = self._prepare_payload(payload)
        gen = send_proxy_request(
            self._get_headers(payload, headers),
            self.base_url,
            self._get_passthrough_path(payload),
            payload,
        )
        meta = await gen.__anext__()
        if meta["is_streaming"]:
            return self._stream_passthrough_with_usage(gen)
        body = await gen.__anext__()
        await gen.aclose()
        return body


class _VertexAIMaaSProvider(OpenAICompatibleProvider):
    """OpenAICompatibleProvider adapted for MaaS models hosted on Vertex AI.

    All partner MaaS models (Meta/Llama, Mistral, DeepSeek, AI21, xAI, Qwen, etc.)
    share a single OpenAI-compatible endpoint at /endpoints/openapi, authenticated
    with a GCP Bearer token.
    """

    DISPLAY_NAME = "Vertex AI"
    CONFIG_TYPE = VertexAIConfig

    def __init__(
        self,
        config: EndpointConfig,
        vertex_config: VertexAIConfig,
        get_credentials_fn,
        enable_tracing: bool = False,
    ):
        # Call BaseProvider.__init__ directly — OpenAICompatibleProvider.__init__ would
        # reject VertexAIConfig since it expects an _OpenAICompatibleConfig.
        BaseProvider.__init__(self, config, enable_tracing=enable_tracing)
        self.vertex_config = vertex_config
        self._get_creds = get_credentials_fn

    @property
    def headers(self) -> dict[str, str]:
        creds = self._get_creds()
        return {"Authorization": f"Bearer {creds.token}"}

    def _get_headers(self, headers: dict[str, str] | None = None) -> dict[str, str]:
        # OpenAICompatibleProvider swaps the provider Authorization for a credential agent's
        # own. On Vertex that would replace the OAuth token with an unusable client token,
        # so always drop client auth headers first.
        if headers:
            headers = _drop_client_auth_headers(headers)
        return super()._get_headers(headers)

    @property
    def _api_base(self) -> str:
        project = self.vertex_config.vertex_project
        location = self.vertex_config.vertex_location or "us-central1"
        host = _get_vertex_ai_host(location)
        return f"{host}/v1/projects/{project}/locations/{location}/endpoints/openapi"

    async def _proxy(
        self,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        # OpenAICompatibleProvider._proxy strips the last segment of _api_base to undo a
        # "/v1" suffix. Here that segment is "/openapi", which is part of the Vertex API
        # root, so post to _api_base as is and drop the "v1/" prefix that OpenAI SDK
        # clients put on the path instead.
        gen = send_proxy_request(
            self._get_headers(headers),
            self._api_base,
            path.lstrip("/").removeprefix("v1/"),
            payload,
        )
        meta = await gen.__anext__()
        if meta["is_streaming"]:
            return self._stream_passthrough_with_usage(gen)
        body = await gen.__anext__()
        await gen.aclose()
        return body


class VertexAIProvider(GeminiProvider):
    """Vertex AI provider supporting Google, Anthropic, and OpenAI-compatible MaaS models.

    - Google models  → Gemini API (:generateContent)
    - Claude models  → Anthropic API (:rawPredict) via _VertexAIClaudeProvider
    - MaaS models    → OpenAI Chat Completions (/endpoints/openapi) via _VertexAIMaaSProvider
    """

    DISPLAY_NAME = "Vertex AI"
    CONFIG_TYPE = VertexAIConfig

    def get_provider_name(self) -> str:
        return "vertex_ai"

    def _get_provider_attributes(self) -> dict[str, str]:
        attrs = super()._get_provider_attributes()
        default_location = "us-central1" if self._model_type == "maas" else "global"
        attrs[SpanAttributeKey.MODEL_REGION] = (
            self.vertex_config.vertex_location or default_location
        )
        return attrs

    def _supports_cache_control(self) -> bool:
        # Claude models are sent through the Anthropic adapter, which forwards the markers.
        # Gemini and MaaS models get them removed.
        return self._model_type == "claude"

    def _supports_thought_signatures(self) -> bool:
        # Only Gemini models go through the Gemini adapter, which sends the signatures back as
        # `thoughtSignature`. Claude and MaaS models get them removed.
        return self._model_type == "gemini"

    @property
    def adapter_class(self):
        # Claude/MaaS models are formatted by their delegate's adapter; only Gemini
        # models use the Gemini adapter (stripped for Vertex).
        if self._delegate is not None:
            return self._delegate.adapter_class
        return _VertexGeminiAdapter

    def __init__(self, config: EndpointConfig, enable_tracing: bool = False) -> None:
        if not isinstance(config.model.config, VertexAIConfig):
            raise TypeError(f"Unexpected config type {config.model.config}")
        self.config = config
        self._enable_tracing = enable_tracing
        provider = config.model.provider
        self._provider_name = provider.value if isinstance(provider, Enum) else str(provider)
        self.vertex_config: VertexAIConfig = config.model.config
        self._cached_credentials = None

        self._model_type = _classify_model(config.model.name)
        if self._model_type == "claude":
            self._delegate = _VertexAIClaudeProvider(
                config, self.vertex_config, self._get_credentials, enable_tracing=enable_tracing
            )
        elif self._model_type == "maas":
            self._delegate = _VertexAIMaaSProvider(
                config, self.vertex_config, self._get_credentials, enable_tracing=enable_tracing
            )
        else:
            self._delegate = None

    def _get_credentials(self):
        """Get Google Cloud credentials, caching them for reuse."""
        try:
            import google.auth
            import google.auth.transport.requests
            from google.oauth2 import service_account
        except ImportError:
            raise ImportError(
                "Vertex AI provider requires the google-auth package. "
                "Install it with: pip install google-auth"
            )

        if self._cached_credentials is not None and self._cached_credentials.valid:
            return self._cached_credentials

        if creds_data := self.vertex_config.vertex_credentials:
            try:
                info = json.loads(creds_data)
            except (json.JSONDecodeError, TypeError):
                try:
                    info = json.loads(Path(creds_data).read_text())
                except Exception as e:
                    raise ValueError(
                        "vertex_credentials must be a JSON string or path to a JSON file"
                    ) from e
            credentials = service_account.Credentials.from_service_account_info(
                info, scopes=_DEFAULT_SCOPES
            )
        else:
            credentials, _ = google.auth.default(scopes=_DEFAULT_SCOPES)

        credentials.refresh(google.auth.transport.requests.Request())
        self._cached_credentials = credentials
        return credentials

    @property
    def headers(self) -> dict[str, str]:
        credentials = self._get_credentials()
        return {"Authorization": f"Bearer {credentials.token}"}

    @property
    def base_url(self) -> str:
        if self._model_type == "maas":
            return self._delegate._api_base
        project = self.vertex_config.vertex_project
        location = self.vertex_config.vertex_location or "global"
        host = _get_vertex_ai_host(location)
        publisher = "anthropic" if self._model_type == "claude" else "google"
        path = f"/v1/projects/{project}/locations/{location}/publishers/{publisher}/models"
        return f"{host}{path}"

    @property
    def _decisions_base_url(self) -> str:
        project = self.vertex_config.vertex_project
        location = self.vertex_config.vertex_location or "global"
        return f"{_get_vertex_ai_host(location)}/v1beta1/projects/{project}/locations/{location}"

    def get_endpoint_url(self, route_type: str) -> str:
        if self._delegate:
            return self._delegate.get_endpoint_url(route_type)
        return super().get_endpoint_url(route_type)

    async def _chat(self, payload):
        if self._delegate:
            return await self._delegate._chat(payload)
        return await super()._chat(payload)

    async def _chat_stream(self, payload):
        if self._delegate:
            async for chunk in self._delegate._chat_stream(payload):
                yield chunk
            return
        async for chunk in super()._chat_stream(payload):
            yield chunk

    async def _passthrough(self, action, payload, headers=None):
        if self._delegate:
            return await self._delegate._passthrough(action, payload, headers)
        return await super()._passthrough(action, payload, headers)

    async def _proxy(self, path, payload, headers=None):
        if self._delegate:
            return await self._delegate._proxy(path, payload, headers)
        return await super()._proxy(path, payload, headers)

    def _extract_passthrough_token_usage(self, action, result):
        # The public `passthrough` runs on this class, so the delegate's response
        # format (Anthropic / OpenAI usage) has to be read through the delegate.
        if self._delegate:
            return self._delegate._extract_passthrough_token_usage(action, result)
        return super()._extract_passthrough_token_usage(action, result)

    async def _completions(self, payload):
        if self._model_type in ("claude", "maas"):
            raise AIGatewayException(
                status_code=501,
                detail=(
                    f"The completions endpoint is not supported for {self.config.model.name} on "
                    "Vertex AI. Use the chat endpoint instead."
                ),
            )
        return await super()._completions(payload)

    async def _completions_stream(self, payload):
        if self._model_type in ("claude", "maas"):
            raise AIGatewayException(
                status_code=501,
                detail=(
                    f"The completions endpoint is not supported for {self.config.model.name} on "
                    "Vertex AI. Use the chat endpoint instead."
                ),
            )
        async for chunk in super()._completions_stream(payload):
            yield chunk
