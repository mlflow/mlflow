from __future__ import annotations

import asyncio
import importlib.util
import json
from typing import TYPE_CHECKING, Any, AsyncIterable, Awaitable, Callable

from mlflow.exceptions import MlflowException
from mlflow.gateway.config import EndpointConfig, LiteLLMConfig
from mlflow.gateway.providers.anthropic import _normalize_anthropic_input_tokens
from mlflow.gateway.providers.base import BaseProvider, PassthroughAction, ProviderAdapter
from mlflow.gateway.schemas import chat, embeddings
from mlflow.gateway.utils import parse_sse_lines
from mlflow.tracing.constant import TokenUsageKey
from mlflow.utils.validation import GATEWAY_DESTINATION_KEYS, GATEWAY_REGION_KEYS

if TYPE_CHECKING:
    import httpx
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler

# Credential selectors can take precedence over configured keys or select credentials from
# the server's filesystem. They belong to endpoint configuration, never inference payloads.
# The ``oauth_*`` keys switch on litellm's client-credentials flow, which posts to a token
# endpoint before the model call and replaces the configured API key with the token it returns.
_LITELLM_CREDENTIAL_KEYS = frozenset({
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
    "oauth_client_credentials",
    "oauth_client_id",
    "oauth_client_secret",
    "oauth_scope",
})


def _sap_service_key_urls(service_key: str | None) -> list[Any]:
    """Return the token URL and AI API URL that LiteLLM's SAP provider reads from the key."""
    if not service_key:
        return []
    match json.loads(service_key):
        case {"serviceurls": {"AI_API_URL": ai_api_url}, **rest}:
            return [rest.get("url"), ai_api_url]
        case dict(key):
            return [key.get("url")]
        case _:
            return []


async def _check_completion_request(request: httpx.Request) -> None:
    from mlflow.gateway.ssrf import assert_allowed_upstream_scheme, assert_public_upstream_host

    # The AI API chooses this URL, so its scheme was never validated on write
    assert_allowed_upstream_scheme(str(request.url))
    await assert_public_upstream_host(str(request.url))


def _assert_public_request_sync(request: httpx.Request) -> None:
    from mlflow.gateway.ssrf import assert_public_upstream_host_sync

    assert_public_upstream_host_sync(str(request.url))


async def _guard_sap_clients() -> AsyncHTTPHandler:
    """Check every URL, redirects included, that LiteLLM's SAP provider sends a request to.

    LiteLLM offers no way to pass in the clients that fetch the token and the deployment list,
    so the check is added to the shared clients it uses. It does nothing for requests made
    while upstream protection is off. Only the completion client, which no other provider uses,
    also checks the URL's scheme. Returns the client that sends completions.

    Known gap: LiteLLM's Gemini bridge drops the returned client and looks it up again after
    fetching the deployment list. If the cached client expires (after 1 hour) during that
    fetch, the completion is sent by a new client without the check.
    """
    import litellm
    from litellm.llms.custom_httpx.http_handler import (
        _get_httpx_client,
        get_async_httpx_client,
    )

    sync_handlers = (
        # Fetches the token. Older LiteLLM versions cache this client per event loop, and the
        # worker threads that LiteLLM runs SAP calls in have none, so look it up in both places.
        _get_httpx_client(),
        await asyncio.to_thread(_get_httpx_client),
        # Fetches the deployment list
        litellm.module_level_client,
    )
    for handler in sync_handlers:
        request_hooks = handler.client.event_hooks["request"]
        if _assert_public_request_sync not in request_hooks:
            request_hooks.append(_assert_public_request_sync)

    # These params match the client LiteLLM looks up when its caller passes none, as its Gemini
    # `generateContent` bridge does. The handler needs the hooks too: it builds a new client
    # from them when it retries a failed connection.
    completion_handler = get_async_httpx_client("sap", params={"ssl_verify": None})
    completion_handler.event_hooks = {"request": [_check_completion_request]}
    completion_handler.client.event_hooks = completion_handler.event_hooks
    return completion_handler


async def _call_litellm(func: Callable[..., Awaitable[Any]], /, **kwargs: Any) -> Any:
    """Call LiteLLM, returning a 502 if a ``_guard_sap_clients`` hook blocked the request.

    LiteLLM wraps errors raised by its HTTP client's hooks in its own exception types, so the
    original error has to be looked up in the exception chain.
    """
    from fastapi import HTTPException

    from mlflow.gateway.ssrf import GatewaySSRFProtectionError

    try:
        return await func(**kwargs)
    except Exception as e:
        cause: BaseException | None = e
        while cause is not None:
            if isinstance(cause, GatewaySSRFProtectionError):
                raise HTTPException(status_code=502, detail=str(cause)) from e
            cause = cause.__cause__ or cause.__context__
        raise


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    """Forward token usage in OpenAI shape, including cache-read tokens.

    ``cached_tokens`` is the subset of ``prompt_tokens`` served from the provider's
    prompt cache (a subset, not additive). OpenAI-style providers report it under
    ``prompt_tokens_details``; forward it so clients can price cache hits.
    https://developers.openai.com/api/docs/guides/prompt-caching#requirements
    """
    result = {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
    }
    details = getattr(usage, "prompt_tokens_details", None)
    cached_tokens = getattr(details, "cached_tokens", None)
    if cached_tokens is not None:
        result["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return result


class LiteLLMAdapter(ProviderAdapter):
    @classmethod
    def _get_litellm_model_name(cls, config: EndpointConfig) -> str:
        litellm_config = config.model.config
        if litellm_config.litellm_provider:
            return f"{litellm_config.litellm_provider}/{config.model.name}"
        return config.model.name

    @classmethod
    def chat_to_model(cls, payload: dict[str, Any], config: EndpointConfig) -> dict[str, Any]:
        return {"model": cls._get_litellm_model_name(config), **payload}

    @classmethod
    def embeddings_to_model(cls, payload: dict[str, Any], config: EndpointConfig) -> dict[str, Any]:
        return {"model": cls._get_litellm_model_name(config), **payload}

    @classmethod
    def model_to_chat(cls, resp: dict[str, Any], config: EndpointConfig) -> chat.ResponsePayload:
        return chat.ResponsePayload.model_validate(resp)

    @classmethod
    def model_to_chat_streaming(
        cls, resp: dict[str, Any], config: EndpointConfig
    ) -> chat.StreamResponsePayload:
        return chat.StreamResponsePayload.model_validate(resp)

    @classmethod
    def model_to_embeddings(
        cls, resp: dict[str, Any], config: EndpointConfig
    ) -> embeddings.ResponsePayload:
        return embeddings.ResponsePayload.model_validate(resp)


class LiteLLMProvider(BaseProvider):
    """
    Provider that uses LiteLLM library to support any LLM provider.
    This serves as a fallback for providers not natively supported.
    """

    DISPLAY_NAME = "LiteLLM"
    CONFIG_TYPE = LiteLLMConfig
    # LiteLLM forwards `cache_control` to providers that support prompt caching and ignores
    # it for the others: https://docs.litellm.ai/docs/completion/prompt_caching
    SUPPORTS_CACHE_CONTROL = True

    PASSTHROUGH_PROVIDER_PATHS = {
        PassthroughAction.OPENAI_CHAT: "chat/completions",
        PassthroughAction.OPENAI_EMBEDDINGS: "embeddings",
        PassthroughAction.OPENAI_RESPONSES: "responses",
        PassthroughAction.ANTHROPIC_MESSAGES: "messages",
        PassthroughAction.GEMINI_GENERATE_CONTENT: "{model}:generateContent",
        PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT: "{model}:streamGenerateContent",
    }

    def __init__(self, config: EndpointConfig, enable_tracing: bool = False) -> None:
        super().__init__(config, enable_tracing=enable_tracing)
        if importlib.util.find_spec("litellm") is None:
            raise MlflowException(
                "The `litellm` package is required to use the LiteLLM provider but is not "
                "installed. Please install it with: `pip install litellm`"
            )
        if config.model.config is None or not isinstance(config.model.config, LiteLLMConfig):
            raise TypeError(f"Unexpected config type {config.model.config}")
        self.litellm_config: LiteLLMConfig = config.model.config

    def get_provider_name(self) -> str:
        """
        Return the actual underlying provider name instead of "LiteLLM".

        For example, if litellm_provider is "anthropic", returns "anthropic"
        instead of "LiteLLM" for more accurate tracing and metrics.
        """
        if self.litellm_config.litellm_provider:
            return self.litellm_config.litellm_provider
        return self.DISPLAY_NAME

    @property
    def adapter_class(self):
        return LiteLLMAdapter

    def _build_litellm_kwargs(self, payload: dict[str, Any]) -> dict[str, Any]:
        kwargs = {**payload}

        if self.litellm_config.litellm_auth_config:
            kwargs.update(self.litellm_config.litellm_auth_config)

        return kwargs

    async def _prepare_litellm_kwargs(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Build LiteLLM kwargs and refuse any destination LiteLLM must not be sent to.

        LiteLLM sends requests through its own HTTP client rather than ``_aiohttp_post``, so
        the connect-time guard in ``mlflow.gateway.providers.utils`` never sees them. The
        destination is therefore policed here, before anything is handed to LiteLLM:

        - The request payload never chooses the destination. Request models allow extra
          fields and LiteLLM would honor ``api_base``, its ``base_url`` alias, the other
          ``GATEWAY_DESTINATION_KEYS`` and the region keys it builds hosts from
          (``GATEWAY_REGION_KEYS``), so those are rejected whatever the secret holds.
        - When upstream protection is on, the stored configuration may choose the upstream
          only through ``api_base`` (``base_url`` is folded in, since litellm prefers it),
          which is resolved and checked. The remaining destination keys are refused because
          only ``api_base`` is validated on write. SAP endpoints carry their token URL and AI
          API URL inside the JSON service key passed as ``api_key``, so both are checked too.
        - SAP completions are posted to the ``deploymentUrl`` that the AI API returns, which is
          only known inside LiteLLM, and any SAP host can redirect. ``_guard_sap_clients``
          therefore checks each request's URL before it is sent. The scheme of completion URLs
          is checked even when private addresses are allowed.
        """
        from fastapi import HTTPException

        from mlflow.gateway.ssrf import (
            GatewaySSRFProtectionError,
            assert_public_upstream_host,
            upstream_protection_enabled,
            upstream_ssrf_protection,
        )

        if caller_keys := sorted((GATEWAY_DESTINATION_KEYS | GATEWAY_REGION_KEYS) & set(payload)):
            raise HTTPException(
                status_code=400,
                detail=f"The request must not set {', '.join(map(repr, caller_keys))}: the "
                "upstream destination is fixed by the endpoint configuration.",
            )
        if credential_keys := sorted(_LITELLM_CREDENTIAL_KEYS & set(payload)):
            raise HTTPException(
                status_code=400,
                detail=f"The request must not set {', '.join(map(repr, credential_keys))}: "
                "provider credentials are fixed by the endpoint configuration.",
            )
        kwargs = self._build_litellm_kwargs(payload)
        if self.litellm_config.litellm_provider == "sap" and upstream_ssrf_protection.get():
            kwargs["client"] = await _guard_sap_clients()
        if not upstream_protection_enabled():
            return kwargs
        if base_url := kwargs.pop("base_url", None):
            kwargs["api_base"] = base_url
        if stored_keys := sorted((GATEWAY_DESTINATION_KEYS - {"api_base"}) & set(kwargs)):
            raise HTTPException(
                status_code=502,
                detail=f"The endpoint's secret sets {', '.join(map(repr, stored_keys))}, which "
                "is not supported: only 'api_base' may choose the upstream.",
            )
        upstream_urls = [kwargs.get("api_base")]
        if self.litellm_config.litellm_provider == "sap":
            upstream_urls.extend(_sap_service_key_urls(kwargs.get("api_key")))
        for url in filter(None, upstream_urls):
            try:
                await assert_public_upstream_host(url)
            except GatewaySSRFProtectionError as e:
                raise HTTPException(status_code=502, detail=str(e)) from e
        return kwargs

    async def _chat(self, payload: chat.RequestPayload) -> chat.ResponsePayload:
        import litellm
        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        kwargs = await self._prepare_litellm_kwargs(
            self.adapter_class.chat_to_model(payload_dict, self.config)
        )

        response = await _call_litellm(litellm.acompletion, **kwargs)

        # Convert to dict for adapter processing
        resp_dict = {
            "id": response.id,
            "object": response.object,
            "created": response.created,
            "model": response.model,
            "choices": [
                {
                    "index": choice.index,
                    "message": {
                        "role": choice.message.role,
                        "content": choice.message.content,
                        "tool_calls": (
                            [
                                {
                                    "id": tc.id,
                                    "type": tc.type,
                                    "function": {
                                        "name": tc.function.name,
                                        "arguments": tc.function.arguments,
                                    },
                                }
                                for tc in choice.message.tool_calls
                            ]
                            if choice.message.tool_calls
                            else None
                        ),
                    },
                    "finish_reason": choice.finish_reason,
                }
                for choice in response.choices
            ],
            "usage": _usage_to_dict(response.usage),
        }

        return self.adapter_class.model_to_chat(resp_dict, self.config)

    async def _chat_stream(
        self, payload: chat.RequestPayload
    ) -> AsyncIterable[chat.StreamResponsePayload]:
        import litellm
        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        kwargs = await self._prepare_litellm_kwargs(
            self.adapter_class.chat_to_model(payload_dict, self.config)
        )
        kwargs["stream"] = True

        self._set_stream_usage_default(kwargs)

        response = await _call_litellm(litellm.acompletion, **kwargs)

        async for chunk in response:
            # Convert chunk to dict for adapter processing
            resp_dict = {
                "id": chunk.id,
                "object": chunk.object,
                "created": chunk.created,
                "model": chunk.model,
                "choices": [
                    {
                        "index": choice.index,
                        "finish_reason": choice.finish_reason,
                        "delta": {
                            "role": getattr(choice.delta, "role", None),
                            "content": getattr(choice.delta, "content", None),
                            "tool_calls": (
                                [
                                    {
                                        "index": tc.index if tc.index is not None else tc_idx,
                                        "id": getattr(tc, "id", None),
                                        "type": getattr(tc, "type", None),
                                        "function": {
                                            "name": getattr(tc.function, "name", None),
                                            "arguments": getattr(tc.function, "arguments", None),
                                        }
                                        if hasattr(tc, "function")
                                        else None,
                                    }
                                    for tc_idx, tc in enumerate(choice.delta.tool_calls)
                                ]
                                if getattr(choice.delta, "tool_calls", None)
                                else None
                            ),
                        },
                    }
                    for choice in chunk.choices
                ],
            }

            # litellm reports token usage only on the final chunk (when
            # include_usage is set); forward it so clients can track usage/cost.
            usage = getattr(chunk, "usage", None)
            if usage is not None and getattr(usage, "total_tokens", None) is not None:
                resp_dict["usage"] = _usage_to_dict(usage)

            yield self.adapter_class.model_to_chat_streaming(resp_dict, self.config)

    async def _embeddings(self, payload: embeddings.RequestPayload) -> embeddings.ResponsePayload:
        import litellm
        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        kwargs = await self._prepare_litellm_kwargs(
            self.adapter_class.embeddings_to_model(payload_dict, self.config)
        )

        response = await _call_litellm(litellm.aembedding, **kwargs)

        # Convert to dict for adapter processing
        resp_dict = {
            "data": [
                {"embedding": data["embedding"], "index": idx}
                for idx, data in enumerate(response.data)
            ],
            "model": response.model,
            "usage": {
                "prompt_tokens": response.usage.prompt_tokens,
                "total_tokens": response.usage.total_tokens,
            },
        }

        return self.adapter_class.model_to_embeddings(resp_dict, self.config)

    def _extract_passthrough_token_usage(
        self, action: PassthroughAction, result: dict[str, Any]
    ) -> dict[str, int] | None:
        """
        Extract token usage from LiteLLM passthrough response.

        LiteLLM normalizes responses to different formats depending on the action:
        - OpenAI-style actions: usage.prompt_tokens, completion_tokens, total_tokens
        - Anthropic-style actions: usage.input_tokens, output_tokens
        - Gemini-style actions: usageMetadata.promptTokenCount, candidatesTokenCount,
          totalTokenCount
        """
        usage = result.get("usage")

        # Try OpenAI format first (most common)
        if token_usage := self._extract_token_usage_from_dict(
            usage,
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            cache_read_key="prompt_tokens_details.cached_tokens",
        ):
            return token_usage

        # Try Anthropic format
        if token_usage := self._extract_token_usage_from_dict(
            usage,
            "input_tokens",
            "output_tokens",
            cache_read_key="cache_read_input_tokens",
            cache_creation_key="cache_creation_input_tokens",
        ):
            # Anthropic reports input_tokens excluding cache tokens — normalize.
            return _normalize_anthropic_input_tokens(token_usage)

        # Try Gemini format
        return self._extract_token_usage_from_dict(
            result.get("usageMetadata"),
            "promptTokenCount",
            "candidatesTokenCount",
            "totalTokenCount",
            cache_read_key="cachedContentTokenCount",
        )

    def _extract_streaming_token_usage(self, chunk: Any) -> dict[str, int]:
        """
        Extract token usage from LiteLLM streaming chunks.

        LiteLLM handles multiple provider formats:
        - OpenAI: {"usage": {"prompt_tokens": X, "completion_tokens": Y, "total_tokens": Z}}
        - Anthropic: message_start/message_delta events with usage data
        - Gemini: {"usageMetadata": {"promptTokenCount": X, ...}}

        Chunk can be:
        - bytes: SSE-formatted data (for Anthropic passthrough)
        - dict: Direct response dict
        - object with model_dump: LiteLLM response object (OpenAI/Gemini)

        Returns:
            A dictionary with token usage found in this chunk.
        """
        usage: dict[str, int] = {}
        try:
            # Handle bytes (SSE format from Anthropic)
            if isinstance(chunk, bytes):
                for data in parse_sse_lines(chunk):
                    usage.update(self._extract_usage_from_data(data))
            elif isinstance(chunk, dict):
                usage.update(self._extract_usage_from_data(chunk))
            elif hasattr(chunk, "model_dump"):
                data = chunk.model_dump()
                usage.update(self._extract_usage_from_data(data))

        except AttributeError:
            pass

        return usage

    def _extract_usage_from_data(self, data: dict[str, Any]) -> dict[str, int]:
        """Extract token usage from a parsed data dictionary."""
        usage = data.get("usage")

        # OpenAI format (in chunk.usage)
        if token_usage := self._extract_token_usage_from_dict(
            usage,
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            cache_read_key="prompt_tokens_details.cached_tokens",
        ):
            return token_usage

        # OpenAI Responses API format (usage nested in response object)
        resp_usage = data.get("response", {}).get("usage")
        if token_usage := self._extract_token_usage_from_dict(
            resp_usage,
            "input_tokens",
            "output_tokens",
            "total_tokens",
            cache_read_key="input_tokens_details.cached_tokens",
        ):
            return token_usage

        # Anthropic format (in chunk.usage)
        if token_usage := self._extract_token_usage_from_dict(
            usage,
            "input_tokens",
            "output_tokens",
            cache_read_key="cache_read_input_tokens",
            cache_creation_key="cache_creation_input_tokens",
        ):
            return token_usage

        # Anthropic message_start format (input_tokens in message.usage)
        if data.get("type") == "message_start":
            msg_usage = data.get("message", {}).get("usage")
            if token_usage := self._extract_token_usage_from_dict(
                msg_usage,
                "input_tokens",
                "output_tokens",
                cache_read_key="cache_read_input_tokens",
                cache_creation_key="cache_creation_input_tokens",
            ):
                return token_usage

        # Gemini format
        if token_usage := self._extract_token_usage_from_dict(
            data.get("usageMetadata"),
            "promptTokenCount",
            "candidatesTokenCount",
            "totalTokenCount",
            cache_read_key="cachedContentTokenCount",
        ):
            return token_usage

        return {}

    async def _stream_passthrough_with_usage(
        self, stream: AsyncIterable[Any]
    ) -> AsyncIterable[bytes]:
        """
        Stream passthrough response while accumulating token usage.

        LiteLLM streaming methods yield different types:
        - Anthropic: bytes (SSE format)
        - OpenAI/Gemini: objects with model_dump

        Token usage is only extracted when tracing is enabled.
        """
        accumulated_usage: dict[str, int] = {} if self._enable_tracing else None
        try:
            async for chunk in stream:
                if accumulated_usage is not None:
                    chunk_usage = self._extract_streaming_token_usage(chunk)
                    accumulated_usage.update(chunk_usage)
                if isinstance(chunk, bytes):
                    yield chunk
                else:
                    data = json.dumps(self._response_to_dict(chunk))
                    yield f"data: {data}\n\n".encode()
        finally:
            if accumulated_usage is not None:
                # Calculate total if we have input and output but no total
                if (
                    TokenUsageKey.INPUT_TOKENS in accumulated_usage
                    and TokenUsageKey.OUTPUT_TOKENS in accumulated_usage
                    and TokenUsageKey.TOTAL_TOKENS not in accumulated_usage
                ):
                    accumulated_usage[TokenUsageKey.TOTAL_TOKENS] = (
                        accumulated_usage[TokenUsageKey.INPUT_TOKENS]
                        + accumulated_usage[TokenUsageKey.OUTPUT_TOKENS]
                    )
                self._set_span_token_usage(accumulated_usage)

    async def _passthrough(
        self,
        action: PassthroughAction,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        """
        Passthrough endpoint for raw API requests using LiteLLM.

        Routes requests to the appropriate LiteLLM SDK method based on the action.
        The headers parameter is unused because LiteLLM handles auth via kwargs.
        """
        self._validate_passthrough_action(action)

        model_name = self.adapter_class._get_litellm_model_name(self.config)
        kwargs = await self._prepare_litellm_kwargs(payload)
        kwargs["model"] = model_name

        match action:
            case PassthroughAction.OPENAI_RESPONSES:
                result = await self._passthrough_openai_responses(kwargs)
            case PassthroughAction.ANTHROPIC_MESSAGES:
                result = await self._passthrough_anthropic_messages(kwargs)
            case PassthroughAction.GEMINI_GENERATE_CONTENT:
                result = await self._passthrough_gemini_generate_content(kwargs)
            case PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT:
                result = self._passthrough_gemini_stream_generate_content(kwargs)
            case PassthroughAction.OPENAI_CHAT:
                result = await self._passthrough_openai_chat(kwargs)
            case PassthroughAction.OPENAI_EMBEDDINGS:
                result = await self._passthrough_openai_embeddings(kwargs)
            case _:
                raise ValueError(f"Unsupported passthrough action: {action!r}")

        # Wrap streaming responses with token usage extraction
        if not isinstance(result, dict):
            return self._stream_passthrough_with_usage(result)

        return result

    async def _passthrough_openai_responses(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Passthrough for OpenAI Response API using litellm.aresponses()."""
        import litellm

        if kwargs.pop("stream", False):
            return self._stream_openai_responses(kwargs)

        response = await _call_litellm(litellm.aresponses, **kwargs)
        return self._response_to_dict(response)

    def _stream_openai_responses(self, kwargs: dict[str, Any]) -> AsyncIterable[Any]:
        """Stream OpenAI Response API responses."""
        self._set_stream_usage_default(kwargs)

        async def stream_generator():
            import litellm

            response = await _call_litellm(litellm.aresponses, **kwargs, stream=True)
            async for chunk in response:
                yield chunk

        return stream_generator()

    async def _passthrough_anthropic_messages(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Passthrough for Anthropic Messages API using litellm.anthropic.messages.acreate()."""
        import litellm

        if kwargs.pop("stream", False):
            return self._stream_anthropic_messages(kwargs)

        response = await _call_litellm(litellm.anthropic.messages.acreate, **kwargs)
        return self._response_to_dict(response)

    def _stream_anthropic_messages(self, kwargs: dict[str, Any]) -> AsyncIterable[bytes]:
        """Stream Anthropic Messages API responses."""

        async def stream_generator():
            import litellm

            response = await _call_litellm(
                litellm.anthropic.messages.acreate, **kwargs, stream=True
            )
            async for chunk in response:
                # LiteLLM returns bytes directly, so we can yield them directly
                yield chunk

        return stream_generator()

    async def _passthrough_gemini_generate_content(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Passthrough for Gemini generateContent API."""
        from litellm.google_genai import agenerate_content

        response = await _call_litellm(agenerate_content, **kwargs)
        return self._response_to_dict(response)

    def _passthrough_gemini_stream_generate_content(
        self, kwargs: dict[str, Any]
    ) -> AsyncIterable[Any]:
        """Passthrough for Gemini streamGenerateContent API."""

        async def stream_generator():
            from litellm.google_genai import agenerate_content

            response = await _call_litellm(agenerate_content, **kwargs, stream=True)
            async for chunk in response:
                yield chunk

        return stream_generator()

    async def _passthrough_openai_chat(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Passthrough for OpenAI Chat Completions API."""
        import litellm

        if kwargs.pop("stream", False):
            return self._stream_openai_chat(kwargs)

        response = await _call_litellm(litellm.acompletion, **kwargs)
        return self._response_to_dict(response)

    def _stream_openai_chat(self, kwargs: dict[str, Any]) -> AsyncIterable[Any]:
        """Stream OpenAI Chat Completions API responses."""
        self._set_stream_usage_default(kwargs)

        async def stream_generator():
            import litellm

            response = await _call_litellm(litellm.acompletion, **kwargs, stream=True)
            async for chunk in response:
                yield chunk
            # Chunks are re-serialized from LiteLLM objects, so the upstream terminator is lost
            yield b"data: [DONE]\n\n"

        return stream_generator()

    async def _passthrough_openai_embeddings(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Passthrough for OpenAI Embeddings API."""
        import litellm

        response = await _call_litellm(litellm.aembedding, **kwargs)
        return self._response_to_dict(response)

    def _response_to_dict(self, response: Any) -> dict[str, Any]:
        """Convert a LiteLLM response object to a dictionary."""
        match response:
            case dict():
                return response
            case _ if hasattr(response, "model_dump"):
                return response.model_dump()
            case _:
                raise TypeError(f"Unexpected response type: {type(response).__name__}")
