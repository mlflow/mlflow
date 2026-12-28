"""Shared utilities for judge adapters."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Iterator
from urllib.parse import urlparse, urlunparse

import requests

if TYPE_CHECKING:
    from mlflow.genai.judges.adapters.base_adapter import BaseJudgeAdapter
    from mlflow.types.llm import ChatMessage

from mlflow.environment_variables import MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import (
    MLFLOW_GATEWAY_CLIENT_QUERY_RETRY_CODES,
)
from mlflow.protos.databricks_pb2 import BAD_REQUEST, INTERNAL_ERROR

_DISABLE_GATEWAY_RATE_LIMIT_RETRIES = ContextVar(
    "_DISABLE_GATEWAY_RATE_LIMIT_RETRIES", default=False
)


@contextmanager
def disable_gateway_rate_limit_retries(disabled: bool = True) -> Iterator[None]:
    token = _DISABLE_GATEWAY_RATE_LIMIT_RETRIES.set(disabled)
    try:
        yield
    finally:
        _DISABLE_GATEWAY_RATE_LIMIT_RETRIES.reset(token)


def is_gateway_rate_limit_retries_disabled() -> bool:
    return _DISABLE_GATEWAY_RATE_LIMIT_RETRIES.get()


_logger = logging.getLogger(__name__)

# Maps a judge's (``base_url``, fallback endpoint) pair to whichever of the two URLs answered, so
# that ``send_chat_request`` stops probing once one of them has. The fallback endpoint is part of
# the key because it differs by provider: one ``base_url`` can serve several provider APIs.
_CONFIRMED_ENDPOINTS: dict[tuple[str, str], str] = {}

# ---------------------------------------------------------------------------
# Adapter selection
# ---------------------------------------------------------------------------


def get_adapter(
    model_uri: str,
    prompt: str | list["ChatMessage"],
) -> "BaseJudgeAdapter":
    """
    Factory function to get the appropriate adapter for a given model configuration. Tries adapters
    in order of priority.

    Args:
        model_uri: The full model URI (e.g., "openai:/gpt-4", "databricks").
        prompt: The prompt to evaluate (string or list of ChatMessages).

    Returns:
        An instance of the appropriate adapter.

    Raises:
        MlflowException: If no suitable adapter is found.
    """
    # Lazy imports to avoid circular imports and heavyweight dependency chains.
    # Importing mlflow.metrics.genai.model_utils triggers mlflow.metrics.__init__
    # → mlflow.metrics.genai → genai_metric → pandas, breaking the skinny client.
    from mlflow.genai.judges.adapters.databricks_managed_judge_adapter import (
        DatabricksManagedJudgeAdapter,
    )
    from mlflow.genai.judges.adapters.gateway_adapter import GatewayAdapter
    from mlflow.genai.judges.adapters.litellm_adapter import LiteLLMAdapter

    adapters = [
        DatabricksManagedJudgeAdapter,
        GatewayAdapter,
        LiteLLMAdapter,
    ]

    for adapter_class in adapters:
        if adapter_class.is_applicable(model_uri=model_uri, prompt=prompt):
            return adapter_class()

    raise MlflowException(
        f"No suitable adapter found for model_uri='{model_uri}'.",
        error_code=BAD_REQUEST,
    )


# ---------------------------------------------------------------------------
# Shared HTTP / error handling
# ---------------------------------------------------------------------------


class ChatCompletionError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        is_context_window_error: bool = False,
        endpoint: str | None = None,
        other_url_failure: str | None = None,
        rate_limit_retries_exhausted: bool = False,
    ):
        self.status_code = status_code
        self.message = message
        self.is_context_window_error = is_context_window_error
        # URL that returned this error.
        self.endpoint = endpoint
        # Set when the request was also sent to a second URL (the judge base_url or its fallback
        # endpoint) that did not answer, e.g. "http://host/v1/chat/completions returned HTTP 404".
        self.other_url_failure = other_url_failure
        # Retry contexts may unwind before the error reaches evaluation or an ensemble.
        self.rate_limit_retries_exhausted = rate_limit_retries_exhausted
        super().__init__(message)


def _should_propagate_gateway_rate_limit_error(exc: BaseException) -> bool:
    if not is_gateway_rate_limit_retries_disabled():
        return False

    error = _get_gateway_rate_limit_error(exc)
    return error is not None and not error.rate_limit_retries_exhausted


def _get_gateway_rate_limit_error(exc: BaseException) -> ChatCompletionError | None:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, ChatCompletionError) and exc.status_code == 429:
            return exc
        exc = exc.__cause__
    return None


def redact_url(url: str) -> str:
    """Drop the credentials, query string and fragment of a URL so it can go in an error."""
    try:
        parsed = urlparse(url)
    except ValueError:
        return "<invalid URL>"
    netloc = parsed.netloc.rsplit("@", 1)[-1]
    return urlunparse((parsed.scheme, netloc, parsed.path, "", "", ""))


def _is_chat_api_response(
    resp: requests.Response,
    is_chat_response: Callable[[dict[str, Any]], bool] | None = None,
) -> bool:
    """Whether a response shows that the URL is a chat API.

    True for a successful chat response, and for a 400 that rejects the payload itself (context
    window or response format), which only a chat API returns. A successful response is a chat
    response if it is a JSON object that ``is_chat_response`` accepts, which rules out pages
    that answer 200 to anything (a welcome page, a health check).
    """
    if resp.status_code < 400:
        try:
            body = resp.json()
        except ValueError:
            return False
        return isinstance(body, dict) and (is_chat_response is None or is_chat_response(body))
    if resp.status_code != 400:
        return False
    error_body = _safe_parse_error(resp)
    return is_context_window_error(error_body) or is_response_format_error(error_body)


def _is_api_error_response(resp: requests.Response) -> bool:
    """Whether an error response has the JSON ``error`` body that provider APIs return."""
    if resp.status_code < 400:
        return False
    try:
        body = resp.json()
    except ValueError:
        return False
    return isinstance(body, dict) and "error" in body


def send_chat_request(
    endpoint: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    num_retries: int,
    fallback_endpoint: str | None = None,
    is_chat_response: Callable[[dict[str, Any]], bool] | None = None,
    auth: requests.auth.AuthBase | None = None,
) -> dict[str, Any]:
    """Send a chat completions request with retry logic.

    Args:
        endpoint: URL to send the request to.
        headers: Request headers.
        payload: JSON request body.
        num_retries: Number of retries for retryable failures.
        fallback_endpoint: URL to try when ``endpoint`` does not answer with a chat response (an
            HTTP error, or a successful response that is not one) and has not done so in this
            process yet. It is for a judge ``base_url``, which callers set either to a full
            endpoint URL or to an API base: pass the ``base_url`` as ``endpoint`` and the same URL
            with the provider's chat path appended as ``fallback_endpoint``. A ``base_url`` that
            works as a full endpoint URL is unaffected: it answers first, so the fallback is never
            requested. The URL that answers is remembered and used for later calls with the same
            arguments.
        is_chat_response: Returns whether a successful JSON response is a chat response of the
            provider. Used only with ``fallback_endpoint``, to tell a chat endpoint from a URL
            that answers 200 to anything. Without it, any JSON object counts.
        auth: ``requests`` auth handler. By default, ``requests`` uses a matching ``.netrc``
            entry in place of an ``Authorization`` header.
    """
    base_url = endpoint
    # The fallback endpoint, until it has answered or been ruled out.
    fallback = None
    if fallback_endpoint is not None:
        if confirmed := _CONFIRMED_ENDPOINTS.get((base_url, fallback_endpoint)):
            endpoint = confirmed
        else:
            fallback = fallback_endpoint
    other_url_failure = None

    last_exception = None
    timeout = MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()
    for attempt in range(1 + num_retries):
        try:
            resp = requests.post(
                url=endpoint,
                headers={"Content-Type": "application/json", **headers},
                json=payload,
                timeout=timeout,
                auth=auth,
            )

            if fallback is not None and _is_chat_api_response(resp, is_chat_response):
                # The base_url answered the way only a chat API does (a chat response, or a 400
                # that rejects the payload itself), so it is the endpoint: there is nothing to
                # fall back to.
                _CONFIRMED_ENDPOINTS.setdefault((base_url, fallback_endpoint), endpoint)
                fallback = None

            if fallback is not None:
                # A missing route, or a successful response that is not a chat response (a
                # welcome page, a health check), shows that the base_url is not an endpoint
                # itself. The request fails without the fallback in both cases.
                base_url_is_not_endpoint = resp.status_code in (404, 405) or resp.status_code < 400
                try:
                    fallback_resp = requests.post(
                        url=fallback,
                        headers={"Content-Type": "application/json", **headers},
                        json=payload,
                        timeout=timeout,
                        auth=auth,
                    )
                except requests.exceptions.RequestException as e:
                    is_transport_error = isinstance(
                        e, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)
                    )
                    if is_transport_error and base_url_is_not_endpoint:
                        # The appended URL is the one to retry: hand its transport error to the
                        # retry policy below, as if the request had been sent to it directly.
                        other_url_failure = (
                            f"{redact_url(endpoint)} returned HTTP {resp.status_code}"
                        )
                        endpoint = fallback
                        fallback = None
                        raise
                    other_url_failure = f"{redact_url(fallback)} failed with {type(e).__name__}"
                    # A transport error does not rule the fallback out while the base_url is
                    # failing in a way that is retried: try it again with the next attempt.
                    if not (
                        is_transport_error
                        and resp.status_code in MLFLOW_GATEWAY_CLIENT_QUERY_RETRY_CODES
                    ):
                        fallback = None
                else:
                    fallback_is_transient = (
                        fallback_resp.status_code in MLFLOW_GATEWAY_CLIENT_QUERY_RETRY_CODES
                    )
                    if _is_chat_api_response(fallback_resp, is_chat_response):
                        _logger.info(
                            f"Judge base_url {redact_url(base_url)} did not return a chat "
                            f"response (HTTP {resp.status_code}); using {redact_url(fallback)} "
                            "instead."
                        )
                        _CONFIRMED_ENDPOINTS[base_url, fallback] = fallback
                        endpoint = fallback
                        resp = fallback_resp
                        fallback = None
                    elif (
                        base_url_is_not_endpoint
                        and fallback_resp.status_code >= 400
                        and (
                            fallback_is_transient
                            or _is_api_error_response(fallback_resp)
                            or not _is_api_error_response(resp)
                        )
                    ):
                        # The base_url is not an endpoint itself, so the appended URL's error is
                        # the one to report, and the retry policy applies to the appended URL.
                        # The exception is a base_url whose error comes from an API while the
                        # appended URL's does not: that base_url is a full endpoint URL (one
                        # reporting an unknown model, say), so its own error is kept.
                        other_url_failure = (
                            f"{redact_url(endpoint)} returned HTTP {resp.status_code}"
                        )
                        endpoint = fallback
                        resp = fallback_resp
                        fallback = None
                    else:
                        other_url_failure = (
                            f"{redact_url(fallback)} returned HTTP {fallback_resp.status_code}"
                        )
                        # A transient failure does not rule the fallback out: try it again if
                        # this request is retried.
                        if not fallback_is_transient:
                            fallback = None

            if resp.status_code == 400:
                # Don't retry 400s — raise immediately for caller to handle
                error_body = _safe_parse_error(resp)
                raise ChatCompletionError(
                    status_code=400,
                    message=error_body,
                    is_context_window_error=is_context_window_error(error_body),
                    endpoint=endpoint,
                    other_url_failure=other_url_failure,
                )

            if resp.status_code in MLFLOW_GATEWAY_CLIENT_QUERY_RETRY_CODES:
                last_exception = ChatCompletionError(
                    status_code=resp.status_code,
                    message=_safe_parse_error(resp),
                    endpoint=endpoint,
                    other_url_failure=other_url_failure,
                    rate_limit_retries_exhausted=(
                        resp.status_code == 429 and not is_gateway_rate_limit_retries_disabled()
                    ),
                )
                if attempt < num_retries and not (
                    resp.status_code == 429 and is_gateway_rate_limit_retries_disabled()
                ):
                    _sleep_with_backoff(attempt)
                    continue
                raise last_exception

            if resp.status_code >= 400:
                raise ChatCompletionError(
                    status_code=resp.status_code,
                    message=_safe_parse_error(resp),
                    endpoint=endpoint,
                    other_url_failure=other_url_failure,
                )

            response_data = resp.json()
            # Remember the URL only once it has returned a chat response: a JSON object from a
            # URL that is not a chat API must not be used for the rest of the process.
            if (
                fallback_endpoint is not None
                and (base_url, fallback_endpoint) not in _CONFIRMED_ENDPOINTS
                and _is_chat_api_response(resp, is_chat_response)
            ):
                _CONFIRMED_ENDPOINTS[base_url, fallback_endpoint] = endpoint
            return response_data

        except requests.exceptions.Timeout as e:
            last_exception = e
            if attempt < num_retries:
                _sleep_with_backoff(attempt)
                continue
            message = f"Request to {endpoint} timed out after {timeout}s"
            if other_url_failure:
                message += f" ({other_url_failure})"
            raise MlflowException(message, error_code=INTERNAL_ERROR) from e
        except requests.exceptions.ConnectionError as e:
            last_exception = e
            if attempt < num_retries:
                _sleep_with_backoff(attempt)
                continue
            message = f"Failed to connect to {endpoint}: {e}"
            if other_url_failure:
                message += f" ({other_url_failure})"
            raise MlflowException(message, error_code=INTERNAL_ERROR) from e

    raise last_exception


def _safe_parse_error(resp: requests.Response) -> str:
    try:
        body = resp.json()
        if "error" in body:
            error = body["error"]
            if isinstance(error, dict):
                return error.get("message", resp.text)
            return str(error)
    except Exception:
        pass
    return resp.text


def is_context_window_error(error_message: str) -> bool:
    lower = error_message.lower()
    return "context length" in lower or "too many tokens" in lower or "maximum context" in lower


def is_response_format_error(error_message: str) -> bool:
    lower = error_message.lower()
    return (
        "response_format" in lower
        or "json_schema" in lower
        or "structured output" in lower
        or "output_config" in lower
    )


def _sleep_with_backoff(attempt: int) -> None:
    delay = min(2**attempt, 30)
    time.sleep(delay)
