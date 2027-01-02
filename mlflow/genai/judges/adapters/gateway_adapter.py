"""Gateway-based judge adapter with tool-calling loop support.

Uses the MLflow Gateway provider infrastructure for request/response
transformation and provider configuration, with retry logic, context
window management, and proactive pruning.
"""

from __future__ import annotations

import functools
import json
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse, urlunparse

import pydantic

from mlflow.utils.providers import _lookup_model_info

if TYPE_CHECKING:
    from mlflow.entities.trace import Trace
    from mlflow.gateway.providers.base import BaseProvider
    from mlflow.genai.judges.tools.registry import JudgeToolRegistry
    from mlflow.types.llm import ChatMessage, ToolCall

from mlflow.entities.assessment import Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.environment_variables import MLFLOW_JUDGE_MAX_ITERATIONS
from mlflow.exceptions import MlflowException
from mlflow.gateway.config import EndpointType, Provider
from mlflow.gateway.constants import GatewayCaller
from mlflow.gateway.provider_registry import is_supported_provider
from mlflow.genai.judges.adapters.base_adapter import (
    AdapterInvocationInput,
    AdapterInvocationOutput,
    BaseJudgeAdapter,
)
from mlflow.genai.judges.adapters.utils import (
    ChatCompletionError,
    _sleep_with_backoff,
    is_response_format_error,
    redact_url,
    send_chat_request,
)
from mlflow.genai.judges.model_api import ModelAPI
from mlflow.genai.judges.tools import list_judge_tools
from mlflow.genai.judges.utils.parsing_utils import (
    _sanitize_justification,
    _strip_markdown_code_blocks,
)
from mlflow.genai.judges.utils.tool_calling_utils import (
    _process_tool_calls,
    _raise_iteration_limit_exceeded,
    _remove_oldest_tool_call_pair,
)
from mlflow.genai.utils.gateway_utils import (
    get_gateway_caller_headers,
    get_server_gateway_request_auth,
)
from mlflow.genai.utils.llm_utils import _adapt_chat_params, _lookup_model_cost
from mlflow.genai.utils.message_utils import pydantic_to_response_format
from mlflow.metrics.genai.model_utils import (
    _call_llm_provider_api,
    _get_provider_instance,
    _parse_model_uri,
    get_endpoint_type,
    score_model_on_payload,
)
from mlflow.protos.databricks_pb2 import BAD_REQUEST, INTERNAL_ERROR, INVALID_PARAMETER_VALUE
from mlflow.tracing.constant import AssessmentMetadataKey
from mlflow.utils.provider_filter import normalize_provider_name
from mlflow.utils.workspace_context import get_request_workspace
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

_logger = logging.getLogger(__name__)


# Global cache to track model capabilities across function calls
_MODEL_RESPONSE_FORMAT_CAPABILITIES: dict[str, bool] = {}

# Transient Bedrock Converse failures. Validation errors (400) are handled by the caller.
_BEDROCK_RETRY_STATUS_CODES = frozenset({408, 429, 500, 503})


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class InvokeOutput:
    response: str
    request_id: str | None
    num_prompt_tokens: int | None
    num_completion_tokens: int | None


# ---------------------------------------------------------------------------
# MLflow Gateway provider (lightweight provider-like object)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# HTTP / request helpers
# ---------------------------------------------------------------------------


_THOUGHT_SIGNATURES_ATTR = "_mlflow_gateway_thought_signatures"


def _tool_call_to_dict(tool_call: "ToolCall", thought_signature: str | None) -> dict[str, Any]:
    d: dict[str, Any] = {
        "id": tool_call.id,
        "type": tool_call.type,
        "function": {"name": tool_call.function.name, "arguments": tool_call.function.arguments},
    }
    if thought_signature:
        d["thought_signature"] = thought_signature
    return d


def _message_to_dict(msg: "ChatMessage") -> dict[str, Any]:
    """Serialize a ChatMessage to OpenAI message format, omitting None fields.

    Gemini thought signatures live in private message metadata, aligned by position with
    ``msg.tool_calls``. Call IDs cannot be used as keys because Gemini derives missing IDs
    from the function name and arguments, so repeated identical calls share an ID.
    """
    d: dict[str, Any] = {"role": msg.role}
    if msg.content is not None:
        d["content"] = msg.content
    if msg.tool_calls is not None:
        sigs = getattr(msg, _THOUGHT_SIGNATURES_ATTR, [])
        d["tool_calls"] = [
            _tool_call_to_dict(tc, sigs[i] if i < len(sigs) else None)
            for i, tc in enumerate(msg.tool_calls)
        ]
    if msg.tool_call_id is not None:
        d["tool_call_id"] = msg.tool_call_id
    if msg.name is not None:
        d["name"] = msg.name
    return d


def _get_default_judge_response_schema() -> type[pydantic.BaseModel]:
    # Duplicated in litellm_adapter.py — cannot be shared via tool_calling_utils.py
    # because judges.base imports judges.utils.__init__ which imports both adapters,
    # creating a circular import chain.
    from mlflow.genai.judges.base import Judge

    output_fields = Judge.get_output_fields()
    field_definitions = {}
    for field in output_fields:
        field_definitions[field.name] = (str, pydantic.Field(description=field.description))
    return pydantic.create_model("JudgeEvaluation", **field_definitions)


def _build_request(
    messages: list["ChatMessage"],
    tools: list[dict[str, Any]] | None,
    response_format: type[pydantic.BaseModel] | None,
    include_response_format: bool,
    inference_params: dict[str, Any] | None,
) -> dict[str, Any]:
    """Build an OpenAI-format chat completions request payload."""
    payload: dict[str, Any] = {
        "messages": [_message_to_dict(msg) for msg in messages],
    }

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    if include_response_format:
        schema_cls = response_format or _get_default_judge_response_schema()
        # OpenAI's structured output API requires "strict": true and
        # "additionalProperties": false on every object (including nested $defs).
        # pydantic_to_response_format applies both, keeping this path consistent
        # with the other response_format builders.
        payload["response_format"] = pydantic_to_response_format(schema_cls)

    if inference_params:
        payload.update(inference_params)

    return payload


def _get_responses_endpoint(url: str) -> str:
    """Point an OpenAI API base or Chat Completions URL at the Responses API."""
    parsed = urlparse(url)
    path = parsed.path.rstrip("/").removesuffix("/chat/completions")
    if not path.endswith("/responses"):
        path += "/responses"
    return urlunparse(parsed._replace(path=path))


def _to_responses_content(content: Any) -> Any:
    """Convert Chat Completions content parts (e.g. an injected span image) to Responses parts."""
    if not isinstance(content, list):
        return content
    parts = []
    for part in content:
        part = part if isinstance(part, dict) else part.to_dict()
        if part.get("type") == "text":
            parts.append({"type": "input_text", "text": part["text"]})
        elif part.get("type") == "image_url":
            parts.append({
                "type": "input_image",
                "image_url": part["image_url"]["url"],
                "detail": part["image_url"].get("detail", "auto"),
            })
        else:
            parts.append(part)
    return parts


def _chat_payload_to_responses(payload: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Convert a payload from ``_build_request`` into an OpenAI Responses API request."""
    params = dict(payload)
    # Chat Completions does not store requests; keep that unless the caller sets ``store``.
    request: dict[str, Any] = {"model": model_name, "input": [], "store": False}
    for msg in params.pop("messages"):
        if msg["role"] == "tool":
            request["input"].append({
                "type": "function_call_output",
                "call_id": msg["tool_call_id"],
                "output": msg["content"],
            })
            continue
        if msg.get("content"):
            request["input"].append({
                "role": msg["role"],
                "content": _to_responses_content(msg["content"]),
            })
        request["input"].extend(
            {
                "type": "function_call",
                "call_id": tc["id"],
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            }
            for tc in msg.get("tool_calls") or []
        )
    if tools := params.pop("tools", None):
        # MLflow's judge tool schemas are not valid strict schemas.
        request["tools"] = [
            {"strict": False, **tool["function"], "type": "function"} for tool in tools
        ]
    if isinstance(tool_choice := params.get("tool_choice"), dict) and "function" in tool_choice:
        params["tool_choice"] = {"type": "function", "name": tool_choice["function"]["name"]}
    if response_format := params.pop("response_format", None):
        request["text"] = {
            "format": {"type": response_format["type"], **response_format.get("json_schema", {})}
        }
    # Chat Completions' default; the Responses API has no ``n``.
    if params.get("n") == 1:
        params.pop("n")
    if (effort := params.pop("reasoning_effort", None)) is not None:
        request["reasoning"] = {**(params.pop("reasoning", None) or {}), "effort": effort}
    for key in ("max_completion_tokens", "max_tokens"):
        if (max_tokens := params.pop(key, None)) is not None:
            params.setdefault("max_output_tokens", max_tokens)
    # Merge a user ``text`` (e.g. ``verbosity``) rather than letting it drop ``text.format``.
    if text := params.pop("text", None):
        request["text"] = {**text, **request.get("text", {})}
    request.update(params)
    return request


def _parse_responses_message(
    response_data: dict[str, Any],
) -> tuple["ChatMessage", dict[str, Any]]:
    """Parse the assistant message and usage from an OpenAI Responses API response.

    Returns the same ``(ChatMessage, usage_dict)`` shape as ``_parse_response_message``.
    """
    from mlflow.types.llm import ChatMessage

    output = response_data.get("output") or []
    content = "".join(
        part.get("text", "")
        for item in output
        if item.get("type") == "message"
        for part in item.get("content") or []
        if part.get("type") == "output_text"
    )
    # shortcut: reasoning items are not sent back with tool results, so the model re-reasons
    # each turn; replay them (with include=["reasoning.encrypted_content"]) if quality suffers.
    tool_calls = [
        {
            "id": item["call_id"],
            "type": "function",
            "function": {"name": item["name"], "arguments": item["arguments"]},
        }
        for item in output
        if item.get("type") == "function_call"
    ]
    if not tool_calls:
        refusal = " ".join(
            part["refusal"]
            for item in output
            if item.get("type") == "message"
            for part in item.get("content") or []
            if part.get("type") == "refusal"
        )
        if refusal and not content:
            raise MlflowException(f"The judge model refused to answer: {refusal}")
    # A truncated answer or tool call is not valid JSON; name the reason.
    if response_data.get("status") == "incomplete":
        reason = (response_data.get("incomplete_details") or {}).get("reason", "unknown")
        raise MlflowException(
            f"The judge model returned an incomplete response (reason: "
            f"{reason}). If the reason is max_output_tokens, raise max_tokens or lower "
            "reasoning_effort."
        )
    usage = response_data.get("usage") or {}
    return ChatMessage(
        role="assistant",
        content=content or (None if tool_calls else ""),
        tool_calls=tool_calls or None,
    ), {
        "prompt_tokens": usage.get("input_tokens"),
        "completion_tokens": usage.get("output_tokens"),
    }


# ---------------------------------------------------------------------------
# Context window management
# ---------------------------------------------------------------------------


def _get_max_context_tokens(provider: str, model: str) -> int | None:
    """Look up the max input token limit for a model from the vendored model catalog."""
    if info := _lookup_model_info(model, custom_llm_provider=provider):
        return info.get("max_input_tokens")
    return None


def _should_proactively_prune(
    usage: dict[str, Any],
    max_context_tokens: int | None,
    threshold: float = 0.85,
) -> bool:
    """Check if prompt token usage is approaching the context window limit.

    Uses the actual prompt_tokens count from the LLM response to decide
    whether to proactively prune the conversation history before the next call.
    """
    if max_context_tokens is None:
        return False
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        return False
    return prompt_tokens > max_context_tokens * threshold


# ---------------------------------------------------------------------------
# Response parsing and message management
# ---------------------------------------------------------------------------


def _parse_response_message(
    response_data: dict[str, Any],
    provider: "BaseProvider",
) -> tuple["ChatMessage", dict[str, Any]]:
    """Parse the assistant message and usage from a chat completions response.

    Uses the provider's adapter to transform the raw response into a
    normalized format, then extracts the assistant message and usage metadata.

    Returns:
        Tuple of (ChatMessage, usage_dict) where usage_dict has
        "prompt_tokens" and "completion_tokens" keys.
    """
    chat_response = provider.adapter_class.model_to_chat(response_data, provider.config)
    return _message_from_chat_response(chat_response)


def _message_from_chat_response(chat_response: Any) -> tuple["ChatMessage", dict[str, Any]]:
    """Extract the assistant message and token usage from a normalized chat response."""
    # Lazy import: mlflow.types.llm → mlflow.types.schema → numpy, which breaks
    # the skinny client. Must stay inside the function.
    from mlflow.types.llm import ChatMessage

    if not chat_response.choices:
        raise MlflowException("Empty choices in chat completions response")

    resp_msg = chat_response.choices[0].message
    content = resp_msg.content
    # Flatten list content (e.g. Anthropic text blocks) to string
    if isinstance(content, list):
        content = "\n".join(part.text for part in content if hasattr(part, "text") and part.text)
        content = content or None

    tool_calls_raw = None
    thought_signatures = []
    if resp_msg.tool_calls:
        # Convert gateway ToolCall objects back to dicts for ChatMessage auto-conversion
        tool_calls_raw = [
            {
                "id": tc.id,
                "type": getattr(tc, "type", "function"),
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in resp_msg.tool_calls
        ]
        thought_signatures = [getattr(tc, "thought_signature", None) for tc in resp_msg.tool_calls]

    # ChatMessage requires content when tool_calls is absent
    if content is None and not tool_calls_raw:
        content = ""

    usage = {}
    if chat_response.usage:
        usage = {
            "prompt_tokens": getattr(chat_response.usage, "prompt_tokens", None),
            "completion_tokens": getattr(chat_response.usage, "completion_tokens", None),
        }

    message = ChatMessage(
        role=resp_msg.role,
        content=content,
        tool_calls=tool_calls_raw,
    )
    setattr(message, _THOUGHT_SIGNATURES_ATTR, thought_signatures)
    return message, usage


# ---------------------------------------------------------------------------
# Single-shot gateway invocation (no tool calling)
# ---------------------------------------------------------------------------


def _is_chat_response(response_data: dict[str, Any], provider: "BaseProvider") -> bool:
    """Whether a JSON response is one that ``_parse_response_message`` can read."""
    try:
        chat_response = provider.adapter_class.model_to_chat(response_data, provider.config)
    except Exception:
        return False
    return bool(chat_response.choices)


def _get_base_url_fallback_endpoint(
    provider: str, provider_instance: "BaseProvider", base_url: str
) -> str | None:
    """Return ``base_url`` with the provider's chat path appended.

    For example, ``http://host/v1`` becomes ``http://host/v1/chat/completions`` for OpenAI and
    ``http://host/v1/messages`` for Anthropic. Returns None when there is nothing to fall back
    to: ``base_url`` already ends with that path, the path cannot be derived for the provider,
    or the provider is the MLflow AI Gateway, whose callers pass the full endpoint URL.
    """
    if provider == "gateway":
        return None

    # The chat path is whatever the provider appends to its own API base.
    try:
        default_base = provider_instance.base_url
        default_endpoint = provider_instance.get_endpoint_url("llm/v1/chat")
    except Exception:
        # Without a base_url fallback the request is sent as before, so a provider that
        # cannot report these must not make the call fail.
        return None
    if not (default_base and isinstance(default_base, str) and isinstance(default_endpoint, str)):
        return None

    parsed_base = urlparse(default_base)
    parsed_endpoint = urlparse(default_endpoint)
    base_path = parsed_base.path.rstrip("/")
    # The endpoint must extend the API base, or what follows the base is not a chat path
    # (e.g. sap-ai-core has no API base and takes its whole endpoint URL from an env var).
    if (parsed_base.scheme, parsed_base.netloc) != (
        parsed_endpoint.scheme,
        parsed_endpoint.netloc,
    ) or not parsed_endpoint.path.startswith(f"{base_path}/"):
        return None
    chat_path = parsed_endpoint.path[len(base_path) + 1 :]

    # base_url is the caller's and is sent as given first, so it is not validated here: a URL
    # that cannot be parsed gets no fallback, and its query string is kept as it is.
    try:
        parsed_url = urlparse(base_url)
    except ValueError:
        return None
    url_path = parsed_url.path.rstrip("/")
    if not chat_path or url_path.endswith(f"/{chat_path}"):
        return None
    return urlunparse(parsed_url._replace(path=f"{url_path}/{chat_path}"))


def _invoke_via_gateway(
    model_uri: str,
    provider: str,
    prompt: str | list[dict[str, str]],
    inference_params: dict[str, Any] | None = None,
    response_format: type[pydantic.BaseModel] | None = None,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> str:
    """
    Invoke the judge model via native AI Gateway adapters.

    Supports both string prompts (via ``score_model_on_payload``) and
    ChatMessage-style message lists (via the provider infrastructure).

    Args:
        model_uri: The full model URI.
        provider: The provider name.
        prompt: The prompt to evaluate. Either a string or a list of message dicts.
        inference_params: Optional dictionary of inference parameters to pass to the
            model (e.g., temperature, top_p, max_tokens).
        response_format: Optional Pydantic model class for structured output.
            Only used for ChatMessage-style prompts.
        base_url: Optional base URL to route requests through.
        extra_headers: Optional extra HTTP headers.

    Returns:
        The JSON response string from the model.

    Raises:
        MlflowException: If the provider is not supported or invocation fails.
    """
    if provider == "gateway":
        workspace_headers: dict[str, str] = {}
        if ws := get_request_workspace():
            workspace_headers[WORKSPACE_HEADER_NAME] = ws
        extra_headers = {
            **workspace_headers,
            **get_gateway_caller_headers(default=GatewayCaller.JUDGE),
            **(extra_headers or {}),
        }

    if isinstance(prompt, str):
        return score_model_on_payload(
            model_uri=model_uri,
            payload=prompt,
            eval_parameters=inference_params,
            extra_headers=extra_headers,
            proxy_url=base_url,
            endpoint_type=get_endpoint_type(model_uri) or EndpointType.LLM_V1_CHAT,
        )

    _, model_name = _parse_model_uri(model_uri)
    rf_dict = pydantic_to_response_format(response_format) if response_format else None
    return _call_llm_provider_api(
        provider,
        model_name,
        messages=prompt,
        eval_parameters=inference_params,
        extra_headers=extra_headers,
        proxy_url=base_url,
        response_format=rf_dict,
    )


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class GatewayAdapter(BaseJudgeAdapter):
    """Adapter for native AI Gateway providers."""

    @classmethod
    def is_applicable(
        cls,
        model_uri: str,
        prompt: str | list["ChatMessage"],
    ) -> bool:
        model_provider, _ = _parse_model_uri(model_uri)
        if not is_supported_provider(model_provider) and model_provider not in {
            "endpoints",
            "gateway",
        }:
            return False
        # "endpoints" (Databricks model serving) only supports string prompts
        # via score_model_on_payload; _get_provider_instance doesn't handle it.
        if isinstance(prompt, list) and model_provider == "endpoints":
            return False
        return True

    def _invoke(self, input_params: AdapterInvocationInput) -> AdapterInvocationOutput:
        # base_url and extra_headers are not supported for deployment endpoints
        if input_params.model_provider == "endpoints" and (
            input_params.base_url is not None or input_params.extra_headers is not None
        ):
            raise MlflowException(
                "base_url and extra_headers are not supported for deployment "
                "endpoints (endpoints:/...). The endpoint URL is determined by the "
                "deployment target configuration.",
                error_code=INVALID_PARAMETER_VALUE,
            )

        # For all providers except "endpoints", always use the tool-calling loop —
        # even when trace=None (no tools). _invoke_with_tools extracts token usage
        # from the API response which enables JUDGE_COST tracking.
        # "endpoints" (Databricks model serving) uses score_model_on_payload and
        # does not support the provider-based request/response transformation.
        # Bedrock calls go through boto3 and have no endpoint URL for the loop, so
        # judges without a trace use score_model_on_payload as well.
        if input_params.model_provider != "endpoints" and not (
            input_params.trace is None
            and normalize_provider_name(input_params.model_provider) == Provider.BEDROCK
        ):
            return self._invoke_with_tools(input_params)

        # "endpoints" provider: trace-based tool calling is not supported.
        if input_params.trace is not None:
            raise MlflowException(
                "Trace-based tool calling is not supported for deployment endpoints "
                "(endpoints:/...). Use a direct provider URI (e.g. openai:/gpt-4) instead.",
                error_code=BAD_REQUEST,
            )

        if isinstance(input_params.prompt, str):
            prompt = input_params.prompt
        else:
            prompt = [{"role": msg.role, "content": msg.content} for msg in input_params.prompt]

        response = _invoke_via_gateway(
            input_params.model_uri,
            input_params.model_provider,
            prompt,
            inference_params=input_params.inference_params,
            response_format=input_params.response_format,
            base_url=input_params.base_url,
            extra_headers=input_params.extra_headers,
        )

        cleaned_response = _strip_markdown_code_blocks(response)

        try:
            response_dict = json.loads(cleaned_response, strict=False)
        except json.JSONDecodeError as e:
            raise MlflowException(
                f"Failed to parse response from judge model. Response: {response}",
                error_code=BAD_REQUEST,
            ) from e

        feedback = Feedback(
            name=input_params.assessment_name,
            value=response_dict["result"],
            rationale=_sanitize_justification(response_dict.get("rationale", "")),
            source=AssessmentSource(
                source_type=AssessmentSourceType.LLM_JUDGE, source_id=input_params.model_uri
            ),
        )

        return AdapterInvocationOutput(feedback=feedback)

    def invoke_with_structured_output(
        self,
        model_uri: str,
        messages: list["ChatMessage"],
        output_schema: type[pydantic.BaseModel],
        trace: "Trace | None" = None,
        num_retries: int = 10,
        inference_params: dict[str, Any] | None = None,
    ) -> pydantic.BaseModel:
        """Invoke the model and parse the response into a Pydantic schema."""
        provider, model_name = _parse_model_uri(model_uri)

        output = self._invoke_and_handle_tools(
            provider=provider,
            model_name=model_name,
            messages=messages,
            trace=trace,
            num_retries=num_retries,
            response_format=output_schema,
            inference_params=inference_params,
        )

        cleaned_response = _strip_markdown_code_blocks(output.response)
        try:
            response_dict = json.loads(cleaned_response, strict=False)
        except json.JSONDecodeError as e:
            raise MlflowException(
                f"Failed to parse response from judge model. Response: {output.response}",
                error_code=BAD_REQUEST,
            ) from e
        return output_schema(**response_dict)

    def _invoke_with_tools(self, input_params: AdapterInvocationInput) -> AdapterInvocationOutput:
        """Invoke the judge model with trace-based tool calling support."""
        # Lazy import: mlflow.types.llm pulls in numpy via mlflow.types.schema
        from mlflow.types.llm import ChatMessage

        messages = (
            [ChatMessage(role="user", content=input_params.prompt)]
            if isinstance(input_params.prompt, str)
            else input_params.prompt
        )

        output = self._invoke_and_handle_tools(
            provider=input_params.model_provider,
            model_name=input_params.model_name,
            messages=messages,
            trace=input_params.trace,
            num_retries=input_params.num_retries,
            response_format=input_params.response_format,
            inference_params=input_params.inference_params,
            base_url=input_params.base_url,
            extra_headers=input_params.extra_headers,
            use_responses_api=input_params.model_api is ModelAPI.RESPONSES,
            max_iterations=input_params.max_iterations,
            tool_registry=input_params.tool_registry,
        )

        cleaned_response = _strip_markdown_code_blocks(output.response)

        try:
            response_dict = json.loads(cleaned_response, strict=False)
        except json.JSONDecodeError as e:
            raise MlflowException(
                f"Failed to parse response from judge model. Response: {output.response}",
                error_code=BAD_REQUEST,
            ) from e

        cost = None
        if output.num_prompt_tokens is not None and output.num_completion_tokens is not None:
            cost = _lookup_model_cost(
                input_params.model_uri,
                output.num_prompt_tokens,
                output.num_completion_tokens,
            )

        metadata = {}
        if cost is not None:
            metadata[AssessmentMetadataKey.JUDGE_COST] = cost
        if output.num_prompt_tokens is not None:
            metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] = output.num_prompt_tokens
        if output.num_completion_tokens is not None:
            metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] = output.num_completion_tokens
        metadata = metadata or None

        feedback = Feedback(
            name=input_params.assessment_name,
            value=response_dict["result"],
            rationale=_sanitize_justification(response_dict.get("rationale", "")),
            source=AssessmentSource(
                source_type=AssessmentSourceType.LLM_JUDGE, source_id=input_params.model_uri
            ),
            trace_id=input_params.trace.info.trace_id if input_params.trace else None,
            metadata=metadata,
        )

        return AdapterInvocationOutput(
            feedback=feedback,
            request_id=output.request_id,
            num_prompt_tokens=output.num_prompt_tokens,
            num_completion_tokens=output.num_completion_tokens,
            cost=cost,
        )

    # TODO: Consider extending _call_llm_provider_api to accept `tools` and return
    # the full ChatResponse (not just text). This would allow replacing the custom
    # send_chat_request + provider adapter calls below with a single shared util.
    def _invoke_and_handle_tools(
        self,
        provider: str,
        model_name: str,
        messages: list["ChatMessage"],
        trace: "Trace | None",
        num_retries: int,
        response_format: type[pydantic.BaseModel] | None = None,
        inference_params: dict[str, Any] | None = None,
        base_url: str | None = None,
        extra_headers: dict[str, str] | None = None,
        use_responses_api: bool = False,
        max_iterations: int | None = None,
        tool_registry: "JudgeToolRegistry | None" = None,
    ) -> InvokeOutput:
        """Run the tool-calling loop using the provider infrastructure for HTTP calls.

        With ``use_responses_api``, each turn is sent to the OpenAI Responses API instead of
        Chat Completions; messages are converted at the HTTP boundary so the loop is shared.
        """
        if normalize_provider_name(provider) == Provider.BEDROCK:
            return self._invoke_bedrock_converse(
                provider=provider,
                model_name=model_name,
                messages=messages,
                trace=trace,
                num_retries=num_retries,
                response_format=response_format,
                inference_params=inference_params,
                base_url=base_url,
                extra_headers=extra_headers,
                max_iterations=max_iterations,
                tool_registry=tool_registry,
            )

        # Lazy import: mlflow.types.llm pulls in numpy via mlflow.types.schema
        from mlflow.types.llm import ChatMessage

        # Resolve provider for config, URL, headers, and request/response transformation.
        # Each provider's get_endpoint_url() returns the full endpoint path
        # (e.g. OpenAI: .../chat/completions, Anthropic: .../messages).
        provider_instance = _get_provider_instance(provider, model_name, base_url=base_url)
        endpoint = base_url or provider_instance.get_endpoint_url("llm/v1/chat")
        # A base_url is sent to as given. If it turns out to be an API base (e.g. ".../v1")
        # rather than a full endpoint URL, send_chat_request falls back to this URL.
        fallback_endpoint = (
            _get_base_url_fallback_endpoint(provider, provider_instance, base_url)
            if base_url
            else None
        )
        if use_responses_api:
            endpoint = _get_responses_endpoint(endpoint)
            fallback_endpoint = None
        headers = dict(provider_instance.headers or {})
        # Tag gateway requests so the server can attribute traffic to the judge, or to the
        # built-in feature that runs it
        if provider == "gateway":
            headers.update(get_gateway_caller_headers(default=GatewayCaller.JUDGE))
            if ws := get_request_workspace():
                headers[WORKSPACE_HEADER_NAME] = ws
        if extra_headers:
            headers.update(extra_headers)

        judge_messages = [ChatMessage(role=msg.role, content=msg.content) for msg in messages]

        tools = []
        if trace is not None:
            judge_tools = (
                list_judge_tools() if tool_registry is None else tool_registry.list_tools()
            )
            tools = [tool.get_definition().to_dict() for tool in judge_tools]

        # Native ``reasoning.effort`` must not be overwritten by the adapter's ``reasoning_effort``.
        if use_responses_api and (
            effort := ((inference_params or {}).get("reasoning") or {}).get("effort")
        ):
            inference_params = {"reasoning_effort": effort, **inference_params}
        # The tools rule is Chat Completions only: the Responses API accepts tools with reasoning.
        inference_params = _adapt_chat_params(
            provider, model_name, inference_params, has_tools=bool(tools) and not use_responses_api
        )

        # Each API rejects structured output on its own terms, so cache them separately.
        capability_key = f"{provider}/{model_name}" + ("/responses" if use_responses_api else "")
        include_response_format = _MODEL_RESPONSE_FORMAT_CAPABILITIES.get(capability_key, True)

        max_context_tokens = _get_max_context_tokens(provider, model_name)
        if max_iterations is None:
            max_iterations = MLFLOW_JUDGE_MAX_ITERATIONS.get()
        iteration_count = 0
        total_prompt_tokens: int | None = None
        total_completion_tokens: int | None = None

        while True:
            iteration_count += 1
            if iteration_count > max_iterations:
                _raise_iteration_limit_exceeded(max_iterations)

            try:
                payload = _build_request(
                    messages=judge_messages,
                    tools=tools or None,
                    response_format=response_format,
                    include_response_format=include_response_format,
                    inference_params=inference_params,
                )

                # Use the provider adapter to transform the request
                # (e.g. adds model name, converts tool format for Anthropic)
                chat_payload = (
                    _chat_payload_to_responses(payload, model_name)
                    if use_responses_api
                    else provider_instance.adapter_class.chat_to_model(
                        payload, provider_instance.config
                    )
                )

                try:
                    response_data = send_chat_request(
                        endpoint=endpoint,
                        headers=headers,
                        payload=chat_payload,
                        num_retries=num_retries,
                        fallback_endpoint=fallback_endpoint,
                        is_chat_response=functools.partial(
                            _is_chat_response, provider=provider_instance
                        ),
                        auth=get_server_gateway_request_auth() if provider == "gateway" else None,
                    )
                except ChatCompletionError as e:
                    if e.is_context_window_error:
                        pruned = _remove_oldest_tool_call_pair(judge_messages)
                        if pruned is None:
                            raise MlflowException(
                                "Context window exceeded and there are no tool calls to "
                                "truncate. The initial prompt may be too long for the "
                                "model's context window."
                            ) from e
                        judge_messages = pruned
                        continue

                    if (
                        e.status_code == 400
                        and include_response_format
                        and is_response_format_error(e.message)
                    ):
                        _logger.debug(
                            f"Model {provider}/{model_name} may not support structured "
                            f"outputs. Error: {e.message}. Falling back to unstructured "
                            f"response.",
                        )
                        _MODEL_RESPONSE_FORMAT_CAPABILITIES[capability_key] = False
                        include_response_format = False
                        continue

                    # Map HTTP status codes to appropriate MLflow error codes
                    if e.status_code == 400:
                        error_code = BAD_REQUEST
                    elif e.status_code in (401, 403):
                        error_code = INVALID_PARAMETER_VALUE
                    else:
                        error_code = INTERNAL_ERROR

                    message = f"Failed to invoke judge model: {e.message}"
                    # With a custom base_url, a wrong URL path is a likely cause, and the
                    # response body often does not show which URL was called. An empty body
                    # says nothing at all, so name the URL and status then too.
                    if (base_url or not str(e.message or "").strip()) and e.endpoint:
                        message += (
                            f" (request to {redact_url(e.endpoint)} returned HTTP {e.status_code}"
                        )
                        if e.other_url_failure:
                            message += f"; {e.other_url_failure}"
                        message += ")"

                    raise MlflowException(message, error_code=error_code) from e

                # Use the provider adapter to normalize the response
                message, usage = (
                    _parse_responses_message(response_data)
                    if use_responses_api
                    else _parse_response_message(response_data, provider_instance)
                )

                if (prompt_tokens := usage.get("prompt_tokens")) is not None:
                    total_prompt_tokens = (total_prompt_tokens or 0) + prompt_tokens
                if (completion_tokens := usage.get("completion_tokens")) is not None:
                    total_completion_tokens = (total_completion_tokens or 0) + completion_tokens

                if not message.tool_calls:
                    return InvokeOutput(
                        response=message.content,
                        request_id=response_data.get("id"),
                        num_prompt_tokens=total_prompt_tokens,
                        num_completion_tokens=total_completion_tokens,
                    )

                judge_messages.append(message)
                tool_response_messages = _process_tool_calls(
                    tool_calls=message.tool_calls, trace=trace, registry=tool_registry
                )
                judge_messages.extend(tool_response_messages)

                # Proactively prune if approaching context window limit,
                # using the actual prompt_tokens from the LLM response.
                if _should_proactively_prune(usage, max_context_tokens):
                    pruned = _remove_oldest_tool_call_pair(judge_messages)
                    if pruned is not None:
                        _logger.debug(
                            f"Proactively pruned conversation history "
                            f"(prompt_tokens={usage.get('prompt_tokens')}, "
                            f"max={max_context_tokens})"
                        )
                        judge_messages = pruned

            except MlflowException:
                raise
            except Exception as e:
                raise MlflowException(
                    f"Failed to invoke the judge model: {e}",
                    error_code=INTERNAL_ERROR,
                ) from e

    def _invoke_bedrock_converse(
        self,
        provider: str,
        model_name: str,
        messages: list["ChatMessage"],
        trace: "Trace | None",
        num_retries: int,
        response_format: type[pydantic.BaseModel] | None = None,
        inference_params: dict[str, Any] | None = None,
        base_url: str | None = None,
        extra_headers: dict[str, str] | None = None,
        max_iterations: int | None = None,
        tool_registry: "JudgeToolRegistry | None" = None,
    ) -> InvokeOutput:
        """Run the judge tool-calling loop against the Amazon Bedrock Converse API."""
        from mlflow.gateway.exceptions import AIGatewayException
        from mlflow.gateway.providers.bedrock import AmazonBedrockProvider
        from mlflow.types.llm import ChatMessage

        if base_url or extra_headers:
            _logger.warning(
                "Proxy URL and extra headers are not supported for Bedrock LLMs. "
                "Ignoring the provided proxy URL and extra headers.",
            )

        provider_instance = _get_provider_instance(provider, model_name)
        judge_messages = [ChatMessage(role=msg.role, content=msg.content) for msg in messages]

        tools = []
        if trace is not None:
            judge_tools = (
                list_judge_tools() if tool_registry is None else tool_registry.list_tools()
            )
            tools = [tool.get_definition().to_dict() for tool in judge_tools]

        inference_params = _adapt_chat_params(
            provider, model_name, inference_params, has_tools=bool(tools)
        )

        # ``amazon-bedrock`` is an alias. The model catalog is published under ``bedrock``.
        catalog_provider = normalize_provider_name(provider)
        capability_key = f"{catalog_provider}/{model_name}"
        include_response_format = _MODEL_RESPONSE_FORMAT_CAPABILITIES.get(capability_key, True)
        max_context_tokens = _get_max_context_tokens(catalog_provider, model_name)
        if max_iterations is None:
            max_iterations = MLFLOW_JUDGE_MAX_ITERATIONS.get()
        iteration_count = 0
        total_prompt_tokens: int | None = None
        total_completion_tokens: int | None = None

        while True:
            iteration_count += 1
            if iteration_count > max_iterations:
                _raise_iteration_limit_exceeded(max_iterations)

            try:
                payload = _build_request(
                    messages=judge_messages,
                    tools=tools or None,
                    response_format=response_format,
                    include_response_format=include_response_format,
                    inference_params=inference_params,
                )
                try:
                    chat_response = _invoke_bedrock_converse_with_retries(
                        provider_instance, payload, num_retries
                    )
                except AIGatewayException as e:
                    if AmazonBedrockProvider.is_context_window_error(e.detail):
                        pruned = _remove_oldest_tool_call_pair(judge_messages)
                        if pruned is None:
                            raise MlflowException(
                                "Context window exceeded and there are no tool calls to "
                                "truncate. The initial prompt may be too long for the "
                                "model's context window."
                            ) from e
                        judge_messages = pruned
                        continue

                    if (
                        e.status_code == 400
                        and include_response_format
                        and (
                            is_response_format_error(e.detail)
                            or AmazonBedrockProvider.is_structured_output_error(e.detail)
                        )
                    ):
                        _logger.debug(
                            f"Model {provider}/{model_name} may not support structured "
                            f"outputs. Error: {e.detail}. Falling back to unstructured "
                            "response.",
                        )
                        _MODEL_RESPONSE_FORMAT_CAPABILITIES[capability_key] = False
                        include_response_format = False
                        continue

                    if e.status_code == 400:
                        error_code = BAD_REQUEST
                    elif e.status_code in (401, 403):
                        error_code = INVALID_PARAMETER_VALUE
                    else:
                        error_code = INTERNAL_ERROR
                    raise MlflowException(
                        f"Failed to invoke judge model: {e.detail}",
                        error_code=error_code,
                    ) from e

                message, usage = _message_from_chat_response(chat_response)

                if (prompt_tokens := usage.get("prompt_tokens")) is not None:
                    total_prompt_tokens = (total_prompt_tokens or 0) + prompt_tokens
                if (completion_tokens := usage.get("completion_tokens")) is not None:
                    total_completion_tokens = (total_completion_tokens or 0) + completion_tokens

                if not message.tool_calls:
                    return InvokeOutput(
                        response=message.content,
                        request_id=None,
                        num_prompt_tokens=total_prompt_tokens,
                        num_completion_tokens=total_completion_tokens,
                    )

                judge_messages.append(message)
                tool_response_messages = _process_tool_calls(
                    tool_calls=message.tool_calls, trace=trace, registry=tool_registry
                )
                judge_messages.extend(tool_response_messages)

                if _should_proactively_prune(usage, max_context_tokens):
                    pruned = _remove_oldest_tool_call_pair(judge_messages)
                    if pruned is not None:
                        _logger.debug(
                            f"Proactively pruned conversation history "
                            f"(prompt_tokens={usage.get('prompt_tokens')}, "
                            f"max={max_context_tokens})"
                        )
                        judge_messages = pruned

            except MlflowException:
                raise
            except Exception as e:
                raise MlflowException(
                    f"Failed to invoke the judge model: {e}",
                    error_code=INTERNAL_ERROR,
                ) from e


def _invoke_bedrock_converse_with_retries(
    provider: "BaseProvider",
    payload: dict[str, Any],
    num_retries: int,
):
    """Call ``invoke_converse``, retrying throttling and transient server errors."""
    from mlflow.gateway.exceptions import AIGatewayException

    last_error: AIGatewayException | None = None
    for attempt in range(1 + num_retries):
        try:
            return provider.invoke_converse(payload)
        except AIGatewayException as e:
            if e.status_code not in _BEDROCK_RETRY_STATUS_CODES or attempt >= num_retries:
                raise
            last_error = e
            _sleep_with_backoff(attempt)
    raise last_error
