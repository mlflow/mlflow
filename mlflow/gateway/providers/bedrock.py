import asyncio
import base64
import json
import queue
import time
from collections.abc import Callable
from enum import Enum
from typing import Any, AsyncIterable
from urllib.parse import quote

from mlflow.gateway.config import (
    AmazonBedrockConfig,
    AWSBearerToken,
    AWSIdAndKey,
    AWSRole,
    EndpointConfig,
)
from mlflow.gateway.constants import (
    MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS,
)
from mlflow.gateway.exceptions import AIGatewayConfigException, AIGatewayException
from mlflow.gateway.providers.anthropic import (
    AnthropicAdapter,
    _extract_anthropic_passthrough_token_usage,
    _extract_anthropic_streaming_token_usage,
    _normalize_anthropic_input_tokens,
)
from mlflow.gateway.providers.base import (
    BaseProvider,
    PassthroughAction,
    ProviderAdapter,
    _drop_client_auth_headers,
)
from mlflow.gateway.providers.cohere import CohereAdapter
from mlflow.gateway.providers.utils import (
    rename_payload_keys,
    run_tracked_call_in_thread,
    send_request,
    send_stream_request,
)
from mlflow.gateway.schemas import chat, completions, embeddings
from mlflow.tracing.constant import TokenUsageKey
from mlflow.tracing.fluent import get_current_active_span

AWS_BEDROCK_ANTHROPIC_MAXIMUM_MAX_TOKENS = 8191

# HTTP status for the retryable exception frames InvokeModelWithResponseStream can send after
# the stream has started. Other exception frames map to 502.
_BEDROCK_STREAM_EXCEPTION_STATUS = {
    "throttlingException": 429,
    "serviceUnavailableException": 503,
    "modelTimeoutException": 408,
}

# boto3 ClientError codes from bedrock-runtime Converse, for the synchronous path that judges
# and scorers use. The gateway server maps errors separately.
_BEDROCK_CLIENT_ERROR_STATUS = {
    "AccessDeniedException": 403,
    "IncompleteSignature": 403,
    "InvalidSignatureException": 403,
    "NotAuthorized": 403,
    "UnrecognizedClientException": 403,
    "ValidationException": 400,
    "ResourceNotFoundException": 404,
    "ThrottlingException": 429,
    "ServiceQuotaExceededException": 429,
    "ModelTimeoutException": 408,
    "ModelNotReadyException": 429,
    "ModelErrorException": 424,
    "InternalServerException": 500,
    "ServiceUnavailableException": 503,
}


async def _event_stream_to_anthropic_sse(stream: AsyncIterable[bytes]) -> AsyncIterable[bytes]:
    """Re-emit a Bedrock InvokeModelWithResponseStream body as Anthropic server-sent events.

    Bedrock streams in the AWS event stream binary format, with each Anthropic streaming event
    base64-encoded in a ``chunk`` frame. Anthropic clients, and the gateway's usage and trace
    parsing, expect SSE.
    """
    from fastapi import HTTPException

    try:
        from botocore.eventstream import EventStreamBuffer
    except ImportError:
        raise ImportError(
            "Streaming the Anthropic Messages passthrough on Amazon Bedrock requires boto3. "
            "Install it with: pip install boto3"
        )

    buffer = EventStreamBuffer()
    async for data in stream:
        buffer.add_data(data)
        for message in buffer:
            if message.headers.get(":message-type") != "event":
                error_type = message.headers.get(":exception-type") or message.headers.get(
                    ":error-code"
                )
                detail = message.payload.decode("utf-8", errors="replace") or message.headers.get(
                    ":error-message", ""
                )
                # HTTPException, like `send_stream_request` raises for an error before the first
                # frame, so the status also reaches the SSE error chunk the client receives.
                raise HTTPException(
                    status_code=_BEDROCK_STREAM_EXCEPTION_STATUS.get(error_type, 502),
                    detail=f"Amazon Bedrock returned {error_type} while streaming: {detail}",
                )
            if message.headers.get(":event-type") != "chunk":
                continue
            event = base64.b64decode(json.loads(message.payload)["bytes"])
            event_type = json.loads(event)["type"]
            yield b"event: " + event_type.encode() + b"\ndata: " + event + b"\n\n"


class AmazonBedrockAnthropicAdapter(AnthropicAdapter):
    @classmethod
    def chat_to_model(cls, payload, config):
        payload = super().chat_to_model(payload, config)
        # "model" keys are not supported in Bedrock"
        payload.pop("model", None)
        payload["anthropic_version"] = "bedrock-2023-05-31"
        return payload

    @classmethod
    def completions_to_model(cls, payload, config):
        payload = super().completions_to_model(payload, config)

        if "\n\nHuman:" not in payload.get("stop_sequences", []):
            payload.setdefault("stop_sequences", []).append("\n\nHuman:")

        payload["max_tokens_to_sample"] = min(
            payload.get("max_tokens_to_sample", MLFLOW_AI_GATEWAY_ANTHROPIC_DEFAULT_MAX_TOKENS),
            AWS_BEDROCK_ANTHROPIC_MAXIMUM_MAX_TOKENS,
        )
        payload["anthropic_version"] = "bedrock-2023-05-31"

        # "model" keys are not supported in Bedrock"
        payload.pop("model", None)
        return payload

    @classmethod
    def model_to_completions(cls, payload, config):
        payload["model"] = config.model.name
        return super().model_to_completions(payload, config)


def _reject_top_k(payload, model_family):
    # Bedrock silently ignores keys it does not recognize, so forwarding `top_k` would succeed
    # without applying top-k sampling.
    if "top_k" in payload:
        raise AIGatewayException(
            status_code=422,
            detail=f"'top_k' is not supported for {model_family} models.",
        )


class AWSTitanAdapter(ProviderAdapter):
    # NB: The penalty parameters are deliberately left unmapped. Titan's textGenerationConfig
    # accepts only maxTokenCount, stopSequences, temperature and topP, so renaming them would
    # forward a key Bedrock still ignores. `top_k` has no Titan equivalent and is rejected.
    @classmethod
    def completions_to_model(cls, payload, config):
        _reject_top_k(payload, "AWS Titan")
        n = payload.pop("n", 1)
        if n != 1:
            raise AIGatewayException(
                status_code=422,
                detail=f"'n' must be '1' for AWS Titan models. Received value: '{n}'.",
            )

        # Titan requires topP to be strictly greater than 0, while MLflow accepts 0.
        top_p = payload.get("top_p")
        if top_p == 0:
            raise AIGatewayException(
                status_code=422,
                detail=(
                    "'top_p' must be greater than 0 for AWS Titan models. "
                    f"Received value: '{top_p}'."
                ),
            )

        # The range of Titan's temperature is 0-1, but ours is 0-2, so we halve it
        if "temperature" in payload:
            payload["temperature"] = 0.5 * payload["temperature"]
        return {
            "inputText": payload.pop("prompt"),
            "textGenerationConfig": rename_payload_keys(
                payload,
                {"max_tokens": "maxTokenCount", "stop": "stopSequences", "top_p": "topP"},
            ),
        }

    @classmethod
    def model_to_completions(cls, resp, config):
        return completions.ResponsePayload(
            created=int(time.time()),
            object="text_completion",
            model=config.model.name,
            choices=[
                completions.Choice(
                    index=idx,
                    text=candidate.get("outputText"),
                    finish_reason=None,
                )
                for idx, candidate in enumerate(resp.get("results", []))
            ],
            usage=completions.CompletionsUsage(
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
            ),
        )

    @classmethod
    def embeddings_to_model(cls, payload, config):
        raise NotImplementedError

    @classmethod
    def model_to_embeddings(cls, resp, config):
        raise NotImplementedError


class AI21Adapter(ProviderAdapter):
    # NB: `top_k` is rejected rather than mapped. Jurassic models expose `topKReturn`,
    # which controls how many alternative tokens are reported rather than top-k
    # sampling, so mapping `top_k` onto it would change the response instead of the
    # sampling behaviour. The penalty parameters are objects here, not scalars, so
    # they need a structural transform rather than a rename.
    @classmethod
    def completions_to_model(cls, payload, config):
        _reject_top_k(payload, "AI21 Labs")
        return rename_payload_keys(
            payload,
            {
                "stop": "stopSequences",
                "n": "numResults",
                "max_tokens": "maxTokens",
                "top_p": "topP",
            },
        )

    @classmethod
    def model_to_completions(cls, resp, config):
        return completions.ResponsePayload(
            created=int(time.time()),
            object="text_completion",
            model=config.model.name,
            choices=[
                completions.Choice(
                    index=idx,
                    text=candidate.get("data", {}).get("text"),
                    finish_reason=None,
                )
                for idx, candidate in enumerate(resp.get("completions", []))
            ],
            usage=completions.CompletionsUsage(
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
            ),
        )

    @classmethod
    def embeddings_to_model(cls, payload, config):
        raise NotImplementedError

    @classmethod
    def model_to_embeddings(cls, resp, config):
        raise NotImplementedError


class AmazonBedrockModelProvider(Enum):
    AMAZON = "amazon"
    COHERE = "cohere"
    AI21 = "ai21"
    ANTHROPIC = "anthropic"

    @property
    def adapter_class(self) -> type[ProviderAdapter]:
        return AWS_MODEL_PROVIDER_TO_ADAPTER.get(self)

    @classmethod
    def of_str(cls, name: str):
        name = name.lower()

        for opt in cls:
            if opt.name.lower() in name or opt.value.lower() in name:
                return opt


AWS_MODEL_PROVIDER_TO_ADAPTER = {
    AmazonBedrockModelProvider.COHERE: CohereAdapter,
    AmazonBedrockModelProvider.ANTHROPIC: AmazonBedrockAnthropicAdapter,
    AmazonBedrockModelProvider.AMAZON: AWSTitanAdapter,
    AmazonBedrockModelProvider.AI21: AI21Adapter,
}


class AmazonBedrockProvider(BaseProvider):
    DISPLAY_NAME = "Amazon Bedrock"
    CONFIG_TYPE = AmazonBedrockConfig

    PASSTHROUGH_PROVIDER_PATHS = {
        PassthroughAction.ANTHROPIC_MESSAGES: "model/{model}/invoke",
    }

    def get_provider_name(self) -> str:
        return "bedrock"

    def _supports_cache_control(self) -> bool:
        # Converse takes prompt caching checkpoints only for Claude and Amazon Nova models:
        # https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
        # Other models, and inference profile ARNs that do not name the model, get the
        # markers removed, so their requests stay as they were.
        model_name = (self.config.model.name or "").lower()
        return "anthropic" in model_name or "amazon.nova" in model_name

    def __init__(self, config: EndpointConfig, enable_tracing: bool = False):
        super().__init__(config, enable_tracing=enable_tracing)

        if config.model.config is None or not isinstance(config.model.config, AmazonBedrockConfig):
            raise TypeError(f"Invalid config type {config.model.config}")
        self.bedrock_config: AmazonBedrockConfig = config.model.config
        self._client = None
        self._client_created = 0

    @property
    def _is_token_auth(self) -> bool:
        return isinstance(self.bedrock_config.aws_config, AWSBearerToken)

    @property
    def supports_chat_streaming(self) -> bool:
        return not self._is_token_auth

    def _client_expired(self):
        if not isinstance(self.bedrock_config.aws_config, AWSRole):
            return False

        return (
            (time.monotonic_ns() - self._client_created)
            >= (self.bedrock_config.aws_config.session_length_seconds) * 1_000_000_000,
        )

    def get_bedrock_client(self):
        try:
            import boto3
            import botocore.exceptions
        except ImportError:
            raise ImportError("Bedrock provider requires boto3. Install it with: pip install boto3")

        if self._client is not None and not self._client_expired():
            return self._client

        session = boto3.Session(**self._construct_session_args())

        try:
            self._client = session.client(
                service_name="bedrock-runtime", **self._construct_client_args(session)
            )
            self._client_created = time.monotonic_ns()
            return self._client
        except botocore.exceptions.UnknownServiceError as e:
            raise AIGatewayConfigException(
                "Cannot create Amazon Bedrock client; ensure boto3/botocore "
                "linked from the Amazon Bedrock user guide are installed. "
                "Otherwise likely missing credentials or accessing account without to "
                "Amazon Bedrock Private Preview"
            ) from e

    def _construct_session_args(self):
        session_args = {
            "region_name": self.bedrock_config.aws_config.aws_region,
        }

        return {k: v for k, v in session_args.items() if v}

    def _construct_client_args(self, session):
        aws_config = self.bedrock_config.aws_config

        if isinstance(aws_config, AWSRole):
            role = session.client(service_name="sts").assume_role(
                RoleArn=aws_config.aws_role_arn,
                RoleSessionName="ai-gateway-bedrock",
                DurationSeconds=aws_config.session_length_seconds,
            )
            return {
                "aws_access_key_id": role["Credentials"]["AccessKeyId"],
                "aws_secret_access_key": role["Credentials"]["SecretAccessKey"],
                "aws_session_token": role["Credentials"]["SessionToken"],
            }
        elif isinstance(aws_config, AWSIdAndKey):
            return {
                "aws_access_key_id": aws_config.aws_access_key_id,
                "aws_secret_access_key": aws_config.aws_secret_access_key,
                "aws_session_token": aws_config.aws_session_token,
            }
        else:
            # TODO: handle session token authentication
            return {}

    @property
    def _underlying_provider(self):
        if (not self.config.model.name) or "." not in self.config.model.name:
            return None
        return AmazonBedrockModelProvider.of_str(self.config.model.name)

    @property
    def adapter_class(self) -> type[ProviderAdapter]:
        provider = self._underlying_provider
        if not provider:
            raise AIGatewayException(
                status_code=422,
                detail=f"Unknown Amazon Bedrock model type {self._underlying_provider}",
            )
        adapter = provider.adapter_class
        if not adapter:
            raise AIGatewayException(
                status_code=422,
                detail=f"Don't know how to handle {self._underlying_provider} for Amazon Bedrock",
            )
        return adapter

    def _request(self, body):
        import botocore.exceptions

        try:
            response = self.get_bedrock_client().invoke_model(
                body=json.dumps(body).encode(),
                modelId=self.config.model.name,
                # defaults
                # save=False,
                accept="application/json",
                contentType="application/json",
            )
            return json.loads(response.get("body").read())

        # TODO work though botocore.exceptions to make this catchable.
        # except botocore.exceptions.ValidationException as e:
        #     raise HTTPException(status_code=422, detail=str(e)) from e

        except botocore.exceptions.ReadTimeoutError as e:
            raise AIGatewayException(status_code=408) from e

    # ---- Converse API helpers ----

    def _build_converse_kwargs(
        self, messages: list[dict[str, Any]], payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Build kwargs for the Converse API call."""
        guardrail_config = self._build_guardrail_config()
        system_prompts = []
        converse_messages = []

        index = 0
        while index < len(messages):
            msg = messages[index]
            role = msg.get("role", "user")
            content = self._normalize_content_text(msg.get("content"))
            # With a `cache_control` marker, the parts become text blocks with a cachePoint
            # after each marked part. Without one, the content stays a single text block.
            blocks = self._to_converse_cached_blocks(msg.get("content")) or [{"text": content}]

            if role == "system":
                # Bedrock assesses a system prompt against the guardrail only when it is wrapped
                # in ``guardContent``; a plain ``text`` block would let a caller smuggle input
                # past the guardrail's checks by sending it with the system role.
                system_prompts.extend(
                    {"guardContent": {"text": {"text": block["text"]}}}
                    if guardrail_config and "text" in block
                    else block
                    for block in blocks
                )
            elif role == "assistant":
                assistant_content = []
                if tool_calls := msg.get("tool_calls"):
                    if content:
                        assistant_content.extend(blocks)
                    for tool_call in tool_calls:
                        tool_function = tool_call.get("function") or {}
                        tool_call_id = tool_call.get("id", "")
                        tool_call_name = tool_function.get("name")
                        if not isinstance(tool_call_name, str) or not tool_call_name.strip():
                            raise AIGatewayException(
                                status_code=422,
                                detail=(
                                    "Invalid assistant tool call: missing function name for "
                                    f"tool_call_id={tool_call_id}."
                                ),
                            )

                        arguments = tool_function.get("arguments")
                        if arguments is not None:
                            try:
                                if not isinstance(arguments, str) or not arguments.strip():
                                    raise ValueError
                                tool_input = json.loads(arguments)
                            except (TypeError, ValueError, json.JSONDecodeError) as e:
                                raise AIGatewayException(
                                    status_code=422,
                                    detail=(
                                        "Invalid assistant tool call arguments: not valid JSON for "
                                        f"tool_call_id={tool_call_id}, "
                                        f"tool_name={tool_call_name}."
                                    ),
                                ) from e
                        else:
                            tool_input = {}
                        assistant_content.append({
                            "toolUse": {
                                "toolUseId": tool_call_id,
                                "name": tool_call_name,
                                "input": tool_input,
                            }
                        })
                else:
                    assistant_content.extend(blocks)
                converse_messages.append({
                    "role": "assistant",
                    "content": assistant_content,
                })
            elif role == "tool":
                tool_result_content = []
                while index < len(messages) and messages[index].get("role") == "tool":
                    tool_msg = messages[index]
                    tool_result_content.append({
                        "toolResult": {
                            "toolUseId": tool_msg.get("tool_call_id", ""),
                            "content": [
                                {"text": self._normalize_content_text(tool_msg.get("content"))}
                            ],
                        }
                    })
                    # A tool result is sent as one text, so a cachePoint can only go after the
                    # whole result. Accept a single marker on its last text part, and reject
                    # any other placement instead of moving or dropping markers silently.
                    if cache_controls := self._cache_controls(tool_msg.get("content")):
                        text_parts = [
                            part
                            for part in tool_msg["content"]
                            if isinstance(part, dict) and part.get("type") == "text"
                        ]
                        if len(cache_controls) != 1 or not text_parts[-1].get("cache_control"):
                            raise AIGatewayException(
                                status_code=422,
                                detail=(
                                    "Amazon Bedrock tool results support a single cache_control "
                                    "marker on the last text part only."
                                ),
                            )
                        tool_result_content.append({
                            "cachePoint": self._to_cache_point(cache_controls[0])
                        })
                    index += 1
                converse_messages.append({
                    "role": "user",
                    "content": tool_result_content,
                })
                continue
            else:
                converse_messages.append({
                    "role": "user",
                    "content": blocks,
                })
            index += 1

        kwargs = {
            "modelId": self.config.model.name,
            "messages": converse_messages,
        }

        if system_prompts:
            kwargs["system"] = system_prompts

        # Build inferenceConfig from OpenAI params
        inference_config = {}
        if "temperature" in payload:
            inference_config["temperature"] = payload["temperature"]
        if "top_p" in payload:
            inference_config["topP"] = payload["top_p"]
        if max_tokens := payload.get("max_tokens") or payload.get("max_completion_tokens"):
            inference_config["maxTokens"] = max_tokens
        if "stop" in payload:
            stop = payload["stop"]
            inference_config["stopSequences"] = stop if isinstance(stop, list) else [stop]

        if inference_config:
            kwargs["inferenceConfig"] = inference_config

        # Convert tools to Bedrock format
        if tools := payload.get("tools"):
            bedrock_tools = []
            for tool in tools:
                if tool.get("type") == "function":
                    func = tool["function"]
                    # `description` and `parameters` are optional in OpenAI tool definitions,
                    # but Converse rejects an empty description and requires an object schema.
                    tool_spec = {
                        "name": func["name"],
                        "inputSchema": {
                            "json": func.get("parameters") or {"type": "object", "properties": {}}
                        },
                    }
                    if description := func.get("description"):
                        tool_spec["description"] = description
                    bedrock_tools.append({"toolSpec": tool_spec})
            if bedrock_tools:
                kwargs["toolConfig"] = {"tools": bedrock_tools}

        if guardrail_config:
            kwargs["guardrailConfig"] = guardrail_config

        return kwargs

    def _build_guardrail_config(self) -> dict[str, str] | None:
        """Build the Converse API ``guardrailConfig`` from the endpoint's guardrail settings."""
        guardrail = self.bedrock_config.guardrail_config
        if not guardrail:
            return None

        guardrail_config = {
            "guardrailIdentifier": guardrail.guardrail_identifier,
            "guardrailVersion": guardrail.guardrail_version,
        }
        if guardrail.trace:
            guardrail_config["trace"] = guardrail.trace
        return guardrail_config

    @staticmethod
    def _cache_controls(content: Any) -> list[dict[str, Any]]:
        """Return the `cache_control` markers on the text content parts, in order."""
        if not isinstance(content, list):
            return []
        return [
            part["cache_control"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and part.get("cache_control")
        ]

    @staticmethod
    def _to_cache_point(cache_control: dict[str, Any]) -> dict[str, Any]:
        cache_point = {"type": "default"}
        # 5 minutes is the default TTL, so it is not sent: models that support only 5 minutes
        # can reject the `ttl` field. Any other value is sent as is, so Bedrock reports a
        # value it does not support:
        # https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_CachePointBlock.html
        if (ttl := cache_control.get("ttl")) and ttl != "5m":
            cache_point["ttl"] = ttl
        return cache_point

    @classmethod
    def _to_converse_cached_blocks(cls, content: Any) -> list[dict[str, Any]] | None:
        """Convert content parts with a `cache_control` marker to Converse content blocks.

        Each marked text part is followed by a ``cachePoint`` block. Text parts between two
        markers are joined with newlines, like ``_normalize_content_text`` does, so the model
        gets the same text. Non-text parts are dropped, as they are without a marker, and so
        is any marker on them. Returns None when no text part carries a marker.
        """
        if not cls._cache_controls(content):
            return None
        blocks = []
        texts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text":
                continue
            texts.append(part.get("text", ""))
            if cache_control := part.get("cache_control"):
                blocks.append({"text": "\n".join(texts)})
                blocks.append({"cachePoint": cls._to_cache_point(cache_control)})
                texts = []
        if texts:
            blocks.append({"text": "\n".join(texts)})
        return blocks

    @staticmethod
    def _normalize_content_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, list):
            return "\n".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return str(content)

    def _converse_to_chat_response(self, response: dict[str, Any]) -> chat.ResponsePayload:
        """Convert Bedrock Converse response to OpenAI chat format."""
        output = response.get("output", {})
        message = output.get("message", {})
        content_blocks = message.get("content", [])

        text_parts = []
        tool_calls = []

        for block in content_blocks:
            if "text" in block:
                text_parts.append(block["text"])
            elif "toolUse" in block:
                tool_use = block["toolUse"]
                tool_calls.append(
                    chat.ToolCall(
                        id=tool_use.get("toolUseId", ""),
                        type="function",
                        function=chat.Function(
                            name=tool_use.get("name", ""),
                            arguments=json.dumps(tool_use.get("input", {})),
                        ),
                    )
                )

        usage = response.get("usage", {})
        finish_reason = self._map_stop_reason(response.get("stopReason", "end_turn"))

        return chat.ResponsePayload(
            created=int(time.time()),
            object="chat.completion",
            model=self.config.model.name,
            choices=[
                chat.Choice(
                    index=0,
                    message=chat.ResponseMessage(
                        role="assistant",
                        content="\n".join(text_parts) if text_parts else None,
                        tool_calls=tool_calls or None,
                    ),
                    finish_reason=finish_reason,
                )
            ],
            usage=self._build_chat_usage(usage),
        )

    # ---- Synchronous Converse for judges and scorers ----

    @staticmethod
    def _map_tool_choice(tool_choice: Any) -> dict[str, Any] | None:
        match tool_choice:
            case "auto":
                return {"auto": {}}
            case "required":
                return {"any": {}}
            case {"type": "function", "function": {"name": str(name)}} if name:
                return {"tool": {"name": name}}
            case _:
                return None

    @staticmethod
    def _output_config_from_response_format(response_format: Any) -> dict[str, Any] | None:
        """Map an OpenAI ``response_format`` payload to Converse ``outputConfig``.

        Bedrock expects the JSON Schema as a string. Models that do not support structured
        outputs reject ``outputConfig``; callers retry without it.
        """
        if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
            return None
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict):
            return None
        schema = spec.get("schema")
        if not isinstance(schema, dict):
            return None

        json_schema: dict[str, Any] = {"schema": json.dumps(schema)}
        if name := spec.get("name"):
            json_schema["name"] = name
        if description := spec.get("description"):
            json_schema["description"] = description
        return {
            "textFormat": {
                "type": "json_schema",
                "structure": {"jsonSchema": json_schema},
            }
        }

    @staticmethod
    def is_structured_output_error(detail: str) -> bool:
        lower = detail.lower()
        return (
            "outputconfig" in lower
            or "output_config" in lower
            or "output config" in lower
            or "structured output" in lower
            or "json_schema" in lower
            or "response_format" in lower
        )

    @staticmethod
    def is_context_window_error(detail: str) -> bool:
        lower = detail.lower()
        return (
            "context length" in lower
            or "maximum context" in lower
            or "too many tokens" in lower
            or "too many input tokens" in lower
            or ("input" in lower and "too long" in lower)
        )

    def invoke_converse(self, payload: dict[str, Any]) -> chat.ResponsePayload:
        """Call the Bedrock Converse API synchronously.

        ``payload`` is an OpenAI-style chat request. Judges and scorers use this so any
        Converse-compatible model id works, including models that have no InvokeModel adapter
        (Amazon Nova, Meta Llama, Mistral, Gemma, and others).
        """
        request = dict(payload)
        messages = request.pop("messages", [])
        response_format = request.pop("response_format", None)
        tool_choice = request.pop("tool_choice", None)
        kwargs = self._build_converse_kwargs(messages, request)

        # Judge tool_choice lives here, not in the shared ``_build_converse_kwargs``, so the
        # gateway chat route keeps its behavior.
        if "toolConfig" in kwargs:
            if tool_choice == "none":
                kwargs.pop("toolConfig")
            elif mapped := self._map_tool_choice(tool_choice):
                kwargs["toolConfig"]["toolChoice"] = mapped

        if output_config := self._output_config_from_response_format(response_format):
            kwargs["outputConfig"] = output_config

        if self._is_token_auth:
            response = self._converse_http(kwargs)
        else:
            response = self._converse_boto3(kwargs)
        return self._converse_to_chat_response(response)

    def _converse_boto3(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        import botocore.exceptions

        try:
            return self.get_bedrock_client().converse(**kwargs)
        except botocore.exceptions.ClientError as e:
            raise self._client_error_to_gateway_exception(e) from e
        except botocore.exceptions.ReadTimeoutError as e:
            raise AIGatewayException(status_code=408, detail=str(e)) from e
        except botocore.exceptions.BotoCoreError as e:
            raise AIGatewayException(status_code=502, detail=str(e)) from e

    def _converse_http(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        import requests

        from mlflow.environment_variables import MLFLOW_GENAI_EVAL_LLM_TIMEOUT

        body = dict(kwargs)
        model_id = body.pop("modelId")
        url = f"{self._get_token_auth_base_url()}/model/{quote(str(model_id), safe=':')}/converse"
        try:
            response = requests.post(
                url,
                headers={
                    **self._get_token_auth_headers(),
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                },
                json=body,
                timeout=MLFLOW_GENAI_EVAL_LLM_TIMEOUT.get(),
            )
        except requests.exceptions.Timeout as e:
            raise AIGatewayException(status_code=408, detail=str(e)) from e
        except requests.exceptions.RequestException as e:
            raise AIGatewayException(status_code=502, detail=str(e)) from e

        if response.status_code >= 400:
            detail = response.text
            try:
                parsed = response.json()
            except ValueError:
                parsed = None
            if isinstance(parsed, dict):
                detail = parsed.get("message") or parsed.get("Message") or detail
            raise AIGatewayException(status_code=response.status_code, detail=str(detail))
        return response.json()

    @staticmethod
    def _client_error_to_gateway_exception(error: Exception) -> AIGatewayException:
        response = getattr(error, "response", None) or {}
        info = response.get("Error") or {}
        code = info.get("Code") or "Unknown"
        message = info.get("Message") or str(error)
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if not isinstance(status, int):
            status = _BEDROCK_CLIENT_ERROR_STATUS.get(code, 502)
        return AIGatewayException(status_code=status, detail=f"{code}: {message}")

    # ---- API methods ----

    def _get_token_auth_base_url(self) -> str:
        region = self.bedrock_config.aws_config.aws_region
        if not region:
            raise AIGatewayException(
                status_code=400,
                detail="aws_region_name is required for Bedrock API key authentication. "
                "The API key can only be used in the AWS Region it was generated in.",
            )
        return f"https://bedrock-runtime.{region}.amazonaws.com"

    def _get_token_auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.bedrock_config.aws_config.aws_bearer_token}"}

    @staticmethod
    def _build_chat_usage(usage: dict[str, Any]) -> chat.ChatUsage:
        # With prompt caching, Converse reports `inputTokens` as the non-cached input only.
        # Fold the cache counts back in so `prompt_tokens` is the full input, as for the other
        # providers, and cost calculation works.
        # Ref: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html#prompt-caching-converse
        input_tokens = usage.get("inputTokens")
        output_tokens = usage.get("outputTokens")
        cache_read = usage.get("cacheReadInputTokens")
        cache_write = usage.get("cacheWriteInputTokens")

        prompt_tokens = input_tokens
        if prompt_tokens is not None:
            prompt_tokens += (cache_read or 0) + (cache_write or 0)

        total_tokens = usage.get("totalTokens")
        if prompt_tokens is not None and output_tokens is not None:
            total_tokens = prompt_tokens + output_tokens

        prompt_tokens_details = None
        if cache_read is not None:
            prompt_tokens_details = chat.PromptTokensDetails(cached_tokens=cache_read)
        extra = {}
        if cache_write is not None:
            extra["cache_creation_input_tokens"] = cache_write
        return chat.ChatUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=output_tokens,
            total_tokens=total_tokens,
            prompt_tokens_details=prompt_tokens_details,
            **extra,
        )

    def _make_stream_chunk(
        self,
        delta: chat.StreamDelta,
        finish_reason: str | None = None,
        usage: chat.ChatUsage | None = None,
    ) -> chat.StreamResponsePayload:
        return chat.StreamResponsePayload(
            created=int(time.time()),
            model=self.config.model.name,
            choices=[chat.StreamChoice(index=0, finish_reason=finish_reason, delta=delta)],
            usage=usage,
        )

    @staticmethod
    def _map_stop_reason(stop_reason: str) -> str:
        match stop_reason:
            case "tool_use":
                return "tool_calls"
            case "max_tokens" | "model_context_window_exceeded":
                return "length"
            case "content_filtered" | "guardrail_intervened":
                return "content_filter"
            case _:
                return "stop"

    def _parse_stream_event(
        self, event: dict[str, Any], tool_indices: dict[int, int]
    ) -> chat.StreamResponsePayload | None:
        # Maps contentBlockIndex to the tool call's own index, so text blocks don't shift it.
        if "contentBlockStart" in event:
            start = event["contentBlockStart"].get("start", {})
            if "toolUse" in start:
                tool_use = start["toolUse"]
                block_index = event["contentBlockStart"].get("contentBlockIndex", 0)
                tool_indices[block_index] = len(tool_indices)
                return self._make_stream_chunk(
                    delta=chat.StreamDelta(
                        role=None,
                        content=None,
                        tool_calls=[
                            chat.ToolCallDelta(
                                index=tool_indices[block_index],
                                id=tool_use.get("toolUseId"),
                                type="function",
                                function=chat.Function(
                                    name=tool_use.get("name"),
                                    arguments="",
                                ),
                            )
                        ],
                    ),
                )
        elif "contentBlockDelta" in event:
            delta = event["contentBlockDelta"].get("delta", {})
            if text := delta.get("text"):
                return self._make_stream_chunk(
                    delta=chat.StreamDelta(role=None, content=text),
                )
            elif "toolUse" in delta:
                tool_input = delta["toolUse"].get("input", "")
                if isinstance(tool_input, dict):
                    arguments = json.dumps(tool_input)
                else:
                    arguments = str(tool_input)
                return self._make_stream_chunk(
                    delta=chat.StreamDelta(
                        role=None,
                        content=None,
                        tool_calls=[
                            chat.ToolCallDelta(
                                index=tool_indices.get(
                                    event["contentBlockDelta"].get("contentBlockIndex", 0), 0
                                ),
                                function=chat.Function(arguments=arguments),
                            )
                        ],
                    ),
                )
        elif "messageStop" in event:
            stop_reason = event["messageStop"].get("stopReason", "end_turn")
            return self._make_stream_chunk(
                delta=chat.StreamDelta(role=None, content=None),
                finish_reason=self._map_stop_reason(stop_reason),
            )
        elif "metadata" in event:
            if usage := event["metadata"].get("usage", {}):
                return self._make_stream_chunk(
                    delta=chat.StreamDelta(role=None, content=None),
                    usage=self._build_chat_usage(usage),
                )
        return None

    async def _chat_with_token(self, payload: chat.RequestPayload) -> chat.ResponsePayload:
        """Chat using bearer token auth via direct HTTP to Bedrock Converse API."""
        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        messages = payload_dict.pop("messages", [])
        kwargs = self._build_converse_kwargs(messages, payload_dict)
        model_id = kwargs.pop("modelId")

        resp = await send_request(
            headers=self._get_token_auth_headers(),
            base_url=self._get_token_auth_base_url(),
            # Inference profile ARNs contain "/", which has to be escaped in the path.
            path=f"model/{quote(model_id, safe=':')}/converse",
            payload=kwargs,
        )
        return self._converse_to_chat_response(resp)

    async def _run_boto3(
        self,
        call: Callable[[], dict[str, Any]],
        get_usage: Callable[[dict[str, Any]], dict[str, int] | None],
    ) -> dict[str, Any]:
        if not self._enable_tracing or get_current_active_span() is None:
            return await asyncio.get_running_loop().run_in_executor(None, call)

        def record_usage(response):
            # Earlier Titan inputs may have been billed even if this call never started.
            if usage := get_usage(response or {}):
                self._set_span_token_usage(usage)

        return await run_tracked_call_in_thread(call, on_cancel=record_usage)

    async def _chat(self, payload: chat.RequestPayload) -> chat.ResponsePayload:
        if self._is_token_auth:
            return await self._chat_with_token(payload)

        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        messages = payload_dict.pop("messages", [])
        kwargs = self._build_converse_kwargs(messages, payload_dict)

        response = await self._run_boto3(
            lambda: self.get_bedrock_client().converse(**kwargs),
            lambda resp: self._extract_token_usage(self._converse_to_chat_response(resp)),
        )

        return self._converse_to_chat_response(response)

    async def _chat_stream(
        self, payload: chat.RequestPayload
    ) -> AsyncIterable[chat.StreamResponsePayload]:
        if self._is_token_auth:
            raise AIGatewayException(
                status_code=501,
                detail="Streaming is not yet supported for Bedrock API key (bearer token) auth. "
                "Use a non-streaming chat request instead.",
            )

        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        messages = payload_dict.pop("messages", [])
        kwargs = self._build_converse_kwargs(messages, payload_dict)

        # Consume the synchronous boto3 EventStream in a thread to avoid
        # blocking the async event loop.
        event_queue: queue.Queue = queue.Queue()
        _SENTINEL = object()
        _stream_error: list[BaseException] = []

        def _consume_stream():
            try:
                response = self.get_bedrock_client().converse_stream(**kwargs)
                for event in response.get("stream", []):
                    event_queue.put(event)
            except BaseException as e:
                _stream_error.append(e)
            finally:
                event_queue.put(_SENTINEL)

        loop = asyncio.get_running_loop()
        # Fire-and-forget: stream is consumed in background thread,
        # events are read from the queue below. Not awaited intentionally.
        loop.run_in_executor(None, _consume_stream)

        tool_indices: dict[int, int] = {}
        while True:
            event = await loop.run_in_executor(None, event_queue.get)
            if event is _SENTINEL:
                if _stream_error:
                    raise _stream_error[0]
                break
            if chunk := self._parse_stream_event(event, tool_indices):
                yield chunk

    async def _embeddings(self, payload: embeddings.RequestPayload) -> embeddings.ResponsePayload:
        if self._is_token_auth:
            raise AIGatewayException(
                status_code=501,
                detail="Embeddings are not supported for Bedrock API key (bearer token) auth. "
                "Use access_keys or default_chain auth mode for embeddings.",
            )

        from fastapi.encoders import jsonable_encoder

        payload_dict = jsonable_encoder(payload, exclude_none=True)
        self.check_for_model_field(payload_dict)

        input_text = payload_dict.get("input", "")
        texts = input_text if isinstance(input_text, list) else [input_text]
        total_tokens = 0

        def get_usage(response):
            # Titan sends one request per input. Include earlier inputs in a cancelled batch.
            if count := total_tokens + response.get("inputTextTokenCount", 0):
                return {TokenUsageKey.INPUT_TOKENS: count, TokenUsageKey.TOTAL_TOKENS: count}

        if self._underlying_provider == AmazonBedrockModelProvider.COHERE:
            # Cohere Embed takes the whole batch as `texts`, and Embed v3 rejects a request
            # without `input_type`. With `embedding_types`, v3 and v4 both return the vectors
            # under `embeddings.float`.
            body = {
                "texts": texts,
                "input_type": "search_document",
                "embedding_types": ["float"],
            }
            response = await self._run_boto3(lambda: self._request(body), get_usage)
            response["embeddings"] = response["embeddings"]["float"]
            return CohereAdapter.model_to_embeddings(response, self.config)

        embedding_data = []

        for idx, text in enumerate(texts):
            body = {"inputText": text}
            response = await self._run_boto3(
                lambda b=body: json.loads(
                    self
                    .get_bedrock_client()
                    .invoke_model(
                        body=json.dumps(b).encode(),
                        modelId=self.config.model.name,
                        accept="application/json",
                        contentType="application/json",
                    )
                    .get("body")
                    .read()
                ),
                get_usage,
            )

            embedding_data.append(
                embeddings.EmbeddingObject(
                    embedding=response.get("embedding", []),
                    index=idx,
                )
            )
            total_tokens += response.get("inputTextTokenCount", 0)

        return embeddings.ResponsePayload(
            data=embedding_data,
            model=self.config.model.name,
            usage=embeddings.EmbeddingsUsage(
                prompt_tokens=total_tokens,
                total_tokens=total_tokens,
            ),
        )

    async def _completions(
        self, payload: completions.RequestPayload
    ) -> completions.ResponsePayload:
        from fastapi.encoders import jsonable_encoder

        self.check_for_model_field(payload)
        payload = jsonable_encoder(payload, exclude_none=True, exclude_defaults=True)
        payload = self.adapter_class.completions_to_model(payload, self.config)
        response = self._request(payload)
        return self.adapter_class.model_to_completions(response, self.config)

    # ---- Passthrough ----

    # InvokeModel returns Anthropic models' response bodies and stream events unchanged, so
    # usage is parsed exactly as for the Anthropic provider.
    def _extract_passthrough_token_usage(
        self, action: PassthroughAction, result: dict[str, Any]
    ) -> dict[str, int] | None:
        return _extract_anthropic_passthrough_token_usage(result)

    def _extract_streaming_token_usage(self, chunk: bytes) -> dict[str, int]:
        return _extract_anthropic_streaming_token_usage(chunk)

    def _normalize_streaming_token_usage(self, token_usage: dict[str, int]) -> dict[str, int]:
        return _normalize_anthropic_input_tokens(token_usage)

    async def _passthrough(
        self,
        action: PassthroughAction,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any] | AsyncIterable[Any]:
        provider_path = self._validate_passthrough_action(action)
        if self._underlying_provider != AmazonBedrockModelProvider.ANTHROPIC:
            raise AIGatewayException(
                status_code=400,
                detail="The Anthropic Messages passthrough only supports Anthropic models on "
                f"Amazon Bedrock, but this endpoint uses '{self.config.model.name}'.",
            )
        if not self._is_token_auth:
            raise AIGatewayException(
                status_code=501,
                detail="The Anthropic Messages passthrough is only supported for Bedrock API key "
                "(bearer token) auth.",
            )

        # Bedrock takes the model and the streaming mode from the URL rather than the body.
        # Build a new body instead of editing `payload`, which FallbackProvider hands to the
        # next provider if this one fails.
        body = {k: v for k, v in payload.items() if k not in ("model", "stream")}
        body["anthropic_version"] = "bedrock-2023-05-31"
        # Never forward a client credential, including a credential agent's own key: Bedrock
        # authenticates with the endpoint's API key.
        request_headers = {
            k: v
            for k, v in _drop_client_auth_headers(headers or {}).items()
            if k.lower() not in ("host", "content-length")
        } | self._get_token_auth_headers()
        base_url = self._get_token_auth_base_url()
        # Inference profile ARNs contain "/", which has to be escaped in the path.
        path = provider_path.format(model=quote(self.config.model.name, safe=":"))

        if payload.get("stream"):
            stream = send_stream_request(
                headers=request_headers,
                base_url=base_url,
                # InvokeModelWithResponseStream is served at the InvokeModel path plus this suffix.
                path=f"{path}-with-response-stream",
                payload=body,
            )
            return self._stream_passthrough_with_usage(_event_stream_to_anthropic_sse(stream))
        return await send_request(
            headers=request_headers,
            base_url=base_url,
            path=path,
            payload=body,
        )
