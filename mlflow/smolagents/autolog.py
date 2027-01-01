import inspect
import logging
from typing import Any

import mlflow
from mlflow.entities import SpanType
from mlflow.entities.span import LiveSpan
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)


def patched_class_call(original, self, *args, **kwargs):
    try:
        config = AutoLoggingConfig.init(flavor_name=mlflow.smolagents.FLAVOR_NAME)

        if config.log_traces:
            fullname = f"{self.__class__.__name__}.{original.__name__}"
            span_type = _get_span_type(self)
            with mlflow.start_span(name=fullname, span_type=span_type) as span:
                inputs = _construct_full_inputs(original, self, *args, **kwargs)
                span.set_inputs(inputs)
                _set_span_attributes(span=span, instance=self)
                result = original(self, *args, **kwargs)

                # Need to convert the response of smolagents API for better visualization
                outputs = result.__dict__ if hasattr(result, "__dict__") else result
                if token_usage := _parse_usage(outputs):
                    span.set_attribute(SpanAttributeKey.CHAT_USAGE, token_usage)
                span.set_outputs(outputs)
                return result
    except Exception as e:
        _logger.error("the error occurred while patching")
        raise e


def _get_span_type(instance) -> str:
    from smolagents import CodeAgent, MultiStepAgent, Tool, ToolCallingAgent, models

    if isinstance(instance, (MultiStepAgent, CodeAgent, ToolCallingAgent)):
        return SpanType.AGENT
    elif isinstance(instance, Tool):
        return SpanType.TOOL
    elif isinstance(instance, models.Model):
        return SpanType.CHAT_MODEL

    return SpanType.UNKNOWN


def _construct_full_inputs(func, *args, **kwargs):
    signature = inspect.signature(func)
    # This does not create copy. So values should not be mutated directly
    arguments = signature.bind_partial(*args, **kwargs).arguments

    if "self" in arguments:
        arguments.pop("self")

    # Avoid non serializable objects and circular references
    return {
        k: v.__dict__ if hasattr(v, "__dict__") else v
        for k, v in arguments.items()
        if v is not None
    }


def _set_span_attributes(span: LiveSpan, instance):
    # Smolagents is available only python >= 3.10, so importing libraries inside methods.
    try:
        from smolagents import CodeAgent, MultiStepAgent, Tool, ToolCallingAgent, models

        if isinstance(instance, (MultiStepAgent, CodeAgent, ToolCallingAgent)):
            agent = _get_agent_attributes(instance)
            for key, value in agent.items():
                if value is not None:
                    span.set_attribute(key, str(value) if isinstance(value, list) else value)

        elif isinstance(instance, Tool):
            tool = _get_tool_attributes(instance)
            for key, value in tool.items():
                if value is not None:
                    span.set_attribute(key, str(value) if isinstance(value, list) else value)

        elif issubclass(type(instance), models.Model):
            model = _get_model_attributes(instance)
            for key, value in model.items():
                if value is not None:
                    span.set_attribute(key, str(value) if isinstance(value, list) else value)

    except Exception as e:
        _logger.warning("An exception happens when saving span attributes. Exception: %s", e)


# `CodeAgent.executor_kwargs` is passed to the remote executor and holds its API key.
_AGENT_CREDENTIAL_ATTRIBUTES = {"executor_kwargs"}


def _get_agent_attributes(instance):
    agent = {}
    for key, value in instance.__dict__.items():
        if key in _AGENT_CREDENTIAL_ATTRIBUTES:
            continue
        if key == "tools":
            value = _parse_tools(value)
        if value is None:
            continue
        agent[key] = str(value)

    return agent


def _inner_get_tool_attributes(tool_dict):
    res = {}
    if hasattr(tool_dict, "name") and tool_dict.name is not None:
        res["name"] = tool_dict.name
    if hasattr(tool_dict, "description") and tool_dict.description is not None:
        res["description"] = tool_dict.description
    result = {}
    if res:
        result["type"] = "function"
        result["function"] = res
    return result


def _get_tool_attributes(instance):
    instance_dict = instance.__dict__
    return _inner_get_tool_attributes(instance_dict)


def _parse_tools(tools):
    return [_inner_get_tool_attributes(tool) for tool in tools]


# smolagents models keep the provider API key or HF token in `client_kwargs`, and
# `TransformersModel` and `VLLMModel` (`model_kwargs`) and `MLXModel` (`load_kwargs`) forward
# arguments that can hold an HF token to the model loader.
_CREDENTIAL_ATTRIBUTES = {"api_key", "token", "client_kwargs", "model_kwargs", "load_kwargs"}

# `Model.kwargs` holds every extra constructor argument and is forwarded to the provider
# client, which also accepts credentials and headers that way. Only generation parameters
# are logged from it.
_GENERATION_KWARGS = {
    "do_sample",
    "frequency_penalty",
    "inferenceConfig",
    "max_completion_tokens",
    "max_length",
    "max_new_tokens",
    "max_tokens",
    "n",
    "num_beams",
    "presence_penalty",
    "reasoning_effort",
    "repetition_penalty",
    "seed",
    "stop",
    "temperature",
    "top_k",
    "top_p",
}


def _get_model_attributes(instance):
    model = {SpanAttributeKey.MESSAGE_FORMAT: "smolagents"}
    for key, value in instance.__dict__.items():
        if value is None or key in _CREDENTIAL_ATTRIBUTES:
            continue
        if key == "kwargs":
            if not isinstance(value, dict):
                continue
            value = {k: v for k, v in value.items() if k in _GENERATION_KWARGS}
            if not value:
                continue
        model[key] = str(value)
    return model


def _parse_usage(output: Any) -> dict[str, int] | None:
    try:
        # smolagents models report usage in `ChatMessage.token_usage`. `raw` holds the
        # provider response, which only some models expose as an object with `usage`.
        if isinstance(output, dict) and (token_usage := output.get("token_usage")):
            return {
                TokenUsageKey.INPUT_TOKENS: token_usage.input_tokens,
                TokenUsageKey.OUTPUT_TOKENS: token_usage.output_tokens,
                TokenUsageKey.TOTAL_TOKENS: token_usage.total_tokens,
            }

        if isinstance(output, dict) and "raw" in output:
            output = output["raw"]

        if usage := getattr(output, "usage", None):
            return {
                TokenUsageKey.INPUT_TOKENS: usage.prompt_tokens,
                TokenUsageKey.OUTPUT_TOKENS: usage.completion_tokens,
                TokenUsageKey.TOTAL_TOKENS: usage.total_tokens,
            }
    except Exception as e:
        _logger.debug(f"Failed to parse token usage from output: {e}")
    return None
