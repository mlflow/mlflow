import inspect
import json
import logging
import re
import warnings
from contextlib import contextmanager, nullcontext
from typing import Any

import pydantic
from packaging.version import Version

import mlflow
from mlflow.entities import SpanType
from mlflow.entities.span import LiveSpan
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey
from mlflow.tracing.utils import TraceJSONEncoder
from mlflow.utils.autologging_utils.config import AutoLoggingConfig

_logger = logging.getLogger(__name__)

# Matches credential-like keys such as `api_key`, `client_secret`, `Authorization`,
# `auth_token`, or `accessToken`. Credential keys end with `token`, so `max_tokens`,
# `tokenizer`, and `token_usage` (legitimate LLM configuration and usage fields) are kept.
_SENSITIVE_KEY_PATTERN = re.compile(
    r"(?i:api_?key|secret|password|authorization|credential)"  # anywhere in the key
    r"|(?<![A-Za-z])(?i:token)$"  # snake_case / standalone `token`
    r"|(?<=[a-z])Token$"  # camelCase `accessToken`
)


def patched_standalone_call(original, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.crewai.FLAVOR_NAME)

    if not config.log_traces:
        return original(*args, **kwargs)

    fullname, span_type = _resolve_standalone_span(original, kwargs)
    if fullname is None or span_type is None:
        _logger.debug(f"Could not resolve span name or type for {original}")
        return original(*args, **kwargs)

    with mlflow.start_span(name=fullname, span_type=span_type) as span:
        inputs = _construct_full_inputs(original, *args, **kwargs)
        span.set_inputs(inputs)

        result = original(*args, **kwargs)

        # Need to convert the response of generate_content for better visualization
        outputs = _sanitize_value(result.__dict__ if hasattr(result, "__dict__") else result)
        span.set_outputs(outputs)

        return result


def _is_internal_flow(instance) -> bool:
    # crewai >= 1.14.5 runs an experimental AgentExecutor (a Flow subclass) inside
    # Agent.execute_task. Skip span creation for it since the Agent span already
    # bounds the same work and crewai marks it with suppress_flow_events=True.
    try:
        import crewai

        if Version(crewai.__version__) >= Version("1.15.29"):
            from crewai.agents.agent_executor import AgentExecutor
        else:
            from crewai.experimental.agent_executor import AgentExecutor
    except ImportError:
        return False
    return isinstance(instance, AgentExecutor)


def patched_class_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.crewai.FLAVOR_NAME)

    if not config.log_traces or _is_internal_flow(self):
        return original(self, *args, **kwargs)

    default_name = f"{self.__class__.__name__}.{original.__name__}"
    fullname = _get_span_name(self) or default_name
    span_type = _get_span_type(self)
    with mlflow.start_span(name=fullname, span_type=span_type) as span:
        inputs = _construct_full_inputs(original, self, *args, **kwargs)
        span.set_inputs(inputs)
        _set_span_attributes(span=span, instance=self)

        # CrewAI reports only crew-level usage totals.
        # This patch hooks LiteLLM's `completion` to capture each response
        # so per-call LLM usage can be logged.
        capture_context = (
            _capture_llm_response(self) if span_type == SpanType.LLM else nullcontext()
        )
        with capture_context:
            result = original(self, *args, **kwargs)

        # Need to convert the response of generate_content for better visualization
        outputs = _sanitize_value(result.__dict__ if hasattr(result, "__dict__") else result)

        if span_type == SpanType.LLM and (usage_dict := _parse_usage(self)):
            span.set_attribute(SpanAttributeKey.CHAT_USAGE, usage_dict)
        span.set_outputs(outputs)

        return result


def _capture_llm_response(instance):
    @contextmanager
    def _patched_completion():
        import litellm

        original_completion = litellm.completion

        def _capture_completion(*args, **kwargs):
            response = original_completion(*args, **kwargs)
            setattr(instance, "_mlflow_last_response", response)
            return response

        litellm.completion = _capture_completion
        try:
            yield
        finally:
            litellm.completion = original_completion

    return _patched_completion()


def _parse_usage(instance: Any) -> dict[str, int] | None:
    usage = instance.__dict__.get("_mlflow_last_response", {}).get("usage", {})
    if not usage:
        return None

    return {
        TokenUsageKey.INPUT_TOKENS: usage.prompt_tokens,
        TokenUsageKey.OUTPUT_TOKENS: usage.completion_tokens,
        TokenUsageKey.TOTAL_TOKENS: usage.total_tokens,
    }


def patched_native_tool_call(original, self, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.crewai.FLAVOR_NAME)

    if not config.log_traces:
        return original(self, *args, **kwargs)

    tool_calls = args[0] if args else kwargs.get("tool_calls", [])
    tool_name = _extract_native_tool_name(tool_calls)
    if not tool_name:
        return original(self, *args, **kwargs)

    tool_args = _extract_native_tool_args(tool_calls)

    with mlflow.start_span(name=tool_name, span_type=SpanType.TOOL) as span:
        span.set_inputs({"tool_name": tool_name, "tool_args": tool_args})

        msgs_before = len(self.messages)
        result = original(self, *args, **kwargs)

        # Extract tool result from the "tool" message appended by the original method
        for msg in self.messages[msgs_before:]:
            if isinstance(msg, dict) and msg.get("role") == "tool":
                span.set_outputs({"result": msg.get("content")})
                break

        return result


def patched_single_native_tool_call(original, self, tool_call, *args, **kwargs):
    config = AutoLoggingConfig.init(flavor_name=mlflow.crewai.FLAVOR_NAME)

    if not config.log_traces:
        return original(self, tool_call, *args, **kwargs)

    tool_name = _extract_native_tool_name([tool_call])
    if not tool_name:
        return original(self, tool_call, *args, **kwargs)

    with mlflow.start_span(name=tool_name, span_type=SpanType.TOOL) as span:
        span.set_inputs({
            "tool_name": tool_name,
            "tool_args": _extract_native_tool_args([tool_call]),
        })
        result = original(self, tool_call, *args, **kwargs)
        span.set_outputs({"result": result.get("result")})
        return result


def _extract_native_tool_name(tool_calls):
    if not tool_calls:
        return None
    tool_call = tool_calls[0]
    if hasattr(tool_call, "function"):
        return tool_call.function.name
    elif hasattr(tool_call, "function_call") and tool_call.function_call:
        return tool_call.function_call.name
    elif hasattr(tool_call, "name") and hasattr(tool_call, "input"):
        return tool_call.name
    elif isinstance(tool_call, dict):
        func_info = tool_call.get("function", {})
        return func_info.get("name", "") or tool_call.get("name", "")
    return None


def _extract_native_tool_args(tool_calls):
    if not tool_calls:
        return {}
    tool_call = tool_calls[0]
    if hasattr(tool_call, "function"):
        args = tool_call.function.arguments
    elif hasattr(tool_call, "function_call") and tool_call.function_call:
        args = dict(tool_call.function_call.args) if tool_call.function_call.args else {}
    elif hasattr(tool_call, "input"):
        args = tool_call.input
    elif isinstance(tool_call, dict):
        func_info = tool_call.get("function", {})
        args = (
            func_info.get("arguments") or tool_call.get("arguments") or tool_call.get("input") or {}
        )
    else:
        return {}

    if isinstance(args, str):
        try:
            return json.loads(args)
        except json.JSONDecodeError:
            return {}
    return args


def _resolve_standalone_span(original, kwargs) -> tuple[str, SpanType]:
    name = original.__name__
    if name == "execute_tool_and_check_finality":
        # default_tool_name should not be hit in normal runs; may append if crewai bugs
        default_tool_name = "ToolExecution"
        fullname = kwargs["agent_action"].tool if "agent_action" in kwargs else None
        fullname = fullname or default_tool_name
        return fullname, SpanType.TOOL

    return None, None


def _get_span_type(instance) -> str:
    import crewai
    from crewai import LLM, Agent, Crew, Task
    from crewai.flow.flow import Flow

    try:
        if isinstance(instance, (Flow, Crew, Task)):
            return SpanType.CHAIN
        elif isinstance(instance, Agent):
            return SpanType.AGENT
        elif isinstance(instance, LLM):
            return SpanType.LLM
        elif isinstance(instance, Flow):
            return SpanType.CHAIN
        CREWAI_VERSION = Version(crewai.__version__)
        # crewai 1.14.5 renamed base_agent_executor_mixin.CrewAgentExecutorMixin to
        # base_agent_executor.BaseAgentExecutor
        if CREWAI_VERSION >= Version("1.14.5"):
            executor_cls = crewai.agents.agent_builder.base_agent_executor.BaseAgentExecutor
        else:
            executor_cls = (
                crewai.agents.agent_builder.base_agent_executor_mixin.CrewAgentExecutorMixin
            )
        if isinstance(instance, executor_cls):
            return SpanType.MEMORY

        # Knowledge and Memory are not available before 0.83.0
        if CREWAI_VERSION >= Version("0.83.0"):
            memory_classes = (
                crewai.memory.ShortTermMemory,
                crewai.memory.LongTermMemory,
                crewai.memory.EntityMemory,
            )
            # UserMemory was removed in 0.157.0:
            # https://github.com/crewAIInc/crewAI/pull/3225
            if CREWAI_VERSION < Version("0.157.0"):
                memory_classes = (*memory_classes, crewai.memory.UserMemory)

            if isinstance(instance, memory_classes):
                return SpanType.MEMORY

            if isinstance(instance, crewai.Knowledge):
                return SpanType.RETRIEVER
    except AttributeError as e:
        _logger.warning("An exception happens when resolving the span type. Exception: %s", e)

    return SpanType.UNKNOWN


def _get_span_name(instance) -> str | None:
    try:
        from crewai import LLM, Agent, Crew, Task

        if isinstance(instance, Crew):
            default_name = Crew.model_fields["name"].default
            return instance.name if instance.name != default_name else None
        elif isinstance(instance, Task):
            return instance.name
        elif isinstance(instance, Agent):
            return instance.role
        elif isinstance(instance, LLM):
            return instance.model

    except AttributeError as e:
        _logger.debug("An exception happens when resolving the span name. Exception: %s", e)

    return None


def _is_serializable(value):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # There is type mismatch in some crewai class, suppress warning here
            json.dumps(value, cls=TraceJSONEncoder, ensure_ascii=False)
        return True
    except (TypeError, ValueError):
        return False


def _construct_full_inputs(func, *args, **kwargs):
    signature = inspect.signature(func)
    # This does not create copy. So values should not be mutated directly
    arguments = signature.bind_partial(*args, **kwargs).arguments

    if "self" in arguments:
        arguments.pop("self")

    # Avoid non serializable objects and circular references
    inputs = {
        k: v.__dict__ if hasattr(v, "__dict__") else v
        for k, v in arguments.items()
        if v is not None and _is_serializable(v)
    }
    # Sanitize the whole dict so credential-named arguments are dropped along with nested ones
    return _sanitize_value(inputs)


def _set_span_attributes(span: LiveSpan, instance):
    # Crewai is available only python >=3.10, so importing libraries inside methods.
    try:
        import crewai
        from crewai import LLM, Agent, Crew, Task
        from crewai.flow.flow import Flow

        ## Memory class does not have helpful attributes
        if isinstance(instance, Crew):
            for key, value in instance.__dict__.items():
                if value is not None:
                    if key == "tasks":
                        value = _parse_tasks(value)
                    elif key == "agents":
                        value = _parse_agents(value)
                    _set_sanitized_attribute(span, key, value)

        elif isinstance(instance, Agent):
            agent = _get_agent_attributes(instance)
            for key, value in agent.items():
                if value is not None:
                    _set_sanitized_attribute(span, key, value)

        elif isinstance(instance, Task):
            task = _get_task_attributes(instance)
            for key, value in task.items():
                if value is not None:
                    _set_sanitized_attribute(span, key, value)

        elif isinstance(instance, LLM):
            llm = _get_llm_attributes(instance)
            for key, value in llm.items():
                if value is not None:
                    _set_sanitized_attribute(span, key, value)
            # Set model name explicitly using the MODEL attribute key
            if model := getattr(instance, "model", None):
                span.set_attribute(SpanAttributeKey.MODEL, model)
                if isinstance(model, str):
                    match model.split("/", 1):
                        case [provider, _]:
                            span.set_attribute(SpanAttributeKey.MODEL_PROVIDER, provider)

        elif isinstance(instance, Flow):
            for key, value in instance.__dict__.items():
                if value is not None:
                    _set_sanitized_attribute(span, key, value)

        elif Version(crewai.__version__) >= Version("0.83.0"):
            if isinstance(instance, crewai.Knowledge):
                for key, value in instance.__dict__.items():
                    if value is not None and key != "storage":
                        _set_sanitized_attribute(span, key, value)

    except AttributeError as e:
        _logger.warning("An exception happens when saving span attributes. Exception: %s", e)


def _set_sanitized_attribute(span: LiveSpan, key: str, value: Any):
    # The key itself may name a credential (e.g. a provider's `auth_token` field), in which
    # case the value is a plain string that `_sanitize_value` cannot recognize.
    if _SENSITIVE_KEY_PATTERN.search(key):
        return
    value = _sanitize_value(value)
    span.set_attribute(key, str(value) if isinstance(value, list) else value)


def _get_agent_attributes(instance):
    agent = {}
    for key, value in instance.__dict__.items():
        if _SENSITIVE_KEY_PATTERN.search(key):
            continue
        if key == "tools":
            value = _parse_tools(value)
        # Sanitize before stringifying: `str(agent.llm)` would otherwise embed the api_key
        value = _sanitize_value(value)
        if value is None:
            continue
        agent[key] = str(value)

    return agent


def _get_task_attributes(instance):
    task = {}
    for key, value in instance.__dict__.items():
        if value is None or _SENSITIVE_KEY_PATTERN.search(key):
            continue
        if key == "tools":
            value = _parse_tools(value)
            task[key] = value
        elif key == "agent":
            task[key] = value.role
        else:
            task[key] = str(_sanitize_value(value))
    return task


def _get_llm_attributes(instance):
    llm = {SpanAttributeKey.MESSAGE_FORMAT: "crewai"}
    for key, value in instance.__dict__.items():
        if value is None or _SENSITIVE_KEY_PATTERN.search(key):
            continue
        elif key == "callbacks":
            # Skip callbacks until how they should be logged are decided
            continue
        else:
            llm[key] = str(_sanitize_value(value))
    return llm


def _parse_agents(agents):
    attributes = []
    for agent in agents:
        model = None
        if agent.llm is not None:
            if hasattr(agent.llm, "model"):
                model = agent.llm.model
            elif hasattr(agent.llm, "model_name"):
                model = agent.llm.model_name
        attributes.append({
            "id": str(agent.id),
            "role": agent.role,
            "goal": agent.goal,
            "backstory": agent.backstory,
            "cache": agent.cache,
            "config": agent.config,
            "verbose": agent.verbose,
            "allow_delegation": agent.allow_delegation,
            "tools": agent.tools,
            "max_iter": agent.max_iter,
            "llm": str(model if model is not None else ""),
        })
    return attributes


def _parse_tasks(tasks):
    return [
        {
            "agent": task.agent.role,
            "description": task.description,
            "async_execution": task.async_execution,
            "expected_output": task.expected_output,
            "human_input": task.human_input,
            "tools": task.tools,
            "output_file": task.output_file,
        }
        for task in tasks
    ]


def _parse_tools(tools):
    result = []
    for tool in tools:
        res = {}
        if hasattr(tool, "name") and tool.name is not None:
            res["name"] = tool.name
        if hasattr(tool, "description") and tool.description is not None:
            res["description"] = tool.description
        if res:
            result.append({
                "type": "function",
                "function": res,
            })
    return result


def _is_crewai_llm(value) -> bool:
    try:
        from crewai.llms.base_llm import BaseLLM
    except ImportError:
        from crewai import LLM as BaseLLM
    return isinstance(value, BaseLLM)


def _get_llm_summary(llm) -> str:
    for attr in ("model", "model_name"):
        if (model := getattr(llm, attr, None)) is not None:
            return str(model)
    return type(llm).__name__


def _sanitize_value(val):
    """
    Recursively strip credentials from a value before it is attached to a span.

    Credential-like dict keys are dropped and crewai LLM objects are reduced to their model
    name, since both ``str(llm)`` and ``model_dump()`` expose ``api_key``. Other pydantic models
    (Agent, Task, Crew, agent executors, ...) are expanded field by field so that LLMs nested
    inside them, e.g. via ``Task.agent`` or ``Crew.agents``, are sanitized as well.

    Fails closed: if sanitization itself raises, the value is replaced with a placeholder
    rather than logged unsanitized or allowed to break the traced call.
    """
    try:
        return _sanitize_value_impl(val, set())
    except Exception as e:
        _logger.debug("Failed to sanitize %s for span logging: %s", type(val).__name__, e)
        return f"<{type(val).__name__}: omitted, sanitization failed>"


def _sanitize_value_impl(val, ancestors: set[int]):
    if val is None or isinstance(val, (str, int, float, bool)):
        return val

    if id(val) in ancestors:
        # Reference cycle, e.g. Agent.crew -> Crew.agents -> Agent
        return type(val).__name__
    ancestors.add(id(val))
    try:
        if isinstance(val, dict):
            return {
                k: _sanitize_value_impl(v, ancestors)
                for k, v in val.items()
                if not (isinstance(k, str) and _SENSITIVE_KEY_PATTERN.search(k))
            }
        if isinstance(val, (list, tuple, set)):
            sanitized = [_sanitize_value_impl(item, ancestors) for item in val]
            # Sets become lists: sanitized items (e.g. expanded models) may be unhashable
            return tuple(sanitized) if isinstance(val, tuple) else sanitized
        if _is_crewai_llm(val):
            return _get_llm_summary(val)
        if isinstance(val, pydantic.BaseModel):
            return _sanitize_value_impl(val.__dict__, ancestors)
        if callable(val):
            # A bound method's repr embeds its owner's repr, which can include API keys
            # (e.g. crewai-tools reading `api_key` from the environment), so emit a name only.
            return getattr(val, "__qualname__", type(val).__name__)
        return val
    finally:
        ancestors.discard(id(val))
