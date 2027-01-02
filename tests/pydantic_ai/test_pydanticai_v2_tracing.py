import importlib.metadata
from unittest.mock import MagicMock, patch

import pytest
from packaging.version import Version

if Version(importlib.metadata.version("pydantic_ai")).major < 2:
    pytest.skip("Pydantic AI 2.x tracing tests", allow_module_level=True)

from mcp.types import Tool
from pydantic import BaseModel, ValidationError
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.capabilities.instrumentation import Instrumentation
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.models.test import TestModel
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.usage import RunUsage

import mlflow
import mlflow.pydantic_ai.autolog_v2
import mlflow.utils.autologging_utils
from mlflow.entities import SpanType
from mlflow.pydantic_ai.autolog_v2 import (
    _StreamedRunResultSyncWrapper,
    patched_capability_tool_execute,
    patched_capability_tool_validate_error,
    patched_mcp_direct_call_tool,
    patched_mcp_list_tools,
)
from mlflow.tracing.constant import SpanAttributeKey

from tests.tracing.helper import get_traces


def _span_names():
    traces = get_traces()
    assert len(traces) == 1
    return [span.name for span in traces[0].data.spans]


def test_autolog_enables_agent_instrumentation():
    mlflow.pydantic_ai.autolog()

    agent = Agent(TestModel())

    assert agent.instrument is True


def test_existing_explicit_instrument_false_is_respected():
    agent = Agent(TestModel(custom_output_text="hello"))
    agent.instrument = False

    mlflow.pydantic_ai.autolog()
    assert agent.run_sync("hi").output == "hello"

    assert agent.instrument is False
    assert _span_names() == ["Agent.run_sync", "Agent.run"]


def test_disable_removes_v2_patches():
    mlflow.pydantic_ai.autolog()
    mlflow.pydantic_ai.autolog(disable=True)

    agent = Agent(TestModel(custom_output_text="hello"))
    assert agent.instrument is None
    assert agent.run_sync("hi").output == "hello"
    assert get_traces() == []


def test_disable_autologging_suppresses_agent_and_tool_spans():
    mlflow.pydantic_ai.autolog()

    def add(left: int, right: int) -> int:
        return left + right

    agent = Agent(TestModel(), tools=[add])

    with mlflow.utils.autologging_utils.disable_autologging():
        assert agent.run_sync("add two numbers").output is not None

    # The manual (non-safe_patch) wrappers for run_stream, run_stream_sync, and the tool /
    # MCP async hooks must honor the global disabled state, not just log_traces. Otherwise
    # they keep emitting spans (leaking tool inputs) while autologging is globally suppressed.
    assert get_traces() == []


@pytest.mark.asyncio
async def test_disabled_tracing_bypasses_tool_execute_hook():
    mlflow.pydantic_ai.autolog()
    instrumentation = Instrumentation()
    call = ToolCallPart(tool_name="add", args={"left": 1, "right": 2})
    tool_def = ToolDefinition(name="add", parameters_json_schema={})
    handler_call_count = 0

    async def handler(args):
        nonlocal handler_call_count
        handler_call_count += 1
        return args["left"] + args["right"]

    ctx = MagicMock(realtime=False)
    with mlflow.utils.autologging_utils.disable_autologging():
        result = await instrumentation.wrap_tool_execute(
            ctx,
            call=call,
            tool_def=tool_def,
            args=call.args,
            handler=handler,
        )

    assert result == 3
    assert handler_call_count == 1
    assert get_traces() == []


def test_disable_autologging_suppresses_run_stream_sync_spans():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    # run_stream_sync (and the run_stream it drives internally) are installed via
    # _patch_streaming_method, which bypasses safe_patch. Exercise the full sync-stream
    # lifecycle under global suppression to prove those manual wrappers emit no spans.
    with mlflow.utils.autologging_utils.disable_autologging():
        with agent.run_stream_sync("hi") as result:
            assert result.get_output() == "hello"

    assert get_traces() == []


@pytest.mark.asyncio
async def test_disable_autologging_suppresses_run_stream_spans():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    with mlflow.utils.autologging_utils.disable_autologging():
        async with agent.run_stream("hi") as result:
            assert await result.get_output() == "hello"

    assert get_traces() == []


def test_run_sync_preserves_run_nesting():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    assert agent.run_sync("hi").output == "hello"

    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    assert [span.name for span in spans] == [
        "Agent.run_sync",
        "Agent.run",
        "TestModel.request",
    ]
    assert [span.span_type for span in spans] == [
        SpanType.AGENT,
        SpanType.AGENT,
        SpanType.LLM,
    ]
    assert spans[1].parent_id == spans[0].span_id
    assert spans[2].parent_id == spans[1].span_id


def test_model_request_span_records_model_attributes():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    assert agent.run_sync("hi").output == "hello"

    model_span = next(span for span in get_traces()[0].data.spans if span.span_type == SpanType.LLM)
    assert model_span.attributes[SpanAttributeKey.MODEL] == "test"
    assert model_span.attributes[SpanAttributeKey.MODEL_PROVIDER] == "test"
    assert model_span.attributes[SpanAttributeKey.MESSAGE_FORMAT] == "pydantic_ai"


@pytest.mark.parametrize("fail", [False, True])
def test_model_request_span_records_processed_history(fail: bool):
    mlflow.pydantic_ai.autolog()
    received = []

    def model_function(messages, info):
        received.append(messages)
        if fail:
            raise RuntimeError("model failed")
        return ModelResponse(parts=[TextPart("hello")])

    def compact(messages):
        return [
            ModelRequest(parts=[UserPromptPart("processed")]) if isinstance(m, ModelRequest) else m
            for m in messages
        ]

    agent = Agent(FunctionModel(model_function), capabilities=[ProcessHistory(compact)])
    if fail:
        with pytest.raises(RuntimeError, match="model failed"):
            agent.run_sync("original")
    else:
        agent.run_sync("original")

    assert received[0][0].parts[0].content == "processed"
    model_span = next(s for s in get_traces()[0].data.spans if s.span_type == SpanType.LLM)
    assert model_span.status.status_code == ("ERROR" if fail else "OK")
    [message] = model_span.inputs["messages"]
    assert message["parts"][0]["content"] == "processed"


def test_tool_span_uses_logical_tool_payload():
    mlflow.pydantic_ai.autolog()

    def add(left: int, right: int) -> int:
        return left + right

    agent = Agent(TestModel(), tools=[add])
    agent.run_sync("add two numbers")

    traces = get_traces()
    assert len(traces) == 1
    tool_span = next(span for span in traces[0].data.spans if span.name == "add")
    assert tool_span.span_type == SpanType.TOOL
    assert tool_span.inputs == {"left": 0, "right": 0}
    assert tool_span.outputs == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", ["validation_error", "model_retry"])
async def test_tool_validation_failure_is_traced(error_type):
    mlflow.pydantic_ai.autolog()
    instrumentation = Instrumentation()
    call = ToolCallPart(tool_name="add", args={"left": "invalid", "right": 1})
    tool_def = ToolDefinition(name="add", parameters_json_schema={})

    if error_type == "validation_error":

        class Arguments(BaseModel):
            left: int

        with pytest.raises(ValidationError, match="valid integer") as exc_info:
            Arguments.model_validate(call.args)
        error = exc_info.value
    else:
        error = ModelRetry("try different arguments")

    with pytest.raises(type(error)):
        await instrumentation.on_tool_validate_error(
            RunContext(deps=None, model=TestModel(), usage=RunUsage(), tool_name=call.tool_name),
            call=call,
            tool_def=tool_def,
            args=call.args,
            error=error,
        )

    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]
    assert span.name == "add.validation"
    assert span.span_type == SpanType.PARSER
    assert span.inputs == {"left": "invalid", "right": 1}
    assert span.status.status_code == "ERROR"
    assert len(span.events) == 1


@pytest.mark.asyncio
async def test_tool_validation_forwards_additional_keyword_arguments():
    instrumentation = object.__new__(Instrumentation)
    call = ToolCallPart(tool_name="add", args={"left": "invalid"})
    tool_def = ToolDefinition(name="add", parameters_json_schema={})
    error = ModelRetry("try different arguments")

    async def on_error(self, ctx, *, call, tool_def, args, error, future_option):
        assert future_option == "future-value"
        raise error

    with pytest.raises(ModelRetry, match="try different arguments"):
        await patched_capability_tool_validate_error(
            on_error,
            instrumentation,
            None,
            call=call,
            tool_def=tool_def,
            args=call.args,
            error=error,
            future_option="future-value",
        )


def test_validation_failure_remains_visible_after_successful_retry():
    mlflow.pydantic_ai.autolog()
    request_count = 0

    def model_function(_messages, _agent_info):
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            part = ToolCallPart(tool_name="add", args={"left": "invalid", "right": 1})
        elif request_count == 2:
            part = ToolCallPart(tool_name="add", args={"left": 2, "right": 1})
        else:
            part = TextPart(content="done")
        return ModelResponse(parts=[part])

    def add(left: int, right: int) -> int:
        return left + right

    agent = Agent(FunctionModel(model_function), tools=[add])

    assert agent.run_sync("add two numbers").output == "done"

    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    validation_span = next(span for span in spans if span.name == "add.validation")
    tool_span = next(span for span in spans if span.name == "add")
    assert validation_span.status.status_code == "ERROR"
    assert validation_span.inputs == {"left": "invalid", "right": 1}
    assert tool_span.status.status_code == "OK"
    assert tool_span.inputs == {"left": 2, "right": 1}
    assert tool_span.outputs == 3
    assert spans[0].status.status_code == "OK"


def test_tool_retry_does_not_suppress_successful_retry_span():
    mlflow.pydantic_ai.autolog()
    request_count = 0
    tool_count = 0

    def model_function(_messages, _agent_info):
        nonlocal request_count
        request_count += 1
        if request_count <= 2:
            part = ToolCallPart(tool_name="retry_once", args={"value": request_count})
        else:
            part = TextPart(content="done")
        return ModelResponse(parts=[part])

    def retry_once(value: int) -> int:
        nonlocal tool_count
        tool_count += 1
        if tool_count == 1:
            raise ModelRetry("try again")
        return value

    agent = Agent(FunctionModel(model_function), tools=[retry_once])

    assert agent.run_sync("retry the tool").output == "done"

    traces = get_traces()
    assert len(traces) == 1
    tool_spans = [span for span in traces[0].data.spans if span.name == "retry_once"]
    assert [span.status.status_code for span in tool_spans] == ["ERROR", "OK"]
    assert tool_spans[1].outputs == 2


@pytest.mark.asyncio
async def test_disabled_tracing_bypasses_async_hook_instrumentation():
    mlflow.pydantic_ai.autolog(log_traces=False)
    instrumentation = Instrumentation()
    call = ToolCallPart(tool_name="add", args={"left": 1, "right": 2})
    tool_def = ToolDefinition(name="add", parameters_json_schema={})
    handler_call_count = 0

    async def handler(args):
        nonlocal handler_call_count
        handler_call_count += 1
        return args["left"] + args["right"]

    ctx = MagicMock(realtime=False)
    result = await instrumentation.wrap_tool_execute(
        ctx,
        call=call,
        tool_def=tool_def,
        args=call.args,
        handler=handler,
    )

    assert result == 3
    assert handler_call_count == 1
    assert get_traces() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["before", "after"])
async def test_tool_autologging_failure_does_not_affect_tool_result(
    monkeypatch,
    failure_point,
):
    mlflow.pydantic_ai.autolog()
    instrumentation = Instrumentation()
    call = ToolCallPart(tool_name="add", args={"left": 1, "right": 2})
    tool_def = ToolDefinition(name="add", parameters_json_schema={})
    handler_call_count = 0

    def raise_instrumentation_error(*args, **kwargs):
        raise RuntimeError("instrumentation failed")

    async def handler(args):
        nonlocal handler_call_count
        handler_call_count += 1
        return args["left"] + args["right"]

    monkeypatch.setenv("MLFLOW_AUTOLOGGING_TESTING", "false")
    if failure_point == "before":
        monkeypatch.setattr(mlflow, "start_span", raise_instrumentation_error)
    else:
        monkeypatch.setattr(
            mlflow.pydantic_ai.autolog_v2,
            "serialize_output",
            raise_instrumentation_error,
        )

    ctx = MagicMock(realtime=False)
    result = await instrumentation.wrap_tool_execute(
        ctx,
        call=call,
        tool_def=tool_def,
        args=call.args,
        handler=handler,
    )

    assert result == 3
    assert handler_call_count == 1


@pytest.mark.asyncio
async def test_mcp_list_tools_uses_public_transport_payload():
    mlflow.pydantic_ai.autolog()
    toolset = object.__new__(MCPToolset)

    async def list_tools(self, *, future_option):
        assert future_option == "future-value"
        return [{"name": "remote_tool"}]

    result = await patched_mcp_list_tools(
        list_tools,
        toolset,
        future_option="future-value",
    )

    assert result == [{"name": "remote_tool"}]
    traces = get_traces()
    assert len(traces) == 1
    span = traces[0].data.spans[0]
    assert span.name == "MCPToolset.list_tools"
    assert span.span_type == SpanType.CHAIN
    assert span.inputs == {}
    assert span.outputs == [{"name": "remote_tool"}]


@pytest.mark.asyncio
async def test_mcp_tool_has_logical_and_nested_transport_spans():
    mlflow.pydantic_ai.autolog()
    instrumentation = object.__new__(Instrumentation)
    toolset = object.__new__(MCPToolset)
    call = ToolCallPart(tool_name="remote_tool", args={"value": 2})
    tool_def = ToolDefinition(name="remote_tool", parameters_json_schema={})

    async def direct_call_tool(
        self,
        name,
        args,
        *,
        metadata=None,
        use_task=False,
        future_option=None,
    ):
        assert metadata == {"request": "metadata"}
        assert use_task is True
        assert future_option == "future-value"
        return {"doubled": args["value"] * 2}

    async def execute_handler(args):
        return await patched_mcp_direct_call_tool(
            direct_call_tool,
            toolset,
            "remote_tool",
            args,
            metadata={"request": "metadata"},
            use_task=True,
            future_option="future-value",
        )

    async def execute(self, ctx, *, call, tool_def, args, handler, future_option):
        assert future_option == "future-value"
        return await handler(args)

    result = await patched_capability_tool_execute(
        execute,
        instrumentation,
        None,
        call=call,
        tool_def=tool_def,
        args={"value": 2},
        handler=execute_handler,
        future_option="future-value",
    )

    assert result == {"doubled": 4}
    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    assert [span.name for span in spans] == ["remote_tool", "MCPToolset.direct_call_tool"]
    assert spans[0].inputs == {"value": 2}
    assert spans[0].outputs == {"doubled": 4}
    assert spans[1].inputs == {"name": "remote_tool", "args": {"value": 2}}
    assert spans[1].outputs == {"doubled": 4}
    assert spans[1].parent_id == spans[0].span_id
    assert [span.span_type for span in spans] == [SpanType.TOOL, SpanType.CHAIN]


@pytest.mark.asyncio
async def test_mcp_direct_call_outside_tool_span_is_tool_span():
    mlflow.pydantic_ai.autolog()
    toolset = object.__new__(MCPToolset)

    async def direct_call_tool(self, name, args, *, metadata=None, use_task=False):
        return args["value"] * 2

    with mlflow.start_span(name="parent", span_type=SpanType.AGENT):
        result = await patched_mcp_direct_call_tool(
            direct_call_tool, toolset, "remote_tool", {"value": 2}
        )

    assert result == 4
    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    assert [(span.name, span.span_type) for span in spans] == [
        ("parent", SpanType.AGENT),
        ("MCPToolset.direct_call_tool", SpanType.TOOL),
    ]


@pytest.mark.asyncio
async def test_agent_mcp_tool_call_creates_one_tool_span():
    async def aenter(self):
        return self

    async def aexit(self, *args):
        return None

    async def list_tools(self):
        return [Tool.model_validate({"name": "add", "inputSchema": {"type": "object"}})]

    async def direct_call_tool(self, name, args, *, metadata=None, use_task=False):
        return args["a"] + args["b"]

    def call_add_once(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("add", {"a": 2, "b": 3})])
        return ModelResponse(parts=[TextPart("5")])

    with patch.multiple(
        MCPToolset,
        __aenter__=aenter,
        __aexit__=aexit,
        list_tools=list_tools,
        direct_call_tool=direct_call_tool,
    ):
        mlflow.pydantic_ai.autolog()
        try:
            toolset = MCPToolset("http://localhost/mcp")
            agent = Agent(FunctionModel(call_add_once), toolsets=[toolset])
            result = await agent.run("What is 2 + 3?")
        finally:
            # Disable before the mock exits; otherwise, the fixture's disable restores the stubs
            mlflow.pydantic_ai.autolog(disable=True)

    assert result.output == "5"
    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    span_names = [span.name for span in spans]
    assert span_names.count("MCPToolset.list_tools") == 2
    assert span_names.count("MCPToolset.direct_call_tool") == 1
    tool_spans = [span for span in spans if span.span_type == SpanType.TOOL]
    assert [(span.name, span.inputs, span.outputs) for span in tool_spans] == [
        ("add", {"a": 2, "b": 3}, 5)
    ]


@pytest.mark.asyncio
async def test_run_is_traced():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    assert (await agent.run("hi")).output == "hello"
    assert _span_names() == ["Agent.run", "TestModel.request"]


@pytest.mark.asyncio
async def test_run_stream_is_traced():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    async with agent.run_stream("hi") as result:
        assert await result.get_output() == "hello"
    assert _span_names() == ["Agent.run_stream", "TestModel.request"]


@pytest.mark.parametrize(
    "completion_method",
    ["stream_text", "stream_output", "stream_response", "get_output"],
)
@pytest.mark.parametrize("use_context_manager", [True, False])
def test_run_stream_sync_lifecycle(completion_method, use_context_manager):
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    result = agent.run_stream_sync("hi")

    def consume():
        value = getattr(result, completion_method)()
        return value if completion_method == "get_output" else list(value)

    if use_context_manager:
        with result:
            output = consume()
    else:
        output = consume()

    assert output
    traces = get_traces()
    assert len(traces) == 1
    spans = traces[0].data.spans
    assert [span.name for span in spans] == [
        "Agent.run_stream_sync",
        "Agent.run_stream",
        "TestModel.request",
    ]
    assert spans[1].parent_id == spans[0].span_id
    assert spans[2].parent_id == spans[1].span_id


def test_run_stream_sync_context_manager_allows_use_after_streaming():
    mlflow.pydantic_ai.autolog()
    agent = Agent(TestModel(custom_output_text="hello"))

    with agent.run_stream_sync("hi") as result:
        assert list(result.stream_text())
        # The caller still owns the result, so the stream must stay open and the span unended.
        assert get_traces() == []
        assert result.get_output() == "hello"

    assert _span_names() == [
        "Agent.run_stream_sync",
        "Agent.run_stream",
        "TestModel.request",
    ]


def test_run_stream_sync_cleanup_error_is_propagated_and_traced():
    class FailingResult:
        def __exit__(self, exc_type, exc_value, traceback):
            raise RuntimeError("cleanup failed")

    span = mlflow.start_span_no_context(
        name="Agent.run_stream_sync",
        span_type=SpanType.AGENT,
    )
    result = _StreamedRunResultSyncWrapper(FailingResult(), span)

    with pytest.raises(RuntimeError, match="cleanup failed"):
        result.__exit__(None, None, None)

    traces = get_traces()
    assert len(traces) == 1
    recorded_span = traces[0].data.spans[0]
    assert recorded_span.status.status_code == "ERROR"
    assert recorded_span.events[0].attributes["exception.message"] == "cleanup failed"
