import pytest
import pytest_asyncio
from fastmcp import Client
from fastmcp.exceptions import ToolError

import mlflow
from mlflow import MlflowClient
from mlflow.mcp import server


@pytest_asyncio.fixture
async def client(monkeypatch):
    monkeypatch.setattr(server, "MLFLOW_MCP_TOOLS", "genai")
    async with Client(server.create_mcp()) as c:
        yield c


@pytest.fixture
def experiment_id():
    experiment_id = MlflowClient().create_experiment("exp")
    mlflow.set_experiment(experiment_id=experiment_id)
    return experiment_id


async def _call(client, tool, **arguments):
    return (await client.call_tool(tool, arguments)).structured_content


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("search_experiments", {"order_by": "name ASC, experiment_id DESC"}),
        ("create_run", {"experiment_id": "0", "tags": ["env=prod"]}),
        ("get_experiment", {"experiment_id": "0", "output": "table"}),
        ("log_trace_feedback", {"trace_id": "tr-1", "name": "q", "metadata": '{"k":"v"}'}),
    ],
)
@pytest.mark.asyncio
async def test_cli_argument_shapes_do_not_match_the_tool_schema(client, tool, arguments):
    with pytest.raises(ToolError, match="validation error|validation failed"):
        await _call(client, tool, **arguments)


@pytest.mark.asyncio
async def test_register_judge_does_not_accept_provider_connection_options(client):
    name = "register_llm_judge_scorer"
    schema = next(t for t in await client.list_tools() if t.name == name).inputSchema
    arguments = {"experiment_id": "0", "name": "q", "instructions": "Rate {{ outputs }}"}
    for key, value in (("base_url", "https://example.com"), ("extra_headers", {"X-Team": "a"})):
        assert key not in schema["properties"]
        with pytest.raises(ToolError, match="validation error|validation failed"):
            await _call(client, name, **arguments, **{key: value})


@pytest.mark.asyncio
async def test_assessment_values_preserve_json_types(client, experiment_id):
    with mlflow.start_span("span") as span:
        trace_id = span.trace_id
    result = await _call(client, "log_trace_feedback", trace_id=trace_id, name="q", value="true")
    assert result["value"] == "true"
    args = {"trace_id": trace_id, "assessment_id": result["assessment_id"]}
    assert (await _call(client, "update_trace_assessment", **args, value=True))["value"] is True
    assert (await _call(client, "update_trace_assessment", **args, value=None))["value"] is True
    assert (await _call(client, "update_trace_assessment", **args, value="null"))["value"] == "null"


@pytest.mark.asyncio
async def test_link_traces_to_run_rejects_more_than_100_trace_ids(client, experiment_id):
    tool = next(t for t in await client.list_tools() if t.name == "link_traces_to_run")
    assert tool.inputSchema["properties"]["trace_ids"]["maxItems"] == 100
    run_id = MlflowClient().create_run(experiment_id).info.run_id
    trace_ids = [f"tr-{i:032x}" for i in range(101)]
    with pytest.raises(ToolError, match="Cannot link more than 100 traces"):
        await _call(client, "link_traces_to_run", run_id=run_id, trace_ids=trace_ids)


@pytest.mark.parametrize(
    ("tool", "arguments", "default"),
    [
        ("search_experiments", {}, 1000),
        ("list_runs", {"experiment_id": "0"}, 1000),
        ("search_traces", {"experiment_id": "0"}, 100),
    ],
)
@pytest.mark.asyncio
async def test_paged_tools_limit_page_sizes_and_accept_null(client, tool, arguments, default):
    schema = next(t for t in await client.list_tools() if t.name == tool).inputSchema
    prop = schema["properties"]["max_results"]
    assert prop["default"] == default
    integer = next(branch for branch in prop["anyOf"] if branch["type"] == "integer")
    assert (integer["minimum"], integer["maximum"]) == (1, default)
    for invalid in (0, default + 1):
        with pytest.raises(ToolError, match="validation error|validation failed"):
            await _call(client, tool, **arguments, max_results=invalid)
    omitted = await _call(client, tool, **arguments)
    assert await _call(client, tool, **arguments, max_results=None) == omitted
