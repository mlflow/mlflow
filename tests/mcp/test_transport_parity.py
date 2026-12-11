import asyncio
import json
import uuid

import httpx
import pytest
from fastmcp import Client
from jsonschema import validate

import mlflow
from mlflow import MlflowClient
from mlflow.entities import TraceInfo, TraceLocation, TraceState
from mlflow.environment_variables import MLFLOW_SERVER_ENABLE_MCP
from mlflow.mcp.tools import SHARED_TOOLS
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.store.tracking import SEARCH_MAX_RESULTS_DEFAULT
from mlflow.tracing.constant import TraceExperimentTagKey
from mlflow.tracing.utils.artifact_utils import TRACE_DATA_FILE_NAME, get_artifact_uri_for_trace
from mlflow.tracking._tracking_service.utils import _get_store

from tests.mcp.helpers import stdio_client
from tests.tracking.integration_test_utils import _init_server


@pytest.fixture
def mcp_url(db_uri, tmp_path):
    with _init_server(
        backend_uri=db_uri,
        root_artifact_uri=(tmp_path / "artifacts").as_uri(),
        extra_env={MLFLOW_SERVER_ENABLE_MCP.name: "true"},
    ) as url:
        mlflow.set_tracking_uri(db_uri)
        yield f"{url}/mcp"


@pytest.mark.asyncio
async def test_http_mcp_rejects_legacy_spans_but_allows_metadata(mcp_url, db_uri, tmp_path):
    store = _get_store(db_uri)
    eid = store.create_experiment("legacy", artifact_location=(tmp_path / "artifacts").as_uri())
    async with Client(mcp_url) as client:
        empty = await client.call_tool("search_traces", {"experiment_id": eid})
        assert empty.structured_content == {"traces": [], "next_page_token": None}
        trace_id = f"tr-{uuid.uuid4().hex}"
        info = store.start_trace(
            TraceInfo(
                trace_id=trace_id,
                trace_location=TraceLocation.from_experiment_id(eid),
                request_time=1000,
                execution_duration=50,
                state=TraceState.OK,
            )
        )
        payload = tmp_path / "source" / TRACE_DATA_FILE_NAME
        payload.parent.mkdir()
        payload.write_text(json.dumps({"spans": []}))
        get_artifact_repository(get_artifact_uri_for_trace(info)).log_artifact(str(payload))
        for tool, args in [
            ("get_trace", {"trace_id": trace_id}),
            ("search_traces", {"experiment_id": eid}),
        ]:
            result = await client.call_tool(tool, args, raise_on_error=False)
            assert result.is_error
            assert "legacy artifact-backed spans" in result.content[0].text
        metadata = await client.call_tool(
            "search_traces", {"experiment_id": eid, "include_spans": False}
        )
        (trace,) = metadata.structured_content["traces"]
        assert trace["info"]["trace_id"] == trace_id

    async with stdio_client(db_uri) as stdio:
        result = await stdio.call_tool("get_trace", {"trace_id": trace_id})
        assert result.structured_content["trace"]["info"]["trace_id"] == trace_id


@pytest.mark.asyncio
async def test_shared_tool_schemas_match_and_reject_hidden_arguments(mcp_url, db_uri):
    async with stdio_client(db_uri) as stdio, Client(mcp_url) as http:
        stdio_tools = {tool.name: tool for tool in await stdio.list_tools()}
        http_tools = {tool.name: tool for tool in await http.list_tools()}
        assert set(http_tools) == {t.name for t in SHARED_TOOLS} - {"update_experiment"}
        for name in http_tools:
            assert stdio_tools[name].inputSchema == http_tools[name].inputSchema
            assert "ctx" not in http_tools[name].inputSchema["properties"]
            assert "workspace" not in http_tools[name].inputSchema["properties"]
            assert stdio_tools[name].outputSchema == http_tools[name].outputSchema

        for client, tools in [(stdio, stdio_tools), (http, http_tools)]:
            assert "update_experiment" not in tools
            assert (
                "trace_archival_retention"
                not in tools["create_experiment"].inputSchema["properties"]
            )
            for extra in ({"workspace": "team"}, {"ctx": {}}, {"trace_archival_retention": "1d"}):
                result = await client.call_tool(
                    "create_experiment",
                    {"experiment_name": "should-not-exist", **extra},
                    raise_on_error=False,
                )
                assert result.is_error
        assert _get_store(db_uri).get_experiment_by_name("should-not-exist") is None


@pytest.mark.asyncio
async def test_shared_tool_writes_are_visible_across_transports(mcp_url, db_uri):
    async def call(client, tool, **args):
        result = await client.call_tool(tool, args)
        assert json.loads(result.content[0].text) == result.structured_content
        return result.structured_content

    async with stdio_client(db_uri) as stdio, Client(mcp_url) as http:
        for name, writer, reader in [("stdio", stdio, http), ("http", http, stdio)]:
            eid = (await call(writer, "create_experiment", experiment_name=name))["experiment_id"]
            await call(writer, "rename_experiment", experiment_id=eid, new_name=f"{name}-renamed")
            exp = await call(reader, "get_experiment", experiment_id=eid)
            assert exp["experiment"]["name"] == f"{name}-renamed"
            rid = (await call(writer, "create_run", experiment_id=eid, status="KILLED"))["run_id"]
            run = await call(reader, "describe_run", run_id=rid)
            assert run["run"]["info"]["status"] == "KILLED"

            mlflow.set_experiment(experiment_id=eid)
            with mlflow.start_span("answer") as span:
                pass
            mlflow.flush_trace_async_logging()
            trace = {"trace_id": span.trace_id}
            await call(writer, "link_traces_to_run", run_id=rid, trace_ids=[span.trace_id])
            await call(writer, "set_trace_tag", **trace, key="env", value="prod")
            found = await call(reader, "search_traces", experiment_id=eid, run_id=rid)
            (row,) = found["traces"]
            assert row["info"]["trace_id"] == span.trace_id
            assert row["info"]["tags"]["env"] == "prod"
            await call(writer, "delete_trace_tag", **trace, key="env")
            assert "env" not in (await call(reader, "get_trace", **trace))["trace"]["info"]["tags"]

            for tool in ["log_trace_feedback", "log_trace_expectation"]:
                logged = await call(writer, tool, **trace, name="quality", value=1)
                assessment = {**trace, "assessment_id": logged["assessment_id"]}
                assert await call(reader, "get_trace_assessment", **assessment) == logged
                updated = await call(writer, "update_trace_assessment", **assessment, value=0)
                assert updated["value"] == 0
                assert await call(reader, "get_trace_assessment", **assessment) == updated
                await call(writer, "delete_trace_assessment", **assessment)
            assert not (await call(reader, "get_trace", **trace))["trace"]["info"].get(
                "assessments"
            )
            assert await call(
                writer, "delete_traces", experiment_id=eid, trace_ids=[span.trace_id]
            ) == {"traces_deleted": 1}

            await call(
                writer,
                "register_llm_judge_scorer",
                experiment_id=eid,
                name="helpful",
                instructions="Assess {{ outputs }}.",
            )
            scorers = await call(reader, "list_scorers", experiment_id=eid)
            assert [s["name"] for s in scorers["scorers"]] == ["helpful"]

            for stage, tool in [("deleted", "delete_run"), ("active", "restore_run")]:
                await call(writer, tool, run_id=rid)
                assert (await call(reader, "describe_run", run_id=rid))["run"]["info"][
                    "lifecycle_stage"
                ] == stage
            for stage, tool in [("deleted", "delete_experiment"), ("active", "restore_experiment")]:
                await call(writer, tool, experiment_id=eid)
                assert (await call(reader, "get_experiment", experiment_id=eid))["experiment"][
                    "lifecycle_stage"
                ] == stage


@pytest.mark.asyncio
async def test_stdio_can_use_rest_without_a_remote_mcp_endpoint(db_uri, tmp_path):
    with _init_server(
        db_uri,
        (tmp_path / "artifacts").as_uri(),
        extra_env={MLFLOW_SERVER_ENABLE_MCP.name: "false", "MLFLOW_ENABLE_WORKSPACES": "false"},
    ) as url:
        async with stdio_client(url, env={"MLFLOW_ENABLE_WORKSPACES": "true"}) as client:
            tools = await client.list_tools()
            assert all("workspace" not in t.inputSchema["properties"] for t in tools)
            exp = await client.call_tool("create_experiment", {"experiment_name": "remote-stdio"})
            assert (
                MlflowClient(db_uri).get_experiment(exp.structured_content["experiment_id"]).name
                == "remote-stdio"
            )


@pytest.mark.asyncio
async def test_archival_tools_follow_the_tracking_server(db_uri, tmp_path):
    config = tmp_path / "archival.yaml"
    config.write_text(
        "trace_archival:\n  enabled: true\n"
        f"  location: {(tmp_path / 'archive').as_uri()}\n  retention: 30d\n"
    )
    with _init_server(
        db_uri,
        (tmp_path / "artifacts").as_uri(),
        extra_env={
            MLFLOW_SERVER_ENABLE_MCP.name: "true",
            "MLFLOW_TRACE_ARCHIVAL_CONFIG": str(config),
        },
    ) as url:
        async with Client(f"{url}/mcp") as http, stdio_client(url) as stdio:
            for name, client in [("http", http), ("stdio", stdio)]:
                schemas = {t.name: t.inputSchema["properties"] for t in await client.list_tools()}
                assert "trace_archival_retention" in schemas["create_experiment"]
                assert set(schemas["update_experiment"]) == {"experiment_id", "trace_archival"}
                created = await client.call_tool(
                    "create_experiment", {"experiment_name": name, "trace_archival_retention": "2d"}
                )
                eid = created.structured_content["experiment_id"]
                for opts in [{"archive_now": "6h"}, {"retention": None, "archive_now": False}]:
                    await client.call_tool(
                        "update_experiment", {"experiment_id": eid, "trace_archival": opts}
                    )
                    tags = MlflowClient(db_uri).get_experiment(eid).tags
                    assert (TraceExperimentTagKey.ARCHIVAL_RETENTION in tags) == (
                        "retention" not in opts
                    )
                    assert (TraceExperimentTagKey.ARCHIVE_NOW in tags) == bool(opts["archive_now"])

            config.write_text(config.read_text().replace("enabled: true", "enabled: false"))
            async with asyncio.timeout(20):
                while True:
                    schemas = {t.name: t.inputSchema["properties"] for t in await http.list_tools()}
                    if "update_experiment" not in schemas:
                        break
                    await asyncio.sleep(0.2)
            assert "trace_archival_retention" not in schemas["create_experiment"]
            for tool, args in [
                (
                    "update_experiment",
                    {"experiment_id": eid, "trace_archival": {"retention": "2d"}},
                ),
                (
                    "create_experiment",
                    {"experiment_name": "disabled", "trace_archival_retention": "2d"},
                ),
            ]:
                result = await http.call_tool(tool, args, raise_on_error=False)
                assert result.is_error
                assert "Disabled server capabilities: trace_archival" in result.content[0].text
            assert MlflowClient(db_uri).get_experiment_by_name("disabled") is None
            created = await http.call_tool("create_experiment", {"experiment_name": "ordinary"})
            assert created.structured_content["experiment_id"]


async def _walk_experiments(client) -> list[list[str]]:
    pages = []
    arguments = {}
    while True:
        page = (await client.call_tool("search_experiments", arguments)).structured_content
        pages.append([e["experiment_id"] for e in page["experiments"]])
        if not page.get("next_page_token"):
            return pages
        arguments = {"page_token": page["next_page_token"]}


@pytest.mark.asyncio
async def test_rest_shaped_tools_match_live_rest(mcp_url, db_uri):
    sdk = MlflowClient(db_uri)
    eid = sdk.create_experiment("rest-shapes", tags={"team": "support"})
    rid = sdk.create_run(eid, run_name="baseline").info.run_id
    sdk.log_metric(rid, "quality", 0.9)
    sdk.log_param(rid, "model", "v1")

    async with (
        httpx.AsyncClient(base_url=mcp_url.removesuffix("/mcp") + "/api/2.0/mlflow/") as rest,
        Client(mcp_url) as http,
        stdio_client(db_uri) as stdio,
    ):
        exp = await rest.get("experiments/get", params={"experiment_id": eid})
        run = await rest.get("runs/get", params={"run_id": rid})
        search = await rest.post("runs/search", json={"experiment_ids": [eid]})
        for response in (exp, run, search):
            response.raise_for_status()
        compact = search.json()
        assert compact["runs"][0]["data"].pop("metrics")[0]["key"] == "quality"
        for client in (http, stdio):
            schemas = {t.name: t.outputSchema for t in await client.list_tools()}
            for name, args, expected in [
                ("get_experiment", {"experiment_id": eid}, exp.json()),
                ("describe_run", {"run_id": rid}, run.json()),
                ("list_runs", {"experiment_id": eid}, compact),
                ("list_runs", {"experiment_id": eid, "include_metrics": True}, search.json()),
            ]:
                result = await client.call_tool(name, args)
                assert result.structured_content == expected
                validate(expected, schemas[name])
            assert "run" in schemas["describe_run"]["properties"]


@pytest.mark.asyncio
async def test_search_experiments_default_page_and_token_walk_match_on_both_transports(
    mcp_url, db_uri
):
    store = _get_store(db_uri)
    created = {store.create_experiment(f"exp-{i}") for i in range(SEARCH_MAX_RESULTS_DEFAULT + 1)}

    async with stdio_client(db_uri) as stdio, Client(mcp_url) as http:
        stdio_pages = await _walk_experiments(stdio)
        http_pages = await _walk_experiments(http)
        # An explicit null is the first default page on both transports.
        for client in (stdio, http):
            null_page = await client.call_tool("search_experiments", {"max_results": None})
            assert [
                e["experiment_id"] for e in null_page.structured_content["experiments"]
            ] == stdio_pages[0]

    assert stdio_pages == http_pages
    assert [len(page) for page in stdio_pages] == [SEARCH_MAX_RESULTS_DEFAULT, 2]
    seen = [experiment_id for page in stdio_pages for experiment_id in page]
    assert len(seen) == len(set(seen))
    assert set(seen) == created | {"0"}
