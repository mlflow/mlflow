from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from fastmcp import Client

import mlflow
from mlflow.environment_variables import (
    _MLFLOW_SEARCH_TRACES_MAX_BATCH_SIZE,
    MLFLOW_SEARCH_TRACES_MAX_THREADS,
    MLFLOW_SERVER_ENABLE_MCP,
    MLFLOW_SERVER_MCP_READ_ONLY,
)
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import _ServerTracingClient
from mlflow.mcp.server import create_mcp
from mlflow.mcp.tools import SHARED_TOOLS
from mlflow.server.fastapi_app import create_fastapi_app
from mlflow.tracing.client import TracingClient

from tests.mcp.helpers import http_client


@pytest.mark.asyncio
async def test_read_only_mode_excludes_writes_only_on_http(monkeypatch):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    monkeypatch.setenv(MLFLOW_SERVER_MCP_READ_ONLY.name, "true")
    async with http_client(create_fastapi_app()) as http, Client(create_mcp()) as stdio:
        assert {t.name for t in await http.list_tools()} == {
            t.name for t in SHARED_TOOLS if t.read_only
        }
        args = {"experiment_name": "read-only-test"}
        denied = await http.call_tool("create_experiment", args, raise_on_error=False)
        assert denied.is_error
        assert "create_experiment" in denied.content[0].text
        assert not (await stdio.call_tool("create_experiment", args)).is_error


@pytest.mark.parametrize(("http", "workers"), [(True, 1), (False, 4)])
def test_search_span_batch_concurrency(monkeypatch, http, workers):
    monkeypatch.setenv(MLFLOW_SEARCH_TRACES_MAX_THREADS.name, "4")
    monkeypatch.setenv(_MLFLOW_SEARCH_TRACES_MAX_BATCH_SIZE.name, "2")
    experiment_id = mlflow.set_experiment("batch-search").experiment_id
    for i in range(3):
        with mlflow.start_span(f"span-{i}"):
            pass

    client = TracingClient()
    store = client.store
    if http:
        client = _ServerTracingClient(store)
    with (
        patch("mlflow.tracing.client.ThreadPoolExecutor", wraps=ThreadPoolExecutor) as pool,
        patch.object(store, "batch_get_traces", wraps=store.batch_get_traces) as batch_get,
    ):
        traces = client.search_traces(locations=[experiment_id])

    assert len(traces) == 3
    pool.assert_called_once_with(max_workers=workers, thread_name_prefix="MlflowTracingSearch")
    assert sorted(len(call.args[0]) for call in batch_get.call_args_list) == [1, 2]


def test_http_get_trace_does_not_wait_for_missing_v4_trace():
    experiment_id = mlflow.create_experiment("missing-v4-trace")
    store = TracingClient().store
    client = _ServerTracingClient(store)
    with (
        patch.object(store, "batch_get_traces", wraps=store.batch_get_traces) as batch_get,
        patch("mlflow.tracing.client.time.sleep") as sleep,
        pytest.raises(MlflowException, match="is not found"),
    ):
        client.get_trace(f"trace:/{experiment_id}/abc")

    batch_get.assert_called_once_with([f"trace:/{experiment_id}/abc"], experiment_id)
    sleep.assert_not_called()
