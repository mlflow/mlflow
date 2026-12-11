import asyncio
import base64
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest import mock

import pytest

pytest.importorskip("fastmcp", minversion="3.4.8")

import uvicorn
from fastapi.testclient import TestClient
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware.caching import ResponseCachingMiddleware
from fastmcp.server.middleware.error_handling import RetryMiddleware
from opentelemetry import propagate
from opentelemetry import trace as otel_trace
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.propagators.composite import CompositePropagator
from opentelemetry.sdk.trace import (
    ConcurrentMultiSpanProcessor,
    SpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import Decision, StaticSampler
from opentelemetry.trace import SpanKind, StatusCode

from mlflow.entities import Workspace
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.mcp.tracing import instrument_fastmcp
from mlflow.server.fastapi_app import create_fastapi_app
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.utils.otlp import OTLP_TRACES_PATH
from mlflow.utils import workspace_context
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

_MCP_ATTRIBUTES = (
    SpanAttributeKey.MCP_SERVER_NAME,
    SpanAttributeKey.MCP_SERVER_VERSION,
    SpanAttributeKey.MCP_TOOL_NAME,
)


class _DropSeamMarkerSampler(StaticSampler):
    def should_sample(
        self,
        parent_context,
        trace_id,
        name,
        kind=None,
        attributes=None,
        links=None,
        trace_state=None,
    ):
        attributes = dict(attributes or {})
        attributes.pop("fastmcp.span.seam", None)
        return super().should_sample(
            parent_context, trace_id, name, kind, attributes, links, trace_state
        )


@pytest.fixture
def otel_provider(monkeypatch, request):
    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(otel_trace._TRACER_PROVIDER_SET_ONCE, "_done", False)

    provider_factory = getattr(request, "param", TracerProvider)
    provider = provider_factory()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    otel_trace.set_tracer_provider(provider)
    yield provider, exporter
    provider.shutdown()


@contextmanager
def _running_server(server: FastMCP) -> Iterator[str]:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        uvicorn_server = uvicorn.Server(
            uvicorn.Config(
                server.http_app(path="/mcp"),
                host="127.0.0.1",
                port=port,
                lifespan="on",
                ws="none",
                timeout_graceful_shutdown=2,
            )
        )
        thread = threading.Thread(
            target=uvicorn_server.run,
            kwargs={"sockets": [sock]},
            name="fastmcp-tracing-test",
            daemon=True,
        )
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not uvicorn_server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    pytest.fail("FastMCP test server did not become ready")
                time.sleep(0.05)
            yield f"http://127.0.0.1:{port}/mcp"
        finally:
            uvicorn_server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def _tool_server() -> FastMCP:
    server = FastMCP("tracing-test")

    @server.tool
    def forecast(city: str) -> str:
        return f"Forecast for {city}"

    return server


def _tool_spans(exporter: InMemorySpanExporter):
    return [
        span
        for span in exporter.get_finished_spans()
        if span.kind == SpanKind.SERVER and span.attributes.get("mcp.method.name") == "tools/call"
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "otel_provider"),
    [
        (None, TracerProvider),
        ("1.2.3", TracerProvider),
        ("1.2.3", lambda: TracerProvider(active_span_processor=ConcurrentMultiSpanProcessor())),
    ],
    indirect=["otel_provider"],
)
async def test_instrument_fastmcp_stamps_native_tool_span(otel_provider, version):
    _, exporter = otel_provider
    server = _tool_server()
    instrument_fastmcp(
        server,
        name="com.example/weather",
        version=version,
    )

    tracer = otel_trace.get_tracer("weather-agent")
    async with Client(server) as client:
        with tracer.start_as_current_span("agent.run"):
            await client.list_tools()
            await client.call_tool("forecast", {"city": "Seattle"})

    tool_spans = _tool_spans(exporter)
    assert len(tool_spans) == 1
    server_span = tool_spans[0]
    assert server_span.name == "tools/call forecast"
    assert server_span.dropped_attributes == 0
    assert server_span.attributes["gen_ai.tool.name"] == "forecast"
    assert server_span.attributes["mcp.session.id"]
    expected = {
        SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
        SpanAttributeKey.MCP_TOOL_NAME: "forecast",
    }
    if version is not None:
        expected[SpanAttributeKey.MCP_SERVER_VERSION] = version
    assert {key: server_span.attributes.get(key) for key in expected} == expected
    assert (SpanAttributeKey.MCP_SERVER_VERSION in server_span.attributes) == (version is not None)

    spans = exporter.get_finished_spans()
    assert any(span.name == "agent.run" for span in spans)
    assert any(span.kind == SpanKind.CLIENT for span in spans)
    for span in spans:
        if span is not server_span:
            assert not set(_MCP_ATTRIBUTES).intersection(span.attributes)


@pytest.mark.asyncio
async def test_instrument_fastmcp_stamps_renamed_tool_span(otel_provider):
    class NormalizeSpanName(SpanProcessor):
        def on_start(self, span, parent_context=None):
            if span.name.startswith("tools/call "):
                span.update_name("tools/call")

    provider, exporter = otel_provider
    provider.add_span_processor(NormalizeSpanName())
    server = FastMCP("weather")

    @server.tool
    async def forecast_today() -> str:
        # A separate lookup during execution must preserve the invoked tool's identity.
        assert await server.get_tool("other") is None
        return "sunny"

    instrument_fastmcp(server, name="ac/tools", version="12345678")
    result = await server.call_tool("forecast_today")

    assert result.content[0].text == "sunny"
    (span,) = [s for s in exporter.get_finished_spans() if s.kind == SpanKind.SERVER]
    assert span.name == "tools/call"
    assert span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "ac/tools"
    assert span.attributes[SpanAttributeKey.MCP_SERVER_VERSION] == "12345678"
    assert span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "forecast_today"


@pytest.mark.asyncio
async def test_instrument_fastmcp_stamps_each_retry_attempt(otel_provider):
    _, exporter = otel_provider
    server = FastMCP("weather")
    attempts = 0

    @server.tool
    def forecast() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise ConnectionError("temporary failure")
        return "sunny"

    instrument_fastmcp(server, name="com.example/weather", version="1.2.3")
    server.add_middleware(RetryMiddleware(max_retries=1, base_delay=0))
    result = await server.call_tool("forecast")

    assert result.content[0].text == "sunny"
    spans = _tool_spans(exporter)
    assert [span.status.status_code for span in spans] == [StatusCode.ERROR, StatusCode.UNSET]
    for span in spans:
        assert span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "com.example/weather"
        assert span.attributes[SpanAttributeKey.MCP_SERVER_VERSION] == "1.2.3"
        assert span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "forecast"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "otel_provider",
    [
        pytest.param(TracerProvider, id="default-sampler"),
        pytest.param(
            lambda: TracerProvider(sampler=_DropSeamMarkerSampler(Decision.RECORD_AND_SAMPLE)),
            id="sampler-drops-seam-marker",
        ),
    ],
    indirect=True,
)
async def test_fastmcp_client_propagates_trace_to_server_span(otel_provider):
    _, exporter = otel_provider
    server = _tool_server()
    instrument_fastmcp(
        server,
        name="com.example/weather",
        version="1.2.3",
    )

    with _running_server(server) as server_url:
        tracer = otel_trace.get_tracer("weather-agent")
        async with Client(server_url) as client:
            with tracer.start_as_current_span("agent.run") as agent_span:
                result = await client.call_tool("forecast", {"city": "Seattle"})
                assert result.content[0].text == "Forecast for Seattle"

    spans = exporter.get_finished_spans()
    agent_span = next(span for span in spans if span.name == "agent.run")
    client_span = next(
        span
        for span in spans
        if span.kind == SpanKind.CLIENT and span.name == "tools/call forecast"
    )
    (server_span,) = _tool_spans(exporter)

    assert client_span.context.trace_id == agent_span.context.trace_id
    assert client_span.parent.span_id == agent_span.context.span_id
    assert server_span.context.trace_id == agent_span.context.trace_id
    assert server_span.parent.is_remote
    assert server_span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "com.example/weather"
    assert server_span.attributes[SpanAttributeKey.MCP_SERVER_VERSION] == "1.2.3"
    assert server_span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "forecast"


@pytest.mark.asyncio
@pytest.mark.parametrize("prepopulate_tool_name", [False, True])
async def test_cached_http_tool_call_keeps_registry_identity(otel_provider, prepopulate_tool_name):
    pytest.importorskip("fastmcp", minversion="4.0.0")
    provider, exporter = otel_provider
    if prepopulate_tool_name:

        class AddToolName(SpanProcessor):
            def on_start(self, span, parent_context=None):
                if span.attributes.get("mcp.method.name") == "tools/call":
                    span.set_attribute("gen_ai.tool.name", "forecast")

        provider.add_span_processor(AddToolName())

    server = FastMCP("weather", middleware=[ResponseCachingMiddleware()])
    calls = 0

    @server.tool
    def forecast() -> str:
        nonlocal calls
        calls += 1
        return "sunny"

    instrument_fastmcp(server, name="com.example/weather", version="1.2.3")
    with _running_server(server) as server_url:
        async with Client(server_url) as client:
            for _ in range(2):
                result = await client.call_tool("forecast", {})
                assert result.content[0].text == "sunny"

    assert calls == 1
    spans = _tool_spans(exporter)
    assert len(spans) == 2
    for span in spans:
        assert span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "com.example/weather"
        assert span.attributes[SpanAttributeKey.MCP_SERVER_VERSION] == "1.2.3"
        assert span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "forecast"


@pytest.mark.asyncio
async def test_request_without_propagated_context_starts_root_server_trace(
    otel_provider, monkeypatch
):
    _, exporter = otel_provider
    server = _tool_server()
    instrument_fastmcp(server, name="com.example/weather")

    monkeypatch.setattr(propagate, "_HTTP_TEXT_FORMAT", CompositePropagator([]))
    with _running_server(server) as server_url:
        async with Client(server_url) as client:
            await client.call_tool("forecast", {"city": "Seattle"})

    server_span = _tool_spans(exporter)[0]
    assert server_span.parent is None
    assert server_span.context.trace_id != 0
    assert server_span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "com.example/weather"
    assert server_span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "forecast"
    assert SpanAttributeKey.MCP_SERVER_VERSION not in server_span.attributes


def test_instrument_fastmcp_is_idempotent_and_rejects_conflicts(otel_provider):
    server = _tool_server()
    initial_middleware_count = len(server.middleware)

    instrument_fastmcp(server, name="com.example/weather")
    instrument_fastmcp(server, name="com.example/weather")

    assert len(server.middleware) == initial_middleware_count + 1
    with pytest.raises(MlflowException, match="already instrumented"):
        instrument_fastmcp(server, name="com.example/other")
    assert len(server.middleware) == initial_middleware_count + 1


def test_instrument_fastmcp_requires_sdk_global_provider(monkeypatch):
    monkeypatch.setattr(otel_trace, "_TRACER_PROVIDER", None)
    monkeypatch.setattr(otel_trace._TRACER_PROVIDER_SET_ONCE, "_done", False)
    server = _tool_server()
    initial_middleware_count = len(server.middleware)

    with pytest.raises(MlflowException, match="initialized OpenTelemetry SDK TracerProvider"):
        instrument_fastmcp(server, name="com.example/weather")
    assert len(server.middleware) == initial_middleware_count


@pytest.mark.asyncio
async def test_concurrent_fastmcp_servers_share_provider_without_cross_attribution(otel_provider):
    _, exporter = otel_provider
    weather_server = FastMCP("weather")
    maps_server = FastMCP("maps")

    @weather_server.tool
    async def forecast(city: str) -> str:
        await asyncio.sleep(0.01)
        return f"Forecast for {city}"

    @maps_server.tool
    async def forecast(city: str) -> str:
        await asyncio.sleep(0.01)
        return f"Map for {city}"

    instrument_fastmcp(weather_server, name="com.example/weather")
    instrument_fastmcp(maps_server, name="com.example/maps")

    await asyncio.gather(
        weather_server.call_tool("forecast", {"city": "Seattle"}),
        maps_server.call_tool("forecast", {"city": "Seattle"}),
    )

    assert {
        (
            span.attributes[SpanAttributeKey.MCP_SERVER_NAME],
            span.attributes[SpanAttributeKey.MCP_TOOL_NAME],
        )
        for span in _tool_spans(exporter)
    } == {
        ("com.example/weather", "forecast"),
        ("com.example/maps", "forecast"),
    }


def _assert_mcp_attributes_by_span_name(exporter: InMemorySpanExporter, expected):
    spans = {
        span.name: span
        for span in exporter.get_finished_spans()
        if span.name.startswith("tools/call ")
        and span.attributes.get("mcp.method.name") == "tools/call"
        and span.kind in (SpanKind.SERVER, SpanKind.INTERNAL)
    }
    assert spans.keys() == expected.keys()
    for name, span in spans.items():
        attributes = {
            key: span.attributes[key] for key in _MCP_ATTRIBUTES if key in span.attributes
        }
        # FastMCP 4 emits INTERNAL spans for nested calls within the same request.
        assert attributes == (expected[name] if span.kind == SpanKind.SERVER else {})


@pytest.mark.asyncio
async def test_mounted_servers_stamp_their_own_identity(otel_provider):
    _, exporter = otel_provider
    parent = FastMCP("parent")
    child = _tool_server()
    parent.mount(child, namespace="kid")
    instrument_fastmcp(parent, name="com.example/parent")
    instrument_fastmcp(child, name="com.example/child")

    await parent.call_tool("kid_forecast", {"city": "Seattle"})

    expected = {
        "tools/call kid_forecast": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/parent",
            SpanAttributeKey.MCP_TOOL_NAME: "kid_forecast",
        },
        "tools/call forecast": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/child",
            SpanAttributeKey.MCP_TOOL_NAME: "forecast",
        },
    }
    _assert_mcp_attributes_by_span_name(exporter, expected)


@pytest.mark.asyncio
async def test_uninstrumented_gateway_span_is_not_stamped_with_mounted_server_identity(
    otel_provider,
):
    _, exporter = otel_provider
    server = _tool_server()
    gateway = FastMCP("gateway")
    gateway.mount(server, namespace="weather")

    @server.tool
    async def relay() -> str:
        # The gateway's lookup reaches the mounted server's get_tool while this call is active.
        await gateway.call_tool("weather_forecast", {"city": "Seattle"})
        return "relayed"

    instrument_fastmcp(server, name="com.example/weather")
    await server.call_tool("relay")

    expected = {
        "tools/call relay": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
            SpanAttributeKey.MCP_TOOL_NAME: "relay",
        },
        "tools/call weather_forecast": {},
        "tools/call forecast": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
            SpanAttributeKey.MCP_TOOL_NAME: "forecast",
        },
    }
    _assert_mcp_attributes_by_span_name(exporter, expected)


@pytest.mark.asyncio
async def test_nested_calls_stamp_each_tool_span_and_skip_uninstrumented_server(otel_provider):
    _, exporter = otel_provider
    server = FastMCP("weather")
    other = _tool_server()

    @server.tool
    async def lookup() -> str:
        return "found"

    @server.tool
    async def plan() -> str:
        await other.call_tool("forecast", {"city": "Seattle"})
        await server.call_tool("lookup")
        return "planned"

    instrument_fastmcp(server, name="com.example/weather")
    await server.call_tool("plan")

    expected = {
        "tools/call forecast": {},
        "tools/call lookup": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
            SpanAttributeKey.MCP_TOOL_NAME: "lookup",
        },
        "tools/call plan": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
            SpanAttributeKey.MCP_TOOL_NAME: "plan",
        },
    }
    _assert_mcp_attributes_by_span_name(exporter, expected)


@pytest.mark.asyncio
async def test_background_task_after_call_ends_is_not_stamped(otel_provider):
    _, exporter = otel_provider
    server = _tool_server()
    call_finished = asyncio.Event()
    background = []

    @server.tool
    async def spawn() -> str:
        async def later():
            await call_finished.wait()
            # The task inherited the finished call's request state.
            await server.call_tool("forecast", {"city": "Seattle"}, run_middleware=False)

        background.append(asyncio.ensure_future(later()))
        return "spawned"

    instrument_fastmcp(server, name="com.example/weather")
    await server.call_tool("spawn")
    call_finished.set()
    await background[0]

    expected = {
        "tools/call spawn": {
            SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather",
            SpanAttributeKey.MCP_TOOL_NAME: "spawn",
        },
        "tools/call forecast": {},
    }
    _assert_mcp_attributes_by_span_name(exporter, expected)


@pytest.mark.asyncio
async def test_tool_failure_preserves_fastmcp_error_and_cleans_request_context(otel_provider):
    provider, exporter = otel_provider
    server = FastMCP("tracing-test")

    @server.tool
    def fail() -> str:
        raise ValueError("tool failed")

    instrument_fastmcp(server, name="com.example/failure")

    with pytest.raises(ToolError, match="tool failed"):
        await server.call_tool("fail")

    server_span = _tool_spans(exporter)[0]
    assert server_span.attributes[SpanAttributeKey.MCP_SERVER_NAME] == "com.example/failure"
    assert server_span.attributes[SpanAttributeKey.MCP_TOOL_NAME] == "fail"
    assert server_span.status.status_code == StatusCode.ERROR

    tracer = provider.get_tracer("fastmcp")
    with tracer.start_as_current_span("tools/call unrelated", kind=SpanKind.SERVER):
        pass
    unrelated_span = next(
        span for span in exporter.get_finished_spans() if span.name == "tools/call unrelated"
    )
    assert not set(_MCP_ATTRIBUTES).intersection(unrelated_span.attributes)


@pytest.mark.asyncio
async def test_stamping_failure_does_not_fail_tool_call(otel_provider):
    _, exporter = otel_provider
    server = _tool_server()

    with mock.patch(
        "fastmcp.server.dependencies.get_context", side_effect=RuntimeError("no context")
    ) as mock_get_context:
        instrument_fastmcp(server, name="com.example/weather")

    with mock.patch("mlflow.mcp.tracing._logger.debug") as mock_debug:
        result = await server.call_tool("forecast", {"city": "Seattle"})

    mock_get_context.assert_called_once_with()
    assert result.content[0].text == "Forecast for Seattle"
    mock_debug.assert_called_once()
    (span,) = _tool_spans(exporter)
    assert not set(_MCP_ATTRIBUTES).intersection(span.attributes)
    assert span.status.status_code != StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("server_first", [True, False])
async def test_fastmcp_spans_can_be_ingested_and_searched_in_workspace(
    monkeypatch, db_uri, tmp_path, otel_provider, server_first
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = WorkspaceAwareSqlAlchemyStore(db_uri, tmp_path.as_uri())
    with workspace_context.WorkspaceContext("team-a"):
        experiment_id = store.create_experiment("fastmcp-otel-ingestion")
    monkeypatch.setattr("mlflow.server.otel_api._get_tracking_store", lambda: store)
    monkeypatch.setattr("mlflow.server.handlers._tracking_store", store)
    monkeypatch.setattr(
        "mlflow.server.fastapi_app.resolve_workspace_for_request_if_enabled",
        lambda _path, header_workspace: Workspace(name=header_workspace),
    )

    provider, exporter = otel_provider
    server = _tool_server()
    instrument_fastmcp(
        server,
        name="com.example/weather",
        version="1.2.3",
    )
    with _running_server(server) as server_url:
        async with Client(server_url) as client:
            with provider.get_tracer("weather-agent").start_as_current_span("agent.run") as agent:
                trace_id = f"tr-{agent.get_span_context().trace_id:032x}"
                await client.call_tool("forecast", {"city": "Seattle"})

    spans = exporter.get_finished_spans()
    server_batch = [span for span in spans if span.kind == SpanKind.SERVER]
    agent_batch = [span for span in spans if span.kind != SpanKind.SERVER]
    batches = (server_batch, agent_batch) if server_first else (agent_batch, server_batch)
    tracking_client = TestClient(create_fastapi_app(), base_url="http://localhost")
    for batch in batches:
        response = tracking_client.post(
            OTLP_TRACES_PATH,
            content=encode_spans(batch).SerializeToString(),
            headers={
                "Content-Type": "application/x-protobuf",
                "X-MLflow-Experiment-Id": experiment_id,
                WORKSPACE_HEADER_NAME: "team-a",
            },
        )
        assert response.status_code == 200

    search_response = tracking_client.post(
        "/api/3.0/mlflow/traces/search",
        json={
            "locations": [{"mlflow_experiment": {"experiment_id": experiment_id}}],
            "filter": "mcp_server = 'com.example/weather' AND mcp_server.version = '1.2.3'",
            "max_results": 10,
        },
        headers={WORKSPACE_HEADER_NAME: "team-a"},
    )
    assert search_response.status_code == 200
    assert [trace["trace_id"] for trace in search_response.json()["traces"]] == [trace_id]

    response = tracking_client.get(
        "/api/3.0/mlflow/traces/batchGet",
        params={"trace_ids": trace_id},
        headers={WORKSPACE_HEADER_NAME: "team-a"},
    )
    assert response.status_code == 200
    (stored_trace,) = response.json()["traces"]
    stored_spans = stored_trace["spans"]
    (root,) = [s for s in stored_spans if s["name"] == "agent.run"]
    tool_spans = {s["kind"]: s for s in stored_spans if s["name"] == "tools/call forecast"}
    assert not root.get("parent_span_id")
    assert tool_spans["SPAN_KIND_CLIENT"]["parent_span_id"] == root["span_id"]
    (exported_server_span,) = _tool_spans(exporter)
    stored_parent_span_id = base64.b64decode(tool_spans["SPAN_KIND_SERVER"]["parent_span_id"])
    assert int.from_bytes(stored_parent_span_id, "big") == exported_server_span.parent.span_id
