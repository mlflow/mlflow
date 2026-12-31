import asyncio
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager

import anyio
import httpx
import pytest
import pytest_asyncio
from click.testing import CliRunner
from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport
from flask import Response, request
from starlette.requests import Request
from starlette.responses import Response as ASGIResponse
from starlette.testclient import TestClient
from werkzeug.datastructures import Authorization

import mlflow
from mlflow.cli import server
from mlflow.environment_variables import (
    MLFLOW_ARTIFACTS_PRESIGNED_ONLY,
    MLFLOW_SERVER_ENABLE_MCP,
    MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS,
)
from mlflow.exceptions import MlflowException
from mlflow.mcp.cli import cli as mcp_cli
from mlflow.mcp.http_server import _ALLOWED_OPERATIONS, _ASGIStore, _caller_headers, _tracking_route
from mlflow.mcp.tools import SHARED_TOOLS
from mlflow.protos import service_pb2 as api
from mlflow.server import app as flask_app
from mlflow.server.fastapi_app import create_fastapi_app
from mlflow.server.handlers import STATIC_PREFIX_ENV_VAR, get_handler
from mlflow.tracking._tracking_service.utils import _get_store

from tests.mcp.helpers import http_client, mcp_basic_auth, stdio_client
from tests.server.auth.auth_test_utils import (
    ADMIN_PASSWORD,
    ADMIN_USERNAME,
    create_user,
    grant_role_permission,
    write_isolated_auth_config,
)
from tests.tracking.integration_test_utils import _init_server


def header_auth():
    if (
        request.headers.get("Authorization") != "Bearer test-token"
        or request.headers.get("X-Test-Auth") != "test-value"
        or request.headers.get("Accept-Language") != "fr"
    ):
        return Response(status=401)
    if request.path != "/tracking/mcp" and "X-Test-Unlisted" in request.headers:
        return Response(status=403)
    return Authorization("test", {"username": ADMIN_USERNAME})


def single_rest_slot_app():
    # Uvicorn factory: with only one REST slot, even a single synchronous tool
    # would block waiting for its own slot if MCP used the default limiter.
    from mlflow.server.auth import create_app

    app = create_app()
    lifespan = app.router.lifespan_context

    @asynccontextmanager
    async def limited(app):
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        async with lifespan(app):
            yield

    app.router.lifespan_context = limited
    return app


@pytest_asyncio.fixture
async def rest_client():
    async with httpx.AsyncClient() as client:
        yield client


@pytest.mark.asyncio
@pytest.mark.parametrize("forward_custom_header", [False, True])
async def test_forwarded_headers_with_one_rest_slot(
    tmp_path, db_uri, forward_custom_header, rest_client
):
    config = write_isolated_auth_config(tmp_path)
    config.write_text(
        config.read_text().replace(
            "mlflow.server.auth:authenticate_request_basic_auth",
            "tests.mcp.test_server:header_auth",
        )
    )
    with _init_server(
        backend_uri=db_uri,
        root_artifact_uri=(tmp_path / "artifacts").as_uri(),
        app="tests.mcp.test_server:single_rest_slot_app",
        extra_env={
            "_MLFLOW_SGI_NAME": "uvicorn",
            "MLFLOW_FLASK_SERVER_SECRET_KEY": "test-key",
            "MLFLOW_AUTH_CONFIG_PATH": str(config),
            "MLFLOW_HTTP_REQUEST_TIMEOUT": "5",
            STATIC_PREFIX_ENV_VAR: "/tracking",
            MLFLOW_SERVER_ENABLE_MCP.name: "true",
            MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS.name: "x-Test-Auth, Accept-Language"
            if forward_custom_header
            else "",
        },
    ) as url:
        rest_headers = {"Authorization": "Bearer test-token"}
        if forward_custom_header:
            rest_headers.update({"X-Test-Auth": "test-value", "Accept-Language": "fr"})
        rest = await rest_client.post(
            f"{url}/tracking/api/2.0/mlflow/experiments/search",
            headers=rest_headers,
            json={"view_type": "ACTIVE_ONLY", "max_results": 1000},
        )
        assert rest.status_code == (200 if forward_custom_header else 401)

        def client():
            return Client(
                StreamableHttpTransport(
                    f"{url}/tracking/mcp",
                    headers={
                        "Authorization": "Bearer test-token",
                        "X-Test-Auth": "test-value",
                        "Accept-Language": "fr",
                        "X-Test-Unlisted": "outer-only",
                    },
                ),
                timeout=10,
            )

        async with client() as first, client() as second:
            results = await asyncio.gather(
                *(
                    c.call_tool("search_experiments", {}, raise_on_error=False)
                    for c in (first, second)
                )
            )
            for result in results:
                if forward_custom_header:
                    assert not result.is_error
                    assert result.structured_content == rest.json()
                else:
                    assert result.is_error
                    assert "Authentication required" in result.content[0].text


@pytest.mark.parametrize("name", ["authorization", "x-mlflow-workspace", "x-test-auth"])
@pytest.mark.parametrize("second_header", ["duplicate", "connection"])
def test_ambiguous_identity_or_workspace_is_not_forwarded(name, second_header):
    headers = [(name.encode(), b"value")]
    headers.append(
        (name.encode(), b"other")
        if second_header == "duplicate"
        else (b"connection", name.encode())
    )
    incoming = Request({"type": "http", "headers": headers})
    with pytest.raises(MlflowException, match="Ambiguous MCP request header"):
        _caller_headers(incoming, {name}, None)


@pytest.mark.parametrize(
    "name",
    [
        "*",
        "Host",
        "Content-Length",
        "Content-Type",
        "Connection",
        "Transfer-Encoding",
        "X-MLflow-Internal-Gateway-Token",
        "X-MLflow-Assistant-Delegation",
        "Cookie",
        "Origin",
    ],
)
def test_unsafe_forwarded_header_rejected_at_startup(monkeypatch, name):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    monkeypatch.setenv(MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS.name, name)
    with pytest.raises(MlflowException, match="Invalid or reserved header") as exc:
        create_fastapi_app()
    assert repr(name.lower()) in str(exc.value)


def test_basic_auth_constructs_only_its_own_mcp_app(monkeypatch, tmp_path):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    monkeypatch.setenv("_MLFLOW_SGI_NAME", "uvicorn")
    monkeypatch.setenv("MLFLOW_FLASK_SERVER_SECRET_KEY", "test-key")
    monkeypatch.setenv("MLFLOW_AUTH_CONFIG_PATH", str(write_isolated_auth_config(tmp_path)))
    # A fresh interpreter is essential: the duplicate was constructed at module import time.
    subprocess.check_call(
        [
            sys.executable,
            "-c",
            textwrap.dedent("""
                from unittest.mock import patch
                from mlflow.mcp import http_server

                with patch.object(http_server, "create_server_mcp_app",
                                  wraps=http_server.create_server_mcp_app) as create_mcp:
                    from mlflow.server.auth import create_app
                    app = create_app()
                    create_mcp.assert_called_once_with("/mcp", app)
                    assert any(
                        route.app is app.state.tracking_mcp
                        for route in app.routes if getattr(route, "path", "") == "/mcp"
                    )

                    from mlflow.server.fastapi_app import app as default_app
                    from uvicorn.importer import import_from_string
                    assert import_from_string("mlflow.server.fastapi_app:app") is default_app
                    assert default_app is not app
            """),
        ],
    )


@pytest.mark.parametrize("flag", ["--artifacts-only", "--gunicorn-opts=", "--waitress-opts="])
def test_enable_mcp_rejects_non_tracking_asgi_server(flag, monkeypatch):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    result = CliRunner().invoke(server, [flag])
    assert result.exit_code == 2
    assert "--enable-mcp requires" in result.output


@pytest.mark.asyncio
async def test_tracking_mcp_with_presigned_only_artifacts(tmp_path, db_uri):
    with _init_server(
        backend_uri=db_uri,
        root_artifact_uri=(tmp_path / "artifacts").as_uri(),
        extra_env={
            MLFLOW_SERVER_ENABLE_MCP.name: "true",
            MLFLOW_ARTIFACTS_PRESIGNED_ONLY.name: "true",
        },
    ) as url:
        async with Client(f"{url}/mcp") as client:
            result = await client.call_tool("get_experiment", {"experiment_id": "0"})
            assert result.structured_content["experiment"]["experiment_id"] == "0"


@pytest.mark.parametrize("operation", _ALLOWED_OPERATIONS, ids=lambda operation: operation.__name__)
def test_tracking_route_matches_registered_operation(operation):
    ids = {"trace_id": "tr-example", "request_id": "tr-example", "assessment_id": "a-example"}
    method, path = _tracking_route(operation, {**ids, "assessment": ids})
    endpoint, _ = flask_app.url_map.bind("").match(path, method)
    assert flask_app.view_functions[endpoint] is get_handler(operation)


def test_fixed_trace_routes_cannot_be_used_as_trace_info_ids():
    prefix = "/api/3.0/mlflow/traces/"
    for rule in flask_app.url_map.iter_rules():
        if "GET" in rule.methods and not rule.arguments and rule.rule.startswith(prefix):
            trace_id = rule.rule.removeprefix(prefix)
            if "/" not in trace_id:
                with pytest.raises(MlflowException, match="Invalid ID"):
                    _tracking_route(api.GetTraceInfoV3, {"trace_id": trace_id})


@pytest.mark.parametrize("value", ["", "..", "a/b", "a%2fb", "a?b", "a#b", "a\\b"])
def test_assessment_id_must_be_one_path_segment(value):
    with pytest.raises(MlflowException, match="Invalid ID"):
        _tracking_route(
            api.UpdateAssessment, {"assessment": {"trace_id": "tr-1", "assessment_id": value}}
        )


@pytest.mark.asyncio
async def test_store_uses_operation_and_payload_not_sdk_url():
    requests = []

    def handle(request):
        requests.append((request.method, request.url.path))
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://localhost"
    ) as client:
        store = _ASGIStore(client, "")
        await anyio.to_thread.run_sync(
            store._call_endpoint, api.GetTraceInfoV3, '{"trace_id":"tr-example"}', "/unused"
        )
        with pytest.raises(MlflowException, match="Unsupported MCP tracking operation"):
            await anyio.to_thread.run_sync(store._call_endpoint, api.StartTraceV3)
    assert requests == [("GET", "/api/3.0/mlflow/traces/tr-example")]


@pytest.mark.asyncio
async def test_store_lists_scorers_with_rest_tags():
    def handle(request):
        assert request.method == "GET"
        assert request.url.path == "/api/3.0/mlflow/scorers/list"
        assert request.url.params["experiment_id"] == "123"
        return httpx.Response(
            200,
            json={
                "scorers": [
                    {"experiment_id": 123, "scorer_name": "judge", "tags": {"team": "quality"}}
                ]
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://localhost"
    ) as client:
        (scorer,) = await anyio.to_thread.run_sync(_ASGIStore(client, "").list_scorers, "123")
    assert scorer.scorer_name == "judge"
    assert scorer.tags == {"team": "quality"}


@pytest.mark.asyncio
async def test_inner_deadline_reports_timeout(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "0")

    async def handle(request):
        await anyio.sleep_forever()

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://localhost"
    ) as client:
        with pytest.raises(MlflowException, match="0 seconds.*MLFLOW_HTTP_REQUEST_TIMEOUT") as exc:
            await anyio.to_thread.run_sync(_ASGIStore(client, "").get_run, "abc")
        assert exc.value.error_code == "DEADLINE_EXCEEDED"


@pytest.mark.asyncio
async def test_same_tool_can_fetch_trace_batches_concurrently():
    both_batches = asyncio.Barrier(2)

    async def handle(request):
        # Neither batch can finish until the other has reached the endpoint.
        await asyncio.wait_for(both_batches.wait(), timeout=5)
        return httpx.Response(200, json={})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="http://localhost"
    ) as client:
        store = _ASGIStore(client, "")
        batches = await asyncio.gather(
            *(anyio.to_thread.run_sync(store.batch_get_traces, [tid]) for tid in ("tr-1", "tr-2"))
        )
    assert batches == [[], []]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("<html>middleware details</html>", "Permission denied"),
        (
            '{"error_code":"PERMISSION_DENIED","message":"Read permission required"}',
            "PERMISSION_DENIED: Read permission required",
        ),
    ],
)
async def test_tool_dispatch_uses_parent_middleware_without_a_listener(monkeypatch, body, error):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "tracking.example.invalid")
    app = create_fastapi_app()
    app.root_path = "/edge"
    observed = []

    @app.middleware("http")
    async def route_policy(req, call_next):
        if req.url.path == "/edge/mcp":
            # Like an ASGI server on a Unix socket: no local TCP listener to dial.
            req.scope.update(client=("192.0.2.10", 1234), server=None)
        elif req.url.path == "/edge/api/2.0/mlflow/experiments/search":
            observed.append((
                req.method,
                req.scope["client"],
                req.scope["server"],
                req.headers["host"],
                req.url.scheme,
            ))
            return ASGIResponse(body, status_code=403)
        return await call_next(req)

    async with http_client(app, "https://tracking.example.invalid/edge/mcp") as client:
        result = await client.call_tool("search_experiments", {}, raise_on_error=False)
    assert result.is_error
    assert error in result.content[0].text
    assert "<html>" not in result.content[0].text
    assert observed == [("POST", ("192.0.2.10", 1234), None, "tracking.example.invalid", "https")]


@pytest.mark.asyncio
async def test_mcp_route(monkeypatch):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/tracking")
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "false")
    info_path = "/tracking/api/3.0/mlflow/server-info"
    disabled = TestClient(create_fastapi_app(), base_url="http://localhost")
    assert disabled.post("/tracking/mcp").status_code == 404
    assert disabled.get(info_path).json()["features_enabled"]["tracking_mcp"] is False
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_MCP.name, "true")
    app = create_fastapi_app()
    assert (
        TestClient(app, base_url="http://localhost")
        .get(info_path)
        .json()["features_enabled"]["tracking_mcp"]
        is True
    )
    async with http_client(app, "http://localhost/tracking/mcp") as client:
        assert {t.name for t in await client.list_tools()} == {
            t.name for t in SHARED_TOOLS if t.name != "update_experiment"
        }
    assert (
        TestClient(app, base_url="http://localhost")
        .post("/tracking/mcp", headers={"Origin": "https://other.invalid"})
        .status_code
        == 403
    )


@pytest.fixture
def basic_auth_url(tmp_path, db_uri):
    config = write_isolated_auth_config(tmp_path)
    config.write_text(
        config.read_text().replace(
            "default_permission = READ", "default_permission = NO_PERMISSIONS"
        )
    )
    with _init_server(
        backend_uri=db_uri,
        root_artifact_uri=(tmp_path / "artifacts").as_uri(),
        app="mlflow.server.auth:create_app",
        extra_env={
            "_MLFLOW_SGI_NAME": "uvicorn",
            "MLFLOW_FLASK_SERVER_SECRET_KEY": "test-key",
            "MLFLOW_AUTH_CONFIG_PATH": str(config),
            MLFLOW_SERVER_ENABLE_MCP.name: "true",
        },
    ) as url:
        yield url


def test_authentication_for_discovery_and_tool_calls(basic_auth_url):
    url = basic_auth_url
    reader = create_user(url)
    rest = f"{url}/api/2.0/mlflow/experiments"
    for origin in ("http://localhost:3000", "https://other.invalid"):
        preflight = httpx.options(
            f"{url}/mcp",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization, content-type",
            },
        )
        if origin == "http://localhost:3000":
            assert preflight.status_code == 200
            assert preflight.headers["access-control-allow-origin"] == origin
        else:
            assert "access-control-allow-origin" not in preflight.headers

    for credentials in (None, (reader[0], "wrong-password")):
        rest_response = httpx.post(f"{rest}/search", json={}, auth=credentials)
        assert rest_response.status_code == 401
        assert "You are not authenticated" in rest_response.text
        for method, params in [
            ("tools/list", {}),
            ("tools/call", {"name": "list_scorers", "arguments": {"builtin": True}}),
        ]:
            response = httpx.post(
                f"{url}/mcp",
                auth=credentials,
                headers={"Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            )
            assert response.status_code == 401
            assert response.headers["www-authenticate"].startswith("Basic")
            body = response.json()
            assert body["jsonrpc"] == "2.0"
            assert body["id"] is None
            assert body["error"]["code"] == -32603
            assert "401" in body["error"]["message"]

    for password, expected_exit_code in [(reader[1], 0), ("wrong-password", 1)]:
        listing = CliRunner().invoke(
            mcp_cli,
            ["list-tools", "--tracking-uri", url],
            env={"MLFLOW_TRACKING_USERNAME": reader[0], "MLFLOW_TRACKING_PASSWORD": password},
        )
        assert listing.exit_code == expected_exit_code
        if expected_exit_code == 0:
            assert {line.split()[0] for line in listing.output.splitlines()[1:]} == {
                tool.name for tool in SHARED_TOOLS if tool.name != "update_experiment"
            }
            assert "create_experiment  Create an experiment." in listing.output
        else:
            assert "401" in listing.output


@pytest_asyncio.fixture
async def auth_experiment(basic_auth_url):
    url = basic_auth_url
    owner = create_user(url)
    reader = create_user(url)

    def transport(user):
        return Client(StreamableHttpTransport(f"{url}/mcp", auth=mcp_basic_auth(*user)))

    async with transport(owner) as alice, transport(reader) as bob:
        created = await alice.call_tool("create_experiment", {"experiment_name": "visible"})
        yield url, created.structured_content["experiment_id"], (owner, alice), (reader, bob)


@pytest.mark.asyncio
async def test_experiment_visibility_and_run_permissions_match_rest(
    auth_experiment, db_uri, rest_client
):
    url, eid, (owner, alice), (reader, bob) = auth_experiment
    rest = f"{url}/api/2.0/mlflow/experiments"
    for user, client, status in [(owner, alice, 200), (reader, bob, 403)]:
        resp = await rest_client.get(f"{rest}/get", params={"experiment_id": eid}, auth=user)
        assert resp.status_code == status
        tool = await client.call_tool(
            "get_experiment", {"experiment_id": eid}, raise_on_error=False
        )
        assert tool.is_error == (status == 403)
        if status == 403:
            assert "permission denied" in tool.content[0].text.lower()
        else:
            assert tool.structured_content == resp.json()

    # Same search scoping, with two clients querying concurrently.
    a, b = await asyncio.gather(
        alice.call_tool("search_experiments", {}), bob.call_tool("search_experiments", {})
    )
    for user, result in [(owner, a), (reader, b)]:
        resp = await rest_client.post(
            f"{rest}/search",
            json={"view_type": "ACTIVE_ONLY", "max_results": 1000},
            auth=user,
        )
        resp.raise_for_status()
        ids = {e["experiment_id"] for e in result.structured_content.get("experiments", [])}
        assert ids == {e["experiment_id"] for e in resp.json().get("experiments", [])}
        assert (eid in ids) == (user == owner)

    # Successful creates go through REST's after-request creator grant.
    run = (await alice.call_tool("create_run", {"experiment_id": eid})).structured_content
    run_id = run["run_id"]
    desc = await alice.call_tool("describe_run", {"run_id": run_id})
    assert desc.structured_content["run"]["info"]["user_id"] == owner[0]
    grant_role_permission(url, reader[0], "experiment", eid, "READ")
    assert not (await bob.call_tool("describe_run", {"run_id": run_id})).is_error
    # A reader can see the same resources but cannot change them through either API.
    for tool_name, args, rest_path, payload in [
        (
            "rename_experiment",
            {"experiment_id": eid, "new_name": "changed"},
            "experiments/update",
            {"experiment_id": eid, "new_name": "changed"},
        ),
        ("delete_run", {"run_id": run_id}, "runs/delete", {"run_id": run_id}),
    ]:
        resp = await rest_client.post(
            f"{url}/api/2.0/mlflow/{rest_path}", json=payload, auth=reader
        )
        assert resp.status_code == 403
        denied = await bob.call_tool(tool_name, args, raise_on_error=False)
        assert denied.is_error
        assert "permission denied" in denied.content[0].text.lower()
    assert _get_store(db_uri).get_experiment(eid).name == "visible"
    assert _get_store(db_uri).get_run(run_id).info.lifecycle_stage == "active"
    grant_role_permission(url, reader[0], "run", "*", "DENY")
    resp = await rest_client.get(
        f"{url}/api/2.0/mlflow/runs/get", params={"run_id": run_id}, auth=reader
    )
    assert resp.status_code == 403
    denied = await bob.call_tool("describe_run", {"run_id": run_id}, raise_on_error=False)
    assert denied.is_error
    assert "permission denied" in denied.content[0].text.lower()
    # Even in an experiment the reader owns, both parent spellings require GetRun.
    child_eid = (
        await bob.call_tool("create_experiment", {"experiment_name": "child"})
    ).structured_content["experiment_id"]
    for parent in [{"parent_run_id": run_id}, {"tags": {"mlflow.parentRunId": run_id}}]:
        denied = await bob.call_tool(
            "create_run", {"experiment_id": child_eid, **parent}, raise_on_error=False
        )
        assert denied.is_error
        assert "permission denied" in denied.content[0].text.lower()
    assert not _get_store(db_uri).search_runs([child_eid], "", 1, 1)


@pytest.mark.asyncio
async def test_assessment_authorization_and_response_redaction_match_rest(
    auth_experiment, db_uri, rest_client
):
    url, eid, (owner, alice), (reader, bob) = auth_experiment
    grant_role_permission(url, reader[0], "experiment", eid, "READ")
    mlflow.set_tracking_uri(db_uri)
    mlflow.set_experiment(experiment_id=eid)
    with mlflow.start_span("answer") as span:
        trace_id = span.trace_id
    mlflow.flush_trace_async_logging()
    feedback = await alice.call_tool(
        "log_trace_feedback", {"trace_id": trace_id, "name": "quality", "value": 1}
    )
    grant_role_permission(url, reader[0], "assessment", "*", "DENY")
    assessment_id = feedback.structured_content["assessment_id"]
    trace_api = f"{url}/api/3.0/mlflow/traces"
    for user, client, expected in [
        (owner, alice, [assessment_id]),
        (reader, bob, []),
    ]:
        # Fetching spans dispatches a second REST operation. Its trace must stay redacted too.
        for include_spans in (False, True):
            result = await client.call_tool(
                "search_traces", {"experiment_id": eid, "include_spans": include_spans}
            )
            (row,) = result.structured_content["traces"]
            assert row["info"]["trace_id"] == trace_id
            assert [s["name"] for s in row["data"]["spans"]] == (
                ["answer"] if include_spans else []
            )
            assert [a["assessment_id"] for a in row["info"].get("assessments", [])] == expected
        response = await rest_client.post(
            f"{trace_api}/search",
            auth=user,
            json={"locations": [{"mlflow_experiment": {"experiment_id": eid}}]},
        )
        response.raise_for_status()
        (rest_trace,) = response.json()["traces"]
        assert [a["assessment_id"] for a in rest_trace.get("assessments", [])] == expected
        response = await rest_client.get(
            f"{trace_api}/get", params={"trace_id": trace_id}, auth=user
        )
        response.raise_for_status()
        rest_info = response.json()["trace"]["trace_info"]
        result = await client.call_tool("get_trace", {"trace_id": trace_id})
        mcp_info = result.structured_content["trace"]["info"]
        for info in (mcp_info, rest_info):
            assert [a["assessment_id"] for a in info.get("assessments", [])] == expected
        # The same tier is redacted in a search but denied on a direct assessment read.
        response = await rest_client.get(
            f"{trace_api}/{trace_id}/assessments/{assessment_id}", auth=user
        )
        assert response.status_code == (200 if expected else 403)
        direct = await client.call_tool(
            "get_trace_assessment",
            {"trace_id": trace_id, "assessment_id": assessment_id},
            raise_on_error=False,
        )
        if expected:
            assert not direct.is_error
            assert direct.structured_content["assessment_id"] == assessment_id
        else:
            assert direct.is_error
            assert "permission denied" in direct.content[0].text.lower()


@pytest.mark.asyncio
async def test_scorer_visibility_matches_rest(auth_experiment, rest_client):
    url, eid, (owner, alice), (reader, bob) = auth_experiment
    grant_role_permission(url, reader[0], "experiment", eid, "READ")
    await alice.call_tool(
        "register_llm_judge_scorer",
        {"experiment_id": eid, "name": "helpful", "instructions": "Assess {{ outputs }}."},
    )
    for user, client, names in [(owner, alice, ["helpful"]), (reader, bob, [])]:
        scorers = await client.call_tool("list_scorers", {"experiment_id": eid})
        assert [s["name"] for s in scorers.structured_content["scorers"]] == names
        resp = await rest_client.get(
            f"{url}/api/3.0/mlflow/scorers/list", params={"experiment_id": eid}, auth=user
        )
        resp.raise_for_status()
        assert [s["scorer_name"] for s in resp.json().get("scorers", [])] == names


@pytest.mark.asyncio
async def test_workspace_argument_overrides_client_default_for_one_call(
    tmp_path, db_uri, rest_client
):
    with _init_server(
        backend_uri=db_uri,
        root_artifact_uri=(tmp_path / "artifacts").as_uri(),
        app="mlflow.server.auth:create_app",
        extra_env={
            "_MLFLOW_SGI_NAME": "uvicorn",
            "MLFLOW_FLASK_SERVER_SECRET_KEY": "test-key",
            "MLFLOW_AUTH_CONFIG_PATH": str(write_isolated_auth_config(tmp_path)),
            "MLFLOW_ENABLE_WORKSPACES": "true",
            "MLFLOW_WORKSPACE_STORE_URI": db_uri,
            MLFLOW_SERVER_ENABLE_MCP.name: "true",
        },
    ) as url:
        admin = httpx.BasicAuth(ADMIN_USERNAME, ADMIN_PASSWORD)
        response = await rest_client.post(
            f"{url}/api/3.0/mlflow/workspaces", json={"name": "team"}, auth=admin
        )
        response.raise_for_status()
        clients = [
            Client(
                StreamableHttpTransport(
                    f"{url}/mcp",
                    auth=mcp_basic_auth(ADMIN_USERNAME, ADMIN_PASSWORD),
                    headers={"X-MLFLOW-WORKSPACE": ws} if ws else {},
                )
            )
            for ws in [None, "team"]
        ]
        async with clients[0] as default, clients[1] as team:
            assert not (await team.call_tool("list_scorers", {"builtin": True})).is_error
            assert (
                await team.call_tool(
                    "list_scorers",
                    {"builtin": True, "workspace": "no-such-workspace"},
                    raise_on_error=False,
                )
            ).is_error
            results = await asyncio.gather(
                *(
                    c.call_tool("create_run", {"experiment_name": "same-name"})
                    for c in (default, team)
                )
            )
            for client, own, other in [
                (default, results[0], results[1]),
                (team, results[1], results[0]),
            ]:
                assert (
                    await client.call_tool(
                        "describe_run", {"run_id": own.structured_content["run_id"]}
                    )
                ).structured_content["run"]["info"]["experiment_id"] == own.structured_content[
                    "experiment_id"
                ]
                assert (
                    await client.call_tool(
                        "describe_run",
                        {"run_id": other.structured_content["run_id"]},
                        raise_on_error=False,
                    )
                ).is_error

            default_id, team_id = [result.structured_content["experiment_id"] for result in results]
            args = {"experiment_name": "same-name"}
            async with stdio_client(
                url,
                env={
                    "MLFLOW_ENABLE_WORKSPACES": "false",
                    "MLFLOW_WORKSPACE": "team",
                    "MLFLOW_TRACKING_USERNAME": ADMIN_USERNAME,
                    "MLFLOW_TRACKING_PASSWORD": ADMIN_PASSWORD,
                },
            ) as stdio:
                shared_names = {
                    tool.name for tool in SHARED_TOOLS if tool.name != "update_experiment"
                }
                for client in (team, stdio):
                    schemas = {t.name: t.inputSchema for t in await client.list_tools()}
                    assert {
                        name
                        for name, schema in schemas.items()
                        if "workspace" in schema["properties"]
                    } == shared_names
                    assert all(
                        "workspace" not in schemas[name].get("required", [])
                        for name in shared_names
                    )
                for client in (team, stdio):
                    # The multi-operation write must do its reads AND writes in the override.
                    override, inherited = await asyncio.gather(
                        client.call_tool("create_run", {**args, "workspace": "default"}),
                        client.call_tool("create_run", args),
                    )
                    assert override.structured_content["experiment_id"] == default_id
                    assert inherited.structured_content["experiment_id"] == team_id
                    for invalid in ("", "no-such-workspace"):
                        assert (
                            await client.call_tool(
                                "create_run", {**args, "workspace": invalid}, raise_on_error=False
                            )
                        ).is_error
                    assert (await client.call_tool("get_experiment", args)).structured_content[
                        "experiment"
                    ]["experiment_id"] == team_id

            user, password = create_user(url)
            grant_role_permission(url, user, "workspace", "*", "USE", workspace="team")
            async with Client(
                StreamableHttpTransport(
                    f"{url}/mcp",
                    auth=mcp_basic_auth(user, password),
                    headers={"X-MLFLOW-WORKSPACE": "team"},
                )
            ) as restricted:
                exp = {"experiment_name": "only-in-team"}
                for workspace, status in [("default", 403), ("team", 200)]:
                    resp = await rest_client.post(
                        f"{url}/api/2.0/mlflow/experiments/create",
                        auth=(user, password),
                        headers={"X-MLFLOW-WORKSPACE": workspace},
                        json={"name": "rest-only-in-team"},
                    )
                    assert resp.status_code == status
                denied = await restricted.call_tool(
                    "create_experiment", {**exp, "workspace": "default"}, raise_on_error=False
                )
                assert denied.is_error
                assert "permission denied" in denied.content[0].text.lower()
                created = await restricted.call_tool("create_experiment", exp)
                async with stdio_client(
                    url,
                    env={
                        "MLFLOW_WORKSPACE": "default",
                        "MLFLOW_TRACKING_USERNAME": user,
                        "MLFLOW_TRACKING_PASSWORD": password,
                    },
                ) as stdio:
                    for client in (restricted, stdio):
                        # HTTP inherits team, stdio inherits default. An explicit workspace
                        # overrides either default for just this catalog lookup.
                        for workspace, allowed in [
                            (None, client is restricted),
                            ("team", True),
                            ("default", False),
                            ("missing", False),
                        ]:
                            args = {"builtin": True}
                            if workspace:
                                args["workspace"] = workspace
                            result = await client.call_tool(
                                "list_scorers", args, raise_on_error=False
                            )
                            assert result.is_error == (not allowed)
                            if not allowed:
                                assert "Workspace not accessible" in result.content[0].text
                assert (await team.call_tool("get_experiment", exp)).structured_content[
                    "experiment"
                ]["experiment_id"] == created.structured_content["experiment_id"]
                assert (
                    await default.call_tool("get_experiment", exp, raise_on_error=False)
                ).is_error
