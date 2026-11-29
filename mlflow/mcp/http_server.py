"""HTTP MCP server that calls the tracking server's REST API as the caller."""

import asyncio
import functools
import json
import re

import anyio
import httpx
from fastapi import FastAPI
from werkzeug.http import is_hop_by_hop_header

from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_HTTP_REQUEST_TIMEOUT,
    MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS,
)
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import ServerToolContext
from mlflow.protos import service_pb2 as api
from mlflow.protos.databricks_pb2 import DEADLINE_EXCEEDED
from mlflow.server.handlers import _add_static_prefix, is_trace_archival_enabled
from mlflow.server.workspace_helpers import resolve_request_workspace
from mlflow.store.tracking.rest_store import RestStore
from mlflow.store.workspace.abstract_store import WorkspaceNameValidator
from mlflow.store.workspace.rest_store import WORKSPACES_ENDPOINT
from mlflow.utils.proto_json_utils import parse_dict
from mlflow.utils.rest_utils import verify_rest_response
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

_V2 = "/api/2.0/mlflow"
_V3 = "/api/3.0/mlflow"
_ASSESSMENTS = f"{_V3}/traces/{{trace_id}}/assessments"
_REST_ROUTES = {
    api.CreateExperiment: ("POST", f"{_V2}/experiments/create"),
    api.GetExperiment: ("GET", f"{_V2}/experiments/get"),
    api.GetExperimentByName: ("GET", f"{_V2}/experiments/get-by-name"),
    api.SearchExperiments: ("POST", f"{_V2}/experiments/search"),
    api.UpdateExperiment: ("POST", f"{_V2}/experiments/update"),
    api.DeleteExperiment: ("POST", f"{_V2}/experiments/delete"),
    api.RestoreExperiment: ("POST", f"{_V2}/experiments/restore"),
    api.SetExperimentTag: ("POST", f"{_V2}/experiments/set-experiment-tag"),
    api.DeleteExperimentTag: ("POST", f"{_V2}/experiments/delete-experiment-tag"),
    api.CreateRun: ("POST", f"{_V2}/runs/create"),
    api.GetRun: ("GET", f"{_V2}/runs/get"),
    api.SearchRuns: ("POST", f"{_V2}/runs/search"),
    api.UpdateRun: ("POST", f"{_V2}/runs/update"),
    api.DeleteRun: ("POST", f"{_V2}/runs/delete"),
    api.RestoreRun: ("POST", f"{_V2}/runs/restore"),
    api.LinkTracesToRun: ("POST", f"{_V2}/traces/link-to-run"),
    api.DeleteTraces: ("POST", f"{_V2}/traces/delete-traces"),
    api.SetTraceTag: ("PATCH", f"{_V2}/traces/{{trace_id}}/tags"),
    api.DeleteTraceTag: ("DELETE", f"{_V2}/traces/{{trace_id}}/tags"),
    api.GetTraceInfo: ("GET", f"{_V2}/traces/{{trace_id}}/info"),
    api.SearchTraces: ("GET", f"{_V2}/traces"),
    api.GetTraceInfoV3: ("GET", f"{_V3}/traces/{{trace_id}}"),
    api.SearchTracesV3: ("POST", f"{_V3}/traces/search"),
    api.GetTrace: ("GET", f"{_V3}/traces/get"),
    api.BatchGetTraces: ("GET", f"{_V3}/traces/batchGet"),
    api.BatchGetTraceInfos: ("POST", f"{_V3}/traces/batchGetInfos"),
    api.GetAssessmentRequest: ("GET", _ASSESSMENTS + "/{assessment_id}"),
    api.CreateAssessment: ("POST", _ASSESSMENTS),
    api.UpdateAssessment: ("PATCH", _ASSESSMENTS + "/{assessment_id}"),
    api.DeleteAssessment: ("DELETE", _ASSESSMENTS + "/{assessment_id}"),
    api.ListScorers: ("GET", f"{_V3}/scorers/list"),
    api.RegisterScorer: ("POST", f"{_V3}/scorers/register"),
}


def _path_id(value: str) -> str:
    if not value or value in {".", ".."} or re.search(r"[/\\%?#\x00-\x1f\x7f]", value):
        raise MlflowException.invalid_parameter_value("Invalid ID in tracking operation path.")
    return value


def _tracking_route(operation, fields):
    if operation not in _REST_ROUTES:
        raise MlflowException(f"Unsupported MCP tracking operation: {operation.__name__}")
    method, path = _REST_ROUTES[operation]
    if "{trace_id}" not in path:
        return method, path
    if operation in (api.CreateAssessment, api.UpdateAssessment):
        fields = fields["assessment"]
    trace_id_key = "request_id" if operation is api.GetTraceInfo else "trace_id"
    trace_id = _path_id(fields.get(trace_id_key, ""))
    # These fixed GET routes take precedence over /traces/{trace_id}.
    if operation is api.GetTraceInfoV3 and trace_id in {"get", "batchGet"}:
        raise MlflowException.invalid_parameter_value("Invalid ID in tracking operation path.")
    if "{assessment_id}" in path:
        return method, path.format(
            trace_id=trace_id, assessment_id=_path_id(fields.get("assessment_id", ""))
        )
    return method, path.format(trace_id=trace_id)


def _forwarded_header_names() -> set[str]:
    names = {"authorization", WORKSPACE_HEADER_NAME.lower()}
    for item in MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS.get().split(","):
        if not (name := item.strip().lower()):
            continue
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
            or is_hop_by_hop_header(name)
            or name in {"host", "content-length", "content-type"}
        ):
            raise MlflowException.invalid_parameter_value(
                f"Invalid or reserved header {name!r} in "
                f"{MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS.name}."
            )
        names.add(name)
    return names


def _caller_headers(request, allowed: set[str], workspace: str | None) -> dict[str, str]:
    connection = ",".join(request.headers.getlist("connection")).lower()
    hop_headers = {token.strip() for token in connection.split(",")}
    headers = {}
    for name, value in request.headers.items():
        if name not in allowed:
            continue
        if name in headers or name in hop_headers:
            raise MlflowException.invalid_parameter_value(f"Ambiguous MCP request header: {name}")
        headers[name] = value
    if workspace is not None:
        WorkspaceNameValidator.validate(workspace)
        headers[WORKSPACE_HEADER_NAME.lower()] = workspace
    return headers


class _ASGIStore(RestStore):
    """Run an MCP tool's tracking operations through the server's normal REST middleware.

    Args:
        asgi_client: HTTPX client created for this tool call with the caller's forwarded
            headers. Its ASGI transport sends requests directly to the parent FastAPI app
            without opening a socket.
        root_path: ASGI deployment prefix from the incoming MCP request.
    """

    def __init__(self, asgi_client: httpx.AsyncClient, root_path: str):
        super().__init__(get_host_creds=self._no_host_creds)
        self._asgi_client = asgi_client
        self.root_path = root_path
        self._loop = asyncio.get_running_loop()

    @staticmethod
    def _no_host_creds():
        raise MlflowException("MCP operations must use the caller's HTTP client.")

    def _call_endpoint(
        self, api, json_body=None, endpoint=None, retry_timeout_seconds=None, response_proto=None
    ):
        # RestStore supplies the wire payload; only our explicit routes choose the destination.
        body = json.loads(json_body) if json_body else {}
        data = self._request(*_tracking_route(api, body), body)
        proto = response_proto or api.Response()
        if data is not None:
            parse_dict(data, proto)
        return proto

    # RestStore puts the trace ID only in the SDK-generated URL for these two operations.
    def set_trace_tag(self, trace_id, key, value):
        route = _tracking_route(api.SetTraceTag, {"trace_id": trace_id})
        self._request(*route, {"key": key, "value": value})

    def delete_trace_tag(self, trace_id, key):
        route = _tracking_route(api.DeleteTraceTag, {"trace_id": trace_id})
        self._request(*route, {"key": key})

    def validate_workspace(self):
        # The catalog has no tracking operation to authorize its workspace. Use the same
        # GetWorkspace route as REST, with the caller's headers (never server credentials).
        name = self._asgi_client.headers.get(WORKSPACE_HEADER_NAME)
        if not MLFLOW_ENABLE_WORKSPACES.get():
            resolve_request_workspace("/mcp", name)
            return
        if not name:
            workspace = resolve_request_workspace("/mcp", name)
            if workspace is None:
                raise MlflowException.invalid_parameter_value("Specify a workspace for this call.")
            name = workspace.name
        WorkspaceNameValidator.validate(name)
        self._request("GET", f"{WORKSPACES_ENDPOINT}/{name}", None)

    async def _send(self, request):
        # The in-process ASGI transport has no socket timeout.
        timeout = MLFLOW_HTTP_REQUEST_TIMEOUT.get()
        try:
            with anyio.fail_after(timeout) as scope:
                return await self._asgi_client.send(request)
        except TimeoutError:
            if not scope.cancel_called:
                raise
            raise MlflowException(
                f"Tracking request timed out after {timeout} seconds "
                f"({MLFLOW_HTTP_REQUEST_TIMEOUT.name}).",
                DEADLINE_EXCEEDED,
            ) from None

    def _request(self, method, path, data):
        url = self._asgi_client.base_url.copy_with(path=self.root_path + _add_static_prefix(path))
        request = httpx.Request(
            method,
            url,
            headers=self._asgi_client.headers,
            **({"params": data} if method == "GET" else {"json": data}),
        )
        # Both the synchronous tool and its trace-fetch workers re-enter the serving loop.
        response = asyncio.run_coroutine_threadsafe(self._send(request), self._loop).result()
        if response.status_code >= 300:
            verify_rest_response(
                response,
                path,
                fallback_message={401: "Authentication required", 403: "Permission denied"}.get(
                    response.status_code,
                    f"Tracking operation failed (HTTP {response.status_code}).",
                ),
            )
        return response.json() if response.status_code != 204 else None


def create_server_mcp_app(path: str, parent_app: FastAPI):
    from fastmcp import FastMCP
    from fastmcp.server.dependencies import get_http_request

    from mlflow.mcp.server import shared_function_tools
    from mlflow.mcp.tools import SHARED_TOOLS

    header_names = _forwarded_header_names()

    # Sync tools wait for REST handlers that use AnyIO's default thread limiter. If tools
    # held all its slots, those handlers couldn't run. Limit tools separately to avoid deadlock.
    @functools.cache
    def limiter():
        return anyio.CapacityLimiter(8)

    async def call_tool(fn, workspace, arguments):
        req = get_http_request()
        headers = _caller_headers(req, header_names, workspace)
        root_path = req.scope.get("root_path", "").rstrip("/")

        async def dispatch(scope, receive, send):
            # HTTPX uses a localhost client address because this request has no socket.
            # Give middleware the client and server addresses from the incoming MCP request.
            # The REST request keeps its own headers and body and is authenticated separately.
            scope.update(client=req.scope.get("client"), server=req.scope.get("server"))
            await parent_app(scope, receive, send)

        transport = httpx.ASGITransport(
            app=dispatch, root_path=root_path, raise_app_exceptions=False
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url=str(req.base_url),
            headers=headers,
            trust_env=False,
            follow_redirects=False,
        ) as asgi_client:
            store = _ASGIStore(asgi_client, root_path)
            ctx = ServerToolContext(
                store,
                getattr(req.state, "username", None),
                validate_workspace=store.validate_workspace,
            )
            return await anyio.to_thread.run_sync(
                functools.partial(fn, ctx, **arguments), limiter=limiter()
            )

    workspaces_enabled = MLFLOW_ENABLE_WORKSPACES.get()
    server = FastMCP(
        name="MLflow Tracking",
        tools=shared_function_tools(
            SHARED_TOOLS,
            workspaces_enabled=workspaces_enabled,
            trace_archival_enabled=is_trace_archival_enabled(),
            call_tool=call_tool,
        ),
    )
    return server.http_app(path=path, transport="streamable-http", stateless_http=True)
