"""HTTP MCP server that calls the tracking server's REST API as the caller."""

import asyncio
import functools
import json
import re
from typing import TYPE_CHECKING

import anyio
import httpx
from fastapi import FastAPI
from werkzeug.http import is_hop_by_hop_header

from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_HTTP_REQUEST_TIMEOUT,
    MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS,
    MLFLOW_SERVER_MCP_READ_ONLY,
)
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import ServerToolContext
from mlflow.protos import databricks_pb2
from mlflow.protos import service_pb2 as api
from mlflow.protos.databricks_pb2 import DEADLINE_EXCEEDED
from mlflow.server.handlers import _add_static_prefix, is_trace_archival_enabled
from mlflow.server.workspace_helpers import resolve_request_workspace
from mlflow.store.tracking.rest_store import RestStore
from mlflow.store.workspace.abstract_store import WorkspaceNameValidator
from mlflow.store.workspace.rest_store import WORKSPACES_ENDPOINT
from mlflow.tracking.request_auth.assistant_delegation_request_auth_provider import (
    ASSISTANT_DELEGATION_HEADER,
)
from mlflow.utils.proto_json_utils import parse_dict
from mlflow.utils.rest_utils import verify_rest_response
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME

if TYPE_CHECKING:
    from mlflow.mcp.tools import ToolCapability

_ALLOWED_OPERATIONS = (
    api.CreateExperiment,
    api.GetExperiment,
    api.GetExperimentByName,
    api.SearchExperiments,
    api.UpdateExperiment,
    api.DeleteExperiment,
    api.RestoreExperiment,
    api.SetExperimentTag,
    api.DeleteExperimentTag,
    api.CreateRun,
    api.GetRun,
    api.SearchRuns,
    api.UpdateRun,
    api.DeleteRun,
    api.RestoreRun,
    api.LinkTracesToRun,
    api.DeleteTraces,
    api.SetTraceTag,
    api.DeleteTraceTag,
    api.GetTraceInfo,
    api.SearchTraces,
    api.GetTraceInfoV3,
    api.SearchTracesV3,
    api.GetTrace,
    api.BatchGetTraces,
    api.BatchGetTraceInfos,
    api.GetAssessmentRequest,
    api.CreateAssessment,
    api.UpdateAssessment,
    api.DeleteAssessment,
    api.ListScorers,
    api.RegisterScorer,
)
_REST_ROUTES = {
    op: method.GetOptions().Extensions[databricks_pb2.rpc].endpoints[0]
    for method in api.MlflowService.DESCRIPTOR.methods
    if (op := api.MlflowService().GetRequestClass(method)) in _ALLOWED_OPERATIONS
}
_RESERVED_HEADERS = {
    "host",
    "content-length",
    "content-type",
    "cookie",
    "origin",
    "x-mlflow-internal-gateway-token",
    ASSISTANT_DELEGATION_HEADER.lower(),
}


def _path_id(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value in {".", ".."}
        or re.search(r"[/\\%?#\x00-\x1f\x7f]", value)
    ):
        raise MlflowException.invalid_parameter_value("Invalid ID in tracking operation path.")
    return value


def _tracking_route(operation, fields):
    if operation not in _REST_ROUTES:
        raise MlflowException(f"Unsupported MCP tracking operation: {operation.__name__}")
    endpoint = _REST_ROUTES[operation]
    if operation is api.UpdateAssessment:
        # The REST template names the IDs directly, but the SDK nests them in the assessment.
        fields = fields.get("assessment")

    def path_segment(match):
        value = fields
        for key in match[1].split("."):
            value = value.get(key) if isinstance(value, dict) else None
        value = _path_id(value)
        # These fixed GET routes take precedence over /traces/{trace_id}.
        if operation is api.GetTraceInfoV3 and value in {"get", "batchGet"}:
            raise MlflowException.invalid_parameter_value("Invalid ID in tracking operation path.")
        return value

    path = re.sub(r"\{([^{}]+)\}", path_segment, endpoint.path)
    return endpoint.method, f"/api/{endpoint.since.major}.0{path}"


def _forwarded_header_names() -> set[str]:
    names = {"authorization", WORKSPACE_HEADER_NAME.lower()}
    for item in MLFLOW_SERVER_MCP_EXTRA_FORWARDED_HEADERS.get().split(","):
        if not (name := item.strip().lower()):
            continue
        if (
            not re.fullmatch(r"[a-z0-9][a-z0-9-]*", name)
            or is_hop_by_hop_header(name)
            or name in _RESERVED_HEADERS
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
        route = _tracking_route(api.SetTraceTag, {"request_id": trace_id})
        self._request(*route, {"key": key, "value": value})

    def delete_trace_tag(self, trace_id, key):
        route = _tracking_route(api.DeleteTraceTag, {"request_id": trace_id})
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


def _enabled_capabilities() -> frozenset["ToolCapability"]:
    return frozenset({"trace_archival"}) if is_trace_archival_enabled() else frozenset()


def create_server_mcp_app(path: str, parent_app: FastAPI):
    from fastmcp import FastMCP
    from fastmcp.server.dependencies import get_http_request

    from mlflow.mcp.capability_gate import CapabilityGate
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

    read_only = MLFLOW_SERVER_MCP_READ_ONLY.get()
    gate = CapabilityGate(
        [tool for tool in SHARED_TOOLS if not read_only or tool.read_only],
        enabled_capabilities=_enabled_capabilities,
        workspaces_enabled=MLFLOW_ENABLE_WORKSPACES.get(),
        call_tool=call_tool,
    )
    server = FastMCP(name="MLflow Tracking", tools=gate.registered_tools)
    server.add_middleware(gate)
    return server.http_app(path=path, transport="streamable-http", stateless_http=True)
