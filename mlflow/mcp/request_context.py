import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass

from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import FEATURE_DISABLED, PERMISSION_DENIED
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.store.tracking.rest_store import RestStore
from mlflow.store.workspace.rest_store import RestWorkspaceStore
from mlflow.tracing.client import TracingClient
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.tracking._tracking_service.utils import _get_store, _resolve_tracking_uri
from mlflow.tracking.client import MlflowClient
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.server_info import (
    SERVER_INFO_TRACE_ARCHIVAL_ENABLED,
    ServerInfoRequestError,
    fetch_server_info,
)
from mlflow.utils.uri import is_databricks_uri, is_http_uri
from mlflow.utils.workspace_context import ServerWorkspaceContext, get_request_workspace
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_logger = logging.getLogger(__name__)


class _ServerTracingClient(TracingClient):
    """Route trace operations through the HTTP caller's authorized tracking store.

    The server must not read or update its own in-memory active traces on behalf of a caller,
    or download spans using the server process's client credentials.
    """

    def __init__(self, store):
        self._store = store
        # The store is injected; do not infer client-side Databricks routing from the environment.
        self.tracking_uri = None

    @property
    def store(self):
        return self._store

    def _get_trace_retry_timeout_seconds(self) -> float:
        # The retry waits for spans this process exports asynchronously. The server exports
        # nothing for the caller, and sleeping would hold one of the shared tool threads.
        return 0

    def _search_traces_max_workers(self) -> int:
        # A single HTTP tool must not fan out concurrent REST requests for span batches.
        return 1

    def get_trace_info(self, trace_id):
        # Injecting the store alone isn't enough: TracingClient checks active traces in
        # process memory before consulting the store. HTTP callers must go through REST.
        return self.store.get_trace_info(trace_id)

    def set_trace_tag(self, trace_id, key, value):
        self.store.set_trace_tag(trace_id, key, value)

    def delete_trace_tag(self, trace_id, key):
        self.store.delete_trace_tag(trace_id, key)

    def log_assessment(self, trace_id, assessment):
        assessment.trace_id = trace_id
        return self.store.create_assessment(assessment)

    def _download_trace_data(self, trace_info):
        raise MlflowException(
            "HTTP MCP does not support reading legacy artifact-backed spans. "
            "Use search_traces with include_spans=false for trace metadata, "
            "or use stdio MCP to read the spans.",
            FEATURE_DISABLED,
        )


@dataclass(frozen=True)
class ServerToolContext:
    store: AbstractStore
    username: str | None
    validate_workspace: Callable[[], None]

    @property
    def tracking(self) -> TrackingServiceClient:
        return TrackingServiceClient(tracking_uri=None, store=self.store)

    @property
    def tracing(self) -> TracingClient:
        return _ServerTracingClient(self.store)


class StdioToolContext:
    def validate_workspace(self) -> None:
        uri = _resolve_tracking_uri()
        if is_http_uri(uri) and not is_databricks_uri(uri):
            store = self.tracking.store
            workspace = get_request_workspace()
            if store.supports_workspaces:
                # Check against the tracking server, even if a separate local workspace
                # provider is configured. The catalog itself doesn't issue a REST request.
                RestWorkspaceStore(store.get_host_creds).get_workspace(
                    workspace or DEFAULT_WORKSPACE_NAME
                )
            elif workspace:
                raise MlflowException(
                    "Workspaces are not enabled on this tracking store.", FEATURE_DISABLED
                )

    @property
    def tracking(self) -> TrackingServiceClient:
        return TrackingServiceClient(_resolve_tracking_uri())

    @property
    def tracing(self) -> TracingClient:
        return TracingClient()


ToolContext = StdioToolContext | ServerToolContext


def validate_catalog_workspace(ctx: ToolContext) -> None:
    try:
        ctx.validate_workspace()
    except MlflowException as exc:
        if exc.get_http_status_code() not in (403, 404):
            raise
        # A local catalog must not distinguish missing workspaces from hidden ones.
        raise MlflowException("Workspace not accessible.", PERMISSION_DENIED) from None


def stdio_supports_workspaces() -> bool:
    uri = _resolve_tracking_uri()
    if is_databricks_uri(uri) or (not is_http_uri(uri) and not MLFLOW_ENABLE_WORKSPACES.get()):
        return False
    try:
        # REST stores use the tracking server's advertised capability, not the client's env.
        return _get_store(uri).supports_workspaces is True
    except MlflowException as exc:
        _logger.warning(
            "Could not determine workspace support (%s); omitting the MCP workspace argument.",
            exc.error_code,
        )
        return False


def stdio_trace_archival_enabled() -> bool:
    # Archival is a server-owned job. A direct store can persist its tags but has no server
    # to advertise that anything will process them.
    uri = _resolve_tracking_uri()
    if not is_http_uri(uri) or is_databricks_uri(uri):
        return False
    try:
        response = fetch_server_info(get_default_host_creds(uri))
    except (MlflowException, ServerInfoRequestError):
        _logger.warning("Could not determine whether the tracking server enables trace archival.")
        return False
    return (
        response.status_code == 200
        and (response.data or {}).get(SERVER_INFO_TRACE_ARCHIVAL_ENABLED) is True
    )


@contextmanager
def stdio_tool_context(workspace: str | None) -> Generator[StdioToolContext, None, None]:
    ctx = StdioToolContext()
    if workspace is None:
        yield ctx
        return
    with ServerWorkspaceContext(workspace):
        store = ctx.tracking.store
        if not store.supports_workspaces:
            raise MlflowException(
                "Workspaces are not enabled on this tracking store.", FEATURE_DISABLED
            )
        # REST resolves the workspace and checks permissions on each operation.
        if not isinstance(store, RestStore):
            MlflowClient().get_workspace(workspace)
        yield ctx
