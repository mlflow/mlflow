"""
FastAPI application wrapper for MLflow server.

This module provides a FastAPI application that wraps the existing Flask application
using WSGIMiddleware to maintain 100% API compatibility while enabling future migration
to FastAPI endpoints.
"""

import inspect
import json
import logging
import os
import shutil
import time
import typing
from contextlib import asynccontextmanager, nullcontext

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from flask import Flask
from starlette.exceptions import HTTPException
from starlette.middleware.wsgi import WSGIResponder, build_environ
from starlette.types import Receive, Scope, Send

from mlflow.assistant.providers.base import assistant_sandbox_enabled
from mlflow.environment_variables import MLFLOW_ENABLE_REMOTE_ASSISTANT, MLFLOW_SERVER_ENABLE_MCP
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import MLFLOW_GATEWAY_DURATION_HEADER, MLFLOW_GATEWAY_OVERHEAD_HEADER
from mlflow.gateway.providers.utils import provider_call_duration_ms
from mlflow.protos.databricks_pb2 import BAD_REQUEST, ErrorCode
from mlflow.server import app as flask_app
from mlflow.server.agent_plugin_api import (
    agent_plugin_router,
    get_agent_plugin_api_route_prefixes,
    is_agent_plugin_api_path,
)
from mlflow.server.artifact_router import artifact_router
from mlflow.server.artifact_transfer import reject_proxied_artifact_upload
from mlflow.server.asgi_utils import get_routed_asgi_path
from mlflow.server.assistant.api import assistant_router
from mlflow.server.assistant.identity import auth_plugin_active
from mlflow.server.fastapi_security import init_fastapi_security
from mlflow.server.gateway_api import gateway_router
from mlflow.server.handlers import STATIC_PREFIX_ENV_VAR, _add_static_prefix
from mlflow.server.job_api import job_api_router
from mlflow.server.jobs.executor_registry import warm_executor_registry_in_background
from mlflow.server.mcp_server_api import (
    _request_validation_error_response,
    get_mcp_server_api_route_prefixes,
    is_mcp_server_api_path,
    mcp_server_router,
    scoped_mcp_search_limit_error,
)
from mlflow.server.mlflow_response import mlflow_exception_response
from mlflow.server.otel_api import (
    is_missing_experiment_id_header_error,
    log_missing_experiment_id_header,
    otel_router,
)
from mlflow.server.server_info_api import server_info_router
from mlflow.server.skill_registry_api import (
    get_skill_registry_api_route_prefixes,
    is_skill_registry_api_path,
    skill_registry_router,
)
from mlflow.server.workspace_helpers import (
    WORKSPACE_HEADER_NAME,
    resolve_workspace_for_request_if_enabled,
)
from mlflow.utils.fastapi_utils import fastapi_telemetry_kwargs
from mlflow.utils.workspace_context import (
    clear_server_request_workspace,
    set_server_request_workspace,
)
from mlflow.version import VERSION

_logger = logging.getLogger(__name__)


class _EfficientWSGIResponder(WSGIResponder):
    """WSGIResponder with O(n) body buffering instead of O(n^2) concatenation.

    Starlette's WSGIMiddleware is deprecated and upstream has declined to fix the
    quadratic body buffering (see https://github.com/Kludex/starlette/pull/2450,
    closed in favor of deprecating the module entirely).

    Ref: https://github.com/Kludex/starlette/blob/0e88e92b592bfa11fd92e331869a8d49ba34b541/starlette/middleware/wsgi.py#L98-L117
    """

    async def __call__(self, receive: Receive, send: Send) -> None:
        # >>> Changed from original: use list + join instead of body += chunk
        chunks: list[bytes] = []
        more_body = True
        while more_body:
            message = await receive()
            if chunk := message.get("body", b""):
                chunks.append(chunk)
            more_body = message.get("more_body", False)
        body = b"".join(chunks)
        del chunks  # Free chunk list before build_environ copies body into BytesIO
        # <<< End of change
        environ = build_environ(self.scope, body)

        async with anyio.create_task_group() as task_group:
            task_group.start_soon(self.sender, send)
            async with self.stream_send:
                await anyio.to_thread.run_sync(self.wsgi, environ, self.start_response)
        if self.exc_info is not None:
            raise self.exc_info[0].with_traceback(self.exc_info[1], self.exc_info[2])


class _EfficientWSGIMiddleware:
    """Drop-in replacement for starlette's WSGIMiddleware that avoids O(n^2) body buffering."""

    def __init__(self, app: typing.Callable[..., typing.Any]) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            # WSGI cannot serve WebSocket (or other non-HTTP) connections. The Flask
            # app is mounted at the catch-all "/", so any WebSocket handshake that
            # isn't matched by a native FastAPI route reaches here. Reject it cleanly
            # instead of crashing. Sending websocket.close before accept is a valid
            # ASGI rejection (server maps it to HTTP 403); other non-HTTP scopes
            # (e.g. lifespan) are simply ignored.
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1000})
            return
        responder = _EfficientWSGIResponder(self.app, scope)
        await responder(receive, send)


def add_fastapi_artifact_transfer_middleware(fastapi_app: FastAPI) -> None:
    upload_path = _add_static_prefix("/ajax-api/2.0/mlflow/upload-artifact")

    @fastapi_app.middleware("http")
    async def artifact_transfer_middleware(request: Request, call_next):
        path = get_routed_asgi_path(request)
        root_path = request.scope.get("root_path", "").rstrip("/")
        if root_path and path.startswith(f"{root_path}/"):
            path = path[len(root_path) :]
        if request.method == "POST" and path.rstrip("/") == upload_path:
            try:
                reject_proxied_artifact_upload()
            except MlflowException as e:
                return JSONResponse(
                    status_code=e.get_http_status_code(),
                    content=json.loads(e.serialize_as_json()),
                )
        return await call_next(request)


def add_fastapi_workspace_middleware(fastapi_app: FastAPI) -> None:
    if getattr(fastapi_app.state, "workspace_middleware_added", False):
        return

    @fastapi_app.middleware("http")
    async def workspace_context_middleware(request: Request, call_next):
        try:
            workspace = resolve_workspace_for_request_if_enabled(
                get_routed_asgi_path(request),
                request.headers.get(WORKSPACE_HEADER_NAME),
            )
        except MlflowException as e:
            return JSONResponse(
                status_code=e.get_http_status_code(),
                content=json.loads(e.serialize_as_json()),
            )

        set_server_request_workspace(workspace.name if workspace else None)
        try:
            response = await call_next(request)
        finally:
            clear_server_request_workspace()
        return response

    fastapi_app.state.workspace_middleware_added = True


def add_gateway_timing_middleware(fastapi_app: FastAPI) -> None:
    if getattr(fastapi_app.state, "gateway_timing_middleware_added", False):
        return

    gateway_path_prefix = _add_static_prefix("/gateway/")

    @fastapi_app.middleware("http")
    async def gateway_timing_middleware(request: Request, call_next):
        if not get_routed_asgi_path(request).startswith(gateway_path_prefix):
            return await call_next(request)

        # Reset the ContextVar so the handler task starts at 0. The handler task
        # inherits a copy of this context (Starlette's call_next uses copy_context),
        # so the reset is visible to send_request inside the handler.
        provider_call_duration_ms.set(0.0)
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = int((time.perf_counter() - start) * 1000)
        # Read provider duration relayed via request.state by _record_gateway_invocation.
        # We can't read the ContextVar directly here because the handler runs in a
        # separate task and ContextVar mutations don't propagate back.
        provider_duration_ms = int(getattr(request.state, "gateway_provider_duration_ms", 0))

        # For non-streaming responses, duration_ms covers the full round-trip.
        # For streaming responses, duration_ms covers only gateway setup time
        # (until the StreamingResponse object is returned, before the stream body
        # is iterated), so it reflects time-to-first-stream rather than total
        # streaming duration.
        response.headers[MLFLOW_GATEWAY_DURATION_HEADER] = str(duration_ms)
        if provider_duration_ms > 0:
            response.headers[MLFLOW_GATEWAY_OVERHEAD_HEADER] = str(
                max(0, duration_ms - provider_duration_ms)
            )
        return response

    fastapi_app.state.gateway_timing_middleware_added = True


def add_registry_exception_handlers(fastapi_app: FastAPI) -> None:
    if getattr(fastapi_app.state, "registry_exception_handlers_added", False):
        return

    original_mlflow_exception_handler = fastapi_app.exception_handlers.get(MlflowException)
    original_http_exception_handler = fastapi_app.exception_handlers.get(HTTPException)

    # These handlers are registered on the shared FastAPI app, so keep them
    # scoped to MCP and Skill Registry routes to avoid changing response
    # behavior for other APIs.
    @fastapi_app.exception_handler(MlflowException)
    async def registry_mlflow_exception_handler(request: Request, exc: MlflowException):
        path = get_routed_asgi_path(request)
        if is_mcp_server_api_path(path):
            exc = scoped_mcp_search_limit_error(request, exc)
            return mlflow_exception_response(exc, handler_name="mcp_mlflow_exception_handler")
        if is_skill_registry_api_path(path) or is_agent_plugin_api_path(path):
            return mlflow_exception_response(exc, handler_name="skills_mlflow_exception_handler")
        if original_mlflow_exception_handler is not None:
            response = original_mlflow_exception_handler(request, exc)
            if inspect.isawaitable(response):
                return await response
            return response
        return mlflow_exception_response(exc, handler_name="mcp_mlflow_exception_handler")

    @fastapi_app.exception_handler(RequestValidationError)
    async def registry_request_validation_error_handler(
        request: Request, exc: RequestValidationError
    ):
        path = get_routed_asgi_path(request)
        if (
            is_mcp_server_api_path(path)
            or is_skill_registry_api_path(path)
            or is_agent_plugin_api_path(path)
        ):
            return _request_validation_error_response(exc)
        if is_missing_experiment_id_header_error(path, exc.errors()):
            log_missing_experiment_id_header()
        return JSONResponse(status_code=422, content={"detail": exc.errors()})

    @fastapi_app.exception_handler(HTTPException)
    async def registry_http_exception_handler(request: Request, exc: HTTPException):
        path = get_routed_asgi_path(request)
        if is_skill_registry_api_path(path) or is_agent_plugin_api_path(path):
            return JSONResponse(
                status_code=exc.status_code,
                content={
                    "error_code": ErrorCode.Name(BAD_REQUEST),
                    "message": exc.detail,
                },
                headers=exc.headers,
            )
        if original_http_exception_handler is not None:
            response = original_http_exception_handler(request, exc)
            if inspect.isawaitable(response):
                return await response
            return response
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.detail},
            headers=exc.headers,
        )

    fastapi_app.state.registry_exception_handlers_added = True


@asynccontextmanager
async def _lifespan(app: FastAPI):
    # On startup, clean up assistant artifacts orphaned by a previous server generation: sandbox
    # containers whose in-process stream is gone, stale per-session $HOME directories, and expired
    # sessions (which loading also refuses, so this only frees disk space). Runs in
    # every uvicorn worker but only removes containers from a *previous* boot id, so it is safe
    # across workers. Note: this only runs under uvicorn (the default ASGI server); gunicorn and
    # waitress use the Flask app, which has no lifespan.
    #
    # Container reaping is NOT gated on the sandbox being enabled in this process: a server that
    # crashed with a sandbox container running and was restarted with the sandbox now off must
    # still reap that orphan, so it runs whenever a `docker` executable is present. The reapers run
    # under separate error boundaries so one failing does not skip the others.
    if shutil.which("docker") is not None:
        try:
            from mlflow.server.sandbox import reap_orphaned_sandbox_containers

            # Reaping does blocking Docker I/O; keep it off the event loop.
            await anyio.to_thread.run_sync(reap_orphaned_sandbox_containers)
        except Exception:
            _logger.warning("Assistant sandbox container cleanup failed", exc_info=True)
    try:
        from mlflow.server.assistant.session import reap_stale_sandbox_homes

        await anyio.to_thread.run_sync(reap_stale_sandbox_homes)
    except Exception:
        _logger.warning("Assistant sandbox home cleanup failed", exc_info=True)
    try:
        from mlflow.server.assistant.session import reap_stale_sessions

        await anyio.to_thread.run_sync(reap_stale_sessions)
    except Exception:
        _logger.warning("Assistant session cleanup failed", exc_info=True)

    # Handlers submit jobs from this worker, so check the job executor backends now (see
    # warm_executor_registry_in_background), without delaying the worker's startup.
    try:
        warm_executor_registry_in_background()
    except Exception:
        _logger.warning("Could not start checking the job executor backends", exc_info=True)

    sandboxed = assistant_sandbox_enabled()
    if sandboxed and shutil.which("docker") is None:
        # MLFLOW_ENABLE_ASSISTANT_SANDBOX=true forces the sandbox on, even without Docker.
        _logger.warning(
            "MLFLOW_ENABLE_ASSISTANT_SANDBOX=true requires the MLflow Assistant to run its tools "
            "in a Docker sandbox, but no `docker` executable was found, so its turns will fail "
            "until Docker is installed."
        )
    elif sandboxed:
        # The sandbox keeps the assistant's tools off the host, but not off the network, so say what
        # it does not cover: an operator could otherwise take it for a network boundary.
        _logger.warning(
            "The MLflow Assistant runs its tools and coding-agent CLIs (claude, codex) in a Docker "
            "sandbox, but the sandbox does not limit network access: code in it can reach the "
            "server host (through host.docker.internal), other containers (including other "
            "sessions' sandboxes), other hosts on the network, and cloud metadata endpoints. "
            "MLFLOW_SANDBOX_EGRESS_PROXY, if set, steers only clients that honor proxy settings, "
            "and requests to the server host bypass it. To limit what the sandbox can reach, add "
            "host-level firewall rules that allow only what the Assistant needs, such as the model "
            "provider's API and the MLflow server."
        )
    # Remote mode but no sandbox means the assistant runs its work on the host; surface that once
    # at startup rather than silently, since it is a weaker isolation posture for a shared server.
    elif MLFLOW_ENABLE_REMOTE_ASSISTANT.get():
        _logger.warning(
            "The MLflow Assistant is in remote mode but the Docker sandbox is not active "
            "(no `docker` executable found, or MLFLOW_ENABLE_ASSISTANT_SANDBOX=false); the "
            "assistant will run its Bash tool on the server host. Install Docker, or set "
            "MLFLOW_ENABLE_ASSISTANT_SANDBOX=true to require the sandbox."
        )
    elif auth_plugin_active():
        _logger.info(
            "Auth is enabled but the MLflow Assistant sandbox is not active, so local users' "
            "Assistant tools, including non-admins', run on the server host. Set "
            "MLFLOW_ENABLE_ASSISTANT_SANDBOX=true (requires Docker) to run non-admin users' tools "
            "in the sandbox, without full access."
        )
    mcp = getattr(app.state, "tracking_mcp", None)
    async with mcp.router.lifespan_context(mcp) if mcp else nullcontext():
        yield


def create_fastapi_app(flask_app: Flask = flask_app):
    """
    Create a FastAPI application that wraps the existing Flask app.

    Returns:
        FastAPI application instance with the Flask app mounted via WSGIMiddleware.
    """
    static_prefix = os.environ.get(STATIC_PREFIX_ENV_VAR, "").rstrip("/")
    if "{" in static_prefix or "}" in static_prefix:
        raise MlflowException(f"{STATIC_PREFIX_ENV_VAR} must not contain '{{' or '}}'.")

    # FastAPI >= 0.142 natively instruments requests and exports spans to
    # OTEL_EXPORTER_OTLP_ENDPOINT, which can point back at this server's `/v1/traces`
    # endpoint and create a feedback loop. Disable it for the tracking server.
    extra_kwargs = fastapi_telemetry_kwargs(
        tracing=False, metrics=False, logs=False, auto_configure=False
    )

    # Create FastAPI app with metadata
    fastapi_app = FastAPI(
        title="MLflow Tracking Server",
        description="MLflow Tracking Server API",
        version=VERSION,
        # Docs/OpenAPI remain disabled intentionally even though several native
        # FastAPI routers are mounted (otel, jobs, gateway, assistant, artifacts).
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
        **extra_kwargs,
    )

    # Initialize security middleware BEFORE adding routes
    init_fastapi_security(fastapi_app)

    add_fastapi_workspace_middleware(fastapi_app)
    add_gateway_timing_middleware(fastapi_app)
    add_fastapi_artifact_transfer_middleware(fastapi_app)

    # Include OpenTelemetry API router BEFORE mounting Flask app
    # This ensures FastAPI routes take precedence over the catch-all Flask mount
    fastapi_app.include_router(otel_router, prefix=static_prefix)

    fastapi_app.include_router(job_api_router, prefix=static_prefix)

    # Include Gateway API router for database-backed endpoints
    # This provides /gateway/{endpoint_name}/mlflow/invocations routes
    fastapi_app.include_router(gateway_router, prefix=static_prefix)

    # Include Assistant API router for AI-powered trace analysis
    # This provides /ajax-api/3.0/mlflow/assistant/* endpoints (localhost only)
    fastapi_app.include_router(assistant_router, prefix=static_prefix)

    # Include native artifact upload/download router for ASGI streaming
    # This provides /api/2.0/mlflow-artifacts/artifacts/* and /ajax-api/2.0/... routes.
    # The unprefixed routes are kept for backward compatibility; without the prefixed ones,
    # uploads under --static-prefix fall through to Flask and are buffered in memory.
    fastapi_app.include_router(artifact_router)
    if static_prefix:
        fastapi_app.include_router(artifact_router, prefix=static_prefix)

    add_registry_exception_handlers(fastapi_app)
    for route_prefix in get_mcp_server_api_route_prefixes():
        fastapi_app.include_router(mcp_server_router, prefix=route_prefix)
    for route_prefix in get_skill_registry_api_route_prefixes():
        fastapi_app.include_router(skill_registry_router, prefix=route_prefix)
    for route_prefix in get_agent_plugin_api_route_prefixes():
        fastapi_app.include_router(agent_plugin_router, prefix=route_prefix)

    fastapi_app.include_router(server_info_router, prefix=static_prefix)

    if MLFLOW_SERVER_ENABLE_MCP.get():
        from mlflow.mcp.http_server import create_server_mcp_app

        path = _add_static_prefix("/mcp")
        mcp = create_server_mcp_app(path, fastapi_app)
        fastapi_app.state.tracking_mcp = mcp
        # A mount would redirect /mcp to /mcp/, which not all MCP clients follow.
        fastapi_app.add_route(path, mcp, methods=["GET", "POST", "DELETE"])

    # Mount the entire Flask application at the root path.
    # Must come AFTER include_router so native FastAPI routes take precedence.
    fastapi_app.mount("/", _EfficientWSGIMiddleware(flask_app))

    return fastapi_app


if typing.TYPE_CHECKING:
    from mlflow.server.asgi import app as app


def __getattr__(name: str):
    # Keep the existing fastapi_app:app entry point without constructing the default
    # application when an auth plugin imports just the factory.
    if name == "app":
        from mlflow.server.asgi import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
