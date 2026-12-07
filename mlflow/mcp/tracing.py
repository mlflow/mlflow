from __future__ import annotations

import contextvars
import functools
import logging
import threading
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import Span as SDKSpan
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.trace import SpanKind

from mlflow.entities.mcp_server_ref import MCPServerRef
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import GenAiSemconvKey, SpanAttributeKey
from mlflow.utils.annotations import experimental

if TYPE_CHECKING:
    from fastmcp import FastMCP
    from fastmcp.server.middleware import CallNext, MiddlewareContext
    from fastmcp.tools import Tool

__all__ = ["instrument_fastmcp"]

_logger = logging.getLogger(__name__)


@dataclass
class _CallState:
    server: FastMCP | None
    entry_span: otel_trace.Span | None


_active_call: contextvars.ContextVar[_CallState | None] = contextvars.ContextVar(
    "mlflow_fastmcp_active_call", default=None
)
_registration_lock = threading.Lock()
_server_registrations: weakref.WeakKeyDictionary[Any, tuple[TracerProvider, MCPServerRef]] = (
    weakref.WeakKeyDictionary()
)


@experimental(version="3.19.0")
def instrument_fastmcp(
    server: FastMCP,
    *,
    name: str,
    version: str | None = None,
) -> None:
    """
    Add MCP Registry identity to a FastMCP server's native tool-call spans.

    Call this during server setup, before starting the server and after configuring the
    global OpenTelemetry SDK provider with ``opentelemetry.trace.set_tracer_provider()``.
    FastMCP creates its spans through that provider. Multiple servers may share it.

    Args:
        server: FastMCP server instance to instrument. Supports FastMCP 3.4.8+ in the
            3.x series and FastMCP 4.x.
        name: Registered MCP server name, such as ``com.example/weather``.
        version: Optional concrete version running on this deployment.

    Raises:
        mlflow.exceptions.MlflowException: If the server identity or provider configuration is
            invalid, or if the server has already been registered with a different identity or
            provider.
    """
    identity = MCPServerRef(name=name, version=version)

    try:
        from fastmcp.server.dependencies import get_context
        from fastmcp.server.middleware import Middleware
        from fastmcp.telemetry import INSTRUMENTATION_NAME
    except ImportError as exc:
        raise MlflowException.invalid_parameter_value(
            "FastMCP server tracing requires FastMCP>=3.4.8 with server middleware and native "
            "OpenTelemetry telemetry. Install a compatible version with "
            "`pip install mlflow 'fastmcp>=3.4.8,<5'`."
        ) from exc

    required_methods = ("add_middleware", "get_tool")
    if not all(callable(getattr(server, method, None)) for method in required_methods):
        raise MlflowException.invalid_parameter_value(
            "FastMCP server tracing requires a FastMCP server with add_middleware() and get_tool()."
        )

    provider = otel_trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        raise MlflowException.invalid_parameter_value(
            "FastMCP server tracing requires an initialized OpenTelemetry SDK TracerProvider. "
            "Configure one with opentelemetry.trace.set_tracer_provider() before calling "
            "instrument_fastmcp()."
        )

    with _registration_lock:
        try:
            registration = _server_registrations.get(server)
        except TypeError:
            raise MlflowException.invalid_parameter_value(
                "server must be a hashable, weak-referenceable FastMCP server instance."
            ) from None

        if registration is not None:
            registered_provider, registered_identity = registration
            if registered_provider is provider and registered_identity == identity:
                return
            raise MlflowException.invalid_parameter_value(
                "This FastMCP server is already instrumented with a different provider or "
                "MCP Registry identity."
            )

        class _MCPServerIdentityMiddleware(Middleware):
            async def on_call_tool(self, context: MiddlewareContext, call_next: CallNext) -> Any:
                entry_span: otel_trace.Span | None = otel_trace.get_current_span()
                # FastMCP 4 can open the request span before middleware and add the
                # tool name before lookup. An already-named span belongs to an outer call.
                if (
                    isinstance(entry_span, SDKSpan)
                    and entry_span.attributes.get("fastmcp.span.seam") is True
                    and GenAiSemconvKey.TOOL_NAME not in entry_span.attributes
                ):
                    entry_span = None
                call_state = _CallState(server, entry_span)
                token = _active_call.set(call_state)
                try:
                    return await call_next(context)
                finally:
                    # Invalidate context copies inherited by background tasks.
                    call_state.server = None
                    _active_call.reset(token)

        get_tool = server.get_tool

        @functools.wraps(get_tool)
        async def traced_get_tool(name: str, *args: Any, **kwargs: Any) -> Tool | None:
            # FastMCP opens a native span around lookup and execution for each attempt.
            # A lookup made by nested middleware can still be inside its caller's span.
            try:
                call = _active_call.get()
                span = otel_trace.get_current_span()
                if (
                    call is not None
                    and call.server is server
                    and span is not call.entry_span
                    and isinstance(span, SDKSpan)
                    and span.is_recording()
                    and span.kind == SpanKind.SERVER
                    and span.instrumentation_scope is not None
                    and span.instrumentation_scope.name == INSTRUMENTATION_NAME
                    and span.attributes.get("mcp.method.name") == "tools/call"
                    and isinstance(tool_name := span.attributes.get(GenAiSemconvKey.TOOL_NAME), str)
                    and get_context().fastmcp is server
                ):
                    span.set_attribute(SpanAttributeKey.MCP_SERVER_NAME, identity.name)
                    span.set_attribute(SpanAttributeKey.MCP_TOOL_NAME, tool_name)
                    if identity.version is not None:
                        span.set_attribute(SpanAttributeKey.MCP_SERVER_VERSION, identity.version)
            except Exception:
                # Tracing must never fail the tool call it annotates.
                _logger.debug("Failed to add MCP Registry identity to a span", exc_info=True)
            return await get_tool(name, *args, **kwargs)

        server.add_middleware(_MCPServerIdentityMiddleware())
        server.get_tool = traced_get_tool
        _server_registrations[server] = (provider, identity)
