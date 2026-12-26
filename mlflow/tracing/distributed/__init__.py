import hashlib
import logging
import re
from collections.abc import Mapping
from contextlib import contextmanager
from urllib.parse import urlsplit

from opentelemetry.context import set_value
from opentelemetry.trace import SpanContext, TraceState, get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

import mlflow
from mlflow.entities.span import LiveSpan
from mlflow.telemetry.events import TracingContextPropagation
from mlflow.telemetry.track import record_usage_event
from mlflow.tracing.provider import get_context_api, get_current_context, get_current_otel_span
from mlflow.utils.uri import is_http_uri
from mlflow.utils.workspace_context import get_request_workspace

_logger = logging.getLogger(__name__)

# Key of the W3C `tracestate` entry that carries the ID of the experiment that stores the trace.
_EXPERIMENT_ID_TRACESTATE_KEY = "mlflow_experiment_id"
# Key of the entry that identifies the tracking server the experiment ID belongs to.
_TRACKING_SERVER_TRACESTATE_KEY = "mlflow_tracking_server"


def _hash_server_address(netloc: str, path: str) -> str:
    # Hashed because autologging also sends these headers to third-party model providers.
    netloc = re.sub(r"^(127\.0\.0\.1|\[::1\])(?=:|$)", "localhost", netloc.lower())
    return hashlib.sha256(f"{netloc}{path.rstrip('/')}".encode()).hexdigest()[:16]


def _get_tracking_server_id() -> str | None:
    """
    Get an identifier of the tracking server that stores the traces of this process. None if they
    aren't sent to a server over HTTP(S), e.g. because they are stored in a local database.
    """
    tracking_uri = mlflow.get_tracking_uri()
    if not is_http_uri(tracking_uri):
        return None
    uri = urlsplit(tracking_uri)
    # HTTP clients leave the credentials and the default port out of the `Host` header.
    netloc = uri.netloc.rpartition("@")[2]
    netloc = netloc.removesuffix(":443" if uri.scheme == "https" else ":80")
    return _hash_server_address(netloc, uri.path)


def _get_tracestate_header(span_context: SpanContext) -> dict[str, str]:
    """
    Get the `tracestate` header that tells the receiver which experiment, on which tracking server,
    stores the trace, so that it logs its spans there. Empty if there is nothing to propagate, e.g.
    because the trace isn't stored in an experiment.
    """
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    trace_state = span_context.trace_state or TraceState()
    if _EXPERIMENT_ID_TRACESTATE_KEY in trace_state:
        # Received from the caller that started the trace. Its experiment ID belongs to its own
        # tracking server, which may not be the one that this process uses.
        return {"tracestate": trace_state.to_header()}
    trace_manager = InMemoryTraceManager.get_instance()
    trace_id = trace_manager.get_mlflow_trace_id_from_otel_id(span_context.trace_id)
    with trace_manager.get_trace(trace_id) as trace:
        if trace is not None and trace.info.trace_location is not None:
            if experiment_id := trace.info.experiment_id:
                trace_state = trace_state.update(_EXPERIMENT_ID_TRACESTATE_KEY, str(experiment_id))
                if server_id := _get_tracking_server_id():
                    trace_state = trace_state.update(_TRACKING_SERVER_TRACESTATE_KEY, server_id)
    return {"tracestate": trace_state.to_header()} if trace_state else {}


def _get_trace_state_from_headers(headers: Mapping[str, str]) -> TraceState:
    context = TraceContextTextMapPropagator().extract({k.lower(): v for k, v in headers.items()})
    return get_current_span(context).get_span_context().trace_state


def _get_experiment_id_from_headers(headers: Mapping[str, str]) -> str | None:
    """
    Get the ID of the experiment that stores the caller's trace from the http request headers. None
    if the caller didn't send it, e.g. because it uses an older MLflow version.
    """
    return _get_trace_state_from_headers(headers).get(_EXPERIMENT_ID_TRACESTATE_KEY)


def _is_caller_tracking_to_requested_server(headers: Mapping[str, str], path_prefix: str) -> bool:
    """
    Check whether the caller stores its trace on the server that it sent this request to. False if
    the caller didn't identify its tracking server.

    Args:
        headers: The http request headers.
        path_prefix: The path under which this server serves its APIs.
    """
    server_id = _get_trace_state_from_headers(headers).get(_TRACKING_SERVER_TRACESTATE_KEY)
    if server_id is None:
        return False
    headers = {k.lower(): v for k, v in headers.items()}
    # A proxy may replace `Host` with the address of the upstream server.
    host = headers.get("x-forwarded-host") or headers.get("host") or ""
    return server_id == _hash_server_address(host.split(",")[0].strip(), path_prefix)


@record_usage_event(TracingContextPropagation)
def get_tracing_context_headers_for_http_request() -> dict[str, str]:
    """
    Get the http request headers that hold information of the tracing context.
    The trace context is serialized as the traceparent header which is defined
    in the W3C TraceContext specification. The tracestate header, defined in the same
    specification, carries the ID of the experiment that stores the trace and a hash of the
    tracking server's address.
    For details, you can refer to
    https://opentelemetry.io/docs/concepts/context-propagation/
    and
    https://www.w3.org/TR/trace-context/#traceparent-header

    Returns:
        The http request headers that hold information of the tracing context.

    Example (client code):

    .. code-block:: python

        import mlflow
        from mlflow.tracing import get_tracing_context_headers_for_http_request

        with mlflow.start_span("client-root") as client_span:
            # Get the headers that hold information of the tracing context,
            # and send request to remote agent with the headers
            headers = get_tracing_context_headers_for_http_request()
            resp = requests.post(f"{base_url}/remote_agent_handler", headers=headers)

    Example (server handler code):

    .. code-block:: python

        import mlflow
        from flask import Flask, request
        from mlflow.tracing import set_tracing_context_from_http_request_headers

        app = Flask(__name__)


        @app.post("/agent-handler")
        def handle():
            headers = dict(request.headers)
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("server-handler") as span:
                    # call agent ...
                    span.set_attribute("key", "value")
    """
    active_span = mlflow.get_current_active_span()
    if active_span is None:
        _logger.warning(
            "No active span found for fetching the trace context from. Returning an empty header."
        )
    headers = {}
    TraceContextTextMapPropagator().inject(carrier=headers, context=get_current_context())
    if headers:
        headers |= _get_tracestate_header(get_current_otel_span().get_span_context())
    return headers


def _get_tracing_headers_from_span(span: LiveSpan) -> dict[str, str]:
    """Get trace context headers pointing to the given span.

    Unlike get_tracing_context_headers_for_http_request(), this does not rely on
    the global context or OTel context propagation. It constructs the W3C
    traceparent header directly from the span's trace and span IDs.
    """
    ctx = span._span.get_span_context()
    if not ctx.is_valid:
        return {}
    trace_id = format(ctx.trace_id, "032x")
    span_id = format(ctx.span_id, "016x")
    flags = format(ctx.trace_flags, "02x")
    return {"traceparent": f"00-{trace_id}-{span_id}-{flags}"} | _get_tracestate_header(ctx)


@record_usage_event(TracingContextPropagation)
@contextmanager
def set_tracing_context_from_http_request_headers(headers: dict[str, str]):
    """
    Context manager to extract the trace context from the http request headers
    and set the extracted trace context as the current trace context within the
    scope of this context manager.
    The trace context must be serialized as the 'traceparent' header which is defined
    in the W3C TraceContext specification, please see
    :py:func:`mlflow.tracing.get_tracing_context_headers_for_http_request`
    for how to get the http request headers.
    If the headers also hold the ID of the caller's experiment, the spans created within the
    scope are logged to that experiment, since a trace is stored in a single experiment.

    Args:
        headers: The http request headers to extract the trace context from.

    Example (client code):

    .. code-block:: python

        import mlflow
        from mlflow.tracing import get_tracing_context_headers_for_http_request

        with mlflow.start_span("client-root") as client_span:
            # Get the headers that hold information of the tracing context,
            # and send request to remote agent with the headers
            headers = get_tracing_context_headers_for_http_request()
            resp = requests.post(f"{base_url}/remote_agent_handler", headers=headers)

    Example (server handler code):

    .. code-block:: python

        import mlflow
        from flask import Flask, request
        from mlflow.tracing import set_tracing_context_from_http_request_headers

        app = Flask(__name__)


        @app.post("/agent-handler")
        def handle():
            headers = dict(request.headers)
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("server-handler") as span:
                    # call agent ...
                    span.set_attribute("key", "value")
    """
    from mlflow import MlflowException
    from mlflow.entities.trace_info import TraceInfo
    from mlflow.entities.trace_location import TraceLocation
    from mlflow.entities.trace_state import TraceState as MlflowTraceState
    from mlflow.tracing.trace_manager import REMOTE_WORKSPACE_CONTEXT_KEY, InMemoryTraceManager
    from mlflow.tracing.utils import generate_mlflow_trace_id_from_otel_trace_id

    token = None
    otel_trace_id = None
    acquired_remote_trace = None
    trace_manager = InMemoryTraceManager.get_instance()
    try:
        headers = dict(headers)

        if "Traceparent" in headers:
            # Note: Some http server framework (e.g. flask) converts http header key
            # first letter to upper case, but `TraceContextTextMapPropagator` can't
            # recognize the key 'Traceparent', so that convert it to lower case.
            traceparent = headers.pop("Traceparent")
            headers["traceparent"] = traceparent

        if "traceparent" not in headers:
            raise MlflowException.invalid_parameter_value(
                "The http request headers do not contain the required key 'traceparent', "
                "please generate the request headers "
                "by 'mlflow.tracing.distributed.get_tracing_context_headers_for_http_request' "
                "API."
            )
        ctx = TraceContextTextMapPropagator().extract(headers)
        ctx = set_value(REMOTE_WORKSPACE_CONTEXT_KEY, get_request_workspace(), ctx)
        token = get_context_api().attach(ctx)

        extracted_span = get_current_otel_span()
        span_context = extracted_span.get_span_context()
        otel_trace_id = span_context.trace_id

        trace_id = generate_mlflow_trace_id_from_otel_trace_id(otel_trace_id)

        # Skip dummy registration if the trace already exists locally (e.g. same-process
        # distributed tracing with a pending async export). Overwriting it would prevent
        # the real trace from being exported to the backend.
        experiment_id = _get_experiment_id_from_headers(headers)
        dummy_trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=(
                TraceLocation.from_experiment_id(experiment_id) if experiment_id else None
            ),
            request_time=None,
            state=MlflowTraceState.IN_PROGRESS,
        )
        acquired_remote_trace = trace_manager.acquire_remote_trace(otel_trace_id, dummy_trace_info)

        yield
    finally:
        if token is not None:
            get_context_api().detach(token)
        if acquired_remote_trace is not None:
            trace_manager.release_remote_trace(otel_trace_id, acquired_remote_trace)
