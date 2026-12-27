import logging
from contextlib import contextmanager

from opentelemetry.context import set_value
from opentelemetry.trace import SpanContext, get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

import mlflow
from mlflow.entities.span import LiveSpan
from mlflow.telemetry.events import TracingContextPropagation
from mlflow.telemetry.track import record_usage_event
from mlflow.tracing.provider import get_context_api, get_current_context, get_current_otel_span
from mlflow.utils.workspace_context import get_request_workspace

_logger = logging.getLogger(__name__)

# Key of the W3C `tracestate` entry with the ID of the experiment that stores the caller's trace.
# The receiver only compares it with its own experiment. It never picks an experiment to log to.
_EXPERIMENT_ID_TRACESTATE_KEY = "mlflow_experiment_id"


@record_usage_event(TracingContextPropagation)
def get_tracing_context_headers_for_http_request() -> dict[str, str]:
    """
    Get the http request headers that hold information of the tracing context.
    The trace context is serialized as the traceparent header which is defined
    in the W3C TraceContext specification. The tracestate header, defined in the same
    specification, carries the ID of the experiment that stores the trace, so that the service
    can tell whether it logs to the same experiment.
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


def _get_tracestate_header(span_context: SpanContext) -> dict[str, str]:
    from mlflow.tracing.trace_manager import InMemoryTraceManager

    # Spans of a remote trace inherit the entry of the original caller, which `inject` forwards.
    if _EXPERIMENT_ID_TRACESTATE_KEY in span_context.trace_state:
        return {}
    trace_manager = InMemoryTraceManager.get_instance()
    trace_id = trace_manager.get_mlflow_trace_id_from_otel_id(span_context.trace_id)
    with trace_manager.get_trace(trace_id) as trace:
        if trace is None or trace.is_remote_trace or not trace.info.experiment_id:
            return {}
        experiment_id = str(trace.info.experiment_id)
    trace_state = span_context.trace_state.update(_EXPERIMENT_ID_TRACESTATE_KEY, experiment_id)
    return {"tracestate": trace_state.to_header()}


def _get_tracing_headers_from_span(span: LiveSpan) -> dict[str, str]:
    """Get traceparent headers pointing to the given span.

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
    return {"traceparent": f"00-{trace_id}-{span_id}-{flags}"}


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
    A trace is stored in a single experiment, so spans that are exported after the scope has ended
    are skipped with a warning, unless the headers hold the ID of the experiment that stores the
    caller's trace and this process logs to the same one.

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
    from mlflow.entities.trace_info import TraceInfo, TraceState
    from mlflow.tracing.trace_manager import (
        REMOTE_REQUEST_CONTEXT_KEY,
        InMemoryTraceManager,
        RemoteRequest,
    )
    from mlflow.tracing.utils import generate_mlflow_trace_id_from_otel_trace_id

    token = None
    otel_trace_id = None
    remote_trace = None
    request = None
    trace_manager = InMemoryTraceManager.get_instance()
    try:
        # Note: Some http server framework (e.g. flask) converts http header key
        # first letter to upper case, but `TraceContextTextMapPropagator` can't
        # recognize the keys 'Traceparent' and 'Tracestate', so that convert them to lower case.
        headers = {k.lower(): v for k, v in dict(headers).items()}

        if "traceparent" not in headers:
            raise MlflowException.invalid_parameter_value(
                "The http request headers do not contain the required key 'traceparent', "
                "please generate the request headers "
                "by 'mlflow.tracing.distributed.get_tracing_context_headers_for_http_request' "
                "API."
            )
        ctx = TraceContextTextMapPropagator().extract(headers)
        trace_state = get_current_span(ctx).get_span_context().trace_state
        request = RemoteRequest(
            workspace=get_request_workspace(),
            caller_experiment_id=trace_state.get(_EXPERIMENT_ID_TRACESTATE_KEY),
        )
        ctx = set_value(REMOTE_REQUEST_CONTEXT_KEY, request, ctx)
        token = get_context_api().attach(ctx)

        extracted_span = get_current_otel_span()
        span_context = extracted_span.get_span_context()
        otel_trace_id = span_context.trace_id

        trace_id = generate_mlflow_trace_id_from_otel_trace_id(otel_trace_id)

        # This leaves the trace alone if it already exists locally (e.g. same-process
        # distributed tracing with a pending async export). Overwriting it would prevent
        # the real trace from being exported to the backend.
        dummy_trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=None,
            request_time=None,
            state=TraceState.IN_PROGRESS,
        )
        remote_trace = trace_manager.acquire_remote_trace(otel_trace_id, dummy_trace_info)

        yield
    finally:
        if token is not None:
            get_context_api().detach(token)
        if request is not None:
            request.has_ended = True
        if remote_trace is not None:
            trace_manager.release_remote_trace(otel_trace_id, remote_trace)
