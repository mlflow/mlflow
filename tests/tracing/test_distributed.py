import contextvars
import gc
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Iterator
from unittest import mock

import pytest
import requests
from opentelemetry.sdk.trace.export import BatchSpanProcessor

import mlflow
from mlflow.entities.span import LiveSpan
from mlflow.entities.trace_location import MlflowExperimentLocation
from mlflow.tracing.attachments import Attachment
from mlflow.tracing.client import TracingClient
from mlflow.tracing.distributed import (
    _get_tracing_headers_from_span,
    get_tracing_context_headers_for_http_request,
    set_tracing_context_from_http_request_headers,
)
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.utils.workspace_context import ServerWorkspaceContext, get_request_workspace

from tests.helper_functions import get_safe_port
from tests.tracing.helper import skip_when_testing_trace_sdk

REQUEST_TIMEOUT = 30
_TRACE_POLL_TIMEOUT = 10  # seconds to wait for subprocess spans to be exported


def _wait_for_trace(trace_id: str, expected_span_count: int) -> "mlflow.entities.Trace":
    """Poll until the trace contains the expected number of spans or timeout expires."""
    deadline = time.time() + _TRACE_POLL_TIMEOUT
    trace = None
    while time.time() < deadline:
        mlflow.flush_trace_async_logging()
        trace = mlflow.get_trace(trace_id)
        if trace is not None and len(trace.data.spans) >= expected_span_count:
            return trace
        time.sleep(0.1)
    spans_found = len(trace.data.spans) if trace else 0
    raise AssertionError(
        f"Expected {expected_span_count} spans in trace {trace_id} within "
        f"{_TRACE_POLL_TIMEOUT}s, got {spans_found}"
    )


@contextmanager
def flask_server(
    server_script_path: Path,
    port: int,
    *,
    wait_timeout: int = 30,
    health_endpoint: str = "/health",
) -> Iterator[str]:
    """Context manager to run a Flask server in a subprocess."""
    server_env = {**os.environ, "MLFLOW_ENABLE_ASYNC_TRACE_LOGGING": "false"}
    with subprocess.Popen(
        [sys.executable, str(server_script_path), str(port)], env=server_env
    ) as proc:
        base_url = f"http://127.0.0.1:{port}"

        try:
            # Wait for server to be ready
            for _ in range(wait_timeout):
                try:
                    response = requests.get(f"{base_url}{health_endpoint}", timeout=1.0)
                    if response.ok:
                        break
                except requests.exceptions.RequestException:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"Flask server failed to start within {wait_timeout} seconds")

            yield base_url
        finally:
            proc.terminate()


def _parse_traceparent(header_value: str) -> tuple[int, int]:
    """
    Parse W3C traceparent header into (trace_id_int, span_id_int).
    Format: version-traceid-spanid-flags (all lowercase hex, no 0x prefix).
    """
    parts = header_value.split("-")
    assert len(parts) == 4, f"Invalid traceparent format: {header_value}"
    version, trace_id_hex, span_id_hex, flags = parts
    assert re.fullmatch(r"[0-9a-f]{2}", version), f"Invalid version: {version}"
    assert re.fullmatch(r"[0-9a-f]{32}", trace_id_hex), f"Invalid trace id: {trace_id_hex}"
    assert re.fullmatch(r"[0-9a-f]{16}", span_id_hex), f"Invalid span id: {span_id_hex}"
    assert re.fullmatch(r"[0-9a-f]{2}", flags), f"Invalid flags: {flags}"
    return int(trace_id_hex, 16), int(span_id_hex, 16)


def test_get_tracing_context_headers_for_http_request_in_active_span():
    with mlflow.start_span("client-span"):
        current_span = mlflow.get_current_active_span()._span
        assert current_span.get_span_context().is_valid
        client_trace_id = current_span.get_span_context().trace_id
        client_span_id = current_span.get_span_context().span_id

        headers = get_tracing_context_headers_for_http_request()
        assert isinstance(headers, dict)
        assert "traceparent" in headers

        # Validate that the header encodes the same trace and span IDs
        header_trace_id, header_span_id = _parse_traceparent(headers["traceparent"])
        assert header_trace_id == client_trace_id
        assert header_span_id == client_span_id


def test_get_tracing_context_headers_for_http_request_without_active_span():
    headers = get_tracing_context_headers_for_http_request()
    assert headers == {}


def test_set_tracing_context_from_http_request_headers():
    # Create headers from a client context first
    with mlflow.start_span("client-to-generate-headers") as client_span:
        client_headers = get_tracing_context_headers_for_http_request()
        client_trace_id = client_span.trace_id
        client_span_id = client_span.span_id

    assert mlflow.get_current_active_span() is None

    # Attach the context from headers and verify it becomes current inside the block
    with set_tracing_context_from_http_request_headers(client_headers):
        # get_current_active_span returns None because it is a `NonRecordingSpan`
        assert mlflow.get_current_active_span() is None

        with mlflow.start_span("child-span") as child_span:
            assert child_span.parent_id == client_span_id
            assert child_span.trace_id == client_trace_id


@skip_when_testing_trace_sdk
def test_distributed_tracing_e2e(tmp_path):
    # Path to the Flask server script
    server_path = Path(__file__).parent / "fixtures" / "flask_tracing_server.py"
    port = get_safe_port()

    # Start Flask server using the context manager
    with flask_server(server_path, port) as base_url:
        # Client side: create a span and send headers to server
        with mlflow.start_span("client-root") as client_span:
            headers = get_tracing_context_headers_for_http_request()
            resp = requests.post(f"{base_url}/handle", headers=headers, timeout=REQUEST_TIMEOUT)
            assert resp.ok, f"Server returned {resp.status_code}: {resp.text}"
            payload = resp.json()

            # Validate server span is a child in the same trace
            assert payload["trace_id"] == client_span.trace_id
            assert payload["parent_id"] == client_span.span_id

    # Poll until the server subprocess's BatchSpanProcessor has exported its span.
    trace = _wait_for_trace(client_span.trace_id, expected_span_count=2)
    spans = trace.data.spans
    assert len(spans) == 2

    # Identify root and child
    root_span = next(s for s in spans if s.parent_id is None)
    child_span = next(s for s in spans if s.parent_id is not None)

    assert root_span.name == "client-root"
    assert child_span.name == "server-handler"
    assert child_span.parent_id == root_span.span_id


@skip_when_testing_trace_sdk
def test_distributed_tracing_e2e_nested_call(tmp_path):
    # Path to the Flask server script
    server_path = Path(__file__).parent / "fixtures" / "flask_tracing_server.py"

    # Start first Flask server, then get port for second server to avoid port conflicts
    port = get_safe_port()
    with flask_server(server_path, port) as base_url:
        port2 = get_safe_port()
        with flask_server(server_path, port2) as base_url2:
            # Client side: create a span and send headers to server
            with mlflow.start_span("client-root") as client_span:
                headers = get_tracing_context_headers_for_http_request()
                # Pass the second server URL as a query parameter
                resp = requests.post(
                    f"{base_url}/handle1",
                    headers=headers,
                    params={"second_server_url": base_url2},
                    timeout=REQUEST_TIMEOUT,
                )
                assert resp.ok, f"Server returned {resp.status_code}: {resp.text}"
                payload = resp.json()

                # Validate server span is a child in the same trace
                assert payload["trace_id"] == client_span.trace_id
                assert payload["parent_id"] == client_span.span_id
                child_span1_id = payload["span_id"]
                assert payload["nested_call_resp"]["trace_id"] == client_span.trace_id
                assert payload["nested_call_resp"]["parent_id"] == child_span1_id
                child_span2_id = payload["nested_call_resp"]["span_id"]

    trace = _wait_for_trace(client_span.trace_id, expected_span_count=3)
    spans = trace.data.spans
    assert len(spans) == 3

    # Identify root and child
    root_span = next(s for s in spans if s.parent_id is None)
    child_span1 = next(s for s in spans if s.parent_id == root_span.span_id)
    child_span2 = next(s for s in spans if s.parent_id == child_span1.span_id)

    assert root_span.name == "client-root"
    assert child_span1.name == "server-handler1"
    assert child_span2.name == "server-handler2"
    assert child_span1.span_id == child_span1_id
    assert child_span2.span_id == child_span2_id


@skip_when_testing_trace_sdk
def test_remote_spans_are_exported_in_one_batch_after_context_exits(monkeypatch):
    # Keep the spans in the batch processor's queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler"):
            for i in range(3):
                with mlflow.start_span(f"child-{i}"):
                    pass

    manager = InMemoryTraceManager.get_instance()
    with manager.get_trace(client_span.trace_id) as in_memory_trace:
        assert in_memory_trace is None
    with mock.patch.object(TracingClient, "log_spans", autospec=True) as log_spans:
        mlflow.flush_trace_async_logging()

    log_spans.assert_called_once()
    spans = log_spans.call_args.args[2]
    assert {s.name for s in spans} == {"server-handler", "child-0", "child-1", "child-2"}
    assert len(manager._ended_remote_spans) == 0


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("select_experiment", ["run", "destination"])
def test_remote_span_uses_experiment_active_in_request(select_experiment):
    caller_experiment_id = mlflow.set_experiment("caller").experiment_id
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    def handle_request():
        if select_experiment == "run":
            select_context = mlflow.start_run(experiment_id=caller_experiment_id)
        else:
            select_context = nullcontext()
            mlflow.tracing.set_destination(
                MlflowExperimentLocation(caller_experiment_id), context_local=True
            )
        with set_tracing_context_from_http_request_headers(headers), select_context:
            with mlflow.start_span("server-handler"):
                pass

    # The service's own experiment differs. The request selects the caller's, but only until the
    # request ends, which is before the span is exported.
    mlflow.set_experiment("service")
    contextvars.copy_context().run(handle_request)
    mlflow.flush_trace_async_logging()

    trace = mlflow.get_trace(client_span.trace_id)
    assert {s.name for s in trace.data.spans} == {"client-root", "server-handler"}


@contextmanager
def _hide_local_trace(span: LiveSpan) -> Iterator[None]:
    """Hide the trace of an open span from this process, as if the span was in another process."""
    manager = InMemoryTraceManager.get_instance()
    otel_trace_id = span._span.get_span_context().trace_id
    trace = manager._traces.pop(span.trace_id)
    del manager._otel_id_to_mlflow_trace_id[otel_trace_id]
    try:
        yield
    finally:
        manager._traces[span.trace_id] = trace
        manager._otel_id_to_mlflow_trace_id[otel_trace_id] = span.trace_id


@skip_when_testing_trace_sdk
def test_service_in_other_experiment_does_not_take_trace_of_caller():
    service_experiment_id = mlflow.create_experiment("service")
    caller_experiment_id = mlflow.set_experiment("caller").experiment_id
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
        # The root span is still open, so spans of the service would be stored before it.
        with (
            _hide_local_trace(client_span),
            mock.patch("mlflow.tracing.export.mlflow_v3._logger.warning") as warning,
            mlflow.start_run(experiment_id=service_experiment_id),
        ):
            for _ in range(2):
                with set_tracing_context_from_http_request_headers(headers):
                    with mlflow.start_span("server-handler"):
                        pass
                mlflow.flush_trace_async_logging()
    mlflow.flush_trace_async_logging()

    warning.assert_called_once()
    message = warning.call_args.args[0]
    assert f"logged to experiment {service_experiment_id} " in message
    assert f"to experiment {caller_experiment_id}." in message
    trace = mlflow.get_trace(client_span.trace_id)
    assert trace.info.experiment_id == caller_experiment_id
    assert [s.name for s in trace.data.spans] == ["client-root"]


@skip_when_testing_trace_sdk
def test_service_without_batching_stores_spans_of_caller_on_other_server(monkeypatch):
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")
    experiment_id = mlflow.set_experiment("service").experiment_id
    headers = {
        "traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01",
        "tracestate": "mlflow_experiment_id=999",
    }
    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler") as span:
            pass
    mlflow.flush_trace_async_logging()

    trace = mlflow.get_trace(span.trace_id)
    assert trace.info.experiment_id == experiment_id
    assert [s.name for s in trace.data.spans] == ["server-handler"]


@skip_when_testing_trace_sdk
def test_ended_request_is_checked_while_overlapping_request_is_open():
    mlflow.set_experiment("service")
    headers = {
        "traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01",
        "tracestate": "mlflow_experiment_id=999",
    }
    with mock.patch.object(TracingClient, "log_spans", autospec=True) as log_spans:
        with set_tracing_context_from_http_request_headers(headers):
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("ended-request"):
                    pass
            mlflow.flush_trace_async_logging()
    log_spans.assert_not_called()


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("use_batch_processor", [True, False])
def test_caller_that_does_not_send_its_experiment_keeps_its_trace(use_batch_processor, monkeypatch):
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", str(use_batch_processor))
    # Keep the spans in the batch processor's queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")
    mlflow.set_experiment("shared")
    with mlflow.start_span("client-root") as client_span:
        headers = _get_tracing_headers_from_span(client_span)
    assert set(headers) == {"traceparent"}
    mlflow.flush_trace_async_logging()

    with mock.patch("mlflow.tracing.export.mlflow_v3._logger.warning") as warning:
        for _ in range(2):
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("during-request"):
                    pass
                mlflow.flush_trace_async_logging()
                with mlflow.start_span("end-of-request"):
                    pass
            mlflow.flush_trace_async_logging()

    span_names = {s.name for s in mlflow.get_trace(client_span.trace_id).data.spans}
    if use_batch_processor:
        # Spans that are still queued when the request ends could belong to another experiment.
        assert span_names == {"client-root", "during-request"}
        warning.assert_called_once()
        assert "MLFLOW_USE_BATCH_SPAN_PROCESSOR=false" in warning.call_args.args[0]
    else:
        assert span_names == {"client-root", "during-request", "end-of-request"}
        warning.assert_not_called()


@pytest.mark.parametrize("header_case", [str.lower, str.capitalize])
def test_nested_service_forwards_experiment_of_original_caller(header_case):
    caller_experiment_id = mlflow.set_experiment("caller").experiment_id
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
        with _hide_local_trace(client_span):
            mlflow.set_experiment("service")
            headers = {header_case(k): v for k, v in headers.items()}
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("server-handler"):
                    nested_headers = get_tracing_context_headers_for_http_request()
    assert nested_headers["tracestate"] == f"mlflow_experiment_id={caller_experiment_id}"


def test_tracestate_of_other_vendors_is_forwarded():
    headers = {"traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01", "tracestate": "vendor=value"}
    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler"):
            nested_headers = get_tracing_context_headers_for_http_request()
    # The caller didn't send its experiment, so it is unknown to the next service too.
    assert nested_headers["tracestate"] == "vendor=value"


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("run_position", ["inside_span", "after_span"])
@pytest.mark.parametrize("use_batch_processor", [True, False])
def test_run_started_during_remote_request_does_not_split_it(
    run_position, use_batch_processor, monkeypatch
):
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", str(use_batch_processor))
    other_experiment_id = mlflow.create_experiment("other")
    experiment_id = mlflow.set_experiment("shared").experiment_id
    headers = {
        "traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01",
        "tracestate": f"mlflow_experiment_id={experiment_id}",
    }

    def start_run_with_span():
        with mlflow.start_run(experiment_id=other_experiment_id):
            with mlflow.start_span("in-run"):
                pass

    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler") as span:
            if run_position == "inside_span":
                start_run_with_span()
        if run_position == "after_span":
            start_run_with_span()
    mlflow.flush_trace_async_logging()

    trace = mlflow.get_trace(span.trace_id)
    assert trace.info.experiment_id == experiment_id
    assert {s.name for s in trace.data.spans} == {"server-handler", "in-run"}


@skip_when_testing_trace_sdk
def test_remote_spans_resolve_experiment_from_env_once_per_batch_in_export_worker(monkeypatch):
    # Keep the spans in the batch processor's queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")
    mlflow.create_experiment("from-env")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    lookup_threads = []
    get_experiment_by_name = mlflow.MlflowClient.get_experiment_by_name

    def record_thread(self, name):
        lookup_threads.append(threading.current_thread().name)
        return get_experiment_by_name(self, name)

    with mock.patch("mlflow.MlflowClient.get_experiment_by_name", record_thread):
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("server-handler"):
                for i in range(3):
                    with mlflow.start_span(f"child-{i}"):
                        pass
        mlflow.flush_trace_async_logging()

    assert len(lookup_threads) == 1
    assert lookup_threads[0].startswith("MlflowTraceLoggingWorker")
    assert len(mlflow.get_trace(client_span.trace_id).data.spans) == 5


@skip_when_testing_trace_sdk
def test_remote_spans_are_stored_when_export_workers_create_missing_experiment(monkeypatch):
    headers = {"traceparent": f"00-{'ab' * 16}-{'cd' * 8}-01"}
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "missing")
    create_experiment = mlflow.MlflowClient.create_experiment

    def create_slowly(self, name):
        # Give the other export workers time to find no experiment too.
        time.sleep(0.5)
        return create_experiment(self, name)

    with mock.patch("mlflow.MlflowClient.create_experiment", create_slowly):
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("server-handler") as span:
                for i in range(24):
                    with mlflow.start_span(f"child-{i}"):
                        pass
        mlflow.flush_trace_async_logging()

    assert len(mlflow.get_trace(span.trace_id).data.spans) == 25


def test_ended_remote_span_dropped_before_export_is_freed():
    manager = InMemoryTraceManager.get_instance()
    with mlflow.start_span("client-root"):
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    # Drop the span instead of queueing it, as a full batch processor queue does.
    with mock.patch.object(BatchSpanProcessor, "on_end") as on_end:
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("server-handler"):
                pass
        on_end.assert_called_once()
        assert len(manager._ended_remote_spans) == 1
        on_end.reset_mock()
        gc.collect()

    assert len(manager._ended_remote_spans) == 0


@skip_when_testing_trace_sdk
def test_caller_in_other_experiment_does_not_drop_spans_of_other_callers_in_batch(monkeypatch):
    # Keep the spans in the batch processor's queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")
    callers = {}
    for experiment_name in ("other", "service"):
        mlflow.set_experiment(experiment_name)
        with mlflow.start_span("client-root") as client_span:
            headers = get_tracing_context_headers_for_http_request()
        # Without the caller's experiment, the service can't skip the spans itself.
        del headers["tracestate"]
        callers[experiment_name] = (client_span.trace_id, headers)
    mlflow.flush_trace_async_logging()

    # Flush while the requests are open, because later the spans would be skipped.
    (_, other_headers), (_, service_headers) = callers.values()
    with set_tracing_context_from_http_request_headers(other_headers):
        with mlflow.start_span("server-handler"):
            pass
        with set_tracing_context_from_http_request_headers(service_headers):
            with mlflow.start_span("server-handler"):
                pass
            mlflow.flush_trace_async_logging()

    span_names = {
        experiment_name: {s.name for s in mlflow.get_trace(trace_id).data.spans}
        for experiment_name, (trace_id, _) in callers.items()
    }
    assert span_names == {
        "other": {"client-root"},
        "service": {"client-root", "server-handler"},
    }


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("use_batch_processor", [True, False])
def test_overlapping_requests_in_same_remote_trace(
    async_logging_enabled, use_batch_processor, monkeypatch
):
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", str(use_batch_processor))

    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    slow_started = threading.Event()
    fast_finished = threading.Event()

    def handle_slow_request():
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("slow"):
                slow_started.set()
                assert fast_finished.wait(REQUEST_TIMEOUT)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="slow-request") as executor:
        future = executor.submit(handle_slow_request)
        assert slow_started.wait(REQUEST_TIMEOUT)
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("fast"):
                pass
        fast_finished.set()
        future.result()

    with InMemoryTraceManager.get_instance().get_trace(client_span.trace_id) as in_memory_trace:
        assert in_memory_trace is None

    trace = _wait_for_trace(client_span.trace_id, expected_span_count=3)
    assert {s.name for s in trace.data.spans} == {"client-root", "slow", "fast"}


@skip_when_testing_trace_sdk
def test_overlapping_requests_in_same_remote_trace_keep_their_workspaces(async_logging_enabled):
    with mlflow.start_span("client-root"):
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    workspace_by_span_name = {}

    def record_workspace(self, experiment_id, spans):
        for span in spans:
            workspace_by_span_name[span.name] = get_request_workspace()

    first_started = threading.Event()
    second_finished = threading.Event()

    def handle_first_request():
        with ServerWorkspaceContext("team-a"):
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("first"):
                    first_started.set()
                    assert second_finished.wait(REQUEST_TIMEOUT)

    def start_child_without_context(parent):
        mlflow.start_span_no_context("second-child", parent_span=parent).end()

    with (
        mock.patch("mlflow.tracing.client.TracingClient.log_spans", record_workspace),
        ThreadPoolExecutor(max_workers=2, thread_name_prefix="workspace-request") as executor,
    ):
        future = executor.submit(handle_first_request)
        assert first_started.wait(REQUEST_TIMEOUT)
        try:
            with ServerWorkspaceContext("team-b"):
                with set_tracing_context_from_http_request_headers(headers):
                    with mlflow.start_span("second") as second:
                        executor.submit(start_child_without_context, second).result()
        finally:
            second_finished.set()
        future.result()
        mlflow.flush_trace_async_logging()

    assert workspace_by_span_name == {
        "first": "team-a",
        "second": "team-b",
        "second-child": "team-b",
    }


@skip_when_testing_trace_sdk
def test_remote_trace_registered_again_after_eviction_outlives_original_context():
    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    original_started = threading.Event()
    trace_registered_again = threading.Event()

    def handle_original_request():
        with set_tracing_context_from_http_request_headers(headers):
            original_started.set()
            assert trace_registered_again.wait(REQUEST_TIMEOUT)

    trace_manager = InMemoryTraceManager.get_instance()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="original-request") as executor:
        future = executor.submit(handle_original_request)
        assert original_started.wait(REQUEST_TIMEOUT)
        # Simulate the trace cache evicting the trace due to its TTL or maximum size.
        del trace_manager._traces[client_span.trace_id]
        with set_tracing_context_from_http_request_headers(headers):
            trace_registered_again.set()
            future.result()
            with mlflow.start_span("later"):
                pass

    with trace_manager.get_trace(client_span.trace_id) as in_memory_trace:
        assert in_memory_trace is None

    trace = _wait_for_trace(client_span.trace_id, expected_span_count=2)
    assert {s.name for s in trace.data.spans} == {"client-root", "later"}


@skip_when_testing_trace_sdk
def test_remote_span_attachments_are_uploaded(async_logging_enabled):
    with mlflow.start_span("client-root") as client_span:
        client_span.set_inputs({
            "image": Attachment(content_type="image/png", content_bytes=b"client image")
        })
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()

    # The client trace is no longer in memory, so the server side registers a remote trace,
    # the same as in a separate process.
    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler") as server_span:
            server_span.set_inputs({
                "image": Attachment(content_type="image/png", content_bytes=b"server image")
            })

    trace = _wait_for_trace(client_span.trace_id, expected_span_count=2)
    artifact_repo = TracingClient()._get_artifact_repo_for_trace(trace.info)
    stored_attachments = {
        span.name: artifact_repo.download_trace_attachment(
            Attachment.parse_ref(span.inputs["image"])["attachment_id"]
        )
        for span in trace.data.spans
    }
    assert stored_attachments == {
        "client-root": b"client image",
        "server-handler": b"server image",
    }
