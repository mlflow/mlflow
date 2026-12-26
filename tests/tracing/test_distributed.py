import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from unittest import mock

import pytest
import requests

import mlflow
from mlflow.tracing.attachments import Attachment
from mlflow.tracing.client import TracingClient
from mlflow.tracing.distributed import (
    _get_tracing_headers_from_span,
    get_tracing_context_headers_for_http_request,
    set_tracing_context_from_http_request_headers,
)
from mlflow.tracing.provider import _get_trace_exporter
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
@pytest.mark.parametrize("header_case", [str.lower, str.capitalize])
def test_remote_span_exported_first_is_logged_to_caller_experiment(header_case):
    caller_experiment_id = mlflow.create_experiment("caller")
    client_span = mlflow.start_span_no_context("client-root", experiment_id=caller_experiment_id)
    headers = _get_tracing_headers_from_span(client_span)

    # Hide the caller's trace while the service runs, as if they were in separate processes.
    trace_manager = InMemoryTraceManager.get_instance()
    caller_trace = trace_manager._traces.pop(client_span.trace_id)
    with set_tracing_context_from_http_request_headers({
        header_case(k): v for k, v in headers.items()
    }):
        with mlflow.start_span("server-handler"):
            # The next service must also receive the experiment of the original caller.
            nested_headers = get_tracing_context_headers_for_http_request()
    assert nested_headers["tracestate"] == headers["tracestate"]
    mlflow.flush_trace_async_logging()
    trace_info = TracingClient().get_trace_info(client_span.trace_id)
    assert trace_info.experiment_id == caller_experiment_id

    trace_manager._traces[client_span.trace_id] = caller_trace
    otel_trace_id = client_span._span.get_span_context().trace_id
    trace_manager._otel_id_to_mlflow_trace_id[otel_trace_id] = client_span.trace_id
    client_span.end()

    trace = _wait_for_trace(client_span.trace_id, expected_span_count=2)
    assert trace.info.experiment_id == caller_experiment_id
    assert {s.name for s in trace.data.spans} == {"client-root", "server-handler"}


@pytest.mark.parametrize("caller_tracking_uri", ["http://caller:5000", "sqlite:///caller.db"])
def test_nested_service_forwards_tracking_server_of_original_caller(caller_tracking_uri):
    client_span = mlflow.start_span_no_context("client-root", experiment_id="0")
    with mock.patch("mlflow.get_tracking_uri", return_value=caller_tracking_uri):
        headers = _get_tracing_headers_from_span(client_span)
    InMemoryTraceManager.get_instance().pop_trace(client_span._span.get_span_context().trace_id)

    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler"):
            with mock.patch("mlflow.get_tracking_uri", return_value="http://service:5000"):
                nested_headers = get_tracing_context_headers_for_http_request()

    assert "mlflow_experiment_id=0" in headers["tracestate"]
    assert ("mlflow_tracking_server" in headers["tracestate"]) is caller_tracking_uri.startswith(
        "http"
    )
    assert nested_headers["tracestate"] == headers["tracestate"]


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("caller_sends_experiment", [True, False])
def test_cross_experiment_call_keeps_spans_of_other_traces_in_batch(
    caller_sends_experiment, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    # Keep the caller's spans in the batch processor queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")
    caller_experiment_id = mlflow.create_experiment("caller")
    service_experiment_id = mlflow.create_experiment("service")
    trace_manager = InMemoryTraceManager.get_instance()

    def call_service(service_experiment_id, send_experiment):
        client_span = mlflow.start_span_no_context(
            "client-root", experiment_id=caller_experiment_id
        )
        headers = _get_tracing_headers_from_span(client_span)
        if not send_experiment:
            del headers["tracestate"]
        # Hide the caller's trace while the service runs, as if they were in separate processes.
        caller_trace = trace_manager._traces.pop(client_span.trace_id)
        with monkeypatch.context() as m:
            m.setenv("MLFLOW_EXPERIMENT_ID", service_experiment_id)
            with set_tracing_context_from_http_request_headers(headers):
                with mlflow.start_span("server-handler"):
                    pass
            # Store the remote span first, without flushing the caller's spans from the batch.
            _get_trace_exporter()._async_queue.flush()
        trace_manager._traces[client_span.trace_id] = caller_trace
        otel_trace_id = client_span._span.get_span_context().trace_id
        trace_manager._otel_id_to_mlflow_trace_id[otel_trace_id] = client_span.trace_id
        client_span.end()
        return client_span.trace_id

    same_experiment_trace_id = call_service(caller_experiment_id, send_experiment=True)
    cross_experiment_trace_id = call_service(service_experiment_id, caller_sends_experiment)
    mlflow.flush_trace_async_logging()

    trace = _wait_for_trace(same_experiment_trace_id, expected_span_count=2)
    assert trace.info.experiment_id == caller_experiment_id
    assert {s.name for s in trace.data.spans} == {"client-root", "server-handler"}

    trace_info = TracingClient().get_trace_info(cross_experiment_trace_id)
    if caller_sends_experiment:
        assert trace_info.experiment_id == caller_experiment_id
        _wait_for_trace(cross_experiment_trace_id, expected_span_count=2)
    else:
        assert trace_info.experiment_id == service_experiment_id


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("caller_sends_experiment", [True, False])
def test_remote_span_does_not_resolve_experiment_on_request_thread(
    caller_sends_experiment, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    experiment_id = mlflow.create_experiment("from-env")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "from-env")

    with mlflow.start_span("client-root") as client_span:
        headers = get_tracing_context_headers_for_http_request()
    mlflow.flush_trace_async_logging()
    if not caller_sends_experiment:
        del headers["tracestate"]

    lookup_threads = []
    get_experiment_by_name = mlflow.MlflowClient.get_experiment_by_name

    def record_thread(self, name):
        lookup_threads.append(threading.current_thread())
        return get_experiment_by_name(self, name)

    with mock.patch("mlflow.MlflowClient.get_experiment_by_name", record_thread):
        with set_tracing_context_from_http_request_headers(headers):
            with mlflow.start_span("server-handler"):
                pass
        mlflow.flush_trace_async_logging()

    assert threading.current_thread() not in lookup_threads
    assert bool(lookup_threads) is not caller_sends_experiment
    trace = _wait_for_trace(client_span.trace_id, expected_span_count=2)
    assert trace.info.experiment_id == experiment_id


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
def test_remote_span_export_keeps_queued_spans_of_deferred_local_trace(monkeypatch):
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "true")
    # Keep ended spans in the batch processor queue until the explicit flush.
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_INTERVAL_MILLIS", "600000")

    with mlflow.start_span("client-root"):
        headers = get_tracing_context_headers_for_http_request()

    with mlflow.start_span("local-root") as local_root:
        background_child = mlflow.start_span_no_context("background", parent_span=local_root)
    # Export the root while its child is still running, which defers the trace export.
    mlflow.flush_trace_async_logging()
    background_child.end()

    with set_tracing_context_from_http_request_headers(headers):
        with mlflow.start_span("server-handler"):
            pass

    trace = _wait_for_trace(local_root.trace_id, expected_span_count=2)
    assert {s.name for s in trace.data.spans} == {"local-root", "background"}
    with InMemoryTraceManager.get_instance().get_trace(local_root.trace_id) as in_memory_trace:
        assert in_memory_trace is None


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
