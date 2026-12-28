import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
from google.protobuf.json_format import ParseDict

import mlflow
from mlflow.entities import LiveSpan
from mlflow.entities.model_registry import PromptVersion
from mlflow.entities.span_event import SpanEvent
from mlflow.entities.trace import Trace
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import MlflowExperimentLocation
from mlflow.exceptions import MlflowException, MlflowNotImplementedException, RestException
from mlflow.protos import service_pb2 as pb
from mlflow.protos.databricks_pb2 import (
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    UNAUTHENTICATED,
)
from mlflow.tracing.constant import (
    SpanAttributeKey,
    SpansLocation,
    TraceMetadataKey,
    TraceSizeStatsKey,
    TraceTagKey,
)
from mlflow.tracing.export.mlflow_v3 import MlflowV3SpanExporter, _is_auth_failure
from mlflow.tracing.provider import _get_trace_exporter
from mlflow.tracing.trace_manager import InMemoryTraceManager
from mlflow.tracing.utils import generate_trace_id_v3

from tests.tracing.helper import create_mock_otel_span, create_test_trace_info

_EXPERIMENT_ID = "dummy-experiment-id"


@pytest.mark.parametrize(
    "error",
    [
        NotImplementedError(),
        MlflowNotImplementedException(),
        RestException({"error_code": "NOT_IMPLEMENTED", "message": "Span logging unavailable"}),
        RestException({
            "error_code": "INTERNAL_ERROR",
            "message": "REST OTLP span logging is not supported",
        }),
    ],
)
def test_unsupported_span_logging_disables_incremental_export(error):
    exporter = MlflowV3SpanExporter()
    with mock.patch.object(exporter._client, "log_spans", side_effect=error) as log_spans:
        exporter._log_spans("1", [])
    log_spans.assert_called_once_with("1", [])
    assert exporter._store_supports_log_spans is False


@pytest.mark.parametrize("error_code", ["INTERNAL_ERROR", "PERMISSION_DENIED"])
def test_other_rest_errors_do_not_disable_incremental_export(error_code):
    exporter = MlflowV3SpanExporter()
    error = RestException({"error_code": error_code, "message": "Span logging failed"})
    with mock.patch.object(exporter._client, "log_spans", side_effect=error) as log_spans:
        exporter._log_spans("1", [])
    log_spans.assert_called_once_with("1", [])
    assert exporter._store_supports_log_spans is True


def join_thread_by_name_prefix(prefix: str, timeout: float = 5.0):
    """Join thread by name prefix to avoid time.sleep in tests."""
    for thread in threading.enumerate():
        if thread != threading.main_thread() and thread.name.startswith(prefix):
            thread.join(timeout=timeout)


@mlflow.trace
def _predict(x: str) -> str:
    with mlflow.start_span(name="child") as child_span:
        child_span.set_inputs("dummy")
        child_span.add_event(SpanEvent(name="child_event", attributes={"attr1": "val1"}))
    mlflow.update_current_trace(tags={"foo": "bar"})
    return x + "!"


def _flush_async_logging():
    exporter = _get_trace_exporter()
    assert hasattr(exporter, "_async_queue"), "Async queue is not initialized"
    exporter._async_queue.flush(terminate=True)


# Set a test timeout of 20 seconds to catch excessive delays due to request retry loops,
# e.g. when checking the MLflow server version
@pytest.mark.timeout(20)
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
def test_export(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))
    # Disable batch span processor — this test verifies exporter-level async logging
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    trace_info = None

    def mock_response(credentials, path, method, trace_json, *args, **kwargs):
        nonlocal trace_info
        trace_dict = json.loads(trace_json)
        trace_proto = ParseDict(trace_dict["trace"], pb.Trace())
        trace_info_proto = ParseDict(trace_dict["trace"]["trace_info"], pb.TraceInfoV3())
        trace_info = TraceInfo.from_proto(trace_info_proto)
        return pb.StartTraceV3.Response(trace=trace_proto)

    with (
        mock.patch(
            "mlflow.store.tracking.rest_store.call_endpoint", side_effect=mock_response
        ) as mock_call_endpoint,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch("mlflow.tracing.client.TracingClient._upload_attachments", return_value=None),
    ):
        _predict("hello")

        if is_async:
            _flush_async_logging()

    # Verify client methods were called correctly
    mock_call_endpoint.assert_called_once()
    mock_upload_trace_data.assert_called_once()

    # Access the trace that was passed to _start_trace
    endpoint = mock_call_endpoint.call_args.args[1]
    assert endpoint == "/api/3.0/mlflow/traces"
    trace_data = mock_upload_trace_data.call_args.args[1]

    # Basic validation of the trace object
    assert trace_info.trace_id is not None

    # Validate the size stats metadata
    # Using pop() to exclude the size of these fields when computing the expected size
    size_stats = json.loads(trace_info.trace_metadata.pop(TraceMetadataKey.SIZE_STATS))
    size_bytes = int(trace_info.trace_metadata.pop(TraceMetadataKey.SIZE_BYTES))

    # The total size of the trace should much with the size of the trace object
    expected_size_bytes = len(Trace(info=trace_info, data=trace_data).to_json().encode("utf-8"))

    assert size_bytes == expected_size_bytes
    assert size_stats[TraceSizeStatsKey.TOTAL_SIZE_BYTES] == expected_size_bytes
    assert size_stats[TraceSizeStatsKey.NUM_SPANS] == 2
    assert size_stats[TraceSizeStatsKey.MAX_SPAN_SIZE_BYTES] > 0

    # Verify percentile stats are included
    assert TraceSizeStatsKey.P25_SPAN_SIZE_BYTES in size_stats
    assert TraceSizeStatsKey.P50_SPAN_SIZE_BYTES in size_stats
    assert TraceSizeStatsKey.P75_SPAN_SIZE_BYTES in size_stats

    # Verify percentiles are valid integers
    assert isinstance(size_stats[TraceSizeStatsKey.P25_SPAN_SIZE_BYTES], int)
    assert isinstance(size_stats[TraceSizeStatsKey.P50_SPAN_SIZE_BYTES], int)
    assert isinstance(size_stats[TraceSizeStatsKey.P75_SPAN_SIZE_BYTES], int)

    # Verify percentile ordering: P25 <= P50 <= P75 <= max
    assert (
        size_stats[TraceSizeStatsKey.P25_SPAN_SIZE_BYTES]
        <= size_stats[TraceSizeStatsKey.P50_SPAN_SIZE_BYTES]
    )
    assert (
        size_stats[TraceSizeStatsKey.P50_SPAN_SIZE_BYTES]
        <= size_stats[TraceSizeStatsKey.P75_SPAN_SIZE_BYTES]
    )
    assert (
        size_stats[TraceSizeStatsKey.P75_SPAN_SIZE_BYTES]
        <= size_stats[TraceSizeStatsKey.MAX_SPAN_SIZE_BYTES]
    )

    # Validate the data was passed to upload_trace_data
    call_args = mock_upload_trace_data.call_args
    assert isinstance(call_args.args[0], TraceInfo)
    assert call_args.args[0].trace_id == trace_info.trace_id

    # We don't need to validate the exact JSON structure anymore since
    # we're testing the client methods directly, not the HTTP request

    # Last active trace ID should be set
    assert mlflow.get_last_active_trace_id() is not None


def test_export_preserves_skill_link_attributes(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    mlflow.set_tracking_uri("http://localhost:5000")

    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=54321,
        span_id=1,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)
    span.link_skill(
        name="code-review",
        version=3,
        workspace="team-a",
        organization="acme",
    )

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_manager.register_trace(otel_span.context.trace_id, trace_info)
    trace_manager.register_span(span)

    with (
        mock.patch("mlflow.tracing.client.TracingClient.log_spans") as mock_log_spans,
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace", return_value=trace_info
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data"
        ) as mock_upload_trace_data,
    ):
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

    mock_start_trace.assert_called_once()
    mock_upload_trace_data.assert_called_once()
    mock_log_spans.assert_called_once()
    exported_span = mock_log_spans.call_args.args[1][0]
    assert exported_span.get_attribute(SpanAttributeKey.SKILL_NAME) == "code-review"
    assert exported_span.get_attribute(SpanAttributeKey.SKILL_VERSION) == 3
    assert exported_span.get_attribute(SpanAttributeKey.SKILL_WORKSPACE) == "team-a"
    assert exported_span.get_attribute(SpanAttributeKey.SKILL_ORGANIZATION) == "acme"
    assert exported_span.get_attribute(SpanAttributeKey.SKILL_ROLE) == "activation"


@pytest.mark.timeout(20)
def test_export_with_batch_span_processor(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "true")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    trace_info = None

    def mock_response(credentials, path, method, trace_json, *args, **kwargs):
        nonlocal trace_info
        trace_dict = json.loads(trace_json)
        trace_proto = ParseDict(trace_dict["trace"], pb.Trace())
        trace_info_proto = ParseDict(trace_dict["trace"]["trace_info"], pb.TraceInfoV3())
        trace_info = TraceInfo.from_proto(trace_info_proto)
        return pb.StartTraceV3.Response(trace=trace_proto)

    with (
        mock.patch(
            "mlflow.store.tracking.rest_store.call_endpoint", side_effect=mock_response
        ) as mock_call_endpoint,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch("mlflow.tracing.client.TracingClient._upload_attachments", return_value=None),
    ):
        _predict("hello")

        # Flush the batch processor and async queue to ensure spans are exported
        mlflow.flush_trace_async_logging(terminate=True)

    # Verify the trace was exported through the batch processor pipeline
    mock_call_endpoint.assert_called_once()
    mock_upload_trace_data.assert_called_once()

    assert trace_info is not None
    assert trace_info.trace_id is not None
    assert mlflow.get_last_active_trace_id() is not None


def test_async_logging_disabled_in_databricks_notebook(monkeypatch):
    with mock.patch("mlflow.tracing.export.mlflow_v3.is_in_databricks_notebook", return_value=True):
        monkeypatch.delenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", raising=False)
        exporter = MlflowV3SpanExporter()
        assert not exporter._is_async_enabled

        # If the env var is set explicitly, we should respect that
        monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")
        exporter = MlflowV3SpanExporter()
        assert exporter._is_async_enabled


@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
def test_export_catch_failure(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))
    # Disable batch span processor — this test verifies exporter-level async logging
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    response = mock.MagicMock()
    response.status_code = 500
    response.text = "Failed to export trace"

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=Exception("Failed to start trace"),
        ),
        mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
    ):
        _predict("hello")

        if is_async:
            _flush_async_logging()

    mock_logger.warning.assert_called()
    warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
    assert any("Failed to start trace" in msg for msg in warning_calls)


def test_export_catch_failure_with_batch_span_processor(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "true")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=Exception("Failed to start trace"),
        ),
        mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
    ):
        _predict("hello")

        # Flush batch processor to ensure the export (and failure) is processed
        mlflow.flush_trace_async_logging(terminate=True)

    # Verify the failure was logged, not raised
    mock_logger.warning.assert_called()
    warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
    assert any("Failed to start trace" in msg for msg in warning_calls)


@pytest.mark.timeout(20)
@pytest.mark.parametrize("is_async", [True, False])
def test_export_auth_failure_logged_as_error(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))
    # Disable batch span processor — this test verifies exporter-level async logging
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=MlflowException("Unauthorized", error_code=UNAUTHENTICATED),
        ),
        mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
    ):
        _predict("hello")

        if is_async:
            _flush_async_logging()

    # An auth-class failure is logged at ERROR with a re-auth hint, not swallowed at WARNING.
    mock_logger.error.assert_called()
    error_msgs = [call[0][0] for call in mock_logger.error.call_args_list]
    assert any("authentication error" in msg and "NOT saved" in msg for msg in error_msgs)


@pytest.mark.parametrize(
    ("exc", "expected_auth"),
    [
        # A rejected credential is identified by its structured HTTP status code.
        (MlflowException("nope", error_code=UNAUTHENTICATED), True),
        (MlflowException("nope", error_code=PERMISSION_DENIED), True),
        # A status-like number inside an unrelated message is not an auth failure.
        (
            MlflowException(
                "No Experiment with id=403 exists",
                error_code=RESOURCE_DOES_NOT_EXIST,
            ),
            False,
        ),
        # A plain Exception (not MlflowException) with an auth-like string is not detected.
        (Exception("RESOURCE_DOES_NOT_EXIST: No Experiment with id=401 exists"), False),
        (Exception("default auth: cannot configure default credentials, token refresh"), False),
        (Exception("Invalid access token"), False),
    ],
)
def test_is_auth_failure_uses_error_codes_not_bare_numbers(exc, expected_auth):
    assert _is_auth_failure(exc) is expected_auth


@pytest.mark.timeout(20)
@pytest.mark.parametrize("is_async", [True, False])
def test_export_error_names_tracking_uri_and_profile(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")
    monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "myworkspace")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    # A structured 401 Unauthorized is detected as an auth failure (ERROR) and the
    # message names the profile so the user can see which credential was attempted.
    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=MlflowException("Unauthorized", error_code=UNAUTHENTICATED),
        ),
        mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
    ):
        _predict("hello")

        if is_async:
            _flush_async_logging()

    mock_logger.error.assert_called()
    error_msgs = [call[0][0] for call in mock_logger.error.call_args_list]
    assert any("authentication error" in msg and "NOT saved" in msg for msg in error_msgs)
    assert any("profile: 'myworkspace'" in msg for msg in error_msgs)


def test_log_trace_does_not_raise_on_malformed_tracking_uri(monkeypatch):
    """Regression test for issue #24689.

    ``_get_profile_from_uri`` calls ``get_db_info_from_uri``, which raises
    ``MlflowException`` for malformed Databricks URIs (e.g. a single-slash
    ``databricks:/host``).  That call lives inside the ``_log_trace`` exception
    handler, so a secondary raise here would violate the best-effort tracing
    contract.  The handler must log and return without propagating.
    """
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    # A single-slash Databricks URI is valid enough for is_databricks_uri() to
    # return True, but get_db_info_from_uri() raises MlflowException on it
    # because the netloc is empty.
    malformed_uri = "databricks:/single-slash-malformed"
    exporter = MlflowV3SpanExporter(tracking_uri=malformed_uri)

    # Create a minimal fake Trace to drive _log_trace.
    trace_info = create_test_trace_info("test-trace-123", experiment_id=_EXPERIMENT_ID)
    from mlflow.entities.trace_data import TraceData

    fake_trace = mock.MagicMock()
    fake_trace.info = trace_info
    fake_trace.data = TraceData()

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=MlflowException("Unauthorized", error_code=UNAUTHENTICATED),
        ),
        mock.patch("mlflow.tracing.export.mlflow_v3._logger") as mock_logger,
    ):
        # Must not raise, even though the tracking URI is malformed
        exporter._log_trace(fake_trace, prompts=[], workspace=None)

    # The auth failure should be logged at ERROR, not raised
    mock_logger.error.assert_called()
    error_msgs = [call[0][0] for call in mock_logger.error.call_args_list]
    assert any("authentication error" in msg and "NOT saved" in msg for msg in error_msgs)


@pytest.mark.skipif(os.name == "nt", reason="Flaky on Windows")
def test_async_bulk_export(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")
    monkeypatch.setenv("MLFLOW_ASYNC_TRACE_LOGGING_MAX_QUEUE_SIZE", "1000")
    # Disable batch span processor — this test verifies exporter-level async logging
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=0))

    # Create a mock function that simulates delay
    def _mock_client_method(*args, **kwargs):
        # Simulate a slow response
        time.sleep(0.1)
        mock_trace = mock.MagicMock()
        mock_trace.info = mock.MagicMock()
        return mock_trace

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace", side_effect=_mock_client_method
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
    ):
        # Log many traces
        start_time = time.time()
        with ThreadPoolExecutor(
            max_workers=10, thread_name_prefix="test-mlflow-v3-exporter"
        ) as executor:
            for _ in range(100):
                executor.submit(_predict, "hello")

        # Trace logging should not block the main thread
        assert time.time() - start_time < 5

        _flush_async_logging()

    # Verify the client methods were called the expected number of times
    assert mock_start_trace.call_count == 100
    assert mock_upload_trace_data.call_count == 100


@pytest.mark.skipif(os.name == "nt", reason="Flaky on Windows")
def test_async_bulk_export_with_batch_span_processor(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "True")
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "true")

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=0))

    def _mock_client_method(*args, **kwargs):
        time.sleep(0.1)
        mock_trace = mock.MagicMock()
        mock_trace.info = mock.MagicMock()
        return mock_trace

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace", side_effect=_mock_client_method
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
    ):
        # Log many traces concurrently
        start_time = time.time()
        with ThreadPoolExecutor(
            max_workers=10, thread_name_prefix="test-mlflow-v3-exporter-batch"
        ) as executor:
            for _ in range(100):
                executor.submit(_predict, "hello")

        # Trace logging should not block the main thread
        assert time.time() - start_time < 5

        # Flush batch processor and async queue
        mlflow.flush_trace_async_logging(terminate=True)

    # Verify all traces were exported
    assert mock_start_trace.call_count == 100
    assert mock_upload_trace_data.call_count == 100


@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
def test_prompt_linking_in_mlflow_v3_exporter(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    # Capture prompt linking calls
    captured_prompts = None
    captured_trace_id = None

    def mock_link_prompt_versions_to_trace(trace_id, prompts):
        nonlocal captured_prompts, captured_trace_id
        captured_prompts = prompts
        captured_trace_id = trace_id

    # Mock the prompt linking method and other client methods
    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch(
            "mlflow.tracing.client.TracingClient.link_prompt_versions_to_trace",
            side_effect=mock_link_prompt_versions_to_trace,
        ) as mock_link_prompts,
    ):
        # Create test prompt versions
        prompt1 = PromptVersion(
            name="test_prompt_1",
            version=1,
            template="Hello, {{name}}!",
            commit_message="Test prompt 1",
            creation_timestamp=123456789,
        )
        prompt2 = PromptVersion(
            name="test_prompt_2",
            version=2,
            template="Goodbye, {{name}}!",
            commit_message="Test prompt 2",
            creation_timestamp=123456790,
        )

        # Create a mock OTEL span and trace
        now_ns = int(time.time() * 1e9)
        otel_span = create_mock_otel_span(
            name="root",
            trace_id=12345,
            span_id=1,
            parent_id=None,
            start_time=now_ns - 1_000_000,
            end_time=now_ns,
        )
        trace_id = generate_trace_id_v3(otel_span)
        span = LiveSpan(otel_span, trace_id)

        # Register the trace and spans
        trace_manager = InMemoryTraceManager.get_instance()
        trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
        trace_manager.register_trace(otel_span.context.trace_id, trace_info)
        trace_manager.register_span(span)

        # Register prompts to the trace
        trace_manager.register_prompt(trace_id, prompt1)
        trace_manager.register_prompt(trace_id, prompt2)

        # Create and use the exporter
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

        if is_async:
            # For async tests, we need to flush the specific exporter's queue
            exporter._async_queue.flush(terminate=True)

        # Wait for any prompt linking threads to complete
        join_thread_by_name_prefix("link_prompts_from_exporter")

    # Verify that trace info contains the linked prompts tags
    tag_value = trace_info.tags.get(TraceTagKey.LINKED_PROMPTS)
    assert tag_value is not None
    tag_value = json.loads(tag_value)
    assert len(tag_value) == 2
    assert tag_value[0]["name"] == "test_prompt_1"
    assert tag_value[0]["version"] == "1"
    assert tag_value[1]["name"] == "test_prompt_2"
    assert tag_value[1]["version"] == "2"

    # Verify that prompt linking was called
    mock_link_prompts.assert_called_once()
    assert captured_prompts is not None, "Prompts were not passed to link method"
    assert len(captured_prompts) == 2, f"Expected 2 prompts, got {len(captured_prompts)}"

    # Verify prompt details
    prompt_names = {p.name for p in captured_prompts}
    assert prompt_names == {"test_prompt_1", "test_prompt_2"}

    # Verify the trace ID matches
    assert captured_trace_id == trace_id

    # Verify other client methods were also called
    mock_start_trace.assert_called_once()
    mock_upload_trace_data.assert_called_once()


@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
def test_prompt_linking_with_empty_prompts_mlflow_v3(is_async, monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(is_async))

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    # Capture prompt linking calls
    captured_prompts = None
    captured_trace_id = None

    def mock_link_prompt_versions_to_trace(trace_id, prompts):
        nonlocal captured_prompts, captured_trace_id
        captured_prompts = prompts
        captured_trace_id = trace_id

    # Mock the client methods
    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            return_value=mock.MagicMock(trace_id="test-trace-id"),
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch(
            "mlflow.tracing.client.TracingClient.link_prompt_versions_to_trace",
            side_effect=mock_link_prompt_versions_to_trace,
        ) as mock_link_prompts,
    ):
        # Create a mock OTEL span and trace (no prompts added)
        now_ns = int(time.time() * 1e9)
        otel_span = create_mock_otel_span(
            name="root",
            trace_id=12345,
            span_id=1,
            parent_id=None,
            start_time=now_ns - 1_000_000,
            end_time=now_ns,
        )
        trace_id = generate_trace_id_v3(otel_span)
        span = LiveSpan(otel_span, trace_id)

        # Register the trace and spans (but no prompts)
        trace_manager = InMemoryTraceManager.get_instance()
        trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
        trace_manager.register_trace(otel_span.context.trace_id, trace_info)
        trace_manager.register_span(span)

        # Create and use the exporter
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

        if is_async:
            # For async tests, we need to flush the specific exporter's queue
            exporter._async_queue.flush(terminate=True)

        # Wait for any prompt linking threads to complete
        join_thread_by_name_prefix("link_prompts_from_exporter")

    # Verify that prompt linking was NOT called for empty prompts (this is correct behavior)
    mock_link_prompts.assert_not_called()
    # Since no prompts were passed, no thread was started and no call was made
    assert captured_trace_id is None  # No linking occurred, so trace_id was never captured

    # Verify other client methods were also called
    mock_start_trace.assert_called_once()
    mock_upload_trace_data.assert_called_once()


def test_prompt_linking_error_handling_mlflow_v3(monkeypatch):
    monkeypatch.setenv("DATABRICKS_HOST", "dummy-host")
    monkeypatch.setenv("DATABRICKS_TOKEN", "dummy-token")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "False")  # Use sync for easier testing

    mlflow.set_tracking_uri("databricks")
    mlflow.tracing.set_destination(MlflowExperimentLocation(experiment_id=_EXPERIMENT_ID))

    # Mock the client methods with prompt linking failing
    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            return_value=mock.MagicMock(trace_id="test-trace-id"),
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch(
            "mlflow.tracing.client.TracingClient.link_prompt_versions_to_trace",
            side_effect=Exception("Prompt linking failed"),
        ) as mock_link_prompts,
        mock.patch("mlflow.tracing.export.utils._logger") as mock_logger,
    ):
        # Create a mock OTEL span and trace with a prompt
        now_ns = int(time.time() * 1e9)
        otel_span = create_mock_otel_span(
            name="root",
            trace_id=12345,
            span_id=1,
            parent_id=None,
            start_time=now_ns - 1_000_000,
            end_time=now_ns,
        )
        trace_id = generate_trace_id_v3(otel_span)
        span = LiveSpan(otel_span, trace_id)

        # Create a test prompt
        prompt = PromptVersion(
            name="test_prompt",
            version=1,
            template="Hello, {{name}}!",
            commit_message="Test prompt",
            creation_timestamp=123456789,
        )

        # Register the trace, span, and prompt
        trace_manager = InMemoryTraceManager.get_instance()
        trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
        trace_manager.register_trace(otel_span.context.trace_id, trace_info)
        trace_manager.register_span(span)
        trace_manager.register_prompt(trace_id, prompt)

        # Create and use the exporter
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

        # Wait for any prompt linking threads to complete so the error can be caught
        join_thread_by_name_prefix("link_prompts_from_exporter")

    # Verify that prompt linking was attempted but failed
    mock_link_prompts.assert_called_once()

    # Verify other client methods were still called
    # (trace export should succeed despite prompt linking failure)
    mock_start_trace.assert_called_once()
    mock_upload_trace_data.assert_called_once()

    # Verify that the error was logged but didn't crash the export
    mock_logger.warning.assert_called()
    warning_calls = [call[0][0] for call in mock_logger.warning.call_args_list]
    assert any("Prompt linking failed" in msg for msg in warning_calls)


def test_no_log_spans_to_artifacts_if_stored_in_tracking_store(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    # Create a mock OTEL span and trace
    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=12345,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    # Register the trace and spans
    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_info.tags[TraceTagKey.SPANS_LOCATION] = SpansLocation.TRACKING_STORE.value
    trace_manager.register_trace(otel_span.context.trace_id, trace_info)
    trace_manager.register_span(span)

    mlflow.flush_trace_async_logging()

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            return_value=trace_info,
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
    ):
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])
        mock_upload_trace_data.assert_not_called()
        mock_start_trace.assert_called_once()


def test_batch_write_skipped_when_store_unsupported(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=66666,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_manager.register_trace(otel_span.context.trace_id, trace_info)
    trace_manager.register_span(span)

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            return_value=trace_info,
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch("mlflow.tracing.client.TracingClient.log_spans") as mock_log_spans,
    ):
        exporter = MlflowV3SpanExporter()
        exporter._store_supports_log_spans = False
        exporter.export([otel_span])

        mock_start_trace.assert_called_once()
        # log_spans should NOT be called when store doesn't support it
        mock_log_spans.assert_not_called()
        # Artifact upload should still happen as fallback
        mock_upload_trace_data.assert_called_once()


def test_deferred_root_span_export(monkeypatch):
    """
    Regression test for background-thread span race with BatchSpanProcessor.

    When BSP flushes a batch containing the root span while a background-thread child span
    is still open, the root span must be deferred until the child ends (arrives in a later
    batch). Only then should pop_trace() be called and the full trace exported.
    """
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

    now_ns = int(time.time() * 1e9)
    otel_trace_id = 77777

    # Root span: already ended.
    root_otel_span = create_mock_otel_span(
        name="root",
        trace_id=otel_trace_id,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 2_000_000,
        end_time=now_ns - 1_000_000,
    )
    # Child span: still open (end_time=None) simulating an in-flight background thread.
    child_otel_span_open = create_mock_otel_span(
        name="child",
        trace_id=otel_trace_id,
        span_id=2,
        parent_id=1,
        start_time=now_ns - 2_000_000,
        end_time=None,
    )
    # Same child span, now ended — arrives in the second batch.
    child_otel_span_closed = create_mock_otel_span(
        name="child",
        trace_id=otel_trace_id,
        span_id=2,
        parent_id=1,
        start_time=now_ns - 2_000_000,
        end_time=now_ns,
    )

    trace_id = generate_trace_id_v3(root_otel_span)
    root_live_span = LiveSpan(root_otel_span, trace_id)
    child_live_span = LiveSpan(child_otel_span_open, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_manager.register_trace(otel_trace_id, trace_info)
    trace_manager.register_span(root_live_span)
    trace_manager.register_span(child_live_span)

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            return_value=trace_info,
        ) as mock_start_trace,
        mock.patch(
            "mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None
        ) as mock_upload_trace_data,
        mock.patch("mlflow.tracing.client.TracingClient.log_spans", return_value=None),
    ):
        exporter = MlflowV3SpanExporter()

        # Batch 1: root span ends, but child is still open → root must be deferred.
        exporter.export([root_otel_span, child_otel_span_open])
        mock_start_trace.assert_not_called()

        # Simulate the child span ending: update end_time on the live span so
        # has_open_spans() returns False for this trace.
        child_live_span._span._end_time = now_ns

        # Batch 2: child span (now closed) arrives → deferred root should flush.
        exporter.export([child_otel_span_closed])
        mock_start_trace.assert_called_once()
        mock_upload_trace_data.assert_called_once()


class _ContentionSignalingLock:
    def __init__(self, on_contention):
        self._lock = threading.Lock()
        self._on_contention = on_contention

    def __enter__(self):
        if not self._lock.acquire(blocking=False):
            self._on_contention()
            self._lock.acquire()

    def __exit__(self, *exc_info):
        self._lock.release()


@pytest.mark.parametrize(
    "spans_location", [SpansLocation.ARTIFACT_REPO, SpansLocation.TRACKING_STORE]
)
@pytest.mark.parametrize("child_exports_first", [True, False])
def test_deferred_root_span_export_when_child_ends_during_deferral(
    async_logging_enabled, spans_location, child_exports_first
):
    now_ns = time.time_ns()
    root = create_mock_otel_span(
        trace_id=77777, span_id=1, start_time=now_ns - 2_000_000, end_time=now_ns
    )
    child = create_mock_otel_span(
        trace_id=77777, span_id=2, parent_id=1, start_time=now_ns - 1_000_000
    )
    trace_id = generate_trace_id_v3(root)
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_info.tags[TraceTagKey.SPANS_LOCATION] = spans_location.value
    manager = InMemoryTraceManager.get_instance()
    manager.register_trace(root.context.trace_id, trace_info)
    manager.register_span(LiveSpan(root, trace_id))
    manager.register_span(LiveSpan(child, trace_id))
    exporter = MlflowV3SpanExporter()
    root_checked = threading.Event()
    resume_root = threading.Event()
    # A serialized child export blocks on the lock the root holds. Resume the root as soon as
    # that happens, rather than after a timeout.
    exporter._trace_export_lock = _ContentionSignalingLock(on_contention=resume_root.set)
    has_open_spans = manager.has_open_spans

    def check_open_spans(otel_trace_id):
        result = has_open_spans(otel_trace_id)
        if result:
            # Finish the child after the root checks for open spans, before it is deferred.
            root_checked.set()
            # Resume once the child export either blocks on the export lock (serialized) or
            # finishes without seeing the root (unserialized).
            assert resume_root.wait(5)
        return result

    with (
        mock.patch.object(manager, "has_open_spans", side_effect=check_open_spans),
        mock.patch.object(exporter._client, "start_trace", return_value=trace_info) as start_trace,
        mock.patch.object(exporter._client, "log_spans") as log_spans,
        mock.patch.object(exporter._client, "_upload_trace_data") as upload_trace_data,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="deferred-root-export") as pool,
    ):
        root_export = pool.submit(exporter.export, [root])
        try:
            assert root_checked.wait(5)
            child._end_time = time.time_ns()
            if not child_exports_first:
                # End time is visible before incremental collection; keep the mapping alive.
                resume_root.set()
                root_export.result(timeout=10)
            exporter.export([child])
        finally:
            resume_root.set()
        root_export.result(timeout=10)
        if async_logging_enabled:
            exporter._async_queue.flush(terminate=True)

        start_trace.assert_called_once()
        assert {span.span_id for call in log_spans.call_args_list for span in call.args[1]} == {
            LiveSpan(root, trace_id).span_id,
            LiveSpan(child, trace_id).span_id,
        }
        assert upload_trace_data.call_count == (spans_location == SpansLocation.ARTIFACT_REPO)
        assert not exporter._deferred_root_spans


def test_async_export_preserves_workspace_context(monkeypatch):
    """
    Regression test for #24093: async trace export must carry the workspace
    set on the originating thread through to the worker thread so that
    http_request() includes the correct X-MLFLOW-WORKSPACE header.
    """
    from mlflow.utils.workspace_context import WorkspaceContext, get_request_workspace

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "true")
    # Disable batch span processor — this test verifies exporter-level async logging
    monkeypatch.setenv("MLFLOW_USE_BATCH_SPAN_PROCESSOR", "false")

    # Captured workspace values seen inside the client methods on the worker thread.
    # These methods execute *inside* the WorkspaceContext wrapper applied by _log_spans/_log_trace.
    captured_log_spans_workspace = []
    captured_start_trace_workspace = []

    def mock_log_spans(*args, **kwargs):
        captured_log_spans_workspace.append(get_request_workspace())

    def mock_start_trace(*args, **kwargs):
        captured_start_trace_workspace.append(get_request_workspace())
        return trace_info

    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=99999,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.log_spans",
            side_effect=mock_log_spans,
        ),
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=mock_start_trace,
        ),
        mock.patch("mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None),
        mock.patch("mlflow.tracing.client.TracingClient._upload_attachments", return_value=None),
    ):
        exporter = MlflowV3SpanExporter()

        # Capture workspace on the originating thread at trace registration time.
        with WorkspaceContext("test-workspace"):
            trace_manager.register_trace(otel_span.context.trace_id, trace_info)
            trace_manager.register_span(span)

        # Context exited: the originating thread no longer has a workspace.
        assert get_request_workspace() is None

        # Export the span — the async queue dispatches to a worker thread.
        exporter.export([otel_span])

        # Flush the async queue to ensure the worker thread has completed.
        exporter._async_queue.flush(terminate=True)

    # start_trace (called inside _log_trace) should see the workspace on the worker thread
    assert len(captured_start_trace_workspace) == 1, (
        f"Expected start_trace to be called once, got {len(captured_start_trace_workspace)}"
    )
    assert captured_start_trace_workspace[0] == "test-workspace", (
        f"Expected workspace 'test-workspace' on worker thread, "
        f"got '{captured_start_trace_workspace[0]}'"
    )

    # log_spans (called inside _log_spans) should see the workspace on the worker thread
    assert len(captured_log_spans_workspace) == 1, (
        f"Expected log_spans to be called once, got {len(captured_log_spans_workspace)}"
    )
    assert captured_log_spans_workspace[0] == "test-workspace", (
        f"Expected workspace 'test-workspace' on worker thread, "
        f"got '{captured_log_spans_workspace[0]}'"
    )


def test_bsp_export_preserves_workspace_context(monkeypatch):
    """
    Regression test verifying that BatchSpanProcessor (BSP) daemon thread hops preserve
    the workspace context captured on the originating thread at trace creation time.

    Uses a real BatchSpanProcessor so the export runs on the BSP's own daemon worker
    thread, not the originating thread.
    """
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    from mlflow.utils.workspace_context import WorkspaceContext, get_request_workspace

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")

    captured_start_trace_workspace = []
    captured_log_spans_workspace = []

    def mock_start_trace(*args, **kwargs):
        captured_start_trace_workspace.append(get_request_workspace())
        return trace_info

    def mock_log_spans(*args, **kwargs):
        captured_log_spans_workspace.append(get_request_workspace())

    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=88888,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)

    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace",
            side_effect=mock_start_trace,
        ),
        mock.patch(
            "mlflow.tracing.client.TracingClient.log_spans",
            side_effect=mock_log_spans,
        ),
        mock.patch("mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None),
        mock.patch("mlflow.tracing.client.TracingClient._upload_attachments", return_value=None),
    ):
        exporter = MlflowV3SpanExporter()
        bsp = BatchSpanProcessor(exporter, max_export_batch_size=1)

        # Capture workspace on the originating thread at trace registration time.
        with WorkspaceContext("bsp-workspace"):
            trace_manager.register_trace(otel_span.context.trace_id, trace_info)
            trace_manager.register_span(span)

        # Context exited: the originating thread no longer has a workspace.
        assert get_request_workspace() is None

        # Enqueue the span — BSP daemon thread picks it up and calls
        # exporter.export([span]) on its own thread.
        bsp.on_end(otel_span)

        # Deterministically drain: shutdown() joins the worker thread after it
        # has exported everything queued.
        bsp.shutdown()

    # Assert workspace survived the BSP daemon thread hop
    assert len(captured_start_trace_workspace) == 1
    assert captured_start_trace_workspace[0] == "bsp-workspace"
    assert len(captured_log_spans_workspace) == 1
    assert captured_log_spans_workspace[0] == "bsp-workspace"


# In model serving, the trace export path also populates the in-memory serving buffer so the
# endpoint can return the trace in its response, without a second backend write. These tests cover
# the shared MlflowV3SpanExporter path (inherited by the UC table exporter).
def test_export_populates_serving_buffer_in_model_serving(monkeypatch):
    from mlflow.tracing.export import inference_table

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.setenv("IS_IN_DB_MODEL_SERVING_ENV", "true")

    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=54321,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_info.client_request_id = "req-serving-1"
    trace_manager.register_trace(otel_span.context.trace_id, trace_info)
    trace_manager.register_span(span)

    inference_table._TRACE_BUFFER.clear()
    with (
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace", return_value=trace_info
        ) as mock_start_trace,
        mock.patch("mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None),
    ):
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

    assert inference_table.pop_trace("req-serving-1") is not None
    # Populating the buffer must not double-write the trace to the backend.
    mock_start_trace.assert_called_once()
    inference_table._TRACE_BUFFER.clear()


def test_export_does_not_populate_serving_buffer_outside_model_serving(monkeypatch):
    from mlflow.tracing.export import inference_table

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    monkeypatch.delenv("IS_IN_DB_MODEL_SERVING_ENV", raising=False)

    now_ns = int(time.time() * 1e9)
    otel_span = create_mock_otel_span(
        name="root",
        trace_id=54322,
        span_id=1,
        parent_id=None,
        start_time=now_ns - 1_000_000,
        end_time=now_ns,
    )
    trace_id = generate_trace_id_v3(otel_span)
    span = LiveSpan(otel_span, trace_id)

    trace_manager = InMemoryTraceManager.get_instance()
    trace_info = create_test_trace_info(trace_id, _EXPERIMENT_ID)
    trace_info.client_request_id = "req-serving-2"
    trace_manager.register_trace(otel_span.context.trace_id, trace_info)
    trace_manager.register_span(span)

    inference_table._TRACE_BUFFER.clear()
    with (
        mock.patch("mlflow.tracing.client.TracingClient.start_trace", return_value=trace_info),
        mock.patch("mlflow.tracing.client.TracingClient._upload_trace_data", return_value=None),
    ):
        exporter = MlflowV3SpanExporter()
        exporter.export([otel_span])

    assert inference_table.pop_trace("req-serving-2") is None
    inference_table._TRACE_BUFFER.clear()
