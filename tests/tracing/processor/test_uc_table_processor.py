import base64
from unittest import mock

import pytest

import mlflow
import mlflow.tracking.context.default_context
from mlflow.entities.span import LiveSpan
from mlflow.entities.trace_location import TraceLocationType, UCSchemaLocation
from mlflow.entities.trace_state import TraceState
from mlflow.environment_variables import MLFLOW_TRACKING_USERNAME
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.tracing.processor.uc_table import DatabricksUCTableSpanProcessor
from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION
from mlflow.tracing.trace_manager import InMemoryTraceManager

from tests.tracing.helper import (
    create_mock_otel_span,
    create_test_trace_info,
    skip_when_testing_trace_sdk,
)


@pytest.fixture
def active_uc_schema_destination():
    destination = UCSchemaLocation(catalog_name="catalog1", schema_name="schema1")
    destination._otel_spans_table_name = "spans_table"
    _MLFLOW_TRACE_USER_DESTINATION.set(destination)
    try:
        yield
    finally:
        _MLFLOW_TRACE_USER_DESTINATION.reset()


def test_on_start_with_uc_table_name(monkeypatch, active_uc_schema_destination):
    monkeypatch.setattr(mlflow.tracking.context.default_context, "_get_source_name", lambda: "test")
    monkeypatch.setenv(MLFLOW_TRACKING_USERNAME.name, "alice")

    # Root span should create a new trace on start
    trace_id = 12345
    span = create_mock_otel_span(trace_id=trace_id, span_id=1, parent_id=None, start_time=5_000_000)
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    processor.on_start(span)

    # Check that trace was created in trace manager
    trace_manager = InMemoryTraceManager.get_instance()
    traces = trace_manager._traces
    assert len(traces) == 1

    # Get the created trace
    created_trace = list(traces.values())[0]
    trace_info = created_trace.info

    # Verify trace location is UC_SCHEMA type
    assert trace_info.trace_location.type == TraceLocationType.UC_SCHEMA
    uc_schema = trace_info.trace_location.uc_schema
    assert uc_schema.catalog_name == "catalog1"
    assert uc_schema.schema_name == "schema1"

    # Verify trace state and timing
    assert trace_info.state == TraceState.IN_PROGRESS
    assert trace_info.request_time == 5  # 5_000_000 nanoseconds -> 5 milliseconds
    assert trace_info.execution_duration is None


def test_on_start_without_uc_table_name(monkeypatch):
    monkeypatch.setattr(mlflow.tracking.context.default_context, "_get_source_name", lambda: "test")
    monkeypatch.setenv(MLFLOW_TRACKING_USERNAME.name, "alice")

    # Root span should create a new trace on start
    trace_id = 12345
    span = create_mock_otel_span(trace_id=trace_id, span_id=1, parent_id=None, start_time=5_000_000)

    _MLFLOW_TRACE_USER_DESTINATION.reset()
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    with pytest.raises(MlflowException, match="Unity Catalog spans table name is not set"):
        processor.on_start(span)

    # Check that trace was still created in trace manager
    trace_manager = InMemoryTraceManager.get_instance()
    traces = trace_manager._traces
    assert len(traces) == 0


def test_constructor_disables_metrics_export():
    mock_exporter = mock.MagicMock()
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock_exporter)

    # The export_metrics should be False
    assert not processor._export_metrics


def test_trace_id_generation_with_uc_schema(active_uc_schema_destination):
    trace_id = 12345
    span = create_mock_otel_span(trace_id=trace_id, span_id=1, parent_id=None, start_time=5_000_000)

    with mock.patch(
        "mlflow.tracing.processor.uc_table.generate_trace_id_v4",
        return_value="trace:/catalog1.schema1/12345",
    ) as mock_generate_trace_id:
        processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
        processor.on_start(span)

        # Verify generate_trace_id_v4 was called with correct arguments
        mock_generate_trace_id.assert_called_once_with(span, "catalog1.schema1")


def test_on_end():
    trace_info = create_test_trace_info("request_id", 0)
    trace_manager = InMemoryTraceManager.get_instance()
    trace_manager.register_trace("trace_id", trace_info)

    otel_span = create_mock_otel_span(
        name="foo",
        trace_id="trace_id",
        span_id=1,
        parent_id=None,
        start_time=5_000_000,
        end_time=9_000_000,
    )
    span = LiveSpan(otel_span, "request_id")
    span.set_status("OK")
    span.set_inputs({"input1": "test input"})
    span.set_outputs({"output": "test output"})

    mock_exporter = mock.MagicMock()
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock_exporter)

    processor.on_end(otel_span)

    # Verify span was exported
    mock_exporter.export.assert_called_once_with((otel_span,))


def test_on_end_exports_root_span_when_user_session_enrichment_fails(caplog):
    otel_span = create_mock_otel_span(trace_id="trace_id", span_id=1, parent_id=None)
    mock_exporter = mock.MagicMock()
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock_exporter)

    with mock.patch.object(
        processor,
        "_set_user_session_span_attributes",
        side_effect=RuntimeError("enrichment failed"),
    ) as mock_set_user_session_span_attributes:
        with caplog.at_level("DEBUG", logger="mlflow.tracing.processor.uc_table"):
            processor.on_end(otel_span)

    mock_set_user_session_span_attributes.assert_called_once_with(otel_span)
    mock_exporter.export.assert_called_once_with((otel_span,))
    assert any(
        record.levelname == "DEBUG"
        and record.exc_info is not None
        and "Failed to set user and session attributes" in record.getMessage()
        and "enrichment failed" in record.getMessage()
        for record in caplog.records
    )


def test_on_end_sets_user_session_span_attributes():
    trace_manager = InMemoryTraceManager.get_instance()
    with mock.patch.object(trace_manager, "pop_trace", return_value=None):
        with mlflow.start_span("foo") as live_span:
            mlflow.update_current_trace(
                metadata={
                    TraceMetadataKey.TRACE_USER: "alice",
                    TraceMetadataKey.TRACE_SESSION: "sess-123",
                }
            )
            otel_span = live_span._span

    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    processor.on_end(otel_span)

    assert otel_span.attributes["user.id"] == "alice"
    assert otel_span.attributes["session.id"] == "sess-123"


def test_on_end_does_not_set_user_session_attributes_when_missing():
    trace_manager = InMemoryTraceManager.get_instance()
    with mock.patch.object(trace_manager, "pop_trace", return_value=None):
        with mlflow.start_span("foo") as live_span:
            otel_span = live_span._span

    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    processor.on_end(otel_span)

    assert "user.id" not in otel_span.attributes
    assert "session.id" not in otel_span.attributes


def test_trace_metadata_and_tags(active_uc_schema_destination):
    trace_id = 12345
    span = create_mock_otel_span(trace_id=trace_id, span_id=1, parent_id=None, start_time=5_000_000)
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    processor.on_start(span)

    # Get the created trace
    trace_manager = InMemoryTraceManager.get_instance()
    traces = trace_manager._traces
    created_trace = list(traces.values())[0]
    trace_info = created_trace.info

    # Check that metadata and tags are present
    assert trace_info.trace_metadata is not None
    assert trace_info.tags is not None


@skip_when_testing_trace_sdk  # needs the prediction context, which pulls in pyfunc (not in the SDK)
def test_start_trace_sets_client_request_id_in_model_serving(
    monkeypatch, active_uc_schema_destination
):
    from mlflow.pyfunc.context import Context, set_prediction_context

    monkeypatch.setenv("IS_IN_DB_MODEL_SERVING_ENV", "true")
    monkeypatch.setenv("ENABLE_MLFLOW_TRACING", "true")

    span = create_mock_otel_span(trace_id=12345, span_id=1, parent_id=None, start_time=5_000_000)
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    with set_prediction_context(Context(request_id="req-abc-123")):
        processor.on_start(span)

    trace_manager = InMemoryTraceManager.get_instance()
    created_trace = list(trace_manager._traces.values())[0]
    assert created_trace.info.client_request_id == "req-abc-123"


@skip_when_testing_trace_sdk  # needs the prediction context, which pulls in pyfunc (not in the SDK)
def test_start_trace_no_client_request_id_outside_model_serving(active_uc_schema_destination):
    from mlflow.pyfunc.context import Context, set_prediction_context

    span = create_mock_otel_span(trace_id=12345, span_id=1, parent_id=None, start_time=5_000_000)
    processor = DatabricksUCTableSpanProcessor(span_exporter=mock.MagicMock())
    # A prediction context is present but the process is not model serving, so no client request ID
    # is captured.
    with set_prediction_context(Context(request_id="req-abc-123")):
        processor.on_start(span)

    trace_manager = InMemoryTraceManager.get_instance()
    created_trace = list(trace_manager._traces.values())[0]
    assert created_trace.info.client_request_id is None


# --- Media uploaded to the experiment's attachment volume ---

_VOLUME = "catalog.schema.prefix_attachments"
_PNG = b"\x89PNG fake image bytes"
_PNG_DATA_URI = "data:image/png;base64," + base64.b64encode(_PNG).decode()


class _FakeUploader:
    def __init__(self, reject=False):
        self.reject = reject
        self.submitted = []

    def submit(self, trace_id, files):
        self.submitted.append((trace_id, files))
        return list(files) if self.reject else []


@pytest.fixture
def volume_destination(monkeypatch):
    from mlflow.entities.trace_location import UnityCatalog

    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    destination = UnityCatalog("catalog", "schema", "prefix", attachment_volume=_VOLUME)
    destination._otel_spans_table_name = "catalog.schema.prefix_otel_spans"
    mlflow.tracing.reset()
    _MLFLOW_TRACE_USER_DESTINATION.set(destination)
    with (
        mock.patch("mlflow.tracing.client.TracingClient.log_spans") as log_spans,
        mock.patch(
            "mlflow.tracing.client.TracingClient.start_trace", side_effect=lambda info: info
        ) as start_trace,
    ):
        yield log_spans, start_trace
    _MLFLOW_TRACE_USER_DESTINATION.reset()
    mlflow.tracing.reset()


def _with_uploader(uploader):
    return mock.patch(
        "mlflow.tracing.export.attachment_volume_uploads.get_attachment_volume_uploader",
        return_value=uploader,
    )


def _exported_inputs(log_spans):
    (_, spans), _ = log_spans.call_args
    (span,) = spans
    return span.inputs


@skip_when_testing_trace_sdk
def test_on_end_uploads_captured_media_and_exports_the_reference(volume_destination):
    from mlflow.tracing.attachments import Attachment

    log_spans, start_trace = volume_destination
    uploader = _FakeUploader()
    with _with_uploader(uploader) as get_uploader:
        with mlflow.start_span("llm") as span:
            span.set_inputs({"image": _PNG_DATA_URI})
        trace_id = span.trace_id

    ((submitted_trace_id, files),) = uploader.submitted
    assert submitted_trace_id == trace_id
    (file,) = files
    assert file.content_bytes == _PNG
    assert file.volume_path.startswith(
        f"/Volumes/catalog/schema/prefix_attachments/{trace_id[-32:]}/"
    )
    # Uploads use the credentials of the tracking URI that spans are exported with.
    get_uploader.assert_called_once_with(mlflow.get_tracking_uri())
    assert Attachment.parse_ref(_exported_inputs(log_spans)["image"])["volume_path"] == (
        file.volume_path
    )
    (trace_info,), _ = start_trace.call_args
    assert trace_info.trace_location.uc_table_prefix.attachment_volume == _VOLUME


@skip_when_testing_trace_sdk
def test_on_end_exports_media_inline_when_the_upload_isnt_accepted(volume_destination):
    log_spans, start_trace = volume_destination
    with _with_uploader(_FakeUploader(reject=True)):
        with mlflow.start_span("llm") as span:
            span.set_inputs({"image": _PNG_DATA_URI})

    assert _exported_inputs(log_spans) == {"image": _PNG_DATA_URI}
    (trace_info,), _ = start_trace.call_args
    assert trace_info.trace_metadata[TraceMetadataKey.INLINE_MEDIA_COUNT] == "1"
    assert TraceMetadataKey.REFERENCED_VOLUME_PREFIX + _VOLUME not in trace_info.trace_metadata


@skip_when_testing_trace_sdk
def test_on_end_doesnt_upload_media_a_span_processor_removed(volume_destination):
    def remove_image(span):
        span.set_inputs({"image": "[removed]"})

    uploader = _FakeUploader()
    with _with_uploader(uploader), mlflow.tracing.configure(span_processors=[remove_image]):
        with mlflow.start_span("llm") as span:
            span.set_inputs({"image": _PNG_DATA_URI})

    assert uploader.submitted == []


@skip_when_testing_trace_sdk
def test_on_end_without_media_doesnt_get_an_uploader(volume_destination):
    with _with_uploader(_FakeUploader()) as get_uploader:
        with mlflow.start_span("llm") as span:
            span.set_inputs({"question": "hi"})

    get_uploader.assert_not_called()


@skip_when_testing_trace_sdk
def test_on_end_releases_the_spans_media(volume_destination):
    with _with_uploader(_FakeUploader()):
        with mlflow.start_span("llm") as span:
            span.set_inputs({"image": _PNG_DATA_URI})
            live_span = span

    assert live_span._captured_media == {}
