import logging

from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan
from opentelemetry.sdk.trace import Span as OTelSpan
from opentelemetry.sdk.trace.export import SpanExporter

from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation, UCSchemaLocation, UnityCatalog
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.tracing.constant import TRACE_SCHEMA_VERSION_KEY, SpanAttributeKey, TraceMetadataKey
from mlflow.tracing.processor.base_mlflow import BaseMlflowSpanProcessor
from mlflow.tracing.utils import (
    _bypass_attribute_guard,
    generate_trace_id_v4,
    get_mlflow_span_for_otel_span,
    maybe_get_serving_request_id,
)

_logger = logging.getLogger(__name__)


class DatabricksUCTableSpanProcessor(BaseMlflowSpanProcessor):
    """
    Defines custom hooks to be executed when a span is started or ended (before exporting).

    This processor is used for exporting traces to Databricks Unity Catalog table.
    """

    def __init__(self, span_exporter: SpanExporter, tracking_uri: str | None = None):
        # metrics export is not supported for UC table yet
        super().__init__(span_exporter, export_metrics=False)
        # Media is uploaded to the attachment volume with this tracking URI's credentials.
        self._tracking_uri = tracking_uri

    def _start_trace(self, root_span: OTelSpan) -> TraceInfo:
        """
        Create a new TraceInfo object and register it with the trace manager.

        This method is called in the on_start method of the base class.
        """
        from mlflow.tracing.provider import _MLFLOW_TRACE_USER_DESTINATION

        destination = _MLFLOW_TRACE_USER_DESTINATION.get()

        if isinstance(destination, UnityCatalog):
            trace_location = TraceLocation.from_databricks_uc_table_prefix(
                destination.catalog_name, destination.schema_name, destination.table_prefix
            )
            trace_location.uc_table_prefix._otel_spans_table_name = (
                destination._otel_spans_table_name
            )
            # Spans store media in the experiment's attachment volume, if it has one.
            trace_location.uc_table_prefix.attachment_volume = destination.attachment_volume
            trace_id = generate_trace_id_v4(root_span, destination.full_table_prefix)
        elif isinstance(destination, UCSchemaLocation):
            trace_location = TraceLocation.from_databricks_uc_schema(
                destination.catalog_name, destination.schema_name
            )
            trace_location.uc_schema._otel_spans_table_name = destination._otel_spans_table_name
            trace_id = generate_trace_id_v4(root_span, destination.schema_location)
        else:
            raise MlflowException(
                "Unity Catalog spans table name is not set for trace. It can not be exported to "
                "Databricks Unity Catalog table."
            )

        metadata = self._get_basic_trace_metadata()
        # Override the schema version to 4 for UC table
        metadata[TRACE_SCHEMA_VERSION_KEY] = "4"

        # Carry the serving client request ID so the finished trace can be keyed into the serving
        # response buffer. None outside model serving.
        client_request_id = maybe_get_serving_request_id()

        trace_info = TraceInfo(
            trace_id=trace_id,
            client_request_id=client_request_id,
            trace_location=trace_location,
            request_time=root_span.start_time // 1_000_000,  # nanosecond to millisecond
            execution_duration=None,
            state=TraceState.IN_PROGRESS,
            trace_metadata=metadata,
            tags=self._get_basic_trace_tags(root_span),
        )
        self._trace_manager.register_trace(root_span.context.trace_id, trace_info)

        return trace_info

    def on_end(self, span: OTelReadableSpan) -> None:
        if span._parent is None:
            try:
                self._set_user_session_span_attributes(span)
            except Exception as e:
                _logger.debug(
                    "Failed to set user and session attributes on root span: %s", e, exc_info=True
                )
        try:
            self._upload_captured_media(span)
        except Exception as e:
            _logger.debug("Failed to upload media from span: %s", e, exc_info=True)
        super().on_end(span)

    def _upload_captured_media(self, span: OTelReadableSpan) -> None:
        """
        Hand the span's captured media to the attachment volume uploader before the span is
        exported, after any span processors have run. Media the uploader doesn't accept is put
        back inline in the span, since the span hasn't been sent yet.
        """
        from mlflow.tracing.export.attachment_volume_uploads import (
            VolumeFile,
            get_attachment_volume_uploader,
        )

        mlflow_span = get_mlflow_span_for_otel_span(span)
        if mlflow_span is None or not (media := mlflow_span._captured_media_to_upload()):
            return
        rejected = get_attachment_volume_uploader(self._tracking_uri).submit(
            mlflow_span.trace_id,
            [VolumeFile(item.volume_path, item.attachment.content_bytes) for item in media],
        )
        if rejected:
            with _bypass_attribute_guard(mlflow_span._span):
                mlflow_span._store_captured_media_inline({file.volume_path for file in rejected})
        # The upload queue holds what's left to upload, so the span doesn't need the bytes until
        # its trace finishes.
        mlflow_span._captured_media.clear()

    def _set_user_session_span_attributes(self, root_span: OTelReadableSpan) -> None:
        mlflow_span = get_mlflow_span_for_otel_span(root_span)
        if mlflow_span is None:
            return
        with self._trace_manager.get_trace(mlflow_span.trace_id) as trace:
            if trace is None:
                return
            for meta_key, attr_key in (
                (TraceMetadataKey.TRACE_USER, SpanAttributeKey.USER_ID),
                (TraceMetadataKey.TRACE_SESSION, SpanAttributeKey.SESSION_ID),
            ):
                if value := trace.info.trace_metadata.get(meta_key):
                    with _bypass_attribute_guard(mlflow_span._span):
                        mlflow_span._span.set_attribute(attr_key, value)
