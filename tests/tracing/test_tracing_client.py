import contextvars
import json
import uuid
from unittest.mock import Mock, patch

import pytest
from opentelemetry import trace as trace_api
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan

import mlflow
from mlflow.entities.experiment import Experiment
from mlflow.entities.experiment_tag import ExperimentTag
from mlflow.entities.span import create_mlflow_span
from mlflow.entities.trace import Trace
from mlflow.entities.trace_data import TraceData
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation, UnityCatalog
from mlflow.entities.trace_state import TraceState
from mlflow.environment_variables import (
    MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS,
    MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS,
    MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS,
    MLFLOW_TRACING_SQL_WAREHOUSE_ID,
)
from mlflow.exceptions import MlflowException, MlflowNotImplementedException
from mlflow.store.tracking import SEARCH_TRACES_DEFAULT_MAX_RESULTS
from mlflow.tracing.analysis import TraceFilterCorrelationResult
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import SpansLocation, TraceMetadataKey, TraceSizeStatsKey, TraceTagKey
from mlflow.tracing.utils import TraceJSONEncoder
from mlflow.utils.mlflow_tags import MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH

from tests.tracing.helper import skip_when_testing_trace_sdk


def test_get_trace_v4():
    mock_store = Mock()
    mock_store.batch_get_traces.return_value = ["dummy_trace"]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        trace = client.get_trace("trace:/catalog.schema/1234567890")

    assert trace == "dummy_trace"
    mock_store.batch_get_traces.assert_called_once_with(
        ["trace:/catalog.schema/1234567890"], "catalog.schema"
    )


@pytest.mark.parametrize(
    ("tracking_uri", "context"),
    [("http://localhost:5000", {}), ("databricks", {"experiment_id": "1"})],
)
def test_issue_client_routes_experiment_context(tracking_uri, context):
    store = Mock()
    with patch("mlflow.tracing.client._get_store", return_value=store):
        client = TracingClient(tracking_uri=tracking_uri)
        assert client._get_issue("iss-123", experiment_id="1") is store.get_issue.return_value
        assert (
            client._update_issue(
                "iss-123",
                experiment_id="1",
                name="Updated",
                description="",
                categories=[],
                last_seen_timestamp=0,
                metadata={},
                delete_metadata_keys=["obsolete"],
            )
            is store.update_issue.return_value
        )

    store.get_issue.assert_called_once_with("iss-123", **context)
    store.update_issue.assert_called_once_with(
        issue_id="iss-123",
        name="Updated",
        description="",
        categories=[],
        last_seen_timestamp=0,
        metadata={},
        delete_metadata_keys=["obsolete"],
        **context,
    )


@pytest.mark.parametrize(
    ("tracking_uri", "context"),
    [("http://localhost:5000", {}), ("databricks", {"experiment_id": "1"})],
)
def test_issue_detection_client_routes_experiment_context(tracking_uri, context):
    store = Mock()
    with patch("mlflow.tracing.client._get_store", return_value=store):
        client = TracingClient(tracking_uri=tracking_uri)
        assert (
            client._detect_issues("1", trace_ids=["trace-1"], idempotency_token="retry-1")
            is store.detect_issues.return_value
        )
        assert (
            client._get_issue_detection_run("run-1", experiment_id="1")
            is store.get_issue_detection_run.return_value
        )
        assert (
            client._cancel_issue_detection_run("run-1", experiment_id="1")
            is store.cancel_issue_detection_run.return_value
        )

    store.detect_issues.assert_called_once_with(
        "1", filter_string=None, model=None, trace_ids=["trace-1"], idempotency_token="retry-1"
    )
    store.get_issue_detection_run.assert_called_once_with("run-1", **context)
    store.cancel_issue_detection_run.assert_called_once_with("run-1", **context)


def test_get_trace_v4_retry():
    mock_store = Mock()
    mock_store.batch_get_traces.side_effect = [[], ["dummy_trace"]]

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client.time.sleep"),
    ):
        client = TracingClient()
        trace = client.get_trace("trace:/catalog.schema/1234567890")

    assert trace == "dummy_trace"
    assert mock_store.batch_get_traces.call_count == 2


def test_get_trace_v4_retry_timeout_exhausted(monkeypatch):
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS.name, "0")
    mock_store = Mock()
    mock_store.batch_get_traces.return_value = []

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with pytest.raises(MlflowException, match="is not found"):
            client.get_trace("trace:/catalog.schema/abc")

    assert mock_store.batch_get_traces.call_count == 1


def test_get_trace_v4_retry_uses_initial_interval(monkeypatch):
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS.name, "0.25")
    mock_store = Mock()
    mock_store.batch_get_traces.side_effect = [[], ["dummy_trace"]]

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client.time.sleep") as mock_sleep,
    ):
        client = TracingClient()
        trace = client.get_trace("trace:/catalog.schema/abc")

    assert trace == "dummy_trace"
    mock_sleep.assert_called_once_with(0.25)


def test_get_trace_v4_retry_caps_max_interval(monkeypatch):
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS.name, "60")
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS.name, "1")
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS.name, "3")
    mock_store = Mock()
    mock_store.batch_get_traces.side_effect = [[], [], [], [], ["dummy_trace"]]

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client.time.sleep") as mock_sleep,
    ):
        client = TracingClient()
        trace = client.get_trace("trace:/catalog.schema/abc")

    assert trace == "dummy_trace"
    assert [call.args[0] for call in mock_sleep.call_args_list] == [1, 2, 3, 3]


def test_get_trace_v4_retry_clamps_sleep_to_deadline(monkeypatch):
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS.name, "5")
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_INITIAL_RETRY_INTERVAL_SECONDS.name, "10")
    monkeypatch.setenv(MLFLOW_GET_TRACE_OTEL_MAX_RETRY_INTERVAL_SECONDS.name, "20")
    mock_store = Mock()
    mock_store.batch_get_traces.return_value = []
    clock = [1000.0]

    def fake_time():
        return clock[0]

    def fake_sleep(seconds):
        clock[0] += seconds

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client.time.monotonic", side_effect=fake_time),
        patch("mlflow.tracing.client.time.sleep", side_effect=fake_sleep) as mock_sleep,
    ):
        client = TracingClient()
        with pytest.raises(MlflowException, match="is not found"):
            client.get_trace("trace:/catalog.schema/abc")

    assert [call.args[0] for call in mock_sleep.call_args_list] == [5]


def test_batch_get_traces():
    mock_store = Mock()
    mock_store.batch_get_traces.return_value = ["trace1", "trace2"]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        traces = client.batch_get_traces(["id1", "id2"], location="catalog.schema")

    assert traces == ["trace1", "trace2"]
    mock_store.batch_get_traces.assert_called_once_with(["id1", "id2"], "catalog.schema")


def test_batch_get_traces_without_location():
    mock_store = Mock()
    trace_info = TraceInfo(
        trace_id="id1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1000,
        state=TraceState.OK,
        tags={TraceTagKey.SPANS_LOCATION: SpansLocation.TRACKING_STORE},
    )
    mock_store.batch_get_trace_infos.return_value = [trace_info]
    mock_store.batch_get_traces.return_value = ["trace1"]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        traces = client.batch_get_traces(["id1"])

    assert traces == ["trace1"]
    mock_store.batch_get_trace_infos.assert_called_once_with(["id1"])
    mock_store.batch_get_traces.assert_called_once_with(["id1"], None)


@skip_when_testing_trace_sdk
def test_batch_get_traces_scopes_every_store_read_to_experiment_ids(db_uri):
    mlflow.set_tracking_uri(db_uri)
    experiment_id = mlflow.set_experiment("own").experiment_id
    other_experiment_id = mlflow.create_experiment("other")
    trace_ids = []
    for i in range(2):
        with mlflow.start_span(name=f"span_{i}") as span:
            span.set_inputs({"question": i})
        trace_ids.append(span.trace_id)
    mlflow.flush_trace_async_logging()
    client = TracingClient()
    client.store.set_trace_tag(
        trace_ids[1], TraceTagKey.SPANS_LOCATION, SpansLocation.ARTIFACT_REPO
    )

    with (
        patch.object(
            client.store, "batch_get_trace_infos", wraps=client.store.batch_get_trace_infos
        ) as mock_get_infos,
        patch.object(
            client.store, "batch_get_traces", wraps=client.store.batch_get_traces
        ) as mock_get_traces,
        patch.object(
            TracingClient, "_download_spans_from_artifact_repo", return_value=None
        ) as mock_download,
    ):
        assert client.batch_get_traces(trace_ids, experiment_ids=[other_experiment_id]) == []
        mock_get_infos.assert_called_once_with(trace_ids, experiment_ids=[other_experiment_id])
        mock_download.assert_not_called()

        # Control: in their own experiment, both the DB-backed and artifact-backed reads happen.
        traces = client.batch_get_traces(trace_ids, experiment_ids=[experiment_id])
        assert [t.info.trace_id for t in traces] == trace_ids[:1]
        mock_get_traces.assert_called_once_with(trace_ids[:1], None, experiment_ids=[experiment_id])
        mock_download.assert_called_once()
        assert mock_download.call_args.args[0].trace_id == trace_ids[1]


def test_batch_get_traces_scopes_archive_and_fallback_reads_to_experiment_ids():
    mock_store = Mock()
    archived_info = TraceInfo(
        trace_id="id1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1000,
        state=TraceState.OK,
        tags={TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO},
    )
    mock_store.batch_get_trace_infos.return_value = [archived_info]
    mock_store.batch_get_traces.return_value = ["trace1"]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        assert client.batch_get_traces(["id1"], experiment_ids=["0"]) == ["trace1"]
        mock_store.batch_get_trace_infos.assert_called_once_with(["id1"], experiment_ids=["0"])
        mock_store.batch_get_traces.assert_called_once_with(["id1"], None, experiment_ids=["0"])

        mock_store.reset_mock()
        mock_store.batch_get_trace_infos.side_effect = MlflowNotImplementedException()
        assert client.batch_get_traces(["id1"], experiment_ids=["0"]) == ["trace1"]
        mock_store.batch_get_traces.assert_called_once_with(["id1"], None, experiment_ids=["0"])


_REQUEST_CTX = contextvars.ContextVar("request_ctx", default=None)


def test_batch_get_traces_propagates_contextvars():
    mock_store = Mock()
    trace_info = TraceInfo(
        trace_id="id1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1000,
        state=TraceState.OK,
        tags={TraceTagKey.SPANS_LOCATION: SpansLocation.TRACKING_STORE},
    )
    mock_store.batch_get_trace_infos.return_value = [trace_info]

    captured = []

    def batch_get_traces(ids, location=None):
        captured.append(_REQUEST_CTX.get())
        return ["trace1"]

    mock_store.batch_get_traces.side_effect = batch_get_traces

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        _REQUEST_CTX.set("tenant-b")
        traces = client.batch_get_traces(["id1"])

    assert traces == ["trace1"]
    assert captured == ["tenant-b"]


def test_batch_get_traces_without_location_for_archive_repo():
    mock_store = Mock()
    archived_trace = Trace(
        info=TraceInfo(
            trace_id="id1",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            state=TraceState.OK,
            tags={
                TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO,
                TraceTagKey.ARCHIVE_LOCATION: "s3://bucket/archive/id1",
            },
        ),
        data=TraceData(spans=[]),
    )
    mock_store.batch_get_trace_infos.return_value = [archived_trace.info]
    mock_store.batch_get_traces.return_value = [archived_trace]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch.object(TracingClient, "_download_spans_from_artifact_repo") as mock_download:
            traces = client.batch_get_traces(["id1"])

    assert traces == [archived_trace]
    mock_store.batch_get_trace_infos.assert_called_once_with(["id1"])
    mock_store.batch_get_traces.assert_called_once_with(["id1"], None)
    mock_download.assert_not_called()


def test_get_trace_for_archive_repo_uses_store_get_trace():
    mock_store = Mock()
    archived_trace = Trace(
        info=TraceInfo(
            trace_id="id1",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            state=TraceState.OK,
            tags={
                TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO,
                TraceTagKey.ARCHIVE_LOCATION: "s3://bucket/archive/id1",
            },
        ),
        data=TraceData(spans=[]),
    )
    mock_store.get_trace_info.return_value = archived_trace.info
    mock_store.get_trace.return_value = archived_trace

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch.object(client, "_download_trace_data") as mock_download:
            trace = client.get_trace("id1")

    assert trace == archived_trace
    mock_store.get_trace_info.assert_called_once_with("id1")
    mock_store.get_trace.assert_called_once_with("id1")
    mock_store.batch_get_traces.assert_not_called()
    mock_download.assert_not_called()


def test_get_trace_for_archive_repo_falls_back_to_batch_get_traces():
    mock_store = Mock()
    archived_trace = Trace(
        info=TraceInfo(
            trace_id="id1",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            state=TraceState.OK,
            tags={
                TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO,
                TraceTagKey.ARCHIVE_LOCATION: "s3://bucket/archive/id1",
            },
        ),
        data=TraceData(spans=[]),
    )
    mock_store.get_trace_info.return_value = archived_trace.info
    mock_store.get_trace.side_effect = MlflowNotImplementedException()
    mock_store.batch_get_traces.return_value = [archived_trace]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch.object(client, "_download_trace_data") as mock_download:
            trace = client.get_trace("id1")

    assert trace == archived_trace
    mock_store.get_trace_info.assert_called_once_with("id1")
    mock_store.get_trace.assert_called_once_with("id1")
    mock_store.batch_get_traces.assert_called_once_with(["id1"])
    mock_download.assert_not_called()


def test_get_trace_for_artifact_repo_downloads_client_side():
    mock_store = Mock()
    trace_info = TraceInfo(
        trace_id="id1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1000,
        state=TraceState.OK,
        tags={
            TraceTagKey.SPANS_LOCATION: SpansLocation.ARTIFACT_REPO,
        },
    )
    artifact_trace_data = TraceData(spans=[])
    mock_store.get_trace_info.return_value = trace_info

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch.object(
            client, "_download_trace_data", return_value=artifact_trace_data
        ) as mock_download:
            trace = client.get_trace("id1")

    assert trace == Trace(trace_info, artifact_trace_data)
    mock_store.batch_get_traces.assert_not_called()
    mock_store.get_trace.assert_not_called()
    mock_download.assert_called_once_with(trace_info)


def test_batch_get_traces_skips_traces_with_missing_location_metadata():
    mock_store = Mock()
    trace_info = TraceInfo(
        trace_id="id1",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1000,
        state=TraceState.OK,
        tags={},
    )
    mock_store.batch_get_trace_infos.return_value = [trace_info]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch("mlflow.tracing.client._logger") as mock_logger:
            mock_logger.isEnabledFor.return_value = False
            traces = client.batch_get_traces(["id1"])

    assert traces == []
    mock_store.batch_get_traces.assert_not_called()
    mock_logger.warning.assert_called_once()


def test_batch_get_traces_for_archive_repo_does_not_require_archive_location_tag():
    mock_store = Mock()
    archived_trace = Trace(
        info=TraceInfo(
            trace_id="id1",
            trace_location=TraceLocation.from_experiment_id("0"),
            request_time=1000,
            state=TraceState.OK,
            tags={TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO},
        ),
        data=TraceData(spans=[]),
    )
    mock_store.batch_get_trace_infos.return_value = [archived_trace.info]
    mock_store.batch_get_traces.return_value = [archived_trace]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        with patch.object(TracingClient, "_download_spans_from_artifact_repo") as mock_download:
            traces = client.batch_get_traces(["id1"])

    assert traces == [archived_trace]
    mock_store.batch_get_trace_infos.assert_called_once_with(["id1"])
    mock_store.batch_get_traces.assert_called_once_with(["id1"], None)
    mock_download.assert_not_called()


def test_batch_get_traces_empty():
    mock_store = Mock()

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        traces = client.batch_get_traces([])

    assert traces == []
    mock_store.batch_get_trace_infos.assert_not_called()


@skip_when_testing_trace_sdk
def test_batch_get_traces_with_artifact_repo_traces():
    # Create a trace with spans in the tracking store
    with mlflow.start_span("tracking_span"):
        tracking_trace_id = mlflow.get_active_trace_id()

    # Create a trace without spans (artifact-repo case)
    experiment_id = mlflow.tracking.fluent._get_experiment_id()
    artifact_trace_id = f"tr-{uuid.uuid4().hex}"
    store = mlflow.tracking.MlflowClient()._tracking_client.store
    store.start_trace(
        TraceInfo(
            trace_id=artifact_trace_id,
            trace_location=TraceLocation.from_experiment_id(experiment_id),
            request_time=1000,
            execution_duration=500,
            state=TraceState.OK,
        )
    )

    # Mock _download_spans_from_artifact_repo since there's no real artifact data
    artifact_trace = Trace(
        info=store.get_trace_info(artifact_trace_id),
        data=TraceData(spans=[]),
    )
    mlflow.flush_trace_async_logging()
    with patch.object(
        TracingClient, "_download_spans_from_artifact_repo", return_value=artifact_trace
    ) as mock_download:
        client = TracingClient()
        traces = client.batch_get_traces([tracking_trace_id, artifact_trace_id])

    assert len(traces) == 2
    trace_ids = {t.info.trace_id for t in traces}
    assert tracking_trace_id in trace_ids
    assert artifact_trace_id in trace_ids
    mock_download.assert_called_once()


def test_batch_get_traces_fallback_when_batch_get_trace_infos_not_implemented():
    mock_store = Mock()
    mock_store.batch_get_trace_infos.side_effect = MlflowNotImplementedException()
    mock_store.batch_get_traces.return_value = ["trace1"]

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        traces = client.batch_get_traces(["id1"])

    assert traces == ["trace1"]
    mock_store.batch_get_traces.assert_called_once_with(["id1"], None)


@skip_when_testing_trace_sdk
def test_tracing_client_link_prompt_versions_to_trace():
    with mlflow.start_run():
        # Register a prompt
        prompt_version = mlflow.register_prompt(name="test_prompt", template="Hello, {{name}}!")

        # Create a trace
        with mlflow.start_span("test_span"):
            trace_id = mlflow.get_active_trace_id()

        # Link prompts to trace
        client = TracingClient()
        client.link_prompt_versions_to_trace(trace_id, [prompt_version])

        # Verify the linked prompts tag was set
        trace = mlflow.get_trace(trace_id, flush=True)
        assert "mlflow.linkedPrompts" in trace.info.tags

        # Parse and verify the linked prompts
        linked_prompts = json.loads(trace.info.tags["mlflow.linkedPrompts"])
        assert len(linked_prompts) == 1
        assert linked_prompts[0]["name"] == "test_prompt"
        assert linked_prompts[0]["version"] == "1"


def test_tracing_client_calculate_trace_filter_correlation():
    mock_store = Mock()

    expected_result = TraceFilterCorrelationResult(
        npmi=0.456,
        npmi_smoothed=0.445,
        filter1_count=100,
        filter2_count=80,
        joint_count=50,
        total_count=200,
    )
    mock_store.calculate_trace_filter_correlation.return_value = expected_result

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()

        result = client.calculate_trace_filter_correlation(
            experiment_ids=["123", "456"],
            filter_string1="span.type = 'LLM'",
            filter_string2="feedback.quality > 0.8",
            base_filter="request_time > 1000",
        )

        mock_store.calculate_trace_filter_correlation.assert_called_once_with(
            experiment_ids=["123", "456"],
            filter_string1="span.type = 'LLM'",
            filter_string2="feedback.quality > 0.8",
            base_filter="request_time > 1000",
        )

        assert result == expected_result
        assert result.npmi == 0.456
        assert result.npmi_smoothed == 0.445
        assert result.filter1_count == 100
        assert result.filter2_count == 80
        assert result.joint_count == 50
        assert result.total_count == 200


def test_tracing_client_calculate_trace_filter_correlation_without_base_filter():
    mock_store = Mock()

    expected_result = TraceFilterCorrelationResult(
        npmi=float("nan"),
        npmi_smoothed=None,
        filter1_count=0,
        filter2_count=0,
        joint_count=0,
        total_count=100,
    )
    mock_store.calculate_trace_filter_correlation.return_value = expected_result

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()

        result = client.calculate_trace_filter_correlation(
            experiment_ids=["789"],
            filter_string1="error = true",
            filter_string2="duration > 5000",
        )

        mock_store.calculate_trace_filter_correlation.assert_called_once_with(
            experiment_ids=["789"],
            filter_string1="error = true",
            filter_string2="duration > 5000",
            base_filter=None,
        )

        assert result == expected_result
        assert result.filter1_count == 0
        assert result.filter2_count == 0
        assert result.joint_count == 0
        assert result.total_count == 100


@pytest.mark.parametrize("sql_warehouse_id", [None, "some-warehouse-id"])
def test_tracing_client_search_traces_with_model_id(monkeypatch, sql_warehouse_id: str | None):
    if sql_warehouse_id:
        monkeypatch.setenv(MLFLOW_TRACING_SQL_WAREHOUSE_ID.name, sql_warehouse_id)
    else:
        monkeypatch.delenv(MLFLOW_TRACING_SQL_WAREHOUSE_ID.name, raising=False)
    mock_store = Mock()
    mock_store.search_traces.return_value = ([], None)

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient()
        client.search_traces(model_id="model_id")

    mock_store.search_traces.assert_called_once_with(
        experiment_ids=None,
        filter_string="request_metadata.`mlflow.modelId` = 'model_id'"
        if sql_warehouse_id is None
        else None,
        max_results=SEARCH_TRACES_DEFAULT_MAX_RESULTS,
        order_by=None,
        page_token=None,
        model_id="model_id" if sql_warehouse_id else None,
        locations=None,
    )


@skip_when_testing_trace_sdk
def test_tracing_client_get_trace_with_database_stored_spans():
    client = TracingClient()

    experiment_id = mlflow.create_experiment("test")
    trace_id = f"tr-{uuid.uuid4().hex}"

    store = client.store

    otel_span = OTelReadableSpan(
        name="test_span",
        context=trace_api.SpanContext(
            trace_id=12345,
            span_id=111,
            is_remote=False,
            trace_flags=trace_api.TraceFlags(1),
        ),
        parent=None,
        attributes={
            "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
            "llm.model_name": "test-model",
            "custom.attribute": "test-value",
        },
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        resource=None,
    )

    span = create_mlflow_span(otel_span, trace_id, "LLM")

    store.log_spans(experiment_id, [span])

    trace = client.get_trace(trace_id)

    assert trace.info.trace_id == trace_id
    assert trace.info.tags.get(TraceTagKey.SPANS_LOCATION) == SpansLocation.TRACKING_STORE

    assert len(trace.data.spans) == 1
    loaded_span = trace.data.spans[0]

    assert loaded_span.name == "test_span"
    assert loaded_span.trace_id == trace_id
    assert loaded_span.start_time_ns == 1_000_000_000
    assert loaded_span.end_time_ns == 2_000_000_000
    assert loaded_span.attributes.get("llm.model_name") == "test-model"
    assert loaded_span.attributes.get("custom.attribute") == "test-value"


@skip_when_testing_trace_sdk
def test_tracing_client_get_trace_error_handling():
    client = TracingClient()

    experiment_id = mlflow.create_experiment("test")
    trace_id = f"tr-{uuid.uuid4().hex}"

    store = client.store

    otel_span = OTelReadableSpan(
        name="test_span",
        context=trace_api.SpanContext(
            trace_id=12345,
            span_id=111,
            is_remote=False,
            trace_flags=trace_api.TraceFlags(1),
        ),
        parent=None,
        attributes={
            "mlflow.traceRequestId": json.dumps(trace_id, cls=TraceJSONEncoder),
            "llm.model_name": "test-model",
            "custom.attribute": "test-value",
        },
        start_time=1_000_000_000,
        end_time=2_000_000_000,
        resource=None,
    )

    span = create_mlflow_span(otel_span, trace_id, "LLM")

    store.log_spans(experiment_id, [span])
    trace = client.get_trace(trace_id)
    trace_info = trace.info
    trace_info.trace_metadata[TraceMetadataKey.SIZE_STATS] = json.dumps({
        TraceSizeStatsKey.NUM_SPANS: 2
    })
    store.start_trace(trace_info)

    with pytest.raises(
        MlflowException, match=rf"Trace with ID {trace_id} is not fully exported yet"
    ):
        client.get_trace(trace_id)


def _experiment(tags=None):
    return Experiment(
        experiment_id="123",
        name="test",
        artifact_location="file:/tmp",
        lifecycle_stage="active",
        tags=[ExperimentTag(k, v) for k, v in (tags or {}).items()],
    )


def _uc_experiment(destination_path="cat.sch.tbl"):
    return _experiment(tags={MLFLOW_EXPERIMENT_DATABRICKS_TRACE_DESTINATION_PATH: destination_path})


def test_resolve_uc_trace_location_returns_full_table_prefix():
    mock_store = Mock()
    mock_store.get_experiment.return_value = _uc_experiment()

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="databricks")
        assert client._resolve_uc_trace_location("123") == "cat.sch.tbl"

    mock_store.get_experiment.assert_called_once_with("123")


def test_resolve_uc_trace_location_returns_none_for_non_uc_experiment():
    mock_store = Mock()
    mock_store.get_experiment.return_value = _experiment()

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="databricks")
        assert client._resolve_uc_trace_location("123") is None


def test_resolve_uc_trace_location_returns_none_when_table_prefix_missing():
    experiment = _experiment()
    # A schema-only location has no table prefix, so `full_table_prefix` raises.
    experiment.trace_location = UnityCatalog("cat", "sch", table_prefix=None)
    mock_store = Mock()
    mock_store.get_experiment.return_value = experiment

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="databricks")
        assert client._resolve_uc_trace_location("123") is None


def test_resolve_uc_trace_location_returns_schema_for_schema_only_link():
    mock_store = Mock()
    mock_store.get_experiment.return_value = _uc_experiment(destination_path="cat.sch")

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="databricks")
        assert client._resolve_uc_trace_location("123") == "cat.sch"


def test_get_trace_resolves_schema_only_link_from_active_experiment():
    mock_store = Mock()
    mock_store.get_experiment.return_value = _uc_experiment(destination_path="cat.sch")
    mock_store.batch_get_traces.return_value = ["dummy_trace"]

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client._resolve_tracking_uri", return_value="databricks"),
        patch("mlflow.tracing.fluent.get_tracking_uri", return_value="databricks"),
        patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"),
    ):
        assert mlflow.get_trace("tr-abc") == "dummy_trace"

    mock_store.batch_get_traces.assert_called_once_with(["trace:/cat.sch/tr-abc"], "cat.sch")


def test_get_trace_warns_with_tried_location_when_not_in_active_experiment(monkeypatch):
    monkeypatch.setenv("MLFLOW_GET_TRACE_OTEL_RETRY_TIMEOUT_SECONDS", "0")
    mock_store = Mock()
    mock_store.get_experiment.return_value = _uc_experiment()
    mock_store.batch_get_traces.return_value = []

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client._resolve_tracking_uri", return_value="databricks"),
        patch("mlflow.tracing.fluent.get_tracking_uri", return_value="databricks"),
        patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"),
        patch("mlflow.tracing.fluent._logger.warning") as mock_warning,
    ):
        assert mlflow.get_trace("tr-abc") is None

    message = mock_warning.call_args[0][0]
    assert "looked up in `cat.sch.tbl`" in message
    assert "trace:/<catalog>.<schema>[.<table_prefix>]/<trace_id>" in message


def test_resolve_uc_trace_location_skips_non_databricks_tracking():
    mock_store = Mock()

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="sqlite:///mlflow.db")
        assert client._resolve_uc_trace_location("123") is None

    mock_store.get_experiment.assert_not_called()


def test_resolve_uc_trace_location_handles_missing_experiment_id():
    mock_store = Mock()

    with patch("mlflow.tracing.client._get_store", return_value=mock_store):
        client = TracingClient(tracking_uri="databricks")
        assert client._resolve_uc_trace_location(None) is None

    mock_store.get_experiment.assert_not_called()


def test_get_trace_resolves_uc_location_from_active_experiment():
    mock_store = Mock()
    mock_store.get_experiment.return_value = _uc_experiment()
    mock_store.batch_get_traces.return_value = ["dummy_trace"]

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client._resolve_tracking_uri", return_value="databricks"),
        patch("mlflow.tracing.fluent.get_tracking_uri", return_value="databricks"),
        patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"),
    ):
        assert mlflow.get_trace("tr-abc") == "dummy_trace"

    mock_store.batch_get_traces.assert_called_once_with(
        ["trace:/cat.sch.tbl/tr-abc"], "cat.sch.tbl"
    )


def test_get_trace_skips_uc_resolution_for_non_databricks_tracking():
    mock_store = Mock()
    mock_store.get_trace_info.side_effect = MlflowException("not found")

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.fluent.get_tracking_uri", return_value="sqlite:///mlflow.db"),
        patch("mlflow.tracing.fluent._resolve_uc_trace_id") as mock_resolve,
    ):
        assert mlflow.get_trace("tr-abc", silent=True) is None

    mock_resolve.assert_not_called()


def test_resolve_uc_trace_id_passes_through_already_qualified_id():
    from mlflow.tracing.fluent import _resolve_uc_trace_id

    with patch("mlflow.tracing.client.TracingClient._resolve_uc_trace_location") as mock_resolve:
        assert _resolve_uc_trace_id("trace:/cat.sch.tbl/tr-abc") == "trace:/cat.sch.tbl/tr-abc"

    mock_resolve.assert_not_called()


def test_resolve_uc_trace_id_passes_through_when_no_uc_location():
    from mlflow.tracing.fluent import _resolve_uc_trace_id

    mock_store = Mock()
    mock_store.get_experiment.return_value = _experiment()

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client._resolve_tracking_uri", return_value="databricks"),
        patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"),
    ):
        assert _resolve_uc_trace_id("tr-abc") == "tr-abc"


@pytest.mark.parametrize("silent", [True, False])
def test_get_trace_returns_none_for_malformed_v4_id_on_databricks(silent):
    # A malformed V4 ID must not escape `get_trace` as an exception. UC resolution leaves it
    # untouched, so `TracingClient.get_trace` is the single place that rejects it, and that
    # error is handled by `get_trace` to return None as documented.
    mock_store = Mock()

    with (
        patch("mlflow.tracing.client._get_store", return_value=mock_store),
        patch("mlflow.tracing.client._resolve_tracking_uri", return_value="databricks"),
        patch("mlflow.tracing.fluent.get_tracking_uri", return_value="databricks"),
        patch("mlflow.tracking.fluent._get_experiment_id", return_value="123"),
    ):
        assert mlflow.get_trace("trace:/malformed", silent=silent) is None

    # The ID never resolved to a UC location, so no experiment lookup should have occurred.
    mock_store.get_experiment.assert_not_called()
    mock_store.batch_get_traces.assert_not_called()


def test_resolve_uc_trace_id_passes_through_malformed_v4_id():
    from mlflow.tracing.fluent import _resolve_uc_trace_id

    with patch("mlflow.tracing.client.TracingClient._resolve_uc_trace_location") as mock_resolve:
        assert _resolve_uc_trace_id("trace:/malformed") == "trace:/malformed"

    mock_resolve.assert_not_called()


def test_issue_client_forwards_extended_options():
    store = Mock()
    with patch("mlflow.tracing.client._get_store", return_value=store) as get_store:
        client = TracingClient()
        get_store.assert_called_once()
        client._create_issue(
            "0",
            "Title",
            "Description",
            issue_id="iss-chosen",
            last_seen_timestamp=0,
        )
        store.create_issue.assert_called_once()
        assert "source_id" not in store.create_issue.call_args.kwargs
        assert store.create_issue.call_args.kwargs["issue_id"] == "iss-chosen"
        assert store.create_issue.call_args.kwargs["last_seen_timestamp"] == 0
        client._update_issue(
            "iss-chosen", categories=[], metadata={"key": "value"}, delete_metadata_keys=["owner"]
        )
        store.update_issue.assert_called_once_with(
            issue_id="iss-chosen",
            categories=[],
            metadata={"key": "value"},
            delete_metadata_keys=["owner"],
        )
        client._search_issues("0", statuses=["pending"], include_total_count=True, view="basic")
        store.search_issues.assert_called_once_with(
            experiment_id="0",
            statuses=["pending"],
            include_trace_count=False,
            include_total_count=True,
            view="basic",
        )


@pytest.mark.parametrize(
    ("tracking_uri", "expected_server_uri"),
    [
        ("databricks://my-profile", "databricks://my-profile"),
        ("http://localhost:5000", "databricks"),
    ],
)
def test_volume_files_uses_databricks_credentials_for_the_tracking_uri(
    tracking_uri, expected_server_uri
):
    with (
        patch(
            "mlflow.utils.databricks_utils.get_databricks_workspace_client_config"
        ) as mock_config,
        patch("databricks.sdk.WorkspaceClient") as mock_workspace_client,
    ):
        files = TracingClient(tracking_uri)._volume_files

    mock_config.assert_called_once_with(expected_server_uri)
    mock_workspace_client.assert_called_once_with(config=mock_config.return_value)
    assert files is mock_workspace_client.return_value.files


@pytest.mark.parametrize(
    ("content_length", "expected"),
    [
        (2048, 2048),
        # databricks-sdk 0.20.0 returns the header's value as a string.
        ("2048", 2048),
        (None, None),
    ],
)
def test_get_volume_file_size_returns_an_int(content_length, expected):
    files = Mock()
    files.get_metadata.return_value.content_length = content_length

    with patch.object(TracingClient, "_volume_files", files):
        size = TracingClient("databricks")._get_volume_file_size(
            "/Volumes/main/claims/photos/claim_1.png"
        )

    assert size == expected


def test_download_volume_file_wraps_unexpected_errors():
    client = TracingClient("databricks")
    files = Mock()
    files.download.side_effect = ConnectionError("connection reset")

    with (
        patch.object(TracingClient, "_volume_files", files),
        pytest.raises(
            MlflowException,
            match="from the Unity Catalog Volume main.claims.photos: connection reset",
        ),
    ):
        client._download_volume_file("/Volumes/main/claims/photos/claim_1.png")
