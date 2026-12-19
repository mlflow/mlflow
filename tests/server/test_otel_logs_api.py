import gzip
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from mlflow.server.fastapi_app import add_fastapi_workspace_middleware
from mlflow.server.otel_api import otel_router
from mlflow.server.otel_logs_api import otel_logs_router
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.constant import SpansLocation, TraceTagKey
from mlflow.tracing.utils.otlp import OTLP_LOGS_PATH, OTLP_TRACES_PATH, _set_otel_proto_anyvalue

_TRACE_ID = b"\x0a" * 16
_ROOT_SPAN_ID = b"\x01" * 8
_CHILD_SPAN_ID = b"\x02" * 8
_MLFLOW_TRACE_ID = "tr-" + _TRACE_ID.hex()


@pytest.fixture
def store(db_uri, tmp_path, monkeypatch):
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    monkeypatch.setattr("mlflow.server.otel_api._get_tracking_store", lambda: store)
    monkeypatch.setattr("mlflow.server.otel_logs_api._get_tracking_store", lambda: store)
    yield store
    store._dispose_engine()


@pytest.fixture
def experiment_id(store):
    return store.create_experiment("otlp-logs")


@pytest.fixture
def client():
    app = FastAPI()
    add_fastapi_workspace_middleware(app)
    app.include_router(otel_router)
    app.include_router(otel_logs_router)
    return TestClient(app)


def _headers(experiment_id, content_type="application/x-protobuf"):
    return {"Content-Type": content_type, "X-MLflow-Experiment-Id": experiment_id}


def _ingest_trace(client, experiment_id):
    request = ExportTraceServiceRequest()
    spans = request.resource_spans.add().scope_spans.add().spans
    for span_id, parent_id, name in [
        (_ROOT_SPAN_ID, b"", "invoke_agent"),
        (_CHILD_SPAN_ID, _ROOT_SPAN_ID, "chat gpt-5"),
    ]:
        span = spans.add()
        span.trace_id = _TRACE_ID
        span.span_id = span_id
        span.parent_span_id = parent_id
        span.name = name
        span.start_time_unix_nano = 1_000
        span.end_time_unix_nano = 2_000
    response = client.post(
        OTLP_TRACES_PATH, content=request.SerializeToString(), headers=_headers(experiment_id)
    )
    assert response.status_code == 200


def _build_logs_request(*records):
    request = ExportLogsServiceRequest()
    log_records = request.resource_logs.add().scope_logs.add().log_records
    for record in records:
        log_record = log_records.add()
        log_record.time_unix_nano = record.get("time", 1_500)
        log_record.trace_id = record.get("trace_id", _TRACE_ID)
        log_record.span_id = record.get("span_id", _CHILD_SPAN_ID)
        log_record.event_name = record.get("event_name", "")
        if "body" in record:
            _set_otel_proto_anyvalue(log_record.body, record["body"])
        for key, value in record.get("attributes", {}).items():
            attr = log_record.attributes.add()
            attr.key = key
            _set_otel_proto_anyvalue(attr.value, value)
    return request


def _post_logs(client, experiment_id, *records):
    response = client.post(
        OTLP_LOGS_PATH,
        content=_build_logs_request(*records).SerializeToString(),
        headers=_headers(experiment_id),
    )
    assert response.status_code == 200
    parsed = ExportLogsServiceResponse()
    parsed.ParseFromString(response.content)
    return parsed


def _span_events(store, name):
    trace = store.get_trace(_MLFLOW_TRACE_ID)
    span = next(s for s in trace.data.spans if s.name == name)
    return [(e.name, e.timestamp, e.attributes) for e in span.events]


def test_log_record_attaches_event_to_referenced_span(client, store, experiment_id):
    _ingest_trace(client, experiment_id)
    info_before = store.get_trace(_MLFLOW_TRACE_ID).info
    messages = [{"role": "user", "parts": [{"type": "text", "content": "hi"}]}]

    response = _post_logs(
        client,
        experiment_id,
        {
            "event_name": "gen_ai.client.inference.operation.details",
            "attributes": {
                "gen_ai.input.messages": messages,
                "gen_ai.request.model": "gpt-5",
                "raw": b"\x00\xff",
                "parts": [b"\x01", 1],
            },
        },
    )

    assert response.partial_success.rejected_log_records == 0
    assert _span_events(store, "chat gpt-5") == [
        (
            "gen_ai.client.inference.operation.details",
            1_500,
            {
                "gen_ai.input.messages": json.dumps(messages),
                "gen_ai.request.model": "gpt-5",
                "raw": "AP8=",
                "parts": json.dumps(["AQ==", 1]),
            },
        )
    ]
    assert _span_events(store, "invoke_agent") == []
    info_after = store.get_trace(_MLFLOW_TRACE_ID).info
    assert (info_after.state, info_after.execution_duration) == (
        info_before.state,
        info_before.execution_duration,
    )


def test_legacy_event_name_attribute_and_map_body(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    _post_logs(
        client,
        experiment_id,
        {
            "attributes": {"event.name": "gen_ai.user.message", "gen_ai.system": "openai"},
            "body": {"content": "hi", "role": "user"},
        },
        {"event_name": "gen_ai.choice", "body": "plain text"},
    )

    assert _span_events(store, "chat gpt-5") == [
        (
            "gen_ai.user.message",
            1_500,
            {"gen_ai.system": "openai", "content": "hi", "role": "user"},
        ),
        ("gen_ai.choice", 1_500, {"body": "plain text"}),
    ]


def test_gzipped_record_without_span_id_attaches_to_root_span(client, store, experiment_id):
    _ingest_trace(client, experiment_id)
    request = _build_logs_request({
        "event_name": "gen_ai.evaluation.result",
        "span_id": b"",
        "time": 0,
    })
    request.resource_logs[0].scope_logs[0].log_records[0].observed_time_unix_nano = 1_700

    response = client.post(
        OTLP_LOGS_PATH,
        content=gzip.compress(request.SerializeToString()),
        headers={**_headers(experiment_id), "Content-Encoding": "gzip"},
    )

    assert response.status_code == 200
    assert _span_events(store, "invoke_agent") == [("gen_ai.evaluation.result", 1_700, {})]


def test_unattachable_log_records_are_reported_as_rejected(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    response = _post_logs(
        client,
        experiment_id,
        {"event_name": "gen_ai.choice"},
        {"body": "application log line without an event name"},
        {"event_name": "gen_ai.choice", "trace_id": b"", "span_id": b""},
        {"event_name": "gen_ai.choice", "span_id": b"\x09" * 8},
        {"event_name": "gen_ai.choice", "trace_id": b"\x0b" * 16},
    )

    assert response.partial_success.rejected_log_records == 4
    assert response.partial_success.error_message
    assert [name for name, _, _ in _span_events(store, "chat gpt-5")] == ["gen_ai.choice"]


def test_requests_over_the_record_limit_are_rejected(client, store, experiment_id, monkeypatch):
    monkeypatch.setenv("MLFLOW_OTLP_MAX_LOG_RECORDS_PER_REQUEST", "1")
    _ingest_trace(client, experiment_id)
    request = _build_logs_request({"event_name": "gen_ai.choice"}, {"event_name": "gen_ai.choice"})

    response = client.post(
        OTLP_LOGS_PATH, content=request.SerializeToString(), headers=_headers(experiment_id)
    )

    assert response.status_code == 413
    assert _span_events(store, "chat gpt-5") == []


def test_records_for_other_experiments_or_non_db_traces_are_rejected(client, store, experiment_id):
    _ingest_trace(client, experiment_id)
    other_experiment_id = store.create_experiment("other")

    response = _post_logs(client, other_experiment_id, {"event_name": "gen_ai.choice"})
    assert response.partial_success.rejected_log_records == 1

    store.set_trace_tag(
        _MLFLOW_TRACE_ID, TraceTagKey.SPANS_LOCATION, SpansLocation.ARTIFACT_REPO.value
    )
    response = _post_logs(client, experiment_id, {"event_name": "gen_ai.choice"})
    assert response.partial_success.rejected_log_records == 1
