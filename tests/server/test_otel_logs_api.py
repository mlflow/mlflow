import base64
import gzip
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest
import sqlalchemy
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.protobuf.json_format import MessageToDict
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from mlflow.exceptions import MlflowNotImplementedException
from mlflow.server.fastapi_app import add_fastapi_workspace_middleware
from mlflow.server.otel_api import otel_router
from mlflow.server.otel_logs_api import otel_logs_router
from mlflow.store.tracing.abstract_store import SpanEventAppend
from mlflow.store.tracking.dbmodels.models import SqlPendingSpanEvent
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
    )

    assert response.partial_success.rejected_log_records == 2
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


def test_resent_log_records_are_not_duplicated(client, store, experiment_id):
    _ingest_trace(client, experiment_id)
    record = {"event_name": "gen_ai.choice", "attributes": {"index": 0}}

    _post_logs(client, experiment_id, record)
    response = _post_logs(client, experiment_id, record, {**record, "time": 1_600})

    assert response.partial_success.rejected_log_records == 0
    assert [ts for _, ts, _ in _span_events(store, "chat gpt-5")] == [1_500, 1_600]


def test_appended_message_events_are_translated_into_span_inputs(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    _post_logs(
        client,
        experiment_id,
        {"event_name": "gen_ai.user.message", "body": {"content": "hi", "role": "user"}},
    )

    span = next(s for s in store.get_trace(_MLFLOW_TRACE_ID).data.spans if s.name == "chat gpt-5")
    assert span.inputs == [{"role": "user", "content": "hi"}]


def test_message_events_split_across_posts_are_all_translated_into_span_inputs(
    client, store, experiment_id
):
    _ingest_trace(client, experiment_id)

    for role in ["system", "user"]:
        _post_logs(
            client,
            experiment_id,
            {"event_name": f"gen_ai.{role}.message", "body": {"content": role, "role": role}},
        )

    span = next(s for s in store.get_trace(_MLFLOW_TRACE_ID).data.spans if s.name == "chat gpt-5")
    assert span.inputs == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]


def test_root_span_messages_split_across_posts_refresh_the_request_preview(
    client, store, experiment_id
):
    _ingest_trace(client, experiment_id)

    for role in ["system", "user"]:
        _post_logs(
            client,
            experiment_id,
            {
                "span_id": _ROOT_SPAN_ID,
                "event_name": f"gen_ai.{role}.message",
                "body": {"content": role, "role": role},
            },
        )

    trace = store.get_trace(_MLFLOW_TRACE_ID)
    root = next(s for s in trace.data.spans if s.parent_id is None)
    assert root.inputs == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "user"},
    ]
    assert json.loads(trace.info.request_preview) == root.inputs


def test_stores_without_event_appends_return_501(client, store, experiment_id, monkeypatch):
    def append_span_events(location, events):
        raise MlflowNotImplementedException()

    monkeypatch.setattr(store, "append_span_events", append_span_events)

    response = client.post(
        OTLP_LOGS_PATH,
        content=_build_logs_request({"event_name": "gen_ai.choice"}).SerializeToString(),
        headers=_headers(experiment_id),
    )

    assert response.status_code == 501
    assert response.json()["detail"].startswith("OTLP log ingestion is not supported by")


def test_concurrent_appends_to_one_span_keep_every_event(client, store, experiment_id):
    _ingest_trace(client, experiment_id)
    events = [
        SpanEventAppend(
            trace_id=_MLFLOW_TRACE_ID,
            span_id=_CHILD_SPAN_ID.hex(),
            event={"name": "gen_ai.choice", "time_unix_nano": i, "attributes": {}},
        )
        for i in range(16)
    ]

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="append-events") as pool:
        unmatched = list(pool.map(lambda e: store.append_span_events(experiment_id, [e]), events))

    assert unmatched == [0] * 16
    assert sorted(ts for _, ts, _ in _span_events(store, "chat gpt-5")) == list(range(16))


def _json_logs_body(*records):
    body = MessageToDict(_build_logs_request(*records))
    # OTLP JSON uses hex for IDs instead of protobuf's base64.
    for record in body["resourceLogs"][0]["scopeLogs"][0]["logRecords"]:
        for field in ("traceId", "spanId"):
            if field in record:
                record[field] = base64.b64decode(record[field]).hex()
    return json.dumps(body)


def test_json_encoded_log_records(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    response = client.post(
        OTLP_LOGS_PATH,
        content=_json_logs_body(
            {"event_name": "gen_ai.choice", "attributes": {"index": 0}},
            {"event_name": "gen_ai.choice", "trace_id": b"", "span_id": b""},
        ),
        headers=_headers(experiment_id, "application/json; charset=utf-8"),
    )

    assert response.status_code == 200
    assert response.json()["partialSuccess"]["rejectedLogRecords"] == "1"
    assert _span_events(store, "chat gpt-5") == [("gen_ai.choice", 1_500, {"index": 0})]


@pytest.mark.parametrize("content", ["[]", "{not json", '{"resourceLogs": [{"scopeLogs": 1}]}'])
def test_invalid_json_bodies_are_rejected(client, experiment_id, content):
    response = client.post(
        OTLP_LOGS_PATH, content=content, headers=_headers(experiment_id, "application/json")
    )

    assert response.status_code == 400


def _pending_event_count(store):
    with store.ManagedSessionMaker() as session:
        return session.query(SqlPendingSpanEvent).count()


def test_records_that_arrive_before_their_span_are_attached_when_it_is_logged(
    client, store, experiment_id
):
    response = _post_logs(
        client,
        experiment_id,
        {"event_name": "gen_ai.choice", "time": 1_500},
        {"event_name": "gen_ai.user.message", "span_id": b"", "body": {"content": "hi"}},
        {"event_name": "gen_ai.choice", "span_id": b"\x09" * 8},
    )
    assert response.partial_success.rejected_log_records == 0
    assert _pending_event_count(store) == 3

    _ingest_trace(client, experiment_id)

    assert _span_events(store, "chat gpt-5") == [("gen_ai.choice", 1_500, {})]
    assert _span_events(store, "invoke_agent") == [
        ("gen_ai.user.message", 1_500, {"content": "hi"})
    ]
    # The event for a span that was never logged keeps waiting.
    assert _pending_event_count(store) == 1


def test_early_records_for_unknown_experiments_return_404(client):
    response = client.post(
        OTLP_LOGS_PATH,
        content=_build_logs_request({"event_name": "gen_ai.choice"}).SerializeToString(),
        headers=_headers("123456789"),
    )
    assert response.status_code == 404


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setenv("MLFLOW_OTLP_PENDING_LOG_EVENT_TTL_SECONDS", "60")
    now = [0]
    monkeypatch.setattr(
        "mlflow.store.tracing.sqlalchemy_store.get_current_time_millis", lambda: now[0]
    )
    return now


def test_expired_pending_records_are_dropped(client, store, experiment_id, clock):
    _post_logs(client, experiment_id, {"event_name": "gen_ai.choice", "time": 1})
    clock[0] = 61_000
    _post_logs(client, experiment_id, {"event_name": "gen_ai.choice", "time": 2})

    assert _pending_event_count(store) == 1


def test_expired_pending_records_are_not_attached(client, store, experiment_id, clock):
    _post_logs(client, experiment_id, {"event_name": "gen_ai.choice"})
    clock[0] = 61_000

    _ingest_trace(client, experiment_id)

    assert _span_events(store, "chat gpt-5") == []


def test_records_are_kept_when_their_span_is_logged_mid_request(client, store, experiment_id):
    # Log the trace from another connection right after the request first reads trace rows,
    # the window where a racing /v1/traces request used to get the records rejected.
    started = []

    def log_trace_after_first_trace_read(conn, cursor, statement, *args):
        if not started and "trace_info" in statement:
            started.append(True)
            thread = threading.Thread(
                target=_ingest_trace, args=(client, experiment_id), name="log-trace-mid-request"
            )
            thread.start()
            thread.join()

    sqlalchemy.event.listen(store.engine, "after_cursor_execute", log_trace_after_first_trace_read)
    try:
        response = _post_logs(client, experiment_id, {"event_name": "gen_ai.choice"})
    finally:
        sqlalchemy.event.remove(
            store.engine, "after_cursor_execute", log_trace_after_first_trace_read
        )

    assert started
    assert response.partial_success.rejected_log_records == 0
    assert _span_events(store, "chat gpt-5") == [("gen_ai.choice", 1_500, {})]
    assert _pending_event_count(store) == 0


def test_span_ingest_succeeds_when_attaching_pending_records_fails(
    client, store, experiment_id, monkeypatch
):
    _post_logs(client, experiment_id, {"event_name": "gen_ai.choice"})
    monkeypatch.setattr(
        store.trace_store, "_drain_pending_span_events", mock.Mock(side_effect=RuntimeError)
    )

    _ingest_trace(client, experiment_id)

    assert _span_events(store, "chat gpt-5") == []
    assert _pending_event_count(store) == 1


_EVALUATION_RECORD = {
    "event_name": "gen_ai.evaluation.result",
    "time": 3_000_000_000,
    "attributes": {
        "gen_ai.evaluation.name": "Relevance",
        "gen_ai.evaluation.score.value": 0.9,
        "gen_ai.evaluation.explanation": "On topic",
    },
}


def _feedback(store):
    return [
        (a.name, a.value, a.rationale, a.span_id, a.create_time_ms)
        for a in store.get_trace(_MLFLOW_TRACE_ID).info.assessments
    ]


def test_evaluation_records_become_feedback_once(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    for _ in range(2):
        _post_logs(client, experiment_id, _EVALUATION_RECORD)

    assert _feedback(store) == [("Relevance", 0.9, "On topic", _CHILD_SPAN_ID.hex(), 3_000)]
    assert [name for name, _, _ in _span_events(store, "chat gpt-5")] == [
        "gen_ai.evaluation.result"
    ]


def test_early_evaluation_records_become_feedback_when_the_span_is_logged(
    client, store, experiment_id
):
    _post_logs(client, experiment_id, _EVALUATION_RECORD)
    assert _pending_event_count(store) == 1

    _ingest_trace(client, experiment_id)

    assert _pending_event_count(store) == 0
    assert _feedback(store) == [("Relevance", 0.9, "On topic", _CHILD_SPAN_ID.hex(), 3_000)]


def test_feedback_failure_keeps_the_evaluation_event(client, store, experiment_id):
    _ingest_trace(client, experiment_id)

    with (
        mock.patch.object(
            store._sql_trace_store, "create_assessment", side_effect=RuntimeError("boom")
        ),
        mock.patch("mlflow.store.tracing.sqlalchemy_store._logger.exception") as log_exception,
    ):
        response = _post_logs(client, experiment_id, _EVALUATION_RECORD)

    assert response.partial_success.rejected_log_records == 0
    log_exception.assert_called_once()
    assert _feedback(store) == []
    assert [name for name, _, _ in _span_events(store, "chat gpt-5")] == [
        "gen_ai.evaluation.result"
    ]
