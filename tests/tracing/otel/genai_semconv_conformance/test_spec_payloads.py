import json
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

from mlflow.entities import Span
from mlflow.server.otel_api import otel_router
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.utils.otlp import OTLP_TRACES_PATH, _set_otel_proto_anyvalue

from tests.tracing.otel.genai_semconv_conformance.expectations import ATTRIBUTES

# The spec's valid JSON-schema test cases, vendored by dev/update_genai_semconv_manifest.py.
PAYLOADS = json.loads(Path(__file__).with_name("spec_payloads.json").read_text())
CASES: dict[str, dict[str, Any]] = PAYLOADS["cases"]

# The operation whose spans carry each structured attribute.
OPERATIONS = {
    "gen_ai.input.messages": "chat",
    "gen_ai.output.messages": "chat",
    "gen_ai.system_instructions": "chat",
    "gen_ai.tool.definitions": "chat",
    "gen_ai.prompt.variables": "chat",
    "gen_ai.tool.call.arguments": "execute_tool",
    "gen_ai.tool.call.result": "execute_tool",
    "gen_ai.retrieval.documents": "retrieval",
    "gen_ai.memory.records": "search_memory",
}

# Where MLflow shows each attribute that expectations.py classifies as mapped.
FEATURES = {
    "gen_ai.input.messages": lambda span: span.inputs,
    "gen_ai.output.messages": lambda span: span.outputs,
    "gen_ai.tool.call.arguments": lambda span: span.inputs,
    "gen_ai.tool.call.result": lambda span: span.outputs,
}

_TRACE_ID = bytes(range(16))


@pytest.fixture
def store(db_uri, tmp_path, monkeypatch):
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    monkeypatch.setattr("mlflow.server.otel_api._get_tracking_store", lambda: store)
    yield store
    store._dispose_engine()


def _ingest(store: SqlAlchemyStore, attribute: str, document: Any) -> Span:
    experiment_id = store.create_experiment("genai-semconv-spec-payloads")
    request = ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id = _TRACE_ID
    span.span_id = b"\x01" * 8
    span.name = OPERATIONS[attribute]
    span.start_time_unix_nano = 1_000
    span.end_time_unix_nano = 2_000
    # Emitters send structured attributes as JSON strings.
    for key, value in [("gen_ai.operation.name", span.name), (attribute, json.dumps(document))]:
        attr = span.attributes.add()
        attr.key = key
        _set_otel_proto_anyvalue(attr.value, value)

    app = FastAPI()
    app.include_router(otel_router)
    response = TestClient(app).post(
        OTLP_TRACES_PATH,
        content=request.SerializeToString(),
        headers={"Content-Type": "application/x-protobuf", "X-MLflow-Experiment-Id": experiment_id},
    )
    assert response.status_code == 200
    [stored] = store.get_trace("tr-" + _TRACE_ID.hex()).data.spans
    return stored


def test_every_payload_attribute_has_an_operation():
    assert {case["attribute"] for case in CASES.values()} == set(OPERATIONS)
    mapped = {key for key in OPERATIONS if ATTRIBUTES[key].level == "mapped"}
    assert set(FEATURES) == mapped


@pytest.mark.parametrize("name", list(CASES))
def test_spec_payload_is_stored_verbatim(store, name):
    case = CASES[name]
    span = _ingest(store, case["attribute"], case["document"])
    value = span.attributes[case["attribute"]]
    assert (json.loads(value) if isinstance(value, str) else value) == case["document"]


@pytest.mark.parametrize("name", [n for n, c in CASES.items() if c["attribute"] in FEATURES])
def test_spec_payload_drives_the_mlflow_feature(store, name):
    case = CASES[name]
    span = _ingest(store, case["attribute"], case["document"])
    assert FEATURES[case["attribute"]](span) == case["document"]
