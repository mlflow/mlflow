from pathlib import Path
from typing import Any

import pytest

from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.constant import TraceMetadataKey

from tests.tracing.otel.genai_semconv_conformance.expectations import (
    ATTRIBUTES,
    CHECKED_ELSEWHERE,
    EVENTS,
    OPERATION_NAMES,
    Expectation,
)
from tests.tracing.otel.genai_semconv_conformance.samples import (
    ATTRIBUTE_SPECS,
    MANIFEST,
    ingest,
    sample_event_attributes,
    sample_value,
    to_otlp_value,
)


def _params(expectations: dict[str, Expectation]) -> list[Any]:
    params = []
    for name, expectation in expectations.items():
        if expectation.check is None:
            continue
        marks = []
        if expectation.level == "gap":
            marks.append(pytest.mark.xfail(strict=True, reason=f"Known gap: {expectation.note}"))
        params.append(pytest.param(name, expectation, marks=marks, id=name))
    return params


def test_every_manifest_item_is_classified():
    assert set(ATTRIBUTES) == set(ATTRIBUTE_SPECS)
    assert set(OPERATION_NAMES) == set(MANIFEST["operation_names"])
    assert set(EVENTS) == set(MANIFEST["events"])


def test_only_mapped_and_gap_items_define_a_check():
    items = [*ATTRIBUTES.values(), *OPERATION_NAMES.values(), *EVENTS.values()]
    assert [e for e in items if e.level == "raw" and e.check is not None] == []
    assert [e for e in items if e.level == "gap" and e.check is None] == []
    unchecked = {k for k, e in ATTRIBUTES.items() if e.level == "mapped" and e.check is None}
    assert unchecked == CHECKED_ELSEWHERE
    assert all(e.check is not None for e in OPERATION_NAMES.values() if e.level == "mapped")
    assert all(e.check is not None for e in EVENTS.values() if e.level == "mapped")


@pytest.mark.parametrize(("key", "expectation"), _params(ATTRIBUTES))
def test_attribute_is_used_by_mlflow(key: str, expectation: Expectation):
    sample = sample_value(key)
    attributes = {k: to_otlp_value(k, v) for k, v in expectation.context.items()}
    attributes[key] = to_otlp_value(key, sample)
    _, span_dict = ingest(attributes)
    expectation.check(span_dict["attributes"], sample)


def test_conversation_id_sets_the_trace_session(tmp_path: Path, db_uri: str):
    store = SqlAlchemyStore(db_uri, tmp_path.joinpath("artifacts").as_uri())
    experiment_id = store.create_experiment("genai-semconv-conformance")
    span, _ = ingest({"gen_ai.conversation.id": "conv-123"})
    store.log_spans(experiment_id, [span])
    trace_info = store.get_trace_info(span.trace_id)
    assert trace_info.trace_metadata[TraceMetadataKey.TRACE_SESSION] == "conv-123"


@pytest.mark.parametrize(("operation", "expectation"), _params(OPERATION_NAMES))
def test_operation_name_sets_the_span_type(operation: str, expectation: Expectation):
    _, span_dict = ingest({"gen_ai.operation.name": operation})
    expectation.check(span_dict["attributes"], operation)


@pytest.mark.parametrize(("name", "expectation"), _params(EVENTS))
def test_event_is_used_by_mlflow(name: str, expectation: Expectation):
    attributes = sample_event_attributes(name)
    _, span_dict = ingest(
        {"gen_ai.operation.name": "chat"}, events=[{"name": name, "attributes": attributes}]
    )
    expectation.check(span_dict["attributes"], attributes)
