import json

import pytest

from tests.tracing.otel.genai_semconv_conformance.samples import (
    ANY_SAMPLES,
    ATTRIBUTE_SPECS,
    MANIFEST,
    ingest,
    sample_event_attributes,
    sample_value,
    to_otlp_value,
)


def test_manifest_declares_the_supported_spec_version():
    assert MANIFEST["spec_version"] == "0.1.0"
    unreleased = {k for k, v in ATTRIBUTE_SPECS.items() if v.get("unreleased")}
    assert unreleased == {
        "gen_ai.agent.invocation.root",
        "gen_ai.memory.query.text_ref",
        "gen_ai.memory.records_ref",
        "gen_ai.prompt.variables_ref",
        "gen_ai.request.service_tier",
        "gen_ai.response.service_tier",
        "gen_ai.retrieval.documents_ref",
        "gen_ai.retrieval.query.text_ref",
        "gen_ai.tool.call.arguments_ref",
        "gen_ai.tool.call.result_ref",
    }


def test_every_structured_attribute_has_a_sample():
    assert set(ANY_SAMPLES) == {k for k, v in ATTRIBUTE_SPECS.items() if v["type"] == "any"}


@pytest.mark.parametrize("key", list(ATTRIBUTE_SPECS))
def test_attribute_is_stored_verbatim(key: str):
    sample = sample_value(key)
    _, span_dict = ingest({key: to_otlp_value(key, sample)})
    assert json.loads(span_dict["attributes"][key]) == sample


@pytest.mark.parametrize("name", list(MANIFEST["events"]))
def test_event_is_stored_verbatim(name: str):
    attributes = sample_event_attributes(name)
    _, span_dict = ingest({}, events=[{"name": name, "attributes": attributes}])
    assert [(e["name"], e["attributes"]) for e in span_dict["events"]] == [(name, attributes)]


@pytest.mark.parametrize("operation", list(MANIFEST["operation_names"]))
def test_operation_name_is_stored_verbatim(operation: str):
    _, span_dict = ingest({"gen_ai.operation.name": operation})
    assert json.loads(span_dict["attributes"]["gen_ai.operation.name"]) == operation
