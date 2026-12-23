import base64
import copy
import json
import threading
from unittest import mock

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

import mlflow
from mlflow.entities import GatewayEndpointModelConfig, GatewayModelLinkageType
from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
)
from mlflow.gateway import budget_tracker
from mlflow.server.gateway_api import gateway_router
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import SpanAttributeKey

from tests.server.test_gateway_api import _setup_db_guardrail, _SimpleScorer
from tests.tracing.test_model_request import NATIVE_REQUESTS, MockModelProvider

pytestmark = pytest.mark.notrackingurimock


@pytest.fixture
def replay_gateway(monkeypatch, tmp_path, db_uri):
    monkeypatch.setenv("MLFLOW_ENABLE_SPAN_REPLAY", "true")
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-gateway-replay")
    mlflow.set_tracking_uri(db_uri)
    store = SqlAlchemyStore(db_uri, (tmp_path / "artifacts").as_uri())
    server = MockModelProvider()
    worker = threading.Thread(
        target=server.serve_forever, daemon=True, name="replay-gateway-provider"
    )
    worker.start()
    base_url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("AWS_ENDPOINT_URL_BEDROCK_RUNTIME", base_url)
    app = FastAPI()
    app.include_router(gateway_router)
    try:
        with TestClient(app) as client:
            yield client, store, server, base_url
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=5)


def _endpoint(
    store, base_url, protocol="openai_chat", *, usage_tracking=False, exclude_content=False
):
    provider, model, api_base = {
        "openai_chat": ("openai", "gpt-4o-mini", base_url + "/v1"),
        "openai_responses": ("openai", "gpt-4o-mini", base_url + "/v1"),
        "anthropic_messages": ("anthropic", "claude-sonnet-4-5", base_url + "/v1"),
        "gemini_generate_content": ("gemini", "gemini-2.5-flash", base_url + "/v1beta/models"),
        "bedrock_converse": ("bedrock", "anthropic.claude-3-5-sonnet-20241022-v2:0", None),
    }[protocol]
    if provider == "bedrock":
        secret_value = {"aws_access_key_id": "local-test", "aws_secret_access_key": "local-test"}
        auth_config = {"auth_mode": "access_keys", "aws_region_name": "us-east-1"}
    else:
        secret_value = {"api_key": "local-test"}
        auth_config = {"api_base": api_base}
    secret = store.create_gateway_secret(
        secret_name="replay-key",
        secret_value=secret_value,
        provider=provider,
        auth_config=auth_config,
    )
    definition = store.create_gateway_model_definition(
        name="replay-model",
        secret_id=secret.secret_id,
        provider=provider,
        model_name=model,
    )
    experiment_id = store.create_experiment("gateway-replay") if usage_tracking else None
    return store.create_gateway_endpoint(
        name="replay-target",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=definition.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
        usage_tracking=usage_tracking,
        exclude_content=exclude_content,
        experiment_id=experiment_id,
    )


def _body(protocol, payload_json, source_model=None):
    return {
        "endpoint_name": "replay-target",
        "protocol": protocol,
        "payload_json": payload_json,
        "source_model": source_model,
    }


@pytest.mark.parametrize(("protocol", "path", "payload"), NATIVE_REQUESTS)
def test_native_requests_round_trip_through_gateway(replay_gateway, protocol, path, payload):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url, protocol)
    original = copy.deepcopy(payload)
    response = client.post(
        "/gateway/replay", json=_body(protocol, json.dumps(payload), payload.get("model"))
    )
    assert response.status_code == 200, response.text
    expected = copy.deepcopy(payload)
    if "model" in expected:
        expected["model"] = (
            "claude-sonnet-4-5" if protocol == "anthropic_messages" else "gpt-4o-mini"
        )
    assert server.captured[-1]["body"] == expected
    assert payload == original


@pytest.mark.parametrize(
    "payload",
    [
        "[]",
        "null",
        '{"messages":[],"seed":NaN}',
        '{"messages":[],"seed":1e309}',
        '{"messages":[],"temperature":0.123456789012345678901}',
        '{"messages":[],"messages":[{"role":"user","content":"ambiguous"}]}',
    ],
)
def test_invalid_or_imprecise_json_never_reaches_the_provider(replay_gateway, payload):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url)
    response = client.post("/gateway/replay", json=_body("openai_chat", payload))
    assert response.status_code == 400
    assert server.captured == []


def test_disabled_replay_never_reaches_the_provider(replay_gateway, monkeypatch):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url)
    monkeypatch.setenv("MLFLOW_ENABLE_SPAN_REPLAY", "false")
    response = client.post("/gateway/replay", json=_body("openai_chat", '{"messages":[]}'))
    assert response.status_code == 404
    assert server.captured == []


def test_incompatible_target_is_rejected_before_transport(replay_gateway):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url, "gemini_generate_content")
    response = client.post("/gateway/replay", json=_body("openai_chat", '{"messages":[]}'))
    assert response.status_code == 400
    assert server.captured == []


def test_bedrock_media_is_encoded_once_by_the_real_sdk(replay_gateway):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url, "bedrock_converse")
    image = base64.b64encode(b"local-image-fixture").decode()
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"text": "Describe this image."},
                    {"image": {"format": "png", "source": {"bytes": image}}},
                ],
            }
        ],
        "additionalModelRequestFields": {"literal": image},
    }
    response = client.post("/gateway/replay", json=_body("bedrock_converse", json.dumps(payload)))
    assert response.status_code == 200, response.text
    assert server.captured[0]["body"] == payload


def test_replay_applies_pre_llm_guardrails(replay_gateway):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url)
    _setup_db_guardrail(store, "replay-target", "BEFORE", "VALIDATION")
    # The external LLM judge is deterministic here; the stored guardrail and runner are real.
    scorer = _SimpleScorer(passing=False)
    with mock.patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=scorer):
        response = client.post("/gateway/replay", json=_body("openai_chat", '{"messages":[]}'))
    assert response.status_code == 400
    assert scorer.call_count == 1
    assert server.captured == []


def test_replay_content_exclusion_removes_requests_from_persisted_traces(replay_gateway):
    client, store, _, base_url = replay_gateway
    endpoint = _endpoint(store, base_url, usage_tracking=True, exclude_content=True)
    payload = '{"messages":[{"role":"user","content":"private replay input"}]}'
    response = client.post("/gateway/replay", json=_body("openai_chat", payload))
    assert response.status_code == 200, response.text
    mlflow.flush_trace_async_logging()
    traces = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert len(traces) == 1
    for span in traces[0].data.spans:
        assert span.inputs is None
        assert span.outputs is None
        assert span.get_attribute(SpanAttributeKey.MODEL_REQUEST) is None
    assert "private replay input" not in json.dumps(traces[0].to_dict())


def test_replay_applies_post_llm_guardrails(replay_gateway):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url)
    _setup_db_guardrail(store, "replay-target", "AFTER", "VALIDATION")
    scorer = _SimpleScorer(passing=False)
    with mock.patch("mlflow.genai.scorers.base.Scorer.model_validate", return_value=scorer):
        response = client.post("/gateway/replay", json=_body("openai_chat", '{"messages":[]}'))
    assert response.status_code == 400
    assert scorer.call_count == 1
    assert len(server.captured) == 1


def test_replay_enforces_exceeded_budgets_before_transport(replay_gateway, monkeypatch):
    client, store, server, base_url = replay_gateway
    _endpoint(store, base_url)
    monkeypatch.setattr(budget_tracker, "_budget_tracker", None)
    policy = store.create_budget_policy(
        budget_unit=BudgetUnit.USD,
        budget_amount=1.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.HOURS, value=1),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.REJECT,
    )
    tracker = budget_tracker.get_budget_tracker()
    tracker.refresh_policies([policy])
    tracker.record_cost(2.0)
    response = client.post("/gateway/replay", json=_body("openai_chat", '{"messages":[]}'))
    assert response.status_code == 429, response.text
    assert server.captured == []
