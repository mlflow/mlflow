from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import mlflow
from mlflow.entities import (
    FallbackConfig,
    FallbackStrategy,
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
    RoutingStrategy,
)
from mlflow.gateway.config import EndpointType, GatewayRequestType, Provider
from mlflow.gateway.constants import (
    GEMINI_DECISIONS_CHAT_ROUTE_REJECTION_DETAIL,
    SYSTEM_ONE_CHAT_ROUTE_REJECTION_DETAIL,
)
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.vertex_ai import VertexAIProvider
from mlflow.server.gateway_api import (
    _create_provider_from_endpoint_name,
    _supports_gemini_decisions,
    gateway_router,
    gemini_passthrough_decisions,
)
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig, GatewayModelConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.tracing.client import TracingClient
from mlflow.tracing.constant import (
    CostKey,
    SpanAttributeKey,
    TokenUsageKey,
    TraceMetadataKey,
)
from mlflow.utils.providers import _get_remote_cache
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock

_ROUTE = "/gateway/gemini/v1beta/decisions"

_UPSTREAMS = {
    "gemini": SimpleNamespace(
        secret={"api_key": "gemini-secret"},
        auth_config=None,
        headers={"x-goog-api-key": "gemini-secret"},
        base_url="https://generativelanguage.googleapis.com/v1beta",
        input_cost=128 * 0.1 / 1_000_000,
    ),
    "vertex_ai": SimpleNamespace(
        secret={"api_key": "unused"},
        auth_config={
            "auth_mode": "default_chain",
            "vertex_project": "my-project",
            "vertex_location": "eu",
        },
        headers={"Authorization": "Bearer vertex-token"},
        base_url="https://aiplatform.eu.rep.googleapis.com/v1beta1/projects/my-project/locations/eu",
        # Non-global Vertex locations carry the catalog's 1.1x regional uplift.
        input_cost=128 * 0.1 * 1.1 / 1_000_000,
    ),
}


def _create_model(store, provider, model_name="gemini-decision-2", name=None):
    upstream = _UPSTREAMS.get(provider)
    secret = store.create_gateway_secret(
        secret_name=f"{name or provider}-key",
        secret_value=upstream.secret if upstream else {"api_key": "key"},
        provider=provider,
        auth_config=upstream.auth_config if upstream else None,
    )
    return store.create_gateway_model_definition(
        name=name or f"{provider}-model",
        secret_id=secret.secret_id,
        provider=provider,
        model_name=model_name,
    )


@pytest.fixture(autouse=True)
def bundled_model_catalog(monkeypatch):
    # Price from this checkout's catalog, not the published one or LiteLLM's remote map.
    catalog = Path(mlflow.__file__).parent / "utils" / "model_catalog"
    monkeypatch.setenv("MLFLOW_MODEL_CATALOG_URI", catalog.as_uri())
    _get_remote_cache().clear()
    yield
    _get_remote_cache().clear()


@pytest.fixture
def vertex_token():
    with patch.object(
        VertexAIProvider, "_get_credentials", return_value=SimpleNamespace(token="vertex-token")
    ):
        yield


@pytest.fixture(params=["gemini", "vertex_ai"])
def provider(request):
    return request.param


@pytest.fixture(params=[None, "team-a"])
def endpoint(request, provider, tmp_path, db_uri, monkeypatch, vertex_token):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "gemini-decisions-test-passphrase")
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(request.param is not None).lower())
    store_class = WorkspaceAwareSqlAlchemyStore if request.param else SqlAlchemyStore
    store = store_class(db_uri, tmp_path.as_uri())
    mlflow.set_tracking_uri(db_uri)
    with WorkspaceContext(request.param):
        experiment_id = store.create_experiment("gateway/decider")
        model = _create_model(store, provider)
        endpoint = store.create_gateway_endpoint(
            name="decider",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=model.model_definition_id,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                    weight=1.0,
                )
            ],
            usage_tracking=True,
            experiment_id=experiment_id,
        )
        with patch("mlflow.server.gateway_api._get_store", return_value=store):
            yield SimpleNamespace(
                store=store,
                endpoint=endpoint,
                experiment_id=experiment_id,
                workspace=request.param,
                upstream=_UPSTREAMS[provider],
                provider=provider,
            )
    mlflow.set_tracking_uri(None)


def _request():
    return {
        "model": "decider",
        "input": "The blue mug I ordered on Monday arrived cracked on Wednesday.",
        "questions": {"is_damaged": {"type": "noul", "instructions": "Did it arrive damaged?"}},
    }


def _response():
    return {
        "answers": {"is_damaged": {"type": "noul", "noul": 0.99, "confidence": 0.99}},
        "usage": {"total_input_tokens": 128, "total_output_tokens": 0, "total_tokens": 128},
    }


def _client():
    app = FastAPI()
    app.include_router(gateway_router)
    return TestClient(app)


def test_route_credentials_usage_cost_tracing_and_budgets(endpoint):
    with (
        patch("mlflow.gateway.providers.gemini.send_request", return_value=_response()) as send,
        patch("mlflow.server.gateway_api.check_budget_limit") as budget,
    ):
        response = _client().post(
            _ROUTE,
            json=_request(),
            headers={"Authorization": "Bearer caller-token", "x-goog-api-key": "caller-key"},
        )

    assert response.status_code == 200
    assert response.json() == _response()
    send.assert_awaited_once_with(
        headers=endpoint.upstream.headers,
        base_url=endpoint.upstream.base_url,
        path="decisions",
        payload={**_request(), "model": "gemini-decision-2"},
    )
    assert budget.call_args.kwargs["workspace"] == endpoint.workspace
    assert budget.call_args.args[1].endpoint_id == endpoint.endpoint.endpoint_id

    traces = TracingClient().search_traces(locations=[endpoint.experiment_id])
    assert len(traces) == 1
    trace = traces[0]
    assert (
        trace.info.request_metadata[TraceMetadataKey.GATEWAY_REQUEST_TYPE]
        == GatewayRequestType.PASSTHROUGH_MODEL_GEMINI_DECISIONS
    )
    span = next(span for span in trace.data.spans if "action" in span.attributes)
    assert span.attributes[SpanAttributeKey.MODEL_PROVIDER] == endpoint.provider
    assert span.attributes[SpanAttributeKey.CHAT_USAGE] == {
        TokenUsageKey.INPUT_TOKENS: 128,
        TokenUsageKey.OUTPUT_TOKENS: 0,
        TokenUsageKey.TOTAL_TOKENS: 128,
    }
    cost = span.attributes[SpanAttributeKey.LLM_COST]
    assert cost[CostKey.INPUT_COST] == pytest.approx(endpoint.upstream.input_cost)
    assert cost[CostKey.OUTPUT_COST] == 0
    assert span.outputs == _response()


@pytest.mark.parametrize("endpoint", [None], indirect=True)
def test_default_catalog_prices_cost_and_budget_when_litellm_cannot(endpoint, monkeypatch):
    monkeypatch.delenv("MLFLOW_MODEL_CATALOG_URI", raising=False)
    tracker = MagicMock()
    tracker.record_cost.return_value = []
    with (
        patch("mlflow.gateway.providers.gemini.send_request", return_value=_response()),
        patch("mlflow.server.gateway_api.check_budget_limit"),
        patch("litellm.cost_per_token", side_effect=Exception("not mapped")) as litellm_cost,
        patch("mlflow.gateway.budget.get_budget_tracker", return_value=tracker),
    ):
        response = _client().post(_ROUTE, json=_request())

    assert response.status_code == 200
    assert litellm_cost.called
    trace = TracingClient().search_traces(locations=[endpoint.experiment_id])[0]
    span = next(span for span in trace.data.spans if "action" in span.attributes)
    cost = span.attributes[SpanAttributeKey.LLM_COST]
    assert cost[CostKey.TOTAL_COST] == pytest.approx(endpoint.upstream.input_cost)
    tracker.record_cost.assert_called_once()
    assert tracker.record_cost.call_args.args[0] == pytest.approx(endpoint.upstream.input_cost)
    assert tracker.record_cost.call_args.kwargs["endpoint_id"] == endpoint.endpoint.endpoint_id


@pytest.mark.parametrize("endpoint", ["team-a"], indirect=True)
@pytest.mark.parametrize("provider", ["gemini"], indirect=True)
def test_cannot_invoke_endpoint_in_another_workspace(endpoint):
    with (
        WorkspaceContext("team-b"),
        patch("mlflow.gateway.providers.gemini.send_request") as send,
    ):
        response = _client().post(_ROUTE, json=_request())
    assert response.status_code == 404
    send.assert_not_called()


@pytest.mark.parametrize("endpoint", [None], indirect=True)
@pytest.mark.parametrize("provider", ["vertex_ai"], indirect=True)
def test_falls_back_to_another_decision_model(endpoint):
    store = endpoint.store
    primary = store.get_gateway_endpoint(name="decider").model_mappings[0].model_definition
    fallback = _create_model(store, "gemini")
    store.create_gateway_endpoint(
        name="decider-with-fallback",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=primary.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            ),
            GatewayEndpointModelConfig(
                model_definition_id=fallback.model_definition_id,
                linkage_type=GatewayModelLinkageType.FALLBACK,
                weight=1.0,
                fallback_order=0,
            ),
        ],
        routing_strategy=RoutingStrategy.REQUEST_BASED_TRAFFIC_SPLIT,
        fallback_config=FallbackConfig(strategy=FallbackStrategy.SEQUENTIAL, max_attempts=2),
    )
    with patch(
        "mlflow.gateway.providers.gemini.send_request",
        side_effect=[AIGatewayException(status_code=503, detail="unavailable"), _response()],
    ) as send:
        response = _client().post(_ROUTE, json={**_request(), "model": "decider-with-fallback"})

    assert response.status_code == 200
    assert [call.kwargs["base_url"] for call in send.await_args_list] == [
        _UPSTREAMS["vertex_ai"].base_url,
        _UPSTREAMS["gemini"].base_url,
    ]
    assert [call.kwargs["headers"] for call in send.await_args_list] == [
        _UPSTREAMS["vertex_ai"].headers,
        _UPSTREAMS["gemini"].headers,
    ]


@pytest.mark.parametrize(
    ("provider", "model_name", "expected"),
    [
        (Provider.GEMINI, "gemini-decision-2", True),
        (Provider.GEMINI, "models/gemini-decision-1", False),
        (Provider.VERTEX_AI, "gemini-decision-2", True),
        (Provider.VERTEX_AI, "gemini-2.5-flash", False),
        (Provider.GEMINI, "gemini-2.5-flash", False),
        (Provider.OPENAI, "gemini-decision-2", False),
        (Provider.TYPESAFE, "jev-latest", False),
    ],
)
def test_supports_gemini_decisions(provider, model_name, expected):
    assert _supports_gemini_decisions(provider, model_name) is expected


@pytest.mark.parametrize(
    ("other_provider", "other_model"),
    [("openai", "gpt-4o"), ("typesafe", "jev-latest"), ("vertex_ai", "gemini-2.5-flash")],
)
@pytest.mark.parametrize(
    "linkage", [GatewayModelLinkageType.PRIMARY, GatewayModelLinkageType.FALLBACK]
)
@pytest.mark.asyncio
async def test_rejects_mixed_models(other_provider, other_model, linkage):
    request = MagicMock()
    request.state.cached_body = _request()
    request.state.username = None
    request.state.user_id = None
    provider = MagicMock()
    provider.passthrough = AsyncMock()
    config = GatewayEndpointConfig(
        endpoint_id="ep-test",
        endpoint_name="decider",
        models=[
            GatewayModelConfig("md-decision", "gemini", "gemini-decision-2", {"api_key": "key"}),
            GatewayModelConfig(
                "md-other", other_provider, other_model, {"api_key": "key"}, linkage_type=linkage
            ),
        ],
    )
    with (
        patch("mlflow.server.gateway_api._validate_store"),
        patch("mlflow.server.gateway_api.get_endpoint_config", return_value=config),
        patch("mlflow.server.gateway_api._create_provider", return_value=provider),
    ):
        with pytest.raises(HTTPException, match="cannot mix Gemini Decision models") as exc:
            await gemini_passthrough_decisions(request)
    assert exc.value.status_code == 400
    provider.passthrough.assert_not_called()


@pytest.mark.parametrize("body", [{"input": "x"}, {**_request(), "stream": True}])
def test_rejects_invalid_request_before_endpoint_lookup(body):
    with patch("mlflow.server.gateway_api._create_provider_from_endpoint_name") as create_provider:
        response = _client().post(_ROUTE, json=body)
    assert response.status_code == 400
    create_provider.assert_not_called()


def test_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", "false")
    assert _client().post(_ROUTE, json=_request()).status_code == 501


@pytest.mark.parametrize("endpoint", [None], indirect=True)
def test_chat_routes_reject_and_raw_proxy_accepts_decision_endpoint(endpoint):
    with (
        patch("mlflow.server.gateway_api._create_provider") as create_provider,
        pytest.raises(HTTPException, match="Gemini Decision models only support") as exc,
    ):
        _create_provider_from_endpoint_name(endpoint.store, "decider", EndpointType.LLM_V1_CHAT)
    assert exc.value.detail == GEMINI_DECISIONS_CHAT_ROUTE_REJECTION_DETAIL
    assert exc.value.detail != SYSTEM_ONE_CHAT_ROUTE_REJECTION_DETAIL
    create_provider.assert_not_called()

    with patch("mlflow.server.gateway_api._create_provider") as create_provider:
        _create_provider_from_endpoint_name(
            endpoint.store, "decider", EndpointType.LLM_V1_CHAT, raw_proxy=True
        )
    create_provider.assert_called_once()


@pytest.mark.parametrize("endpoint", [None], indirect=True)
@pytest.mark.parametrize("provider", ["gemini"], indirect=True)
def test_decision_routes_reject_each_others_endpoints(endpoint):
    _create_model(endpoint.store, "typesafe", model_name="jev-latest")
    jev = endpoint.store.get_gateway_model_definition(name="typesafe-model")
    endpoint.store.create_gateway_endpoint(
        name="jev",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=jev.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
                weight=1.0,
            )
        ],
    )
    client = _client()
    with (
        patch("mlflow.gateway.providers.gemini.send_request") as gemini_send,
        patch("mlflow.gateway.providers.typesafe.send_request") as typesafe_send,
    ):
        to_system_one = client.post(
            "/gateway/typesafe/v1/systemone", json={"model": "decider", "state": "x"}
        )
        to_gemini = client.post(_ROUTE, json={**_request(), "model": "jev"})
        to_chat = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "decider", "messages": [{"role": "user", "content": "hi"}]},
        )

    assert to_system_one.status_code == 422
    assert "does not use a System One model" in to_system_one.json()["detail"]
    assert to_gemini.status_code == 422
    assert "does not use a Gemini Decision model" in to_gemini.json()["detail"]
    assert to_chat.status_code == 400
    assert to_chat.json()["detail"] == GEMINI_DECISIONS_CHAT_ROUTE_REJECTION_DETAIL
    gemini_send.assert_not_called()
    typesafe_send.assert_not_called()


@pytest.mark.parametrize("endpoint", [None], indirect=True)
@pytest.mark.parametrize("provider", ["gemini"], indirect=True)
@pytest.mark.asyncio
async def test_guardrails_and_user_budget(endpoint):
    request = MagicMock()
    request.state.cached_body = _request()
    request.state.username = "alice"
    request.state.user_id = None
    request.headers = {"authorization": "Basic mlflow-auth"}
    guardrail = MagicMock()
    sanitized = {**_request(), "input": "Sanitized input"}
    sanitized.pop("model")
    with (
        patch("mlflow.gateway.providers.gemini.send_request", return_value=_response()) as send,
        patch("mlflow.server.gateway_api.check_budget_limit") as budget,
        patch(
            "mlflow.server.gateway_api._get_guardrails_and_auth",
            return_value=([guardrail], request.headers),
        ),
        patch("mlflow.server.gateway_api.run_pre_llm_guardrails", return_value=sanitized),
        patch(
            "mlflow.server.gateway_api.run_post_llm_guardrails_passthrough",
            return_value=_response(),
        ) as post,
    ):
        assert await gemini_passthrough_decisions(request) == _response()

    assert send.call_args.kwargs["payload"]["input"] == "Sanitized input"
    assert budget.call_args.kwargs == {
        "workspace": None,
        "username": "alice",
        "request_headers": {"authorization": "Basic mlflow-auth"},
        "metadata": ANY,
    }
    assert post.call_args.args == ([guardrail], sanitized, _response())
