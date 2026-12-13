import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from mlflow.entities.gateway_endpoint import (
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.environment_variables import _MLFLOW_SERVER_WORKERS, MLFLOW_GATEWAY_BUDGET_REDIS_URL
from mlflow.gateway.rate_limit import (
    _reset_multi_worker_warning,
    check_rate_limit,
    resolve_caller_identity,
    warn_if_multi_worker_rate_limits_at_startup,
)
from mlflow.gateway.rate_limit_tracker import reset_rate_limit_tracker
from mlflow.gateway.rate_limit_tracker.in_memory import InMemoryRateLimitTracker
from mlflow.gateway.schemas import chat
from mlflow.server.gateway_api import gateway_router
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig, GatewayModelConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


def _make_request(*, username: str | None = None, client_host: str | None = "10.0.0.1"):
    state = SimpleNamespace()
    if username is not None:
        state.username = username
    client = SimpleNamespace(host=client_host) if client_host is not None else None
    return SimpleNamespace(state=state, client=client)


def _hi_chat_response():
    return chat.ResponsePayload(
        id="test-id",
        object="chat.completion",
        created=1234567890,
        model="gpt-4o",
        choices=[
            chat.Choice(
                index=0,
                message=chat.ResponseMessage(role="assistant", content="Hi!"),
                finish_reason="stop",
            )
        ],
        usage=chat.ChatUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
    )


@pytest.fixture(autouse=True)
def _clean_rate_limit_state():
    reset_rate_limit_tracker()
    _reset_multi_worker_warning()
    yield
    reset_rate_limit_tracker()
    _reset_multi_worker_warning()


@pytest.mark.parametrize(
    ("username", "client_host", "expected"),
    [
        ("alice", "10.0.0.1", "user:alice"),
        ("10.0.0.1", "10.0.0.1", "user:10.0.0.1"),
        (None, "10.0.0.1", "ip:10.0.0.1"),
        ("", "192.168.1.5", "ip:192.168.1.5"),
        (None, None, "ip:unknown"),
    ],
)
def test_resolve_caller_identity(username, client_host, expected):
    request = _make_request(username=username, client_host=client_host)
    assert resolve_caller_identity(request) == expected


@pytest.mark.asyncio
async def test_check_rate_limit_skips_tracker_when_no_limits_configured():
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-unlimited",
        endpoint_name="unlimited",
        rate_limits=[],
    )
    with patch("mlflow.gateway.rate_limit.get_rate_limit_tracker") as mock_get_tracker:
        await check_rate_limit(endpoint_config, _make_request(username="alice"))
        mock_get_tracker.assert_not_called()


@pytest.mark.asyncio
async def test_check_rate_limit_runs_off_event_loop_and_formats_429_without_caller_pii():
    loop_thread_id = threading.get_ident()
    seen_thread_ids: list[int] = []
    inner = InMemoryRateLimitTracker()

    class _RecordingTracker(InMemoryRateLimitTracker):
        def try_acquire(self, endpoint_id, caller, limits, now=None):
            seen_thread_ids.append(threading.get_ident())
            return inner.try_acquire(endpoint_id, caller, limits, now=156.2)

    limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 1)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-1",
        endpoint_name="support-bot",
        usage_tracking=True,
        experiment_id="0",
        rate_limits=[limit],
    )
    request = _make_request(username="secret-alice", client_host="203.0.113.9")

    with (
        patch("mlflow.gateway.rate_limit.get_rate_limit_tracker", return_value=_RecordingTracker()),
        patch("mlflow.start_span") as mock_start_span,
    ):
        await check_rate_limit(endpoint_config, request)
        with pytest.raises(HTTPException, match="Rate limit exceeded") as exc_info:
            await check_rate_limit(endpoint_config, request)
        mock_start_span.assert_not_called()

    assert len(seen_thread_ids) == 2
    assert all(tid != loop_thread_id for tid in seen_thread_ids)

    exc = exc_info.value
    assert exc.status_code == 429
    assert exc.headers == {"Retry-After": "24"}
    assert exc.detail["error_code"] == "RESOURCE_EXHAUSTED"
    assert "support-bot" in exc.detail["message"]
    assert "USER_DEFAULT" in exc.detail["message"]
    assert "1 request per minute per caller" in exc.detail["message"]
    assert "24 seconds" in exc.detail["message"]
    assert "secret-alice" not in exc.detail["message"]
    assert "203.0.113.9" not in exc.detail["message"]


@pytest.mark.asyncio
async def test_multi_worker_warning_logged_once_when_workers_gt_1(monkeypatch, caplog):
    monkeypatch.setenv(_MLFLOW_SERVER_WORKERS.name, "4")
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-warn",
        endpoint_name="warn-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 10)],
    )
    request = _make_request(username="alice")

    with caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"):
        await check_rate_limit(endpoint_config, request)
        await check_rate_limit(endpoint_config, request)

    warnings = [r for r in caplog.records if "4 server workers" in r.message]
    assert len(warnings) == 1


@pytest.mark.asyncio
async def test_multi_worker_warning_not_logged_for_single_worker(monkeypatch, caplog):
    monkeypatch.setenv(_MLFLOW_SERVER_WORKERS.name, "1")
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-single",
        endpoint_name="single-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 10)],
    )
    with caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"):
        await check_rate_limit(endpoint_config, _make_request(username="alice"))

    assert not [r for r in caplog.records if "server workers" in r.message]


def test_startup_multi_worker_warning_checks_db_and_redis(tmp_path, db_uri, monkeypatch, caplog):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())
    secret = store.create_gateway_secret("s1", {"api_key": "k"}, provider="openai")
    model_def = store.create_gateway_model_definition("m1", secret.secret_id, "openai", "gpt-4o")
    model_configs = [
        GatewayEndpointModelConfig(
            model_definition_id=model_def.model_definition_id,
            linkage_type=GatewayModelLinkageType.PRIMARY,
        )
    ]

    monkeypatch.setenv(_MLFLOW_SERVER_WORKERS.name, "4")
    monkeypatch.delenv(MLFLOW_GATEWAY_BUDGET_REDIS_URL.name, raising=False)

    # No rate limits configured -> no warning
    with (
        patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"),
    ):
        warn_if_multi_worker_rate_limits_at_startup()
    assert not [r for r in caplog.records if "4 server workers" in r.message]

    # Add a rate-limited endpoint -> warning emitted
    store.create_gateway_endpoint(
        name="limited-ep",
        model_configs=model_configs,
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 5)],
    )
    with (
        patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"),
    ):
        warn_if_multi_worker_rate_limits_at_startup()
    assert len([r for r in caplog.records if "4 server workers" in r.message]) == 1

    # When Redis is configured -> no warning
    _reset_multi_worker_warning()
    caplog.clear()
    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_REDIS_URL.name, "redis://localhost:6379/0")
    with (
        patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"),
    ):
        warn_if_multi_worker_rate_limits_at_startup()
    assert not [r for r in caplog.records if "server workers" in r.message]


def test_budget_rejection_consumes_no_rate_limit_quota(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-budget-order",
        endpoint_name="my-endpoint",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )
    mock_provider = MagicMock()
    mock_provider.chat = AsyncMock(return_value=_hi_chat_response())

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        client = TestClient(app)

        # First call rejected by budget -> must NOT consume the 1 rate limit slot
        with patch(
            "mlflow.server.gateway_api.check_budget_limit",
            side_effect=HTTPException(status_code=429, detail="Budget limit exceeded"),
        ) as mock_budget:
            resp = client.post(
                "/gateway/mlflow/v1/chat/completions",
                json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert resp.status_code == 429
            assert resp.json()["detail"] == "Budget limit exceeded"
            mock_budget.assert_awaited_once()

        # Next call passes budget -> succeeds using the 1 untouched rate limit slot
        with patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock):
            resp = client.post(
                "/gateway/mlflow/v1/chat/completions",
                json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert resp.status_code == 200

            # Third call is rejected by rate limit
            resp2 = client.post(
                "/gateway/mlflow/v1/chat/completions",
                json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
            )
            assert resp2.status_code == 429
            assert "Retry-After" in resp2.headers
            assert resp2.json()["detail"]["error_code"] == "RESOURCE_EXHAUSTED"


def test_guardrail_rejection_still_consumes_rate_limit_slot(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-guardrail-order",
        endpoint_name="my-endpoint",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )
    mock_provider = MagicMock()
    mock_provider.chat = AsyncMock(return_value=_hi_chat_response())

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[MagicMock()]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
        patch(
            "mlflow.server.gateway_api.run_pre_llm_guardrails",
            side_effect=HTTPException(status_code=400, detail="Blocked by guardrail"),
        ) as mock_guardrail,
    ):
        client = TestClient(app)

        # First call admitted by rate limit, then blocked by guardrail -> slot consumed
        resp1 = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert resp1.status_code == 400
        mock_guardrail.assert_awaited_once()

        # Second call rejected by rate limit BEFORE guardrail runs again
        resp2 = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "my-endpoint", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert resp2.status_code == 429
        assert mock_guardrail.await_count == 1


def test_list_models_is_not_rate_limited(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())
    secret = store.create_gateway_secret("s-list", {"api_key": "k"}, provider="openai")
    model_def = store.create_gateway_model_definition(
        "m-list", secret.secret_id, "openai", "gpt-4o"
    )
    store.create_gateway_endpoint(
        name="zero-limit-ep",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                linkage_type=GatewayModelLinkageType.PRIMARY,
            )
        ],
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 0)],
    )

    app = FastAPI()
    app.include_router(gateway_router)
    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.gateway.rate_limit.get_rate_limit_tracker") as mock_get_tracker,
    ):
        client = TestClient(app)
        resp = client.get("/gateway/mlflow/v1/models")
        assert resp.status_code == 200
        mock_get_tracker.assert_not_called()


def test_streaming_consumes_single_rate_limit_slot(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-stream",
        endpoint_name="stream-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )

    async def _mock_stream(action, payload, headers):
        yield b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
        yield b"data: [DONE]\n\n"

    mock_provider = MagicMock()
    mock_provider.passthrough_stream = _mock_stream

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        client = TestClient(app)
        resp1 = client.post(
            "/gateway/openai/v1/chat/completions",
            json={
                "model": "stream-ep",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert resp1.status_code == 200

        resp2 = client.post(
            "/gateway/openai/v1/chat/completions",
            json={
                "model": "stream-ep",
                "messages": [{"role": "user", "content": "Hi"}],
                "stream": True,
            },
        )
        assert resp2.status_code == 429
        assert "Retry-After" in resp2.headers


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/gateway/my-ep/mlflow/invocations", {"messages": [{"role": "user", "content": "Hi"}]}),
        (
            "/gateway/mlflow/v1/chat/completions",
            {"model": "my-ep", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        (
            "/gateway/openai/v1/chat/completions",
            {"model": "my-ep", "messages": [{"role": "user", "content": "Hi"}]},
        ),
        ("/gateway/openai/v1/embeddings", {"model": "my-ep", "input": "hello"}),
        ("/gateway/openai/v1/responses", {"model": "my-ep", "input": "hello"}),
        ("/gateway/openai/v1/responses", {"model": "my-ep", "input": "hello", "stream": True}),
        ("/gateway/openai/v1/responses/compact", {"model": "my-ep", "previous_response_id": "r1"}),
        (
            "/gateway/anthropic/v1/messages",
            {"model": "my-ep", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
        ),
        (
            "/gateway/gemini/v1beta/models/my-ep:generateContent",
            {"contents": [{"parts": [{"text": "Hi"}]}]},
        ),
        (
            "/gateway/gemini/v1beta/models/my-ep:streamGenerateContent",
            {"contents": [{"parts": [{"text": "Hi"}]}]},
        ),
        ("/gateway/typesafe/v1/systemone", {"model": "my-ep", "messages": []}),
        ("/gateway/proxy/my-ep/v1/custom", {"input": "hello"}),
    ],
)
def test_all_provider_facing_routes_enforce_rate_limits(tmp_path, db_uri, path, payload):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    zero_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 0)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-all-routes",
        endpoint_name="my-ep",
        models=[
            GatewayModelConfig(
                model_definition_id="d-1",
                provider="openai",
                model_name="gpt-4o",
                secret_value={"api_key": "sk-test"},
            )
        ],
        rate_limits=[zero_limit],
    )
    mock_provider = MagicMock()

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch("mlflow.server.gateway_api.get_endpoint_config", return_value=endpoint_config),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        client = TestClient(app)
        resp = client.post(path, json=payload)

    assert resp.status_code == 429
    assert "Retry-After" in resp.headers
    assert resp.json()["detail"]["error_code"] == "RESOURCE_EXHAUSTED"
    assert "my-ep" in resp.json()["detail"]["message"]


def test_raw_proxy_admits_within_limit_and_rejects_after(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-proxy",
        endpoint_name="proxy-ep",
        models=[
            GatewayModelConfig(
                model_definition_id="d-1",
                provider="openai",
                model_name="gpt-4o",
                secret_value={"api_key": "sk-test"},
            )
        ],
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )

    mock_provider = MagicMock()
    mock_provider.proxy = AsyncMock(return_value={"ok": True})

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        client = TestClient(app)
        resp1 = client.post("/gateway/proxy/proxy-ep/v1/custom", json={})
        assert resp1.status_code == 200
        assert resp1.json() == {"ok": True}
        resp2 = client.post("/gateway/proxy/proxy-ep/v1/custom", json={})
        assert resp2.status_code == 429
    mock_provider.proxy.assert_awaited_once()


def test_fallback_routing_consumes_single_rate_limit_slot(tmp_path, db_uri):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = FastAPI()
    app.include_router(gateway_router)
    endpoint_config = GatewayEndpointConfig(
        endpoint_id="ep-fallback",
        endpoint_name="fallback-ep",
        models=[
            GatewayModelConfig(
                model_definition_id="d-primary",
                provider="openai",
                model_name="gpt-4o",
                secret_value={"api_key": "sk-1"},
                linkage_type=GatewayModelLinkageType.PRIMARY,
            ),
            GatewayModelConfig(
                model_definition_id="d-fallback",
                provider="anthropic",
                model_name="claude-3-5-sonnet",
                secret_value={"api_key": "sk-2"},
                linkage_type=GatewayModelLinkageType.FALLBACK,
                fallback_order=0,
            ),
        ],
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )

    attempts = {"count": 0}

    async def _chat_with_fallback(payload):
        attempts["count"] += 1
        return _hi_chat_response()

    mock_provider = MagicMock()
    mock_provider.chat = _chat_with_fallback

    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.check_budget_limit", new_callable=AsyncMock),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint_config),
        ),
    ):
        client = TestClient(app)
        resp1 = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "fallback-ep", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert resp1.status_code == 200
        assert attempts["count"] == 1

        resp2 = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "fallback-ep", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert resp2.status_code == 429
        assert attempts["count"] == 1
