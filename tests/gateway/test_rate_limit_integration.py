import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import requests
from fastapi.testclient import TestClient

from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
)
from mlflow.entities.workspace import Workspace
from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS,
    MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES,
    MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED,
    MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED,
    MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL,
    MLFLOW_TRACKING_URI,
)
from mlflow.gateway.budget_tracker.in_memory import InMemoryBudgetTracker
from mlflow.gateway.rate_limit import (
    _reset_failure_count,
    _reset_multi_worker_warning,
    _warn_rate_limit_unavailable,
)
from mlflow.gateway.rate_limit_tracker import reset_rate_limit_tracker
from mlflow.gateway.rate_limit_tracker.redis import RedisRateLimitTracker
from mlflow.server.fastapi_app import create_fastapi_app
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.store.workspace.sqlalchemy_store import SqlAlchemyStore as SqlAlchemyWorkspaceStore
from mlflow.utils.workspace_context import WorkspaceContext

from tests.helper_functions import get_safe_port


class _MockOpenAIUpstream:
    """In-process HTTP server emulating OpenAI chat completions and counting upstream calls."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls: list[dict[str, Any]] = []
        self.fail_models: set[str] = set()
        upstream = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}")
                with upstream._lock:
                    upstream.calls.append({"path": self.path, "body": body})
                    should_fail = body.get("model") in upstream.fail_models

                if should_fail:
                    payload = json.dumps({"error": {"message": "upstream failure"}}).encode()
                    self.send_response(500)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if body.get("stream"):
                    chunks = [
                        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
                        b'"created":1700000000,"model":"gpt-4o","choices":[{"index":0,'
                        b'"delta":{"role":"assistant","content":"hi"},"finish_reason":null}]}\n\n',
                        b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
                        b'"created":1700000000,"model":"gpt-4o","choices":[{"index":0,'
                        b'"delta":{},"finish_reason":"stop"}]}\n\n',
                        b"data: [DONE]\n\n",
                    ]
                    raw = b"".join(chunks)
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return

                payload = json.dumps({
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": body.get("model", "gpt-4o"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Hello!"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="mock-openai-upstream", daemon=True
        )
        self._thread.start()

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    def reset(self) -> None:
        with self._lock:
            self.calls.clear()
            self.fail_models.clear()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def mock_upstream():
    server = _MockOpenAIUpstream()
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def gateway_env(tmp_path: Path, db_uri: str, monkeypatch, mock_upstream):
    monkeypatch.setenv(MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.name, "true")
    monkeypatch.setenv(MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES.name, "http,https")
    monkeypatch.delenv(MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL.name, raising=False)
    monkeypatch.delenv(MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.name, raising=False)
    monkeypatch.delenv(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.name, raising=False)
    reset_rate_limit_tracker()
    _reset_multi_worker_warning()
    _reset_failure_count()
    _warn_rate_limit_unavailable.cache_clear()

    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    app = create_fastapi_app()

    @app.middleware("http")
    async def _test_identity_middleware(request, call_next):
        if user := request.headers.get("X-Test-User"):
            request.state.username = user
        if fake_ip := request.headers.get("X-Test-Client-IP"):
            request.scope["client"] = (fake_ip, 12345)
        return await call_next(request)

    with (
        patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.gateway.budget_tracker._budget_tracker", InMemoryBudgetTracker()),
    ):
        client = TestClient(app, base_url="http://localhost")
        yield SimpleNamespace(client=client, store=store, upstream=mock_upstream)

    reset_rate_limit_tracker()
    _reset_multi_worker_warning()
    _reset_failure_count()
    _warn_rate_limit_unavailable.cache_clear()


def _create_endpoint_via_rest(
    client: TestClient,
    upstream_base_url: str,
    name: str,
    rate_limits: list[dict[str, Any]] | None = None,
    *,
    fallback_model_name: str | None = None,
    primary_model_name: str = "gpt-4o",
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    hdrs = headers or {}
    secret_resp = client.post(
        "/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": f"{name}-secret",
            "secret_value": {"api_key": "sk-test"},
            "provider": "openai",
            "auth_config": {"api_base": upstream_base_url},
        },
        headers=hdrs,
    )
    assert secret_resp.status_code == 200
    secret_id = secret_resp.json()["secret"]["secret_id"]

    primary_resp = client.post(
        "/api/3.0/mlflow/gateway/model-definitions/create",
        json={
            "name": f"{name}-primary",
            "secret_id": secret_id,
            "provider": "openai",
            "model_name": primary_model_name,
        },
        headers=hdrs,
    )
    assert primary_resp.status_code == 200
    model_configs = [
        {
            "model_definition_id": primary_resp.json()["model_definition"]["model_definition_id"],
            "linkage_type": "PRIMARY",
            "weight": 1.0,
        }
    ]
    body: dict[str, Any] = {
        "name": name,
        "model_configs": model_configs,
        "usage_tracking": False,
    }
    if fallback_model_name is not None:
        fb_resp = client.post(
            "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": f"{name}-fallback",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": fallback_model_name,
            },
            headers=hdrs,
        )
        assert fb_resp.status_code == 200
        model_configs.append({
            "model_definition_id": fb_resp.json()["model_definition"]["model_definition_id"],
            "linkage_type": "FALLBACK",
            "weight": 1.0,
            "fallback_order": 0,
        })
        body["routing_strategy"] = "REQUEST_BASED_TRAFFIC_SPLIT"
        body["fallback_config"] = {"strategy": "SEQUENTIAL", "max_attempts": 2}
    if rate_limits is not None:
        body["rate_limit_config"] = {"rate_limits": rate_limits}

    ep_resp = client.post("/api/3.0/mlflow/gateway/endpoints/create", json=body, headers=hdrs)
    assert ep_resp.status_code == 200
    return ep_resp.json()["endpoint"]


def _invoke_chat(
    client: TestClient,
    endpoint_name: str,
    *,
    user: str | None = None,
    client_ip: str | None = None,
    stream: bool = False,
    extra_headers: dict[str, str] | None = None,
):
    headers = dict(extra_headers or {})
    if user is not None:
        headers["X-Test-User"] = user
    if client_ip is not None:
        headers["X-Test-Client-IP"] = client_ip
    return client.post(
        "/gateway/openai/v1/chat/completions",
        json={
            "model": endpoint_name,
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": stream,
        },
        headers=headers,
    )


def test_e01_unlimited_endpoint_skips_tracker_and_reaches_upstream(gateway_env):
    _create_endpoint_via_rest(gateway_env.client, gateway_env.upstream.base_url, "e01-unlimited")
    with patch("mlflow.gateway.rate_limit.get_rate_limit_tracker") as mock_get_tracker:
        for _ in range(5):
            resp = _invoke_chat(gateway_env.client, "e01-unlimited", user="alice")
            assert resp.status_code == 200
        mock_get_tracker.assert_not_called()
    assert gateway_env.upstream.call_count == 5


def test_e02_to_e05_rest_config_and_combined_service_user_default_enforcement(gateway_env):
    ep = _create_endpoint_via_rest(gateway_env.client, gateway_env.upstream.base_url, "e02-ep")
    update_resp = gateway_env.client.post(
        "/api/3.0/mlflow/gateway/endpoints/update",
        json={
            "endpoint_id": ep["endpoint_id"],
            "rate_limit_config": {
                "rate_limits": [
                    {"key": "SERVICE", "renewal_period": "MINUTE", "requests": 5},
                    {"key": "USER_DEFAULT", "renewal_period": "MINUTE", "requests": 3},
                ]
            },
        },
    )
    assert update_resp.status_code == 200
    get_resp = gateway_env.client.get(
        "/api/3.0/mlflow/gateway/endpoints/get", params={"name": "e02-ep"}
    )
    assert len(get_resp.json()["endpoint"]["rate_limit_config"]["rate_limits"]) == 2

    # Alice: 200, 200, 200, 429 (USER_DEFAULT)
    alice_resps = [_invoke_chat(gateway_env.client, "e02-ep", user="alice") for _ in range(4)]
    assert [r.status_code for r in alice_resps] == [200, 200, 200, 429]
    assert "USER_DEFAULT" in alice_resps[3].json()["detail"]["message"]
    assert "alice" not in alice_resps[3].json()["detail"]["message"]
    assert int(alice_resps[3].headers["Retry-After"]) >= 1

    # Bob: 200, 200, 429 (SERVICE)
    bob_resps = [_invoke_chat(gateway_env.client, "e02-ep", user="bob") for _ in range(3)]
    assert [r.status_code for r in bob_resps] == [200, 200, 429]
    assert "SERVICE" in bob_resps[2].json()["detail"]["message"]

    # Charlie: 429 (SERVICE)
    charlie_resp = _invoke_chat(gateway_env.client, "e02-ep", user="charlie")
    assert charlie_resp.status_code == 429
    assert "SERVICE" in charlie_resp.json()["detail"]["message"]

    # Exactly 5 requests reached the upstream provider
    assert gateway_env.upstream.call_count == 5


def test_e06_e07_e08_e15_rollover_dynamic_update_clear_and_preserve(gateway_env):
    ep = _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e06-ep",
        rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 1}],
    )

    with patch("mlflow.gateway.rate_limit_tracker.in_memory.time.time", return_value=120.0):
        assert _invoke_chat(gateway_env.client, "e06-ep", user="alice").status_code == 200
        assert _invoke_chat(gateway_env.client, "e06-ep", user="alice").status_code == 429

    # E06: Window rolls over at t=180.0 -> admitted again
    with patch("mlflow.gateway.rate_limit_tracker.in_memory.time.time", return_value=180.0):
        assert _invoke_chat(gateway_env.client, "e06-ep", user="alice").status_code == 200
        assert _invoke_chat(gateway_env.client, "e06-ep", user="alice").status_code == 429

    # E15: Existing client updates name without rate_limit_config -> limits preserved
    rename_resp = gateway_env.client.post(
        "/api/3.0/mlflow/gateway/endpoints/update",
        json={"endpoint_id": ep["endpoint_id"], "name": "e06-ep-renamed"},
    )
    assert rename_resp.status_code == 200
    assert len(rename_resp.json()["endpoint"]["rate_limit_config"]["rate_limits"]) == 1
    with patch("mlflow.gateway.rate_limit_tracker.in_memory.time.time", return_value=181.0):
        # Counter keyed by endpoint_id -> still rejected even after rename
        assert _invoke_chat(gateway_env.client, "e06-ep-renamed", user="alice").status_code == 429

    # E07: Raise limit dynamically via REST -> immediately takes effect after cache invalidation
    raise_resp = gateway_env.client.post(
        "/api/3.0/mlflow/gateway/endpoints/update",
        json={
            "endpoint_id": ep["endpoint_id"],
            "rate_limit_config": {
                "rate_limits": [{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 3}]
            },
        },
    )
    assert raise_resp.status_code == 200
    with patch("mlflow.gateway.rate_limit_tracker.in_memory.time.time", return_value=182.0):
        assert _invoke_chat(gateway_env.client, "e06-ep-renamed", user="alice").status_code == 200
        assert _invoke_chat(gateway_env.client, "e06-ep-renamed", user="alice").status_code == 200
        assert _invoke_chat(gateway_env.client, "e06-ep-renamed", user="alice").status_code == 429

    # E08: Clear rate limits with empty list -> unlimited again
    clear_resp = gateway_env.client.post(
        "/api/3.0/mlflow/gateway/endpoints/update",
        json={"endpoint_id": ep["endpoint_id"], "rate_limit_config": {"rate_limits": []}},
    )
    assert clear_resp.status_code == 200
    assert "rate_limit_config" not in clear_resp.json()["endpoint"]
    with patch("mlflow.gateway.rate_limit_tracker.in_memory.time.time", return_value=183.0):
        for _ in range(4):
            assert (
                _invoke_chat(gateway_env.client, "e06-ep-renamed", user="alice").status_code == 200
            )
    assert gateway_env.upstream.call_count == 8


def test_e09_e10_e11_redis_concurrency_outage_and_recovery(gateway_env, monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    rl_tracker = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e09-redis-ep",
        rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 5}],
    )

    with patch("mlflow.gateway.rate_limit_tracker._rate_limit_tracker", rl_tracker):
        # E09: 15 concurrent requests -> exactly 5 admitted and 5 upstream calls
        def _call(i: int) -> int:
            return _invoke_chat(gateway_env.client, "e09-redis-ep", user=f"u{i}").status_code

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="e09-rl") as pool:
            codes = list(pool.map(_call, range(15)))

        assert codes.count(200) == 5
        assert codes.count(429) == 10
        assert gateway_env.upstream.call_count == 5

        # E10: Redis outage — fail open by default (200), fail closed when enabled (503)
        server.connected = False
        assert _invoke_chat(gateway_env.client, "e09-redis-ep", user="u99").status_code == 200
        assert gateway_env.upstream.call_count == 6

        monkeypatch.setenv(MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.name, "true")
        assert _invoke_chat(gateway_env.client, "e09-redis-ep", user="u99").status_code == 503
        assert gateway_env.upstream.call_count == 6

        # E11: Redis recovers -> window still exhausted, returns 429
        server.connected = True
        assert _invoke_chat(gateway_env.client, "e09-redis-ep", user="u99").status_code == 429
        assert gateway_env.upstream.call_count == 6


def test_e12_budget_rejection_leaves_rate_limit_quota_untouched(gateway_env):
    _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e12-budget-ep",
        rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 1}],
    )
    policy = gateway_env.store.create_budget_policy(
        budget_unit=BudgetUnit.USD,
        budget_amount=1.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.HOURS, value=1),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.REJECT,
    )
    budget_tracker = InMemoryBudgetTracker()
    budget_tracker.refresh_policies([policy])
    budget_tracker.record_cost(2.0)

    with patch("mlflow.gateway.budget_tracker._budget_tracker", budget_tracker):
        # Rejected by budget -> rate limit counter untouched, upstream not called
        resp_budget = _invoke_chat(gateway_env.client, "e12-budget-ep", user="alice")
        assert resp_budget.status_code == 429
        assert "Budget limit exceeded" in str(resp_budget.json()["detail"])
        assert gateway_env.upstream.call_count == 0

    # Budget cleared -> 1 untouched rate limit slot succeeds, 2nd fails with rate limit 429
    assert _invoke_chat(gateway_env.client, "e12-budget-ep", user="alice").status_code == 200
    assert gateway_env.upstream.call_count == 1
    resp_rl = _invoke_chat(gateway_env.client, "e12-budget-ep", user="alice")
    assert resp_rl.status_code == 429
    assert resp_rl.json()["detail"]["error_code"] == "RESOURCE_EXHAUSTED"
    assert gateway_env.upstream.call_count == 1


def test_e13_streaming_and_fallback_count_once_per_gateway_request(gateway_env):
    _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e13-ep",
        rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 2}],
        primary_model_name="bad-primary",
        fallback_model_name="good-fallback",
    )

    # Request 1: fallback (primary 500 -> fallback 200) counts as 1 gateway request
    gateway_env.upstream.fail_models.add("bad-primary")
    resp_fb = _invoke_chat(gateway_env.client, "e13-ep", user="alice")
    assert resp_fb.status_code == 200
    assert gateway_env.upstream.call_count == 2  # primary + fallback upstream attempts

    # Request 2: streaming counts as 1 gateway request (now 2/2 used)
    gateway_env.upstream.fail_models.clear()
    resp_stream = _invoke_chat(gateway_env.client, "e13-ep", user="alice", stream=True)
    assert resp_stream.status_code == 200
    assert "[DONE]" in resp_stream.text

    # Request 3: rejected by rate limit
    assert _invoke_chat(gateway_env.client, "e13-ep", user="alice").status_code == 429


def test_e16_e17_unauthenticated_ip_isolation_and_zero_limit_blocks_all(gateway_env):
    _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e16-ip-ep",
        rate_limits=[{"key": "USER_DEFAULT", "renewal_period": "MINUTE", "requests": 1}],
    )
    assert _invoke_chat(gateway_env.client, "e16-ip-ep", client_ip="10.0.0.1").status_code == 200
    rej = _invoke_chat(gateway_env.client, "e16-ip-ep", client_ip="10.0.0.1")
    assert rej.status_code == 429
    assert "10.0.0.1" not in rej.json()["detail"]["message"]
    # Different IP gets its own allowance
    assert _invoke_chat(gateway_env.client, "e16-ip-ep", client_ip="10.0.0.2").status_code == 200
    assert gateway_env.upstream.call_count == 2

    # E17: Zero-request limit blocks all requests with 0 upstream calls
    _create_endpoint_via_rest(
        gateway_env.client,
        gateway_env.upstream.base_url,
        "e17-zero-ep",
        rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 0}],
    )
    resp_zero = _invoke_chat(gateway_env.client, "e17-zero-ep", client_ip="10.0.0.3")
    assert resp_zero.status_code == 429
    assert gateway_env.upstream.call_count == 2


def test_e14_same_endpoint_name_across_workspaces_have_independent_limits(
    tmp_path: Path, db_uri: str, monkeypatch, mock_upstream
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.name, "true")
    monkeypatch.setenv(MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES.name, "http,https")
    reset_rate_limit_tracker()

    artifact_dir = tmp_path / "ws-artifacts"
    artifact_dir.mkdir()
    store = WorkspaceAwareSqlAlchemyStore(db_uri, artifact_dir.as_uri())
    workspace_store = SqlAlchemyWorkspaceStore(db_uri)
    for ws in ("team-a", "team-b"):
        workspace_store.create_workspace(Workspace(name=ws))

    app = create_fastapi_app()

    @app.middleware("http")
    async def _ws_middleware(request, call_next):
        if ws := request.headers.get("X-MLFLOW-WORKSPACE"):
            with WorkspaceContext(ws):
                return await call_next(request)
        return await call_next(request)

    with (
        patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        patch("mlflow.server.handlers._get_workspace_store", return_value=workspace_store),
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.gateway.budget_tracker._budget_tracker", InMemoryBudgetTracker()),
    ):
        client = TestClient(app, base_url="http://localhost")
        for ws in ("team-a", "team-b"):
            _create_endpoint_via_rest(
                client,
                mock_upstream.base_url,
                "shared-chat",
                rate_limits=[{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 1}],
                headers={"X-MLFLOW-WORKSPACE": ws},
            )

        assert (
            _invoke_chat(
                client, "shared-chat", extra_headers={"X-MLFLOW-WORKSPACE": "team-a"}
            ).status_code
            == 200
        )
        assert (
            _invoke_chat(
                client, "shared-chat", extra_headers={"X-MLFLOW-WORKSPACE": "team-a"}
            ).status_code
            == 429
        )
        # Same name in team-b has a distinct endpoint_id and its own allowance
        assert (
            _invoke_chat(
                client, "shared-chat", extra_headers={"X-MLFLOW-WORKSPACE": "team-b"}
            ).status_code
            == 200
        )
        assert (
            _invoke_chat(
                client, "shared-chat", extra_headers={"X-MLFLOW-WORKSPACE": "team-b"}
            ).status_code
            == 429
        )
    assert mock_upstream.call_count == 2
    reset_rate_limit_tracker()


@pytest.mark.skipif(
    not os.environ.get("MLFLOW_TEST_REDIS_URL"),
    reason="Set MLFLOW_TEST_REDIS_URL to run live multi-worker Redis integration test",
)
def test_multi_worker_real_server_with_redis(tmp_path: Path, db_uri: str, mock_upstream):
    redis_url = os.environ["MLFLOW_TEST_REDIS_URL"]
    port = get_safe_port()
    artifact_dir = tmp_path / "live-artifacts"
    artifact_dir.mkdir()
    env = {
        **os.environ,
        MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL.name: redis_url,
        MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS.name: "true",
        MLFLOW_GATEWAY_API_BASE_ALLOWED_SCHEMES.name: "http,https",
        MLFLOW_TRACKING_URI.name: db_uri,
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--backend-store-uri",
            db_uri,
            "--default-artifact-root",
            artifact_dir.as_uri(),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--workers",
            "2",
        ],
        env=env,
    )
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if requests.get(f"{base_url}/health", timeout=1).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(0.3)
        else:
            raise TimeoutError("MLflow multi-worker server did not become ready within 30s")

        secret_id = requests.post(
            f"{base_url}/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "live-secret",
                "secret_value": {"api_key": "sk-live"},
                "provider": "openai",
                "auth_config": {"api_base": mock_upstream.base_url},
            },
            timeout=5,
        ).json()["secret"]["secret_id"]
        model_def_id = requests.post(
            f"{base_url}/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "live-model",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4o",
            },
            timeout=5,
        ).json()["model_definition"]["model_definition_id"]
        ep_resp = requests.post(
            f"{base_url}/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "live-multiworker-ep",
                "model_configs": [{"model_definition_id": model_def_id, "linkage_type": "PRIMARY"}],
                "usage_tracking": False,
                "rate_limit_config": {
                    "rate_limits": [{"key": "SERVICE", "renewal_period": "MINUTE", "requests": 5}]
                },
            },
            timeout=5,
        )
        assert ep_resp.status_code == 200

        def _invoke(_: int) -> int:
            return requests.post(
                f"{base_url}/gateway/openai/v1/chat/completions",
                json={
                    "model": "live-multiworker-ep",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
                timeout=5,
            ).status_code

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="live-mw") as pool:
            codes = list(pool.map(_invoke, range(12)))

        assert codes.count(200) == 5
        assert codes.count(429) == 7
        assert mock_upstream.call_count == 5
    finally:
        proc.terminate()
        proc.wait(timeout=10)
