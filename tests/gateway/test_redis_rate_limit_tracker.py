import builtins
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mlflow.entities.gateway_endpoint import (
    GatewayRateLimit,
    RateLimitKey,
    RateLimitRenewalPeriod,
)
from mlflow.environment_variables import (
    MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED,
    MLFLOW_GATEWAY_BUDGET_REDIS_URL,
    MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED,
    MLFLOW_GATEWAY_RATE_LIMIT_REDIS_TIMEOUT_SECONDS,
    MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL,
)
from mlflow.exceptions import MlflowException
from mlflow.gateway.budget_tracker.redis import RedisBudgetTracker
from mlflow.gateway.rate_limit import (
    _reset_failure_count,
    _reset_multi_worker_warning,
    _warn_rate_limit_unavailable,
    check_rate_limit,
    get_rate_limit_failure_count,
)
from mlflow.gateway.rate_limit_tracker import (
    RateLimitTrackerUnavailable,
    get_rate_limit_tracker,
    reset_rate_limit_tracker,
)
from mlflow.gateway.rate_limit_tracker.in_memory import InMemoryRateLimitTracker
from mlflow.gateway.rate_limit_tracker.redis import RedisRateLimitTracker, hash_caller_identity
from mlflow.gateway.schemas import chat
from mlflow.protos.databricks_pb2 import TEMPORARILY_UNAVAILABLE, ErrorCode
from mlflow.server.gateway_api import gateway_router
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore


def _make_request(username: str | None = "alice", host: str = "10.0.0.1"):
    return SimpleNamespace(
        state=SimpleNamespace(username=username),
        client=SimpleNamespace(host=host),
    )


def _hi_response():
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
def _clean_state():
    reset_rate_limit_tracker()
    _reset_multi_worker_warning()
    _reset_failure_count()
    _warn_rate_limit_unavailable.cache_clear()
    yield
    reset_rate_limit_tracker()
    _reset_multi_worker_warning()
    _reset_failure_count()
    _warn_rate_limit_unavailable.cache_clear()


@pytest.fixture(params=["in_memory", "redis"])
def tracker(request):
    if request.param == "in_memory":
        return InMemoryRateLimitTracker()
    fakeredis = pytest.importorskip("fakeredis")
    return RedisRateLimitTracker(_client=fakeredis.FakeRedis(decode_responses=True))


def test_tracker_parity_combined_atomic_admission(tracker):
    service_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 5)
    user_limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 3)
    limits = [service_limit, user_limit]

    for i in range(3):
        assert tracker.try_acquire("ep-1", "user:alice", limits, now=120.0 + i).allowed is True

    # Rejected by USER_DEFAULT; must NOT consume SERVICE quota
    rej = tracker.try_acquire("ep-1", "user:alice", limits, now=125.0)
    assert rej.allowed is False
    assert rej.violated == user_limit
    assert rej.retry_after_seconds == 55

    # Bob consumes remaining 2 SERVICE slots
    assert tracker.try_acquire("ep-1", "user:bob", limits, now=126.0).allowed is True
    assert tracker.try_acquire("ep-1", "user:bob", limits, now=127.0).allowed is True

    # Now SERVICE is exhausted for both Bob and Charlie
    bob_rej = tracker.try_acquire("ep-1", "user:bob", limits, now=128.0)
    assert bob_rej.allowed is False
    assert bob_rej.violated == service_limit
    assert bob_rej.retry_after_seconds == 52

    charlie_rej = tracker.try_acquire("ep-1", "user:charlie", limits, now=129.0)
    assert charlie_rej.allowed is False
    assert charlie_rej.violated == service_limit
    assert tracker.get_rejection_count("ep-1", RateLimitKey.USER_DEFAULT) == 1
    assert tracker.get_rejection_count("ep-1", RateLimitKey.SERVICE) == 2


def test_tracker_parity_rollover_longest_retry_and_zero(tracker):
    minute_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)
    hour_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.HOUR, 1)

    assert tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=10.0).allowed
    rej = tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=15.0)
    assert rej.allowed is False
    assert rej.violated == hour_limit
    assert rej.retry_after_seconds == 3585

    # Next minute resets minute limit, hour limit still blocks
    still_blocked = tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=60.0)
    assert still_blocked.allowed is False
    assert still_blocked.violated == hour_limit

    # Next hour resets both
    assert tracker.try_acquire("ep-1", "user:alice", [minute_limit, hour_limit], now=3600.0).allowed

    # Zero limit rejects immediately
    zero = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 0)
    zero_rej = tracker.try_acquire("ep-zero", "user:alice", [zero], now=120.5)
    assert zero_rej.allowed is False
    assert zero_rej.violated == zero
    assert zero_rej.retry_after_seconds == 60


def test_redis_multiple_workers_share_one_allowance_and_hash_caller_keys():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    worker_a = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    worker_b = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    client = fakeredis.FakeRedis(server=server, decode_responses=True)

    service_limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 3)
    user_limit = GatewayRateLimit(RateLimitKey.USER_DEFAULT, RateLimitRenewalPeriod.MINUTE, 2)
    limits = [service_limit, user_limit]

    assert worker_a.try_acquire("ep-shared", "user:secret-alice", limits, now=120.0).allowed is True
    assert worker_b.try_acquire("ep-shared", "user:secret-alice", limits, now=121.0).allowed is True
    rej = worker_a.try_acquire("ep-shared", "user:secret-alice", limits, now=122.0)
    assert rej.allowed is False
    assert rej.violated == user_limit

    # Bob on worker B uses the final shared slot
    assert worker_b.try_acquire("ep-shared", "user:bob", limits, now=123.0).allowed is True
    rej_service = worker_a.try_acquire("ep-shared", "user:bob", limits, now=124.0)
    assert rej_service.allowed is False
    assert rej_service.violated == service_limit

    # Verify hashed caller keys and positive TTLs without exposing raw caller PII
    keys = client.keys("mlflow:ratelimit:*")
    assert len(keys) == 3
    assert all("secret-alice" not in key and "bob" not in key for key in keys)
    expected_hash = hash_caller_identity("user:secret-alice")
    assert any(expected_hash in key for key in keys)
    for key in keys:
        assert client.ttl(key) > 0


def test_redis_uses_server_time_and_concurrent_threads_never_overshoot():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 10)

    def attempt(i: int) -> bool:
        tracker = RedisRateLimitTracker(
            _client=fakeredis.FakeRedis(server=server, decode_responses=True)
        )
        return tracker.try_acquire("ep-conc", f"user:u{i}", [limit]).allowed

    with ThreadPoolExecutor(max_workers=8, thread_name_prefix="redis-rl-test") as pool:
        results = list(pool.map(attempt, range(30)))

    assert sum(results) == 10


def test_tracker_selection_precedence_and_client_timeout_config(monkeypatch):
    monkeypatch.delenv(MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL.name, raising=False)
    monkeypatch.delenv(MLFLOW_GATEWAY_BUDGET_REDIS_URL.name, raising=False)
    assert isinstance(get_rate_limit_tracker(), InMemoryRateLimitTracker)

    reset_rate_limit_tracker()
    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_REDIS_URL.name, "redis://budget-host:6379/1")
    monkeypatch.setenv(MLFLOW_GATEWAY_RATE_LIMIT_REDIS_TIMEOUT_SECONDS.name, "0.25")
    with patch("redis.Redis.from_url") as mock_from_url:
        tracker = get_rate_limit_tracker()
        assert isinstance(tracker, RedisRateLimitTracker)
        mock_from_url.assert_called_once()
        assert mock_from_url.call_args.args == ("redis://budget-host:6379/1",)
        assert mock_from_url.call_args.kwargs["socket_connect_timeout"] == 0.25
        assert mock_from_url.call_args.kwargs["socket_timeout"] == 0.25
        assert mock_from_url.call_args.kwargs["retry"]._retries == 0

    reset_rate_limit_tracker()
    monkeypatch.setenv(MLFLOW_GATEWAY_RATE_LIMIT_REDIS_URL.name, "redis://rl-host:6379/2")
    with patch("redis.Redis.from_url") as mock_from_url:
        tracker = get_rate_limit_tracker()
        assert isinstance(tracker, RedisRateLimitTracker)
        mock_from_url.assert_called_once()
        assert mock_from_url.call_args.args == ("redis://rl-host:6379/2",)


def test_redis_tracker_missing_redis_dependency_raises(monkeypatch):
    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "redis" or name.startswith("redis."):
            raise ImportError("No module named 'redis'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    with pytest.raises(MlflowException, match="pip install redis"):
        RedisRateLimitTracker(_redis_url="redis://localhost:6379/0")


@pytest.mark.asyncio
async def test_redis_outage_fail_open_fail_closed_recovery_and_throttled_warnings(
    monkeypatch, caplog
):
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    tracker = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    endpoint = GatewayEndpointConfig(
        endpoint_id="ep-outage",
        endpoint_name="outage-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)],
    )
    req = _make_request()

    with patch("mlflow.gateway.rate_limit.get_rate_limit_tracker", return_value=tracker):
        server.connected = False

        # Default is fail-open: admits requests, counts failures, throttles warning to once
        monkeypatch.delenv(MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.name, raising=False)
        with caplog.at_level("WARNING", logger="mlflow.gateway.rate_limit"):
            await check_rate_limit(endpoint, req)
            await check_rate_limit(endpoint, req)
        assert get_rate_limit_failure_count() == 2
        assert len([r for r in caplog.records if "Redis is unavailable" in r.message]) == 1

        # Opt-in fail-closed raises TEMPORARILY_UNAVAILABLE (HTTP 503)
        monkeypatch.setenv(MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.name, "true")
        with pytest.raises(MlflowException, match="temporarily unavailable") as exc_info:
            await check_rate_limit(endpoint, req)
        assert exc_info.value.error_code == ErrorCode.Name(TEMPORARILY_UNAVAILABLE)
        assert get_rate_limit_failure_count() == 3

        # Recovery: enforcement resumes immediately (first request allowed, second rejected)
        server.connected = True
        await check_rate_limit(endpoint, req)
        with pytest.raises(Exception, match="Rate limit exceeded"):
            await check_rate_limit(endpoint, req)


@pytest.mark.asyncio
async def test_non_redis_errors_propagate_from_check_rate_limit():
    bad_tracker = MagicMock()
    bad_tracker.try_acquire.side_effect = RuntimeError("unexpected bug")
    endpoint = GatewayEndpointConfig(
        endpoint_id="ep-bug",
        endpoint_name="bug-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 5)],
    )
    with (
        patch("mlflow.gateway.rate_limit.get_rate_limit_tracker", return_value=bad_tracker),
        pytest.raises(RuntimeError, match="unexpected bug"),
    ):
        await check_rate_limit(endpoint, _make_request())
    bad_tracker.try_acquire.assert_called_once()


def test_redis_error_translates_to_tracker_unavailable_without_memory_fallback():
    fakeredis = pytest.importorskip("fakeredis")
    server = fakeredis.FakeServer()
    tracker = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    server.connected = False
    limit = GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 1)

    with pytest.raises(RateLimitTrackerUnavailable, match="Redis rate limit check failed"):
        tracker.try_acquire("ep-1", "user:alice", [limit])


@pytest.mark.parametrize(
    (
        "budget_fail_closed",
        "rate_limit_fail_closed",
        "has_rate_limits",
        "expected_status",
    ),
    [
        (True, False, True, 503),
        (True, False, False, 503),
        (True, True, True, 503),
        (True, True, False, 503),
        (False, False, True, 200),
        (False, False, False, 200),
        (False, True, True, 503),
        (False, True, False, 200),
    ],
)
def test_shared_redis_outage_matrix(
    tmp_path,
    db_uri,
    monkeypatch,
    budget_fail_closed,
    rate_limit_fail_closed,
    has_rate_limits,
    expected_status,
):
    fakeredis = pytest.importorskip("fakeredis")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())

    monkeypatch.setenv(MLFLOW_GATEWAY_BUDGET_FAIL_CLOSED.name, str(budget_fail_closed).lower())
    monkeypatch.setenv(
        MLFLOW_GATEWAY_RATE_LIMIT_FAIL_CLOSED.name, str(rate_limit_fail_closed).lower()
    )

    server = fakeredis.FakeServer()
    budget_tracker = RedisBudgetTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    rl_tracker = RedisRateLimitTracker(
        _client=fakeredis.FakeRedis(server=server, decode_responses=True)
    )
    server.connected = False

    endpoint = GatewayEndpointConfig(
        endpoint_id="ep-matrix",
        endpoint_name="matrix-ep",
        rate_limits=[GatewayRateLimit(RateLimitKey.SERVICE, RateLimitRenewalPeriod.MINUTE, 5)]
        if has_rate_limits
        else [],
    )
    mock_provider = MagicMock()
    mock_provider.chat = AsyncMock(return_value=_hi_response())

    app = FastAPI()
    app.include_router(gateway_router)
    with (
        patch("mlflow.server.gateway_api._get_store", return_value=store),
        patch("mlflow.server.gateway_api.get_request_workspace", return_value=None),
        patch("mlflow.server.gateway_api.load_guardrails", return_value=[]),
        patch("mlflow.gateway.budget_tracker._budget_tracker", budget_tracker),
        patch("mlflow.gateway.rate_limit_tracker._rate_limit_tracker", rl_tracker),
        patch(
            "mlflow.server.gateway_api._create_provider_from_endpoint_name",
            return_value=(mock_provider, endpoint),
        ),
    ):
        client = TestClient(app)
        resp = client.post(
            "/gateway/mlflow/v1/chat/completions",
            json={"model": "matrix-ep", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert resp.status_code == expected_status
