import asyncio
import base64
import contextlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from packaging.version import Version
from starlette.requests import Request
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from mlflow.assistant.config import AssistantConfig, ProjectConfig
from mlflow.assistant.config import ProviderConfig as AssistantProviderConfig
from mlflow.assistant.providers import MlflowGatewayProvider, OllamaProvider
from mlflow.assistant.providers.base import (
    AssistantProvider,
    CLINotInstalledError,
    NotAuthenticatedError,
    ProviderConfig,
    ProviderNotConfiguredError,
)
from mlflow.assistant.providers.tool_executor import tool_workspace_env
from mlflow.assistant.types import Event, EventType, Message, ToolUseBlock
from mlflow.entities.workspace import Workspace
from mlflow.environment_variables import (
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    _MLFLOW_SERVER_TLS_LISTENER,
)
from mlflow.gateway.constants import MLFLOW_GATEWAY_AUTH_HEADER
from mlflow.server.assistant.api import (
    _BLOCK_REMOTE_ACCESS_ERROR_MSG,
    PermissionDecision,
    _AssistantAPIRoute,
    _enforce_remote_access,
    _is_localhost,
    _provider_allows_remote_access,
    _remote_access_policy,
    _RemoteAccessPolicy,
    assistant_router,
)
from mlflow.server.assistant.session import SESSION_DIR, SessionManager, save_process_pid
from mlflow.server.fastapi_app import add_fastapi_workspace_middleware
from mlflow.utils.os import is_windows
from mlflow.utils.workspace_utils import WORKSPACE_HEADER_NAME


class MockProvider(AssistantProvider):
    """Mock provider for testing."""

    @property
    def name(self) -> str:
        return "mock_provider"

    @property
    def display_name(self) -> str:
        return "Mock Provider"

    @property
    def description(self) -> str:
        return "Mock provider for testing"

    @property
    def config_path(self) -> Path:
        return Path.home() / ".mlflow" / "assistant" / "mock-config.json"

    def is_available(self) -> bool:
        return True

    def load_config(self) -> ProviderConfig:
        return ProviderConfig()

    def check_connection(self, echo=print) -> None:
        pass

    def resolve_skills_path(self, base_directory: Path) -> Path:
        return base_directory / ".mock" / "skills"

    def list_models(self, base_url: str | None = None, api_key: str | None = None) -> list[str]:
        raise NotImplementedError

    async def astream(
        self,
        prompt: str,
        tracking_uri: str,
        session_id: str | None = None,
        mlflow_session_id: str | None = None,
        cwd: Path | None = None,
        context: dict[str, Any] | None = None,
    ):
        yield Event.from_message(message=Message(role="user", content="Hello from mock"))
        yield Event.from_result(result="complete", session_id="mock-session-123")


class MockGatewayProvider(MockProvider):
    """Mock provider that reports the in-server gateway's name."""

    @property
    def name(self) -> str:
        return MlflowGatewayProvider.GATEWAY_PROVIDER_NAME


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    """Redirect config to tmp_path to avoid modifying real user config."""
    import mlflow.assistant.config as config_module

    config_home = tmp_path / ".mlflow" / "assistant"
    config_path = config_home / "config.json"

    monkeypatch.setattr(config_module, "MLFLOW_ASSISTANT_HOME", config_home)
    monkeypatch.setattr(config_module, "CONFIG_PATH", config_path)

    return config_home


@pytest.fixture(autouse=True)
def clear_sessions():
    """Clear session storage before each test."""
    if SESSION_DIR.exists():
        shutil.rmtree(SESSION_DIR)
    yield
    if SESSION_DIR.exists():
        shutil.rmtree(SESSION_DIR)


@pytest.fixture
def client():
    """Create test client with mock provider, treated as a localhost caller."""
    app = FastAPI()
    app.include_router(assistant_router)

    mock_provider = MockProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=mock_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        yield TestClient(app)


@contextlib.contextmanager
def _workspaces_enabled(monkeypatch, app):
    # The server's real workspace middleware, with every named workspace treated as existing.
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    add_fastapi_workspace_middleware(app)
    with patch(
        "mlflow.server.fastapi_app.resolve_workspace_for_request_if_enabled",
        side_effect=lambda path, header: Workspace(name=header or "default"),
    ) as resolve:
        yield
    resolve.assert_called()


@contextlib.contextmanager
def _serving_provider(provider):
    with (
        patch(
            "mlflow.server.assistant.api._get_selected_provider", return_value=provider
        ) as selected,
        patch("mlflow.server.assistant.api._is_localhost", return_value=True) as is_localhost,
    ):
        yield
    selected.assert_called()
    is_localhost.assert_called()


class _WorkspaceRecordingProvider(MockProvider):
    def __init__(self):
        self.tool_envs: list[dict[str, str]] = []

    async def astream(self, **kwargs):
        self.tool_envs.append(tool_workspace_env())
        yield Event.from_result(result="complete", session_id="provider-session")


def test_stream_runs_tools_in_the_latest_message_workspace(monkeypatch):
    app = FastAPI()
    app.include_router(assistant_router)
    provider = _WorkspaceRecordingProvider()
    with _workspaces_enabled(monkeypatch, app), _serving_provider(provider):
        client = TestClient(app)
        session_id = None
        for workspace in ["team-a", "team-b"]:
            # Like the UI, only the message request carries the workspace header; the
            # EventSource stream request cannot.
            r = client.post(
                "/ajax-api/3.0/mlflow/assistant/message",
                json={"message": "Which experiments do you see?", "session_id": session_id},
                headers={WORKSPACE_HEADER_NAME: workspace},
            )
            session_id = r.json()["session_id"]
            assert SessionManager.load(session_id).workspace == workspace
            assert client.get(r.json()["stream_url"]).status_code == 200

    assert provider.tool_envs == [{"MLFLOW_WORKSPACE": "team-a"}, {"MLFLOW_WORKSPACE": "team-b"}]


def test_stream_sets_no_tool_workspace_when_workspaces_are_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_WORKSPACE", "team-a")
    app = FastAPI()
    app.include_router(assistant_router)
    provider = _WorkspaceRecordingProvider()
    with _serving_provider(provider):
        client = TestClient(app)
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        assert SessionManager.load(r.json()["session_id"]).workspace is None
        assert client.get(r.json()["stream_url"]).status_code == 200

    assert provider.tool_envs == [{}]


def test_stream_ignores_saved_workspace_when_workspaces_are_disabled():
    app = FastAPI()
    app.include_router(assistant_router)
    provider = _WorkspaceRecordingProvider()
    with _serving_provider(provider):
        client = TestClient(app)
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        session_id = r.json()["session_id"]
        # A session saved while workspaces were enabled, streamed after they were turned off.
        session = SessionManager.load(session_id)
        session.workspace = "team-a"
        SessionManager.save(session_id, session)
        assert client.get(r.json()["stream_url"]).status_code == 200

    assert provider.tool_envs == [{}]


def test_message(client):
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={
            "message": "Hello",
            "context": {"trace_id": "tr-123", "experiment_id": "exp-456"},
        },
    )

    assert response.status_code == 200
    data = response.json()
    session_id = data["session_id"]
    assert session_id is not None
    assert (
        data["stream_url"] == f"/ajax-api/3.0/mlflow/assistant/sessions/{data['session_id']}/stream"
    )

    # continue the conversation
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "Second message", "session_id": session_id},
    )

    assert response.status_code == 200
    assert response.json()["session_id"] == session_id


def test_message_invalid_session_id_returns_422(client):
    # A malformed client-supplied session_id must be rejected at the boundary rather than
    # surfacing as a 500 from SessionManager's path-traversal guard deep in save().
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "Hello", "session_id": "../../etc/passwd"},
    )
    assert response.status_code == 422


def test_message_fills_in_working_dir_once_experiment_id_arrives(client, tmp_path):
    # A session started with no experiment_id has no working_dir, so file
    # tools (Read, and Bash + python/python3) are denied. Related to
    # GHSA-27c7-qx3r-x4f8: if a later message in the same session provides an
    # experiment_id, working_dir must be filled in rather than staying None
    # for the lifetime of the session.
    project_dir = tmp_path / "my_project"
    project_dir.mkdir()
    client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"projects": {"exp-456": {"type": "local", "location": str(project_dir)}}},
    )

    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "Hello"},
    )
    session_id = response.json()["session_id"]
    session = SessionManager.load(session_id)
    assert session.working_dir is None

    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={
            "message": "Now use my project",
            "session_id": session_id,
            "experiment_id": "exp-456",
        },
    )
    assert response.status_code == 200

    session = SessionManager.load(session_id)
    assert session.working_dir == project_dir


def test_message_does_not_overwrite_existing_working_dir(client, tmp_path):
    # A session's working_dir, once configured, must not be silently
    # replaced by a different experiment_id on a later message in the same
    # session.
    project_dir = tmp_path / "my_project"
    project_dir.mkdir()
    other_dir = tmp_path / "other_project"
    other_dir.mkdir()
    client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={
            "projects": {
                "exp-456": {"type": "local", "location": str(project_dir)},
                "exp-789": {"type": "local", "location": str(other_dir)},
            }
        },
    )

    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "Hello", "experiment_id": "exp-456"},
    )
    session_id = response.json()["session_id"]
    session = SessionManager.load(session_id)
    assert session.working_dir == project_dir

    client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={
            "message": "Switch projects?",
            "session_id": session_id,
            "experiment_id": "exp-789",
        },
    )

    session = SessionManager.load(session_id)
    assert session.working_dir == project_dir


def test_message_clears_omitted_turn_scoped_context(client):
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={
            "message": "Build a view",
            "context": {
                "trace_id": "tr-123",
                "customTraceView": {"guide": "authoring guide"},
            },
        },
    )
    session_id = response.json()["session_id"]

    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "What is 2+2?", "session_id": session_id},
    )

    assert response.status_code == 200
    session = SessionManager.load(session_id)
    assert session is not None
    assert "customTraceView" not in session.context
    assert session.context["trace_id"] == "tr-123"


def test_message_stream_url_includes_static_prefix(client, monkeypatch):
    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    response = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hello"})

    assert response.status_code == 200
    data = response.json()
    assert data["stream_url"].startswith("/myprefix/ajax-api/3.0/mlflow/assistant/sessions/")


def test_stream_not_found_for_invalid_session(client):
    response = client.get("/ajax-api/3.0/mlflow/assistant/sessions/invalid-session-id/stream")
    assert response.status_code == 404
    assert "Session not found" in response.json()["detail"]


def test_stream_bad_request_when_no_pending_message(client):
    # Create session and consume the pending message
    r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
    stream_url = r.json()["stream_url"]
    client.get(stream_url)

    # Try to stream again without a new message
    response = client.get(stream_url)

    assert response.status_code == 400
    assert "No pending message" in response.json()["detail"]


def test_stream_returns_sse_events(client):
    r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})

    response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]

    content = response.text
    assert "event: message" in content
    assert "event: done" in content
    assert "Hello from mock" in content


@pytest.mark.parametrize("event_type", [EventType.DONE, EventType.ERROR])
@pytest.mark.parametrize("include_session_id", [False, True])
@pytest.mark.asyncio
async def test_stream_preserves_followup_message(event_type, include_session_id):
    entered = asyncio.Event()
    release = asyncio.Event()
    calls = []

    class PausedProvider(MockProvider):
        async def astream(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                entered.set()
                await release.wait()
            data = {"session_id": "provider-session"} if include_session_id else {}
            yield Event(type=event_type, data=data)

    app = FastAPI()
    app.include_router(assistant_router)
    with _serving_provider(PausedProvider()):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://127.0.0.1:20082"
        ) as client:
            first = await client.post(
                "/ajax-api/3.0/mlflow/assistant/message", json={"message": "First message"}
            )
            assert first.status_code == 200
            session_id = first.json()["session_id"]
            stream = asyncio.create_task(client.get(first.json()["stream_url"]))
            try:
                await asyncio.wait_for(entered.wait(), timeout=10)
                followup = await client.post(
                    "/ajax-api/3.0/mlflow/assistant/message",
                    json={
                        "session_id": session_id,
                        "message": "Follow-up message",
                        "context": {"trace_id": "synthetic-trace"},
                    },
                )
                assert followup.status_code == 200
                accepted = SessionManager.load(session_id).to_dict()
                assert [m["content"] for m in accepted["messages"]] == [
                    "First message",
                    "Follow-up message",
                ]
                assert accepted["pending_message"]["content"] == "Follow-up message"

                release.set()
                response = await asyncio.wait_for(stream, timeout=10)
                assert response.status_code == 200
                assert f"event: {event_type.value}\n" in response.text
                accepted["provider_session_id"] = "provider-session" if include_session_id else None
                assert SessionManager.load(session_id).to_dict() == accepted

                response = await client.get(followup.json()["stream_url"])
                assert response.status_code == 200
                assert [call["prompt"] for call in calls] == ["First message", "Follow-up message"]
                assert calls[1]["session_id"] == accepted["provider_session_id"]
                assert calls[1]["context"] == {"trace_id": "synthetic-trace"}
                assert SessionManager.load(session_id).pending_message is None
            finally:
                release.set()
                stream.cancel()
                await asyncio.gather(stream, return_exceptions=True)


def test_stream_uses_default_provider_when_none_selected():
    app = FastAPI()
    app.include_router(assistant_router)

    mock_provider = MockProvider()
    with (
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=None),
        patch("mlflow.server.assistant.api.resolve_default_provider", return_value=mock_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        client = TestClient(app)
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})

        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    assert "Hello from mock" in response.text


def test_stream_uses_selected_provider_without_default_probe(client):
    with patch("mlflow.server.assistant.api.resolve_default_provider") as mock_resolve_default:
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    assert "Hello from mock" in response.text
    mock_resolve_default.assert_not_called()


def test_stream_authorizes_gateway_endpoint_use_for_gateway_provider():
    app = FastAPI()
    app.include_router(assistant_router)

    gateway_provider = MockGatewayProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[gateway_provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=gateway_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
        patch("mlflow.server.assistant.api.ensure_assistant_gateway_use_permission") as ensure,
    ):
        client = TestClient(app)
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    ensure.assert_called_once()


def test_stream_does_not_authorize_gateway_use_for_other_providers(client):
    # Only the in-server gateway provider needs the endpoint-USE grant; other providers must not
    # trigger an auth-store write.
    with patch("mlflow.server.assistant.api.ensure_assistant_gateway_use_permission") as ensure:
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    ensure.assert_not_called()


@pytest.mark.asyncio
async def test_stream_resolves_provider_off_event_loop():
    from mlflow.server.assistant.api import stream_response

    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.set_pending_message(role="user", content="hi")
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    event_loop_thread_id = threading.get_ident()

    def resolve_provider(remote=False):
        assert threading.get_ident() != event_loop_thread_id
        return MockProvider()

    with patch("mlflow.server.assistant.api._resolve_provider", side_effect=resolve_provider):
        response = await stream_response(mock_request, session_id)
        body = "".join([c async for c in response.body_iterator])

    assert "Hello from mock" in body


def test_health_check_returns_ok_when_healthy(client):
    response = client.get("/ajax-api/3.0/mlflow/assistant/providers/mock_provider/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_check_returns_404_for_unknown_provider(client):
    response = client.get("/ajax-api/3.0/mlflow/assistant/providers/unknown_provider/health")
    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


_HEALTH_URL = "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/health"


@pytest.mark.parametrize(
    "headers",
    [
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"},
        {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate"},
        {"Sec-Fetch-Site": "same-site", "Sec-Fetch-Mode": "no-cors"},
        {"Origin": "https://example.com", "Sec-Fetch-Site": "cross-site"},
        {"Origin": "https://example.com"},
        {"Origin": "null"},
    ],
)
def test_cross_site_request_is_blocked(client, headers):
    with patch.object(MockProvider, "check_connection") as check_connection:
        response = client.get(_HEALTH_URL, headers=headers)
    assert response.status_code == 403
    assert response.json()["detail"] == "Cross-origin request blocked"
    check_connection.assert_not_called()


def test_cross_site_request_is_blocked_for_model_listing(client):
    with patch.object(MockProvider, "list_models") as list_models:
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models",
            params={"base_url": "http://example.com"},
            headers={"Sec-Fetch-Site": "cross-site"},
        )
    assert response.status_code == 403
    list_models.assert_not_called()


def test_cross_site_post_is_blocked(client):
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/message",
        json={"message": "hi"},
        headers={"Origin": "https://example.com", "Sec-Fetch-Site": "cross-site"},
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Sec-Fetch-Site": "same-origin"},
        {"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate"},
        {"Origin": "http://localhost:3000", "Sec-Fetch-Site": "same-site"},
        {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "cross-site"},
        {"Origin": "https://mlflow.example.com", "Sec-Fetch-Site": "same-origin"},
    ],
)
def test_same_origin_and_non_browser_requests_are_allowed(client, headers):
    response = client.get(_HEALTH_URL, headers=headers)
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("origin", "status_code"),
    [
        ("https://app.example.com", 200),
        ("https://app.example.com.evil.test", 403),
        ("http://app.example.com", 403),
    ],
)
def test_cross_site_request_from_allowed_origin(client, monkeypatch, origin, status_code):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "https://app.example.com")
    response = client.get(_HEALTH_URL, headers={"Origin": origin, "Sec-Fetch-Site": "cross-site"})
    assert response.status_code == status_code


@pytest.mark.parametrize(
    ("env_name", "env_value"),
    [
        ("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "*"),
        ("MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", "true"),
    ],
)
def test_cross_site_request_allowed_when_cross_origin_checks_are_off(
    client, monkeypatch, env_name, env_value
):
    monkeypatch.setenv(env_name, env_value)
    response = client.get(
        _HEALTH_URL, headers={"Origin": "https://example.com", "Sec-Fetch-Site": "cross-site"}
    )
    assert response.status_code == 200


def test_health_check_returns_412_when_cli_not_installed():
    app = FastAPI()
    app.include_router(assistant_router)

    class CLINotInstalledProvider(MockProvider):
        def check_connection(self, echo=None):
            raise CLINotInstalledError("CLI not installed")

    provider = CLINotInstalledProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[provider]),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        client = TestClient(app)
        response = client.get("/ajax-api/3.0/mlflow/assistant/providers/mock_provider/health")
        assert response.status_code == 412
        assert "CLI not installed" in response.json()["detail"]


def test_health_check_returns_401_when_not_authenticated():
    app = FastAPI()
    app.include_router(assistant_router)

    class NotAuthenticatedProvider(MockProvider):
        def check_connection(self, echo=None):
            raise NotAuthenticatedError("Not authenticated")

    provider = NotAuthenticatedProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[provider]),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        client = TestClient(app)
        response = client.get("/ajax-api/3.0/mlflow/assistant/providers/mock_provider/health")
        assert response.status_code == 401
        assert "Not authenticated" in response.json()["detail"]


def test_get_providers_auto_resolves_available_default(client):
    response = client.get("/ajax-api/3.0/mlflow/assistant/providers")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"] == [
        {
            "name": "mock_provider",
            "display_name": "Mock Provider",
            "description": "Mock provider for testing",
            "available": True,
            "selected": False,
            "requires_api_key": False,
            "has_api_key": False,
            "allows_remote_access": False,
            "client_tool_delivery": "unsupported",
            "model_options": [],
        }
    ]
    assert data["resolved"] == {
        "name": "mock_provider",
        "model": None,
        "auto_selected": True,
        "requires_api_key": False,
        "has_api_key": False,
        "client_tool_delivery": "unsupported",
        "model_provider": None,
        "model_options": [],
        "provider_model": None,
    }
    assert data["gateway_vendor_options"]["openai"] == ["gpt-5.5"]


def test_get_providers_reports_native_client_tool_delivery_for_ollama():
    app = FastAPI()
    app.include_router(assistant_router)
    ollama_provider = OllamaProvider()

    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[ollama_provider]),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        response = TestClient(app).get("/ajax-api/3.0/mlflow/assistant/providers")

    assert response.status_code == 200
    provider = response.json()["providers"][0]
    assert provider["client_tool_delivery"] == "tool"


def test_get_providers_resolves_selected_managed_gateway_endpoint():
    app = FastAPI()
    app.include_router(assistant_router)
    gateway_provider = MlflowGatewayProvider()
    config = AssistantConfig(
        providers={
            MlflowGatewayProvider.GATEWAY_PROVIDER_NAME: AssistantProviderConfig(
                model="mlflow-assistant-openai",
                selected=True,
            )
        },
    )
    config.save()

    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[gateway_provider]),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        response = TestClient(app).get("/ajax-api/3.0/mlflow/assistant/providers")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"][0]["selected"] is True
    assert data["resolved"] == {
        "name": "mlflow_gateway",
        "model": "mlflow-assistant-openai",
        "auto_selected": False,
        "requires_api_key": False,
        "has_api_key": True,
        "client_tool_delivery": "tool",
        "model_provider": "openai",
        "model_options": ["gpt-5.5"],
        "provider_model": "gpt-5.5",
    }


def test_get_config_returns_empty_config(client):
    response = client.get("/ajax-api/3.0/mlflow/assistant/config")
    assert response.status_code == 200
    data = response.json()
    assert data["providers"] == {}
    assert data["projects"] == {}


def test_get_config_exposes_default_provider_when_none_selected():
    app = FastAPI()
    app.include_router(assistant_router)

    mock_provider = MockProvider()
    with (
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=None),
        patch("mlflow.server.assistant.api.resolve_default_provider", return_value=mock_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        response = TestClient(app).get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"]["mock_provider"]["selected"] is True
    assert data["providers"]["mock_provider"]["model"] == "default"


def test_get_config_does_not_list_gateway_models_for_default_provider():
    app = FastAPI()
    app.include_router(assistant_router)

    gateway_provider = MlflowGatewayProvider()
    gateway_provider.list_models = MagicMock(side_effect=AssertionError("should not list models"))
    with (
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=None),
        patch(
            "mlflow.server.assistant.api.resolve_default_provider", return_value=gateway_provider
        ),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        response = TestClient(app).get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"]["mlflow_gateway"]["selected"] is True
    assert data["providers"]["mlflow_gateway"]["model"] == "default"
    gateway_provider.list_models.assert_not_called()


def test_get_config_does_not_probe_gateway_default_provider(client):
    with (
        patch("mlflow.assistant.providers.ClaudeCodeProvider.is_available", return_value=False),
        patch("mlflow.assistant.providers.CodexProvider.is_available", return_value=False),
        patch(
            "mlflow.assistant.providers.MlflowGatewayProvider.is_available",
            side_effect=AssertionError("should not probe gateway"),
        ),
    ):
        response = client.get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    data = response.json()
    assert data["providers"] == {}


def test_get_config_returns_existing_config(client, tmp_path):
    # Set up existing config by saving it first
    project_dir = tmp_path / "project"
    project_dir.mkdir()

    config = AssistantConfig(
        providers={"claude_code": AssistantProviderConfig(model="default", selected=True)},
        projects={"exp-123": ProjectConfig(type="local", location=str(project_dir))},
    )
    config.save()

    response = client.get("/ajax-api/3.0/mlflow/assistant/config")
    assert response.status_code == 200
    data = response.json()
    assert data["providers"]["claude_code"]["model"] == "default"
    assert data["providers"]["claude_code"]["selected"] is True
    assert data["projects"]["exp-123"]["location"] == str(project_dir)


def test_get_config_redacts_project_location_for_remote_clients(tmp_path):
    app = FastAPI()
    app.include_router(assistant_router)

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    config = AssistantConfig(
        projects={"exp-123": ProjectConfig(type="local", location=str(project_dir))},
    )
    config.save()

    with patch("mlflow.server.assistant.api._is_localhost", return_value=False):
        response = TestClient(app).get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    assert "location" not in response.json()["projects"]["exp-123"]


def test_get_config_loads_config_once(client):
    with patch.object(AssistantConfig, "load", wraps=AssistantConfig.load) as mock_load:
        response = client.get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    assert mock_load.call_count == 1


@pytest.mark.parametrize(
    ("enabled", "allows_remote_access", "expected"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_get_config_remote_access_allowed(
    client, monkeypatch, enabled, allows_remote_access, expected
):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", str(enabled))
    # Hold the sandbox enabled so remote_access_allowed reflects the enabled/provider inputs and
    # does not depend on a docker executable being present on the test worker.
    monkeypatch.setattr("mlflow.server.assistant.api.assistant_sandbox_enabled", lambda: True)
    with patch("mlflow.server.assistant.api._get_selected_provider") as mock_get_selected_provider:
        mock_get_selected_provider.return_value.allows_remote_access = allows_remote_access
        response = client.get("/ajax-api/3.0/mlflow/assistant/config")

    assert response.status_code == 200
    assert response.json()["remote_access_allowed"] is expected


def test_message_blocked_for_remote_client_when_remote_access_off(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "false")
    app = FastAPI()
    app.include_router(assistant_router)

    mock_provider = MockProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=mock_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=False),
    ):
        client = TestClient(app)
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/message",
            json={"message": "Hello"},
        )

    assert response.status_code == 403
    assert "same host" in response.json()["detail"]


def test_assistant_route_without_policy_raises_at_startup():
    router = APIRouter(prefix="/assistant", route_class=_AssistantAPIRoute)

    async def unguarded_route():
        return {"status": "ok"}

    with pytest.raises(RuntimeError, match="missing a remote-access policy"):
        router.add_api_route("/unguarded", unguarded_route, methods=["GET"])


def test_deny_policy_route_with_provider_path_param_blocks_remote(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true")
    router = APIRouter(prefix="/assistant", route_class=_AssistantAPIRoute)

    @_remote_access_policy(_RemoteAccessPolicy.DENY)
    async def denied_route(provider: str):
        return {"provider": provider}

    router.add_api_route("/denied/{provider}", denied_route, methods=["GET"])
    app = FastAPI()
    app.include_router(router)

    with patch("mlflow.server.assistant.api._is_localhost", return_value=False):
        response = TestClient(app).get("/assistant/denied/unknown-provider")

    assert response.status_code == 403


def test_message_allowed_for_remote_client_when_provider_allows_remote_access(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true")
    app = FastAPI()
    app.include_router(assistant_router)

    class RemoteAllowedProvider(MockProvider):
        @property
        def allows_remote_access(self) -> bool:
            return True

    mock_provider = RemoteAllowedProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=mock_provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=False),
    ):
        client = TestClient(app)
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/message",
            json={"message": "Hello"},
        )

    assert response.status_code == 200


def test_update_config_sets_provider(client):
    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"providers": {"claude_code": {"model": "opus", "selected": True}}},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["providers"]["claude_code"]["selected"] is True


def test_update_config_rejects_non_dict_permissions(client):
    # A malformed `permissions` value (a string, not an object) must be rejected at the boundary
    # rather than raising AttributeError from perm_data.get() and surfacing as a 500.
    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"providers": {"claude_code": {"permissions": "full"}}},
    )
    assert response.status_code == 400


def test_update_config_rejects_non_dict_provider(client):
    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"providers": {"claude_code": "not-a-dict"}},
    )
    assert response.status_code == 400


def test_update_config_stores_gateway_vendor_api_key_in_llm_connections(client, isolated_config):
    with patch(
        "mlflow.server.assistant.api.ensure_gateway_connection",
        return_value="mlflow-assistant-openai",
    ) as mock_connect:
        response = client.put(
            "/ajax-api/3.0/mlflow/assistant/config",
            json={
                "providers": {
                    "mlflow_gateway": {
                        "gateway_vendor": "openai",
                        "api_key": "sk-secret-123",
                        "selected": True,
                    }
                }
            },
        )

    assert response.status_code == 200
    mock_connect.assert_called_once_with("openai", "sk-secret-123")
    data = response.json()
    assert data["providers"]["mlflow_gateway"]["selected"] is True
    assert data["providers"]["mlflow_gateway"]["model"] == "mlflow-assistant-openai"
    assert "sk-secret-123" not in (isolated_config / "config.json").read_text()


@pytest.mark.parametrize(
    "provider_data",
    [
        {"api_key": "sk-nope"},
        {"gateway_vendor": "openai", "api_key": "sk-nope"},
    ],
)
def test_update_config_rejects_api_key_outside_gateway_connection(client, provider_data):
    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"providers": {"claude_code": provider_data}},
    )

    assert response.status_code == 400
    assert "LLM Connections" in response.json()["detail"]


def test_update_config_gateway_connection_unsupported_returns_400(client):
    from mlflow.assistant.gateway_connection import GatewayUnsupportedError

    with patch(
        "mlflow.server.assistant.api.ensure_gateway_connection",
        side_effect=GatewayUnsupportedError("no gateway on this backend"),
    ):
        response = client.put(
            "/ajax-api/3.0/mlflow/assistant/config",
            json={
                "providers": {
                    "mlflow_gateway": {
                        "gateway_vendor": "openai",
                        "api_key": "sk-secret",
                    }
                }
            },
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "no gateway on this backend"


def test_update_config_sets_project(client, tmp_path):
    project_dir = tmp_path / "my_project"
    project_dir.mkdir()

    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"projects": {"exp-456": {"type": "local", "location": str(project_dir)}}},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["projects"]["exp-456"]["location"] == str(project_dir)


def test_update_config_expand_user_home(client, tmp_path):
    # Create a directory under a "fake home" structure to test ~ expansion
    fake_home = tmp_path / "home" / "user"
    project_dir = fake_home / "my_project"
    project_dir.mkdir(parents=True)

    with patch("mlflow.server.assistant.api.Path.expanduser") as mock_expanduser:
        # Make expanduser return our tmp_path directory
        mock_expanduser.return_value = project_dir

        response = client.put(
            "/ajax-api/3.0/mlflow/assistant/config",
            json={"projects": {"exp-456": {"type": "local", "location": "~/my_project"}}},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["projects"]["exp-456"]["location"] == str(project_dir)


def test_is_localhost_allows_ipv4():
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "127.0.0.1"
    assert _is_localhost(mock_request)


def test_is_localhost_allows_ipv6():
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "::1"
    assert _is_localhost(mock_request)


def test_is_localhost_blocks_external_ip():
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "192.168.1.100"
    assert not _is_localhost(mock_request)


def test_is_localhost_blocks_external_hostname():
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "external.example.com"
    assert not _is_localhost(mock_request)


def test_is_localhost_blocks_when_no_client():
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client = None
    assert not _is_localhost(mock_request)


@pytest.mark.parametrize(
    ("enabled", "allows_remote_access", "expected"),
    [
        (False, False, False),
        (False, True, False),
        (True, False, False),
        (True, True, True),
    ],
)
def test_provider_allows_remote_access(enabled, allows_remote_access, expected, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", str(enabled))
    # The sandbox requirement is covered separately (test_provider_remote_access_requires_sandbox);
    # hold it enabled here so this case does not depend on a docker executable being present.
    monkeypatch.setattr("mlflow.server.assistant.api.assistant_sandbox_enabled", lambda: True)
    provider = MagicMock()
    provider.allows_remote_access = allows_remote_access
    assert _provider_allows_remote_access(provider) is expected


def test_provider_allows_remote_access_no_provider_selected(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true")
    assert _provider_allows_remote_access(None) is False


def test_remote_request_blocked_without_loading_provider_when_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "false")
    app = FastAPI()
    app.include_router(assistant_router)

    with (
        patch("mlflow.server.assistant.api._is_localhost", return_value=False),
        patch("mlflow.server.assistant.api._get_route_provider") as mock_get_provider,
    ):
        response = TestClient(app).post(
            "/ajax-api/3.0/mlflow/assistant/message",
            json={"message": "hi"},
        )

    assert response.status_code == 403
    mock_get_provider.assert_not_called()


def test_invalid_remote_access_value_raises(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "bogus")
    provider = MagicMock()
    provider.allows_remote_access = True
    with pytest.raises(ValueError, match="MLFLOW_ENABLE_REMOTE_ASSISTANT"):
        _provider_allows_remote_access(provider)


def test_enforce_remote_access_allows_localhost_regardless_of_mode(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "false")
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "127.0.0.1"
    _enforce_remote_access(mock_request, None)  # should not raise


def test_enforce_remote_access_blocks_remote_when_disabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "false")
    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.client.host = "192.168.1.100"
    with pytest.raises(HTTPException, match="same host"):
        _enforce_remote_access(mock_request, None)


def test_validate_session_id_accepts_valid_uuid():
    valid_uuid = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    SessionManager.validate_session_id(valid_uuid)  # Should not raise


def test_validate_session_id_rejects_invalid_format():
    with pytest.raises(ValueError, match="Invalid session ID format"):
        SessionManager.validate_session_id("invalid-session-id")


def test_validate_session_id_rejects_path_traversal():
    with pytest.raises(ValueError, match="Invalid session ID format"):
        SessionManager.validate_session_id("../../../etc/passwd")


def _is_process_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):  # ValueError is raised on Windows
        return False


def test_patch_session_cancel_with_process(client):
    r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
    session_id = r.json()["session_id"]

    # Start a real subprocess and register it with the session
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"]) as proc:
        save_process_pid(session_id, proc.pid)

        assert _is_process_running(proc.pid)

        response = client.patch(
            f"/ajax-api/3.0/mlflow/assistant/sessions/{session_id}",
            json={"status": "cancelled"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "terminated" in data["message"]

        # Wait for the process to actually terminate
        proc.wait(timeout=5)
        assert proc.returncode is not None
        # On non-Windows, verify the process is no longer running via PID check.
        # Skip on Windows because PIDs are reused more aggressively.
        if not is_windows():
            assert not _is_process_running(proc.pid)


class _DeferredProvider(MockProvider):
    """Pauses at the prompt on the first turn; resumes from the decision in context."""

    async def astream(
        self,
        prompt,
        tracking_uri,
        session_id=None,
        mlflow_session_id=None,
        cwd=None,
        context=None,
    ):
        decisions = (context or {}).get("tool_decisions") or {}
        if not decisions:
            # First turn: surface the tool, emit the prompt, and end the turn.
            yield Event.from_message(
                Message(
                    role="assistant",
                    content=[ToolUseBlock(id="t1", name="Bash", input={"command": "echo hi"})],
                )
            )
            yield Event.from_permission_request("t1", "Bash", {"command": "echo hi"})
            yield Event.from_result(result=None, session_id="prov-paused")
            return
        # Resume: apply the delivered decision.
        allowed = decisions.get("t1") == "allow"
        yield Event.from_message(Message(role="assistant", content="ran" if allowed else "denied"))
        yield Event.from_result(result=None, session_id="prov-done")


@pytest.mark.parametrize(("decision", "expected_text"), [("allow", "ran"), ("deny", "denied")])
@pytest.mark.asyncio
async def test_stream_pauses_then_resumes(decision, expected_text):
    """The turn ENDS at the permission prompt (no hang, no cross-request state);
    a resume request then drives a fresh stream to completion.
    """
    from mlflow.server.assistant.api import resolve_permission, stream_response

    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.set_pending_message(role="user", content="hi")
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    provider = _DeferredProvider()

    # First turn: the stream completes immediately at the prompt (no await).
    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        first = "".join([c async for c in response.body_iterator])
    assert "permission_request" in first
    assert "event: done" in first

    # Deliver the decision, then a fresh stream resumes to completion.
    res = await resolve_permission(
        session_id, PermissionDecision(request_id="t1", decision=decision), mock_request
    )
    assert res.session_id == session_id

    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response2 = await stream_response(mock_request, session_id)
        second = "".join([c async for c in response2.body_iterator])
    assert expected_text in second
    assert "event: done" in second


class _CaptureProvider(MockProvider):
    """Records the prompt and context astream is called with, then completes."""

    def __init__(self):
        self.captured: dict[str, Any] = {}

    async def astream(
        self,
        prompt,
        tracking_uri,
        session_id=None,
        mlflow_session_id=None,
        cwd=None,
        context=None,
    ):
        self.captured = {"prompt": prompt, "tracking_uri": tracking_uri, "context": context or {}}
        yield Event.from_result(result=None, session_id="prov-done")


class _ErrorThenCaptureProvider(MockProvider):
    def __init__(self):
        self.session_ids: list[str | None] = []

    async def astream(
        self,
        prompt,
        tracking_uri,
        session_id=None,
        mlflow_session_id=None,
        cwd=None,
        context=None,
    ):
        self.session_ids.append(session_id)
        if len(self.session_ids) == 1:
            yield Event.from_error("invalid structured output", session_id="prov-error")
        else:
            assert session_id is not None
            yield Event.from_result(result=None, session_id=session_id)


@pytest.mark.asyncio
async def test_stream_preserves_provider_session_id_from_error_for_next_turn():
    from mlflow.server.assistant.api import stream_response

    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.set_pending_message(role="user", content="build a view")
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    provider = _ErrorThenCaptureProvider()

    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        first = "".join([chunk async for chunk in response.body_iterator])

    assert "event: error" in first
    session = SessionManager.load(session_id)
    assert session is not None
    assert session.provider_session_id == "prov-error"

    session.set_pending_message(role="user", content="repair the view")
    SessionManager.save(session_id, session)
    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        _ = "".join([chunk async for chunk in response.body_iterator])

    assert provider.session_ids == [None, "prov-error"]


@pytest.mark.asyncio
async def test_stream_prefers_new_message_over_stale_tool_decision():
    """A pending message and a stale decision can coexist if a resume stream never
    consumed the decision and the user typed again. The new message must win: the
    provider sees the prompt and NOT the stale tool_decisions (which would otherwise
    resume the abandoned turn and silently drop the message).
    """
    from mlflow.server.assistant.api import stream_response

    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.set_pending_message(role="user", content="what is 2+2")
    session.pending_tool_decisions = {"t1": "allow"}
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    provider = _CaptureProvider()

    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        _ = "".join([c async for c in response.body_iterator])

    assert provider.captured["prompt"] == "what is 2+2"
    assert "tool_decisions" not in provider.captured["context"]


@pytest.mark.asyncio
async def test_stream_tracking_uri_includes_static_prefix(monkeypatch):
    from mlflow.server.assistant.api import stream_response

    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.set_pending_message(role="user", content="hi")
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    provider = _CaptureProvider()

    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        _ = "".join([c async for c in response.body_iterator])

    assert provider.captured["tracking_uri"] == "http://localhost:5000/myprefix"


@pytest.mark.parametrize("tls_listener", [False, True])
def test_stream_gateway_provider_calls_the_server_itself_not_the_client_host(
    monkeypatch, tls_listener
):
    """The gateway provider sends the server's internal gateway token with its chat call, so
    that call must go to the server's own address even when the caller spoofs the Host header
    (GHSA-98p3-crmr-mxcx). The tracking URI handed to the provider still follows the Host header.
    """
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    if tls_listener:
        monkeypatch.setenv(_MLFLOW_SERVER_TLS_LISTENER.name, "true")
    app = FastAPI()
    app.include_router(assistant_router)
    provider = MlflowGatewayProvider()
    calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    class _Rejected:
        status = 500

        async def text(self):
            return "unreachable"

    class _FakePost:
        def __init__(self, url, kwargs):
            calls.append((url, kwargs.get("headers") or {}, kwargs))

        async def __aenter__(self):
            return _Rejected()

        async def __aexit__(self, *exc):
            return False

    with (
        _workspaces_enabled(monkeypatch, app),
        patch("mlflow.server.assistant.api.list_providers", return_value=[provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
        patch("mlflow.server.assistant.api.resolve_authenticated_username", return_value="alice"),
        patch("mlflow.server.assistant.api.ensure_assistant_gateway_use_permission"),
        patch.object(MlflowGatewayProvider, "list_models", return_value=["chat-endpoint"]),
        patch(
            "aiohttp.ClientSession.post",
            new=lambda self, url, **kwargs: _FakePost(url, kwargs),
        ),
    ):
        client = TestClient(app, base_url="http://127.0.0.1:5000")
        r = client.post(
            "/ajax-api/3.0/mlflow/assistant/message",
            json={"message": "Hi"},
            headers={WORKSPACE_HEADER_NAME: "team-a"},
        )
        response = client.get(r.json()["stream_url"], headers={"Host": "10.attacker.example:8080"})

    assert response.status_code == 200
    ((url, headers, kwargs),) = calls
    scheme = "https" if tls_listener else "http"
    assert url == f"{scheme}://127.0.0.1:5000/gateway/mlflow/v1/chat/completions"
    credential = base64.b64encode(b"alice:internal-secret").decode("ascii")
    assert headers[MLFLOW_GATEWAY_AUTH_HEADER] == f"Basic {credential}"
    # The destination is what matters. The Host header is the inbound request's own, which the
    # server's Host allowlist already admitted, so a custom --allowed-hosts keeps admitting it.
    assert headers["Host"] == "10.attacker.example:8080"
    # On a TLS listener the certificate is verified against that inbound name, not the address.
    assert kwargs.get("server_hostname") == ("10.attacker.example" if tls_listener else None)
    # The message's workspace rides along, so the gateway resolves the chat's workspace even
    # though the stream request carries no workspace header.
    assert headers[WORKSPACE_HEADER_NAME] == "team-a"


def test_stream_gateway_provider_forwards_caller_credentials_without_gateway_token(monkeypatch):
    # A third-party auth app (e.g. mlflow-oidc-auth) authenticates the gateway route with its own
    # middleware and never sees the internal gateway token, so the self-call reuses the caller's
    # credentials -- and only on the call to the server's own address.
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    app = FastAPI()
    app.include_router(assistant_router)
    provider = MlflowGatewayProvider()
    calls: list[tuple[str, dict[str, str]]] = []

    class _Rejected:
        status = 500

        async def text(self):
            return "unreachable"

    class _FakePost:
        def __init__(self, url, kwargs):
            calls.append((url, kwargs.get("headers") or {}))

        async def __aenter__(self):
            return _Rejected()

        async def __aexit__(self, *exc):
            return False

    with (
        patch(
            "mlflow.server.assistant.api._get_selected_provider", return_value=provider
        ) as get_selected_provider,
        patch("mlflow.server.assistant.api._is_localhost", return_value=True) as is_localhost,
        patch(
            "mlflow.server.assistant.api.resolve_authenticated_username", return_value="alice"
        ) as resolve_username,
        patch(
            "mlflow.server.assistant.api.ensure_assistant_gateway_use_permission"
        ) as ensure_permission,
        patch.object(
            MlflowGatewayProvider, "list_models", return_value=["chat-endpoint"]
        ) as list_models,
        patch(
            "aiohttp.ClientSession.post",
            new=lambda self, url, **kwargs: _FakePost(url, kwargs),
        ),
    ):
        client = TestClient(app, base_url="http://127.0.0.1:5000")
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(
            r.json()["stream_url"],
            headers={"Authorization": "Bearer user-token", "Cookie": "session=abc"},
        )

    get_selected_provider.assert_called()
    is_localhost.assert_called()
    resolve_username.assert_called()
    ensure_permission.assert_called_once_with("alice")
    list_models.assert_called_once_with(None, None)
    assert response.status_code == 200
    ((url, headers),) = calls
    assert url == "http://127.0.0.1:5000/gateway/mlflow/v1/chat/completions"
    assert headers["Authorization"] == "Bearer user-token"
    assert headers["Cookie"] == "session=abc"
    assert MLFLOW_GATEWAY_AUTH_HEADER not in headers


def test_stream_gateway_provider_reports_old_aiohttp_on_a_tls_listener(monkeypatch):
    monkeypatch.setenv(_MLFLOW_SERVER_TLS_LISTENER.name, "true")
    monkeypatch.setattr(
        "mlflow.assistant.providers.mlflow_gateway._AIOHTTP_VERSION", Version("3.8.6")
    )
    app = FastAPI()
    app.include_router(assistant_router)
    provider = MlflowGatewayProvider()

    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
        patch("mlflow.server.assistant.api.ensure_assistant_gateway_use_permission"),
        patch.object(MlflowGatewayProvider, "list_models", return_value=["chat-endpoint"]),
        patch("aiohttp.ClientSession.post", side_effect=AssertionError("must not be called")),
    ):
        client = TestClient(app, base_url="http://127.0.0.1:5000")
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    assert "event: error" in response.text
    assert "aiohttp>=3.9" in response.text


@pytest.mark.asyncio
async def test_stream_forwards_tool_decision_when_no_pending_message():
    """A genuine resume (decision delivered, no new message) still forwards the
    tool_decisions so the provider can continue the paused turn.
    """
    from mlflow.server.assistant.api import stream_response

    session_id = "f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47"
    session = SessionManager.create()
    session.pending_tool_decisions = {"t1": "allow"}
    SessionManager.save(session_id, session)

    mock_request = MagicMock()
    # The route handler normally sets this; direct-call tests emulate a no-auth server.
    mock_request.state.assistant_username = None
    mock_request.base_url = "http://localhost:5000/"
    mock_request.client.host = "127.0.0.1"
    provider = _CaptureProvider()

    with patch("mlflow.server.assistant.api._get_selected_provider", return_value=provider):
        response = await stream_response(mock_request, session_id)
        _ = "".join([c async for c in response.body_iterator])

    assert provider.captured["prompt"] == ""
    assert provider.captured["context"]["tool_decisions"] == {"t1": "allow"}


def test_resolve_permission_rejects_invalid_session(client):
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/sessions/not-a-uuid/permission",
        json={"request_id": "t1", "decision": "allow"},
    )
    assert response.status_code == 400


def test_resolve_permission_returns_404_for_unknown_session(client):
    # Well-formed UUID, but no such session exists.
    response = client.post(
        "/ajax-api/3.0/mlflow/assistant/sessions/f5f28c66-5ec6-46a1-9a2e-ca55fb64bf47/permission",
        json={"request_id": "t1", "decision": "allow"},
    )
    assert response.status_code == 404


def test_install_skills_success(client):
    with patch(
        "mlflow.server.assistant.api.install_skills", return_value=["skill1", "skill2"]
    ) as mock_install:
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/skills/install",
            json={"type": "custom", "custom_path": "/tmp/test-skills"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["installed_skills"] == ["skill1", "skill2"]
        expected_path = os.path.join(os.sep, "tmp", "test-skills")
        assert data["skills_directory"] == expected_path
        mock_install.assert_called_once_with(Path(expected_path))


def test_install_skills_skips_when_already_installed(client):
    with (
        patch("mlflow.server.assistant.api.Path.exists", return_value=True),
        patch(
            "mlflow.server.assistant.api.list_installed_skills",
            return_value=["existing_skill"],
        ) as mock_list,
        patch("mlflow.server.assistant.api.install_skills") as mock_install,
    ):
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/skills/install",
            json={"type": "custom", "custom_path": "/tmp/test-skills"},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["installed_skills"] == ["existing_skill"]
        mock_install.assert_not_called()
        mock_list.assert_called_once()


def test_install_skills_blocked_for_remote_client(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", "true")
    app = FastAPI()
    app.include_router(assistant_router)

    with patch("mlflow.server.assistant.api._is_localhost", return_value=False):
        client = TestClient(app)
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/skills/install",
            json={"type": "global"},
        )

    assert response.status_code == 403
    assert "same host" in response.json()["detail"]


def test_install_skills_requires_explicit_selected_provider():
    app = FastAPI()
    app.include_router(assistant_router)

    with (
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=None),
        patch("mlflow.server.assistant.api.resolve_default_provider") as mock_resolve_default,
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        client = TestClient(app)
        response = client.post(
            "/ajax-api/3.0/mlflow/assistant/skills/install",
            json={"type": "custom", "custom_path": "/tmp/test-skills"},
        )

    assert response.status_code == 412
    assert "No assistant provider" in response.json()["detail"]
    mock_resolve_default.assert_not_called()


def test_update_config_partial_update_preserves_selected_provider(client):
    ollama = OllamaProvider.OLLAMA_PROVIDER_NAME
    # Pre-populate config: claude_code selected, ollama exists but not selected
    config = AssistantConfig(
        providers={
            "claude_code": AssistantProviderConfig(model="opus", selected=True),
            ollama: AssistantProviderConfig(
                model="llama3", selected=False, base_url="http://localhost:11434"
            ),
        }
    )
    config.save()

    # Partially update ollama base_url without a selected flag
    response = client.put(
        "/ajax-api/3.0/mlflow/assistant/config",
        json={"providers": {ollama: {"base_url": "http://localhost:12345"}}},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["providers"]["claude_code"]["selected"] is True
    assert data["providers"][ollama]["selected"] is False
    assert data["providers"][ollama]["base_url"] == "http://localhost:12345"


def test_list_ollama_models_returns_model_list(client):
    mock_provider = MockProvider()
    mock_provider.list_models = MagicMock(return_value=["llama3"])

    with patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]):
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models",
            params={"base_url": "http://localhost:11434"},
        )

    assert response.status_code == 200
    assert response.json() == {"models": ["llama3"]}
    mock_provider.list_models.assert_called_once_with("http://localhost:11434", None)


def test_list_models_reads_api_key_from_header_not_query(client):
    """api_key must travel as the X-API-Key header so it stays out of access
    logs, browser history, and referer headers. This test pins that
    contract and verifies the value reaches the provider unchanged.
    """
    mock_provider = MockProvider()
    mock_provider.list_models = MagicMock(return_value=["llama3"])

    with patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]):
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models",
            params={"base_url": "http://localhost:11434"},
            headers={"X-API-Key": "sk-test-secret"},
        )

    assert response.status_code == 200
    assert response.json() == {"models": ["llama3"]}
    mock_provider.list_models.assert_called_once_with("http://localhost:11434", "sk-test-secret")


def test_list_models_ignores_api_key_query_param(client):
    """Defense in depth: even if a caller passes api_key as a query param,
    the endpoint must not forward it to the provider — that would re-enable
    the access-log leak the header migration was meant to prevent.
    """
    mock_provider = MockProvider()
    mock_provider.list_models = MagicMock(return_value=["llama3"])

    with patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]):
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models",
            params={"base_url": "http://localhost:11434", "api_key": "sk-leaked"},
        )

    assert response.status_code == 200
    mock_provider.list_models.assert_called_once_with("http://localhost:11434", None)


def test_list_ollama_models_returns_412_when_not_installed(client):
    class MissingDependencyProvider(MockProvider):
        def list_models(self, base_url: str | None = None, api_key: str | None = None) -> list[str]:
            raise CLINotInstalledError("ollama package missing")

    with patch(
        "mlflow.server.assistant.api.list_providers",
        return_value=[MissingDependencyProvider()],
    ):
        response = client.get("/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models")

    assert response.status_code == 412
    assert "ollama" in response.json()["detail"].lower()


def test_list_ollama_models_returns_503_on_connection_failure(client):
    class UnreachableProvider(MockProvider):
        def list_models(self, base_url: str | None = None, api_key: str | None = None) -> list[str]:
            raise ProviderNotConfiguredError("Cannot connect to Ollama server")

    with patch("mlflow.server.assistant.api.list_providers", return_value=[UnreachableProvider()]):
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/mock_provider/models",
            params={"base_url": "http://localhost:11434"},
        )

    assert response.status_code == 503
    assert "Cannot connect" in response.json()["detail"]


def test_list_provider_models_returns_404_for_unsupported_provider(client):
    class UnsupportedProvider(MockProvider):
        @property
        def name(self) -> str:
            return "unsupported_provider"

    with patch(
        "mlflow.server.assistant.api.list_providers",
        return_value=[UnsupportedProvider()],
    ):
        response = client.get(
            "/ajax-api/3.0/mlflow/assistant/providers/unsupported_provider/models"
        )

    assert response.status_code == 404
    assert "not supported" in response.json()["detail"]


@pytest.mark.parametrize(
    ("restricted", "message"),
    [
        (True, "is only available on the MLflow server host"),
        (False, "No assistant provider is configured or available."),
    ],
)
def test_stream_explains_a_host_only_provider_to_restricted_callers(restricted, message):
    app = FastAPI()
    app.include_router(assistant_router)

    with (
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=MockProvider()),
        patch("mlflow.server.assistant.api._resolve_provider", return_value=None),
        patch("mlflow.server.assistant.api._is_restricted_caller", return_value=restricted),
        patch("mlflow.server.assistant.api._is_localhost", return_value=True),
    ):
        client = TestClient(app)
        r = client.post("/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hi"})
        response = client.get(r.json()["stream_url"])

    assert response.status_code == 200
    assert message in response.text


def _request_from(client_host: str, headers: list[tuple[str, str]]) -> Request:
    return Request({
        "type": "http",
        "method": "POST",
        "path": "/",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        "client": (client_host, 54321),
    })


@pytest.mark.parametrize(
    "header",
    ["X-Forwarded-For", "Forwarded", "X-Forwarded-Host", "X-Forwarded-Proto", "X-Real-IP", "Via"],
)
def test_is_localhost_blocks_forwarded_request_with_loopback_client(header):
    assert not _is_localhost(_request_from("127.0.0.1", [(header, "127.0.0.1")]))


def test_is_localhost_allows_direct_loopback_request():
    assert _is_localhost(_request_from("127.0.0.1", [("Content-Type", "application/json")]))


@pytest.mark.parametrize(
    ("peer", "trusted_proxies"),
    [
        # Operator widened uvicorn's proxy trust to every peer (--forwarded-allow-ips=*)
        (("203.0.113.9", 4321), "*"),
        # uvicorn's default: a same-host reverse proxy passing the caller's header through verbatim
        (("127.0.0.1", 4321), "127.0.0.1"),
    ],
)
def test_message_blocks_remote_caller_spoofing_loopback_via_x_forwarded_for(
    monkeypatch, peer, trusted_proxies
):
    monkeypatch.delenv("MLFLOW_ENABLE_REMOTE_ASSISTANT", raising=False)
    app = FastAPI()
    app.include_router(assistant_router)
    mock_provider = MockProvider()
    with (
        patch("mlflow.server.assistant.api.list_providers", return_value=[mock_provider]),
        patch("mlflow.server.assistant.api._get_selected_provider", return_value=mock_provider),
    ):
        proxied = TestClient(
            ProxyHeadersMiddleware(app, trusted_hosts=trusted_proxies), client=peer
        )
        spoofed = proxied.post(
            "/ajax-api/3.0/mlflow/assistant/message",
            json={"message": "Hello"},
            headers={"X-Forwarded-For": "127.0.0.1"},
        )
        direct = TestClient(app, client=("127.0.0.1", 4321)).post(
            "/ajax-api/3.0/mlflow/assistant/message", json={"message": "Hello"}
        )

    assert spoofed.status_code == 403
    assert spoofed.json()["detail"] == _BLOCK_REMOTE_ACCESS_ERROR_MSG
    assert direct.status_code == 200
