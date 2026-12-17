import json
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient
from werkzeug.datastructures import Authorization

from mlflow.server import STATIC_PREFIX_ENV_VAR, agent_plugin_api, auth
from mlflow.server.agent_plugin_api import (
    agent_plugin_router,
    get_agent_plugin_api_route_prefixes,
)


@pytest.fixture(params=["", "/mlflow"])
def static_prefix(request, monkeypatch):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, request.param)
    return request.param


@pytest.fixture
def client(static_prefix, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "false")
    app = FastAPI()
    for prefix in get_agent_plugin_api_route_prefixes():
        app.include_router(agent_plugin_router, prefix=prefix)
    auth.add_fastapi_permission_middleware(app)
    with TestClient(app) as result:
        yield result


@pytest.mark.parametrize("prefix", ["api", "ajax-api"])
@pytest.mark.parametrize("fail_closed", ["true", "false"])
@pytest.mark.parametrize("identity", ["anonymous", "user", "admin"])
@pytest.mark.parametrize("multipart", [False, True])
def test_import_is_blocked_until_authorization_is_implemented(
    client, static_prefix, monkeypatch, prefix, fail_closed, identity, multipart
):
    monkeypatch.setenv("MLFLOW_BASIC_AUTH_FAIL_CLOSED", fail_closed)
    user = (
        None
        if identity == "anonymous"
        else SimpleNamespace(id=1, username="alice", is_admin=identity == "admin")
    )
    metadata = {
        "plugin_json": {
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "plugin",
            "version": "1.0.0",
        }
    }
    payload = (
        {
            "files": {
                "metadata": (None, json.dumps(metadata)),
                "content": ("plugin.tar.gz", b"must not be inspected", "application/gzip"),
            }
        }
        if multipart
        else {"json": metadata | {"source": "https://example.com/plugin.git"}}
    )
    with (
        mock.patch.object(auth, "authenticate_fastapi_request_user", return_value=user) as login,
        mock.patch.object(agent_plugin_api, "import_plugin") as import_plugin,
    ):
        response = client.post(
            f"{static_prefix}/{prefix}/3.0/mlflow/agent-plugins/import", **payload
        )
        login.assert_called_once()
        import_plugin.assert_not_called()
    assert response.status_code == (401 if identity == "anonymous" else 403)
    if identity == "anonymous":
        assert response.headers["www-authenticate"] == 'Basic realm="mlflow"'
    else:
        assert response.text == "Permission denied"


@pytest.mark.parametrize(
    ("method", "route"),
    [
        ("GET", "demo"),
        ("POST", "demo/versions"),
        ("POST", "register"),
    ],
)
@pytest.mark.parametrize("prefix", ["api", "ajax-api"])
@pytest.mark.parametrize("fail_closed", ["true", "false"])
@pytest.mark.parametrize("identity", ["anonymous", "user", "admin"])
def test_agent_plugin_api_is_blocked_until_authorization_is_implemented(
    client, static_prefix, monkeypatch, method, route, prefix, fail_closed, identity
):
    # Temporary fail-closed behavior; replace with permission coverage in RHAI-57320.
    monkeypatch.setenv("MLFLOW_BASIC_AUTH_FAIL_CLOSED", fail_closed)
    user = (
        None
        if identity == "anonymous"
        else SimpleNamespace(id=1, username="alice", is_admin=identity == "admin")
    )

    with mock.patch.object(auth, "authenticate_fastapi_request_user", return_value=user) as login:
        response = client.request(
            method,
            f"{static_prefix}/{prefix}/3.0/mlflow/agent-plugins/{route}",
            json={},
        )

    login.assert_called_once()
    assert response.status_code == (401 if identity == "anonymous" else 403)
    if identity == "anonymous":
        assert response.headers["www-authenticate"] == 'Basic realm="mlflow"'
    else:
        assert response.text == "Permission denied"


@pytest.mark.parametrize("is_admin", [False, True])
@pytest.mark.parametrize(
    "route",
    [
        "api/2.0/mlflow-artifacts/artifacts/agent-plugins/@acme/demo/token/mcp.json",
        "ajax-api/2.0/mlflow-artifacts/artifacts/workspaces/team-a/%2561gent-plugins/demo/SKILL.md",
    ],
)
def test_fastapi_agent_plugin_download_denied(client, static_prefix, monkeypatch, is_admin, route):
    monkeypatch.setenv("MLFLOW_BASIC_AUTH_FAIL_CLOSED", "false")
    monkeypatch.setattr(auth, "auth_config", auth.auth_config._replace(default_permission="READ"))
    user = SimpleNamespace(id=1, username="alice", is_admin=is_admin)
    monkeypatch.setattr(auth, "authenticate_fastapi_request_user", lambda request: user)
    response = client.get(f"{static_prefix}/{route}", params={"path": "uploads/public"})
    assert response.status_code == 403
    assert response.text == "Permission denied"


@pytest.mark.parametrize("is_admin", [False, True])
@pytest.mark.parametrize(
    "route",
    [
        "artifacts?path=agent-plugins",
        "artifacts/agent-plugins/demo/token/skills/member/SKILL.md?path=uploads/public",
        "presigned/workspaces/team-a/agent-plugins/@acme/demo/token/mcp.json",
    ],
)
def test_flask_agent_plugin_artifact_read_denied(monkeypatch, is_admin, route):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "false")
    monkeypatch.setenv("MLFLOW_BASIC_AUTH_FAIL_CLOSED", "false")
    monkeypatch.setattr(auth, "auth_config", auth.auth_config._replace(default_permission="READ"))
    monkeypatch.setattr(
        auth, "authenticate_request", lambda: Authorization("basic", {"username": "alice"})
    )
    monkeypatch.setattr(auth, "sender_is_admin", lambda: is_admin)
    with auth.app.test_request_context(f"/ajax-api/2.0/mlflow-artifacts/{route}"):
        assert auth._before_request().status_code == 403
