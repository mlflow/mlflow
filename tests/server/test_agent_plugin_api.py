from unittest import mock

import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from starlette.testclient import TestClient

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.mcp_server import MCPRemoteTransportType
from mlflow.entities.skill import RegistryIcon, SkillStatus
from mlflow.entities.skill_source import GitSource, SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.server.agent_plugin_api import (
    AgentPluginResponse,
    AgentPluginVersionResponse,
    CreateAgentPluginRequest,
    CreateAgentPluginVersionRequest,
    RegisterAgentPluginRequest,
    agent_plugin_router,
    get_agent_plugin_api_route_prefixes,
    is_agent_plugin_api_path,
)
from mlflow.server.fastapi_app import add_registry_exception_handlers
from mlflow.store.tracking import NOT_SET


def _create_agent_plugin_app() -> FastAPI:
    app = FastAPI()
    add_registry_exception_handlers(app)
    for prefix in get_agent_plugin_api_route_prefixes():
        app.include_router(agent_plugin_router, prefix=prefix)
    return app


def test_agent_plugin_api_route_prefixes():
    assert get_agent_plugin_api_route_prefixes() == (
        "/ajax-api/3.0/mlflow/agent-plugins",
        "/api/3.0/mlflow/agent-plugins",
    )
    assert is_agent_plugin_api_path("/api/3.0/mlflow/agent-plugins")
    assert is_agent_plugin_api_path("/ajax-api/3.0/mlflow/agent-plugins/@acme/demo")
    assert not is_agent_plugin_api_path("/api/3.0/mlflow/skills/demo")


def test_create_agent_plugin_request_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="unsupported"):
        CreateAgentPluginRequest(name="demo", unsupported=True)


def test_agent_plugin_parent_routes_are_registered_under_both_prefixes():
    client = TestClient(_create_agent_plugin_app())
    schema = client.get("/openapi.json").json()

    expected_routes = {
        "": {"post"},
        "/{name}": {"get", "patch"},
        "/@{organization}/{name}": {"get", "patch"},
    }
    for prefix in get_agent_plugin_api_route_prefixes():
        for suffix, methods in expected_routes.items():
            route = f"{prefix}{suffix}"
            assert route in schema["paths"], route
            assert methods <= set(schema["paths"][route]), route


def test_create_agent_plugin_parent_passes_identity_and_audit_user():
    plugin = AgentPlugin(name="demo", organization="acme")
    store = mock.Mock()
    store.create_agent_plugin.return_value = plugin
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            "/api/3.0/mlflow/agent-plugins",
            json={"name": "demo", "organization": "acme", "description": "A plugin"},
        )

    assert response.status_code == 200
    store.create_agent_plugin.assert_called_once_with(
        name="demo",
        organization="acme",
        description="A plugin",
        icons=None,
        created_by=None,
    )


@pytest.mark.parametrize(
    ("method", "path", "store_method", "payload", "expected_args"),
    [
        (
            "get",
            "/ajax-api/3.0/mlflow/agent-plugins/demo",
            "get_agent_plugin",
            None,
            {"name": "demo", "organization": ""},
        ),
        (
            "get",
            "/ajax-api/3.0/mlflow/agent-plugins/@acme/demo",
            "get_agent_plugin",
            None,
            {"name": "demo", "organization": "acme"},
        ),
        (
            "patch",
            "/ajax-api/3.0/mlflow/agent-plugins/demo",
            "update_agent_plugin",
            {},
            {
                "name": "demo",
                "organization": "",
                "description": NOT_SET,
                "icons": NOT_SET,
                "last_updated_by": None,
            },
        ),
        (
            "patch",
            "/ajax-api/3.0/mlflow/agent-plugins/@acme/demo",
            "update_agent_plugin",
            {"description": None, "icons": None},
            {
                "name": "demo",
                "organization": "acme",
                "description": None,
                "icons": None,
                "last_updated_by": None,
            },
        ),
    ],
)
def test_agent_plugin_parent_organization_routes(
    method: str,
    path: str,
    store_method: str,
    payload: dict[str, object] | None,
    expected_args: dict[str, object],
):
    plugin = AgentPlugin(name="demo", organization="acme")
    store = mock.Mock()
    getattr(store, store_method).return_value = plugin
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = getattr(client, method)(
            path,
            **({"json": payload} if payload is not None else {}),
        )

    assert response.status_code == 200
    getattr(store, store_method).assert_called_once_with(**expected_args)


def test_register_agent_plugin_request_includes_parent_identity():
    request = RegisterAgentPluginRequest(
        name="demo",
        organization="acme",
        version="1.2.3",
        plugin_json={"name": "demo", "version": "1.2.3"},
        skills=["reviewer"],
        status=SkillStatus.DRAFT.value,
    )

    assert request.name == "demo"
    assert request.organization == "acme"
    assert request.version == "1.2.3"
    assert request.status == SkillStatus.DRAFT.value


def test_create_agent_plugin_version_request_accepts_inline_mcp_configuration():
    request = CreateAgentPluginVersionRequest(
        mcp_servers={
            "remote": {
                "client_config": {
                    "type": "streamable-http",
                    "url": "https://mcp.example.com",
                },
                "server_name": "acme/search",
                "server_alias": "stable",
            }
        }
    )

    assert request.mcp_servers["remote"].model_dump(exclude_none=True) == {
        "client_config": {
            "type": "streamable-http",
            "url": "https://mcp.example.com",
        },
        "server_name": "acme/search",
        "server_alias": "stable",
    }


def test_agent_plugin_response_from_entity():
    entity = AgentPlugin(
        name="demo",
        organization="acme",
        description="A plugin",
        icons=[RegistryIcon(src="https://example.com/icon.png")],
        status=SkillStatus.ACTIVE,
        aliases={"stable": "1.2.3"},
        latest_version="1.2.3",
        tags={"team": "agentdev"},
        created_by="alice",
    )
    entity.source_type = SkillSourceType.GIT
    entity.asset_counts = {"skills": 3, "mcp_servers": 2}

    response = AgentPluginResponse.from_entity(entity)

    assert response.model_dump() == {
        "name": "demo",
        "organization": "acme",
        "workspace": "default",
        "description": "A plugin",
        "icons": [{"src": "https://example.com/icon.png"}],
        "status": "active",
        "latest_version": "1.2.3",
        "source_type": "git",
        "asset_counts": {"skills": 3, "mcp_servers": 2},
        "aliases": [{"alias": "stable", "version": "1.2.3"}],
        "tags": {"team": "agentdev"},
        "created_by": "alice",
        "last_updated_by": None,
        "creation_timestamp": None,
        "last_updated_timestamp": None,
    }


def test_agent_plugin_response_preserves_zero_counts_for_resolved_version():
    entity = AgentPlugin(name="demo", latest_version="1.2.3")
    entity.source_type = SkillSourceType.MLFLOW
    entity.asset_counts = {"skills": 0, "mcp_servers": 0}

    response = AgentPluginResponse.from_entity(entity)

    assert response.source_type == "mlflow"
    assert response.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_response_uses_null_source_and_zero_counts_without_version():
    response = AgentPluginResponse.from_entity(AgentPlugin(name="demo"))

    assert response.source_type is None
    assert response.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_version_response_uses_id_only_mcp_references():
    response = AgentPluginVersionResponse.from_entity(
        AgentPluginVersion(
            name="demo",
            organization="acme",
            version="1.2.3",
            plugin_json={"name": "demo", "version": "1.2.3"},
            source=GitSource(
                url="https://github.com/example/demo.git",
                ref="main",
                subpath="plugins/demo",
            ),
            source_type=SkillSourceType.GIT,
            skills=["reviewer@1"],
            mcp_servers={
                "github": MCPAccessEndpoint(
                    id="endpoint-1",
                    url="https://mcp.example.com",
                )
            },
            status=SkillStatus.ACTIVE,
            status_reason=None,
        )
    )

    assert response.source_type == "git"
    assert response.source == "https://github.com/example/demo.git"
    assert response.ref == "main"
    assert response.subpath == "plugins/demo"
    assert response.skills == ["reviewer@1"]
    assert response.mcp_servers["github"].model_dump() == {"endpoint_id": "endpoint-1"}
    assert "url" not in response.mcp_servers["github"].model_dump()


def test_create_agent_plugin_version_request_preserves_status_reason_presence():
    omitted = CreateAgentPluginVersionRequest()
    explicit_null = CreateAgentPluginVersionRequest(status_reason=None)

    assert "status_reason" not in omitted.model_fields_set
    assert "status_reason" in explicit_null.model_fields_set


def _agent_plugin_version_entity() -> AgentPluginVersion:
    return AgentPluginVersion(
        name="demo",
        organization="acme",
        version="1.2.3",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "demo",
            "version": "1.2.3",
        },
        skills=["skills:/review/1"],
        mcp_servers={"remote": MCPAccessEndpoint(id="endpoint-1")},
        status=SkillStatus.DRAFT,
        status_reason="Needs review",
    )


def test_create_agent_plugin_version_passes_members_and_source_to_store():
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.create_agent_plugin_version.return_value = version
    client = TestClient(_create_agent_plugin_app())
    body = {
        "version": "1.2.3",
        "plugin_json": version.plugin_json,
        "skills": ["skills:/review/1"],
        "mcp_servers": {
            "remote": {
                "client_config": {"type": "streamable-http", "url": "https://mcp.example.com"},
                "server_name": "acme/search",
                "transport_type": "streamable-http",
            }
        },
        "status": "draft",
        "status_reason": "Needs review",
    }

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post("/api/3.0/mlflow/agent-plugins/@acme/demo/versions", json=body)

    assert response.status_code == 200
    store.create_agent_plugin_version.assert_called_once()
    call = store.create_agent_plugin_version.call_args.kwargs
    assert call["name"] == "demo"
    assert call["organization"] == "acme"
    assert call["skills"] == ["skills:/review/1"]
    assert (
        call["mcp_servers"]["remote"].client_config
        == body["mcp_servers"]["remote"]["client_config"]
    )
    assert call["mcp_servers"]["remote"].transport_type is MCPRemoteTransportType.STREAMABLE_HTTP
    assert response.json()["mcp_servers"] == {"remote": {"endpoint_id": "endpoint-1"}}


@pytest.mark.parametrize(
    ("method", "path", "store_method", "payload", "expected_args"),
    [
        (
            "get",
            "/api/3.0/mlflow/agent-plugins/demo/versions/1.2.3",
            "get_agent_plugin_version",
            None,
            {"name": "demo", "version": "1.2.3", "organization": ""},
        ),
        (
            "get",
            "/api/3.0/mlflow/agent-plugins/@acme/demo/versions/1.2.3",
            "get_agent_plugin_version",
            None,
            {"name": "demo", "version": "1.2.3", "organization": "acme"},
        ),
        (
            "patch",
            "/api/3.0/mlflow/agent-plugins/demo/versions/1.2.3",
            "update_agent_plugin_version",
            {},
            {
                "name": "demo",
                "version": "1.2.3",
                "organization": "",
                "status": NOT_SET,
                "status_reason": NOT_SET,
                "last_updated_by": None,
            },
        ),
        (
            "patch",
            "/api/3.0/mlflow/agent-plugins/@acme/demo/versions/1.2.3",
            "update_agent_plugin_version",
            {"status_reason": None},
            {
                "name": "demo",
                "version": "1.2.3",
                "organization": "acme",
                "status": NOT_SET,
                "status_reason": None,
                "last_updated_by": None,
            },
        ),
    ],
)
def test_agent_plugin_version_routes(
    method: str,
    path: str,
    store_method: str,
    payload: dict[str, object] | None,
    expected_args: dict[str, object],
):
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    getattr(store, store_method).return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = getattr(client, method)(
            path,
            **({"json": payload} if payload is not None else {}),
        )

    assert response.status_code == 200
    getattr(store, store_method).assert_called_once_with(**expected_args)


def test_register_agent_plugin_reuses_existing_parent():
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.get_agent_plugin.return_value = AgentPlugin(name="demo", organization="acme")
    store.create_agent_plugin_version.return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            "/api/3.0/mlflow/agent-plugins/register",
            json={"name": "demo", "organization": "acme", "version": "1.2.3"},
        )

    assert response.status_code == 200
    store.get_agent_plugin.assert_called_once_with(name="demo", organization="acme")
    store.create_agent_plugin.assert_not_called()
    store.create_agent_plugin_version.assert_called_once()


def test_register_agent_plugin_creates_missing_parent():
    version = _agent_plugin_version_entity()
    store = mock.Mock()
    store.get_agent_plugin.side_effect = MlflowException(
        "missing", error_code=RESOURCE_DOES_NOT_EXIST
    )
    store.create_agent_plugin_version.return_value = version
    client = TestClient(_create_agent_plugin_app())

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        response = client.post(
            "/api/3.0/mlflow/agent-plugins/register",
            json={
                "organization": "acme",
                "plugin_json": {
                    "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                    "name": "demo",
                    "version": "1.2.3",
                },
            },
        )

    assert response.status_code == 200
    store.create_agent_plugin.assert_called_once_with(
        name="demo",
        organization="acme",
        description=None,
        icons=None,
        created_by=None,
    )
    store.create_agent_plugin_version.assert_called_once()
