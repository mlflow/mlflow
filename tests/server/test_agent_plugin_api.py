import pytest
from pydantic import ValidationError

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.agent_plugin_version import AgentPluginVersion
from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.skill import RegistryIcon, SkillStatus
from mlflow.entities.skill_source import GitSource, SkillSourceType
from mlflow.server.agent_plugin_api import (
    AgentPluginResponse,
    AgentPluginVersionResponse,
    CreateAgentPluginRequest,
    CreateAgentPluginVersionRequest,
    RegisterAgentPluginRequest,
    get_agent_plugin_api_route_prefixes,
    is_agent_plugin_api_path,
)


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
