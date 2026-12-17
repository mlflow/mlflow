import pytest

from mlflow.entities.agent_plugin import AgentPlugin
from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.utils.workspace_utils import resolve_entity_workspace_name


def test_agent_plugin_defaults():
    plugin = AgentPlugin(name="pr-workflow")
    assert plugin.organization == ""
    assert plugin.aliases == {}
    assert plugin.latest_version is None
    assert plugin.source_type is None
    assert plugin.asset_counts == {"skills": 0, "mcp_servers": 0}
    assert plugin.icons is None
    assert plugin.workspace == resolve_entity_workspace_name(None)


def test_agent_plugin_from_dict():
    data = {
        "name": "pr-workflow",
        "organization": "acme",
        "status": "active",
        "tags": {"team": "platform"},
        "aliases": {"production": "1.0.0"},
        "latest_version": "1.2.0",
        "source_type": "git",
        "asset_counts": {"skills": 3, "mcp_servers": 2},
    }
    restored = AgentPlugin.from_dict(data)
    assert restored.name == "pr-workflow"
    assert restored.organization == "acme"
    assert restored.status == SkillStatus.ACTIVE
    assert restored.aliases == {"production": "1.0.0"}
    assert restored.latest_version == "1.2.0"
    assert restored.source_type is SkillSourceType.GIT
    assert restored.asset_counts == {"skills": 3, "mcp_servers": 2}


def test_agent_plugin_from_dict_without_resolved_version_uses_empty_summary():
    restored = AgentPlugin.from_dict({"name": "pr-workflow"})

    assert restored.latest_version is None
    assert restored.status is None
    assert restored.source_type is None
    assert restored.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_from_dict_converts_alias_list_to_dict():
    # REST responses expose aliases as a list of {alias, version} objects.
    restored = AgentPlugin.from_dict({
        "name": "pr-workflow",
        "aliases": [
            {"alias": "production", "version": "1.0.0"},
            {"alias": "staging", "version": "1.2.0"},
        ],
    })
    assert restored.aliases == {"production": "1.0.0", "staging": "1.2.0"}


def test_agent_plugin_from_dict_parses_icons():
    icons = [
        {"src": "https://x/icon.png", "sizes": ["48x48"], "mimeType": "image/png", "theme": "dark"}
    ]
    plugin = AgentPlugin.from_dict({"name": "pr-workflow", "icons": icons})
    assert plugin.icons == icons


def test_agent_plugin_from_dict_missing_name():
    with pytest.raises(MlflowException, match="missing required field"):
        AgentPlugin.from_dict({"organization": "acme"})
