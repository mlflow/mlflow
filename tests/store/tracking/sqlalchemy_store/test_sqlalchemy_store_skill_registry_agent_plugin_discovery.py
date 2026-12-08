import pytest

from mlflow.entities.skill import SkillStatus
from mlflow.exceptions import MlflowException
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock

_PLUGIN_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"


def _create_plugin_version(
    store,
    version="1.0.0",
    *,
    name="developer-tools",
    organization="acme",
    status=SkillStatus.ACTIVE,
    skills=None,
):
    return store.create_agent_plugin_version(
        name,
        organization=organization,
        version=version,
        plugin_json={"$schema": _PLUGIN_SCHEMA, "name": name, "version": version},
        skills=skills,
        status=status,
    )


def _create_skill_version(store, name="linting", organization="acme"):
    return store.create_skill_version(
        name,
        organization=organization,
        source_type="git",
        source=f"https://example.com/{name}.git",
    )


def _delete_skill_version(store, version, name="linting", organization="acme"):
    # Active versions must be deprecated before they can be deleted.
    store.update_skill_version(
        name, version, organization=organization, status=SkillStatus.DEPRECATED
    )
    store.delete_skill_version(name, version, organization=organization)


def _delete_plugin_version(store, version, name="developer-tools", organization="acme"):
    store.update_agent_plugin_version(
        name, version, organization=organization, status=SkillStatus.DEPRECATED
    )
    store.delete_agent_plugin_version(name, version, organization=organization)


def _create_withdrawn_plugin_version(store, version="1.0.0"):
    """A plugin version is withdrawn once one of its Skill members is deleted."""
    skill_version = _create_skill_version(store)
    _create_plugin_version(
        store, version, skills=[f"skills:/@acme/linting/{skill_version.version}"]
    )
    _delete_skill_version(store, skill_version.version)


@pytest.fixture
def plugin(store):
    return store.create_agent_plugin("developer-tools", organization="acme")


# --- Tags ---


def test_agent_plugin_tag_can_be_set_overwritten_and_deleted(store, plugin):
    store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")
    store.set_agent_plugin_tag("developer-tools", "team", "security", organization="acme")
    store.set_agent_plugin_tag("developer-tools", "tier", "gold", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").tags == {
        "team": "security",
        "tier": "gold",
    }

    store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").tags == {"tier": "gold"}
    with pytest.raises(MlflowException, match="Tag 'team' not found") as e:
        store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tag_requires_existing_plugin(store):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tags_are_scoped_by_organization(store, plugin):
    store.create_agent_plugin("developer-tools", organization="other")
    store.set_agent_plugin_tag("developer-tools", "team", "platform", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="other").tags == {}
    with pytest.raises(MlflowException, match="Tag 'team' not found"):
        store.delete_agent_plugin_tag("developer-tools", "team", organization="other")


def test_agent_plugin_version_tag_can_be_set_overwritten_and_deleted(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    store.set_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", "false", organization="acme"
    )
    store.set_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", "true", organization="acme"
    )

    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    v2 = store.get_agent_plugin_version("developer-tools", "2.0.0", organization="acme")
    assert v1.tags == {"approved": "true"}
    assert v2.tags == {}

    store.delete_agent_plugin_version_tag(
        "developer-tools", "1.0.0", "approved", organization="acme"
    )

    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert v1.tags == {}
    with pytest.raises(MlflowException, match="Tag 'approved' not found") as e:
        store.delete_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_missing_version(store, plugin):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "9.9.9", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_deleted_version(store, plugin):
    _create_plugin_version(store)
    _delete_plugin_version(store, "1.0.0")

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_version_tag_rejects_withdrawn_version(store, plugin):
    _create_withdrawn_plugin_version(store)

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_tags_are_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            store.create_agent_plugin("developer-tools", organization="acme")
            _create_plugin_version(store)

    with WorkspaceContext("team-a"):
        store.set_agent_plugin_tag("developer-tools", "team", "a", organization="acme")
        store.set_agent_plugin_version_tag(
            "developer-tools", "1.0.0", "approved", "true", organization="acme"
        )

    with WorkspaceContext("team-b"):
        assert store.get_agent_plugin("developer-tools", organization="acme").tags == {}
        version = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
        assert version.tags == {}
        with pytest.raises(MlflowException, match="not found"):
            store.delete_agent_plugin_tag("developer-tools", "team", organization="acme")


# --- Aliases ---


@pytest.mark.parametrize("status", [SkillStatus.DRAFT, SkillStatus.ACTIVE, SkillStatus.DEPRECATED])
def test_agent_plugin_alias_resolves_regardless_of_target_status(store, plugin, status):
    _create_plugin_version(store)
    if status is not SkillStatus.ACTIVE:
        store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=status
        )

    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "production", organization="acme"
    )
    assert resolved.version == "1.0.0"
    assert resolved.status == status
    assert resolved.aliases == ["production"]
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "1.0.0"
    }


def test_agent_plugin_alias_can_be_retargeted(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")

    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "production", "2.0.0", organization="acme")

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "production", organization="acme"
    )
    assert resolved.version == "2.0.0"
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "2.0.0"
    }
    v1 = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert v1.aliases == []


@pytest.mark.parametrize("alias", ["latest", "LATEST"])
def test_agent_plugin_alias_latest_is_reserved(store, plugin, alias):
    _create_plugin_version(store)

    with pytest.raises(MlflowException, match="reserved") as e:
        store.set_agent_plugin_alias("developer-tools", alias, "1.0.0", organization="acme")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    with pytest.raises(MlflowException, match="cannot be deleted") as e:
        store.delete_agent_plugin_alias("developer-tools", alias, organization="acme")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


def test_agent_plugin_alias_latest_resolves_to_latest_version(store, plugin):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")
    _create_plugin_version(store, "3.0.0", status=SkillStatus.DRAFT)

    resolved = store.get_agent_plugin_version_by_alias(
        "developer-tools", "latest", organization="acme"
    )

    assert resolved.version == "2.0.0"


def test_agent_plugin_alias_rejects_missing_target(store, plugin):
    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}


def test_agent_plugin_alias_rejects_deleted_target(store, plugin):
    _create_plugin_version(store)
    _delete_plugin_version(store, "1.0.0")

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_rejects_withdrawn_target(store, plugin):
    _create_withdrawn_plugin_version(store)

    with pytest.raises(MlflowException, match="not found") as e:
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_stops_resolving_when_target_is_withdrawn(store, plugin):
    skill_version = _create_skill_version(store)
    _create_plugin_version(store, skills=[f"skills:/@acme/linting/{skill_version.version}"])
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    _delete_skill_version(store, skill_version.version)

    with pytest.raises(MlflowException, match="withdrawn") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"
    # Withdrawal is derived from the deleted member, so the stored alias is kept.
    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "production": "1.0.0"
    }


@pytest.mark.parametrize("delete_through_status_update", [False, True])
def test_soft_deleting_a_version_removes_its_aliases(store, plugin, delete_through_status_update):
    _create_plugin_version(store, "1.0.0")
    _create_plugin_version(store, "2.0.0")
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "staging", "1.0.0", organization="acme")
    store.set_agent_plugin_alias("developer-tools", "canary", "2.0.0", organization="acme")

    if delete_through_status_update:
        store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=SkillStatus.DEPRECATED
        )
        deleted = store.update_agent_plugin_version(
            "developer-tools", "1.0.0", organization="acme", status=SkillStatus.DELETED
        )
        assert deleted.status == SkillStatus.DELETED
        assert deleted.aliases == []
    else:
        _delete_plugin_version(store, "1.0.0")

    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {
        "canary": "2.0.0"
    }
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_can_be_deleted(store, plugin):
    _create_plugin_version(store)
    store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    store.delete_agent_plugin_alias("developer-tools", "production", organization="acme")

    assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.delete_agent_plugin_alias("developer-tools", "production", organization="acme")
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_alias_lookup_of_unknown_alias_fails(store, plugin):
    with pytest.raises(MlflowException, match="Alias 'production' not found") as e:
        store.get_agent_plugin_version_by_alias(
            "developer-tools", "production", organization="acme"
        )
    assert e.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_agent_plugin_aliases_are_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation is only applicable when workspaces are enabled")

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            store.create_agent_plugin("developer-tools", organization="acme")
            _create_plugin_version(store)

    with WorkspaceContext("team-a"):
        store.set_agent_plugin_alias("developer-tools", "production", "1.0.0", organization="acme")

    with WorkspaceContext("team-b"):
        assert store.get_agent_plugin("developer-tools", organization="acme").aliases == {}
        with pytest.raises(MlflowException, match="Alias 'production' not found"):
            store.get_agent_plugin_version_by_alias(
                "developer-tools", "production", organization="acme"
            )
