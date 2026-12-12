import threading
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import pytest

from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlSkillVersion,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    new_agent_plugin_upload_path,
    new_skill_upload_path,
    owned_skill_upload_path,
    to_artifact_uri,
)
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock

_EXTERNAL_TREE = "mlflow-artifacts:/external-content/@acme/toolkit/0123456789abcdef0123456789abcdef"


def _upload(store, name="reviewer", organization="acme"):
    """Create a version the way the upload flow does and return (version, owned path)."""
    path = new_skill_upload_path(name, organization)
    version = store.create_skill_version(
        name, organization=organization, source_type="mlflow", source=to_artifact_uri(path)
    )
    return version, path


def _version_rows(store, name="reviewer"):
    with store.ManagedSessionMaker() as session:
        return session.query(SqlSkillVersion).filter(SqlSkillVersion.name == name).count()


def _plugin_reference(
    store,
    *,
    status=SkillStatus.ACTIVE.value,
    source_type="oci",
    workspace="default",
    plugin_name="reviewer-plugin",
    plugin_version="1.0.0",
    skill_version=1,
):
    with store.ManagedSessionMaker(read_only=False) as session:
        if session.get(SqlAgentPlugin, (workspace, "acme", plugin_name)) is None:
            session.add(
                SqlAgentPlugin(
                    workspace=workspace,
                    organization="acme",
                    name=plugin_name,
                )
            )
        session.add(
            SqlAgentPluginVersion(
                workspace=workspace,
                organization="acme",
                name=plugin_name,
                version=plugin_version,
                plugin_json={},
                source_type=source_type,
                source=(
                    "assembled"
                    if source_type == SkillSourceType.ASSEMBLED.value
                    else "oci://ghcr.io/acme/plugin:v1"
                ),
                status=status,
            )
        )
        session.add(
            SqlAgentPluginVersionMember(
                plugin_workspace=workspace,
                plugin_organization="acme",
                plugin_name=plugin_name,
                plugin_version=plugin_version,
                member_organization="acme",
                member_name="reviewer",
                member_version=skill_version,
            )
        )


def test_delete_skill_removes_parent_versions_and_returns_owned_paths(store):
    _, first = _upload(store)
    _, second = _upload(store)
    store.create_skill_version(
        "reviewer", organization="acme", source_type="git", source="https://example.com/r.git"
    )

    owned = store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert sorted(owned) == sorted([first, second])
    assert _version_rows(store) == 0
    with pytest.raises(MlflowException, match="not found"):
        store.get_skill("reviewer", organization="acme")


def test_delete_skill_never_returns_a_referenced_tree(store):
    # Deleting the last reference to an external tree must not schedule it for cleanup.
    store.create_skill_version(
        "reviewer",
        organization="acme",
        source_type="mlflow",
        source=_EXTERNAL_TREE,
        subpath="skills/reviewer",
    )
    _, owned_path = _upload(store)

    owned = store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert owned == [owned_path]


def test_delete_skill_is_blocked_by_a_live_plugin_reference(store):
    _upload(store)
    _plugin_reference(store)

    with pytest.raises(MlflowException, match="reviewer-plugin/1.0.0") as exc:
        store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert _version_rows(store) == 1


def test_delete_skill_rolls_back_stale_cleanup_when_a_live_reference_exists(store):
    _upload(store)
    _plugin_reference(
        store,
        status=SkillStatus.DELETED.value,
        plugin_name="old-reviewer-plugin",
        plugin_version="0.9.0",
    )
    _plugin_reference(store)

    with pytest.raises(MlflowException, match="live agent plugin versions") as exc:
        store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert _version_rows(store) == 1
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMember).count() == 2


def test_packaged_plugin_member_names_cannot_receive_standalone_versions(store):
    _upload(store)
    _plugin_reference(store)

    with pytest.raises(MlflowException, match="member of the packaged agent plugin") as exc:
        store.create_skill_version(
            "reviewer", organization="acme", source_type="git", source="https://h/r.git"
        )

    assert exc.value.error_code == "RESOURCE_ALREADY_EXISTS"
    assert "@acme/reviewer-plugin" in str(exc.value)
    assert _version_rows(store) == 1


def test_packaged_plugin_member_names_cannot_create_standalone_parents(store):
    _upload(store)
    _plugin_reference(store)

    with pytest.raises(MlflowException, match="member of the packaged agent plugin"):
        store.create_skill("reviewer", organization="acme")


def test_packaged_member_check_is_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("workspace isolation only applies when workspaces are enabled")

    with WorkspaceContext("team-a"):
        _upload(store)
        _plugin_reference(store, workspace="team-a")
    with WorkspaceContext("team-b"):
        assert (
            store.create_skill_version(
                "reviewer", organization="acme", source_type="git", source="https://h/r.git"
            ).version
            == 1
        )


def test_assembled_plugin_members_stay_standalone(store):
    _upload(store)
    _plugin_reference(store, source_type=SkillSourceType.ASSEMBLED.value)

    version = store.create_skill_version(
        "reviewer", organization="acme", source_type="git", source="https://h/r.git"
    )

    assert version.version == 2


def test_mcp_only_plugin_member_names_do_not_reserve_skill_names(store):
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlAgentPlugin(workspace="default", organization="acme", name="mcp-plugin"))
        session.add(
            SqlAgentPluginVersion(
                workspace="default",
                organization="acme",
                name="mcp-plugin",
                version="1.0.0",
                plugin_json={},
                source_type="oci",
                source="oci://ghcr.io/acme/mcp-plugin:v1",
            )
        )
        session.add(
            SqlAgentPluginVersionMCPMember(
                plugin_workspace="default",
                plugin_organization="acme",
                plugin_name="mcp-plugin",
                plugin_version="1.0.0",
                member_name="reviewer",
                access_endpoint_id="missing-endpoint",
            )
        )

    assert store.create_skill("reviewer", organization="acme").name == "reviewer"


def test_bulk_packaged_member_conflict_rolls_back_without_retry(store):
    _upload(store)
    _plugin_reference(store)
    definition = {
        "source_type": "git",
        "source": "https://example.com/skills.git",
        "digest": "a" * 64,
    }

    with mock.patch.object(
        store, "_bulk_register_skills_once", wraps=store._bulk_register_skills_once
    ) as attempt:
        with pytest.raises(MlflowException, match="member of the packaged agent plugin"):
            store.bulk_register_skills(
                [{**definition, "name": "another-skill"}, {**definition, "name": "reviewer"}],
                organization="acme",
            )

    attempt.assert_called_once()
    with pytest.raises(MlflowException, match="not found"):
        store.get_skill("another-skill", organization="acme")
    assert _version_rows(store) == 1


def test_bulk_packaged_member_conflict_precedes_exact_match_reuse(store):
    definition = {
        "source_type": "git",
        "source": "https://example.com/skills.git",
        "digest": "a" * 64,
    }
    store.create_skill_version("reviewer", organization="acme", **definition)
    _plugin_reference(store)

    with mock.patch.object(
        store, "_bulk_register_skills_once", wraps=store._bulk_register_skills_once
    ) as attempt:
        with pytest.raises(MlflowException, match="member of the packaged agent plugin"):
            store.bulk_register_skills(
                [{**definition, "name": "reviewer"}],
                organization="acme",
            )

    attempt.assert_called_once()
    assert _version_rows(store) == 1


def test_delete_skill_treats_a_withdrawn_plugin_version_as_a_live_reference(store):
    _upload(store)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlSkillVersion).filter(SqlSkillVersion.name == "reviewer").update({
            "status": SkillStatus.DELETED.value
        })
    _plugin_reference(store)

    with pytest.raises(MlflowException, match="live agent plugin versions") as exc:
        store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert _version_rows(store) == 1
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMember).count() == 1


def test_delete_skill_reports_a_bounded_number_of_references(store):
    _upload(store)
    for minor in range(12):
        _plugin_reference(store, plugin_version=f"1.{minor}.0")

    with pytest.raises(MlflowException, match="and 2 more") as exc:
        store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert _version_rows(store) == 1


def test_delete_skill_racing_a_new_live_membership_is_a_conflict(store):
    # A membership that appears after the preflight is stopped by the membership foreign key.
    _upload(store)
    _plugin_reference(store)

    with mock.patch.object(store, "_preflight_skill_deletions") as precheck:
        with pytest.raises(MlflowException, match="became referenced") as exc:
            store.delete_skill_and_collect_artifacts("reviewer", organization="acme")

    precheck.assert_called_once()
    assert exc.value.error_code == "RESOURCE_CONFLICT"
    assert _version_rows(store) == 1


def test_delete_skill_purges_references_from_deleted_plugin_versions(store):
    _, owned_path = _upload(store)
    _plugin_reference(store, status=SkillStatus.DELETED.value)

    assert store.delete_skill_and_collect_artifacts("reviewer", organization="acme") == [owned_path]

    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMember).count() == 0


def test_delete_skill_returns_none_and_matches_collecting_variant(store):
    _upload(store)
    assert store.delete_skill("reviewer", organization="acme") is None
    assert _version_rows(store) == 0


def test_delete_skill_not_found(store):
    with pytest.raises(MlflowException, match="not found") as exc:
        store.delete_skill_and_collect_artifacts("reviewer", organization="acme")
    assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_delete_skill_restarts_version_allocation(store):
    for _ in range(3):
        _upload(store)
    store.delete_skill("reviewer", organization="acme")

    recreated, path = _upload(store)

    assert recreated.version == 1
    assert store.delete_skill_and_collect_artifacts("reviewer", organization="acme") == [path]


def test_delete_skill_includes_soft_deleted_versions(store):
    # A soft-deleted version keeps its row and its content until the parent is hard-deleted.
    _, path = _upload(store)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlSkillVersion).filter(SqlSkillVersion.name == "reviewer").update({
            "status": SkillStatus.DELETED.value
        })

    assert store.delete_skill_and_collect_artifacts("reviewer", organization="acme") == [path]


def test_delete_skill_holds_out_a_concurrent_version_until_it_commits(store):
    # Runs against every backend in the database matrix: the lock taken before the version
    # snapshot must be strong enough to block the foreign-key lock a concurrent version insert
    # takes on the parent, or that version would be cascaded away with its artifact path never
    # captured. The insert waits, then recreates the skill from version 1 after the delete.
    _, path = _upload(store)
    committed = threading.Event()
    outcome = {}

    def register():
        outcome["version"] = store.create_skill_version(
            "reviewer", organization="acme", source_type="git", source="https://h/r.git"
        )
        committed.set()

    thread = threading.Thread(target=register, name="concurrent-registration")

    def classify_in_the_window(**kwargs):
        thread.start()
        assert not committed.wait(timeout=2)
        return owned_skill_upload_path(**kwargs)

    with mock.patch(
        "mlflow.store.tracking.skill_registry.sqlalchemy_mixin.owned_skill_upload_path",
        side_effect=classify_in_the_window,
    ) as classify:
        owned = store.delete_skill_and_collect_artifacts("reviewer", organization="acme")
    classify.assert_called_once()
    thread.join(timeout=30)
    assert committed.is_set()
    assert owned == [path]
    assert outcome["version"].version == 1
    assert _version_rows(store) == 1


def test_delete_skill_leaves_other_identities_alone(store):
    _upload(store, name="reviewer", organization="acme")
    _, other_org_path = _upload(store, name="reviewer", organization="example")
    _, other_name_path = _upload(store, name="linter", organization="acme")

    store.delete_skill("reviewer", organization="acme")

    assert store.get_skill_version("reviewer", 1, organization="example").version == 1
    assert store.get_skill_version("linter", 1, organization="acme").version == 1
    assert store.delete_skill_and_collect_artifacts("reviewer", "example") == [other_org_path]
    assert store.delete_skill_and_collect_artifacts("linter", "acme") == [other_name_path]


def test_delete_skill_is_workspace_scoped(store, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("workspace isolation only applies when workspaces are enabled")
    with WorkspaceContext("team-a"):
        _, team_a_path = _upload(store)
    with WorkspaceContext("team-b"):
        # team-b cannot see team-a's skill, so there is nothing for it to delete.
        with pytest.raises(MlflowException, match="not found"):
            store.delete_skill("reviewer", organization="acme")
        # Deleting its own skill of the same name leaves team-a's untouched.
        _upload(store)
        store.delete_skill("reviewer", organization="acme")
    with WorkspaceContext("team-a"):
        assert store.get_skill_version("reviewer", 1, organization="acme").version == 1
        assert store.delete_skill_and_collect_artifacts("reviewer", "acme") == [team_a_path]


def _package_version(store, name, source, subpath=None):
    return store.create_agent_plugin_version(
        name,
        source=source,
        subpath=subpath,
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": "1.0.0",
        },
    )


def test_concurrent_deletes_collect_only_the_final_package_reference(store):
    workspace = store._get_active_workspace()
    path = new_agent_plugin_upload_path("tools")
    uri = to_artifact_uri(path)
    store.record_agent_plugin_upload(path)
    for name in ("tools", "importer"):
        store.create_agent_plugin(name)
        _package_version(store, name, uri)
    start = threading.Barrier(2)

    def remove(name):
        with WorkspaceContext(workspace):
            start.wait(timeout=10)
            return store.delete_agent_plugin_and_collect_artifacts(name)

    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="package-delete") as pool:
        outcomes = list(pool.map(remove, ["tools", "importer"]))
    assert sorted(outcomes) == [[], [path]]


@pytest.mark.parametrize("standalone_skill", [False, True])
def test_registration_racing_final_reference_never_attaches_to_a_retired_upload(
    store, standalone_skill
):
    workspace = store._get_active_workspace()
    if standalone_skill:
        _, path = _upload(store, "tools", organization="")
        remove_owner = store.delete_skill_and_collect_artifacts
    else:
        path = new_agent_plugin_upload_path("tools")
        store.record_agent_plugin_upload(path)
        store.create_agent_plugin("tools")
        _package_version(store, "tools", to_artifact_uri(path))
        remove_owner = store.delete_agent_plugin_and_collect_artifacts
    uri = to_artifact_uri(path)
    store.create_agent_plugin("importer")
    start = threading.Barrier(2)

    def attach():
        with WorkspaceContext(workspace):
            start.wait(timeout=10)
            return _package_version(store, "importer", uri)

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="package-register") as pool:
        registration = pool.submit(attach)
        start.wait(timeout=10)
        released = remove_owner("tools")
    if released:
        assert released == [path]
        with pytest.raises(MlflowException, match="retired") as error:
            registration.result()
        assert error.value.error_code == "RESOURCE_CONFLICT"
    else:
        assert registration.result().name == "importer"
        assert store.delete_agent_plugin_and_collect_artifacts("importer") == [path]


def test_package_ownership_and_references_are_isolated_between_workspaces(
    store, workspaces_enabled
):
    if not workspaces_enabled:
        pytest.skip("workspace isolation only applies when workspaces are enabled")
    path = new_agent_plugin_upload_path("tools", "acme")
    uri = to_artifact_uri(path)
    parent, token = uri.rsplit("/", 1)
    with WorkspaceContext("team-a"):
        store.record_agent_plugin_upload(path)
        store.create_agent_plugin("tools")
        _package_version(store, "tools", parent, subpath=token)
    with WorkspaceContext("team-b"):
        store.create_agent_plugin("tools")
        _package_version(store, "tools", uri)
    with WorkspaceContext("team-a"):
        assert store.delete_agent_plugin_and_collect_artifacts("tools") == [path]
    with WorkspaceContext("team-b"):
        assert store.delete_agent_plugin_and_collect_artifacts("tools") == []


@pytest.mark.parametrize("split_source", [False, True], ids=["full-uri", "split-workspace"])
def test_prefixed_plugin_reference_retains_upload_in_its_named_workspace(
    store, workspaces_enabled, split_source
):
    if not workspaces_enabled:
        pytest.skip("workspace prefixes only alias the upload root in a named workspace")
    with WorkspaceContext("team-a"):
        path = new_agent_plugin_upload_path("tools")
        if split_source:
            source = to_artifact_uri("workspaces")
            subpath = f"team-a/{path}"
        else:
            source = to_artifact_uri(f"workspaces/team-a/{path}")
            subpath = None
        store.record_agent_plugin_upload(path)
        for name in ("tools", "importer"):
            store.create_agent_plugin(name)
        _package_version(store, "tools", to_artifact_uri(path))
        _package_version(store, "importer", source, subpath)

        assert store.delete_agent_plugin_and_collect_artifacts("tools") == []
        assert store.delete_agent_plugin_and_collect_artifacts("importer") == [path]
        store.create_agent_plugin("importer")
        with pytest.raises(MlflowException, match="retired"):
            _package_version(store, "importer", source, subpath)
