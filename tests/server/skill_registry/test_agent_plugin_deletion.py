from unittest import mock

import pytest
from sqlalchemy.orm import Session

from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.exceptions import MlflowException
from mlflow.server import handlers
from mlflow.server.skill_registry import (
    SkillVersionRegistration,
    delete_agent_plugin,
    delete_skill,
    register_skill_version,
)
from mlflow.server.skill_registry.artifacts import store_agent_plugin_tree
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPluginAlias,
    SqlAgentPluginTag,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlAgentPluginVersionTag,
    SqlMCPAccessEndpoint,
    SqlSkill,
)

from tests.server.skill_registry.conftest import SKILL_FILES, skill_archive, stored_files

pytestmark = pytest.mark.notrackingurimock


def _version(store, name, version="1.0.0", **kwargs):
    return store.create_agent_plugin_version(
        name,
        organization="acme",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": name,
            "version": version,
        },
        **kwargs,
    )


@pytest.fixture
def package(tmp_path):
    directory = tmp_path / "package"
    skill = directory / "skills" / "lint"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text("# Lint")
    (directory / "mcp.json").write_text("{}")
    return directory


@pytest.mark.parametrize("cascade", [False, True])
def test_plugin_reference_retains_standalone_skill_upload(store, artifact_root, cascade):
    skill = register_skill_version(
        SkillVersionRegistration(name="reviewer", organization="acme"),
        content=skill_archive(),
        multipart=True,
    )
    source = skill.source.artifact_path
    tree = artifact_root / source.removeprefix("mlflow-artifacts:/")
    store.create_agent_plugin("borrower", organization="acme")
    _version(
        store, "borrower", source=source.replace("@acme", "%40acme") + "/scripts", status="draft"
    )
    store.delete_agent_plugin_version("borrower", "1.0.0", organization="acme")

    if cascade:
        store.create_agent_plugin("owner", organization="acme")
        _version(store, "owner", skills=["skills:/@acme/reviewer/1"])
        delete_agent_plugin("owner", organization="acme", cascade=True)
    else:
        delete_skill("reviewer", organization="acme")

    assert (tree / "SKILL.md").read_bytes() == SKILL_FILES["SKILL.md"]
    delete_agent_plugin("borrower", organization="acme")
    assert not tree.exists()
    store.create_agent_plugin("late", organization="acme")
    with pytest.raises(MlflowException, match="retired"):
        _version(store, "late", source=source)


def test_plugin_upload_is_cleaned_up_when_recording_ownership_fails(store, artifact_root, package):
    def fail_after_upload(path):
        assert (artifact_root / path / "mcp.json").is_file()
        raise RuntimeError("ownership write failed")

    with mock.patch.object(store, "record_agent_plugin_upload", side_effect=fail_after_upload):
        with pytest.raises(RuntimeError, match="ownership write failed"):
            store_agent_plugin_tree(package, "tools", "acme")
    assert stored_files(artifact_root) == []


@pytest.mark.parametrize("cascade", [False, True])
def test_mixed_plugin_deletion_preserves_endpoints_and_reclaims_last_reference(
    store, artifact_root, package, cascade
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    tree = artifact_root / uri.removeprefix("mlflow-artifacts:/")
    skill = store.create_skill_version(
        "lint", organization="acme", source_type="mlflow", source=uri, subpath="skills/lint"
    )
    store.create_agent_plugin("tools", organization="acme")
    plugin = _version(
        store,
        "tools",
        source=uri,
        skills=["skills:/@acme/lint/1"],
        mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
    )
    endpoint = plugin.mcp_servers["search"]
    store.create_agent_plugin("other", organization="acme")
    _version(store, "other", mcp_servers={"search": MCPAccessEndpoint(id=endpoint.id)})

    delete_agent_plugin("tools", organization="acme", cascade=cascade)

    with store.ManagedSessionMaker() as session:
        assert session.get(SqlMCPAccessEndpoint, endpoint.id).url == "https://example.com/mcp"
        assert session.query(SqlAgentPluginVersionMCPMember).one().plugin_name == "other"
        assert session.query(SqlAgentPluginVersionMember).count() == 0
    if cascade:
        with pytest.raises(MlflowException, match="not found"):
            store.get_skill("lint", organization="acme")
    else:
        assert store.get_skill_version("lint", 1, organization="acme").source == skill.source
        assert (tree / "skills/lint/SKILL.md").read_text() == "# Lint"
        assert (tree / "mcp.json").is_file()
        delete_skill("lint", organization="acme")
    assert not tree.exists()


@pytest.mark.parametrize("cascade", [False, True])
def test_mcp_only_package_can_be_deleted_after_endpoint_disappears(
    store, artifact_root, package, cascade
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    store.create_agent_plugin("tools", organization="acme")
    plugin = _version(
        store,
        "tools",
        source=uri,
        mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
    )
    with store.ManagedSessionMaker(read_only=False) as session:
        session.delete(session.get(SqlMCPAccessEndpoint, plugin.mcp_servers["search"].id))

    delete_agent_plugin("tools", organization="acme", cascade=cascade)

    assert not (artifact_root / uri.removeprefix("mlflow-artifacts:/")).exists()
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMCPMember).count() == 0


@pytest.mark.parametrize(
    ("split_source", "directory"),
    [(False, None), (True, None), (False, "plugins/c#-tools")],
    ids=["full-uri", "parent-and-token", "literal-hash-in-directory"],
)
def test_zero_member_reimport_retains_package_until_soft_deleted_reference_is_removed(
    store, artifact_root, package, split_source, directory
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    path = uri.removeprefix("mlflow-artifacts:/")
    tree = artifact_root / path
    source, subpath = uri.rsplit("/", 1) if split_source else (uri, directory)
    for name in ("tools", "importer"):
        store.create_agent_plugin(name, organization="acme")
    _version(store, "tools", source=uri)
    _version(store, "importer", source=source, subpath=subpath, status="draft")
    store.delete_agent_plugin_version("importer", "1.0.0", organization="acme")

    delete_agent_plugin("tools", organization="acme")
    assert (tree / "mcp.json").is_file()

    newer = store_agent_plugin_tree(package, "tools", "acme")
    store.create_agent_plugin("tools", organization="acme")
    _version(store, "tools", source=newer)
    repo = handlers._get_artifact_repo_mlflow_artifacts()
    with mock.patch.object(repo, "delete_artifacts", wraps=repo.delete_artifacts) as cleanup:
        delete_agent_plugin("importer", organization="acme")
    cleanup.assert_called_once_with(path)
    assert not tree.exists()
    assert (artifact_root / newer.removeprefix("mlflow-artifacts:/") / "mcp.json").is_file()
    with pytest.raises(MlflowException, match="retired"):
        _version(store, "tools", "2.0.0", source=source, subpath=subpath)
    with pytest.raises(MlflowException, match="retired"):
        store.create_skill_version(
            "lint",
            organization="acme",
            source_type="mlflow",
            source=source,
            subpath=f"{subpath}/skills/lint" if split_source else "skills/lint",
        )


def test_nested_reimport_with_encoded_uri_retains_upload(store, artifact_root, package):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    for name in ("tools", "importer"):
        store.create_agent_plugin(name, organization="acme")
    _version(store, "tools", source=uri)
    _version(store, "importer", source=uri.replace("@acme", "%40acme") + "/skills/lint")
    path = uri.removeprefix("mlflow-artifacts:/")
    delete_agent_plugin("tools", organization="acme")
    assert (artifact_root / path / "skills/lint/SKILL.md").is_file()
    delete_agent_plugin("importer", organization="acme")
    assert not (artifact_root / path).exists()


@pytest.mark.parametrize(
    "suffix", ["", "#bookmark", "?revision=1"], ids=["plain", "fragment", "query"]
)
def test_soft_deleted_skill_retains_package_after_plugin_and_metadata_are_gone(
    store, artifact_root, package, suffix
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    parent, token = uri.rsplit("/", 1)
    store.create_skill_version(
        "lint",
        source_type="mlflow",
        source=parent + suffix,
        subpath=f"{token}/skills/lint",
        status="draft",
    )
    store.delete_skill_version("lint", 1)
    store.create_agent_plugin("tools", organization="acme")
    _version(store, "tools", source=uri)
    identity = {"workspace": store._get_active_workspace(), "organization": "acme", "name": "tools"}
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add_all([
            SqlAgentPluginAlias(**identity, alias="prod", version="1.0.0"),
            SqlAgentPluginTag(**identity, key="team", value="agent-dev"),
            SqlAgentPluginVersionTag(**identity, version="1.0.0", key="team", value="agent-dev"),
        ])
    delete_agent_plugin("tools", organization="acme")
    with store.ManagedSessionMaker() as session:
        for model in (SqlAgentPluginAlias, SqlAgentPluginTag, SqlAgentPluginVersionTag):
            assert session.query(model).count() == 0
    tree = artifact_root / uri.removeprefix("mlflow-artifacts:/")
    assert (tree / "mcp.json").is_file()
    delete_skill("lint")
    assert not tree.exists()
    with pytest.raises(MlflowException, match="retired"):
        store.create_skill_version("lint", source_type="mlflow", source=uri + suffix)


def test_failed_cascade_restores_flushed_plugin_and_preserves_content(
    store, artifact_root, package
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    store.create_skill_version("lint", source_type="mlflow", source=uri, subpath="skills/lint")
    store.create_agent_plugin("tools", organization="acme")
    _version(store, "tools", source=uri, skills=["skills:/lint/1"])
    original_flush = Session.flush

    def fail_skill_flush(session, *args, **kwargs):
        if any(isinstance(row, SqlSkill) for row in session.deleted):
            raise RuntimeError("cannot flush Skill delete")
        return original_flush(session, *args, **kwargs)

    with mock.patch.object(Session, "flush", autospec=True, side_effect=fail_skill_flush):
        with pytest.raises(MlflowException, match="cannot flush Skill delete"):
            delete_agent_plugin("tools", organization="acme", cascade=True)
    assert store.get_agent_plugin_version("tools", "1.0.0", organization="acme").skills == [
        "skills:/lint/1"
    ]
    assert store.get_skill_version("lint", 1).source.artifact_path == uri
    assert (artifact_root / uri.removeprefix("mlflow-artifacts:/") / "mcp.json").is_file()


def test_cross_plugin_cascade_preflights_all_skills_and_reports_live_blockers(store):
    for name in ("first", "shared"):
        for _ in range(2):
            store.create_skill_version(
                name, organization="acme", source_type="git", source="https://example.com/s.git"
            )
    for name in ("tools", "other", "old"):
        store.create_agent_plugin(name, organization="acme")
    skills = ["skills:/@acme/first/1", "skills:/@acme/shared/1"]
    _version(store, "tools", skills=skills)
    _version(store, "other", skills=skills[1:])
    _version(store, "old", skills=skills[1:], status="draft")
    store.delete_agent_plugin_version("old", "1.0.0", organization="acme")

    for name, blocker in [("tools", "other"), ("other", "tools")]:
        with pytest.raises(MlflowException, match=f"@acme/{blocker}/1.0.0") as error:
            delete_agent_plugin(name, organization="acme", cascade=True)
        assert error.value.error_code == "RESOURCE_CONFLICT"
    assert store.get_agent_plugin_version("tools", "1.0.0", organization="acme").skills == skills
    assert store.get_skill_version("first", 2, organization="acme").version == 2
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMember).count() == 4

    delete_agent_plugin("tools", organization="acme")
    delete_agent_plugin("other", organization="acme", cascade=True)
    with pytest.raises(MlflowException, match="not found"):
        store.get_skill_version("shared", 2, organization="acme")
    assert store.get_skill_version("first", 2, organization="acme").version == 2
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersionMember).count() == 0


def test_remote_and_externally_owned_plugin_sources_are_never_collected(store, artifact_root):
    path = "agent-plugins/@acme/tools/" + "a" * 32
    tree = artifact_root / path
    tree.mkdir(parents=True)
    (tree / "manifest.json").write_text("{}")
    store.create_agent_plugin("tools", organization="acme")
    for index, source in enumerate(
        [
            f"mlflow-artifacts:/{path}",
            "https://example.com/p.git",
            "oci://example.com/plugin:latest",
            "https://example.com/p.zip",
        ],
        start=1,
    ):
        _version(store, "tools", f"{index}.0.0", source=source)

    assert (
        store.delete_agent_plugin_and_collect_artifacts("tools", organization="acme", cascade=True)
        == []
    )
    assert (tree / "manifest.json").read_text() == "{}"


def test_plugin_cleanup_failure_leaves_registry_delete_committed(
    store, artifact_root, package, caplog
):
    uri = store_agent_plugin_tree(package, "tools", "acme")
    path = uri.removeprefix("mlflow-artifacts:/")
    store.create_agent_plugin("tools", organization="acme")
    _version(store, "tools", source=uri)

    def fail_after_commit(artifact_path):
        with pytest.raises(MlflowException, match="not found"):
            store.get_agent_plugin("tools", organization="acme")
        raise OSError("storage offline")

    repo = handlers._get_artifact_repo_mlflow_artifacts()
    with mock.patch.object(repo, "delete_artifacts", side_effect=fail_after_commit) as cleanup:
        delete_agent_plugin("tools", organization="acme")
    cleanup.assert_called_once_with(path)
    assert path in caplog.text
    assert "storage offline" in caplog.text
    assert (artifact_root / path / "mcp.json").is_file()
