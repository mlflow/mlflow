from concurrent.futures import ThreadPoolExecutor
from threading import Event, local
from types import SimpleNamespace

import pytest
import sqlalchemy

from mlflow.entities.mcp_access_endpoint import MCPAccessEndpoint
from mlflow.entities.skill import SkillStatus
from mlflow.entities.skill_source import SkillSourceType
from mlflow.exceptions import MlflowException
from mlflow.store.db.db_types import POSTGRES
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginAlias,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlAgentPluginVersionTag,
    SqlMCPAccessEndpoint,
    SqlMCPServer,
    SqlSkill,
    SqlSkillVersion,
)
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock


def _seed_plugin_version(
    store,
    *,
    version="1.0.0",
    status=SkillStatus.ACTIVE.value,
    status_reason=None,
    created_at=None,
):
    workspace = store._get_active_workspace()
    with store.ManagedSessionMaker(read_only=False) as session:
        plugin = (
            session
            .query(SqlAgentPlugin)
            .filter(
                SqlAgentPlugin.workspace == workspace,
                SqlAgentPlugin.organization == "acme",
                SqlAgentPlugin.name == "developer-tools",
            )
            .one_or_none()
        )
        if plugin is None:
            plugin = SqlAgentPlugin(
                workspace=workspace,
                organization="acme",
                name="developer-tools",
                description="Developer tools",
                created_by="alice",
                last_updated_by="alice",
            )
            session.add(plugin)
        version = SqlAgentPluginVersion(
            workspace=workspace,
            organization="acme",
            name="developer-tools",
            version=version,
            plugin_json={"name": "developer-tools", "version": version},
            status=status,
            status_reason=status_reason,
            created_by="alice",
            last_updated_by="alice",
            created_at=created_at,
            plugin=plugin,
        )
        session.add(version)


def _seed_skill_member(store, *, status):
    workspace = store._get_active_workspace()
    with store.ManagedSessionMaker(read_only=False) as session:
        skill = SqlSkill(
            workspace=workspace,
            organization="acme",
            name="linting",
            created_by="alice",
            last_updated_by="alice",
        )
        session.add(skill)
        session.flush()
        skill_version = SqlSkillVersion(
            workspace=workspace,
            organization="acme",
            name="linting",
            version=1,
            status=status.value,
            created_by="alice",
            last_updated_by="alice",
            skill=skill,
        )
        session.add(skill_version)
        session.flush()
        session.add(
            SqlAgentPluginVersionMember(
                plugin_workspace=workspace,
                plugin_organization="acme",
                plugin_name="developer-tools",
                plugin_version="1.0.0",
                member_name="linting",
                member_organization="acme",
                member_version=1,
            )
        )


def _seed_skill_version(store, *, organization="acme", name="linting", version=1):
    workspace = store._get_active_workspace()
    with store.ManagedSessionMaker(read_only=False) as session:
        skill = SqlSkill(
            workspace=workspace,
            organization=organization,
            name=name,
            created_by="alice",
            last_updated_by="alice",
        )
        session.add(skill)
        session.flush()
        session.add(
            SqlSkillVersion(
                workspace=workspace,
                organization=organization,
                name=name,
                version=version,
                status=SkillStatus.ACTIVE.value,
                created_by="alice",
                last_updated_by="alice",
                skill=skill,
            )
        )


def _create_plugin_version(store, version="1.0.0", **kwargs):
    return store.create_agent_plugin_version(
        "developer-tools",
        organization="acme",
        version=version,
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "developer-tools",
            "version": version,
        },
        **kwargs,
    )


def test_create_agent_plugin_persists_parent_metadata(store):
    plugin = store.create_agent_plugin(
        "developer-tools",
        organization="acme",
        description="Developer tools",
        created_by="alice",
    )

    assert plugin.name == "developer-tools"
    assert plugin.organization == "acme"
    assert plugin.description == "Developer tools"
    assert plugin.status is None
    assert plugin.latest_version is None
    assert plugin.source_type is None
    assert plugin.asset_counts == {"skills": 0, "mcp_servers": 0}
    assert plugin.created_by == "alice"
    assert plugin.last_updated_by == "alice"
    assert plugin.creation_timestamp is not None

    assert store.get_agent_plugin("developer-tools", organization="acme") == plugin


def test_create_agent_plugin_version_persists_canonical_skill_members(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    _seed_skill_version(store)

    version = store.create_agent_plugin_version(
        "developer-tools",
        organization="acme",
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "developer-tools",
            "version": "1.0.0",
        },
        skills=["skills:/@acme/linting/1"],
        created_by="alice",
    )

    assert version.version == "1.0.0"
    assert version.source_type.value == "assembled"
    assert version.skills == ["skills:/@acme/linting/1"]
    assert version.created_by == "alice"


def test_create_agent_plugin_version_rejects_missing_skill_parent(store):
    store.create_agent_plugin("developer-tools", organization="acme")

    with pytest.raises(MlflowException, match="Skill member 'missing' was not found"):
        store.create_agent_plugin_version(
            "developer-tools",
            organization="acme",
            version="1.0.0",
            plugin_json={
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "developer-tools",
                "version": "1.0.0",
            },
            skills=["skills:/missing/1"],
        )

    with store.ManagedSessionMaker() as session:
        assert (
            session
            .query(SqlAgentPluginVersion)
            .filter(
                SqlAgentPluginVersion.organization == "acme",
                SqlAgentPluginVersion.name == "developer-tools",
            )
            .count()
            == 0
        )


def test_register_agent_plugin_failure_does_not_leave_orphan_parent(store):
    with pytest.raises(MlflowException, match="Skill member 'missing' was not found"):
        store.register_agent_plugin(
            "developer-tools",
            organization="acme",
            version="1.0.0",
            plugin_json={
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "developer-tools",
                "version": "1.0.0",
            },
            skills=["skills:/missing/1"],
            mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
        )

    with pytest.raises(MlflowException, match="not found"):
        store.get_agent_plugin("developer-tools", organization="acme")
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersion).count() == 0
        assert session.query(SqlMCPAccessEndpoint).count() == 0


def test_register_agent_plugin_rolls_back_after_dependency_conflict(store, monkeypatch):
    monkeypatch.setattr(
        "mlflow.store.tracking.skill_registry.sqlalchemy_mixin.prepare_agent_plugin_version",
        lambda *args, **kwargs: SimpleNamespace(
            version="1.0.0",
            plugin_json={"name": "developer-tools", "version": "1.0.0"},
            source=None,
            skills=(),
            mcp_servers={
                "search": MCPAccessEndpoint(
                    server_name="missing",
                    url="https://example.com/mcp",
                )
            },
        ),
    )

    with pytest.raises(MlflowException, match="dependency changed during registration") as exc:
        store.register_agent_plugin(
            "developer-tools",
            organization="acme",
            version="1.0.0",
            plugin_json={"name": "developer-tools", "version": "1.0.0"},
        )

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPlugin).count() == 0
        assert session.query(SqlAgentPluginVersion).count() == 0
        assert session.query(SqlMCPAccessEndpoint).count() == 0


def test_create_agent_plugin_version_rejects_skill_created_after_missing_parent(store):
    if store._get_dialect() != POSTGRES:
        pytest.skip("PostgreSQL READ COMMITTED concurrency coverage")

    store.create_agent_plugin("developer-tools", organization="acme")
    parent_read = Event()
    release = Event()
    thread_state = local()

    def pause_after_parent_read(conn, cursor, statement, parameters, context, executemany):
        if (
            getattr(thread_state, "plugin_import", False)
            and statement.lstrip().upper().startswith("SELECT")
            and "FROM SKILLS" in statement.upper()
        ):
            parent_read.set()
            assert release.wait(timeout=30)

    sqlalchemy.event.listen(store.engine, "after_cursor_execute", pause_after_parent_read)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="plugin-import") as executor:

            def register():
                thread_state.plugin_import = True
                with WorkspaceContext("default"):
                    try:
                        store.create_agent_plugin_version(
                            "developer-tools",
                            organization="acme",
                            version="1.0.0",
                            plugin_json={
                                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                                "name": "developer-tools",
                                "version": "1.0.0",
                            },
                            skills=["skills:/@acme/late-skill/1"],
                        )
                    except MlflowException as exc:
                        return exc
                return None

            future = executor.submit(register)
            try:
                assert parent_read.wait(timeout=30)
                _seed_skill_version(store, name="late-skill")
            finally:
                release.set()
            error = future.result(timeout=30)
    finally:
        release.set()
        sqlalchemy.event.remove(store.engine, "after_cursor_execute", pause_after_parent_read)

    assert isinstance(error, MlflowException)
    assert error.error_code == "RESOURCE_DOES_NOT_EXIST"
    with store.ManagedSessionMaker() as session:
        assert (
            session
            .query(SqlAgentPluginVersion)
            .filter(
                SqlAgentPluginVersion.organization == "acme",
                SqlAgentPluginVersion.name == "developer-tools",
            )
            .count()
            == 0
        )


def test_get_agent_plugin_version_preserves_relationships_during_skill_withdrawal(store):
    if store._get_dialect() != POSTGRES:
        pytest.skip("PostgreSQL READ COMMITTED concurrency coverage")

    _seed_plugin_version(store)
    _seed_skill_member(store, status=SkillStatus.ACTIVE)
    workspace = store._get_active_workspace()
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlAgentPluginAlias(
                workspace=workspace,
                organization="acme",
                name="developer-tools",
                alias="latest",
                version="1.0.0",
            )
        )
        session.add(
            SqlAgentPluginVersionTag(
                workspace=workspace,
                organization="acme",
                name="developer-tools",
                version="1.0.0",
                key="channel",
                value="stable",
            )
        )

    version_read = Event()
    release = Event()
    thread_state = local()

    def pause_after_version_read(conn, cursor, statement, parameters, context, executemany):
        if (
            getattr(thread_state, "plugin_read", False)
            and not getattr(thread_state, "paused", False)
            and statement.lstrip().upper().startswith("SELECT")
            and "FROM AGENT_PLUGIN_VERSIONS" in statement.upper()
        ):
            thread_state.paused = True
            version_read.set()
            assert release.wait(timeout=30)

    sqlalchemy.event.listen(store.engine, "after_cursor_execute", pause_after_version_read)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="plugin-read") as executor:

            def read_version():
                thread_state.plugin_read = True
                with WorkspaceContext("default"):
                    return store.get_agent_plugin_version(
                        "developer-tools", "1.0.0", organization="acme"
                    )

            future = executor.submit(read_version)
            try:
                assert version_read.wait(timeout=30)
                with store.ManagedSessionMaker(read_only=False) as session:
                    (
                        session
                        .query(SqlSkillVersion)
                        .filter(
                            SqlSkillVersion.workspace == workspace,
                            SqlSkillVersion.organization == "acme",
                            SqlSkillVersion.name == "linting",
                            SqlSkillVersion.version == 1,
                        )
                        .update({SqlSkillVersion.status: SkillStatus.DELETED.value})
                    )
            finally:
                release.set()
            version = future.result(timeout=30)
    finally:
        release.set()
        sqlalchemy.event.remove(store.engine, "after_cursor_execute", pause_after_version_read)

    assert version.aliases == ["latest"]
    assert version.tags == {"channel": "stable"}
    assert version.skills == ["skills:/@acme/linting/1"]


def test_create_agent_plugin_version_reports_dependency_conflict(store, monkeypatch):
    store.create_agent_plugin("developer-tools", organization="acme")

    monkeypatch.setattr(
        "mlflow.store.tracking.skill_registry.sqlalchemy_mixin.prepare_agent_plugin_version",
        lambda *args, **kwargs: SimpleNamespace(
            version="1.0.0",
            plugin_json={"name": "developer-tools", "version": "1.0.0"},
            source=None,
            skills=(),
            mcp_servers={
                "search": MCPAccessEndpoint(
                    server_name="missing",
                    url="https://example.com/mcp",
                )
            },
        ),
    )

    with pytest.raises(MlflowException, match="dependency changed during registration") as exc:
        store.create_agent_plugin_version(
            "developer-tools",
            organization="acme",
            version="1.0.0",
            plugin_json={"name": "developer-tools", "version": "1.0.0"},
            skills=[],
        )

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersion).count() == 0


def test_create_agent_plugin_version_persists_inline_mcp_endpoint(store):
    store.create_agent_plugin("developer-tools", organization="acme")

    version = store.create_agent_plugin_version(
        "developer-tools",
        organization="acme",
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "developer-tools",
            "version": "1.0.0",
        },
        mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
    )

    endpoint = version.mcp_servers["search"]
    assert endpoint.id is not None

    with store.ManagedSessionMaker() as session:
        member = (
            session
            .query(SqlAgentPluginVersionMCPMember)
            .filter(
                SqlAgentPluginVersionMCPMember.plugin_organization == "acme",
                SqlAgentPluginVersionMCPMember.plugin_name == "developer-tools",
                SqlAgentPluginVersionMCPMember.plugin_version == "1.0.0",
                SqlAgentPluginVersionMCPMember.member_name == "search",
            )
            .one()
        )
        persisted_endpoint = session.get(SqlMCPAccessEndpoint, endpoint.id)
        assert member.access_endpoint_id == endpoint.id
        assert persisted_endpoint.url == "https://example.com/mcp"


def test_create_agent_plugin_version_reuses_existing_mcp_endpoint(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlMCPAccessEndpoint(
                id="existing-endpoint",
                workspace="default",
                url="https://stored.example/mcp",
                transport_type="streamable-http",
            )
        )

    version = store.create_agent_plugin_version(
        "developer-tools",
        organization="acme",
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "developer-tools",
            "version": "1.0.0",
        },
        mcp_servers={"search": MCPAccessEndpoint(id="existing-endpoint")},
    )

    assert version.mcp_servers["search"].id == "existing-endpoint"
    with store.ManagedSessionMaker() as session:
        endpoint = session.get(SqlMCPAccessEndpoint, "existing-endpoint")
        assert endpoint.url == "https://stored.example/mcp"


def test_create_agent_plugin_version_rolls_back_inline_endpoint_on_duplicate(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    store.create_agent_plugin_version(
        "developer-tools",
        organization="acme",
        version="1.0.0",
        plugin_json={
            "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
            "name": "developer-tools",
            "version": "1.0.0",
        },
    )

    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_agent_plugin_version(
            "developer-tools",
            organization="acme",
            version="1.0.0",
            plugin_json={
                "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
                "name": "developer-tools",
                "version": "1.0.0",
            },
            mcp_servers={
                "search": MCPAccessEndpoint(url="https://orphan.example/mcp"),
            },
        )

    assert exc.value.error_code == "RESOURCE_ALREADY_EXISTS"
    with store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersion).count() == 1
        assert session.query(SqlAgentPluginVersionMCPMember).count() == 0
        assert session.query(SqlMCPAccessEndpoint).count() == 0


def test_create_agent_plugin_duplicate_is_scoped_by_organization(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    example = store.create_agent_plugin("developer-tools", organization="example")

    assert example.organization == "example"
    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_agent_plugin("developer-tools", organization="acme")

    assert exc.value.error_code == "RESOURCE_ALREADY_EXISTS"


def test_update_agent_plugin_preserves_omitted_fields_and_allows_clearing(store):
    created = store.create_agent_plugin(
        "developer-tools",
        description="Developer tools",
        icons=[{"src": "https://example.com/icon.svg"}],
        created_by="alice",
    )

    updated = store.update_agent_plugin("developer-tools", last_updated_by="bob")

    assert updated.description == created.description
    assert updated.icons == created.icons
    assert updated.last_updated_by == "bob"
    assert updated.last_updated_timestamp >= created.last_updated_timestamp

    cleared = store.update_agent_plugin(
        "developer-tools", description=None, icons=None, last_updated_by="carol"
    )

    assert cleared.description is None
    assert cleared.icons is None
    assert cleared.last_updated_by == "carol"


@pytest.mark.parametrize("status", [SkillStatus.DRAFT, SkillStatus.DEPRECATED])
def test_update_agent_plugin_version_can_update_status_reason_without_transition(store, status):
    _seed_plugin_version(store, status=status.value, status_reason="initial")

    unchanged = store.update_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert unchanged.status is status
    assert unchanged.status_reason == "initial"

    updated = store.update_agent_plugin_version(
        "developer-tools", "1.0.0", organization="acme", status_reason="revised"
    )
    assert updated.status is status
    assert updated.status_reason == "revised"

    cleared = store.update_agent_plugin_version(
        "developer-tools", "1.0.0", organization="acme", status_reason=None
    )
    assert cleared.status is status
    assert cleared.status_reason is None


def test_update_agent_plugin_version_status_change_replaces_reason_and_active_clears_it(store):
    _seed_plugin_version(store, status=SkillStatus.DRAFT.value, status_reason="initial")

    active = store.update_agent_plugin_version(
        "developer-tools",
        "1.0.0",
        organization="acme",
        status=SkillStatus.ACTIVE,
        status_reason="ignored while active",
    )
    assert active.status is SkillStatus.ACTIVE
    assert active.status_reason is None

    deprecated = store.update_agent_plugin_version(
        "developer-tools",
        "1.0.0",
        organization="acme",
        status=SkillStatus.DEPRECATED,
        status_reason="Use the replacement",
    )
    assert deprecated.status is SkillStatus.DEPRECATED
    assert deprecated.status_reason == "Use the replacement"

    active = store.update_agent_plugin_version(
        "developer-tools", "1.0.0", organization="acme", status=SkillStatus.ACTIVE
    )
    assert active.status is SkillStatus.ACTIVE
    assert active.status_reason is None


def test_update_agent_plugin_version_rejects_reason_on_active_version(store):
    _seed_plugin_version(store, status=SkillStatus.ACTIVE.value)

    with pytest.raises(MlflowException, match="cannot have a status_reason"):
        store.update_agent_plugin_version(
            "developer-tools",
            "1.0.0",
            organization="acme",
            status_reason="Unexpected reason",
        )


def test_delete_agent_plugin_version_is_terminal_and_preserves_reason(store):
    _seed_plugin_version(store, status=SkillStatus.DEPRECATED.value)

    store.delete_agent_plugin_version(
        "developer-tools",
        "1.0.0",
        organization="acme",
        status_reason="Revoked",
        last_updated_by="alice",
    )

    with pytest.raises(MlflowException, match="not found"):
        store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")

    with pytest.raises(MlflowException, match="not found"):
        store.delete_agent_plugin_version("developer-tools", "1.0.0", organization="acme")

    with store.ManagedSessionMaker() as session:
        row = session.get(
            SqlAgentPluginVersion,
            (store._get_active_workspace(), "acme", "developer-tools", "1.0.0"),
        )
        assert row.status == SkillStatus.DELETED.value
        assert row.status_reason == "Revoked"
        assert row.last_updated_by == "alice"


def test_agent_plugin_version_lifecycle_enforces_valid_transitions(store):
    _seed_plugin_version(store, status=SkillStatus.ACTIVE.value)

    with pytest.raises(MlflowException, match="Invalid status transition") as exc:
        store.delete_agent_plugin_version("developer-tools", "1.0.0", organization="acme")

    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_update_agent_plugin_version_reports_stale_status_conflict(store, monkeypatch):
    _seed_plugin_version(store, status=SkillStatus.DRAFT.value)
    lookup = store._get_agent_plugin_version_or_raise

    def load_stale_version(*args, **kwargs):
        with store.ManagedSessionMaker() as session:
            version = lookup(
                session,
                "developer-tools",
                "1.0.0",
                "acme",
                include_withdrawn=True,
            )
            stale_status = version.status
            stale_last_updated_at = version.last_updated_at
        with store.ManagedSessionMaker(read_only=False) as session:
            (
                session
                .query(SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.organization == "acme",
                    SqlAgentPluginVersion.name == "developer-tools",
                    SqlAgentPluginVersion.version == "1.0.0",
                )
                .update({
                    SqlAgentPluginVersion.status: SkillStatus.DEPRECATED.value,
                    SqlAgentPluginVersion.last_updated_at: (
                        SqlAgentPluginVersion.last_updated_at + 1
                    ),
                })
            )
        return SimpleNamespace(status=stale_status, last_updated_at=stale_last_updated_at)

    monkeypatch.setattr(store, "_get_agent_plugin_version_or_raise", load_stale_version)

    with pytest.raises(MlflowException, match="changed while being updated") as exc:
        store.update_agent_plugin_version(
            "developer-tools",
            "1.0.0",
            organization="acme",
            status=SkillStatus.ACTIVE,
        )

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    monkeypatch.undo()
    assert (
        store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme").status
        is SkillStatus.DEPRECATED
    )


def test_update_agent_plugin_version_reports_stale_reason_conflict(store, monkeypatch):
    _seed_plugin_version(store, status=SkillStatus.DRAFT.value, status_reason="initial")
    lookup = store._get_agent_plugin_version_or_raise

    def load_stale_version(*args, **kwargs):
        with store.ManagedSessionMaker() as session:
            version = lookup(
                session,
                "developer-tools",
                "1.0.0",
                "acme",
                include_withdrawn=True,
            )
            stale_status = version.status
            stale_last_updated_at = version.last_updated_at
        with store.ManagedSessionMaker(read_only=False) as session:
            (
                session
                .query(SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.organization == "acme",
                    SqlAgentPluginVersion.name == "developer-tools",
                    SqlAgentPluginVersion.version == "1.0.0",
                )
                .update({
                    SqlAgentPluginVersion.status_reason: "concurrent edit",
                    SqlAgentPluginVersion.last_updated_at: (
                        SqlAgentPluginVersion.last_updated_at + 1
                    ),
                })
            )
        return SimpleNamespace(
            status=stale_status,
            last_updated_at=stale_last_updated_at,
        )

    monkeypatch.setattr(store, "_get_agent_plugin_version_or_raise", load_stale_version)

    with pytest.raises(MlflowException, match="changed while being updated") as exc:
        store.update_agent_plugin_version(
            "developer-tools",
            "1.0.0",
            organization="acme",
            status=SkillStatus.ACTIVE,
        )

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    monkeypatch.undo()
    current = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert current.status is SkillStatus.DRAFT
    assert current.status_reason == "concurrent edit"


def test_delete_agent_plugin_version_reports_stale_status_conflict(store, monkeypatch):
    _seed_plugin_version(store, status=SkillStatus.DRAFT.value)
    lookup = store._get_agent_plugin_version_or_raise

    def load_stale_version(*args, **kwargs):
        with store.ManagedSessionMaker() as session:
            version = lookup(
                session,
                "developer-tools",
                "1.0.0",
                "acme",
                include_deleted=True,
                include_withdrawn=True,
            )
            stale_status = version.status
            stale_last_updated_at = version.last_updated_at
        with store.ManagedSessionMaker(read_only=False) as session:
            (
                session
                .query(SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.organization == "acme",
                    SqlAgentPluginVersion.name == "developer-tools",
                    SqlAgentPluginVersion.version == "1.0.0",
                )
                .update({
                    SqlAgentPluginVersion.status: SkillStatus.DEPRECATED.value,
                    SqlAgentPluginVersion.last_updated_at: (
                        SqlAgentPluginVersion.last_updated_at + 1
                    ),
                })
            )
        return SimpleNamespace(status=stale_status, last_updated_at=stale_last_updated_at)

    monkeypatch.setattr(store, "_get_agent_plugin_version_or_raise", load_stale_version)

    with pytest.raises(MlflowException, match="changed while being deleted") as exc:
        store.delete_agent_plugin_version("developer-tools", "1.0.0", organization="acme")

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    monkeypatch.undo()
    assert (
        store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme").status
        is SkillStatus.DEPRECATED
    )


def test_delete_agent_plugin_version_reports_stale_reason_conflict(store, monkeypatch):
    _seed_plugin_version(store, status=SkillStatus.DEPRECATED.value, status_reason="initial")
    lookup = store._get_agent_plugin_version_or_raise

    def load_stale_version(*args, **kwargs):
        with store.ManagedSessionMaker() as session:
            version = lookup(
                session,
                "developer-tools",
                "1.0.0",
                "acme",
                include_deleted=True,
                include_withdrawn=True,
            )
            stale_status = version.status
            stale_last_updated_at = version.last_updated_at
        with store.ManagedSessionMaker(read_only=False) as session:
            (
                session
                .query(SqlAgentPluginVersion)
                .filter(
                    SqlAgentPluginVersion.organization == "acme",
                    SqlAgentPluginVersion.name == "developer-tools",
                    SqlAgentPluginVersion.version == "1.0.0",
                )
                .update({
                    SqlAgentPluginVersion.status_reason: "concurrent edit",
                    SqlAgentPluginVersion.last_updated_at: (
                        SqlAgentPluginVersion.last_updated_at + 1
                    ),
                })
            )
        return SimpleNamespace(
            status=stale_status,
            last_updated_at=stale_last_updated_at,
        )

    monkeypatch.setattr(store, "_get_agent_plugin_version_or_raise", load_stale_version)

    with pytest.raises(MlflowException, match="changed while being deleted") as exc:
        store.delete_agent_plugin_version(
            "developer-tools",
            "1.0.0",
            organization="acme",
            status_reason="delete",
        )

    assert exc.value.error_code == "RESOURCE_CONFLICT"
    monkeypatch.undo()
    current = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    assert current.status is SkillStatus.DEPRECATED
    assert current.status_reason == "concurrent edit"


def test_get_agent_plugin_returns_resolved_parent_metadata(store):
    _seed_plugin_version(store)

    plugin = store.get_agent_plugin("developer-tools", organization="acme")

    assert plugin.name == "developer-tools"
    assert plugin.organization == "acme"
    assert plugin.description == "Developer tools"
    assert plugin.latest_version == "1.0.0"
    assert plugin.status is SkillStatus.ACTIVE


def test_agent_plugin_reads_summarize_the_latest_version(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    _seed_skill_version(store, name="linting")
    _seed_skill_version(store, name="formatting")
    _create_plugin_version(store, "1.0.0", source="https://github.com/acme/developer-tools.git")
    _create_plugin_version(
        store,
        "2.0.0",
        skills=["skills:/@acme/linting/1", "skills:/@acme/formatting/1"],
        mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
    )

    plugin = store.get_agent_plugin("developer-tools", organization="acme")
    updated = store.update_agent_plugin(
        "developer-tools", organization="acme", last_updated_by="bob"
    )

    assert plugin.latest_version == "2.0.0"
    assert plugin.source_type is SkillSourceType.ASSEMBLED
    assert plugin.asset_counts == {"skills": 2, "mcp_servers": 1}
    assert updated.source_type is SkillSourceType.ASSEMBLED
    assert updated.asset_counts == {"skills": 2, "mcp_servers": 1}


def test_agent_plugin_summary_counts_zero_for_a_version_without_members(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    _create_plugin_version(store)

    plugin = store.get_agent_plugin("developer-tools", organization="acme")

    assert plugin.latest_version == "1.0.0"
    assert plugin.source_type is SkillSourceType.ASSEMBLED
    assert plugin.asset_counts == {"skills": 0, "mcp_servers": 0}


def test_agent_plugin_summary_counts_each_mcp_name_even_when_they_share_an_endpoint(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlMCPAccessEndpoint(
                id="shared-endpoint",
                workspace=store._get_active_workspace(),
                url="https://example.com/mcp",
                transport_type="streamable-http",
            )
        )
    _create_plugin_version(
        store,
        mcp_servers={
            "search": MCPAccessEndpoint(id="shared-endpoint"),
            "code": MCPAccessEndpoint(id="shared-endpoint"),
        },
    )

    plugin = store.get_agent_plugin("developer-tools", organization="acme")

    assert plugin.asset_counts == {"skills": 0, "mcp_servers": 2}


def test_agent_plugin_summary_falls_back_when_the_latest_version_is_withdrawn(store):
    store.create_agent_plugin("developer-tools", organization="acme")
    _seed_skill_version(store)
    _create_plugin_version(
        store,
        "1.0.0",
        source="https://github.com/acme/developer-tools.git",
        mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
        status=SkillStatus.DRAFT,
    )
    _create_plugin_version(store, "2.0.0", skills=["skills:/@acme/linting/1"])
    before = store.get_agent_plugin("developer-tools", organization="acme")

    store.update_skill_version("linting", 1, organization="acme", status=SkillStatus.DEPRECATED)
    store.delete_skill_version("linting", 1, organization="acme")
    after = store.get_agent_plugin("developer-tools", organization="acme")

    assert before.latest_version == "2.0.0"
    assert before.source_type is SkillSourceType.ASSEMBLED
    assert before.asset_counts == {"skills": 1, "mcp_servers": 0}
    assert after.latest_version == "1.0.0"
    assert after.status is SkillStatus.DRAFT
    assert after.source_type is SkillSourceType.GIT
    assert after.asset_counts == {"skills": 0, "mcp_servers": 1}


def test_get_agent_plugin_version_returns_immutable_snapshot(store):
    _seed_plugin_version(store)

    version = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")

    assert version.name == "developer-tools"
    assert version.version == "1.0.0"
    assert version.plugin_json == {"name": "developer-tools", "version": "1.0.0"}
    assert version.skills == []
    assert version.mcp_servers == {}


@pytest.mark.parametrize("operation", ["get", "search"])
def test_agent_plugin_version_reads_load_collections_separately(store, operation):
    name = "developer-tools"
    store.create_agent_plugin(name, organization="acme")
    _seed_skill_version(store)
    for major in range(1, 4):
        version = f"{major}.0.0"
        _create_plugin_version(
            store,
            version,
            skills=["skills:/@acme/linting/1"],
            mcp_servers={"search": MCPAccessEndpoint(url="https://example.com/mcp")},
        )
        store.set_agent_plugin_version_tag(name, version, "release", version, organization="acme")
        store.set_agent_plugin_alias(name, f"release-{major}", version, organization="acme")

    statements = []

    def capture_statement(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement.lower())

    sqlalchemy.event.listen(store.engine, "before_cursor_execute", capture_statement)
    try:
        if operation == "get":
            versions = [store.get_agent_plugin_version(name, "3.0.0", organization="acme")]
        else:
            versions = store.search_agent_plugin_versions(
                name, organization="acme", order_by=["version DESC"], max_results=2
            )
    finally:
        sqlalchemy.event.remove(store.engine, "before_cursor_execute", capture_statement)

    assert [v.version for v in versions] == (
        ["3.0.0"] if operation == "get" else ["3.0.0", "2.0.0"]
    )
    for v in versions:
        assert v.skills == ["skills:/@acme/linting/1"]
        assert list(v.mcp_servers) == ["search"]
        assert v.tags == {"release": v.version}
        assert v.aliases == [f"release-{v.version[0]}"]

    # Check withdrawal once, then load each collection without a cross product or N+1.
    assert sum("skill_versions" in sql for sql in statements) == 1
    assert len(statements) <= 6
    collections = (
        SqlAgentPluginVersionMember,
        SqlAgentPluginVersionMCPMember,
        SqlAgentPluginVersionTag,
        SqlAgentPluginAlias,
    )
    for sql in statements:
        assert sum(model.__tablename__ in sql for model in collections) <= 1


def test_search_agent_plugin_versions_excludes_deleted_and_paginates(store):
    _seed_plugin_version(store, version="1.0.0", status=SkillStatus.ACTIVE.value)
    _seed_plugin_version(store, version="2.0.0", status=SkillStatus.DEPRECATED.value)
    _seed_plugin_version(store, version="3.0.0", status=SkillStatus.DELETED.value)

    first_page = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", max_results=1
    )
    assert [version.version for version in first_page] == ["1.0.0"]
    assert first_page.token is not None

    second_page = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", max_results=1, page_token=first_page.token
    )
    assert [version.version for version in second_page] == ["2.0.0"]
    assert second_page.token is None


def test_search_agent_plugin_versions_applies_status_filter(store):
    _seed_plugin_version(store, version="1.0.0", status=SkillStatus.ACTIVE.value)
    _seed_plugin_version(store, version="2.0.0", status=SkillStatus.DEPRECATED.value)

    versions = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", filter_string="status = 'deprecated'"
    )

    assert [version.version for version in versions] == ["2.0.0"]


def test_search_agent_plugin_versions_filters_mcp_members(store):
    _seed_plugin_version(store)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlMCPServer(workspace="default", name="github"))
        session.add(
            SqlMCPAccessEndpoint(workspace="default", id="github-endpoint", server_name="github")
        )
        session.add(
            SqlAgentPluginVersionMCPMember(
                plugin_workspace="default",
                plugin_organization="acme",
                plugin_name="developer-tools",
                plugin_version="1.0.0",
                member_name="github",
                access_endpoint_id="github-endpoint",
            )
        )

    by_local_name = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", filter_string="mcp_member_name = 'github'"
    )
    by_server_name = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", filter_string="mcp_server_name = 'github'"
    )

    assert [version.version for version in by_local_name] == ["1.0.0"]
    assert [version.version for version in by_server_name] == ["1.0.0"]


def test_search_agent_plugin_versions_orders_by_semver(store):
    _seed_plugin_version(store, version="1.0.0")
    _seed_plugin_version(store, version="10.0.0")
    _seed_plugin_version(store, version="2.0.0")

    versions = store.search_agent_plugin_versions(
        "developer-tools", organization="acme", order_by=["version ASC"]
    )

    assert [version.version for version in versions] == ["1.0.0", "2.0.0", "10.0.0"]


@pytest.mark.parametrize("field", ["mcp_member_name", "mcp_server_name"])
def test_search_agent_plugin_versions_rejects_mcp_ordering(store, field):
    with pytest.raises(MlflowException, match=rf"Invalid order_by key '{field}'"):
        store.search_agent_plugin_versions(
            "developer-tools", organization="acme", order_by=[f"{field} ASC"]
        )


def test_deleted_skill_member_withdraws_plugin_version_from_normal_reads(store):
    _seed_plugin_version(store)
    _seed_skill_member(store, status=SkillStatus.DELETED)

    with pytest.raises(MlflowException, match="not found"):
        store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    with pytest.raises(MlflowException, match="No resolved latest version"):
        store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    plugin = store.get_agent_plugin("developer-tools", organization="acme")
    versions = store.search_agent_plugin_versions("developer-tools", organization="acme")
    assert plugin.latest_version is None
    assert plugin.status is None
    assert plugin.source_type is None
    assert plugin.asset_counts == {"skills": 0, "mcp_servers": 0}
    assert versions == []


def test_deprecated_skill_member_does_not_withdraw_plugin_version(store):
    _seed_plugin_version(store)
    _seed_skill_member(store, status=SkillStatus.DEPRECATED)

    version = store.get_agent_plugin_version("developer-tools", "1.0.0", organization="acme")
    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")
    plugin = store.get_agent_plugin("developer-tools", organization="acme")

    assert version.status is SkillStatus.ACTIVE
    assert latest.version == "1.0.0"
    assert plugin.latest_version == "1.0.0"
    assert plugin.status is SkillStatus.ACTIVE


def test_get_latest_agent_plugin_version_prefers_active_status(store):
    _seed_plugin_version(store, version="1.0.0", status=SkillStatus.ACTIVE.value)
    _seed_plugin_version(store, version="2.0.0", status=SkillStatus.DEPRECATED.value)

    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    assert latest.version == "1.0.0"
    assert latest.status is SkillStatus.ACTIVE


def test_get_latest_agent_plugin_version_uses_semver_when_no_active_version(store):
    _seed_plugin_version(store, version="1.0.0", status=SkillStatus.DEPRECATED.value)
    _seed_plugin_version(store, version="2.0.0", status=SkillStatus.DRAFT.value)

    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    assert latest.version == "2.0.0"
    assert latest.status is SkillStatus.DRAFT


def test_get_latest_agent_plugin_version_respects_prerelease_order(store):
    _seed_plugin_version(store, version="1.0.0-alpha", status=SkillStatus.ACTIVE.value)
    _seed_plugin_version(store, version="1.0.0-beta", status=SkillStatus.ACTIVE.value)

    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    assert latest.version == "1.0.0-beta"


def test_get_latest_agent_plugin_version_uses_creation_time_for_build_metadata(store):
    _seed_plugin_version(
        store,
        version="1.0.0+old",
        status=SkillStatus.ACTIVE.value,
        created_at=100,
    )
    _seed_plugin_version(
        store,
        version="1.0.0+new",
        status=SkillStatus.ACTIVE.value,
        created_at=200,
    )

    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    assert latest.version == "1.0.0+new"


def test_get_latest_agent_plugin_version_uses_version_as_equal_time_tiebreaker(store):
    _seed_plugin_version(
        store,
        version="1.0.0+build.1",
        status=SkillStatus.ACTIVE.value,
        created_at=100,
    )
    _seed_plugin_version(
        store,
        version="1.0.0+build.2",
        status=SkillStatus.ACTIVE.value,
        created_at=100,
    )

    latest = store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    assert latest.version == "1.0.0+build.2"


def test_get_latest_agent_plugin_version_raises_when_no_version_resolves(store):
    _seed_plugin_version(store, status=SkillStatus.DELETED.value)

    with pytest.raises(MlflowException, match="No resolved latest version"):
        store.get_latest_agent_plugin_version("developer-tools", organization="acme")

    plugin = store.get_agent_plugin("developer-tools", organization="acme")
    assert plugin.latest_version is None
    assert plugin.status is None
