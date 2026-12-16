import datetime
import logging
from unittest import mock

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

from mlflow.entities.entity_type import EntityAssociationType
from mlflow.entities.workspace import Workspace, WorkspaceDeletionMode
from mlflow.exceptions import MlflowException
from mlflow.store.artifact.artifact_repo import ArtifactRepository
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginUpload,
    SqlAgentPluginVersion,
    SqlAgentPluginVersionMCPMember,
    SqlAgentPluginVersionMember,
    SqlAssessmentDailyRollup,
    SqlDataset,
    SqlEntityAssociation,
    SqlEvaluationDataset,
    SqlGatewayEndpoint,
    SqlInput,
    SqlInputTag,
    SqlLoggedModel,
    SqlMCPAccessEndpoint,
    SqlMCPServer,
    SqlSkill,
    SqlSkillVersion,
    SqlSpanCostDailyRollup,
    SqlTraceInfo,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    new_agent_plugin_upload_path,
    to_artifact_uri,
)
from mlflow.store.workspace.dbmodels.models import SqlWorkspace
from mlflow.store.workspace.sqlalchemy_store import _WORKSPACE_ROOT_MODELS, SqlAlchemyStore
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME


@pytest.fixture
def workspace_store(db_uri, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")

    store = SqlAlchemyStore(db_uri)

    with store.ManagedSessionMaker(read_only=False) as session:
        try:
            session.add(
                SqlWorkspace(
                    name=DEFAULT_WORKSPACE_NAME,
                    description="Default workspace",
                )
            )
            session.commit()
        except IntegrityError:
            session.rollback()

    try:
        yield store
    finally:
        store._engine.dispose()


def _workspace_rows(store):
    with store.ManagedSessionMaker() as session:
        return {
            (row.name, row.description)
            for row in session.query(SqlWorkspace).order_by(SqlWorkspace.name).all()
        }


def test_list_workspaces_returns_all(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="Team A"))
    workspace_store.create_workspace(Workspace(name="team-b", description=None))

    workspaces = workspace_store.list_workspaces()
    rows = {(ws.name, ws.description) for ws in workspaces}
    default_description = next(desc for name, desc in rows if name == DEFAULT_WORKSPACE_NAME)
    assert rows == {
        (DEFAULT_WORKSPACE_NAME, default_description),
        ("team-a", "Team A"),
        ("team-b", None),
    }


def test_get_workspace_success(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="Team A"))

    workspace = workspace_store.get_workspace("team-a")
    assert workspace.name == "team-a"
    assert workspace.description == "Team A"


def test_get_workspace_not_found(workspace_store):
    with pytest.raises(MlflowException, match="Workspace 'unknown' not found") as exc:
        workspace_store.get_workspace("unknown")
    assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_create_workspace_persists_record(workspace_store):
    created = workspace_store.create_workspace(
        Workspace(
            name="team-a",
            description="Team A",
            default_artifact_root="s3://root/team-a",
            trace_archival_location="s3://archive/team-a",
            trace_archival_retention="30d",
        ),
    )
    assert created.name == "team-a"
    assert created.description == "Team A"
    assert created.default_artifact_root == "s3://root/team-a"
    assert created.trace_archival_location == "s3://archive/team-a"
    assert created.trace_archival_retention == "30d"
    assert ("team-a", "Team A") in _workspace_rows(workspace_store)


def test_create_workspace_duplicate_raises(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with pytest.raises(
        MlflowException,
        match="Workspace 'team-a' already exists\\.",
    ) as exc:
        workspace_store.create_workspace(Workspace(name="team-a", description=None))
    assert exc.value.error_code == "RESOURCE_ALREADY_EXISTS"


def test_create_workspace_invalid_name_raises(workspace_store):
    with pytest.raises(
        MlflowException,
        match="Workspace name 'Team-A' must match the pattern",
    ) as exc:
        workspace_store.create_workspace(Workspace(name="Team-A", description=None))
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_create_workspace_invalid_trace_archival_location_raises(workspace_store):
    with pytest.raises(MlflowException, match="proxy-only `mlflow-artifacts:` scheme") as exc:
        workspace_store.create_workspace(
            Workspace(
                name="team-a",
                description=None,
                trace_archival_location="mlflow-artifacts:/archive/team-a",
            )
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_create_workspace_unsupported_trace_archival_location_raises(workspace_store):
    class UnsupportedArchiveRepo(ArtifactRepository):
        def log_artifact(self, local_file, artifact_path=None):
            raise NotImplementedError

        def log_artifacts(self, local_dir, artifact_path=None):
            raise NotImplementedError

        def list_artifacts(self, path=None):
            raise NotImplementedError

    with mock.patch(
        "mlflow.store.artifact.artifact_repository_registry.get_artifact_repository",
        return_value=UnsupportedArchiveRepo("dbfs:/archive/team-a"),
    ):
        with pytest.raises(
            MlflowException,
            match="does not support deleting archived payloads",
        ) as exc:
            workspace_store.create_workspace(
                Workspace(
                    name="team-a",
                    description=None,
                    trace_archival_location="dbfs:/archive/team-a",
                )
            )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_create_workspace_invalid_trace_archival_retention_raises(workspace_store):
    with pytest.raises(MlflowException, match="Trace archival retention must") as exc:
        workspace_store.create_workspace(
            Workspace(
                name="team-a",
                description=None,
                trace_archival_retention="thirty-days",
            )
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_update_workspace_changes_description(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    updated = workspace_store.update_workspace(
        Workspace(name="team-a", description="new description"),
    )
    assert updated.description == "new description"
    assert ("team-a", "new description") in _workspace_rows(workspace_store)


def test_update_workspace_sets_default_artifact_root(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    updated = workspace_store.update_workspace(
        Workspace(name="team-a", default_artifact_root="s3://bucket/team-a"),
    )
    assert updated.default_artifact_root == "s3://bucket/team-a"
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.default_artifact_root == "s3://bucket/team-a"


def test_update_workspace_can_clear_default_artifact_root(workspace_store):
    workspace_store.create_workspace(
        Workspace(name="team-a", description="old", default_artifact_root="s3://bucket/team-a")
    )

    # Empty string signals "clear this field"
    cleared = workspace_store.update_workspace(
        Workspace(name="team-a", default_artifact_root=""),
    )
    assert cleared.default_artifact_root is None
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.default_artifact_root is None


def test_update_workspace_sets_trace_archival_location(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    updated = workspace_store.update_workspace(
        Workspace(name="team-a", trace_archival_location="s3://archive/team-a")
    )
    assert updated.trace_archival_location == "s3://archive/team-a"
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.trace_archival_location == "s3://archive/team-a"


def test_update_workspace_invalid_trace_archival_location_raises(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    with pytest.raises(MlflowException, match="proxy-only `mlflow-artifacts:` scheme") as exc:
        workspace_store.update_workspace(
            Workspace(name="team-a", trace_archival_location="mlflow-artifacts:/archive/team-a")
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_update_workspace_unsupported_trace_archival_location_raises(workspace_store):
    class UnsupportedArchiveRepo(ArtifactRepository):
        def log_artifact(self, local_file, artifact_path=None):
            raise NotImplementedError

        def log_artifacts(self, local_dir, artifact_path=None):
            raise NotImplementedError

        def list_artifacts(self, path=None):
            raise NotImplementedError

    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    with mock.patch(
        "mlflow.store.artifact.artifact_repository_registry.get_artifact_repository",
        return_value=UnsupportedArchiveRepo("dbfs:/archive/team-a"),
    ):
        with pytest.raises(
            MlflowException,
            match="does not support deleting archived payloads",
        ) as exc:
            workspace_store.update_workspace(
                Workspace(name="team-a", trace_archival_location="dbfs:/archive/team-a")
            )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_update_workspace_can_clear_trace_archival_location(workspace_store):
    workspace_store.create_workspace(
        Workspace(
            name="team-a",
            description="old",
            trace_archival_location="s3://archive/team-a",
        )
    )

    cleared = workspace_store.update_workspace(Workspace(name="team-a", trace_archival_location=""))
    assert cleared.trace_archival_location is None
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.trace_archival_location is None


def test_update_workspace_sets_trace_archival_retention(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    updated = workspace_store.update_workspace(
        Workspace(name="team-a", trace_archival_retention="14d")
    )
    assert updated.trace_archival_retention == "14d"
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.trace_archival_retention == "14d"


def test_update_workspace_invalid_trace_archival_retention_raises(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description="old"))

    with pytest.raises(MlflowException, match="Trace archival retention must") as exc:
        workspace_store.update_workspace(
            Workspace(name="team-a", trace_archival_retention="thirty-days")
        )
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


def test_update_workspace_can_clear_trace_archival_retention(workspace_store):
    workspace_store.create_workspace(
        Workspace(
            name="team-a",
            description="old",
            trace_archival_retention="30d",
        )
    )

    cleared = workspace_store.update_workspace(
        Workspace(name="team-a", trace_archival_retention="")
    )
    assert cleared.trace_archival_retention is None
    fetched = workspace_store.get_workspace("team-a")
    assert fetched.trace_archival_retention is None


def test_delete_workspace_removes_empty_workspace(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    workspace_store.delete_workspace("team-a")
    rows = _workspace_rows(workspace_store)
    assert ("team-a", None) not in rows
    default_ws = workspace_store.get_default_workspace()
    assert (DEFAULT_WORKSPACE_NAME, default_ws.description) in rows


def test_delete_default_workspace_rejected(workspace_store):
    with pytest.raises(
        MlflowException,
        match=f"Cannot delete the reserved '{DEFAULT_WORKSPACE_NAME}' workspace",
    ) as exc:
        workspace_store.delete_workspace(DEFAULT_WORKSPACE_NAME)
    assert exc.value.error_code == "INVALID_STATE"


def test_update_workspace_not_found(workspace_store):
    with pytest.raises(
        MlflowException,
        match="Workspace 'unknown' not found",
    ) as exc:
        workspace_store.update_workspace(Workspace(name="unknown", description="new description"))
    assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_delete_workspace_not_found(workspace_store):
    with pytest.raises(
        MlflowException,
        match="Workspace 'unknown' not found",
    ) as exc:
        workspace_store.delete_workspace("unknown")
    assert exc.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_resolve_artifact_root_returns_default(workspace_store):
    default_root = "/default/path"
    assert workspace_store.resolve_artifact_root(default_root, DEFAULT_WORKSPACE_NAME) == (
        default_root,
        True,
    )
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    assert workspace_store.resolve_artifact_root(default_root, workspace_name="team-a") == (
        default_root,
        True,
    )


def test_resolve_artifact_root_prefers_workspace_override(workspace_store):
    workspace_store.create_workspace(
        Workspace(
            name="team-a",
            description=None,
            default_artifact_root="s3://team-a-artifacts",
        )
    )

    resolved_root, should_append = workspace_store.resolve_artifact_root(
        "/default/path", workspace_name="team-a"
    )
    assert resolved_root == "s3://team-a-artifacts"
    assert not should_append


def test_resolve_artifact_root_cache_updates_on_override_change(workspace_store):
    default_root = "/default/path"
    workspace_store.create_workspace(Workspace(name="team-cache", description=None))

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        default_root,
        True,
    )

    workspace_store.update_workspace(
        Workspace(name="team-cache", default_artifact_root="s3://cache/team")
    )

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        "s3://cache/team",
        False,
    )


def test_resolve_artifact_root_cache_handles_delete_and_recreate(workspace_store):
    default_root = "/default/path"
    workspace_store.create_workspace(
        Workspace(name="team-cache", description=None, default_artifact_root="s3://cache/a")
    )

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        "s3://cache/a",
        False,
    )

    workspace_store.delete_workspace("team-cache")
    workspace_store.create_workspace(
        Workspace(name="team-cache", description=None, default_artifact_root="s3://cache/b")
    )

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        "s3://cache/b",
        False,
    )


def test_resolve_artifact_root_cache_clears_when_override_removed(workspace_store):
    default_root = "/default/path"
    workspace_store.create_workspace(
        Workspace(name="team-cache", description=None, default_artifact_root="s3://cache/a")
    )

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        "s3://cache/a",
        False,
    )

    workspace_store.update_workspace(Workspace(name="team-cache", default_artifact_root=""))

    assert workspace_store.resolve_artifact_root(default_root, "team-cache") == (
        default_root,
        True,
    )


def test_resolve_trace_archival_config_returns_defaults(workspace_store):
    config = workspace_store.resolve_trace_archival_config(
        default_trace_archival_root="s3://archive/default",
        default_retention="30d",
        workspace_name=DEFAULT_WORKSPACE_NAME,
    )
    assert config.config.location == "s3://archive/default"
    assert config.append_workspace_prefix
    assert config.config.retention == "30d"


def test_resolve_trace_archival_config_prefers_workspace_overrides(workspace_store):
    workspace_store.create_workspace(
        Workspace(
            name="team-a",
            description=None,
            trace_archival_location="s3://archive/team-a",
            trace_archival_retention="14d",
        )
    )

    config = workspace_store.resolve_trace_archival_config(
        default_trace_archival_root="s3://archive/default",
        default_retention="30d",
        workspace_name="team-a",
    )
    assert config.config.location == "s3://archive/team-a"
    assert not config.append_workspace_prefix
    assert config.config.retention == "14d"


def test_resolve_trace_archival_config_cache_updates_on_override_change(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-cache", description=None))

    initial = workspace_store.resolve_trace_archival_config(
        default_trace_archival_root="s3://archive/default",
        default_retention="30d",
        workspace_name="team-cache",
    )
    assert initial.config.location == "s3://archive/default"
    assert initial.append_workspace_prefix
    assert initial.config.retention == "30d"

    workspace_store.update_workspace(
        Workspace(
            name="team-cache",
            trace_archival_location="s3://archive/team-cache",
            trace_archival_retention="7d",
        )
    )

    updated = workspace_store.resolve_trace_archival_config(
        default_trace_archival_root="s3://archive/default",
        default_retention="30d",
        workspace_name="team-cache",
    )
    assert updated.config.location == "s3://archive/team-cache"
    assert not updated.append_workspace_prefix
    assert updated.config.retention == "7d"


def test_get_default_workspace_returns_default(workspace_store):
    default_ws = workspace_store.get_default_workspace()
    assert default_ws.name == DEFAULT_WORKSPACE_NAME
    assert default_ws.description is not None


def test_delete_workspace_reassigns_resources_to_default(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(
            sa.text(
                "INSERT INTO experiments (name, workspace, lifecycle_stage) "
                "VALUES (:name, :ws, 'active')"
            ),
            {"name": "exp-in-team-a", "ws": "team-a"},
        )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    with workspace_store.ManagedSessionMaker() as session:
        row = session.execute(
            sa.text("SELECT workspace FROM experiments WHERE name = :name"),
            {"name": "exp-in-team-a"},
        ).fetchone()
        assert row[0] == DEFAULT_WORKSPACE_NAME


def test_delete_workspace_fails_on_naming_conflict(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(
            sa.text(
                "INSERT INTO experiments (name, workspace, lifecycle_stage) "
                "VALUES (:name, :ws, 'active')"
            ),
            {"name": "shared-exp", "ws": "team-a"},
        )
        session.execute(
            sa.text(
                "INSERT INTO experiments (name, workspace, lifecycle_stage) "
                "VALUES (:name, :ws, 'active')"
            ),
            {"name": "shared-exp", "ws": DEFAULT_WORKSPACE_NAME},
        )

    with pytest.raises(MlflowException, match="already exist in the default workspace") as exc:
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    assert exc.value.error_code == "INVALID_STATE"

    # Workspace should still exist (transaction rolled back)
    ws = workspace_store.get_workspace("team-a")
    assert ws.name == "team-a"


def _insert_skill(session, *, workspace, organization, name):
    session.execute(
        sa.text(
            "INSERT INTO skills (workspace, organization, name, created_at, "
            "last_updated_at) VALUES (:ws, :org, :name, 0, 0)"
        ),
        {"ws": workspace, "org": organization, "name": name},
    )


def test_delete_workspace_set_default_allows_same_name_different_organization(workspace_store):
    # Skills are keyed on (organization, name), so the same name under different
    # organizations is not a conflict when merging into the default workspace.
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _insert_skill(session, workspace="team-a", organization="acme", name="code-review")
        _insert_skill(
            session, workspace=DEFAULT_WORKSPACE_NAME, organization="other", name="code-review"
        )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    with workspace_store.ManagedSessionMaker() as session:
        moved = session.execute(
            sa.text("SELECT COUNT(*) FROM skills WHERE workspace = :ws"),
            {"ws": DEFAULT_WORKSPACE_NAME},
        ).scalar_one()
    assert moved == 2


def test_delete_workspace_set_default_blocks_same_organization_and_name(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _insert_skill(session, workspace="team-a", organization="acme", name="code-review")
        _insert_skill(
            session, workspace=DEFAULT_WORKSPACE_NAME, organization="acme", name="code-review"
        )

    with pytest.raises(MlflowException, match="already exist in the default workspace"):
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    assert workspace_store.get_workspace("team-a").name == "team-a"


def test_delete_workspace_set_default_blocks_conflicting_secret_names(workspace_store):

    def _insert_secret(session, *, workspace, secret_name, secret_id):
        session.execute(
            sa.text(
                "INSERT INTO secrets (secret_id, secret_name, workspace, encrypted_value, "
                "wrapped_dek, kek_version, masked_value, created_at, last_updated_at) "
                "VALUES (:secret_id, :secret_name, :ws, :value, :dek, 1, 'masked', 0, 0)"
            ),
            {
                "secret_id": secret_id,
                "secret_name": secret_name,
                "ws": workspace,
                "value": b"encrypted",
                "dek": b"dek",
            },
        )

    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _insert_secret(session, workspace="team-a", secret_name="shared", secret_id="s-team-a")
        _insert_secret(
            session, workspace=DEFAULT_WORKSPACE_NAME, secret_name="shared", secret_id="s-default"
        )

    with pytest.raises(MlflowException, match=r"secrets: 'shared'"):
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    assert workspace_store.get_workspace("team-a").name == "team-a"


def test_delete_workspace_set_default_merges_unnamed_endpoints(workspace_store):
    # Fast guard to record the following behaviour: `endpoints.name` is nullable, and SQL
    # treats NULL = NULL as unknown, so two unnamed endpoints are not a clash currently.
    # Comparing the names in Python, where None == None, would refuse this merge (i.e. the
    # reassignment of each resource's workspace to `default`). The cross-dialect version,
    # which also covers SQL Server refusing that merge at the database level, is
    # tests/db/test_workspace_set_default.py.
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.add_all([
            SqlGatewayEndpoint(endpoint_id="e-a", name=None, workspace="team-a"),
            SqlGatewayEndpoint(
                endpoint_id="e-default", name=None, workspace=DEFAULT_WORKSPACE_NAME
            ),
        ])

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    with workspace_store.ManagedSessionMaker() as session:
        moved = {
            (endpoint.endpoint_id, endpoint.workspace)
            for endpoint in session.query(SqlGatewayEndpoint)
        }
    assert moved == {
        ("e-a", DEFAULT_WORKSPACE_NAME),
        ("e-default", DEFAULT_WORKSPACE_NAME),
    }


def test_workspace_root_models_order_agent_plugin_before_skill():
    # CASCADE workspace-delete relies on this ordering: a plugin version's member
    # rows (agent_plugin_version_members -> skill_versions, NO ACTION) must be deleted
    # before the skill versions they reference. There is no ORM relationship for
    # SQLAlchemy to derive the dependency, so only this list order enforces it.
    assert _WORKSPACE_ROOT_MODELS.index(SqlAgentPlugin) < _WORKSPACE_ROOT_MODELS.index(SqlSkill)


def _seed_skill_with_version(session, workspace, source_type="git"):
    session.add(SqlSkill(workspace=workspace, organization="acme", name="code-review"))
    session.add(
        SqlSkillVersion(
            workspace=workspace,
            organization="acme",
            name="code-review",
            version=1,
            source_type=source_type,
            source="mlflow-artifacts:/skills/@acme/code-review/content"
            if source_type == "mlflow"
            else "s.git",
        )
    )


def _seed_plugin_with_member(session, workspace):
    """A plugin version whose single member points at a skill version in the same workspace."""
    _seed_skill_with_version(session, workspace)
    session.add(SqlAgentPlugin(workspace=workspace, organization="acme", name="pr"))
    session.add(
        SqlAgentPluginVersion(
            workspace=workspace,
            organization="acme",
            name="pr",
            version="1.0.0",
            plugin_json={"name": "pr", "version": "1.0.0"},
            source_type="assembled",
            source="assembled",
        )
    )
    # Flush the parents first: the member has no ORM relationship to
    # skill_versions (only a DB FK), so its insert must follow that row.
    session.flush()
    session.add(
        SqlAgentPluginVersionMember(
            plugin_workspace=workspace,
            plugin_organization="acme",
            plugin_name="pr",
            plugin_version="1.0.0",
            member_organization="acme",
            member_name="code-review",
            member_version=1,
        )
    )


def test_delete_workspace_set_default_blocks_mlflow_backed_skills(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _seed_skill_with_version(session, "team-a", source_type="mlflow")

    with pytest.raises(MlflowException, match="MLflow-backed skill versions") as exc:
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    assert exc.value.error_code == "INVALID_STATE"
    assert workspace_store.get_workspace("team-a").name == "team-a"
    with workspace_store.ManagedSessionMaker() as session:
        assert session.query(SqlSkillVersion.workspace).one()[0] == "team-a"


def test_delete_workspace_set_default_allows_external_skill_sources(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _seed_skill_with_version(session, "team-a")

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    with workspace_store.ManagedSessionMaker() as session:
        assert session.query(SqlSkillVersion.workspace).one()[0] == DEFAULT_WORKSPACE_NAME


def test_delete_workspace_set_default_refuses_to_move_agent_plugins(workspace_store):
    # Moving agent plugins between workspaces is not implemented yet, so SET_DEFAULT must
    # refuse
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlAgentPlugin(workspace="team-a", organization="acme", name="pr"))

    with pytest.raises(MlflowException, match="agent plugin") as exc:
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    assert exc.value.error_code == "INVALID_STATE"

    # Refused before anything moved: the workspace and its rows are untouched.
    assert workspace_store.get_workspace("team-a").name == "team-a"
    with workspace_store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPlugin).one().workspace == "team-a"


def test_delete_workspace_cascade_removes_skill_and_plugin_graph(workspace_store):
    # End-to-end guard for the ordering above: a plugin whose member references a
    # skill version, all in one workspace, must CASCADE-delete cleanly.
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _seed_plugin_with_member(session, "team-a")

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        for model in (
            SqlSkill,
            SqlSkillVersion,
            SqlAgentPlugin,
            SqlAgentPluginVersion,
            SqlAgentPluginVersionMember,
        ):
            assert session.query(model).count() == 0


def test_delete_workspace_cascade_retires_only_its_plugin_uploads(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    path = new_agent_plugin_upload_path("tools")
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        for workspace in ("team-a", DEFAULT_WORKSPACE_NAME):
            session.add(SqlAgentPluginUpload(workspace=workspace, path=path, retired=False))
            session.add(SqlAgentPlugin(workspace=workspace, name="tools"))
            session.add(
                SqlAgentPluginVersion(
                    workspace=workspace,
                    name="tools",
                    version="1.0.0",
                    plugin_json={"name": "tools", "version": "1.0.0"},
                    source_type="mlflow",
                    source=to_artifact_uri(path),
                )
            )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        assert session.query(SqlAgentPluginVersion).one().workspace == DEFAULT_WORKSPACE_NAME
        assert session.get(SqlAgentPluginUpload, ("team-a", path)).retired
        assert not session.get(SqlAgentPluginUpload, (DEFAULT_WORKSPACE_NAME, path)).retired


def _seed_mcp_only_plugin(session, workspace):
    """An MCP-only plugin version whose two members use endpoints in the same workspace.

    ``server-backed`` is associated with a registered MCP server; ``standalone`` names no
    server, so only its own workspace column ties it to the workspace.
    """
    session.add(SqlMCPServer(workspace=workspace, name="io.github.acme/search"))
    session.flush()
    session.add_all([
        SqlMCPAccessEndpoint(
            id="ae-server-backed",
            workspace=workspace,
            server_name="io.github.acme/search",
            url="https://search.example.com/mcp",
            transport_type="streamable-http",
        ),
        SqlMCPAccessEndpoint(
            id="ae-standalone",
            workspace=workspace,
            client_config={"command": "./bin/fs-server"},
        ),
        SqlAgentPlugin(workspace=workspace, organization="acme", name="search-tools"),
    ])
    session.flush()
    session.add(
        SqlAgentPluginVersion(
            workspace=workspace,
            organization="acme",
            name="search-tools",
            version="1.0.0",
            plugin_json={"name": "search-tools", "version": "1.0.0"},
            source_type="assembled",
            source="assembled",
        )
    )
    session.flush()
    for member_name, endpoint_id in (("search", "ae-server-backed"), ("fs", "ae-standalone")):
        session.add(
            SqlAgentPluginVersionMCPMember(
                plugin_workspace=workspace,
                plugin_organization="acme",
                plugin_name="search-tools",
                plugin_version="1.0.0",
                member_name=member_name,
                access_endpoint_id=endpoint_id,
            )
        )


def test_delete_workspace_cascade_removes_mcp_only_plugin_and_its_endpoints(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _seed_mcp_only_plugin(session, "team-a")

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        for model in (
            SqlAgentPlugin,
            SqlAgentPluginVersion,
            SqlAgentPluginVersionMCPMember,
            SqlMCPServer,
            SqlMCPAccessEndpoint,
        ):
            assert session.query(model).count() == 0, model.__tablename__


def test_delete_workspace_restrict_counts_endpoints_without_a_server(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlMCPAccessEndpoint(
                id="ae-standalone", workspace="team-a", client_config={"command": "./bin/fs"}
            )
        )

    with pytest.raises(MlflowException, match="mcp_access_endpoints") as exc:
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.RESTRICT)
    assert exc.value.error_code == "INVALID_STATE"
    assert workspace_store.get_workspace("team-a").name == "team-a"


def test_delete_workspace_set_default_moves_endpoints_without_a_server(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.add(SqlMCPServer(workspace="team-a", name="io.github.acme/search"))
        session.flush()
        session.add_all([
            SqlMCPAccessEndpoint(
                id="ae-server-backed",
                workspace="team-a",
                server_name="io.github.acme/search",
                url="https://search.example.com/mcp",
                transport_type="streamable-http",
            ),
            SqlMCPAccessEndpoint(
                id="ae-standalone", workspace="team-a", client_config={"command": "./bin/fs"}
            ),
        ])

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    with workspace_store.ManagedSessionMaker() as session:
        assert {
            (endpoint.id, endpoint.workspace) for endpoint in session.query(SqlMCPAccessEndpoint)
        } == {
            ("ae-server-backed", DEFAULT_WORKSPACE_NAME),
            ("ae-standalone", DEFAULT_WORKSPACE_NAME),
        }


def test_delete_workspace_cascade_removes_resources(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(
            sa.text(
                "INSERT INTO experiments (name, workspace, lifecycle_stage) "
                "VALUES (:name, :ws, 'active')"
            ),
            {"name": "exp-in-team-a", "ws": "team-a"},
        )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        row = session.execute(
            sa.text("SELECT count(*) FROM experiments WHERE name = :name"),
            {"name": "exp-in-team-a"},
        ).scalar()
        assert row == 0

    with pytest.raises(MlflowException, match="not found"):
        workspace_store.get_workspace("team-a")


def test_delete_workspace_cascade_does_not_log_the_store_uri(workspace_store, caplog):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with caplog.at_level(logging.INFO, logger="mlflow.store.workspace.sqlalchemy_store"):
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)
    assert "mlflow gc" in caplog.text
    assert workspace_store._workspace_uri not in caplog.text


def test_delete_workspace_cascade_removes_experiment_with_runs(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(
            sa.text(
                "INSERT INTO experiments (experiment_id, name, workspace, lifecycle_stage) "
                "VALUES (:id, :name, :ws, 'active')"
            ),
            {"id": 999, "name": "exp-with-runs", "ws": "team-a"},
        )
        session.execute(
            sa.text(
                "INSERT INTO runs (run_uuid, name, experiment_id, lifecycle_stage, status, "
                "source_type, start_time, end_time) "
                "VALUES (:run_id, :name, :exp_id, 'active', 'FINISHED', 'LOCAL', 0, 0)"
            ),
            {"run_id": "run-in-team-a", "name": "test-run", "exp_id": 999},
        )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        exp_count = session.execute(
            sa.text("SELECT count(*) FROM experiments WHERE name = :name"),
            {"name": "exp-with-runs"},
        ).scalar()
        assert exp_count == 0
        run_count = session.execute(
            sa.text("SELECT count(*) FROM runs WHERE run_uuid = :run_id"),
            {"run_id": "run-in-team-a"},
        ).scalar()
        assert run_count == 0


_WORKSPACE_ASSOCIATION_TYPES = [
    EntityAssociationType.EXPERIMENT,
    EntityAssociationType.RUN,
    EntityAssociationType.MODEL,
    EntityAssociationType.TRACE,
    EntityAssociationType.EVALUATION_DATASET,
]


def _workspace_association_ids(suffix):
    return [
        f"{entity_type}-{side}-{suffix}"
        for entity_type in _WORKSPACE_ASSOCIATION_TYPES
        for side in ("src", "dst")
    ]


# One input per deletion arm, with the other end on an id that belongs to no workspace,
# so each arm is exercised on its own.
_WORKSPACE_INPUT_ARMS = [
    ("DATASET", "dataset", "RUN", None),
    ("RUN_INPUT", "run", "MODEL_INPUT", None),
    ("RUN_OUTPUT", "run", "MODEL_OUTPUT", None),
    ("DATASET", None, "RUN", "run"),
    ("RUN_INPUT", None, "MODEL_INPUT", "model"),
    ("RUN_OUTPUT", None, "MODEL_OUTPUT", "model"),
]


def _workspace_input_ids(suffix):
    return [f"arm-{i}-{suffix}" for i in range(len(_WORKSPACE_INPUT_ARMS))]


def _seed_run_with_links(session, *, workspace, experiment_id, suffix):
    session.execute(
        sa.text(
            "INSERT INTO experiments (experiment_id, name, workspace, lifecycle_stage) "
            "VALUES (:id, :name, :ws, 'active')"
        ),
        {"id": experiment_id, "name": f"exp-{suffix}", "ws": workspace},
    )
    session.execute(
        sa.text(
            "INSERT INTO runs (run_uuid, name, experiment_id, lifecycle_stage, status, "
            "source_type, start_time, end_time) "
            "VALUES (:run_id, :name, :exp_id, 'active', 'FINISHED', 'LOCAL', 0, 0)"
        ),
        {"run_id": f"run-{suffix}", "name": "test-run", "exp_id": experiment_id},
    )
    session.add_all([
        SqlDataset(
            dataset_uuid=f"dataset-{suffix}",
            experiment_id=experiment_id,
            name="train",
            digest="abc",
            dataset_source_type="code",
            dataset_source="{}",
        ),
        SqlEvaluationDataset(
            dataset_id=f"eval-{suffix}",
            workspace=workspace,
            name=f"eval-{suffix}",
            created_time=0,
            last_update_time=0,
        ),
        SqlLoggedModel(
            model_id=f"model-{suffix}",
            experiment_id=experiment_id,
            name="model",
            artifact_location="/tmp",
            creation_timestamp_ms=0,
            last_updated_timestamp_ms=0,
            status=0,
        ),
        SqlTraceInfo(
            request_id=f"trace-{suffix}",
            experiment_id=experiment_id,
            timestamp_ms=0,
            status="OK",
        ),
    ])
    session.flush()
    session.add_all([
        SqlInput(
            input_uuid=f"input-{suffix}",
            source_type="DATASET",
            source_id=f"dataset-{suffix}",
            destination_type="RUN",
            destination_id=f"run-{suffix}",
        ),
        SqlInput(
            input_uuid=f"model-input-{suffix}",
            source_type="RUN_INPUT",
            source_id=f"run-{suffix}",
            destination_type="MODEL_INPUT",
            destination_id=f"model-{suffix}",
        ),
        SqlInput(
            input_uuid=f"model-output-{suffix}",
            source_type="RUN_OUTPUT",
            source_id=f"run-{suffix}",
            destination_type="MODEL_OUTPUT",
            destination_id=f"model-{suffix}",
        ),
        SqlEntityAssociation(
            association_id=f"assoc-{suffix}",
            source_type=EntityAssociationType.EVALUATION_DATASET,
            source_id=f"eval-{suffix}",
            destination_type=EntityAssociationType.EXPERIMENT,
            destination_id=str(experiment_id),
        ),
        SqlEntityAssociation(
            association_id=f"trace-run-{suffix}",
            source_type=EntityAssociationType.TRACE,
            source_id=f"trace-{suffix}",
            destination_type=EntityAssociationType.RUN,
            destination_id=f"run-{suffix}",
        ),
        # Prompt version ids are not unique across workspaces, so both workspaces link the
        # same one. Only the deleted workspace's association should be removed.
        SqlEntityAssociation(
            association_id=f"trace-prompt-{suffix}",
            source_type=EntityAssociationType.TRACE,
            source_id=f"trace-{suffix}",
            destination_type=EntityAssociationType.PROMPT_VERSION,
            destination_id="shared-prompt/1",
        ),
    ])
    # One association per entity type and side, with the other end on a prompt version
    # (not workspace-scoped), so each branch of the deletion filter is exercised on its own.
    entity_ids = {
        EntityAssociationType.EXPERIMENT: str(experiment_id),
        EntityAssociationType.RUN: f"run-{suffix}",
        EntityAssociationType.MODEL: f"model-{suffix}",
        EntityAssociationType.TRACE: f"trace-{suffix}",
        EntityAssociationType.EVALUATION_DATASET: f"eval-{suffix}",
    }
    for entity_type, entity_id in entity_ids.items():
        session.add_all([
            SqlEntityAssociation(
                association_id=f"{entity_type}-src-{suffix}",
                source_type=entity_type,
                source_id=entity_id,
                destination_type=EntityAssociationType.PROMPT_VERSION,
                destination_id="linked-prompt/1",
            ),
            SqlEntityAssociation(
                association_id=f"{entity_type}-dst-{suffix}",
                source_type=EntityAssociationType.PROMPT_VERSION,
                source_id="linked-prompt/1",
                destination_type=entity_type,
                destination_id=entity_id,
            ),
        ])
    for input_uuid, (source_type, source, destination_type, destination) in zip(
        _workspace_input_ids(suffix), _WORKSPACE_INPUT_ARMS
    ):
        session.add(
            SqlInput(
                input_uuid=input_uuid,
                source_type=source_type,
                source_id=f"{source}-{suffix}" if source else "external",
                destination_type=destination_type,
                destination_id=f"{destination}-{suffix}" if destination else "external",
            )
        )
    session.flush()
    session.add(SqlInputTag(input_uuid=f"input-{suffix}", name="mlflow.data.context", value="x"))


def test_delete_workspace_cascade_removes_inputs_and_entity_associations(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        _seed_run_with_links(session, workspace="team-a", experiment_id=999, suffix="a")
        _seed_run_with_links(
            session, workspace=DEFAULT_WORKSPACE_NAME, experiment_id=998, suffix="default"
        )

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        assert sorted(r.input_uuid for r in session.query(SqlInput)) == sorted([
            "input-default",
            "model-input-default",
            "model-output-default",
            *_workspace_input_ids("default"),
        ])
        assert [r.input_uuid for r in session.query(SqlInputTag)] == ["input-default"]
        assert sorted(r.association_id for r in session.query(SqlEntityAssociation)) == sorted([
            "assoc-default",
            "trace-prompt-default",
            "trace-run-default",
            *_workspace_association_ids("default"),
        ])


def test_delete_workspace_cascade_removes_rollups(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))
    day = datetime.date(2026, 1, 1)
    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        for experiment_id, workspace in [(999, "team-a"), (998, DEFAULT_WORKSPACE_NAME)]:
            session.execute(
                sa.text(
                    "INSERT INTO experiments (experiment_id, name, workspace, lifecycle_stage) "
                    "VALUES (:id, :name, :ws, 'active')"
                ),
                {"id": experiment_id, "name": f"exp-{experiment_id}", "ws": workspace},
            )
            session.add_all([
                SqlTraceRollupRebuild(
                    experiment_id=experiment_id, rollup_day=day, rollup_family="trace"
                ),
                *(
                    model(
                        experiment_id=experiment_id,
                        rollup_day=day,
                        metric_name="m",
                        grouping_set="all",
                        sample_count=1,
                    )
                    for model in (
                        SqlTraceMetricDailyRollup,
                        SqlSpanCostDailyRollup,
                        SqlAssessmentDailyRollup,
                    )
                ),
            ])

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.CASCADE)

    with workspace_store.ManagedSessionMaker() as session:
        for model in (
            SqlTraceRollupRebuild,
            SqlTraceMetricDailyRollup,
            SqlSpanCostDailyRollup,
            SqlAssessmentDailyRollup,
        ):
            assert [r.experiment_id for r in session.query(model)] == [998]


def test_delete_workspace_restrict_blocks_when_resources_exist(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    with workspace_store.ManagedSessionMaker(read_only=False) as session:
        session.execute(
            sa.text(
                "INSERT INTO experiments (name, workspace, lifecycle_stage) "
                "VALUES (:name, :ws, 'active')"
            ),
            {"name": "exp-in-team-a", "ws": "team-a"},
        )

    with pytest.raises(MlflowException, match="still contains") as exc:
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.RESTRICT)
    assert exc.value.error_code == "INVALID_STATE"

    # Workspace and resources should still exist
    ws = workspace_store.get_workspace("team-a")
    assert ws.name == "team-a"
    with workspace_store.ManagedSessionMaker() as session:
        row = session.execute(
            sa.text("SELECT workspace FROM experiments WHERE name = :name"),
            {"name": "exp-in-team-a"},
        ).fetchone()
        assert row[0] == "team-a"


def test_delete_workspace_restrict_allows_empty_workspace(workspace_store):
    workspace_store.create_workspace(Workspace(name="team-a", description=None))

    workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.RESTRICT)

    with pytest.raises(MlflowException, match="not found"):
        workspace_store.get_workspace("team-a")
