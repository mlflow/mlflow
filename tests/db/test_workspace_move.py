import uuid
from datetime import date
from pathlib import Path
from unittest import mock

import pytest
import sqlalchemy as sa

from mlflow.entities import ExperimentTag, TraceInfo
from mlflow.entities.model_registry import ModelVersionTag, RegisteredModelTag
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_mcp_server_link import MCPServerSpanObservation
from mlflow.entities.trace_state import TraceState
from mlflow.entities.workspace import Workspace, WorkspaceDeletionMode
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.store.db.workspace_migration import migrate_to_default_workspace
from mlflow.store.db.workspace_move import _SPEC_BY_MODEL, MoveResult, move_resources
from mlflow.store.db.workspace_utils import move_trace_mcp_server_links
from mlflow.store.model_registry.sqlalchemy_workspace_store import (
    WorkspaceAwareSqlAlchemyStore as WorkspaceAwareRegistryStore,
)
from mlflow.store.tracking.dbmodels.models import (
    SqlAssessmentDailyRollup,
    SqlSpanCostDailyRollup,
    SqlSpanMCPServerLink,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
)
from mlflow.store.workspace.sqlalchemy_store import (
    SqlAlchemyStore as WorkspaceStore,
)
from mlflow.tracking._tracking_service import utils as tracking_utils
from mlflow.utils.file_utils import local_file_uri_to_path
from mlflow.utils.mlflow_tags import MLFLOW_ARTIFACT_LOCATION
from mlflow.utils.workspace_context import WorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.store.tracking.sqlalchemy_store.conftest import (
    _create_trace,
    upsert_mcp_server_links_for_test,
)
from tests.store.tracking.sqlalchemy_store.mcp_test_utils import get_mcp_server_links_for_test


@pytest.fixture(autouse=True)
def _enable_workspaces(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")


@pytest.fixture
def tracking_store(tmp_path, db_uri, _enable_workspaces):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    try:
        yield store
    finally:
        store._dispose_engine()


@pytest.fixture
def registry_store(db_uri, _enable_workspaces):
    store = WorkspaceAwareRegistryStore(db_uri)
    try:
        yield store
    finally:
        store.engine.dispose()


@pytest.fixture
def workspace_store(db_uri, _enable_workspaces):
    store = WorkspaceStore(db_uri)
    try:
        yield store
    finally:
        store._engine.dispose()


@pytest.fixture
def engine(tracking_store):
    return tracking_store.engine


def _create_workspace(ws_store, name):
    ws_store.create_workspace(Workspace(name=name))


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def test_move_experiments_by_name(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("exp-1")
        tracking_store.create_experiment("exp-2")
        tracking_store.create_experiment("exp-3")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-1", "exp-3"],
    )

    assert result.names == ["exp-1", "exp-3"]
    assert result.row_count == 2

    with WorkspaceContext("team-a"):
        assert tracking_store.get_experiment_by_name("exp-1") is not None
        assert tracking_store.get_experiment_by_name("exp-3") is not None
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_experiment_by_name("exp-2") is not None
        assert tracking_store.get_experiment_by_name("exp-1") is None


@pytest.mark.parametrize(
    ("operation", "dry_run"),
    [
        (operation, dry_run)
        for operation in ["names", "tags", "all", "migrate"]
        for dry_run in [False, True]
    ]
    + [("set-default", False)],
)
def test_workspace_relocation_preserves_mcp_links(
    tracking_store, workspace_store, engine, operation, dry_run
):
    _create_workspace(workspace_store, "team-a")
    target = DEFAULT_WORKSPACE_NAME if operation in {"migrate", "set-default"} else "team-b"
    if target != DEFAULT_WORKSPACE_NAME:
        _create_workspace(workspace_store, target)
    experiments = {}
    for workspace, name in [
        ("team-a", "selected"),
        ("team-a", "unselected"),
        (DEFAULT_WORKSPACE_NAME, "resident"),
    ]:
        with WorkspaceContext(workspace):
            experiment_id = tracking_store.create_experiment(name)
            experiments[name] = experiment_id
            tracking_store.set_experiment_tag(experiment_id, ExperimentTag("move", name))
            _create_trace(tracking_store, name, experiment_id=experiment_id)
            upsert_mcp_server_links_for_test(
                tracking_store,
                trace_id=name,
                links=[
                    MCPServerSpanObservation("span-1", "com.example/weather", "1.0.0"),
                    MCPServerSpanObservation("span-2", "com.example/weather"),
                ],
            )
    with tracking_store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlSpanMCPServerLink).update({"created_at": 123})
        session.add(
            SqlSpanMCPServerLink(
                trace_id="selected",
                span_id="foreign-span",
                mcp_workspace="foreign",
                mcp_name="com.example/foreign",
                created_at=123,
            )
        )

    if operation == "migrate":
        migrate_to_default_workspace(engine=engine, dry_run=dry_run)
    elif operation == "set-default":
        workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)
    else:
        move_resources(
            engine=engine,
            workspace_store=workspace_store,
            source_workspace="team-a",
            target_workspace=target,
            resource_type="experiments",
            names=["selected"] if operation == "names" else None,
            tags=[("move", "selected")] if operation == "tags" else None,
            dry_run=dry_run,
        )

    for name, experiment_id in experiments.items():
        moved = (
            not dry_run
            and name != "resident"
            and (name == "selected" or operation in {"all", "migrate", "set-default"})
        )
        workspace = (
            target if moved else (DEFAULT_WORKSPACE_NAME if name == "resident" else "team-a")
        )
        with WorkspaceContext(workspace):
            expected_links = {
                (workspace, "com.example/weather", version) for version in ["1.0.0", None]
            }
            if name == "selected":
                expected_links.add(("foreign", "com.example/foreign", None))
            assert (
                set(get_mcp_server_links_for_test(tracking_store, trace_id=name)) == expected_links
            )
            traces, _ = tracking_store.search_traces(
                [experiment_id],
                filter_string="mcp_server = 'com.example/weather' AND mcp_server.version = '1.0.0'",
            )
            assert [trace.trace_id for trace in traces] == [name]
    with tracking_store.ManagedSessionMaker() as session:
        assert session.query(SqlSpanMCPServerLink).count() == 7
        assert {row.created_at for row in session.query(SqlSpanMCPServerLink)} == {123}
        assert (
            session
            .query(SqlSpanMCPServerLink)
            .filter_by(span_id="foreign-span")
            .one()
            .mcp_workspace
        ) == "foreign"


@pytest.mark.parametrize("operation", ["move", "migrate", "set-default"])
def test_workspace_relocation_rolls_back_mcp_links(
    tracking_store, workspace_store, engine, operation
):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext("team-a"):
        experiment_id = tracking_store.create_experiment("rollback")
        _create_trace(tracking_store, "rollback", experiment_id=experiment_id)
        upsert_mcp_server_links_for_test(
            tracking_store,
            trace_id="rollback",
            links=[MCPServerSpanObservation("span-1", "com.example/weather", "1.0.0")],
        )

    def move_then_fail(**kwargs):
        move_trace_mcp_server_links(**kwargs)
        raise RuntimeError("failure after moving MCP links")

    module = {
        "move": "mlflow.store.db.workspace_move",
        "migrate": "mlflow.store.db.workspace_migration",
        "set-default": "mlflow.store.workspace.sqlalchemy_store",
    }[operation]

    def relocate():
        if operation == "move":
            move_resources(
                engine=engine,
                workspace_store=workspace_store,
                source_workspace="team-a",
                target_workspace=DEFAULT_WORKSPACE_NAME,
                resource_type="experiments",
            )
        elif operation == "migrate":
            migrate_to_default_workspace(engine=engine)
        else:
            workspace_store.delete_workspace("team-a", mode=WorkspaceDeletionMode.SET_DEFAULT)

    error = MlflowException if operation == "set-default" else RuntimeError
    with mock.patch(f"{module}.move_trace_mcp_server_links", side_effect=move_then_fail) as moved:
        with pytest.raises(error, match="failure after moving MCP links"):
            relocate()
        moved.assert_called_once()

    with WorkspaceContext("team-a"):
        assert tracking_store.get_experiment(experiment_id).workspace == "team-a"
        assert get_mcp_server_links_for_test(tracking_store, trace_id="rollback") == [
            ("team-a", "com.example/weather", "1.0.0")
        ]
    assert workspace_store.get_workspace("team-a").name == "team-a"


def test_move_experiment_by_tag(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        exp_id_1 = tracking_store.create_experiment("exp-1")
        tracking_store.create_experiment("exp-2")
        tracking_store.set_experiment_tag(exp_id_1, ExperimentTag("team", "team-a"))

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        tags=[("team", "team-a")],
    )

    assert result.names == ["exp-1"]
    assert result.row_count == 1


def test_error_name_and_tag_mutually_exclusive(workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with pytest.raises(RuntimeError, match="mutually exclusive"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="experiments",
            names=["exp-1"],
            tags=[("team", "team-a")],
        )


def test_move_experiment_by_multiple_tags_and(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        exp_id_1 = tracking_store.create_experiment("exp-1")
        exp_id_2 = tracking_store.create_experiment("exp-2")
        tracking_store.set_experiment_tag(exp_id_1, ExperimentTag("team", "team-a"))
        tracking_store.set_experiment_tag(exp_id_1, ExperimentTag("env", "prod"))
        tracking_store.set_experiment_tag(exp_id_2, ExperimentTag("team", "team-a"))

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        tags=[("team", "team-a"), ("env", "prod")],
    )

    assert result.names == ["exp-1"]
    assert result.row_count == 1


def test_move_all_experiments_no_filter(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("exp-1")
        tracking_store.create_experiment("exp-2")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
    )

    assert len(result.names) >= 2
    assert "exp-1" in result.names
    assert "exp-2" in result.names
    assert result.row_count >= 2


def test_move_experiment_preserves_inherited_analytics_ownership(
    tracking_store, workspace_store, engine
):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        moved_experiment_id = int(tracking_store.create_experiment("move-exp"))
        retained_experiment_id = int(tracking_store.create_experiment("retain-exp"))

    rollup_day = date(2026, 7, 27)
    rollup_models = (
        SqlTraceMetricDailyRollup,
        SqlSpanCostDailyRollup,
        SqlAssessmentDailyRollup,
    )
    analytics_models = (*rollup_models, SqlTraceRollupRebuild)
    with engine.begin() as conn:
        for experiment_id in (moved_experiment_id, retained_experiment_id):
            values = {
                "experiment_id": experiment_id,
                "rollup_day": rollup_day,
                "metric_name": "total_cost",
                "grouping_set": "global",
                "sample_count": 1,
            }
            for model in rollup_models:
                conn.execute(model.__table__.insert().values(**values))
            conn.execute(
                SqlTraceRollupRebuild.__table__.insert().values(
                    experiment_id=experiment_id,
                    rollup_day=rollup_day,
                    rollup_family="trace_metrics",
                )
            )

    dry_run_result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["move-exp"],
        dry_run=True,
    )
    assert dry_run_result.names == ["move-exp"]
    with engine.connect() as conn:
        for model in analytics_models:
            assert (
                conn.execute(
                    sa.select(sa.func.count()).where(
                        model.experiment_id.in_([moved_experiment_id, retained_experiment_id])
                    )
                ).scalar_one()
                == 2
            )

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["move-exp"],
    )

    assert result.names == ["move-exp"]
    assert result.row_count == 1
    for workspace, expected_experiment_id in (
        ("team-a", moved_experiment_id),
        (DEFAULT_WORKSPACE_NAME, retained_experiment_id),
    ):
        with WorkspaceContext(workspace):
            with tracking_store.ManagedSessionMaker() as session:
                for model in analytics_models:
                    rows = tracking_store._get_query(session, model).all()
                    assert [row.experiment_id for row in rows] == [expected_experiment_id]


# ---------------------------------------------------------------------------
# Registered models
# ---------------------------------------------------------------------------


def test_move_model_by_tag(registry_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        registry_store.create_registered_model("model-1")
        registry_store.create_registered_model("model-2")
        registry_store.set_registered_model_tag("model-1", RegisteredModelTag("team", "team-a"))

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="registered_models",
        tags=[("team", "team-a")],
    )

    assert result.names == ["model-1"]
    assert result.row_count == 1

    with WorkspaceContext("team-a"):
        assert registry_store.get_registered_model("model-1") is not None
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert registry_store.get_registered_model("model-2") is not None


def test_move_model_cascades_to_child_tables(registry_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        registry_store.create_registered_model("model-1")
        mv1 = registry_store.create_model_version(
            "model-1", "s3://bucket/v1", run_id=uuid.uuid4().hex
        )
        registry_store.create_model_version("model-1", "s3://bucket/v2", run_id=uuid.uuid4().hex)
        registry_store.set_registered_model_tag("model-1", RegisteredModelTag("stage", "prod"))
        registry_store.set_registered_model_alias("model-1", "champion", str(mv1.version))
        registry_store.set_model_version_tag(
            "model-1", str(mv1.version), ModelVersionTag("metric", "0.95")
        )

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="registered_models",
        names=["model-1"],
    )

    assert result.names == ["model-1"]
    assert result.row_count == 1

    with WorkspaceContext("team-a"):
        rm = registry_store.get_registered_model("model-1")
        assert rm.tags == {"stage": "prod"}
        assert rm.aliases == {"champion": mv1.version}

        versions = registry_store.search_model_versions(filter_string="name='model-1'")
        assert len(versions) == 2

        mv = registry_store.get_model_version("model-1", str(mv1.version))
        assert mv.tags == {"metric": "0.95"}


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------


def test_move_skills_by_name(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("skill-1", description="desc 1")
        tracking_store.create_skill("skill-2", organization="acme", description="desc 2")
        tracking_store.create_skill("skill-3")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
        names=["skill-1", "@acme/skill-2"],
    )

    assert result.names == ["@acme/skill-2", "skill-1"]
    assert result.row_count == 2

    with WorkspaceContext("team-a"):
        s1 = tracking_store.get_skill("skill-1")
        assert s1 is not None
        assert s1.description == "desc 1"
        s2 = tracking_store.get_skill("skill-2", organization="acme")
        assert s2 is not None
        assert s2.description == "desc 2"
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("skill-1")
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("skill-2", organization="acme")
        assert tracking_store.get_skill("skill-3") is not None


def test_move_skills_all(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("s-all-1")
        tracking_store.create_skill("s-all-2", organization="org-a")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
    )

    assert result.names == ["@org-a/s-all-2", "s-all-1"]
    assert result.row_count == 2

    with WorkspaceContext("team-a"):
        assert tracking_store.get_skill("s-all-1") is not None
        assert tracking_store.get_skill("s-all-2", organization="org-a") is not None
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("s-all-1")
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("s-all-2", organization="org-a")


def test_move_skills_by_tag(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("skill-tagged")
        tracking_store.set_skill_tag("skill-tagged", "team", "ai")
        tracking_store.create_skill("skill-tagged-org", organization="acme")
        tracking_store.set_skill_tag("skill-tagged-org", "team", "ai", organization="acme")
        tracking_store.create_skill("skill-untagged")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
        tags=[("team", "ai")],
    )

    assert result.names == ["@acme/skill-tagged-org", "skill-tagged"]
    assert result.row_count == 2

    with WorkspaceContext("team-a"):
        assert tracking_store.get_skill("skill-tagged") is not None
        assert tracking_store.get_skill("skill-tagged-org", organization="acme") is not None
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_skill("skill-untagged") is not None
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("skill-tagged")
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("skill-tagged-org", organization="acme")


def test_move_skills_cascades_to_child_tables(tracking_store, workspace_store, db_uri):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("cascade-skill", description="Standalone")
        tracking_store.create_skill(
            "cascade-org-skill", organization="acme", description="Org-scoped"
        )

        tracking_store.create_skill_version(
            "cascade-skill", source_type="git", source="https://example.com/repo.git", ref="v1"
        )
        tracking_store.create_skill_version(
            "cascade-skill",
            source_type="git",
            source="https://example.com/repo.git",
            ref="v2",
        )
        tracking_store.create_skill_version(
            "cascade-org-skill",
            organization="acme",
            source_type="git",
            source="https://example.com/org-repo.git",
        )

        tracking_store.set_skill_tag("cascade-skill", "purpose", "testing")
        tracking_store.set_skill_tag(
            "cascade-org-skill", "purpose", "testing-org", organization="acme"
        )

        tracking_store.set_skill_version_tag("cascade-skill", 1, "release", "canary")
        tracking_store.set_skill_version_tag("cascade-skill", 2, "release", "stable")
        tracking_store.set_skill_version_tag(
            "cascade-org-skill", 1, "tier", "gold", organization="acme"
        )

        tracking_store.set_skill_alias("cascade-skill", "prod", 2)
        tracking_store.set_skill_alias("cascade-org-skill", "champion", 1, organization="acme")

    # Run on a fresh engine without the PRAGMA foreign_keys=ON listener to verify
    # that explicit child-table update statements work when SQLite doesn't auto-cascade.
    fresh_engine = sa.create_engine(db_uri)
    try:
        result = move_resources(
            fresh_engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            names=["cascade-skill", "@acme/cascade-org-skill"],
        )
    finally:
        fresh_engine.dispose()

    assert result.names == ["@acme/cascade-org-skill", "cascade-skill"]
    assert result.row_count == 2

    with WorkspaceContext("team-a"):
        s1 = tracking_store.get_skill("cascade-skill")
        assert s1.tags == {"purpose": "testing"}
        assert s1.aliases == {"prod": 2}

        v1 = tracking_store.get_skill_version("cascade-skill", 1)
        assert v1.source_type.value == "git"
        assert v1.source.url == "https://example.com/repo.git"
        assert v1.source.ref == "v1"
        assert v1.tags == {"release": "canary"}

        v2 = tracking_store.get_skill_version("cascade-skill", 2)
        assert v2.source_type.value == "git"
        assert v2.source.url == "https://example.com/repo.git"
        assert v2.source.ref == "v2"
        assert v2.tags == {"release": "stable"}
        assert v2.aliases == ["prod"]

        s2 = tracking_store.get_skill("cascade-org-skill", organization="acme")
        assert s2.tags == {"purpose": "testing-org"}
        assert s2.aliases == {"champion": 1}

        s2_v1 = tracking_store.get_skill_version("cascade-org-skill", 1, organization="acme")
        assert s2_v1.source_type.value == "git"
        assert s2_v1.source.url == "https://example.com/org-repo.git"
        assert s2_v1.tags == {"tier": "gold"}
        assert s2_v1.aliases == ["champion"]

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("cascade-skill")
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("cascade-org-skill", organization="acme")


@pytest.mark.parametrize("dry_run", [True, False])
def test_move_skills_blocks_mlflow_backed_skills(tracking_store, workspace_store, engine, dry_run):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("mlflow-skill")
        tracking_store.create_skill_version(
            "mlflow-skill",
            source_type="mlflow",
            source="mlflow-artifacts:/skills/mlflow-skill/token",
        )
        tracking_store.create_skill("git-skill")
        tracking_store.create_skill_version(
            "git-skill",
            source_type="git",
            source="https://example.com/git.git",
        )

    # Moving by name refuses when the skill has an MLflow-backed version
    with pytest.raises(RuntimeError, match="MLflow-backed skill versions"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            names=["mlflow-skill"],
            dry_run=dry_run,
        )

    # Moving all refuses when any skill has an MLflow-backed version
    with pytest.raises(RuntimeError, match="MLflow-backed skill versions"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            dry_run=dry_run,
        )

    # Moving only git-backed skill succeeds
    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
        names=["git-skill"],
        dry_run=dry_run,
    )
    assert result.names == ["git-skill"]

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_skill("mlflow-skill") is not None
        if not dry_run:
            with pytest.raises(MlflowException, match="not found"):
                tracking_store.get_skill("git-skill")


@pytest.mark.parametrize(
    ("bad_name", "match"),
    [
        ("@acme", r"Skill identities must be 'name' or '@organization/name'"),
        ("@acme/", r"Skill name must not be empty"),
        ("@acme/x/y", r"Invalid skill name"),
    ],
)
def test_move_skills_invalid_name(workspace_store, engine, bad_name, match):
    _create_workspace(workspace_store, "team-a")
    with pytest.raises(MlflowException, match=match):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            names=[bad_name],
        )


def test_move_skills_conflict_detection(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext("team-a"):
        tracking_store.create_skill("common-skill")
        tracking_store.create_skill("common-skill", organization="acme")

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("common-skill")
        tracking_store.create_skill("common-skill", organization="acme")
        tracking_store.create_skill("common-skill", organization="other-org")
        tracking_store.create_skill("distinct-skill")

    # Conflict on standalone skill
    with pytest.raises(RuntimeError, match="'common-skill'") as exc:
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            names=["common-skill"],
        )
    assert "'@acme/common-skill'" not in str(exc.value)

    # Conflict on org-scoped skill
    with pytest.raises(RuntimeError, match="'@acme/common-skill'") as exc:
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
            names=["@acme/common-skill"],
        )
    assert "'common-skill'" not in str(exc.value)

    # Conflict on move-all reports both conflicting skills
    with pytest.raises(RuntimeError, match="common-skill") as exc:
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="skills",
        )
    assert "'common-skill'" in str(exc.value)
    assert "'@acme/common-skill'" in str(exc.value)

    # Non-conflicting skills move successfully
    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
        names=["distinct-skill", "@other-org/common-skill"],
    )
    assert result.names == ["@other-org/common-skill", "distinct-skill"]
    assert result.row_count == 2


def test_move_skills_dry_run(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_skill("dry-skill")
        tracking_store.create_skill("dry-org-skill", organization="acme")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="skills",
        dry_run=True,
    )

    assert result.names == ["@acme/dry-org-skill", "dry-skill"]
    assert result.row_count == 2

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_skill("dry-skill") is not None
        assert tracking_store.get_skill("dry-org-skill", organization="acme") is not None
    with WorkspaceContext("team-a"):
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("dry-skill")
        with pytest.raises(MlflowException, match="not found"):
            tracking_store.get_skill("dry-org-skill", organization="acme")


# ---------------------------------------------------------------------------
# Conflict detection, dry run, and error handling
# ---------------------------------------------------------------------------


def test_conflict_detection(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("dup-exp")
    with WorkspaceContext("team-a"):
        tracking_store.create_experiment("dup-exp")

    with pytest.raises(RuntimeError, match="already exist in workspace"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="experiments",
            names=["dup-exp"],
        )

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_experiment_by_name("dup-exp") is not None


def test_dry_run_does_not_modify(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("exp-1")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-1"],
        dry_run=True,
    )

    assert result.names == ["exp-1"]
    assert result.row_count == 1

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_experiment_by_name("exp-1") is not None


def test_validation_errors(workspace_store, engine):
    with pytest.raises(MlflowException, match="not found"):
        move_resources(
            engine,
            workspace_store,
            source_workspace="nonexistent",
            target_workspace=DEFAULT_WORKSPACE_NAME,
            resource_type="experiments",
        )

    with pytest.raises(MlflowException, match="not found"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="nonexistent",
            resource_type="experiments",
        )

    with pytest.raises(RuntimeError, match="must be different"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace=DEFAULT_WORKSPACE_NAME,
            resource_type="experiments",
        )


def test_error_tag_on_unsupported_resource_type(workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with pytest.raises(RuntimeError, match="does not support tag filtering"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="webhooks",
            tags=[("team", "team-a")],
        )


def test_noop_when_nothing_matches(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("exp-1")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["nonexistent"],
    )
    assert result == MoveResult(names=[], row_count=0)

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        tags=[("team", "nonexistent")],
    )
    assert result == MoveResult(names=[], row_count=0)


# ---------------------------------------------------------------------------
# All resource types
# ---------------------------------------------------------------------------


def test_move_all_resource_types(
    tracking_store, registry_store, workspace_store, engine, monkeypatch
):
    from mlflow.entities.webhook import WebhookAction, WebhookEntity, WebhookEvent
    from mlflow.store.jobs.sqlalchemy_workspace_store import (
        WorkspaceAwareSqlAlchemyJobStore,
    )

    monkeypatch.setattr(
        "mlflow.store.model_registry.sqlalchemy_store._validate_webhook_url", lambda url: None
    )
    _create_workspace(workspace_store, "target")
    job_store = WorkspaceAwareSqlAlchemyJobStore(str(engine.url))

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.create_experiment("move-exp")
        tracking_store.create_dataset("move-ds")
        registry_store.create_registered_model("move-model")
        tracking_store.create_skill("move-skill")
        registry_store.create_webhook(
            name="move-webhook",
            url="https://example.com/hook",
            events=[WebhookEvent(WebhookEntity.MODEL_VERSION, WebhookAction.CREATED)],
        )
        job_store.create_job(job_name="move-job", params="{}")

    resource_names = {
        "experiments": "move-exp",
        "evaluation_datasets": "move-ds",
        "registered_models": "move-model",
        "skills": "move-skill",
        "webhooks": "move-webhook",
        "jobs": "move-job",
    }

    for resource_type, name in resource_names.items():
        result = move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="target",
            resource_type=resource_type,
            names=[name],
        )
        assert name in result.names, f"Expected {name!r} in moved list for {resource_type}"
        assert result.row_count >= 1, f"Expected row_count >= 1 for {resource_type}"


# ---------------------------------------------------------------------------
# Spec coverage
# ---------------------------------------------------------------------------


def test_all_workspace_root_models_have_spec():
    from mlflow.store.tracking.dbmodels.models import (
        SqlGatewayBudgetPolicy,
        SqlGatewayEndpoint,
        SqlGatewayGuardrail,
        SqlGatewayModelDefinition,
        SqlGatewaySecret,
    )
    from mlflow.store.workspace.sqlalchemy_store import _WORKSPACE_ROOT_MODELS

    # Gateway resources are intentionally excluded due to inter-table FK
    # dependencies that make moving them independently unsafe.
    _INTENTIONALLY_OMITTED = {
        SqlGatewaySecret,
        SqlGatewayEndpoint,
        SqlGatewayModelDefinition,
        SqlGatewayBudgetPolicy,
        SqlGatewayGuardrail,
    }

    missing = {
        model.__name__
        for model in _WORKSPACE_ROOT_MODELS
        if model not in _SPEC_BY_MODEL and model not in _INTENTIONALLY_OMITTED
    }
    assert not missing, (
        f"These models are in _WORKSPACE_ROOT_MODELS but have no entry in "
        f"_SPEC_BY_MODEL (mlflow/store/db/workspace_move.py): {sorted(missing)}. "
        f"Add a _ResourceSpec so move-resources can handle them, or add "
        f"to _INTENTIONALLY_OMITTED if they cannot be moved independently."
    )


# ---------------------------------------------------------------------------
# Artifact root retargeting (--artifact-policy retarget)
# ---------------------------------------------------------------------------


def _seed_experiment_with_artifacts(tracking_store, name):
    """Create an experiment in the default workspace with a run artifact file, a
    logged model and a trace, so tests can verify what retargeting changes and
    what it leaves untouched.
    """
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        exp_id = tracking_store.create_experiment(name)
        run = tracking_store.create_run(exp_id, user_id="u", start_time=0, tags=[], run_name="run")
        run_dir = Path(local_file_uri_to_path(run.info.artifact_uri))
        run_dir.mkdir(parents=True)
        (run_dir / "model.txt").write_text("weights")
        model = tracking_store.create_logged_model(experiment_id=exp_id)
        trace_info = TraceInfo(
            trace_id=f"tr-{uuid.uuid4().hex}",
            trace_location=TraceLocation.from_experiment_id(exp_id),
            request_time=1_000,
            execution_duration=2_000,
            state=TraceState.OK,
        )
        tracking_store.start_trace(trace_info)
    return exp_id, run, model, trace_info


def test_move_experiments_artifact_policy_retarget(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    exp_id, run, model, trace_info = _seed_experiment_with_artifacts(tracking_store, "exp-rt")
    server_root = tracking_store.artifact_root_uri
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        old_location = tracking_store.get_experiment(exp_id).artifact_location

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-rt"],
        artifact_policy="retarget",
        default_artifact_root=server_root,
    )

    assert result.retarget_root == f"{server_root}/workspaces/team-a"
    new_location = f"{server_root}/workspaces/team-a/{exp_id}"

    with WorkspaceContext("team-a"):
        experiment = tracking_store.get_experiment(exp_id)
        assert experiment.artifact_location == new_location

        # Everything already logged keeps its absolute URIs and stays readable.
        moved_run = tracking_store.get_run(run.info.run_id)
        assert moved_run.info.artifact_uri == run.info.artifact_uri
        old_file = Path(local_file_uri_to_path(moved_run.info.artifact_uri)) / "model.txt"
        assert old_file.read_text() == "weights"
        moved_model = tracking_store.get_logged_model(model.model_id)
        assert moved_model.artifact_location == model.artifact_location
        moved_trace = tracking_store.get_trace_info(trace_info.trace_id)
        assert moved_trace.tags[MLFLOW_ARTIFACT_LOCATION].startswith(old_location)

        # New runs land under the retargeted root.
        new_run = tracking_store.create_run(
            exp_id, user_id="u", start_time=0, tags=[], run_name="run2"
        )
        assert new_run.info.artifact_uri.startswith(new_location)


def test_move_experiments_artifact_policy_preserve_leaves_uris(
    tracking_store, workspace_store, engine
):
    _create_workspace(workspace_store, "team-a")
    exp_id, run, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-keep")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        old_location = tracking_store.get_experiment(exp_id).artifact_location

    move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-keep"],
    )

    with WorkspaceContext("team-a"):
        assert tracking_store.get_experiment(exp_id).artifact_location == old_location
        assert tracking_store.get_run(run.info.run_id).info.artifact_uri == run.info.artifact_uri


def test_move_retarget_dry_run_makes_no_changes(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-dry")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        old_location = tracking_store.get_experiment(exp_id).artifact_location

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-dry"],
        dry_run=True,
        artifact_policy="retarget",
        default_artifact_root=tracking_store.artifact_root_uri,
    )

    assert result.retarget_root is not None
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_experiment_by_name("exp-dry") is not None
        assert tracking_store.get_experiment(exp_id).artifact_location == old_location


def test_move_retarget_overrides_custom_artifact_locations(tracking_store, workspace_store, engine):
    # Experiment-level artifact roots cannot be set while workspaces are enabled, so
    # a custom location can only predate workspaces and is repointed like any other.
    _create_workspace(workspace_store, "team-a")
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-custom")
    server_root = tracking_store.artifact_root_uri
    experiments_table = sa.Table("experiments", sa.MetaData(), autoload_with=engine)
    with engine.begin() as conn:
        conn.execute(
            experiments_table
            .update()
            .where(experiments_table.c.experiment_id == int(exp_id))
            .values(artifact_location="s3://custom-bucket/some/path")
        )

    move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        names=["exp-custom"],
        artifact_policy="retarget",
        default_artifact_root=server_root,
    )

    with WorkspaceContext("team-a"):
        location = tracking_store.get_experiment(exp_id).artifact_location
        assert location == f"{server_root}/workspaces/team-a/{exp_id}"


def test_move_retarget_errors_without_artifact_root(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    _seed_experiment_with_artifacts(tracking_store, "exp-noroot")

    with pytest.raises(RuntimeError, match="Cannot determine the artifact root"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="experiments",
            names=["exp-noroot"],
            artifact_policy="retarget",
        )

    # The root is resolved before any writes, so nothing moved.
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert tracking_store.get_experiment_by_name("exp-noroot") is not None


def test_move_retarget_rejected_for_non_experiments(engine, workspace_store):
    _create_workspace(workspace_store, "team-a")
    with pytest.raises(RuntimeError, match="only supported for --resource-type experiments"):
        move_resources(
            engine,
            workspace_store,
            source_workspace=DEFAULT_WORKSPACE_NAME,
            target_workspace="team-a",
            resource_type="registered_models",
            artifact_policy="retarget",
            default_artifact_root="s3://root",
        )


def test_move_retarget_uses_workspace_artifact_root(
    tracking_store, workspace_store, engine, tmp_path
):
    workspace_root = (tmp_path / "team-b-root").as_uri()
    workspace_store.create_workspace(Workspace(name="team-b", default_artifact_root=workspace_root))
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-wsroot")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-b",
        resource_type="experiments",
        names=["exp-wsroot"],
        artifact_policy="retarget",
        default_artifact_root=tracking_store.artifact_root_uri,
    )

    # A workspace-level artifact root is used as is, without the workspaces/<name> suffix.
    assert result.retarget_root == workspace_root
    with WorkspaceContext("team-b"):
        location = tracking_store.get_experiment(exp_id).artifact_location
        assert location == f"{workspace_root}/{exp_id}"


def test_move_retarget_with_tag_filter(tracking_store, workspace_store, engine):
    # The tag subquery in the name filter is scoped to the source workspace, so
    # the retarget must resolve the matched experiments before the workspace flip.
    _create_workspace(workspace_store, "team-a")
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-tagged")
    server_root = tracking_store.artifact_root_uri
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        tracking_store.set_experiment_tag(exp_id, ExperimentTag("team", "team-a"))
        untagged_id = tracking_store.create_experiment("exp-untagged")

    result = move_resources(
        engine,
        workspace_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-a",
        resource_type="experiments",
        tags=[("team", "team-a")],
        artifact_policy="retarget",
        default_artifact_root=server_root,
    )

    assert result.names == ["exp-tagged"]
    with WorkspaceContext("team-a"):
        location = tracking_store.get_experiment(exp_id).artifact_location
        assert location == f"{server_root}/workspaces/team-a/{exp_id}"
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        untagged = tracking_store.get_experiment(untagged_id)
        assert "/workspaces/team-a/" not in untagged.artifact_location


def test_move_validates_and_resolves_through_workspace_provider(
    tracking_store, workspace_store, engine, tmp_path
):
    # The workspace provider is not necessarily backed by the tracking database.
    # Validation and root resolution must go through the provider, so the move
    # works even when the tracking database's workspaces table has no rows.
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-ext")
    server_root = tracking_store.artifact_root_uri

    provider_store = WorkspaceStore(f"sqlite:///{tmp_path / 'workspaces.db'}")
    _create_workspace(provider_store, "team-ext")
    workspaces_table = sa.Table("workspaces", sa.MetaData(), autoload_with=engine)
    with engine.begin() as conn:
        conn.execute(workspaces_table.delete())

    result = move_resources(
        engine,
        provider_store,
        source_workspace=DEFAULT_WORKSPACE_NAME,
        target_workspace="team-ext",
        resource_type="experiments",
        names=["exp-ext"],
        artifact_policy="retarget",
        default_artifact_root=server_root,
    )

    assert result.names == ["exp-ext"]
    assert result.retarget_root == f"{server_root}/workspaces/team-ext"
    experiments_table = sa.Table("experiments", sa.MetaData(), autoload_with=engine)
    with engine.connect() as conn:
        row = conn.execute(
            sa.select(experiments_table.c.workspace, experiments_table.c.artifact_location).where(
                experiments_table.c.experiment_id == int(exp_id)
            )
        ).one()
    assert row == ("team-ext", f"{server_root}/workspaces/team-ext/{exp_id}")


def test_move_retarget_failure_rolls_back_move(tracking_store, workspace_store, engine):
    _create_workspace(workspace_store, "team-a")
    exp_id, _, _, _ = _seed_experiment_with_artifacts(tracking_store, "exp-fail")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        old_location = tracking_store.get_experiment(exp_id).artifact_location

    # Fail the workspace flip, which runs after the artifact location update,
    # to verify both writes share the move transaction.
    executed: list[str] = []
    original_execute = sa.engine.Connection.execute

    def failing_execute(self, statement, *args, **kwargs):
        compiled = str(statement)
        executed.append(compiled)
        if "SET workspace=" in compiled:
            raise RuntimeError("boom")
        return original_execute(self, statement, *args, **kwargs)

    with mock.patch.object(sa.engine.Connection, "execute", failing_execute):
        with pytest.raises(RuntimeError, match="boom"):
            move_resources(
                engine,
                workspace_store,
                source_workspace=DEFAULT_WORKSPACE_NAME,
                target_workspace="team-a",
                resource_type="experiments",
                names=["exp-fail"],
                artifact_policy="retarget",
                default_artifact_root=tracking_store.artifact_root_uri,
            )

    assert any("SET artifact_location=" in statement for statement in executed)
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        experiment = tracking_store.get_experiment(exp_id)
        assert experiment.artifact_location == old_location
