import json
import math
import time
import uuid
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

from mlflow.entities import (
    AssessmentSource,
    Dataset,
    DatasetInput,
    Expectation,
    Experiment,
    ExperimentTag,
    Feedback,
    GatewayEndpointModelConfig,
    GatewayModelLinkageType,
    GatewayResourceType,
    GuardrailAction,
    GuardrailStage,
    InputTag,
    IssueStatus,
    LoggedModelParameter,
    LoggedModelStatus,
    LoggedModelTag,
    Metric,
    Param,
    RunStatus,
    RunTag,
    TraceInfo,
    ViewType,
)
from mlflow.entities.entity_type import EntityAssociationType
from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
)
from mlflow.entities.lifecycle_stage import LifecycleStage
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_mcp_server_link import MCPServerSpanObservation
from mlflow.entities.trace_metrics import AggregationType, MetricAggregation, MetricViewType
from mlflow.entities.trace_state import TraceState
from mlflow.entities.workspace import TraceArchivalConfig
from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_SQL_TRACE_ROLLUPS_ENABLED,
    MLFLOW_TRACE_ARCHIVAL_CONFIG,
)
from mlflow.exceptions import MlflowException
from mlflow.genai import scorer as scorer_decorator
from mlflow.store.db.trace_rollups import run_sql_trace_rollups
from mlflow.store.tracing.sqlalchemy_store import SqlAlchemyTraceStore
from mlflow.store.tracking.dbmodels.models import (
    SqlAssessmentDailyRollup,
    SqlEntityAssociation,
    SqlExperiment,
    SqlSkill,
    SqlSkillAlias,
    SqlSkillTag,
    SqlSkillVersion,
    SqlSkillVersionTag,
    SqlSpanCostDailyRollup,
    SqlSpanMCPServerLink,
    SqlTraceInfo,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
    SqlTraceTag,
)
from mlflow.store.tracking.gateway.config_resolver import (
    get_endpoint_config,
    get_resource_endpoint_configs,
)
from mlflow.store.tracking.scorer_list_scope import ScorerListScope
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.store.workspace.abstract_store import ResolvedTraceArchivalConfig
from mlflow.tracing.constant import (
    SpanAttributeKey,
    TraceMetadataKey,
    TraceMetricDimensionKey,
    TraceMetricKey,
)
from mlflow.tracing.utils import generate_request_id_v2
from mlflow.tracking._tracking_service import utils as tracking_utils
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.utils.mlflow_tags import MLFLOW_DATASET_CONTEXT
from mlflow.utils.uri import append_to_uri_path
from mlflow.utils.workspace_context import WorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.store.tracking.sqlalchemy_store.conftest import (
    IS_MSSQL,
    _create_trace,
    create_test_span,
    upsert_mcp_server_links_for_test,
)
from tests.store.tracking.sqlalchemy_store.mcp_test_utils import get_mcp_server_links_for_test
from tests.store.tracking.sqlalchemy_store.test_sqlalchemy_store_scorers import (
    _gateway_model_scorer_json,
    _mock_gateway_endpoint,
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def test_scorer_scope_direct_workspace_isolation(workspace_tracking_store):
    store = workspace_tracking_store
    with WorkspaceContext("scope-a"):
        a = store.create_experiment("same")
        store.register_scorer(a, "same", "{}")
    with WorkspaceContext("scope-b"):
        b = store.create_experiment("same")
        store.register_scorer(b, "same", "{}")
        deleted = store.create_experiment("deleted")
        store.register_scorer(deleted, "same", "{}")
        store.delete_experiment(deleted)
        scope = ScorerListScope(experiment_ids=None)
        assert [
            (s.experiment_id, s.scorer_name)
            for s in store.list_scorers_across_experiments(
                [a, b, deleted, "999999"], scorer_scope=scope
            )
        ] == [(b, "same")]
        assert [s.experiment_id for s in store.list_scorers(b, scorer_scope=scope)] == [b]
        with pytest.raises(MlflowException, match="No Experiment"):
            store.list_scorers(a, scorer_scope=scope)
    with WorkspaceContext("scope-a"):
        assert [
            s.experiment_id
            for s in store.list_scorers_across_experiments([a, b], scorer_scope=scope)
        ] == [a]


def _create_run(
    store: SqlAlchemyStore,
    workspace: str,
    experiment_name: str,
    run_name: str,
    user: str = "user",
):
    with WorkspaceContext(workspace):
        exp_id = store.create_experiment(experiment_name)
        run = store.create_run(
            exp_id,
            user_id=user,
            start_time=_now_ms(),
            tags=[],
            run_name=run_name,
        )
    return exp_id, run


@pytest.fixture
def workspace_tracking_store(tmp_path, db_uri, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    store.tracking_uri = db_uri
    store.artifact_root_uri = artifact_dir.as_uri()
    try:
        yield store
    finally:
        store._dispose_engine()


def test_sqlalchemy_store_returns_workspace_aware_when_enabled(tmp_path, db_uri, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    try:
        assert isinstance(store, WorkspaceAwareSqlAlchemyStore)
        assert store.supports_workspaces is True
        assert store.supports_trace_archival is True
    finally:
        store._dispose_engine()


def test_sqlalchemy_store_is_single_tenant_when_disabled(tmp_path, db_uri, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    try:
        assert not isinstance(store, WorkspaceAwareSqlAlchemyStore)
        assert store.supports_workspaces is False
        assert store.supports_trace_archival is True
    finally:
        store._dispose_engine()


@pytest.mark.parametrize(
    "model",
    [
        SqlTraceMetricDailyRollup,
        SqlSpanCostDailyRollup,
        SqlAssessmentDailyRollup,
        SqlTraceRollupRebuild,
    ],
)
def test_trace_rollup_models_are_workspace_scoped(workspace_tracking_store, model):
    experiment_ids = {}
    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            experiment_ids[workspace] = int(
                workspace_tracking_store.create_experiment(f"{workspace}-experiment")
            )

    def create_row(experiment_id):
        values = {
            "experiment_id": experiment_id,
            "rollup_day": date(2026, 1, 1),
        }
        if model is SqlTraceRollupRebuild:
            values["rollup_family"] = "trace_metrics"
        else:
            values.update(metric_name="total_tokens", grouping_set="global", sample_count=1)
        return model(**values)

    with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
        session.add_all(create_row(experiment_id) for experiment_id in experiment_ids.values())

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            with workspace_tracking_store.ManagedSessionMaker() as session:
                rows = workspace_tracking_store._get_query(session, model).all()
                assert [row.experiment_id for row in rows] == [experiment_ids[workspace]]


def test_trace_rollup_invalidation_is_workspace_scoped(workspace_tracking_store, monkeypatch):
    monkeypatch.setenv(MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.name, "true")
    experiment_ids = {}
    for workspace in ("team-rollup-a", "team-rollup-b"):
        with WorkspaceContext(workspace):
            experiment_id = workspace_tracking_store.create_experiment(f"{workspace}-experiment")
            experiment_ids[workspace] = int(experiment_id)
            _create_trace(
                workspace_tracking_store,
                f"trace-{workspace}",
                experiment_id,
                request_time=1_700_000_000_000,
            )

    for workspace in ("team-rollup-a", "team-rollup-b"):
        with WorkspaceContext(workspace):
            with workspace_tracking_store.ManagedSessionMaker() as session:
                entries = workspace_tracking_store._get_query(session, SqlTraceRollupRebuild).all()
                assert {entry.experiment_id for entry in entries} == {experiment_ids[workspace]}
                assert {entry.rollup_family for entry in entries} == {
                    "trace_metric",
                    "assessment",
                }


def test_query_trace_metrics_by_gateway_caller_is_workspace_scoped(workspace_tracking_store):
    experiment_ids = {}
    for workspace, caller in (("team-gateway-a", "judge"), ("team-gateway-b", "simulator")):
        with WorkspaceContext(workspace):
            experiment_id = workspace_tracking_store.create_experiment(f"{workspace}-experiment")
            experiment_ids[workspace] = experiment_id
            _create_trace(
                workspace_tracking_store,
                f"trace-{workspace}",
                experiment_id,
                trace_metadata={TraceMetadataKey.GATEWAY_CALLER: caller},
            )

    for workspace, caller in (("team-gateway-a", "judge"), ("team-gateway-b", "simulator")):
        with WorkspaceContext(workspace):
            result = workspace_tracking_store.query_trace_metrics(
                experiment_ids=list(experiment_ids.values()),
                view_type=MetricViewType.TRACES,
                metric_name=TraceMetricKey.TRACE_COUNT,
                aggregations=[MetricAggregation(AggregationType.COUNT)],
                dimensions=[TraceMetricDimensionKey.GATEWAY_CALLER],
            )
            assert [(dp.dimensions, dp.values) for dp in result] == [
                ({TraceMetricDimensionKey.GATEWAY_CALLER: caller}, {"COUNT": 1})
            ]


def test_query_trace_metrics_serves_rollups_only_for_active_workspace(
    workspace_tracking_store, monkeypatch
):
    day_start_ms = 20_000 * 86_400_000
    experiment_ids = {}
    for workspace in ("team-query-a", "team-query-b"):
        with WorkspaceContext(workspace):
            experiment_id = workspace_tracking_store.create_experiment(f"{workspace}-experiment")
            experiment_ids[workspace] = experiment_id
            _create_trace(
                workspace_tracking_store,
                f"trace-{workspace}",
                experiment_id,
                request_time=day_start_ms + 1_000,
                execution_duration=100,
            )

    run_sql_trace_rollups(
        workspace_tracking_store.engine,
        now_ms=day_start_ms + 10 * 86_400_000,
    )

    # Give each workspace's completed rollup a distinct value so the assertion proves both that
    # the rollup path was used and that a requested experiment from another workspace was ignored.
    expected_counts = {"team-query-a": 11, "team-query-b": 22}
    with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
        for workspace, expected_count in expected_counts.items():
            session.query(SqlTraceMetricDailyRollup).filter_by(
                experiment_id=int(experiment_ids[workspace]),
                metric_name=TraceMetricKey.TRACE_COUNT,
                grouping_set="global",
            ).update({"sample_count": expected_count})

    monkeypatch.setenv(MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.name, "true")
    all_experiment_ids = list(experiment_ids.values())
    for workspace, expected_count in expected_counts.items():
        with WorkspaceContext(workspace):
            result = workspace_tracking_store.query_trace_metrics(
                experiment_ids=all_experiment_ids,
                view_type=MetricViewType.TRACES,
                metric_name=TraceMetricKey.TRACE_COUNT,
                aggregations=[MetricAggregation(AggregationType.COUNT)],
                time_interval_seconds=86_400,
                start_time_ms=day_start_ms,
                end_time_ms=day_start_ms + 86_400_000 - 1,
            )
            assert len(result) == 1
            assert result[0].values == {"COUNT": expected_count}

            other_workspace = next(name for name in expected_counts if name != workspace)
            assert (
                workspace_tracking_store.query_trace_metrics(
                    experiment_ids=[experiment_ids[other_workspace]],
                    view_type=MetricViewType.TRACES,
                    metric_name=TraceMetricKey.TRACE_COUNT,
                    aggregations=[MetricAggregation(AggregationType.COUNT)],
                    time_interval_seconds=86_400,
                    start_time_ms=day_start_ms,
                    end_time_ms=day_start_ms + 86_400_000 - 1,
                )
                == []
            )


def test_experiments_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("exp-in-a")
        duplicate_a_id = workspace_tracking_store.create_experiment("shared-name")

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("exp-in-b")
        duplicate_b_id = workspace_tracking_store.create_experiment("shared-name")

    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.get_experiment(exp_a_id)
        assert exp_a.name == "exp-in-a"
        assert exp_a.workspace == "team-a"
        exp_a_proto = exp_a.to_proto()
        assert exp_a_proto.HasField("workspace")
        assert exp_a_proto.workspace == "team-a"

        experiments = workspace_tracking_store.search_experiments(ViewType.ACTIVE_ONLY)
        assert {exp.name for exp in experiments} == {"exp-in-a", "shared-name"}

        assert workspace_tracking_store.get_experiment_by_name("exp-in-b") is None
        with pytest.raises(
            MlflowException, match=f"No Experiment with id={exp_b_id} exists"
        ) as excinfo:
            workspace_tracking_store.get_experiment(exp_b_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        duplicate_a = workspace_tracking_store.get_experiment(duplicate_a_id)
        assert duplicate_a.name == "shared-name"
        assert duplicate_a.workspace == "team-a"

    with WorkspaceContext("team-b"):
        experiments = workspace_tracking_store.search_experiments(ViewType.ACTIVE_ONLY)
        assert {exp.name for exp in experiments} == {"exp-in-b", "shared-name"}
        assert workspace_tracking_store.get_experiment_by_name("exp-in-a") is None
        duplicate_b = workspace_tracking_store.get_experiment(duplicate_b_id)
        assert duplicate_b.name == "shared-name"
        assert duplicate_b.workspace == "team-b"


def test_runs_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("exp-a")
        run_a = workspace_tracking_store.create_run(
            exp_a_id,
            user_id="alice",
            start_time=_now_ms(),
            tags=[],
            run_name="run-a",
        )

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("exp-b")
        run_b = workspace_tracking_store.create_run(
            exp_b_id,
            user_id="bob",
            start_time=_now_ms(),
            tags=[],
            run_name="run-b",
        )

        with pytest.raises(
            MlflowException, match=f"No Experiment with id={exp_a_id} exists"
        ) as excinfo:
            workspace_tracking_store.create_run(
                exp_a_id,
                user_id="bob",
                start_time=_now_ms(),
                tags=[],
                run_name=None,
            )
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        with pytest.raises(
            MlflowException, match=f"Run with id={run_a.info.run_id} not found"
        ) as excinfo:
            workspace_tracking_store.get_run(run_a.info.run_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        runs_b = workspace_tracking_store.search_runs([exp_b_id], None, ViewType.ALL)
        assert {run.info.run_id for run in runs_b} == {run_b.info.run_id}

        runs_from_other_workspace = workspace_tracking_store.search_runs(
            [exp_a_id], None, ViewType.ALL
        )
        assert runs_from_other_workspace == []

    with WorkspaceContext("team-a"):
        fetched = workspace_tracking_store.get_run(run_a.info.run_id)
        assert fetched.info.experiment_id == exp_a_id


def test_search_datasets_is_workspace_scoped(workspace_tracking_store):
    exp_a_id, run_a = _create_run(workspace_tracking_store, "team-a", "exp-a", "run-a")
    exp_b_id, run_b = _create_run(workspace_tracking_store, "team-b", "exp-b", "run-b")

    dataset_a = Dataset(
        name="dataset-a",
        digest="digest-a",
        source_type="delta",
        source="source-a",
    )
    dataset_b = Dataset(
        name="dataset-b",
        digest="digest-b",
        source_type="delta",
        source="source-b",
    )

    with WorkspaceContext("team-a"):
        workspace_tracking_store.log_inputs(
            run_a.info.run_id,
            [DatasetInput(dataset_a, [InputTag(MLFLOW_DATASET_CONTEXT, "train")])],
        )

    with WorkspaceContext("team-b"):
        workspace_tracking_store.log_inputs(
            run_b.info.run_id,
            [DatasetInput(dataset_b, [InputTag(MLFLOW_DATASET_CONTEXT, "train")])],
        )

        summaries = workspace_tracking_store._search_datasets([exp_b_id, exp_a_id])
        assert {
            (summary.experiment_id, summary.name, summary.digest, summary.context)
            for summary in summaries
        } == {(str(exp_b_id), dataset_b.name, dataset_b.digest, "train")}

        assert workspace_tracking_store._search_datasets([exp_a_id]) == []

    with WorkspaceContext("team-a"):
        summaries = workspace_tracking_store._search_datasets([exp_a_id, exp_b_id])
        assert {
            (summary.experiment_id, summary.name, summary.digest, summary.context)
            for summary in summaries
        } == {(str(exp_a_id), dataset_a.name, dataset_a.digest, "train")}

        assert workspace_tracking_store._search_datasets([exp_b_id]) == []


def test_search_runs_datasets_in_clause_is_workspace_scoped(workspace_tracking_store):
    exp_a_id, run_a = _create_run(workspace_tracking_store, "team-a", "exp-ds-a", "run-ds-a")
    exp_b_id, run_b = _create_run(workspace_tracking_store, "team-b", "exp-ds-b", "run-ds-b")

    dataset_a = Dataset(
        name="123",
        digest="06409663",
        source_type="delta",
        source="source-a",
    )
    dataset_b = Dataset(
        name="MyDataset",
        digest="A1B2C3D4",
        source_type="delta",
        source="source-b",
    )

    with WorkspaceContext("team-a"):
        workspace_tracking_store.log_inputs(
            run_a.info.run_id,
            [DatasetInput(dataset_a, [InputTag(MLFLOW_DATASET_CONTEXT, "2024")])],
        )

    with WorkspaceContext("team-b"):
        workspace_tracking_store.log_inputs(
            run_b.info.run_id,
            [DatasetInput(dataset_b, [InputTag(MLFLOW_DATASET_CONTEXT, "Train")])],
        )

    with WorkspaceContext("team-a"):
        result = workspace_tracking_store.search_runs(
            [exp_a_id],
            filter_string="datasets.digest IN ('06409663')",
            run_view_type=ViewType.ACTIVE_ONLY,
        )
        assert {r.info.run_id for r in result} == {run_a.info.run_id}

        result = workspace_tracking_store.search_runs(
            [exp_a_id],
            filter_string="datasets.digest IN ('A1B2C3D4')",
            run_view_type=ViewType.ACTIVE_ONLY,
        )
        assert result == []

    with WorkspaceContext("team-b"):
        result = workspace_tracking_store.search_runs(
            [exp_b_id],
            filter_string="datasets.context IN ('Train')",
            run_view_type=ViewType.ACTIVE_ONLY,
        )
        assert {r.info.run_id for r in result} == {run_b.info.run_id}

        result = workspace_tracking_store.search_runs(
            [exp_b_id],
            filter_string="datasets.context IN ('2024')",
            run_view_type=ViewType.ACTIVE_ONLY,
        )
        assert result == []


def test_search_evaluation_datasets_name_in_is_workspace_scoped(workspace_tracking_store):
    datasets = {}
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            datasets[workspace] = workspace_tracking_store.create_dataset(name="shared-name")
            workspace_tracking_store.create_dataset(name="other-name")

    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            results = workspace_tracking_store.search_datasets(
                filter_string="name IN ('shared-name', 'missing')", max_results=1
            )
            assert [dataset.dataset_id for dataset in results] == [datasets[workspace].dataset_id]
            assert results.token is None


def test_search_evaluation_datasets_allowed_experiment_ids_is_workspace_scoped(
    workspace_tracking_store,
):
    with WorkspaceContext("team-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-b")
        workspace_tracking_store.create_dataset(name="other", experiment_ids=[exp_b])

    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-a")
        private_a = workspace_tracking_store.create_experiment("private-a")
        workspace_tracking_store.create_dataset(name="shared", experiment_ids=[exp_a])
        workspace_tracking_store.create_dataset(name="linked", experiment_ids=[exp_a, private_a])
        # The store does not check that an experiment belongs to the active workspace.
        foreign = workspace_tracking_store.create_dataset(
            name="foreign-link", experiment_ids=[exp_a, exp_b]
        )
        assert workspace_tracking_store.get_dataset_experiment_ids(foreign.dataset_id) == [exp_a]

        # Like get_dataset_experiment_ids, neither call sees the link to another workspace's
        # experiment, so it is not reported and does not have to be allowed.
        assert set(workspace_tracking_store.search_dataset_experiment_ids([exp_a])) == {
            exp_a,
            private_a,
        }
        search_args = {
            "experiment_ids": [exp_a],
            "max_results": 1,
            "order_by": ["name ASC"],
            "allowed_experiment_ids": [exp_a],
        }
        page1 = workspace_tracking_store.search_datasets(**search_args)
        assert [dataset.name for dataset in page1] == ["foreign-link"]
        page2 = workspace_tracking_store.search_datasets(**search_args, page_token=page1.token)
        assert [dataset.name for dataset in page2] == ["shared"]
        assert page2.token is None

    with WorkspaceContext("team-b"):
        assert workspace_tracking_store.search_dataset_experiment_ids([exp_b]) == [exp_b]
        results = workspace_tracking_store.search_datasets(
            experiment_ids=[exp_b], allowed_experiment_ids=[exp_b]
        )
        assert [dataset.name for dataset in results] == ["other"]
        # Experiments of another workspace are not a search scope here.
        assert workspace_tracking_store.search_dataset_experiment_ids([exp_a]) == []


@pytest.mark.parametrize("comparator", ["=", "!=", "LIKE", "ILIKE"])
@pytest.mark.parametrize("names", ["('dataset-a')", "('dataset-a', 'dataset-b')"])
def test_search_evaluation_datasets_name_list_requires_in(
    workspace_tracking_store, comparator, names
):
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            with pytest.raises(
                MlflowException,
                match="List values for 'name' are only supported with the IN comparator",
                check=lambda e: e.error_code == "INVALID_PARAMETER_VALUE",
            ):
                workspace_tracking_store.search_datasets(filter_string=f"name {comparator} {names}")


def test_search_datasets_public_api_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("search-exp-a")
        dataset_a = workspace_tracking_store.create_dataset(
            name="dataset-a", experiment_ids=[exp_a_id]
        )
        workspace_tracking_store.upsert_dataset_records(
            dataset_a.dataset_id,
            [{"inputs": {"x": 1}, "outputs": {"y": "a"}}],
        )

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("search-exp-b")
        dataset_b = workspace_tracking_store.create_dataset(
            name="dataset-b", experiment_ids=[exp_b_id]
        )
        workspace_tracking_store.upsert_dataset_records(
            dataset_b.dataset_id,
            [{"inputs": {"x": 2}, "outputs": {"y": "b"}}],
        )

    with WorkspaceContext("team-a"):
        results = workspace_tracking_store.search_datasets()
        assert {d.name for d in results} == {"dataset-a"}

        results = workspace_tracking_store.search_datasets(experiment_ids=[exp_a_id, exp_b_id])
        assert {d.name for d in results} == {"dataset-a"}

        records, _ = workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert len(records) == 1
        assert records[0].inputs == {"x": 1}
        assert records[0].outputs == {"y": "a"}

    with WorkspaceContext("team-b"):
        results = workspace_tracking_store.search_datasets()
        assert {d.name for d in results} == {"dataset-b"}

        results = workspace_tracking_store.search_datasets(experiment_ids=[exp_a_id])
        assert results == []

        records, _ = workspace_tracking_store._load_dataset_records(dataset_b.dataset_id)
        assert len(records) == 1
        assert records[0].inputs == {"x": 2}
        assert records[0].outputs == {"y": "b"}


def test_entity_associations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("assoc-exp-a")
        dataset = workspace_tracking_store.create_dataset(
            name="dataset-a",
            experiment_ids=[exp_a_id],
        )

    with WorkspaceContext("team-a"):
        forward = workspace_tracking_store.search_entities_by_source(
            source_ids=dataset.dataset_id,
            source_type=EntityAssociationType.EVALUATION_DATASET,
            destination_type=EntityAssociationType.EXPERIMENT,
        )
        assert forward.to_list() == [exp_a_id]

    with WorkspaceContext("team-b"):
        forward = workspace_tracking_store.search_entities_by_source(
            source_ids=dataset.dataset_id,
            source_type=EntityAssociationType.EVALUATION_DATASET,
            destination_type=EntityAssociationType.EXPERIMENT,
        )
        assert forward.to_list() == []

        reverse = workspace_tracking_store.search_entities_by_destination(
            destination_ids=exp_a_id,
            destination_type=EntityAssociationType.EXPERIMENT,
            source_type=EntityAssociationType.EVALUATION_DATASET,
        )
        assert reverse.to_list() == []


def test_artifact_locations_are_scoped_to_workspace(workspace_tracking_store):
    with WorkspaceContext("team-alpha"):
        exp_id = workspace_tracking_store.create_experiment("alpha-exp")
        experiment = workspace_tracking_store.get_experiment(exp_id)
        assert "/workspaces/team-alpha/" in experiment.artifact_location

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        default_exp_id = workspace_tracking_store.create_experiment("default-exp")
        default_experiment = workspace_tracking_store.get_experiment(default_exp_id)
        assert f"/workspaces/{DEFAULT_WORKSPACE_NAME}/" in default_experiment.artifact_location


def test_serving_artifacts_auto_scopes_workspace_paths(workspace_tracking_store, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, raising=False)
    monkeypatch.setenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", "true")
    workspace_tracking_store.artifact_root_uri = "mlflow-artifacts:/artifacts"

    calls = []

    class TrackingProvider:
        def resolve_artifact_root(self, default_root, workspace_name):
            calls.append((default_root, workspace_name))
            return default_root, True

    provider = TrackingProvider()
    monkeypatch.setattr(
        WorkspaceAwareSqlAlchemyStore,
        "_get_workspace_provider_instance",
        lambda self, provider=provider: provider,
    )

    with WorkspaceContext("team-prefix"):
        exp_id = workspace_tracking_store.create_experiment("auto-scoped")
        experiment = workspace_tracking_store.get_experiment(exp_id)
        assert f"/workspaces/team-prefix/{exp_id}" in experiment.artifact_location

    assert calls == [("mlflow-artifacts:/artifacts", "team-prefix")]


def test_serving_artifacts_allows_pre_scoped_roots(workspace_tracking_store, monkeypatch, tmp_path):
    monkeypatch.delenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", raising=False)
    workspace_tracking_store.artifact_root_uri = "mlflow-artifacts:/artifacts"

    archive_path = tmp_path / "archive"
    archive_path.mkdir()
    config_path = tmp_path / "trace-archival.yaml"
    config_path.write_text(
        "\n".join([
            "trace_archival:",
            "  enabled: true",
            f"  location: {archive_path.as_uri()}",
            "  retention: 30d",
        ])
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, str(config_path))
    trace_archival_config_calls = []

    class PrefixedProvider:
        def __init__(self, store):
            self.store = store

        def resolve_artifact_root(self, artifact_root, workspace_name):
            scoped = append_to_uri_path(artifact_root, f"workspaces/{workspace_name}")
            return scoped, False

        def resolve_trace_archival_config(
            self, default_root: str, default_retention: str, workspace_name: str
        ) -> ResolvedTraceArchivalConfig:
            trace_archival_config_calls.append((default_root, default_retention, workspace_name))
            return ResolvedTraceArchivalConfig(
                config=TraceArchivalConfig(location=default_root, retention=default_retention),
                append_workspace_prefix=True,
            )

    provider = PrefixedProvider(workspace_tracking_store)
    monkeypatch.setattr(
        WorkspaceAwareSqlAlchemyStore,
        "_get_workspace_provider_instance",
        lambda self, provider=provider: provider,
    )

    with WorkspaceContext("team-ready"):
        exp_id = workspace_tracking_store.create_experiment("with-prefix")
        experiment = workspace_tracking_store.get_experiment(exp_id)
    assert "/workspaces/team-ready/" in experiment.artifact_location
    assert trace_archival_config_calls == [(archive_path.as_uri(), "30d", "team-ready")]


def test_serving_artifacts_honors_workspace_override(workspace_tracking_store, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, raising=False)
    monkeypatch.setenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", "true")
    workspace_tracking_store.artifact_root_uri = "mlflow-artifacts:/artifacts"

    class OverrideProvider:
        def resolve_artifact_root(self, _default_root, workspace_name):
            return f"s3://{workspace_name}-bucket/root", False

    provider = OverrideProvider()
    monkeypatch.setattr(
        WorkspaceAwareSqlAlchemyStore,
        "_get_workspace_provider_instance",
        lambda self, provider=provider: provider,
    )

    with WorkspaceContext("team-override"):
        exp_id = workspace_tracking_store.create_experiment("custom-root")
        experiment = workspace_tracking_store.get_experiment(exp_id)

    assert experiment.artifact_location.startswith("s3://team-override-bucket/root/")
    assert "/workspaces/" not in experiment.artifact_location


def test_create_experiment_requires_effective_artifact_root(workspace_tracking_store, monkeypatch):
    monkeypatch.delenv("_MLFLOW_SERVER_SERVE_ARTIFACTS", raising=False)
    monkeypatch.delenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, raising=False)
    workspace_tracking_store.artifact_root_uri = None

    class EmptyProvider:
        def resolve_artifact_root(self, *_args, **_kwargs):
            return None, False

    provider = EmptyProvider()
    monkeypatch.setattr(
        WorkspaceAwareSqlAlchemyStore,
        "_get_workspace_provider_instance",
        lambda self, provider=provider: provider,
    )

    with WorkspaceContext("team-misconfigured"):
        with pytest.raises(MlflowException, match="Cannot determine an artifact root"):
            workspace_tracking_store.create_experiment("should-fail")


def test_resolve_trace_archival_config_uses_workspace_provider(
    workspace_tracking_store, monkeypatch
):
    calls = []

    class TrackingProvider:
        def resolve_trace_archival_config(
            self, default_root: str, default_retention: str, workspace_name: str
        ) -> ResolvedTraceArchivalConfig:
            calls.append((default_root, default_retention, workspace_name))
            return ResolvedTraceArchivalConfig(
                config=TraceArchivalConfig(
                    location=f"s3://archive/{workspace_name}",
                    retention="14d",
                ),
                append_workspace_prefix=False,
            )

    provider = TrackingProvider()
    monkeypatch.setattr(
        WorkspaceAwareSqlAlchemyStore,
        "_get_workspace_provider_instance",
        lambda self, provider=provider: provider,
    )

    with WorkspaceContext("team-archive"):
        resolved = workspace_tracking_store.resolve_trace_archival_config(
            default_trace_archival_location="s3://archive/default",
            default_retention="30d",
        )

    assert calls == [("s3://archive/default", "30d", "team-archive")]
    assert resolved.config == TraceArchivalConfig(
        location="s3://archive/team-archive",
        retention="14d",
    )
    assert not resolved.append_workspace_prefix


def test_default_workspace_experiment_uses_zero_id(workspace_tracking_store):
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        default_experiment = workspace_tracking_store.get_experiment_by_name(
            Experiment.DEFAULT_EXPERIMENT_NAME
        )

    assert default_experiment is not None
    assert default_experiment.experiment_id == SqlAlchemyStore.DEFAULT_EXPERIMENT_ID


def test_default_workspace_experiment_allows_single_tenant_fallback(tmp_path, db_uri, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    workspace_store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())
    try:
        with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
            default_ws_experiment = workspace_store.get_experiment_by_name(
                Experiment.DEFAULT_EXPERIMENT_NAME
            )
        assert default_ws_experiment is not None
        assert default_ws_experiment.experiment_id == SqlAlchemyStore.DEFAULT_EXPERIMENT_ID
    finally:
        workspace_store._dispose_engine()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    single_tenant_store = SqlAlchemyStore(db_uri, artifact_dir.as_uri())
    try:
        fallback_experiment = single_tenant_store.get_experiment(
            SqlAlchemyStore.DEFAULT_EXPERIMENT_ID
        )
        assert fallback_experiment.name == Experiment.DEFAULT_EXPERIMENT_NAME
    finally:
        single_tenant_store._dispose_engine()


def test_custom_artifact_location_rejected_in_workspace(workspace_tracking_store):
    with WorkspaceContext("team-delta"):
        with pytest.raises(
            MlflowException,
            match="artifact_location cannot be specified when workspaces are enabled",
        ) as excinfo:
            workspace_tracking_store.create_experiment(
                "delta-exp", artifact_location="file:///tmp/custom"
            )
        assert excinfo.value.error_code == "INVALID_PARAMETER_VALUE"


def test_rename_experiment_name_conflict_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        workspace_tracking_store.create_experiment("taken")
        exp_a_id = workspace_tracking_store.create_experiment("other")
        with pytest.raises(MlflowException, match=r"Experiment\(name=taken\) already exists") as e:
            workspace_tracking_store.rename_experiment(exp_a_id, "taken")
        assert e.value.error_code == "RESOURCE_ALREADY_EXISTS"

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("other")
        workspace_tracking_store.rename_experiment(exp_b_id, "taken")
        assert workspace_tracking_store.get_experiment(exp_b_id).name == "taken"


def test_experiment_lifecycle_operations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("lifecycle-exp")

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("other-exp")

    with WorkspaceContext("team-a"):
        workspace_tracking_store.rename_experiment(exp_a_id, "renamed-exp")
        experiment = workspace_tracking_store.get_experiment(exp_a_id)
        assert experiment.name == "renamed-exp"

    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match=f"No Experiment with id={exp_a_id} exists"):
            workspace_tracking_store.rename_experiment(exp_a_id, "fail")
        with pytest.raises(MlflowException, match=f"No Experiment with id={exp_a_id} exists"):
            workspace_tracking_store.delete_experiment(exp_a_id)

    with WorkspaceContext("team-a"):
        workspace_tracking_store.delete_experiment(exp_a_id)
        deleted = workspace_tracking_store.get_experiment(exp_a_id)
        assert deleted.lifecycle_stage == LifecycleStage.DELETED

    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match=f"No Experiment with id={exp_a_id} exists"):
            workspace_tracking_store.restore_experiment(exp_a_id)

    with WorkspaceContext("team-a"):
        workspace_tracking_store.restore_experiment(exp_a_id)
        restored = workspace_tracking_store.get_experiment(exp_a_id)
        assert restored.lifecycle_stage == LifecycleStage.ACTIVE

    with WorkspaceContext("team-b"):
        assert workspace_tracking_store.get_experiment(exp_b_id).name == "other-exp"


def test_experiment_tags_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("tagged-exp")
        workspace_tracking_store.set_experiment_tag(exp_a_id, ExperimentTag("owner", "team-a"))

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("other-exp")
        with pytest.raises(MlflowException, match=f"No Experiment with id={exp_a_id} exists"):
            workspace_tracking_store.set_experiment_tag(exp_a_id, ExperimentTag("owner", "team-b"))
        with pytest.raises(MlflowException, match=f"No Experiment with id={exp_a_id} exists"):
            workspace_tracking_store.delete_experiment_tag(exp_a_id, "owner")

    with WorkspaceContext("team-a"):
        workspace_tracking_store.delete_experiment_tag(exp_a_id, "owner")
        experiment = workspace_tracking_store.get_experiment(exp_a_id)
        assert "owner" not in experiment.tags

    with WorkspaceContext("team-b"):
        workspace_tracking_store.set_experiment_tag(exp_b_id, ExperimentTag("owner", "team-b"))
        experiment = workspace_tracking_store.get_experiment(exp_b_id)
        assert experiment.tags["owner"] == "team-b"


def test_run_data_logging_enforces_workspaces(workspace_tracking_store):
    exp_a_id, run_a = _create_run(
        workspace_tracking_store, "team-a", "data-exp-a", "run-a", user="alice"
    )

    with WorkspaceContext("team-a"):
        workspace_tracking_store.log_param(run_a.info.run_id, Param("p", "1"))
        workspace_tracking_store.log_metric(run_a.info.run_id, Metric("m", 2.0, _now_ms(), 0))
        workspace_tracking_store.set_tag(run_a.info.run_id, RunTag("t", "team-a"))
        workspace_tracking_store.log_batch(
            run_a.info.run_id,
            metrics=[Metric("m2", 3.0, _now_ms(), 0)],
            params=[Param("p2", "v")],
            tags=[RunTag("t2", "v2")],
        )
        run = workspace_tracking_store.get_run(run_a.info.run_id)
        assert run.data.params["p"] == "1"
        assert run.data.metrics["m"] == 2.0
        assert run.data.tags["t"] == "team-a"

    with WorkspaceContext("team-b"):
        exp_b_id, run_b = _create_run(
            workspace_tracking_store, "team-b", "data-exp-b", "run-b", user="bob"
        )
        for call in (
            lambda: workspace_tracking_store.log_param(run_a.info.run_id, Param("cross", "fail")),
            lambda: workspace_tracking_store.log_metric(
                run_a.info.run_id, Metric("cross", 1.0, _now_ms(), 0)
            ),
            lambda: workspace_tracking_store.set_tag(run_a.info.run_id, RunTag("cross", "fail")),
            lambda: workspace_tracking_store.delete_tag(run_a.info.run_id, "t"),
            lambda: workspace_tracking_store.log_batch(
                run_a.info.run_id,
                metrics=[Metric("cross", 1.0, _now_ms(), 0)],
                params=[Param("cross", "1")],
                tags=[RunTag("cross", "1")],
            ),
        ):
            with pytest.raises(
                MlflowException, match=f"Run with id={run_a.info.run_id} not found"
            ) as excinfo:
                call()
            assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        workspace_tracking_store.log_param(run_b.info.run_id, Param("pb", "b"))
        assert workspace_tracking_store.get_run(run_b.info.run_id).data.params["pb"] == "b"

    with WorkspaceContext("team-a"):
        run = workspace_tracking_store.get_run(run_a.info.run_id)
        assert "cross" not in run.data.params
        assert run.data.tags["t2"] == "v2"


def test_run_lifecycle_operations_workspace_isolation(workspace_tracking_store):
    _, run_a = _create_run(
        workspace_tracking_store, "team-a", "lifecycle-exp", "run-a", user="alice"
    )

    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match=f"Run with id={run_a.info.run_id} not found"):
            workspace_tracking_store.delete_run(run_a.info.run_id)

    with WorkspaceContext("team-a"):
        workspace_tracking_store.delete_run(run_a.info.run_id)
        deleted = workspace_tracking_store.get_run(run_a.info.run_id)
        assert deleted.info.lifecycle_stage == LifecycleStage.DELETED

    with WorkspaceContext("team-b"):
        for call in (
            lambda: workspace_tracking_store.restore_run(run_a.info.run_id),
            lambda: workspace_tracking_store.update_run_info(
                run_a.info.run_id, RunStatus.FAILED, end_time=_now_ms(), run_name=None
            ),
        ):
            with pytest.raises(MlflowException, match=f"Run with id={run_a.info.run_id} not found"):
                call()

    with WorkspaceContext("team-a"):
        workspace_tracking_store.restore_run(run_a.info.run_id)
        restored = workspace_tracking_store.get_run(run_a.info.run_id)
        assert restored.info.lifecycle_stage == LifecycleStage.ACTIVE

        updated = workspace_tracking_store.update_run_info(
            run_a.info.run_id, RunStatus.FINISHED, end_time=_now_ms(), run_name=None
        )
        assert updated.status == RunStatus.to_string(RunStatus.FINISHED)


def test_search_and_history_calls_are_workspace_scoped(workspace_tracking_store):
    exp_a_id, run_a = _create_run(
        workspace_tracking_store, "team-a", "search-exp-a", "run-a", user="alice"
    )
    exp_b_id, run_b = _create_run(
        workspace_tracking_store, "team-b", "search-exp-b", "run-b", user="bob"
    )

    with WorkspaceContext("team-a"):
        workspace_tracking_store.log_metric(run_a.info.run_id, Metric("metric", 1.0, _now_ms(), 0))
        runs = workspace_tracking_store.search_runs([exp_a_id, exp_b_id], None, ViewType.ALL)
        assert {r.info.run_id for r in runs} == {run_a.info.run_id}

    with WorkspaceContext("team-b"):
        runs = workspace_tracking_store.search_runs([exp_a_id, exp_b_id], None, ViewType.ALL)
        assert {r.info.run_id for r in runs} == {run_b.info.run_id}

        with pytest.raises(MlflowException, match=f"Run with id={run_a.info.run_id} not found"):
            workspace_tracking_store.get_metric_history(run_a.info.run_id, "metric")

    with WorkspaceContext("team-a"):
        history = workspace_tracking_store.get_metric_history(run_a.info.run_id, "metric")
        assert [m.value for m in history] == [1.0]
        with workspace_tracking_store.ManagedSessionMaker() as session:
            infos = workspace_tracking_store._list_run_infos(session, exp_a_id)
            assert len(infos) == 1

    with WorkspaceContext("team-b"):
        with workspace_tracking_store.ManagedSessionMaker() as session:
            infos = workspace_tracking_store._list_run_infos(session, exp_a_id)
            assert infos == []


def test_run_artifact_uris_are_workspace_scoped(workspace_tracking_store):
    _, run_a = _create_run(
        workspace_tracking_store, "team-a", "artifact-exp", "run-a", user="alice"
    )

    with WorkspaceContext("team-a"):
        run = workspace_tracking_store.get_run(run_a.info.run_id)
        artifact_uri = Path(run.info.artifact_uri.replace("file://", ""))
        parts = artifact_uri.parts
        assert "workspaces" in parts
        workspace_index = parts.index("workspaces")
        assert parts[workspace_index + 1] == "team-a"

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        _, default_run = _create_run(
            workspace_tracking_store,
            DEFAULT_WORKSPACE_NAME,
            "default-artifact-exp",
            "run-default",
            user="carol",
        )
        default_artifact_uri = Path(
            workspace_tracking_store.get_run(default_run.info.run_id).info.artifact_uri.replace(
                "file://", ""
            )
        )
        assert "workspaces" in default_artifact_uri.parts
        workspace_index = default_artifact_uri.parts.index("workspaces")
        assert default_artifact_uri.parts[workspace_index + 1] == DEFAULT_WORKSPACE_NAME

    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match=f"Run with id={run_a.info.run_id} not found"):
            workspace_tracking_store.get_run(run_a.info.run_id)


def test_artifact_operations_enforce_workspace_isolation(workspace_tracking_store, tmp_path):
    client = TrackingServiceClient(workspace_tracking_store.tracking_uri)
    _, run_a = _create_run(
        workspace_tracking_store, "team-a", "artifact-exp-client", "run-a", user="alice"
    )
    artifact_file = tmp_path / "artifact.txt"
    artifact_file.write_text("hello")

    with WorkspaceContext("team-a"):
        client.log_artifact(run_a.info.run_id, str(artifact_file))
        artifacts = client.list_artifacts(run_a.info.run_id)
        assert any(info.path == "artifact.txt" for info in artifacts)

        download_dir = tmp_path / "downloaded"
        download_dir.mkdir()
        downloaded_path = client.download_artifacts(
            run_a.info.run_id, "artifact.txt", dst_path=str(download_dir)
        )
        assert Path(downloaded_path).read_text() == "hello"

    with WorkspaceContext("team-b"):
        other_client = TrackingServiceClient(workspace_tracking_store.tracking_uri)
        other_download_dir = tmp_path / "other"
        other_download_dir.mkdir()
        for call in (
            lambda: other_client.log_artifact(run_a.info.run_id, str(artifact_file)),
            lambda: other_client.list_artifacts(run_a.info.run_id),
            lambda: other_client.download_artifacts(
                run_a.info.run_id, "artifact.txt", dst_path=str(other_download_dir)
            ),
        ):
            tracking_utils._artifact_repos_cache.clear()
            with pytest.raises(
                MlflowException, match=f"Run with id={run_a.info.run_id} not found"
            ) as excinfo:
                call()
            assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_log_spans_rejects_experiment_in_another_workspace(workspace_tracking_store):
    trace_id = f"tr-{uuid.uuid4().hex}"
    span = create_test_span(trace_id=trace_id)

    with WorkspaceContext("team-a"):
        experiment_id = workspace_tracking_store.create_experiment("span-experiment-owner")

    with WorkspaceContext("team-b"):
        with pytest.raises(
            MlflowException, match=f"No Experiment with id={experiment_id} exists"
        ) as excinfo:
            workspace_tracking_store.log_spans(experiment_id, [span])
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

    with WorkspaceContext("team-a"):
        with pytest.raises(MlflowException, match=f"Trace with ID '{trace_id}' not found"):
            workspace_tracking_store.get_trace_info(trace_id)


def test_mcp_links_are_workspace_scoped(workspace_tracking_store):
    store = workspace_tracking_store
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            experiment_id = store.create_experiment("mcp-links")
            _create_trace(store, f"trace-{workspace}", experiment_id=experiment_id)
            upsert_mcp_server_links_for_test(
                store,
                f"trace-{workspace}",
                [MCPServerSpanObservation("span-1", "com.example/weather")],
            )
            assert get_mcp_server_links_for_test(store, f"trace-{workspace}") == [
                (workspace, "com.example/weather", None)
            ]

    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            with store.ManagedSessionMaker() as session:
                links = store._get_query(session, SqlSpanMCPServerLink).all()
                assert [(link.trace_id, link.mcp_workspace) for link in links] == [
                    (f"trace-{workspace}", workspace)
                ]


def test_log_spans_mcp_links_use_trace_workspace(workspace_tracking_store):
    store = workspace_tracking_store
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            experiment_id = store.create_experiment("mcp-ingestion")
            span = create_test_span(
                f"trace-mcp-{workspace}",
                attributes={
                    "mlflow.mcp.server.name": "com.example/weather",
                    "mlflow.mcp.server.workspace": "untrusted-workspace",
                },
            )
            store.log_spans(experiment_id, [span])
            store.log_spans(experiment_id, [span])
            assert get_mcp_server_links_for_test(store, span.trace_id) == [
                (workspace, "com.example/weather", None)
            ]
    with WorkspaceContext("team-b"):
        with pytest.raises(MlflowException, match="not found"):
            store.get_trace("trace-mcp-team-a")


@pytest.mark.parametrize("updated_name", ["com.example/search", None])
def test_mcp_link_replacement_is_workspace_scoped(workspace_tracking_store, updated_name):
    store = workspace_tracking_store
    spans = {}
    experiment_ids = {}
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            experiment_ids[workspace] = store.create_experiment("mcp-replacement")
            spans[workspace] = create_test_span(
                f"trace-mcp-replacement-{workspace}",
                attributes={SpanAttributeKey.MCP_SERVER_NAME: "com.example/weather"},
            )
            store.log_spans(experiment_ids[workspace], [spans[workspace]])
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlSpanMCPServerLink(
                trace_id=spans["team-a"].trace_id,
                span_id=spans["team-a"].span_id,
                mcp_workspace="team-b",
                mcp_name="com.example/weather",
            )
        )

    with WorkspaceContext("team-a"):
        store.log_spans(
            experiment_ids["team-a"],
            [
                create_test_span(
                    spans["team-a"].trace_id,
                    attributes={SpanAttributeKey.MCP_SERVER_NAME: updated_name}
                    if updated_name
                    else {},
                )
            ],
        )
        expected = {("team-b", "com.example/weather", None)}
        if updated_name:
            expected.add(("team-a", updated_name, None))
        assert set(get_mcp_server_links_for_test(store, spans["team-a"].trace_id)) == expected
    with WorkspaceContext("team-b"):
        assert get_mcp_server_links_for_test(store, spans["team-b"].trace_id) == [
            ("team-b", "com.example/weather", None)
        ]
        with store.ManagedSessionMaker() as session:
            assert (
                session
                .query(SqlSpanMCPServerLink)
                .filter_by(trace_id=spans["team-a"].trace_id, mcp_workspace="team-b")
                .count()
                == 1
            )


def test_search_traces_mcp_links_are_workspace_scoped(workspace_tracking_store):
    store = workspace_tracking_store
    experiment_ids = []
    for workspace, version in [("team-a", "1.0.0"), ("team-b", "2.0.0")]:
        with WorkspaceContext(workspace):
            experiment_id = store.create_experiment("mcp-search")
            experiment_ids.append(experiment_id)
            _create_trace(store, f"trace-mcp-{workspace}", experiment_id=experiment_id)
            upsert_mcp_server_links_for_test(
                store,
                f"trace-mcp-{workspace}",
                [MCPServerSpanObservation("span-1", "com.example/weather", version)],
            )

    for workspace, other_version in [("team-a", "2.0.0"), ("team-b", "1.0.0")]:
        with WorkspaceContext(workspace):
            traces, _ = store.search_traces(
                experiment_ids, filter_string="mcp_server = 'com.example/weather'"
            )
            assert [trace.trace_id for trace in traces] == [f"trace-mcp-{workspace}"]
            traces, _ = store.search_traces(
                experiment_ids,
                filter_string=(
                    f"mcp_server = 'com.example/weather' AND mcp_server.version = '{other_version}'"
                ),
            )
            assert traces == []

    # Even an inconsistent observation inserted directly must not match another workspace.
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlSpanMCPServerLink(
                trace_id="trace-mcp-team-a",
                span_id="foreign-span",
                mcp_workspace="team-b",
                mcp_name="com.example/foreign",
            )
        )
    with WorkspaceContext("team-a"):
        traces, _ = store.search_traces(
            experiment_ids, filter_string="mcp_server = 'com.example/foreign'"
        )
        assert traces == []
        assert set(get_mcp_server_links_for_test(store, "trace-mcp-team-a")) == {
            ("team-a", "com.example/weather", "1.0.0"),
            ("team-b", "com.example/foreign", None),
        }


@pytest.mark.parametrize(
    ("workspace", "versions", "expected"),
    [
        ("team-a", "('1.0.0', '2.0.0')", ["trace-mcp-team-a"]),
        ("team-a", "('2.0.0')", []),
        ("team-b", "('1.0.0', '2.0.0')", ["trace-mcp-team-b"]),
        ("team-b", "('1.0.0')", []),
    ],
)
def test_search_traces_mcp_version_list_filter_is_workspace_scoped(
    workspace_tracking_store, workspace, versions, expected
):
    store = workspace_tracking_store
    experiment_ids = []
    for link_workspace, version in [("team-a", "1.0.0"), ("team-b", "2.0.0")]:
        with WorkspaceContext(link_workspace):
            experiment_id = store.create_experiment("mcp-version-list-search")
            experiment_ids.append(experiment_id)
            _create_trace(store, f"trace-mcp-{link_workspace}", experiment_id=experiment_id)
            upsert_mcp_server_links_for_test(
                store,
                f"trace-mcp-{link_workspace}",
                [MCPServerSpanObservation("span-1", "com.example/weather", version)],
            )

    with WorkspaceContext(workspace):
        traces, _ = store.search_traces(
            experiment_ids,
            filter_string=(
                f"mcp_server = 'com.example/weather' AND mcp_server.version IN {versions}"
            ),
        )
    assert [trace.trace_id for trace in traces] == expected


def test_search_traces_mcp_filter_without_locations_is_workspace_scoped(workspace_tracking_store):
    store = workspace_tracking_store
    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            experiment_id = store.create_experiment("mcp-workspace-search")
            for suffix in ("linked", "unlinked"):
                _create_trace(store, f"trace-{workspace}-{suffix}", experiment_id=experiment_id)
            upsert_mcp_server_links_for_test(
                store,
                f"trace-{workspace}-linked",
                [MCPServerSpanObservation("span-1", "com.example/weather")],
            )

    # Scoping traces to the workspace alone would let this team-b link match a team-a trace.
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlSpanMCPServerLink(
                trace_id="trace-team-a-unlinked",
                span_id="span-1",
                mcp_workspace="team-b",
                mcp_name="com.example/weather",
            )
        )

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            traces, token = store.search_traces(filter_string="mcp_server = 'com.example/weather'")
            assert [trace.trace_id for trace in traces] == [f"trace-{workspace}-linked"]
            assert token is None


def test_session_and_correlation_mcp_filters_are_workspace_scoped(workspace_tracking_store):
    store = workspace_tracking_store
    experiment_ids = {}
    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            experiment_ids[workspace] = store.create_experiment("mcp-sessions-correlation")
            for suffix in ("linked", "unlinked"):
                _create_trace(
                    store,
                    f"trace-{workspace}-{suffix}",
                    experiment_id=experiment_ids[workspace],
                    trace_metadata={
                        TraceMetadataKey.TRACE_SESSION: f"session-{workspace}-{suffix}"
                    },
                )
            upsert_mcp_server_links_for_test(
                store,
                f"trace-{workspace}-linked",
                [MCPServerSpanObservation("span-1", "com.example/weather")],
            )

    # Scoping traces to the workspace alone would let this team-b link match a team-a trace.
    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlSpanMCPServerLink(
                trace_id="trace-team-a-unlinked",
                span_id="span-1",
                mcp_workspace="team-b",
                mcp_name="com.example/weather",
            )
        )

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            completed = store.find_completed_sessions(
                experiment_id=experiment_ids[workspace],
                min_last_trace_timestamp_ms=0,
                max_last_trace_timestamp_ms=1000,
                filter_string="mcp_server = 'com.example/weather'",
            )
            assert [s.session_id for s in completed] == [f"session-{workspace}-linked"]

            result = store.calculate_trace_filter_correlation(
                experiment_ids=[experiment_ids[workspace]],
                filter_string1="mcp_server = 'com.example/weather'",
                filter_string2="status = 'OK'",
            )
            assert result.filter1_count == 1
            assert result.joint_count == 1
            assert result.total_count == 2


def test_get_trace_is_workspace_scoped(workspace_tracking_store):
    trace_id = f"tr-{uuid.uuid4().hex}"
    span = create_test_span(trace_id=trace_id)

    with WorkspaceContext("team-a"):
        exp_id = workspace_tracking_store.create_experiment("trace-exp-a")
        workspace_tracking_store.log_spans(exp_id, [span])
        trace = workspace_tracking_store.get_trace(trace_id)
        assert trace.info.trace_id == trace_id

    with WorkspaceContext("team-b"):
        with pytest.raises(
            MlflowException, match=f"Trace with ID {trace_id} is not found."
        ) as excinfo:
            workspace_tracking_store.get_trace(trace_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


@pytest.mark.asyncio
async def test_log_spans_async_is_workspace_scoped(workspace_tracking_store):
    trace_id = f"tr-{uuid.uuid4().hex}"
    span = create_test_span(trace_id=trace_id)

    with WorkspaceContext("team-a"):
        exp_id = workspace_tracking_store.create_experiment("trace-exp-a-async")
        logged = await workspace_tracking_store.log_spans_async(exp_id, [span])
        assert logged == [span]
        trace = workspace_tracking_store.get_trace(trace_id)
        assert trace.info.trace_id == trace_id

    with WorkspaceContext("team-b"):
        with pytest.raises(
            MlflowException, match=f"Trace with ID {trace_id} is not found."
        ) as excinfo:
            workspace_tracking_store.get_trace(trace_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_batch_get_traces_is_workspace_scoped(workspace_tracking_store):
    trace_id_a = f"tr-{uuid.uuid4().hex}"
    trace_id_b = f"tr-{uuid.uuid4().hex}"

    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.create_experiment("batch-traces-exp-a")
        workspace_tracking_store.log_spans(
            exp_a, [create_test_span(trace_id=trace_id_a, span_id=201, trace_num=920001)]
        )

    with WorkspaceContext("team-b"):
        exp_b = workspace_tracking_store.create_experiment("batch-traces-exp-b")
        workspace_tracking_store.log_spans(
            exp_b, [create_test_span(trace_id=trace_id_b, span_id=202, trace_num=920002)]
        )

        # `exp_a` belongs to a different workspace: it must be silently dropped rather
        # than honored, so the cross-workspace trace doesn't leak into the response.
        traces = workspace_tracking_store.batch_get_traces(
            [trace_id_a, trace_id_b], experiment_ids=[exp_a, exp_b]
        )
        assert [t.info.trace_id for t in traces] == [trace_id_b]


def test_batch_get_trace_infos_is_workspace_scoped(workspace_tracking_store):
    trace_id_a = f"tr-{uuid.uuid4().hex}"
    trace_id_b = f"tr-{uuid.uuid4().hex}"

    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.create_experiment("batch-trace-infos-exp-a")
        workspace_tracking_store.log_spans(
            exp_a, [create_test_span(trace_id=trace_id_a, span_id=203, trace_num=920003)]
        )

    with WorkspaceContext("team-b"):
        exp_b = workspace_tracking_store.create_experiment("batch-trace-infos-exp-b")
        workspace_tracking_store.log_spans(
            exp_b, [create_test_span(trace_id=trace_id_b, span_id=204, trace_num=920004)]
        )

        trace_infos = workspace_tracking_store.batch_get_trace_infos(
            [trace_id_a, trace_id_b], experiment_ids=[exp_a, exp_b]
        )
        assert [ti.trace_id for ti in trace_infos] == [trace_id_b]


def test_batch_get_traces_is_workspace_scoped_with_chunking(workspace_tracking_store, monkeypatch):
    """
    Force both trace-ID and experiment-ID chunks to size 1. Every cross-product
    query must retain the workspace scope applied by ``_trace_query``.
    """
    trace_id_a = f"tr-{uuid.uuid4().hex}"
    trace_id_b = f"tr-{uuid.uuid4().hex}"

    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.create_experiment("batch-traces-chunk-exp-a")
        workspace_tracking_store.log_spans(
            exp_a, [create_test_span(trace_id=trace_id_a, span_id=205, trace_num=920005)]
        )

    with WorkspaceContext("team-b"):
        exp_b = workspace_tracking_store.create_experiment("batch-traces-chunk-exp-b")
        workspace_tracking_store.log_spans(
            exp_b, [create_test_span(trace_id=trace_id_b, span_id=206, trace_num=920006)]
        )

        monkeypatch.setattr(SqlAlchemyTraceStore, "_TRACE_BATCH_QUERY_ID_CHUNK_SIZE", 1)
        traces = workspace_tracking_store.batch_get_traces(
            [trace_id_a, trace_id_b], experiment_ids=[exp_a, exp_b]
        )
        assert [t.info.trace_id for t in traces] == [trace_id_b]


def test_filter_active_experiment_ids_is_workspace_scoped_and_active(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a = workspace_tracking_store.create_experiment("list-active-exp-a")

    with WorkspaceContext("team-b"):
        exp_b = workspace_tracking_store.create_experiment("list-active-exp-b")
        deleted_exp = workspace_tracking_store.create_experiment("list-deleted-exp-b")
        workspace_tracking_store.delete_experiment(deleted_exp)

        # `exp_a` belongs to a different workspace and `deleted_exp` is not active:
        # both must be silently dropped rather than honored.
        result = workspace_tracking_store.filter_active_experiment_ids([exp_a, exp_b, deleted_exp])
        assert result == [exp_b]


def test_log_spans_locks_and_recomputes_token_usage_in_workspace(workspace_tracking_store):
    trace_id = f"tr-{uuid.uuid4().hex}"

    def _span(span_id: int, total: int):
        return create_test_span(
            trace_id,
            name=f"llm_{span_id}",
            span_id=span_id,
            parent_id=None,
            attributes={
                SpanAttributeKey.CHAT_USAGE: {
                    "input_tokens": total,
                    "output_tokens": 0,
                    "total_tokens": total,
                }
            },
        )

    with WorkspaceContext("team-a"):
        exp_id = workspace_tracking_store.create_experiment("trace-usage-lock-workspace")
        workspace_tracking_store.log_spans(exp_id, [_span(1, 100)])

        # The second batch hits the pre-existing trace path: it must lock the trace row and
        # recompute the trace-level usage from stored plus batch spans under the workspace store.
        with mock.patch.object(
            workspace_tracking_store.trace_store,
            "_trace_row_lock_query",
            wraps=workspace_tracking_store.trace_store._trace_row_lock_query,
        ) as mock_lock:
            workspace_tracking_store.log_spans(exp_id, [_span(2, 200)])
            mock_lock.assert_called_once()

        trace_info = workspace_tracking_store.get_trace_info(trace_id)
        assert trace_info.token_usage["total_tokens"] == 300


def test_start_trace_conflict_update_is_workspace_scoped(
    workspace_tracking_store, monkeypatch, tmp_path
):
    archive_path = tmp_path / "archive"
    archive_path.mkdir()
    config_path = tmp_path / "trace-archival.yaml"
    # Enable archival so `get_experiment()` takes its broader-scope retention path,
    # which adds the extra workspace lookup that made the old call-count assertion brittle.
    config_path.write_text(
        "\n".join([
            "trace_archival:",
            "  enabled: true",
            f"  location: {archive_path.as_uri()}",
            "  retention: 30d",
        ])
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(MLFLOW_TRACE_ARCHIVAL_CONFIG.name, str(config_path))

    trace_id = f"tr-{uuid.uuid4().hex}"
    initial_span = create_test_span(
        trace_id=trace_id,
        start_ns=2_000_000_000,
        end_ns=3_000_000_000,
    )

    with WorkspaceContext("team-a"):
        exp_id = workspace_tracking_store.create_experiment("trace-exp-start-trace-workspace-guard")
        workspace_tracking_store.log_spans(exp_id, [initial_span])

        trace_info = TraceInfo(
            trace_id=trace_id,
            trace_location=TraceLocation.from_experiment_id(exp_id),
            request_time=1_000,
            execution_duration=2_000,
            state=TraceState.OK,
            tags={"custom_tag": "value"},
            trace_metadata={"source": "test"},
        )

        original_trace_query = workspace_tracking_store.trace_store._trace_query
        conflict_workspace = None

        def trace_query_side_effect(session, for_update_or_delete=False, workspace=None):
            nonlocal conflict_workspace
            if for_update_or_delete:
                conflict_workspace = workspace
                # Simulate the active workspace changing after `start_trace()`
                # snapshots it for the conflict reread.
                with WorkspaceContext("team-b"):
                    return original_trace_query(
                        session,
                        for_update_or_delete=for_update_or_delete,
                        workspace=workspace,
                    )
            return original_trace_query(
                session,
                for_update_or_delete=for_update_or_delete,
                workspace=workspace,
            )

        with mock.patch.object(
            workspace_tracking_store.trace_store,
            "_trace_query",
            side_effect=trace_query_side_effect,
        ):
            updated_trace = workspace_tracking_store.start_trace(trace_info)

        assert conflict_workspace == "team-a"
        fetched_trace = workspace_tracking_store.get_trace_info(trace_id)
        assert updated_trace.trace_id == trace_id
        assert fetched_trace.request_time == 1_000
        assert fetched_trace.execution_duration == 2_000
        assert fetched_trace.tags["custom_tag"] == "value"


def test_validate_artifact_root_allows_missing_global_root(workspace_tracking_store):
    workspace_tracking_store.artifact_root_uri = None
    workspace_tracking_store._validate_artifact_root_configuration()


def test_workspace_startup_rejects_root_ending_with_workspaces(tmp_path, db_uri, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    bad_root = tmp_path / "base" / "workspaces"
    bad_root.mkdir(parents=True)

    with pytest.raises(
        MlflowException,
        match="ends with the reserved 'workspaces' segment",
    ) as excinfo:
        tracking_utils._get_sqlalchemy_store(db_uri, bad_root.as_uri())
    assert excinfo.value.error_code == "INVALID_STATE"
    SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_workspace_startup_rejects_root_already_scoped(tmp_path, db_uri, monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    bad_root = tmp_path / "base" / "workspaces" / "team"
    bad_root.mkdir(parents=True)

    with pytest.raises(
        MlflowException,
        match="is already scoped under the reserved 'workspaces/<name>' prefix",
    ) as excinfo:
        tracking_utils._get_sqlalchemy_store(db_uri, bad_root.as_uri())
    assert excinfo.value.error_code == "INVALID_STATE"
    SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_workspace_startup_ignores_default_experiment_reserved_location(
    tmp_path, db_uri, monkeypatch
):
    base_root = tmp_path / "base"
    base_root.mkdir()

    monkeypatch.delenv(MLFLOW_ENABLE_WORKSPACES.name, raising=False)
    legacy_store = tracking_utils._get_sqlalchemy_store(db_uri, base_root.as_uri())
    legacy_store.tracking_uri = db_uri
    legacy_store.artifact_root_uri = base_root.as_uri()

    with legacy_store.ManagedSessionMaker(read_only=False) as session:
        default_exp = (
            session
            .query(SqlExperiment)
            .filter(SqlExperiment.experiment_id == SqlAlchemyStore.DEFAULT_EXPERIMENT_ID)
            .one()
        )
        default_exp.artifact_location = append_to_uri_path(
            base_root.as_uri(), "workspaces/default/0"
        )
        session.flush()
    legacy_store._dispose_engine()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    workspace_store = tracking_utils._get_sqlalchemy_store(db_uri, base_root.as_uri())
    workspace_store._dispose_engine()
    SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_workspace_startup_succeeds_when_default_experiment_renamed(tmp_path, db_uri, monkeypatch):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        store.rename_experiment(SqlAlchemyStore.DEFAULT_EXPERIMENT_ID, "renamed-default")
    store._dispose_engine()
    SqlAlchemyStore._engine_map.pop(db_uri, None)

    # Re-initializing the store (simulating a server restart) must not crash on the renamed
    # default experiment. The by-ID bootstrap guard should find experiment 0 and skip re-creating
    # it, rather than colliding on the primary key.
    restarted_store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    try:
        with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
            default_experiment = restarted_store.get_experiment(
                SqlAlchemyStore.DEFAULT_EXPERIMENT_ID
            )
        assert default_experiment.name == "renamed-default"
        assert default_experiment.experiment_id == SqlAlchemyStore.DEFAULT_EXPERIMENT_ID
    finally:
        restarted_store._dispose_engine()
        SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_workspace_startup_reraises_when_default_slot_taken_and_id_zero_missing(
    tmp_path, db_uri, monkeypatch
):
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())

    # Put the DB into a corrupt state: experiment 0 is gone, but a different experiment already
    # occupies the (default workspace, "Default") slot. Re-creating experiment 0 will then trip
    # the (workspace, name) unique constraint rather than the primary-key race, so the store must
    # surface the error instead of silently starting up without a default experiment.
    with store.ManagedSessionMaker(read_only=False) as session:
        default_experiment = (
            session
            .query(SqlExperiment)
            .filter(SqlExperiment.experiment_id == int(SqlAlchemyStore.DEFAULT_EXPERIMENT_ID))
            .one()
        )
        session.delete(default_experiment)
        session.flush()
        session.add(
            SqlExperiment(
                experiment_id=123,
                name=Experiment.DEFAULT_EXPERIMENT_NAME,
                workspace=DEFAULT_WORKSPACE_NAME,
                lifecycle_stage=LifecycleStage.ACTIVE,
                creation_time=_now_ms(),
                last_update_time=_now_ms(),
            )
        )
        session.flush()
    store._dispose_engine()
    SqlAlchemyStore._engine_map.pop(db_uri, None)

    # The wrapped message is the driver's error string, whose class name is dialect-specific:
    # "IntegrityError" on sqlite/pymysql/pyodbc but "UniqueViolation" on psycopg2 (Postgres).
    with pytest.raises(MlflowException, match="IntegrityError|UniqueViolation"):
        tracking_utils._get_sqlalchemy_store(db_uri, artifact_dir.as_uri())
    SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_single_tenant_startup_rejects_non_default_workspace_experiments(
    tmp_path, db_uri, monkeypatch
):
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    workspace_store = tracking_utils._get_sqlalchemy_store(db_uri, artifact_root.as_uri())

    with WorkspaceContext("team-startup"):
        workspace_store.create_experiment("team-exp")

    workspace_store._dispose_engine()
    SqlAlchemyStore._engine_map.pop(db_uri, None)

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    with pytest.raises(
        MlflowException,
        match="Cannot disable workspaces because experiments exist outside the default workspace",
    ) as excinfo:
        SqlAlchemyStore(db_uri, artifact_root.as_uri())

    assert excinfo.value.error_code == "INVALID_STATE"
    SqlAlchemyStore._engine_map.pop(db_uri, None)


def test_metric_bulk_operations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-metrics-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-metrics-a")
        run_a = workspace_tracking_store.create_run(exp_a, "alice", _now_ms(), [], "run-a")
        workspace_tracking_store.log_metric(
            run_a.info.run_id, Metric("secret_metric", 42.0, _now_ms(), 0)
        )

    with WorkspaceContext("team-metrics-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-metrics-b")
        run_b = workspace_tracking_store.create_run(exp_b, "bob", _now_ms(), [], "run-b")
        workspace_tracking_store.log_metric(
            run_b.info.run_id, Metric("other_metric", 10.0, _now_ms(), 0)
        )

        result = workspace_tracking_store.get_metric_history_bulk(
            [run_a.info.run_id], "secret_metric", 100
        )
        assert result == []

        with pytest.raises(MlflowException, match="Run with id=.* not found"):
            workspace_tracking_store.get_max_step_for_metric(run_a.info.run_id, "secret_metric")

        with pytest.raises(MlflowException, match="Run with id=.* not found"):
            workspace_tracking_store.get_metric_history_bulk_interval_from_steps(
                run_a.info.run_id, "secret_metric", [0], 100
            )


def test_logged_model_operations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-model-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-model-a")
        run_a = workspace_tracking_store.create_run(exp_a, "alice", _now_ms(), [], "run-a")
        model_a = workspace_tracking_store.create_logged_model(exp_a, "model-a", run_a.info.run_id)

    with WorkspaceContext("team-model-b"):
        workspace_tracking_store.create_experiment("exp-model-b")

        with pytest.raises(MlflowException, match="not found") as excinfo:
            workspace_tracking_store.get_logged_model(model_a.model_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.delete_logged_model(model_a.model_id)

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.finalize_logged_model(
                model_a.model_id, LoggedModelStatus.READY
            )

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.log_logged_model_params(
                model_a.model_id, [LoggedModelParameter("key", "value")]
            )

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.set_logged_model_tags(
                model_a.model_id, [LoggedModelTag("key", "value")]
            )

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.delete_logged_model_tag(model_a.model_id, "key")


def test_search_logged_models_latest_metric_filter_is_workspace_scoped(
    workspace_tracking_store,
):
    exp_ids = {}
    # The two workspaces log the same history in opposite order, so only "team-metric-b"
    # has a latest loss below the threshold.
    for workspace, losses in [("team-metric-a", [0.05, 5.0]), ("team-metric-b", [5.0, 0.05])]:
        exp_id, run = _create_run(workspace_tracking_store, workspace, f"exp-{workspace}", "run")
        exp_ids[workspace] = exp_id
        with WorkspaceContext(workspace):
            model = workspace_tracking_store.create_logged_model(exp_id, f"model-{workspace}")
            workspace_tracking_store.log_batch(
                run.info.run_id,
                metrics=[
                    Metric("loss", loss, 1000 + step, step, model_id=model.model_id)
                    for step, loss in enumerate(losses)
                ],
                params=[],
                tags=[],
            )

    for workspace, expected_names in [
        ("team-metric-a", []),
        ("team-metric-b", ["model-team-metric-b"]),
    ]:
        with WorkspaceContext(workspace):
            models = workspace_tracking_store.search_logged_models(
                experiment_ids=list(exp_ids.values()),
                filter_string="metrics.loss < 0.1",
                order_by=[{"field_name": "metrics.loss", "ascending": True}],
            )
        assert [m.name for m in models] == expected_names


def test_trace_tag_operations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-trace-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-trace-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=0,
                    status="OK",
                )
            )

    with WorkspaceContext("team-trace-b"):
        workspace_tracking_store.create_experiment("exp-trace-b")

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.set_trace_tag(trace_id_a, "key", "value")

        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.delete_trace_tag(trace_id_a, "key")


@pytest.mark.parametrize("order_by", [None, ["timestamp DESC"]])
def test_search_traces_is_workspace_scoped(workspace_tracking_store, order_by):
    with WorkspaceContext("team-search-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-search-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=0,
                    status="OK",
                )
            )

    with WorkspaceContext("team-search-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-search-b")
        trace_id_b = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_b,
                    experiment_id=int(exp_b),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=0,
                    status="OK",
                )
            )

        # Cross-workspace search returns nothing
        results, _ = workspace_tracking_store.search_traces(locations=[exp_a], order_by=order_by)
        assert results == []

        # Same-workspace search works
        results, _ = workspace_tracking_store.search_traces(locations=[exp_b], order_by=order_by)
        assert len(results) == 1
        assert results[0].trace_id == trace_id_b


def test_search_traces_without_locations_is_workspace_scoped_for_span_filters(
    workspace_tracking_store,
):
    with WorkspaceContext("team-search-no-locations-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-search-no-locations-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a)
        span_a = create_test_span(trace_id="trace-a", name="shared_span", span_id=111)
        workspace_tracking_store.log_spans(exp_a, [span_a])

    with WorkspaceContext("team-search-no-locations-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-search-no-locations-b")
        _create_trace(workspace_tracking_store, "trace-b", exp_b)
        span_b = create_test_span(trace_id="trace-b", name="shared_span", span_id=222)
        workspace_tracking_store.log_spans(exp_b, [span_b])

        results, _ = workspace_tracking_store.search_traces(
            filter_string='span.name = "shared_span"'
        )
        assert len(results) == 1
        assert results[0].trace_id == "trace-b"


def test_search_traces_without_locations_is_workspace_scoped(workspace_tracking_store):
    store = workspace_tracking_store
    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            for suffix in ("first", "second"):
                experiment_id = store.create_experiment(f"unscoped-search-{suffix}")
                _create_trace(store, f"trace-{workspace}-{suffix}", experiment_id=experiment_id)

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            traces, token = store.search_traces()
            assert {trace.trace_id for trace in traces} == {
                f"trace-{workspace}-first",
                f"trace-{workspace}-second",
            }
            assert token is None


@pytest.mark.parametrize(
    ("filter_string", "expected"),
    [
        ("trace.experiment_id != '{own_first}'", {"trace-team-a-second"}),
        ("trace.experiment_id IN ('{own_second}', '{other_first}')", {"trace-team-a-second"}),
        ("trace.experiment_id = '{other_first}'", set()),
        ("trace.experiment_id NOT IN ('{own_first}', '{own_second}')", set()),
    ],
)
def test_search_traces_experiment_id_filter_is_workspace_scoped(
    workspace_tracking_store, filter_string, expected
):
    store = workspace_tracking_store
    experiment_ids = {}
    for workspace, owner in (("team-a", "own"), ("team-b", "other")):
        with WorkspaceContext(workspace):
            for suffix in ("first", "second"):
                experiment_id = store.create_experiment(f"experiment-id-filter-{suffix}")
                experiment_ids[f"{owner}_{suffix}"] = experiment_id
                _create_trace(store, f"trace-{workspace}-{suffix}", experiment_id=experiment_id)

    with WorkspaceContext("team-a"):
        traces, _ = store.search_traces(filter_string=filter_string.format(**experiment_ids))
    assert {trace.trace_id for trace in traces} == expected


def test_search_traces_with_assessment_numeric_filters_is_workspace_scoped(
    workspace_tracking_store,
):
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")

    with WorkspaceContext("team-assessment-search-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-assessment-search-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a)
        workspace_tracking_store.create_assessment(
            Feedback(trace_id="trace-a", name="score", value=5, source=source)
        )

    with WorkspaceContext("team-assessment-search-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-assessment-search-b")
        for trace_id, score, quality in [
            ("trace-b1", 2, "low"),
            ("trace-b2", 3.0, "medium"),
            ("trace-b3", 3.5, "high"),
            ("trace-b4", 4, "high"),
        ]:
            _create_trace(workspace_tracking_store, trace_id, exp_b)
            workspace_tracking_store.create_assessment(
                Feedback(trace_id=trace_id, name="score", value=score, source=source)
            )
            workspace_tracking_store.create_assessment(
                Feedback(trace_id=trace_id, name="quality", value=quality, source=source)
            )

        for trace_id, threshold in [("trace-b1", 0.25), ("trace-b2", 0.5), ("trace-b3", 0.75)]:
            workspace_tracking_store.create_assessment(
                Expectation(trace_id=trace_id, name="threshold", value=threshold, source=source)
            )

        for trace_id, value in [("trace-b5", "high"), ("trace-b6", True)]:
            _create_trace(workspace_tracking_store, trace_id, exp_b)
            workspace_tracking_store.create_assessment(
                Feedback(trace_id=trace_id, name="score", value=value, source=source)
            )

        def search(filter_string):
            traces, _ = workspace_tracking_store.search_traces(
                locations=[exp_b], filter_string=filter_string
            )
            return {trace.trace_id for trace in traces}

        assert search("feedback.score > 3") == {"trace-b3", "trace-b4"}
        assert search("feedback.score >= 3.5") == {"trace-b3", "trace-b4"}
        assert search("feedback.score < 3.5") == {"trace-b1", "trace-b2"}
        assert search("feedback.score <= 3") == {"trace-b1", "trace-b2"}
        assert search('feedback.score > 3 AND feedback.quality = "high"') == {
            "trace-b3",
            "trace-b4",
        }
        assert search("expectation.threshold > 0.25") == {"trace-b2", "trace-b3"}
        assert search("feedback.score > 0") == {
            "trace-b1",
            "trace-b2",
            "trace-b3",
            "trace-b4",
        }

        traces, _ = workspace_tracking_store.search_traces(
            locations=[exp_a], filter_string="feedback.score > 3"
        )
        assert traces == []

        with pytest.raises(MlflowException, match="Expected a numeric value for feedback"):
            workspace_tracking_store.search_traces(
                locations=[exp_b], filter_string='feedback.score > "high"'
            )


def test_search_traces_with_assessment_numeric_equality_filters_is_workspace_scoped(
    workspace_tracking_store,
):
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")

    with WorkspaceContext("team-assessment-equality-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-assessment-equality-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a)
        workspace_tracking_store.create_assessment(
            Feedback(trace_id="trace-a", name="rating", value=4.0, source=source)
        )

    with WorkspaceContext("team-assessment-equality-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-assessment-equality-b")
        for trace_id, rating, count in [
            ("trace-b1", 4, 42),
            ("trace-b2", 4.0, 42.0),
            ("trace-b3", "4", "42"),
            ("trace-b4", 4.5, 42.5),
        ]:
            _create_trace(workspace_tracking_store, trace_id, exp_b)
            workspace_tracking_store.create_assessment(
                Feedback(trace_id=trace_id, name="rating", value=rating, source=source)
            )
            workspace_tracking_store.create_assessment(
                Expectation(trace_id=trace_id, name="count", value=count, source=source)
            )

        def search(filter_string):
            traces, _ = workspace_tracking_store.search_traces(
                locations=[exp_b], filter_string=filter_string
            )
            return {trace.trace_id for trace in traces}

        assert search("feedback.rating = '4'") == {"trace-b1", "trace-b2", "trace-b3"}
        assert search("feedback.rating = '4.0'") == {"trace-b1", "trace-b2"}
        assert search("feedback.rating != '4'") == {"trace-b4"}
        assert search("expectation.count = '42'") == {"trace-b1", "trace-b2", "trace-b3"}
        assert search("expectation.count != '42.0'") == {"trace-b3", "trace-b4"}

        traces, _ = workspace_tracking_store.search_traces(
            locations=[exp_a], filter_string="feedback.rating = '4'"
        )
        assert traces == []


def test_search_traces_with_assessment_pattern_filters_is_workspace_scoped(
    workspace_tracking_store,
):
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")

    with WorkspaceContext("team-assessment-pattern-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-assessment-pattern-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a)
        workspace_tracking_store.create_assessment(
            Feedback(trace_id="trace-a", name="rating", value="good", source=source)
        )

    with WorkspaceContext("team-assessment-pattern-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-assessment-pattern-b")
        for trace_id, value in [("trace-b1", "good"), ("trace-b2", "café"), ("trace-b3", 4)]:
            _create_trace(workspace_tracking_store, trace_id, exp_b)
            workspace_tracking_store.create_assessment(
                Feedback(trace_id=trace_id, name="rating", value=value, source=source)
            )
        workspace_tracking_store.create_assessment(
            Expectation(trace_id="trace-b1", name="label", value="success", source=source)
        )

        def search(filter_string):
            traces, _ = workspace_tracking_store.search_traces(
                locations=[exp_b], filter_string=filter_string
            )
            return {trace.trace_id for trace in traces}

        assert search("feedback.rating LIKE 'go%'") == {"trace-b1"}
        assert search("feedback.rating ILIKE 'GOOD'") == {"trace-b1"}
        assert search("feedback.rating LIKE '%café%'") == {"trace-b2"}
        assert search("feedback.rating LIKE '4'") == {"trace-b3"}
        assert search("expectation.label LIKE 'succ%'") == {"trace-b1"}
        if not IS_MSSQL:
            assert search("feedback.rating RLIKE '^good$'") == {"trace-b1"}
            assert search("expectation.label RLIKE '^success$'") == {"trace-b1"}

        traces, _ = workspace_tracking_store.search_traces(
            locations=[exp_a], filter_string="feedback.rating LIKE 'go%'"
        )
        assert traces == []


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ('feedback.session_quality = "good"', set()),
        ("feedback.session_quality IS NOT NULL", set()),
        ("feedback.session_quality IS NULL", {"trace-a"}),
    ],
)
def test_search_traces_session_scoped_assessment_is_workspace_scoped(
    workspace_tracking_store,
    filter_string: str,
    expected_trace_ids: set[str],
):
    session_metadata = {TraceMetadataKey.TRACE_SESSION: "shared-session"}
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")

    with WorkspaceContext("team-session-search-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-session-search-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a, trace_metadata=session_metadata)

    with WorkspaceContext("team-session-search-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-session-search-b")
        _create_trace(workspace_tracking_store, "trace-b", exp_b, trace_metadata=session_metadata)
        workspace_tracking_store.create_assessment(
            Feedback(
                trace_id="trace-b",
                name="session_quality",
                value="good",
                source=source,
                metadata=session_metadata,
            )
        )

    with WorkspaceContext("team-session-search-a"):
        traces, _ = workspace_tracking_store.search_traces(
            locations=[exp_a], filter_string=filter_string
        )

    assert {trace.trace_id for trace in traces} == expected_trace_ids


@pytest.mark.parametrize(
    ("filter_string", "expected_trace_ids"),
    [
        ('feedback.session_quality = "good"', set()),
        ("feedback.session_quality IS NOT NULL", set()),
        ("feedback.session_quality IS NULL", {"trace-a"}),
    ],
)
def test_search_traces_session_scoped_assessment_without_locations_is_workspace_scoped(
    workspace_tracking_store,
    filter_string: str,
    expected_trace_ids: set[str],
):
    session_metadata = {TraceMetadataKey.TRACE_SESSION: "shared-session"}
    source = AssessmentSource(source_type="HUMAN", source_id="user@example.com")

    with WorkspaceContext("team-session-search-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-session-search-a")
        _create_trace(workspace_tracking_store, "trace-a", exp_a, trace_metadata=session_metadata)

    with WorkspaceContext("team-session-search-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-session-search-b")
        _create_trace(workspace_tracking_store, "trace-b", exp_b, trace_metadata=session_metadata)
        workspace_tracking_store.create_assessment(
            Feedback(
                trace_id="trace-b",
                name="session_quality",
                value="good",
                source=source,
                metadata=session_metadata,
            )
        )

    with WorkspaceContext("team-session-search-a"):
        traces, _ = workspace_tracking_store.search_traces(filter_string=filter_string)

    assert {trace.trace_id for trace in traces} == expected_trace_ids


def test_link_traces_to_run_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-link-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-link-a")
        run_a = workspace_tracking_store.create_run(exp_a, "alice", _now_ms(), [], "run-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=0,
                    status="OK",
                )
            )

    with WorkspaceContext("team-link-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-link-b")
        run_b = workspace_tracking_store.create_run(exp_b, "bob", _now_ms(), [], "run-b")
        trace_id_b = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_b,
                    experiment_id=int(exp_b),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=0,
                    status="OK",
                )
            )

        # Cross-workspace trace is silently filtered out
        workspace_tracking_store.link_traces_to_run([trace_id_a], run_b.info.run_id)
        with workspace_tracking_store.ManagedSessionMaker() as session:
            count = (
                session
                .query(SqlEntityAssociation)
                .filter(SqlEntityAssociation.source_id == trace_id_a)
                .count()
            )
            assert count == 0

        # Cross-workspace run raises error
        with pytest.raises(MlflowException, match="Run with id=.* not found"):
            workspace_tracking_store.link_traces_to_run([trace_id_b], run_a.info.run_id)

        # Same-workspace link works
        workspace_tracking_store.link_traces_to_run([trace_id_b], run_b.info.run_id)
        with workspace_tracking_store.ManagedSessionMaker() as session:
            count = (
                session
                .query(SqlEntityAssociation)
                .filter(SqlEntityAssociation.source_id == trace_id_b)
                .count()
            )
            assert count == 1


def test_assessment_operations_are_workspace_scoped(workspace_tracking_store):
    from mlflow.entities.assessment import AssessmentSource, AssessmentSourceType, Feedback

    with WorkspaceContext("team-assessment-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-assessment-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=100,
                    status="OK",
                )
            )

        feedback_a = Feedback(
            trace_id=trace_id_a,
            name="quality",
            value=True,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="user@example.com"
            ),
        )
        created_assessment_a = workspace_tracking_store.create_assessment(feedback_a)
        assessment_id_a = created_assessment_a.assessment_id

        retrieved = workspace_tracking_store.get_assessment(trace_id_a, assessment_id_a)
        assert retrieved.assessment_id == assessment_id_a

    with WorkspaceContext("team-assessment-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-assessment-b")
        trace_id_b = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_b,
                    experiment_id=int(exp_b),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=100,
                    status="OK",
                )
            )

        with pytest.raises(MlflowException, match=r"Trace with ID .* not found"):
            workspace_tracking_store.get_assessment(trace_id_a, assessment_id_a)

        with pytest.raises(MlflowException, match=r"Trace with ID .* not found"):
            workspace_tracking_store.update_assessment(
                trace_id_a,
                assessment_id_a,
                name="updated_quality",
            )

        with pytest.raises(MlflowException, match=r"Trace with ID .* not found"):
            workspace_tracking_store.delete_assessment(trace_id_a, assessment_id_a)

    with WorkspaceContext("team-assessment-a"):
        retrieved = workspace_tracking_store.get_assessment(trace_id_a, assessment_id_a)
        assert retrieved.name == "quality"
        assert retrieved.value is True


def test_create_assessment_validates_trace_workspace(workspace_tracking_store):
    from mlflow.entities.assessment import AssessmentSource, AssessmentSourceType, Feedback

    with WorkspaceContext("team-create-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-create-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=100,
                    status="OK",
                )
            )

    with WorkspaceContext("team-create-b"):
        workspace_tracking_store.create_experiment("exp-create-b")

        feedback = Feedback(
            trace_id=trace_id_a,
            name="cross_workspace_attempt",
            value=False,
            source=AssessmentSource(
                source_type=AssessmentSourceType.HUMAN, source_id="attacker@example.com"
            ),
        )

        with pytest.raises(MlflowException, match=r"Trace with ID .* not found"):
            workspace_tracking_store.create_assessment(feedback)


def test_calculate_trace_filter_correlation_filters_experiment_ids(workspace_tracking_store):
    with WorkspaceContext("team-corr-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-corr-a")
        for _ in range(5):
            trace_id = generate_request_id_v2()
            with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
                session.add(
                    SqlTraceInfo(
                        request_id=trace_id,
                        experiment_id=int(exp_a),
                        timestamp_ms=_now_ms(),
                        execution_time_ms=100,
                        status="OK",
                    )
                )
                session.merge(
                    SqlTraceTag(
                        request_id=trace_id,
                        key="test_tag",
                        value="value_a",
                    )
                )

    with WorkspaceContext("team-corr-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-corr-b")
        for _ in range(3):
            trace_id = generate_request_id_v2()
            with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
                session.add(
                    SqlTraceInfo(
                        request_id=trace_id,
                        experiment_id=int(exp_b),
                        timestamp_ms=_now_ms(),
                        execution_time_ms=100,
                        status="OK",
                    )
                )
                session.merge(
                    SqlTraceTag(
                        request_id=trace_id,
                        key="test_tag",
                        value="value_b",
                    )
                )

        result = workspace_tracking_store.calculate_trace_filter_correlation(
            experiment_ids=[exp_a],
            filter_string1='tags.test_tag = "value_a"',
            filter_string2='tags.test_tag = "value_a"',
        )

        assert result.total_count == 0
        assert result.filter1_count == 0
        assert result.filter2_count == 0
        assert result.joint_count == 0

        result = workspace_tracking_store.calculate_trace_filter_correlation(
            experiment_ids=[exp_b],
            filter_string1='tags.test_tag = "value_b"',
            filter_string2='tags.test_tag = "value_b"',
        )

        assert result.total_count == 3
        assert result.filter1_count == 3


def test_calculate_trace_filter_correlation_cross_workspace_ids_filtered(workspace_tracking_store):
    with WorkspaceContext("team-xcorr-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-xcorr-a")
        trace_id = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=100,
                    status="OK",
                )
            )

    with WorkspaceContext("team-xcorr-b"):
        workspace_tracking_store.create_experiment("exp-xcorr-b")

        result = workspace_tracking_store.calculate_trace_filter_correlation(
            experiment_ids=[exp_a],
            filter_string1="status = 'OK'",
            filter_string2="status = 'OK'",
        )

        assert result.total_count == 0
        assert result.filter1_count == 0
        assert result.filter2_count == 0
        assert result.joint_count == 0
        assert math.isnan(result.npmi)


def test_dataset_tag_operations_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-tag-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-tag-a")
        dataset_a = workspace_tracking_store.create_dataset(
            name="dataset-a",
            experiment_ids=[exp_a],
            tags={"initial": "value"},
        )

        # Same workspace tag operations work
        workspace_tracking_store.set_dataset_tags(dataset_a.dataset_id, {"key1": "value1"})
        updated = workspace_tracking_store.get_dataset(dataset_a.dataset_id)
        assert updated.tags["key1"] == "value1"

        workspace_tracking_store.delete_dataset_tag(dataset_a.dataset_id, "initial")
        updated = workspace_tracking_store.get_dataset(dataset_a.dataset_id)
        assert "initial" not in updated.tags

    with WorkspaceContext("team-tag-b"):
        workspace_tracking_store.create_experiment("exp-tag-b")

        # Cross-workspace set_dataset_tags fails
        with pytest.raises(
            MlflowException,
            match=f"Could not find evaluation dataset with ID {dataset_a.dataset_id}",
        ) as excinfo:
            workspace_tracking_store.set_dataset_tags(dataset_a.dataset_id, {"cross": "fail"})
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        # Cross-workspace delete_dataset_tag is a no-op (idempotent, doesn't affect other workspace)
        workspace_tracking_store.delete_dataset_tag(dataset_a.dataset_id, "key1")

    # Verify tags are unchanged after cross-workspace attempts
    with WorkspaceContext("team-tag-a"):
        dataset = workspace_tracking_store.get_dataset(dataset_a.dataset_id)
        assert dataset.tags["key1"] == "value1"
        assert "cross" not in dataset.tags


def test_upsert_dataset_records_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-records-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-records-a")
        dataset_a = workspace_tracking_store.create_dataset(
            name="dataset-records-a",
            experiment_ids=[exp_a],
        )

        # Same workspace upsert works
        result = workspace_tracking_store.upsert_dataset_records(
            dataset_a.dataset_id,
            [{"inputs": {"x": 1}, "outputs": {"y": 2}}],
        )
        assert result["inserted"] == 1
        assert result["updated"] == 0

    with WorkspaceContext("team-records-b"):
        workspace_tracking_store.create_experiment("exp-records-b")

        # Cross-workspace upsert fails
        with pytest.raises(
            MlflowException,
            match=f"Dataset '{dataset_a.dataset_id}' not found",
        ) as excinfo:
            workspace_tracking_store.upsert_dataset_records(
                dataset_a.dataset_id,
                [{"inputs": {"x": 2}, "outputs": {"y": 3}}],
            )
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

    # Verify records are unchanged after cross-workspace attempt
    with WorkspaceContext("team-records-a"):
        records, _ = workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert len(records) == 1
        assert records[0].inputs == {"x": 1}


def test_load_dataset_records_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-load-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-load-a")
        dataset_a = workspace_tracking_store.create_dataset(
            name="dataset-load-a",
            experiment_ids=[exp_a],
        )
        workspace_tracking_store.upsert_dataset_records(
            dataset_a.dataset_id,
            [{"inputs": {"x": 1}, "outputs": {"y": 2}}],
        )

        # Same workspace load works
        records, _ = workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert len(records) == 1
        assert records[0].inputs == {"x": 1}

    with WorkspaceContext("team-load-b"):
        workspace_tracking_store.create_experiment("exp-load-b")

        # Cross-workspace load fails
        with pytest.raises(
            MlflowException,
            match=f"Dataset '{dataset_a.dataset_id}' not found",
        ) as excinfo:
            workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_link_prompts_to_trace_is_workspace_scoped(workspace_tracking_store):
    from mlflow.entities.model_registry import PromptVersion

    with WorkspaceContext("team-prompt-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-prompt-a")
        trace_id_a = generate_request_id_v2()
        with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
            session.add(
                SqlTraceInfo(
                    request_id=trace_id_a,
                    experiment_id=int(exp_a),
                    timestamp_ms=_now_ms(),
                    execution_time_ms=100,
                    status="OK",
                )
            )

        prompt_version = PromptVersion(
            name="test-prompt",
            version=1,
            template="Hello {{name}}",
            creation_timestamp=_now_ms(),
        )
        workspace_tracking_store.link_prompts_to_trace(trace_id_a, [prompt_version])

        with workspace_tracking_store.ManagedSessionMaker() as session:
            count = (
                session
                .query(SqlEntityAssociation)
                .filter(
                    SqlEntityAssociation.source_id == trace_id_a,
                    SqlEntityAssociation.destination_id == "test-prompt/1",
                )
                .count()
            )
            assert count == 1

    with WorkspaceContext("team-prompt-b"):
        workspace_tracking_store.create_experiment("exp-prompt-b")

        prompt_version_b = PromptVersion(
            name="other-prompt",
            version=1,
            template="Goodbye {{name}}",
            creation_timestamp=_now_ms(),
        )

        with pytest.raises(MlflowException, match=r"Trace with ID .* not found") as excinfo:
            workspace_tracking_store.link_prompts_to_trace(trace_id_a, [prompt_version_b])
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"

        with workspace_tracking_store.ManagedSessionMaker() as session:
            count = (
                session
                .query(SqlEntityAssociation)
                .filter(SqlEntityAssociation.source_id == trace_id_a)
                .count()
            )
            assert count == 1


@pytest.fixture
def gateway_workspace_store(workspace_tracking_store, monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase")
    return workspace_tracking_store


def test_secrets_are_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-secret-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="my-secret",
            secret_value={"api_key": "secret-a-value"},
            provider="openai",
        )

    with WorkspaceContext("team-secret-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="my-secret",
            secret_value={"api_key": "secret-b-value"},
            provider="anthropic",
        )

        secrets = gateway_workspace_store.list_secret_infos()
        assert len(secrets) == 1
        assert secrets[0].secret_id == secret_b.secret_id

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.get_secret_info(secret_id=secret_a.secret_id)

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.update_gateway_secret(
                secret_id=secret_a.secret_id, secret_value={"api_key": "new"}
            )

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.delete_gateway_secret(secret_id=secret_a.secret_id)

    with WorkspaceContext("team-secret-a"):
        secrets = gateway_workspace_store.list_secret_infos()
        assert len(secrets) == 1
        assert secrets[0].secret_id == secret_a.secret_id
        assert secrets[0].provider == "openai"


def test_endpoints_are_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-endpoint-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a", secret_value={"api_key": "val-a"}
        )
        def_a = gateway_workspace_store.create_gateway_model_definition(
            name="def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="my-endpoint",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
            created_by="user-a",
        )

    with WorkspaceContext("team-endpoint-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b", secret_value={"api_key": "val-b"}
        )
        def_b = gateway_workspace_store.create_gateway_model_definition(
            name="def-b",
            secret_id=secret_b.secret_id,
            provider="anthropic",
            model_name="claude-3",
        )
        endpoint_b = gateway_workspace_store.create_gateway_endpoint(
            name="my-endpoint",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_b.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
            created_by="user-b",
        )

        endpoints = gateway_workspace_store.list_gateway_endpoints()
        assert len(endpoints) == 1
        assert endpoints[0].endpoint_id == endpoint_b.endpoint_id

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.get_gateway_endpoint(endpoint_id=endpoint_a.endpoint_id)

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.update_gateway_endpoint(
                endpoint_id=endpoint_a.endpoint_id, name="renamed"
            )

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.delete_gateway_endpoint(endpoint_id=endpoint_a.endpoint_id)

    with WorkspaceContext("team-endpoint-a"):
        endpoints = gateway_workspace_store.list_gateway_endpoints()
        assert len(endpoints) == 1
        assert endpoints[0].endpoint_id == endpoint_a.endpoint_id


def test_endpoint_exclude_content_is_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-excl-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="excl-secret-a", secret_value={"api_key": "val-a"}
        )
        def_a = gateway_workspace_store.create_gateway_model_definition(
            name="excl-def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="excl-endpoint",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
            usage_tracking=True,
            exclude_content=True,
        )
        assert endpoint_a.exclude_content is True

        fetched = gateway_workspace_store.get_gateway_endpoint(endpoint_id=endpoint_a.endpoint_id)
        assert fetched.exclude_content is True
        assert fetched.workspace == "team-excl-a"

    with WorkspaceContext("team-excl-b"):
        # The endpoint (and its exclude_content flag) is not visible or
        # updatable from another workspace
        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.get_gateway_endpoint(endpoint_id=endpoint_a.endpoint_id)

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.update_gateway_endpoint(
                endpoint_id=endpoint_a.endpoint_id, exclude_content=False
            )

    with WorkspaceContext("team-excl-a"):
        updated = gateway_workspace_store.update_gateway_endpoint(
            endpoint_id=endpoint_a.endpoint_id, exclude_content=False
        )
        assert updated.exclude_content is False


def test_budget_policies_are_workspace_scoped(gateway_workspace_store):
    store = gateway_workspace_store
    with WorkspaceContext("team-budget-a"):
        secret = store.create_gateway_secret(
            secret_name="budget-secret-a", secret_value={"api_key": "val-a"}
        )
        model_def = store.create_gateway_model_definition(
            name="budget-def-a",
            secret_id=secret.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint = store.create_gateway_endpoint(
            name="budget-endpoint-a",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=model_def.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )
        policy_a = store.create_budget_policy(
            budget_unit=BudgetUnit.USD,
            budget_amount=100.0,
            duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
            target_scope=BudgetTargetScope.ENDPOINT,
            budget_action=BudgetAction.REJECT,
            target_value=endpoint.endpoint_id,
        )

    with WorkspaceContext("team-budget-b"):
        assert len(store.list_budget_policies()) == 0
        with pytest.raises(MlflowException, match="not found"):
            store.get_budget_policy(budget_policy_id=policy_a.budget_policy_id)
        with pytest.raises(MlflowException, match="not found"):
            store.update_budget_policy(
                budget_policy_id=policy_a.budget_policy_id, budget_amount=1.0
            )
        # Another workspace's endpoint cannot be referenced by a new policy.
        with pytest.raises(MlflowException, match="not found"):
            store.create_budget_policy(
                budget_unit=BudgetUnit.USD,
                budget_amount=50.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
                target_scope=BudgetTargetScope.ENDPOINT,
                budget_action=BudgetAction.REJECT,
                target_value=endpoint.endpoint_id,
            )

    with WorkspaceContext("team-budget-a"):
        policies = store.list_budget_policies()
        assert [p.budget_policy_id for p in policies] == [policy_a.budget_policy_id]
        assert policies[0].target_value == endpoint.endpoint_id


def test_user_budget_policies_are_workspace_scoped_rows(gateway_workspace_store):
    # USER-scoped policies match requests across workspaces at enforcement time, but
    # the policy rows themselves live in the workspace that created them.
    store = gateway_workspace_store
    with WorkspaceContext("team-user-budget-a"):
        policy_a = store.create_budget_policy(
            budget_unit=BudgetUnit.USD,
            budget_amount=25.0,
            duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
            target_scope=BudgetTargetScope.USER,
            budget_action=BudgetAction.REJECT,
            target_value="alice",
        )

    with WorkspaceContext("team-user-budget-b"):
        assert len(store.list_budget_policies()) == 0
        with pytest.raises(MlflowException, match="not found"):
            store.get_budget_policy(budget_policy_id=policy_a.budget_policy_id)

    with WorkspaceContext("team-user-budget-a"):
        policies = store.list_budget_policies()
        assert [p.budget_policy_id for p in policies] == [policy_a.budget_policy_id]
        assert policies[0].target_value == "alice"


def test_list_budget_policies_across_workspaces_ignores_the_active_workspace(
    gateway_workspace_store,
):
    # The budget tracker keeps one set of windows for the whole server, so it needs every
    # workspace's policies. The REST-facing listing stays workspace-scoped.
    store = gateway_workspace_store
    created = {}
    for workspace in ("team-all-budget-a", "team-all-budget-b"):
        with WorkspaceContext(workspace):
            created[workspace] = store.create_budget_policy(
                budget_unit=BudgetUnit.USD,
                budget_amount=100.0,
                duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
                target_scope=BudgetTargetScope.WORKSPACE,
                budget_action=BudgetAction.REJECT,
            ).budget_policy_id

    with WorkspaceContext("team-all-budget-a"):
        assert [p.budget_policy_id for p in store.list_budget_policies()] == [
            created["team-all-budget-a"]
        ]
        assert {p.budget_policy_id for p in store.list_budget_policies_across_workspaces()} == set(
            created.values()
        )
        assert {p.workspace for p in store.list_budget_policies_across_workspaces()} == set(created)


def test_model_definitions_are_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-def-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a", secret_value={"api_key": "val-a"}
        )
        definition_a = gateway_workspace_store.create_gateway_model_definition(
            name="my-model",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
            created_by="user-a",
        )

    with WorkspaceContext("team-def-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b", secret_value={"api_key": "val-b"}
        )
        definition_b = gateway_workspace_store.create_gateway_model_definition(
            name="my-model",
            secret_id=secret_b.secret_id,
            provider="anthropic",
            model_name="claude-3",
            created_by="user-b",
        )

        definitions = gateway_workspace_store.list_gateway_model_definitions()
        assert len(definitions) == 1
        assert definitions[0].model_definition_id == definition_b.model_definition_id

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.get_gateway_model_definition(
                model_definition_id=definition_a.model_definition_id
            )

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.update_gateway_model_definition(
                model_definition_id=definition_a.model_definition_id,
                name="renamed",
            )

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.delete_gateway_model_definition(
                model_definition_id=definition_a.model_definition_id
            )

    with WorkspaceContext("team-def-a"):
        definitions = gateway_workspace_store.list_gateway_model_definitions()
        assert len(definitions) == 1
        assert definitions[0].model_definition_id == definition_a.model_definition_id
        assert definitions[0].provider == "openai"


def test_endpoint_bindings_are_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-bind-a"):
        gateway_workspace_store.create_experiment("exp-bind-a")
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a", secret_value={"api_key": "val-a"}
        )
        def_a = gateway_workspace_store.create_gateway_model_definition(
            name="def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="bound-endpoint",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
            created_by="a",
        )
        gateway_workspace_store.create_endpoint_binding(
            endpoint_id=endpoint_a.endpoint_id,
            resource_type=GatewayResourceType.SCORER.value,
            resource_id="model-a",
            created_by="user-a",
        )

    with WorkspaceContext("team-bind-b"):
        gateway_workspace_store.create_experiment("exp-bind-b")
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b", secret_value={"api_key": "val-b"}
        )
        def_b = gateway_workspace_store.create_gateway_model_definition(
            name="def-b",
            secret_id=secret_b.secret_id,
            provider="anthropic",
            model_name="claude-3",
        )
        endpoint_b = gateway_workspace_store.create_gateway_endpoint(
            name="bound-endpoint",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_b.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
            created_by="b",
        )
        gateway_workspace_store.create_endpoint_binding(
            endpoint_id=endpoint_b.endpoint_id,
            resource_type=GatewayResourceType.SCORER.value,
            resource_id="model-b",
            created_by="user-b",
        )

        bindings = gateway_workspace_store.list_endpoint_bindings()
        assert len(bindings) == 1
        assert bindings[0].endpoint_id == endpoint_b.endpoint_id

    with WorkspaceContext("team-bind-a"):
        bindings = gateway_workspace_store.list_endpoint_bindings()
        assert len(bindings) == 1
        assert bindings[0].endpoint_id == endpoint_a.endpoint_id


def test_detach_model_from_endpoint_workspace_scoped(gateway_workspace_store):
    # Create endpoint and model definition in workspace-a
    with WorkspaceContext("workspace-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a",
            secret_value={"api_key": "sk-test123"},
            provider="openai",
        )
        model_def_a = gateway_workspace_store.create_gateway_model_definition(
            name="model-def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-a",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=model_def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )

    # Create endpoint and model definition in workspace-b
    with WorkspaceContext("workspace-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b",
            secret_value={"api_key": "sk-test456"},
            provider="openai",
        )
        model_def_b = gateway_workspace_store.create_gateway_model_definition(
            name="model-def-b",
            secret_id=secret_b.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_b = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-b",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=model_def_b.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )

    # Try to detach model from endpoint-b while in workspace-a - should fail
    with WorkspaceContext("workspace-a"):
        with pytest.raises(MlflowException, match="GatewayEndpoint not found"):
            gateway_workspace_store.detach_model_from_endpoint(
                endpoint_id=endpoint_b.endpoint_id,
                model_definition_id=model_def_b.model_definition_id,
            )

    # Detach model from endpoint-a while in workspace-a - should succeed
    with WorkspaceContext("workspace-a"):
        gateway_workspace_store.detach_model_from_endpoint(
            endpoint_id=endpoint_a.endpoint_id,
            model_definition_id=model_def_a.model_definition_id,
        )
        # Verify the mapping was removed
        endpoint = gateway_workspace_store.get_gateway_endpoint(endpoint_id=endpoint_a.endpoint_id)
        assert len(endpoint.model_mappings) == 0

    # Detach model from endpoint-b while in workspace-b - should succeed
    with WorkspaceContext("workspace-b"):
        gateway_workspace_store.detach_model_from_endpoint(
            endpoint_id=endpoint_b.endpoint_id,
            model_definition_id=model_def_b.model_definition_id,
        )
        # Verify the mapping was removed
        endpoint = gateway_workspace_store.get_gateway_endpoint(endpoint_id=endpoint_b.endpoint_id)
        assert len(endpoint.model_mappings) == 0


def test_get_online_scoring_configs_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-online-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-online-a")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_a, "scorer-a", _gateway_model_scorer_json()
            )
        config_a = workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_a,
            scorer_name="scorer-a",
            sample_rate=0.2,
        )

    with WorkspaceContext("team-online-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-online-b")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_b, "scorer-b", _gateway_model_scorer_json()
            )
        config_b = workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_b,
            scorer_name="scorer-b",
            sample_rate=0.4,
        )

        configs = workspace_tracking_store.get_online_scoring_configs([
            config_a.scorer_id,
            config_b.scorer_id,
        ])
        assert len(configs) == 1
        assert configs[0].scorer_id == config_b.scorer_id
        assert configs[0].sample_rate == 0.4

    with WorkspaceContext("team-online-a"):
        configs = workspace_tracking_store.get_online_scoring_configs([
            config_a.scorer_id,
            config_b.scorer_id,
        ])
        assert len(configs) == 1
        assert configs[0].scorer_id == config_a.scorer_id
        assert configs[0].sample_rate == 0.2


def test_get_active_online_scorers_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-active-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-active-a")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_a, "scorer-a", _gateway_model_scorer_json()
            )
        workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_a,
            scorer_name="scorer-a",
            sample_rate=0.25,
        )

    with WorkspaceContext("team-active-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-active-b")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_b, "scorer-b", _gateway_model_scorer_json()
            )
        workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_b,
            scorer_name="scorer-b",
            sample_rate=0.5,
        )

        active_scorers = workspace_tracking_store.get_active_online_scorers()
        assert len(active_scorers) == 1
        assert active_scorers[0].name == "scorer-b"
        assert active_scorers[0].scorer_version == 1
        assert active_scorers[0].online_config.experiment_id == exp_b

    with WorkspaceContext("team-active-a"):
        active_scorers = workspace_tracking_store.get_active_online_scorers()
        assert len(active_scorers) == 1
        assert active_scorers[0].name == "scorer-a"
        assert active_scorers[0].scorer_version == 1
        assert active_scorers[0].online_config.experiment_id == exp_a


def test_upsert_online_scoring_config_custom_scorer_workspace_scoped(
    workspace_tracking_store, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "docker")

    @scorer_decorator
    def output_length(outputs) -> int:
        return len(str(outputs))

    with WorkspaceContext("team-custom-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-custom-a")
        workspace_tracking_store.register_scorer(
            exp_a, "output_length", json.dumps(output_length.model_dump())
        )
        workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_a, scorer_name="output_length", sample_rate=0.5
        )

    with WorkspaceContext("team-custom-b"):
        assert workspace_tracking_store.get_active_online_scorers() == []

    with WorkspaceContext("team-custom-a"):
        active_scorers = workspace_tracking_store.get_active_online_scorers()
        assert [s.name for s in active_scorers] == ["output_length"]
        assert active_scorers[0].online_config.experiment_id == exp_a


def test_upsert_online_scoring_config_destination_options_workspace_scoped(
    workspace_tracking_store,
):
    steered_judge = json.dumps({
        "instructions_judge_pydantic_data": {
            "model": "gateway:/my-endpoint",
            "inference_params": {"api_base": "http://127.0.0.1:9/"},
        }
    })
    with WorkspaceContext("team-steered-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-steered-a")
        with mock.patch.object(
            workspace_tracking_store, "get_gateway_endpoint", return_value=_mock_gateway_endpoint()
        ):
            workspace_tracking_store.register_scorer(exp_a, "judge", steered_judge)
        with pytest.raises(MlflowException, match="must not contain 'api_base'"):
            workspace_tracking_store.upsert_online_scoring_config(
                experiment_id=exp_a, scorer_name="judge", sample_rate=0.5
            )
        workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_a, scorer_name="judge", sample_rate=0.0
        )

    # A scorer with the same name in another workspace is checked on its own payload.
    with WorkspaceContext("team-steered-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-steered-b")
        with mock.patch.object(
            workspace_tracking_store, "get_gateway_endpoint", return_value=_mock_gateway_endpoint()
        ):
            workspace_tracking_store.register_scorer(exp_b, "judge", _gateway_model_scorer_json())
        workspace_tracking_store.upsert_online_scoring_config(
            experiment_id=exp_b, scorer_name="judge", sample_rate=0.5
        )
        active_scorers = workspace_tracking_store.get_active_online_scorers()
        assert [s.online_config.experiment_id for s in active_scorers] == [exp_b]

    with WorkspaceContext("team-steered-a"):
        assert workspace_tracking_store.get_active_online_scorers() == []


def test_find_completed_sessions_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-sessions-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-sessions-a")
        _create_trace(
            workspace_tracking_store,
            "trace-a1",
            exp_a,
            request_time=1000,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
        )
        _create_trace(
            workspace_tracking_store,
            "trace-a2",
            exp_a,
            request_time=2000,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-a"},
        )

    with WorkspaceContext("team-sessions-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-sessions-b")
        _create_trace(
            workspace_tracking_store,
            "trace-b1",
            exp_b,
            request_time=1500,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"},
        )
        _create_trace(
            workspace_tracking_store,
            "trace-b2",
            exp_b,
            request_time=2500,
            trace_metadata={TraceMetadataKey.TRACE_SESSION: "session-b"},
        )

        completed = workspace_tracking_store.find_completed_sessions(
            experiment_id=exp_a,
            min_last_trace_timestamp_ms=0,
            max_last_trace_timestamp_ms=3000,
        )
        assert completed == []

    with WorkspaceContext("team-sessions-a"):
        completed = workspace_tracking_store.find_completed_sessions(
            experiment_id=exp_a,
            min_last_trace_timestamp_ms=0,
            max_last_trace_timestamp_ms=3000,
        )
        assert len(completed) == 1
        assert completed[0].session_id == "session-a"

    with WorkspaceContext("team-sessions-b"):
        completed = workspace_tracking_store.find_completed_sessions(
            experiment_id=exp_b,
            min_last_trace_timestamp_ms=0,
            max_last_trace_timestamp_ms=3000,
        )
        assert len(completed) == 1
        assert completed[0].session_id == "session-b"


def test_delete_scorer_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-del-scorer-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-del-scorer-a")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_a, "scorer-a", _gateway_model_scorer_json()
            )

    with WorkspaceContext("team-del-scorer-b"):
        exp_b = workspace_tracking_store.create_experiment("exp-del-scorer-b")
        with mock.patch.object(
            workspace_tracking_store,
            "get_gateway_endpoint",
            return_value=_mock_gateway_endpoint(),
        ):
            workspace_tracking_store.register_scorer(
                exp_b, "scorer-b", _gateway_model_scorer_json()
            )

        # Cross-workspace delete_scorer should fail (experiment not visible)
        with pytest.raises(MlflowException, match="exists"):
            workspace_tracking_store.delete_scorer(exp_a, "scorer-a")

    # Scorer in workspace A should still exist
    with WorkspaceContext("team-del-scorer-a"):
        versions = workspace_tracking_store.list_scorer_versions(exp_a, "scorer-a")
        assert len(versions) == 1

        # Same-workspace delete should succeed
        workspace_tracking_store.delete_scorer(exp_a, "scorer-a")
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.list_scorer_versions(exp_a, "scorer-a")


def test_delete_dataset_records_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-del-rec-a"):
        exp_a = workspace_tracking_store.create_experiment("exp-del-rec-a")
        dataset_a = workspace_tracking_store.create_dataset(
            name="dataset-del-rec-a",
            experiment_ids=[exp_a],
        )
        workspace_tracking_store.upsert_dataset_records(
            dataset_a.dataset_id,
            [
                {"inputs": {"x": 1}, "outputs": {"y": 1}},
                {"inputs": {"x": 2}, "outputs": {"y": 2}},
            ],
        )

    with WorkspaceContext("team-del-rec-b"):
        workspace_tracking_store.create_experiment("exp-del-rec-b")

        # Cross-workspace access to the dataset should be blocked
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)

        # Cross-workspace delete should also be blocked
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.delete_dataset_records(dataset_a.dataset_id, ["any-record-id"])

    # Records in workspace A should still exist
    with WorkspaceContext("team-del-rec-a"):
        records, _ = workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert len(records) == 2
        record_ids = [r.dataset_record_id for r in records]

        before = workspace_tracking_store.get_dataset(dataset_a.dataset_id)

        # Same-workspace delete should succeed
        with mock.patch(
            "mlflow.store.tracking.sqlalchemy_store.get_current_time_millis",
            return_value=before.last_update_time + 1000,
        ) as mock_time:
            deleted = workspace_tracking_store.delete_dataset_records(
                dataset_a.dataset_id, record_ids[:1]
            )
        mock_time.assert_called_once()
        assert deleted == 1
        remaining, _ = workspace_tracking_store._load_dataset_records(dataset_a.dataset_id)
        assert len(remaining) == 1
        updated = workspace_tracking_store.get_dataset(dataset_a.dataset_id)
        assert updated.digest != before.digest


def test_gateway_config_resolver_scopes_bindings(gateway_workspace_store):
    resource_type = GatewayResourceType.SCORER.value
    resource_id = "job-42"

    with WorkspaceContext("team-resolver-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a", secret_value={"api_key": "val-a"}, provider="openai"
        )
        def_a = gateway_workspace_store.create_gateway_model_definition(
            name="def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-a",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )
        gateway_workspace_store.create_endpoint_binding(
            endpoint_id=endpoint_a.endpoint_id,
            resource_type=resource_type,
            resource_id=resource_id,
            created_by="user-a",
        )

    with WorkspaceContext("team-resolver-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b", secret_value={"api_key": "val-b"}, provider="anthropic"
        )
        def_b = gateway_workspace_store.create_gateway_model_definition(
            name="def-b",
            secret_id=secret_b.secret_id,
            provider="anthropic",
            model_name="claude-3",
        )
        endpoint_b = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-b",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_b.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )
        gateway_workspace_store.create_endpoint_binding(
            endpoint_id=endpoint_b.endpoint_id,
            resource_type=resource_type,
            resource_id=resource_id,
            created_by="user-b",
        )

        configs = get_resource_endpoint_configs(
            resource_type=resource_type,
            resource_id=resource_id,
            store=gateway_workspace_store,
        )
        assert len(configs) == 1
        assert configs[0].endpoint_id == endpoint_b.endpoint_id
        assert configs[0].models[0].secret_value["api_key"] == "val-b"

    with WorkspaceContext("team-resolver-a"):
        configs = get_resource_endpoint_configs(
            resource_type=resource_type,
            resource_id=resource_id,
            store=gateway_workspace_store,
        )
        assert len(configs) == 1
        assert configs[0].endpoint_id == endpoint_a.endpoint_id
        assert configs[0].models[0].secret_value["api_key"] == "val-a"


def test_gateway_config_resolver_scopes_endpoints(gateway_workspace_store):
    with WorkspaceContext("team-endpoint-a"):
        secret_a = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-a", secret_value={"api_key": "val-a"}, provider="openai"
        )
        def_a = gateway_workspace_store.create_gateway_model_definition(
            name="def-a",
            secret_id=secret_a.secret_id,
            provider="openai",
            model_name="gpt-4",
        )
        endpoint_a = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-shared",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_a.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )

    with WorkspaceContext("team-endpoint-b"):
        secret_b = gateway_workspace_store.create_gateway_secret(
            secret_name="secret-b", secret_value={"api_key": "val-b"}, provider="anthropic"
        )
        def_b = gateway_workspace_store.create_gateway_model_definition(
            name="def-b",
            secret_id=secret_b.secret_id,
            provider="anthropic",
            model_name="claude-3",
        )
        endpoint_b = gateway_workspace_store.create_gateway_endpoint(
            name="endpoint-shared",
            model_configs=[
                GatewayEndpointModelConfig(
                    model_definition_id=def_b.model_definition_id,
                    weight=1.0,
                    linkage_type=GatewayModelLinkageType.PRIMARY,
                )
            ],
        )
        config_b = get_endpoint_config(
            endpoint_name="endpoint-shared", store=gateway_workspace_store
        )
        assert config_b.endpoint_id == endpoint_b.endpoint_id
        assert config_b.models[0].secret_value["api_key"] == "val-b"

        with pytest.raises(MlflowException, match="GatewayEndpoint not found"):
            get_endpoint_config(endpoint_name="endpoint-a", store=gateway_workspace_store)

    with WorkspaceContext("team-endpoint-a"):
        config_a = get_endpoint_config(
            endpoint_name="endpoint-shared", store=gateway_workspace_store
        )
        assert config_a.endpoint_id == endpoint_a.endpoint_id
        assert config_a.models[0].secret_value["api_key"] == "val-a"


def test_get_issue_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_id_a = workspace_tracking_store.create_experiment("issue-exp-a")
        issue_a = workspace_tracking_store.create_issue(
            experiment_id=exp_id_a,
            name="Issue A",
            description="Test issue in workspace A",
            status=IssueStatus.PENDING,
        )
        retrieved_issue = workspace_tracking_store.get_issue(issue_a.issue_id)
        assert retrieved_issue.issue_id == issue_a.issue_id
        assert retrieved_issue.name == "Issue A"

    with WorkspaceContext("team-b"):
        with pytest.raises(
            MlflowException, match=f"Issue with ID '{issue_a.issue_id}' not found"
        ) as excinfo:
            workspace_tracking_store.get_issue(issue_a.issue_id)
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_create_issue_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_id_a = workspace_tracking_store.create_experiment("issue-exp-create-a")
        issue_a = workspace_tracking_store.create_issue(
            experiment_id=exp_id_a,
            name="Issue Create Test A",
            description="Test issue creation in workspace A",
            status=IssueStatus.PENDING,
        )
        assert issue_a.name == "Issue Create Test A"

    with WorkspaceContext("team-b"):
        exp_id_b = workspace_tracking_store.create_experiment("issue-exp-create-b")
        issue_b = workspace_tracking_store.create_issue(
            experiment_id=exp_id_b,
            name="Issue Create Test B",
            description="Test issue creation in workspace B",
            status=IssueStatus.PENDING,
        )
        assert issue_b.name == "Issue Create Test B"

        with pytest.raises(MlflowException, match=f"Issue with ID '{issue_a.issue_id}' not found"):
            workspace_tracking_store.get_issue(issue_a.issue_id)


def test_update_issue_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_id_a = workspace_tracking_store.create_experiment("issue-exp-update-a")
        issue_a = workspace_tracking_store.create_issue(
            experiment_id=exp_id_a,
            name="Original Name",
            description="Original description",
            status=IssueStatus.PENDING,
        )
        updated_issue = workspace_tracking_store.update_issue(
            issue_id=issue_a.issue_id,
            name="Updated Name A",
            status=IssueStatus.RESOLVED,
        )
        assert updated_issue.name == "Updated Name A"
        assert updated_issue.status == IssueStatus.RESOLVED

    with WorkspaceContext("team-b"):
        with pytest.raises(
            MlflowException, match=f"Issue with ID '{issue_a.issue_id}' not found"
        ) as excinfo:
            workspace_tracking_store.update_issue(
                issue_id=issue_a.issue_id,
                name="Should not update",
            )
        assert excinfo.value.error_code == "RESOURCE_DOES_NOT_EXIST"


def test_search_issues_is_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_id_a1 = workspace_tracking_store.create_experiment("issue-exp-search-a1")
        exp_id_a2 = workspace_tracking_store.create_experiment("issue-exp-search-a2")
        issue_a1 = workspace_tracking_store.create_issue(
            experiment_id=exp_id_a1,
            name="Issue A1",
            description="First issue in workspace A",
            status=IssueStatus.PENDING,
        )
        issue_a2 = workspace_tracking_store.create_issue(
            experiment_id=exp_id_a2,
            name="Issue A2",
            description="Second issue in workspace A",
            status=IssueStatus.RESOLVED,
        )

        # Search all issues in workspace A
        results = workspace_tracking_store.search_issues()
        assert len(results) == 2
        issue_ids = {issue.issue_id for issue in results}
        assert issue_ids == {issue_a1.issue_id, issue_a2.issue_id}

        # Search by experiment_id in workspace A
        results = workspace_tracking_store.search_issues(experiment_id=exp_id_a1)
        assert len(results) == 1
        assert results[0].issue_id == issue_a1.issue_id

    with WorkspaceContext("team-b"):
        exp_id_b = workspace_tracking_store.create_experiment("issue-exp-search-b")
        issue_b = workspace_tracking_store.create_issue(
            experiment_id=exp_id_b,
            name="Issue B",
            description="Issue in workspace B",
            status=IssueStatus.PENDING,
        )

        # Search all issues in workspace B - should only see team-b's issues
        results = workspace_tracking_store.search_issues()
        assert len(results) == 1
        assert results[0].issue_id == issue_b.issue_id

        # Search by experiment_id from team-a should return no results
        results = workspace_tracking_store.search_issues(experiment_id=exp_id_a1)
        assert len(results) == 0

        # Search with filter should only see team-b's issues
        results = workspace_tracking_store.search_issues(filter_string="status = 'pending'")
        assert len(results) == 1
        assert results[0].issue_id == issue_b.issue_id


def _create_scorer_in_workspace(store, workspace_name):
    suffix = uuid.uuid4().hex[:8]
    secret = store.create_gateway_secret(
        secret_name=f"secret-{suffix}",
        secret_value={"api_key": f"key-{suffix}"},
    )
    model_def = store.create_gateway_model_definition(
        name=f"def-{suffix}",
        secret_id=secret.secret_id,
        provider="openai",
        model_name="gpt-4",
    )
    endpoint = store.create_gateway_endpoint(
        name=f"ep-{suffix}",
        model_configs=[
            GatewayEndpointModelConfig(
                model_definition_id=model_def.model_definition_id,
                weight=1.0,
                linkage_type=GatewayModelLinkageType.PRIMARY,
            )
        ],
    )
    experiment_id = store.create_experiment(f"scorer-exp-{suffix}")
    serialized_scorer = json.dumps({
        "instructions_judge_pydantic_data": {
            "model": f"gateway:/{endpoint.name}",
            "instructions": "Is this input safe?",
        }
    })
    scorer = store.register_scorer(experiment_id, f"judge-{suffix}", serialized_scorer)
    return scorer, endpoint


def test_guardrails_are_workspace_scoped(gateway_workspace_store):
    with WorkspaceContext("team-guard-a"):
        scorer_a, _ = _create_scorer_in_workspace(gateway_workspace_store, "team-guard-a")
        guardrail_a = gateway_workspace_store.create_gateway_guardrail(
            name="guardrail-a",
            scorer_id=scorer_a.scorer_id,
            scorer_version=scorer_a.scorer_version,
            stage=GuardrailStage.BEFORE,
            action=GuardrailAction.VALIDATION,
        )

    with WorkspaceContext("team-guard-b"):
        scorer_b, _ = _create_scorer_in_workspace(gateway_workspace_store, "team-guard-b")
        guardrail_b = gateway_workspace_store.create_gateway_guardrail(
            name="guardrail-b",
            scorer_id=scorer_b.scorer_id,
            scorer_version=scorer_b.scorer_version,
            stage=GuardrailStage.AFTER,
            action=GuardrailAction.SANITIZATION,
        )

        guardrails = gateway_workspace_store.list_gateway_guardrails()
        assert len(guardrails) == 1
        assert guardrails[0].guardrail_id == guardrail_b.guardrail_id

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.get_gateway_guardrail(guardrail_a.guardrail_id)

        with pytest.raises(MlflowException, match="not found"):
            gateway_workspace_store.delete_gateway_guardrail(guardrail_a.guardrail_id)

    with WorkspaceContext("team-guard-a"):
        guardrails = gateway_workspace_store.list_gateway_guardrails()
        assert len(guardrails) == 1
        assert guardrails[0].guardrail_id == guardrail_a.guardrail_id


def test_guardrails_reject_cross_workspace_scorers(gateway_workspace_store):
    with WorkspaceContext("team-guard-create-a"):
        scorer_a, _ = _create_scorer_in_workspace(gateway_workspace_store, "team-guard-create-a")

    with WorkspaceContext("team-guard-create-b"):
        with pytest.raises(
            MlflowException,
            match=rf"Scorer with ID '{scorer_a.scorer_id}' not found",
        ):
            gateway_workspace_store.create_gateway_guardrail(
                name="guardrail-cross-workspace",
                scorer_id=scorer_a.scorer_id,
                scorer_version=scorer_a.scorer_version,
                stage=GuardrailStage.BEFORE,
                action=GuardrailAction.VALIDATION,
            )


def test_guardrails_reject_missing_scorer_version_in_same_workspace(gateway_workspace_store):
    with WorkspaceContext("team-guard-version-a"):
        scorer_a, _ = _create_scorer_in_workspace(gateway_workspace_store, "team-guard-version-a")

        with pytest.raises(
            MlflowException,
            match=rf"Scorer with ID '{scorer_a.scorer_id}' and version 999 not found",
        ):
            gateway_workspace_store.create_gateway_guardrail(
                name="guardrail-missing-version",
                scorer_id=scorer_a.scorer_id,
                scorer_version=999,
                stage=GuardrailStage.BEFORE,
                action=GuardrailAction.VALIDATION,
            )


def test_label_schemas_are_workspace_scoped(workspace_tracking_store):
    from mlflow.genai.label_schemas.label_schemas import InputPassFail

    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("exp-a")
        schema_a = workspace_tracking_store.create_label_schema(
            experiment_id=exp_a_id,
            name="correctness",
            type="feedback",
            input=InputPassFail(positive_label="Yes", negative_label="No"),
        )

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("exp-b")
        schema_b = workspace_tracking_store.create_label_schema(
            experiment_id=exp_b_id,
            name="correctness",
            type="feedback",
            input=InputPassFail(positive_label="Yes", negative_label="No"),
        )

        # Cross-workspace get-by-id: workspace-b cannot resolve workspace-a's schema.
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.get_label_schema(schema_a.schema_id)

        # Cross-workspace get-by-name: get_label_schema_by_name validates the
        # parent experiment first, and workspace-a's experiment is invisible to
        # workspace-b, so the lookup fails at experiment validation rather than
        # at the schema query.
        with pytest.raises(MlflowException, match="No Experiment with id"):
            workspace_tracking_store.get_label_schema_by_name(exp_a_id, "correctness")

        # Cross-workspace update: workspace-b cannot patch workspace-a's schema
        # (the join to workspace-a's experiment yields no row to update).
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.update_label_schema(schema_a.schema_id, instruction="hijacked")

        # Cross-workspace list: workspace-b cannot list schemas under
        # workspace-a's experiment, which is itself invisible to workspace-b.
        with pytest.raises(MlflowException, match="No Experiment with id"):
            workspace_tracking_store.list_label_schemas(exp_a_id)

        # Cross-workspace delete: silently no-ops (schema is invisible).
        workspace_tracking_store.delete_label_schema(schema_a.schema_id)

    with WorkspaceContext("team-a"):
        # Schema A is still intact in its own workspace (the cross-workspace
        # update and delete above were no-ops against it).
        intact = workspace_tracking_store.get_label_schema(schema_a.schema_id)
        assert intact.schema_id == schema_a.schema_id
        assert intact.instruction != "hijacked"

        # Within-workspace list resolves schema A via the experiment join
        # (filtering out the auto-seeded default question).
        listed = [
            s for s in workspace_tracking_store.list_label_schemas(exp_a_id) if not s.is_default
        ]
        assert [s.schema_id for s in listed] == [schema_a.schema_id]

        # The protected default question is seeded within team-a's own workspace.
        assert sum(s.is_default for s in workspace_tracking_store.list_label_schemas(exp_a_id)) == 1

        # Cross-workspace get-by-id from workspace-a → workspace-b.
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.get_label_schema(schema_b.schema_id)


def test_review_queues_are_workspace_scoped(workspace_tracking_store):
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("exp-a")
        queue_a = workspace_tracking_store.create_review_queue(
            exp_a_id, name="triage", queue_type="custom", users=["alice"]
        )
        workspace_tracking_store.add_items_to_review_queue(queue_a.queue_id, item_ids=["tr-a"])

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("exp-b")
        queue_b = workspace_tracking_store.create_review_queue(
            exp_b_id, name="triage", queue_type="custom"
        )

        # Cross-workspace get-by-id: workspace-b cannot resolve workspace-a's queue.
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.get_review_queue(queue_a.queue_id)

        # Cross-workspace get-by-name validates the parent experiment first, and
        # workspace-a's experiment is invisible to workspace-b.
        with pytest.raises(MlflowException, match="No Experiment with id"):
            workspace_tracking_store.get_review_queue_by_name(exp_a_id, name="triage")

        # Cross-workspace update / attach / status all fail to resolve the queue.
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.update_review_queue(queue_a.queue_id, users=["mallory"])
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.add_items_to_review_queue(queue_a.queue_id, item_ids=["tr-x"])
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.list_review_queue_items(queue_a.queue_id)

        # Cross-workspace delete silently no-ops (the queue is invisible).
        workspace_tracking_store.delete_review_queue(queue_a.queue_id)

    with WorkspaceContext("team-a"):
        # Queue A is intact: the cross-workspace mutations above were no-ops.
        intact = workspace_tracking_store.get_review_queue(queue_a.queue_id)
        assert intact.queue_id == queue_a.queue_id
        assert intact.users == ["alice"]
        assert {
            i.item_id for i in workspace_tracking_store.list_review_queue_items(queue_a.queue_id)
        } == {"tr-a"}

        # Within-workspace list resolves queue A via the experiment join only.
        listed = workspace_tracking_store.list_review_queues(exp_a_id)
        assert [q.queue_id for q in listed] == [queue_a.queue_id]

        # Cross-workspace get-by-id from workspace-a → workspace-b.
        with pytest.raises(MlflowException, match="not found"):
            workspace_tracking_store.get_review_queue(queue_b.queue_id)


def test_list_review_queues_by_item_is_workspace_scoped(workspace_tracking_store):
    # The same trace id can sit in queues across workspaces. The item_id filter
    # resolves via a subquery on review_queue_items keyed only by item_id, so its
    # cross-workspace correctness rides entirely on the outer experiment join —
    # this pins that a shared id never leaks another workspace's queue.
    with WorkspaceContext("team-a"):
        exp_a_id = workspace_tracking_store.create_experiment("exp-a-item")
        queue_a = workspace_tracking_store.create_review_queue(
            exp_a_id, name="qa", queue_type="custom"
        )
        workspace_tracking_store.add_items_to_review_queue(queue_a.queue_id, item_ids=["tr-shared"])

    with WorkspaceContext("team-b"):
        exp_b_id = workspace_tracking_store.create_experiment("exp-b-item")
        queue_b = workspace_tracking_store.create_review_queue(
            exp_b_id, name="qb", queue_type="custom"
        )
        workspace_tracking_store.add_items_to_review_queue(queue_b.queue_id, item_ids=["tr-shared"])

        # From team-b, the shared item only surfaces team-b's queue.
        listed_b = workspace_tracking_store.list_review_queues(exp_b_id, item_id="tr-shared")
        assert [q.queue_id for q in listed_b] == [queue_b.queue_id]

    with WorkspaceContext("team-a"):
        # From team-a, only team-a's queue — never team-b's, despite both holding
        # "tr-shared" (a dropped experiment/workspace scope would leak queue B here).
        listed_a = workspace_tracking_store.list_review_queues(exp_a_id, item_id="tr-shared")
        assert [q.queue_id for q in listed_a] == [queue_a.queue_id]


def test_review_queue_question_lock_holds_in_workspace_store(workspace_tracking_store):
    from mlflow.genai.label_schemas.label_schemas import InputPassFail

    with WorkspaceContext("team-a"):
        exp_id = workspace_tracking_store.create_experiment("exp-lock")
        ls1 = workspace_tracking_store.create_label_schema(
            experiment_id=exp_id,
            name="quality",
            type="feedback",
            input=InputPassFail(positive_label="Yes", negative_label="No"),
        )
        ls2 = workspace_tracking_store.create_label_schema(
            experiment_id=exp_id,
            name="safety",
            type="feedback",
            input=InputPassFail(positive_label="Yes", negative_label="No"),
        )
        queue = workspace_tracking_store.create_review_queue(
            exp_id, name="triage", queue_type="custom", schema_ids=[ls1.schema_id]
        )
        # Questions are editable while the queue is empty.
        workspace_tracking_store.update_review_queue(
            queue.queue_id, schema_ids=[ls1.schema_id, ls2.schema_id]
        )
        # Once an item is attached, questions lock but users stay editable.
        workspace_tracking_store.add_items_to_review_queue(queue.queue_id, item_ids=["tr-1"])
        with pytest.raises(MlflowException, match="locked once items are assigned"):
            workspace_tracking_store.update_review_queue(queue.queue_id, schema_ids=[ls1.schema_id])
        updated = workspace_tracking_store.update_review_queue(queue.queue_id, users=["alice"])
        assert updated.users == ["alice"]


@pytest.mark.parametrize(
    "order_by", [None, ["name ASC"], ["status ASC", "severity DESC", "last_seen_timestamp DESC"]]
)
def test_extended_issue_fields_and_paging_are_workspace_scoped(workspace_tracking_store, order_by):
    store = workspace_tracking_store
    with WorkspaceContext("team-a"):
        experiment_id = store.create_experiment("extended-issues")
        for index in range(2):
            store.create_issue(
                experiment_id,
                f"Issue {index}",
                "",
                issue_id=f"iss-team-a-{index}",
                categories=["Cost", " COST "],
                metadata={"private": "value"},
            )
        page = store.search_issues(
            categories=[" cOsT "], include_total_count=True, max_results=1, order_by=order_by
        )
        assert page.total_count == 2
        assert page.token
        run = store.create_run(experiment_id, "user", 1, [], "run")
    with WorkspaceContext("team-b"):
        other_experiment = store.create_experiment("extended-issues")
        assert store.search_issues(categories=["cost"], include_total_count=True).total_count == 0
        with pytest.raises(MlflowException, match="not found"):
            store.update_issue("iss-team-a-0", metadata={"private": "changed"}, categories=[])
        with pytest.raises(MlflowException, match="page token"):
            store.search_issues(
                categories=["cost"],
                order_by=order_by,
                include_total_count=True,
                max_results=1,
                page_token=page.token,
            )
        with pytest.raises(MlflowException, match="not found"):
            store.create_issue(
                other_experiment, "Foreign source", "", source_run_id=run.info.run_id
            )
    with WorkspaceContext("team-a"):
        assert store.get_issue("iss-team-a-0").metadata == {"private": "value"}
        second = store.search_issues(
            categories=["COST"],
            include_total_count=True,
            max_results=1,
            page_token=page.token,
            order_by=order_by,
        )
        assert second.total_count == 2
        assert second[0].issue_id != page[0].issue_id


def _seed_skill_registry_graph(session, workspace):
    """One row in every skill-registry table, all belonging to *workspace*."""
    session.add(SqlSkill(workspace=workspace, organization="acme", name="code-review"))
    session.add(
        SqlSkillVersion(
            workspace=workspace,
            organization="acme",
            name="code-review",
            version=1,
            source_type="git",
            source="s.git",
        )
    )
    session.add(
        SqlSkillTag(
            workspace=workspace, organization="acme", name="code-review", key="k", value="v"
        )
    )
    session.add(
        SqlSkillVersionTag(
            workspace=workspace,
            organization="acme",
            name="code-review",
            version=1,
            key="k",
            value="v",
        )
    )
    session.add(
        SqlSkillAlias(
            workspace=workspace, organization="acme", name="code-review", alias="prod", version=1
        )
    )


@pytest.mark.parametrize(
    ("model", "workspace_attribute"),
    [
        (SqlSkill, "workspace"),
        (SqlSkillVersion, "workspace"),
        (SqlSkillTag, "workspace"),
        (SqlSkillVersionTag, "workspace"),
        (SqlSkillAlias, "workspace"),
    ],
)
def test_get_query_scopes_skill_registry_models_to_active_workspace(
    workspace_tracking_store, model, workspace_attribute
):
    # Identical rows in two workspaces: a query that forgot to filter returns both.
    with workspace_tracking_store.ManagedSessionMaker(read_only=False) as session:
        _seed_skill_registry_graph(session, "team-a")
        _seed_skill_registry_graph(session, "team-b")

    for workspace in ("team-a", "team-b"):
        with WorkspaceContext(workspace):
            with workspace_tracking_store.ManagedSessionMaker() as session:
                rows = workspace_tracking_store._get_query(session, model).all()
                assert [getattr(row, workspace_attribute) for row in rows] == [workspace]


# ---------------------------------------------------------------------------
# MCP access endpoint workspace isolation
# ---------------------------------------------------------------------------


def _mcp_server_json(name: str, version: str) -> dict[str, str]:
    return {"name": name, "version": version, "title": f"Test {name}"}


@pytest.mark.parametrize("workspaces_enabled", [True], indirect=True)
def test_search_mcp_access_endpoints_is_workspace_scoped(store):
    name = "io.github.test/workspace-endpoints"
    with WorkspaceContext("team-a"):
        store.create_mcp_server_version(_mcp_server_json(name, "1.0.0"))
        store.create_mcp_access_endpoint(name, "https://team-a.example.com", server_version="1.0.0")

    with WorkspaceContext("team-b"):
        store.create_mcp_server_version(_mcp_server_json(name, "1.0.0"))
        endpoint = store.create_mcp_access_endpoint(
            name, "https://team-b.example.com", server_version="1.0.0"
        )
        endpoints = store.search_mcp_access_endpoints(server_name=name)

    assert [e.id for e in endpoints] == [endpoint.id]
    assert [e.url for e in endpoints] == ["https://team-b.example.com"]
