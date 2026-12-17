from __future__ import annotations

import logging
from threading import Lock
from typing import Iterable

import sqlalchemy as sa
from cachetools import TTLCache
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased, sessionmaker

from mlflow.entities.entity_type import EntityAssociationType
from mlflow.entities.skill_source import SkillSourceType
from mlflow.entities.workspace import TraceArchivalConfig, Workspace, WorkspaceDeletionMode
from mlflow.environment_variables import (
    MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_CAPACITY,
    MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_TTL_SECONDS,
)
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INVALID_STATE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
)
from mlflow.store.model_registry.dbmodels.models import SqlRegisteredModel, SqlWebhook
from mlflow.store.tracking.dbmodels.models import (
    SqlAgentPlugin,
    SqlAgentPluginUpload,
    SqlAssessmentDailyRollup,
    SqlDataset,
    SqlEntityAssociation,
    SqlEvaluationDataset,
    SqlExperiment,
    SqlGatewayBudgetPolicy,
    SqlGatewayEndpoint,
    SqlGatewayGuardrail,
    SqlGatewayModelDefinition,
    SqlGatewaySecret,
    SqlInput,
    SqlInputTag,
    SqlJob,
    SqlLoggedModel,
    SqlMCPAccessEndpoint,
    SqlMCPServer,
    SqlRun,
    SqlSkill,
    SqlSkillVersion,
    SqlSpanCostDailyRollup,
    SqlTraceInfo,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
)
from mlflow.store.workspace.abstract_store import (
    AbstractStore,
    ResolvedTraceArchivalConfig,
    WorkspaceNameValidator,
)
from mlflow.store.workspace.dbmodels import SqlWorkspace
from mlflow.utils.uri import extract_db_type_from_uri
from mlflow.utils.validation import (
    _validate_trace_archival_repository_support,
    _validate_trace_archival_retention_string,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_logger = logging.getLogger(__name__)

_CACHE_MISS = object()

# Root workspace-aware ORM models whose workspace column must be handled before deleting a
# workspace. SqlRegisteredModel is first because its onupdate="CASCADE" foreign keys
# automatically propagate the change to model_versions, registered_model_tags,
# model_version_tags, and registered_model_aliases.
_WORKSPACE_ROOT_MODELS = [
    SqlRegisteredModel,
    SqlExperiment,
    SqlEvaluationDataset,
    SqlWebhook,
    SqlGatewaySecret,
    SqlGatewayEndpoint,
    SqlGatewayModelDefinition,
    SqlGatewayBudgetPolicy,
    SqlGatewayGuardrail,
    SqlJob,
    SqlMCPServer,
    # Endpoints with no server have no parent to carry them. Keep after SqlMCPServer:
    # changing an endpoint's workspace before its server's breaks their foreign key.
    SqlMCPAccessEndpoint,
    # AgentPlugin is listed before Skill so that, on a cascade workspace delete,
    # a plugin version's member rows are removed before the skill versions they
    # reference, keeping the agent_plugin_version_members -> skill_versions
    # RESTRICT foreign key from blocking the delete.
    SqlAgentPlugin,
    SqlSkill,
]


class SqlAlchemyStore(AbstractStore):
    """SQL-backed workspace store implementation."""

    def __init__(self, db_uri: str):
        from mlflow.store.db import utils as db_utils

        self._workspace_uri = db_uri
        self._db_type = extract_db_type_from_uri(db_uri)
        self._engine = db_utils.create_sqlalchemy_engine_with_retry(db_uri)
        db_utils._safe_initialize_tables(self._engine)
        session_factory = sessionmaker(bind=self._engine)
        self.ManagedSessionMaker = db_utils._get_managed_session_maker(
            session_factory, self._db_type
        )
        # Use a per-process TTL cache to reduce DB lookups; values converge via TTL expiration.
        self._artifact_root_cache: TTLCache[str, str | None] = TTLCache(
            maxsize=MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_CAPACITY.get(),
            ttl=MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_TTL_SECONDS.get(),
        )
        self._artifact_root_cache_lock = Lock()
        self._trace_archival_config_cache: TTLCache[str, tuple[str | None, str | None]] = TTLCache(
            maxsize=MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_CAPACITY.get(),
            ttl=MLFLOW_WORKSPACE_ARTIFACT_ROOT_CACHE_TTL_SECONDS.get(),
        )
        self._trace_archival_config_cache_lock = Lock()

    @staticmethod
    def _validate_workspace_trace_archival_config(
        trace_archival_location: str | None,
        trace_archival_retention: str | None,
    ) -> tuple[str | None, str | None]:
        validated_location = (
            _validate_trace_archival_repository_support(
                trace_archival_location,
                parameter_name="trace_archival_location",
            )
            if trace_archival_location
            else None
        )
        validated_retention = (
            _validate_trace_archival_retention_string(trace_archival_retention)
            if trace_archival_retention
            else None
        )
        return validated_location, validated_retention

    def list_workspaces(self) -> Iterable[Workspace]:
        with self.ManagedSessionMaker() as session:
            rows = session.query(SqlWorkspace).order_by(SqlWorkspace.name.asc()).all()
            return [row.to_mlflow_entity() for row in rows]

    def get_workspace(self, workspace_name: str) -> Workspace:
        with self.ManagedSessionMaker() as session:
            workspace = self._get_workspace(session, workspace_name)
            return workspace.to_mlflow_entity()

    def create_workspace(self, workspace: Workspace) -> Workspace:
        WorkspaceNameValidator.validate(workspace.name)
        trace_archival_location, trace_archival_retention = (
            self._validate_workspace_trace_archival_config(
                workspace.trace_archival_location,
                workspace.trace_archival_retention,
            )
        )
        with self.ManagedSessionMaker(read_only=False) as session:
            try:
                entity = SqlWorkspace(
                    name=workspace.name,
                    description=workspace.description,
                    default_artifact_root=workspace.default_artifact_root or None,
                    trace_archival_location=trace_archival_location,
                    trace_archival_retention=trace_archival_retention,
                )
                session.add(entity)
                session.flush()
                workspace_entity = entity.to_mlflow_entity()
            except IntegrityError as exc:
                raise MlflowException(
                    f"Workspace '{workspace.name}' already exists. Error: {exc}",
                    RESOURCE_ALREADY_EXISTS,
                ) from exc

        # Only update cache after the transaction has successfully committed.
        with self._artifact_root_cache_lock:
            self._artifact_root_cache[workspace.name] = workspace_entity.default_artifact_root
        with self._trace_archival_config_cache_lock:
            self._trace_archival_config_cache[workspace.name] = (
                workspace_entity.trace_archival_location,
                workspace_entity.trace_archival_retention,
            )
        _logger.info("Created workspace '%s'", workspace.name)
        return workspace_entity

    def update_workspace(self, workspace: Workspace) -> Workspace:
        trace_archival_location, trace_archival_retention = (
            self._validate_workspace_trace_archival_config(
                workspace.trace_archival_location,
                workspace.trace_archival_retention,
            )
        )

        with self.ManagedSessionMaker(read_only=False) as session:
            entity = self._get_workspace(session, workspace.name)
            if workspace.description is not None:
                entity.description = workspace.description
            if workspace.default_artifact_root is not None:
                # If the default_artifact_root is an empty string, set it to None to "clear" the
                # value
                entity.default_artifact_root = workspace.default_artifact_root or None
            if workspace.trace_archival_location is not None:
                entity.trace_archival_location = trace_archival_location
            if workspace.trace_archival_retention is not None:
                entity.trace_archival_retention = trace_archival_retention
            session.flush()

            _logger.info("Updated workspace '%s'", workspace.name)
            workspace_entity = entity.to_mlflow_entity()
        # Only update cache after the transaction has successfully committed.
        with self._artifact_root_cache_lock:
            self._artifact_root_cache[workspace.name] = workspace_entity.default_artifact_root
        with self._trace_archival_config_cache_lock:
            self._trace_archival_config_cache[workspace.name] = (
                workspace_entity.trace_archival_location,
                workspace_entity.trace_archival_retention,
            )
        return workspace_entity

    def delete_workspace(
        self,
        workspace_name: str,
        mode: WorkspaceDeletionMode = WorkspaceDeletionMode.RESTRICT,
    ) -> None:
        if workspace_name == DEFAULT_WORKSPACE_NAME:
            raise MlflowException(
                f"Cannot delete the reserved '{DEFAULT_WORKSPACE_NAME}' workspace",
                INVALID_STATE,
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            entity = self._get_workspace(session, workspace_name)
            try:
                if mode == WorkspaceDeletionMode.RESTRICT:
                    for model in _WORKSPACE_ROOT_MODELS:
                        count = (
                            session.query(model).filter(model.workspace == workspace_name).count()
                        )
                        if count:
                            raise MlflowException(
                                f"Cannot delete workspace '{workspace_name}': table "
                                f"'{model.__tablename__}' still contains {count} resource(s). "
                                "Remove or reassign them before deleting the workspace.",
                                INVALID_STATE,
                            )
                elif mode == WorkspaceDeletionMode.CASCADE:
                    self._delete_workspace_links(session, workspace_name)
                    self._delete_workspace_rollups(session, workspace_name)
                    # Keep tombstones to reject stale references if the workspace is recreated.
                    session.query(SqlAgentPluginUpload).filter_by(
                        workspace=workspace_name, retired=False
                    ).update({SqlAgentPluginUpload.retired: True}, synchronize_session=False)
                    for model in _WORKSPACE_ROOT_MODELS:
                        instances = (
                            session.query(model).filter(model.workspace == workspace_name).all()
                        )
                        for obj in instances:
                            session.delete(obj)
                elif mode == WorkspaceDeletionMode.SET_DEFAULT:
                    has_mlflow_skill_content = (
                        session
                        .query(SqlSkillVersion.version)
                        .filter(
                            SqlSkillVersion.workspace == workspace_name,
                            SqlSkillVersion.source_type == SkillSourceType.MLFLOW.value,
                        )
                        .first()
                        is not None
                    )
                    if has_mlflow_skill_content:
                        raise MlflowException(
                            f"Cannot move workspace '{workspace_name}' to the default workspace: "
                            "MLflow-backed skill versions would lose access to their artifact "
                            "content. Remove or re-register those versions before retrying.",
                            INVALID_STATE,
                        )
                    self._check_set_default_conflicts(session, workspace_name)
                    # Moving agent plugins between workspaces is not implemented yet, so
                    # refuse rather than move part of one.
                    blocking_plugins = (
                        session
                        .query(SqlAgentPlugin)
                        .filter(SqlAgentPlugin.workspace == workspace_name)
                        .count()
                    )
                    if blocking_plugins:
                        raise MlflowException(
                            f"Cannot reassign workspace '{workspace_name}' to "
                            f"'{DEFAULT_WORKSPACE_NAME}': it contains {blocking_plugins} agent "
                            "plugin(s), whose reassignment is not yet supported. Delete them "
                            "first, then retry.",
                            INVALID_STATE,
                        )
                    for model in _WORKSPACE_ROOT_MODELS:
                        session.query(model).filter(model.workspace == workspace_name).update(
                            {model.workspace: DEFAULT_WORKSPACE_NAME},
                            synchronize_session=False,
                        )
                else:
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid workspace deletion mode {mode!r}. "
                        "Expected one of: RESTRICT, CASCADE, SET_DEFAULT."
                    )
                session.delete(entity)
            except IntegrityError as exc:
                # A naming conflict in SET_DEFAULT mode is already surfaced by
                # _check_set_default_conflicts before the UPDATE runs, so an
                # IntegrityError reaching here is a genuine referential-integrity
                # failure (not a name collision) regardless of mode.
                message = (
                    f"Cannot delete workspace '{workspace_name}': deletion failed due to "
                    f"database integrity constraints while operating in '{mode.value}' mode. "
                    "This often indicates that related resources still reference this "
                    f"workspace. Error: {exc}"
                )
                raise MlflowException(message, INVALID_STATE) from exc
            _logger.info("Deleted workspace '%s' (mode=%s)", workspace_name, mode.value)
            if mode == WorkspaceDeletionMode.CASCADE:
                _logger.info(
                    # The store URI can embed database credentials, so it is not logged.
                    "Run 'mlflow gc' against this server's backend store to permanently clean up "
                    "artifacts associated with deleted resources."
                )
        with self._artifact_root_cache_lock:
            self._artifact_root_cache.pop(workspace_name, None)
        with self._trace_archival_config_cache_lock:
            self._trace_archival_config_cache.pop(workspace_name, None)

    @staticmethod
    def _delete_workspace_links(session, workspace_name: str) -> None:
        # inputs and entity_associations reference their ends by id without foreign keys, so
        # neither the ORM cascade nor ondelete="CASCADE" removes them. Delete the rows that
        # point at the workspace's entities before those entities are deleted.
        experiment_ids = sa.select(SqlExperiment.experiment_id).where(
            SqlExperiment.workspace == workspace_name
        )
        run_ids = sa.select(SqlRun.run_uuid).where(SqlRun.experiment_id.in_(experiment_ids))
        dataset_ids = sa.select(SqlDataset.dataset_uuid).where(
            SqlDataset.experiment_id.in_(experiment_ids)
        )
        model_ids = sa.select(SqlLoggedModel.model_id).where(
            SqlLoggedModel.experiment_id.in_(experiment_ids)
        )
        trace_ids = sa.select(SqlTraceInfo.request_id).where(
            SqlTraceInfo.experiment_id.in_(experiment_ids)
        )
        evaluation_dataset_ids = sa.select(SqlEvaluationDataset.dataset_id).where(
            SqlEvaluationDataset.workspace == workspace_name
        )

        # Each arm is deleted in its own statement and matches its type with equality. OR-ing
        # the arms into one DELETE, or matching types with IN (...), keeps MySQL from doing an
        # index lookup, so it scans the table and, under REPEATABLE READ, locks every row and
        # gap (blocking other workspaces' writes) until the transaction commits.
        input_filters = [
            sa.and_(SqlInput.source_type == "DATASET", SqlInput.source_id.in_(dataset_ids)),
            sa.and_(SqlInput.source_type == "RUN_INPUT", SqlInput.source_id.in_(run_ids)),
            sa.and_(SqlInput.source_type == "RUN_OUTPUT", SqlInput.source_id.in_(run_ids)),
            sa.and_(SqlInput.destination_type == "RUN", SqlInput.destination_id.in_(run_ids)),
            sa.and_(
                SqlInput.destination_type == "MODEL_INPUT",
                SqlInput.destination_id.in_(model_ids),
            ),
            sa.and_(
                SqlInput.destination_type == "MODEL_OUTPUT",
                SqlInput.destination_id.in_(model_ids),
            ),
        ]
        for input_filter in input_filters:
            session.query(SqlInputTag).filter(
                SqlInputTag.input_uuid.in_(sa.select(SqlInput.input_uuid).where(input_filter))
            ).delete(synchronize_session=False)
            session.query(SqlInput).filter(input_filter).delete(synchronize_session=False)

        # entity_associations stores experiment ids as strings.
        experiment_id_strings = sa.select(
            sa.cast(SqlExperiment.experiment_id, sa.String(36))
        ).where(SqlExperiment.workspace == workspace_name)
        entity_ids = {
            EntityAssociationType.EXPERIMENT: experiment_id_strings,
            EntityAssociationType.RUN: run_ids,
            EntityAssociationType.MODEL: model_ids,
            EntityAssociationType.TRACE: trace_ids,
            EntityAssociationType.EVALUATION_DATASET: evaluation_dataset_ids,
        }
        for entity_type, ids in entity_ids.items():
            for entity_type_col, entity_id_col in (
                (SqlEntityAssociation.source_type, SqlEntityAssociation.source_id),
                (SqlEntityAssociation.destination_type, SqlEntityAssociation.destination_id),
            ):
                session.query(SqlEntityAssociation).filter(
                    entity_type_col == entity_type, entity_id_col.in_(ids)
                ).delete(synchronize_session=False)

    @staticmethod
    def _delete_workspace_rollups(session, workspace_name: str) -> None:
        # Rollup tables have no experiment foreign key, and backends that reuse integer
        # experiment ids (notably SQLite) would expose stale aggregates to a recreated
        # experiment. Mirrors the cleanup in the tracking store's _hard_delete_experiment.
        experiment_ids = sa.select(SqlExperiment.experiment_id).where(
            SqlExperiment.workspace == workspace_name
        )
        for model in (
            SqlTraceRollupRebuild,
            SqlTraceMetricDailyRollup,
            SqlSpanCostDailyRollup,
            SqlAssessmentDailyRollup,
        ):
            session.query(model).filter(model.experiment_id.in_(experiment_ids)).delete(
                synchronize_session=False
            )

    def get_default_workspace(self) -> Workspace:
        return self.get_workspace(DEFAULT_WORKSPACE_NAME)

    def resolve_artifact_root(
        self, default_artifact_root: str | None, workspace_name: str
    ) -> tuple[str | None, bool]:
        with self._artifact_root_cache_lock:
            cached_value = self._artifact_root_cache.get(workspace_name, _CACHE_MISS)
            if cached_value is not _CACHE_MISS:
                if cached_value:
                    return cached_value, False
                return default_artifact_root, True

        with self.ManagedSessionMaker() as session:
            workspace = session.get(SqlWorkspace, workspace_name)
            workspace_root = workspace.default_artifact_root if workspace else None
        with self._artifact_root_cache_lock:
            self._artifact_root_cache[workspace_name] = workspace_root
        if workspace_root:
            return workspace_root, False

        return default_artifact_root, True

    def resolve_trace_archival_config(
        self,
        default_trace_archival_root: str,
        default_retention: str,
        workspace_name: str,
    ) -> ResolvedTraceArchivalConfig:
        with self._trace_archival_config_cache_lock:
            cached_value = self._trace_archival_config_cache.get(workspace_name, _CACHE_MISS)
        if cached_value is _CACHE_MISS:
            with self.ManagedSessionMaker() as session:
                workspace_row = (
                    session
                    .query(
                        SqlWorkspace.trace_archival_location,
                        SqlWorkspace.trace_archival_retention,
                    )
                    .filter(SqlWorkspace.name == workspace_name)
                    .one_or_none()
                )
                if workspace_row is None:
                    workspace_root = None
                    workspace_retention = None
                else:
                    workspace_root, workspace_retention = workspace_row
            with self._trace_archival_config_cache_lock:
                self._trace_archival_config_cache[workspace_name] = (
                    workspace_root,
                    workspace_retention,
                )
        else:
            workspace_root, workspace_retention = cached_value

        return ResolvedTraceArchivalConfig(
            config=TraceArchivalConfig(
                location=workspace_root or default_trace_archival_root,
                retention=workspace_retention or default_retention,
            ),
            append_workspace_prefix=not bool(workspace_root),
        )

    @staticmethod
    def _check_set_default_conflicts(session, workspace_name: str) -> None:
        """Preflight check: report all identity conflicts that would arise from reassigning
        resources in *workspace_name* to the default workspace.
        """
        conflicts: list[str] = []
        for model in _WORKSPACE_ROOT_MODELS:
            if model is SqlGatewaySecret:
                # `secrets` has no `name` column. Unique on (workspace, secret_name).
                overlapping = (
                    session
                    .query(model.secret_name)
                    .filter(model.workspace == workspace_name)
                    .filter(
                        model.secret_name.in_(
                            session.query(model.secret_name).filter(
                                model.workspace == DEFAULT_WORKSPACE_NAME
                            )
                        )
                    )
                    .all()
                )
                for (secret_name,) in overlapping:
                    conflicts.append(f"  - {model.__tablename__}: {secret_name!r}")
                continue
            if not hasattr(model, "name"):
                continue
            if hasattr(model, "organization"):
                # Skills and agent plugins are identified by (organization, name).
                # EXISTS compares the columns one at a time, which works on every engine;
                # SQL Server cannot compare two columns at once with IN.
                in_default = aliased(model)
                overlapping = (
                    session
                    .query(model.organization, model.name)
                    .filter(model.workspace == workspace_name)
                    .filter(
                        sa
                        .exists()
                        .where(in_default.workspace == DEFAULT_WORKSPACE_NAME)
                        .where(in_default.organization == model.organization)
                        .where(in_default.name == model.name)
                    )
                    .all()
                )
                for organization, name in overlapping:
                    conflicts.append(
                        f"  - {model.__tablename__}: organization={organization!r}, name={name!r}"
                    )
                continue
            overlapping = (
                session
                .query(model.name)
                .filter(model.workspace == workspace_name)
                .filter(
                    model.name.in_(
                        session.query(model.name).filter(model.workspace == DEFAULT_WORKSPACE_NAME)
                    )
                )
                .all()
            )
            for (name,) in overlapping:
                conflicts.append(f"  - {model.__tablename__}: {name!r}")
        if conflicts:
            details = "\n".join(conflicts)
            raise MlflowException(
                f"Cannot reassign resources from workspace '{workspace_name}' to "
                f"'{DEFAULT_WORKSPACE_NAME}': the following resources already exist in the "
                f"default workspace and would cause conflicts:\n{details}\n"
                "Rename or remove the conflicting resources before retrying.",
                INVALID_STATE,
            )

    def _get_workspace(self, session, workspace_name: str) -> SqlWorkspace:
        workspace = session.get(SqlWorkspace, workspace_name)
        if workspace is None:
            raise MlflowException(
                f"Workspace '{workspace_name}' not found",
                RESOURCE_DOES_NOT_EXIST,
            )
        return workspace
