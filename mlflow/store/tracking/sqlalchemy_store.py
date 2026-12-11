from __future__ import annotations

import base64
import hashlib
import json
import logging
import math
import random
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache, reduce
from itertools import groupby, islice
from pathlib import PurePath
from typing import Any, Iterable, Literal, TypedDict, TypeVar
from urllib.parse import urlparse

import sqlalchemy
import sqlalchemy.orm
from sqlalchemy import and_, case, exists, func, or_, select, sql
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Query, Session, aliased, defer, joinedload, selectinload
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.selectable import Select, Subquery

from mlflow.utils.crypto import KEKManager, _decrypt_secret

_SqlAlchemyStatement = TypeVar("_SqlAlchemyStatement", Select, Query)

import mlflow.store.db.utils
from mlflow.entities import (
    Assessment,
    DatasetInput,
    DatasetRecord,
    DatasetRecordSource,
    EvaluationDataset,
    Expectation,
    Experiment,
    Feedback,
    Issue,
    IssueSeverity,
    IssueStatus,
    Run,
    RunInputs,
    RunOutputs,
    RunStatus,
    RunTag,
    ScorerVersion,
    SourceType,
    Trace,
    TraceData,
    TraceInfo,
    ViewType,
    _DatasetSummary,
)
from mlflow.entities.assessment import (
    ExpectationValue,
    FeedbackValue,
)
from mlflow.entities.entity_type import EntityAssociationType
from mlflow.entities.gateway_endpoint import GatewayResourceType
from mlflow.entities.lifecycle_stage import LifecycleStage
from mlflow.entities.logged_model import LoggedModel
from mlflow.entities.logged_model_input import LoggedModelInput
from mlflow.entities.logged_model_output import LoggedModelOutput
from mlflow.entities.logged_model_parameter import LoggedModelParameter
from mlflow.entities.logged_model_status import LoggedModelStatus
from mlflow.entities.logged_model_tag import LoggedModelTag
from mlflow.entities.metric import Metric, MetricWithRunId
from mlflow.entities.model_registry import PromptVersion
from mlflow.entities.span import LazySpan, SpanType
from mlflow.entities.span_status import SpanStatusCode
from mlflow.entities.trace import Span
from mlflow.entities.trace_info_v2 import TraceInfoV2
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_metrics import (
    MetricAggregation,
    MetricDataPoint,
    MetricViewType,
)
from mlflow.entities.trace_state import TraceState
from mlflow.entities.trace_status import TraceStatus
from mlflow.environment_variables import (
    MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS,
    MLFLOW_TRACE_DELETE_MAX_WORKERS,
)
from mlflow.exceptions import (
    MlflowException,
    MlflowTraceArchivalMalformedTrace,
    MlflowTracingException,
)
from mlflow.genai.judges.instructions_judge import (
    EXPECTATIONS_FIELD,
    InstructionsJudge,
)
from mlflow.genai.scorers.base import (
    Scorer,
    SerializedScorer,
    _is_decorator_scorer,
    _serialized_scorer_is_custom_code,
)
from mlflow.genai.scorers.online.entities import (
    CompletedSession,
    OnlineScorer,
    OnlineScoringConfig,
)
from mlflow.genai.scorers.scorer_utils import (
    _signature_param_names,
    build_gateway_model,
    container_scoring_enabled,
    custom_scorer_execution_blocked,
    custom_scorer_without_source_error_message,
    extract_endpoint_ref,
    extract_model_from_serialized_scorer,
    has_empty_call_source,
    is_gateway_model,
    update_model_in_serialized_scorer,
    validate_scorer_model,
    validate_scorer_name,
)
from mlflow.protos.databricks_pb2 import (
    DEADLINE_EXCEEDED,
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    INVALID_STATE,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    TEMPORARILY_UNAVAILABLE,
    ErrorCode,
)
from mlflow.store.analytics import trace_correlation
from mlflow.store.artifact.artifact_repository_registry import get_artifact_repository
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.entities.span_skill_link import (
    SkillLinkRole,
    SpanSkillLink,
    _validate_span_skill_links,
)
from mlflow.store.tracking import (
    MAX_RESULTS_QUERY_TRACE_METRICS,
    MAX_TRACE_LINKS_PER_REQUEST,
    SEARCH_ISSUES_DEFAULT_MAX_RESULTS,
    SEARCH_LOGGED_MODEL_MAX_RESULTS_DEFAULT,
    SEARCH_MAX_RESULTS_DEFAULT,
    SEARCH_MAX_RESULTS_THRESHOLD,
    SEARCH_TRACES_DEFAULT_MAX_RESULTS,
)
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.store.tracking.dbmodels.models import (
    SqlAssessmentDailyRollup,
    SqlAssessments,
    SqlDataset,
    SqlEntityAssociation,
    SqlEvaluationDataset,
    SqlEvaluationDatasetRecord,
    SqlEvaluationDatasetTag,
    SqlExperiment,
    SqlExperimentTag,
    SqlGatewayEndpoint,
    SqlGatewayEndpointBinding,
    SqlGatewaySecret,
    SqlInput,
    SqlInputTag,
    SqlIssue,
    SqlIssueCategory,
    SqlLabelSchema,
    SqlLatestMetric,
    SqlLoggedModel,
    SqlLoggedModelMetric,
    SqlLoggedModelParam,
    SqlLoggedModelTag,
    SqlMetric,
    SqlOnlineScoringConfig,
    SqlParam,
    SqlReviewQueue,
    SqlReviewQueueItem,
    SqlReviewQueueLabelSchema,
    SqlReviewQueueUser,
    SqlRun,
    SqlScorer,
    SqlScorerVersion,
    SqlSpan,
    SqlSpanCostDailyRollup,
    SqlSpanSkillLink,
    SqlTag,
    SqlTraceInfo,
    SqlTraceMetadata,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
    SqlTraceTag,
    _input_to_dict,
)
from mlflow.store.tracking.file_store import _validate_new_trace_id
from mlflow.store.tracking.gateway.sqlalchemy_mixin import SqlAlchemyGatewayStoreMixin
from mlflow.store.tracking.mcp_server_registry.sqlalchemy_mixin import (
    SqlAlchemyMCPServerRegistryMixin,
)
from mlflow.store.tracking.scorer_list_scope import ScorerListScope
from mlflow.store.tracking.skill_registry.sqlalchemy_mixin import (
    SqlAlchemySkillRegistryMixin,
)
from mlflow.store.tracking.sqlalchemy_store_upsert_utils import _bulk_upsert
from mlflow.store.tracking.utils.skill_links import extract_span_skill_links
from mlflow.store.tracking.utils.sql_trace_metrics_utils import (
    query_metrics,
    validate_query_trace_metrics_params,
)
from mlflow.store.tracking.utils.sql_trace_rollups import (
    MS_PER_DAY,
    ROLLUP_ELIGIBILITY_LAG_MS,
    RollupFamily,
    configure_rollup_read_snapshot,
    enqueue_rollup_rebuild_partitions,
    enqueue_rollup_rebuilds,
    merge_unbucketed_data_points,
    order_and_limit_data_points,
    raw_aggregations_for_plan,
    requires_sql_grouped_merge,
    resolve_rollup_read,
    rollup_read_is_current,
    rollups_enabled,
    serve_rollup_read,
    serve_sql_grouped_span_cost_read,
)
from mlflow.store.tracking.utils.trace_analytics import (
    COST_COLUMN_BY_KEY,
    PROMOTED_TRACE_METADATA_KEYS,
    TOKEN_COLUMN_BY_KEY,
    TRACE_ANALYTICS_COLUMNS_BY_METADATA_KEY,
    analytics_columns_from_metadata,
    assessment_aggregate,
    bounded_model_dimension,
    compatibility_metadata_from_columns,
    finite_float_or_none,
    get_trace_analytics_metadata_filter,
    token_count_or_none,
    validate_session_id,
    validate_trace_name,
)
from mlflow.store.tracking.utils.trace_archival import (
    _TRACE_ARCHIVAL_EXPERIMENT_ID_CHUNK_SIZE,
    _ArchiveNowCleanupRequest,
    _ArchiveNowRemainingState,
    _ArchiveNowRequest,
    _format_trace_archival_duration_millis,
    _parse_trace_archival_duration_millis,
    _resolve_effective_trace_archival_retention,
    _TraceArchiveCandidate,
    _TraceDeleteSelection,
    _TraceReadSnapshot,
    _TraceSpanSnapshot,
)
from mlflow.telemetry.events import UpdateIssueEvent
from mlflow.telemetry.track import record_usage_event
from mlflow.tracing.analysis import TraceFilterCorrelationResult
from mlflow.tracing.constant import (
    AssessmentMetadataKey,
    GenAiSemconvKey,
    SpanAttributeKey,
    SpansLocation,
    TraceArchivalFailureReason,
    TraceExperimentTagKey,
    TraceMetadataKey,
    TraceSizeStatsKey,
    TraceTagKey,
)
from mlflow.tracing.otel.otel_archival import TRACE_ARCHIVAL_FILENAME, spans_to_traces_data_pb
from mlflow.tracing.otel.translation import (
    translate_loaded_span,
    translate_span_when_storing,
)
from mlflow.tracing.trace_archival_config import get_trace_archival_server_config
from mlflow.tracing.utils import (
    SpanAggregationNode,
    TraceJSONEncoder,
    aggregate_cost_from_span_nodes,
    aggregate_usage_from_span_nodes,
    generate_request_id_v2,
    try_json_loads,
)
from mlflow.tracing.utils.artifact_utils import (
    get_archive_uri_for_trace,
)
from mlflow.tracing.utils.truncation import _get_truncated_preview, _replace_nul
from mlflow.utils import chunk_list
from mlflow.utils.file_utils import local_file_uri_to_path
from mlflow.utils.issue_utils import (
    issue_category_hash,
    issue_keyset_token,
    issue_page_position,
    issue_page_token,
    issue_query_fingerprint,
    validate_issue_fields,
    validate_issue_search,
)
from mlflow.utils.mlflow_tags import (
    LINKED_SKILL_TRACE_TAGS,
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_DATASET_CONTEXT,
    MLFLOW_LINKED_SKILLS,
    MLFLOW_LINKED_SKILLS_TOTAL,
    MLFLOW_LOGGED_MODELS,
    MLFLOW_RUN_NAME,
    MLFLOW_USER,
    _get_run_name_from_tags,
)
from mlflow.utils.name_utils import _generate_random_name
from mlflow.utils.search_utils import (
    SearchEvaluationDatasetsUtils,
    SearchExperimentsUtils,
    SearchIssuesUtils,
    SearchLoggedModelsPaginationToken,
    SearchTraceUtils,
    SearchUtils,
)
from mlflow.utils.string_utils import is_string_type
from mlflow.utils.thread_utils import map_with_context
from mlflow.utils.time import get_current_time_millis
from mlflow.utils.uri import (
    append_to_uri_path,
    extract_db_type_from_uri,
    is_local_uri,
    resolve_uri_if_local,
)
from mlflow.utils.validation import (
    _parse_experiment_id,
    _parse_experiment_ids,
    _resolve_experiment_ids_and_locations,
    _validate_batch_log_data,
    _validate_batch_log_limits,
    _validate_dataset_inputs,
    _validate_experiment_artifact_location_length,
    _validate_experiment_name,
    _validate_experiment_tag,
    _validate_logged_model_name,
    _validate_metric,
    _validate_param,
    _validate_param_keys_unique,
    _validate_run_id,
    _validate_scorer_destination_options,
    _validate_tag,
    _validate_trace_archival_location,
    _validate_trace_archival_retention_string,
    _validate_trace_tag,
    _validate_writable_trace_tag_key,
)
from mlflow.utils.workspace_context import get_request_workspace
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_T = TypeVar("_T")

_logger = logging.getLogger(__name__)

_RUN_DELETE_CASCADE_MODELS = (SqlMetric, SqlLatestMetric, SqlParam, SqlTag)

# Chunk size for exact-identity recovery lookups in _log_metrics.
# 100 keeps bound-parameter counts well under all supported dialect limits.
_METRIC_DEDUP_CHUNK_SIZE = 100

# Max deadlock retries for a DB-write path (start_trace/log_spans, log_metric/log_batch).
# Deterministic key ordering is the primary defense; this bounded retry is the safety net.
_DB_WRITE_MAX_DEADLOCK_RETRIES = 2

# Max insert attempts in _log_model_metrics when rows that already exist (or are committed
# concurrently) violate the primary key.
_LOGGED_MODEL_METRIC_MAX_INSERT_ATTEMPTS = 3

# For each database table, fetch its columns and define an appropriate attribute for each column
# on the table's associated object representation (Mapper). This is necessary to ensure that
# columns defined via backreference are available as Mapper instance attributes (e.g.,
# ``SqlExperiment.tags`` and ``SqlRun.params``). For more information, see
# https://docs.sqlalchemy.org/en/latest/orm/mapping_api.html#sqlalchemy.orm.configure_mappers
# and https://docs.sqlalchemy.org/en/latest/orm/mapping_api.html#sqlalchemy.orm.mapper.Mapper
sqlalchemy.orm.configure_mappers()

_SPAN_SEARCH_TIMESTAMP_TOLERANCE_MS = 10_000


class DatasetFilter(TypedDict, total=False):
    """
    Dataset filter used for search_logged_models.
    """

    dataset_name: str
    dataset_digest: str


def _get_search_traces_timeout_seconds() -> float | None:
    """
    Returns the configured trace search timeout, or None when no limit applies. Zero, negative,
    and non-finite values (``inf``, ``nan``) all mean no limit.
    """
    timeout_seconds = MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS.get()
    if timeout_seconds is None or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        return None
    return timeout_seconds


def _stringify_trace_value(value: Any) -> str | None:
    # Match `TraceInfo.to_proto()`, which stringifies tag and metadata values on the REST path.
    # Pass `str` subclasses (e.g. `(str, Enum)` members) through as-is, because `str()` on them
    # returns the member name (`Cls.MEMBER`) rather than the underlying value.
    if value is None or isinstance(value, str):
        return value
    return str(value)


class SqlAlchemyStore(
    SqlAlchemySkillRegistryMixin,
    SqlAlchemyMCPServerRegistryMixin,
    SqlAlchemyGatewayStoreMixin,
    AbstractStore,
):
    """
    SQLAlchemy compliant backend store for tracking meta data for MLflow entities. MLflow
    supports the database dialects ``mysql``, ``mssql``, ``sqlite``, and ``postgresql``.
    As specified in the
    `SQLAlchemy docs <https://docs.sqlalchemy.org/en/latest/core/engines.html#database-urls>`_ ,
    the database URI is expected in the format
    ``<dialect>+<driver>://<username>:<password>@<host>:<port>/<database>``. If you do not
    specify a driver, SQLAlchemy uses a dialect's default driver.

    This store interacts with SQL store using SQLAlchemy abstractions defined for MLflow entities.
    :py:class:`mlflow.store.dbmodels.models.SqlExperiment`,
    :py:class:`mlflow.store.dbmodels.models.SqlRun`,
    :py:class:`mlflow.store.dbmodels.models.SqlTag`,
    :py:class:`mlflow.store.dbmodels.models.SqlMetric`, and
    :py:class:`mlflow.store.dbmodels.models.SqlParam`.

    Run artifacts are stored in a separate location using artifact stores conforming to
    :py:class:`mlflow.store.artifact_repo.ArtifactRepository`. Default artifact locations for
    user experiments are stored in the database along with metadata. Each run artifact location
    is recorded in :py:class:`mlflow.store.dbmodels.models.SqlRun` and stored in the backend DB.
    """

    ARTIFACTS_FOLDER_NAME = "artifacts"
    MODELS_FOLDER_NAME = "models"
    TRACE_FOLDER_NAME = "traces"
    DEFAULT_EXPERIMENT_ID = "0"
    EVALUATION_DATASET_ID_PREFIX = "d-"
    _engine_map: dict[str, sqlalchemy.engine.Engine] = {}
    _engine_map_lock = threading.Lock()

    @classmethod
    def _get_or_create_engine(cls, db_uri: str) -> sqlalchemy.engine.Engine:
        """Get a cached engine or create a new one for the given database URI."""
        if db_uri not in cls._engine_map:
            with cls._engine_map_lock:
                if db_uri not in cls._engine_map:
                    cls._engine_map[db_uri] = (
                        mlflow.store.db.utils.create_sqlalchemy_engine_with_retry(db_uri)
                    )
        return cls._engine_map[db_uri]

    def __init__(self, db_uri, default_artifact_root, read_db_uri=None):
        """
        Create a database backed store.

        Args:
            db_uri: The SQLAlchemy database URI string to connect to the database. See
                the `SQLAlchemy docs
                <https://docs.sqlalchemy.org/en/latest/core/engines.html#database-urls>`_
                for format specifications. MLflow supports the dialects ``mysql``,
                ``mssql``, ``sqlite``, and ``postgresql``.
            default_artifact_root: Path/URI to location suitable for large data (such as a blob
                store object, DBFS path, or shared NFS file system).
            read_db_uri: Optional SQLAlchemy database URI for a read replica. When provided,
                read operations (e.g. search_runs, get_experiment) are routed to this URI
                while write operations use ``db_uri``. If not provided, all operations
                use ``db_uri``.
        """
        super().__init__()
        self.db_uri = db_uri
        self.db_type = extract_db_type_from_uri(db_uri)
        self.artifact_root_uri = resolve_uri_if_local(default_artifact_root)
        self.engine = self._get_or_create_engine(db_uri)
        # Create the tables and run all DB migrations when any ORM-defined table is missing. This
        # covers an empty database and an existing database created by an older MLflow version,
        # which is migrated to the latest schema in place.
        if not mlflow.store.db.utils._all_tables_exist(self.engine):
            mlflow.store.db.utils._initialize_tables(self.engine)

        # Set up read replica engine if provided
        if read_db_uri and read_db_uri != db_uri:
            self.read_engine = self._get_or_create_engine(read_db_uri)
            WriteSessionMaker = sqlalchemy.orm.sessionmaker(bind=self.engine)
            ReadSessionMaker = sqlalchemy.orm.sessionmaker(bind=self.read_engine)
            self.ManagedSessionMaker = mlflow.store.db.utils._get_routing_session_maker(
                WriteSessionMaker, ReadSessionMaker, self.db_type
            )
        else:
            if read_db_uri and read_db_uri == db_uri:
                _logger.warning(
                    "read_db_uri is the same as the primary db_uri; "
                    "read replica routing will not be enabled. "
                    "This is likely a configuration mistake."
                )
            self.read_engine = None
            SessionMaker = sqlalchemy.orm.sessionmaker(bind=self.engine)
            self.ManagedSessionMaker = mlflow.store.db.utils._get_managed_session_maker(
                SessionMaker, self.db_type
            )

        mlflow.store.db.utils._verify_schema(self.engine)
        if self.read_engine is not None:
            mlflow.store.db.utils._verify_schema(self.read_engine)

        # Note: We intentionally do NOT create the artifact root directory here.
        # The LocalArtifactRepository creates it lazily when the first artifact is logged.
        # This avoids permission errors in read-only environments (e.g., K8s containers)
        # when the artifact root is local but never actually used.

        self._initialize_store_state()

    @property
    def supports_workspaces(self) -> bool:
        return False

    @property
    def supports_trace_archival(self) -> bool:
        return True

    def _get_active_workspace(self) -> str:
        """
        Get the active workspace name.

        In single-tenant mode, always returns DEFAULT_WORKSPACE_NAME.
        Workspace-aware subclasses override this to enforce isolation.
        """
        return DEFAULT_WORKSPACE_NAME

    def _get_query(self, session, model):
        """
        Return a query for ``model``. Workspace-aware subclasses override this to enforce scoping.
        """
        return session.query(model)

    @staticmethod
    def _artifact_path_segments(uri: str | None) -> list[str]:
        if not uri:
            return []

        if is_local_uri(uri):
            # For filesystem artifact stores, use stdlib path handling to remain
            # platform-safe (e.g., Windows drive letters and separators). Drive/root
            # components are stripped for cross-platform segment comparison while
            # leaving the original URI untouched.
            path = local_file_uri_to_path(uri) if uri.startswith("file:") else uri
            pure_path = PurePath(path)
            drive_root = f"{pure_path.drive}{pure_path.root}"
            skip_segments = {drive_root, pure_path.drive, pure_path.root, "", "/", "\\"}
            return [segment for segment in pure_path.parts if segment not in skip_segments]

        parsed = urlparse(uri)
        path = parsed.path if parsed.scheme else uri
        return [segment for segment in path.split("/") if segment]

    def _with_workspace_field(self, instance):
        if hasattr(instance, "workspace") and getattr(instance, "workspace", None) is None:
            instance.workspace = DEFAULT_WORKSPACE_NAME
        return instance

    def _initialize_store_state(self):
        with self.ManagedSessionMaker() as session:
            workspace_scoped_experiment = (
                session
                .query(SqlExperiment.experiment_id)
                .filter(SqlExperiment.workspace.isnot(None))
                .filter(SqlExperiment.workspace != DEFAULT_WORKSPACE_NAME)
                .first()
            )
            if workspace_scoped_experiment:
                raise MlflowException(
                    "Cannot disable workspaces because experiments exist outside the default "
                    "workspace (i.e., assigned to non-default workspaces). Enable workspace "
                    "support (MLFLOW_ENABLE_WORKSPACES=true) or move those experiments back to the "
                    "default workspace before starting the tracking store in single-tenant mode.",
                    error_code=INVALID_STATE,
                )

        try:
            self.get_experiment(str(self.DEFAULT_EXPERIMENT_ID))
        except MlflowException as exc:
            if exc.error_code and exc.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                raise
            # Default experiment doesn't exist, create it
            with self.ManagedSessionMaker(read_only=False) as session:
                self._create_default_experiment(session)

    def _get_dialect(self):
        return self.engine.dialect.name

    def _dispose_engine(self):
        self.engine.dispose()

    def _set_zero_value_insertion_for_autoincrement_column(self, session):
        if self.db_type == MYSQL:
            # config letting MySQL override default
            # to allow 0 value for experiment ID (auto increment column)
            session.execute(sql.text("SET @@SESSION.sql_mode='NO_AUTO_VALUE_ON_ZERO';"))
        if self.db_type == MSSQL:
            # config letting MSSQL override default
            # to allow any manual value inserted into IDENTITY column
            session.execute(sql.text("SET IDENTITY_INSERT experiments ON;"))

    # DB helper methods to allow zero values for columns with auto increments
    def _unset_zero_value_insertion_for_autoincrement_column(self, session):
        if self.db_type == MYSQL:
            session.execute(sql.text("SET @@SESSION.sql_mode='';"))
        if self.db_type == MSSQL:
            session.execute(sql.text("SET IDENTITY_INSERT experiments OFF;"))

    def _create_default_experiment(self, session):
        """
        MLflow UI and client code expects a default experiment with ID 0.
        This method uses SQL insert statement to create the default experiment as a hack, since
        experiment table uses 'experiment_id' column is a PK and is also set to auto increment.
        MySQL and other implementation do not allow value '0' for such cases.

        ToDo: Identify a less hacky mechanism to create default experiment 0
        """
        table = SqlExperiment.__tablename__
        creation_time = get_current_time_millis()
        default_experiment = {
            SqlExperiment.experiment_id.name: int(SqlAlchemyStore.DEFAULT_EXPERIMENT_ID),
            SqlExperiment.name.name: Experiment.DEFAULT_EXPERIMENT_NAME,
            SqlExperiment.artifact_location.name: str(self._get_artifact_location(0)),
            SqlExperiment.lifecycle_stage.name: LifecycleStage.ACTIVE,
            SqlExperiment.creation_time.name: creation_time,
            SqlExperiment.last_update_time.name: creation_time,
            SqlExperiment.workspace.name: DEFAULT_WORKSPACE_NAME,
        }

        def decorate(s):
            if is_string_type(s):
                return repr(s)
            else:
                return str(s)

        # Get a list of keys to ensure we have a deterministic ordering
        columns = list(default_experiment.keys())
        values = ", ".join([decorate(default_experiment.get(c)) for c in columns])

        try:
            self._set_zero_value_insertion_for_autoincrement_column(session)
            session.execute(
                sql.text(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({values});")
            )
        except IntegrityError as e:
            # Tolerate experiment 0 already existing so this method is idempotent
            session.rollback()
            default_experiment_exists = (
                session
                .query(SqlExperiment.experiment_id)
                .filter(SqlExperiment.experiment_id == int(SqlAlchemyStore.DEFAULT_EXPERIMENT_ID))
                .first()
            )
            if default_experiment_exists is None:
                raise
            _logger.debug(
                "Default experiment (ID 0) already exists. Swallowing IntegrityError: %s",
                e,
            )
        finally:
            self._unset_zero_value_insertion_for_autoincrement_column(session)

    def _get_or_create(self, session, model, **kwargs):
        instance = self._get_query(session, model).filter_by(**kwargs).first()
        created = False

        if instance:
            return instance, created
        else:
            instance = self._with_workspace_field(model(**kwargs))
            session.add(instance)
            created = True

        return instance, created

    def _get_artifact_location(self, experiment_id):
        return append_to_uri_path(self.artifact_root_uri, str(experiment_id))

    def create_experiment(self, name, artifact_location=None, tags=None):
        _validate_experiment_name(name)
        if artifact_location:
            artifact_location = resolve_uri_if_local(artifact_location)
            _validate_experiment_artifact_location_length(artifact_location)
        if tags:
            for tag in tags:
                _validate_experiment_tag(tag.key, tag.value)
        with self.ManagedSessionMaker(read_only=False) as session:
            try:
                creation_time = get_current_time_millis()
                experiment = self._with_workspace_field(
                    SqlExperiment(
                        name=name,
                        lifecycle_stage=LifecycleStage.ACTIVE,
                        artifact_location=artifact_location,
                        creation_time=creation_time,
                        last_update_time=creation_time,
                    )
                )
                experiment.tags = (
                    [SqlExperimentTag(key=tag.key, value=tag.value) for tag in tags] if tags else []
                )
                session.add(experiment)
                session.flush()
                if not artifact_location:
                    # This requires a double flush: the first assigns the autoincremented ID so that
                    # we can derive the default artifact URI, and the second persists the update.
                    experiment.artifact_location = self._get_artifact_location(
                        experiment.experiment_id
                    )
                    session.flush()
            except sqlalchemy.exc.IntegrityError as e:
                raise MlflowException(
                    f"Experiment(name={name}) already exists. Error: {e}",
                    RESOURCE_ALREADY_EXISTS,
                )

            return str(experiment.experiment_id)

    def _search_experiments(
        self,
        view_type,
        max_results,
        filter_string,
        order_by,
        page_token,
    ):
        effective_retention_context = (
            self._get_effective_experiment_trace_archival_retention_context()
        )

        def compute_next_token(current_size):
            next_token = None
            if max_results + 1 == current_size:
                final_offset = offset + max_results
                next_token = SearchExperimentsUtils.create_page_token(final_offset)

            return next_token

        self._validate_max_results_param(max_results)
        with self.ManagedSessionMaker() as session:
            parsed_filters = SearchExperimentsUtils.parse_search_filter(filter_string)
            attribute_filters, non_attribute_filters = _get_search_experiments_filter_clauses(
                parsed_filters, self._get_dialect()
            )

            order_by_clauses = _get_search_experiments_order_by_clauses(order_by)
            offset = SearchUtils.parse_start_offset_from_page_token(page_token)
            lifecycle_stages = set(LifecycleStage.view_type_to_stages(view_type))

            experiment_filters = [
                *attribute_filters,
                SqlExperiment.lifecycle_stage.in_(lifecycle_stages),
                *self._experiment_where_clauses(),
            ]
            stmt = (
                reduce(lambda s, f: s.join(f), non_attribute_filters, select(SqlExperiment))
                .options(*self._get_eager_experiment_query_options())
                .filter(*experiment_filters)
                .order_by(*order_by_clauses)
                .offset(offset)
                .limit(max_results + 1)
            )
            queried_experiments = session.execute(stmt).scalars(SqlExperiment).all()
            experiments = [
                self._to_experiment(e, effective_retention_context) for e in queried_experiments
            ]
            next_page_token = compute_next_token(len(experiments))

        return experiments[:max_results], next_page_token

    def search_experiments(
        self,
        view_type=ViewType.ACTIVE_ONLY,
        max_results=SEARCH_MAX_RESULTS_DEFAULT,
        filter_string=None,
        order_by=None,
        page_token=None,
    ):
        experiments, next_page_token = self._search_experiments(
            view_type, max_results, filter_string, order_by, page_token
        )
        return PagedList(experiments, next_page_token)

    def _get_effective_experiment_trace_archival_retention_context(
        self,
    ) -> tuple[str, set[str]] | None:
        """
        Resolve the broader-scope retention context used to populate experiment entities.

        Returns:
            A tuple of ``(broader_retention, long_retention_allowlist)`` when broader-scope trace
            archival is configured for the current store context. Returns ``None`` when
            effective experiment retention should be left unset.
        """
        try:
            trace_archival_config = get_trace_archival_server_config()
            if trace_archival_config is None:
                return None
            if not trace_archival_config.enabled:
                return None

            broader_retention = trace_archival_config.retention
            resolved_trace_archival_config = self.resolve_trace_archival_config(
                default_trace_archival_location=trace_archival_config.location,
                default_retention=broader_retention,
            ).with_broader_defaults(
                default_location=trace_archival_config.location,
                default_retention=broader_retention,
            )
            broader_retention = resolved_trace_archival_config.config.retention

            return (
                _validate_trace_archival_retention_string(broader_retention),
                set(trace_archival_config.long_retention_allowlist),
            )
        except MlflowException:
            _logger.warning(
                "Ignoring invalid trace archival configuration while resolving effective "
                "experiment retention.",
                exc_info=True,
            )
            return None

    def _to_experiment(
        self,
        sql_experiment: SqlExperiment,
        effective_retention_context: tuple[str, set[str]] | None = None,
    ) -> Experiment:
        effective_trace_archival_retention = None
        if effective_retention_context is not None:
            broader_retention, long_retention_allowlist = effective_retention_context
            effective_trace_archival_retention = _resolve_effective_trace_archival_retention(
                experiment_id=str(sql_experiment.experiment_id),
                experiment_tags={tag.key: tag.value for tag in sql_experiment.tags},
                broader_retention=broader_retention,
                long_retention_allowlist=long_retention_allowlist,
            )

        return sql_experiment.to_mlflow_entity(
            effective_trace_archival_retention=effective_trace_archival_retention
        )

    def _get_experiment(self, session, experiment_id, view_type, eager=False):
        """
        Args:
            eager: If ``True``, eagerly loads the experiments's tags. If ``False``, these tags
                are not eagerly loaded and will be loaded if/when their corresponding
                object properties are accessed from the resulting ``SqlExperiment`` object.
        """
        experiment_id = experiment_id or SqlAlchemyStore.DEFAULT_EXPERIMENT_ID
        stages = LifecycleStage.view_type_to_stages(view_type)
        query_options = self._get_eager_experiment_query_options() if eager else []

        experiment_id_int = _parse_experiment_id(experiment_id)

        experiment = (
            self
            ._get_query(session, SqlExperiment)
            .options(*query_options)
            .filter(
                SqlExperiment.experiment_id == experiment_id_int,
                SqlExperiment.lifecycle_stage.in_(stages),
            )
            .one_or_none()
        )

        if experiment is None:
            raise MlflowException(
                f"No Experiment with id={experiment_id_int} exists", RESOURCE_DOES_NOT_EXIST
            )

        return experiment

    def _experiment_where_clauses(self):
        """
        Hook for subclasses to append additional filters to experiment queries.
        """
        return []

    def _filter_experiment_ids(self, session, experiment_ids, lifecycle_stage: str | None = None):
        """
        Hook for subclasses to filter experiment IDs (e.g., for workspaces).

        When ``lifecycle_stage`` is specified, only return IDs for experiments in that stage.
        """
        if lifecycle_stage is None:
            return experiment_ids

        return [
            row.experiment_id
            for row in session
            .query(SqlExperiment.experiment_id)
            .filter(
                SqlExperiment.experiment_id.in_(experiment_ids),
                SqlExperiment.lifecycle_stage == lifecycle_stage,
            )
            .all()
        ]

    def _filter_entity_ids(
        self, session, entity_type: EntityAssociationType, entity_ids: list[str]
    ):
        """
        Hook for subclasses to filter entity IDs (e.g., for workspaces).
        """
        return entity_ids

    def _filter_association_query(self, session, query, target_type, id_column):
        """
        Hook for subclasses to add additional filters to entity association queries.
        Returns the query with any additional filters applied.
        """
        return query

    def _filter_endpoint_binding_query(self, session, query):
        """
        Hook for subclasses to add additional filters to endpoint binding queries.
        Returns the query with any additional filters applied.
        """
        return query

    def _validate_run_accessible(self, session, run_id: str) -> None:
        """
        Hook for subclasses to validate run access. No-op by default.

        In single-tenant mode, validation is not needed - the database will
        raise appropriate errors if the run doesn't exist (e.g., foreign key
        constraints or empty query results).
        """
        return

    def _validate_trace_accessible(self, session, trace_id: str) -> None:
        """
        Hook for subclasses to validate trace access. No-op by default.

        In single-tenant mode, validation is not needed - the database will
        raise appropriate errors if the trace doesn't exist.
        """
        return

    def _validate_dataset_accessible(self, session, dataset_id: str) -> None:
        """
        Hook for subclasses to validate dataset access. No-op by default.

        In single-tenant mode, validation is not needed - the database will
        raise appropriate errors if the dataset doesn't exist.
        """
        return

    @staticmethod
    def _get_eager_experiment_query_options():
        """
        A list of SQLAlchemy query options that can be used to eagerly load the following
        experiment attributes when fetching an experiment: ``tags``.
        """
        return [
            # Use a subquery load rather than a joined load in order to minimize the memory overhead
            # of the eager loading procedure. For more information about relationship loading
            # techniques, see https://docs.sqlalchemy.org/en/13/orm/
            # loading_relationships.html#relationship-loading-techniques
            sqlalchemy.orm.subqueryload(SqlExperiment.tags),
        ]

    def get_experiment(self, experiment_id):
        effective_retention_context = (
            self._get_effective_experiment_trace_archival_retention_context()
        )
        with self.ManagedSessionMaker() as session:
            experiment = self._get_experiment(session, experiment_id, ViewType.ALL, eager=True)
            return self._to_experiment(experiment, effective_retention_context)

    def get_experiment_by_name(self, experiment_name):
        """
        Specialized implementation for SQL backed store.
        """
        effective_retention_context = (
            self._get_effective_experiment_trace_archival_retention_context()
        )
        with self.ManagedSessionMaker() as session:
            stages = LifecycleStage.view_type_to_stages(ViewType.ALL)
            experiment = (
                self
                ._get_query(session, SqlExperiment)
                .options(*self._get_eager_experiment_query_options())
                .filter(
                    SqlExperiment.name == experiment_name,
                    SqlExperiment.lifecycle_stage.in_(stages),
                )
                .one_or_none()
            )
            if experiment is None:
                return None
            return self._to_experiment(experiment, effective_retention_context)

    def delete_experiment(self, experiment_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(session, experiment_id, ViewType.ACTIVE_ONLY)
            experiment.lifecycle_stage = LifecycleStage.DELETED
            experiment.last_update_time = get_current_time_millis()
            runs = self._list_run_infos(session, experiment_id)
            for run in runs:
                self._mark_run_deleted(session, run)
            session.add(experiment)

    def _hard_delete_experiment(self, experiment_id):
        """
        Permanently delete a experiment (metadata and metrics, tags, parameters).
        This is used by the ``mlflow gc`` command line and is not intended to be used elsewhere.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(
                experiment_id=experiment_id,
                session=session,
                view_type=ViewType.DELETED_ONLY,
            )
            # Rollup tables deliberately have no experiment foreign key. Remove their rows in the
            # same transaction so backends that reuse integer experiment ids (notably SQLite)
            # cannot expose aggregates or rebuild state from the deleted experiment.
            experiment_id_int = _parse_experiment_id(experiment_id)
            for model in (
                SqlTraceRollupRebuild,
                SqlTraceMetricDailyRollup,
                SqlSpanCostDailyRollup,
                SqlAssessmentDailyRollup,
            ):
                session.query(model).filter(model.experiment_id == experiment_id_int).delete(
                    synchronize_session=False
                )
            session.delete(experiment)

    def _mark_run_deleted(self, session, run):
        # Delete assessments associated with the run. The source run ID is stored
        # in the assessment_metadata JSON field under the reserved
        # "mlflow.assessment.sourceRunId" key, not in the run_id column.
        source_run_id_pattern = f'"{AssessmentMetadataKey.SOURCE_RUN_ID}": "{run.run_uuid}"'
        assessment_filter = SqlAssessments.assessment_metadata.contains(source_run_id_pattern)
        # Invalidate assessment rollups for every experiment/day these rows fall in
        # before deleting them, so the maintenance engine rebuilds the affected
        # partitions and stale aggregates are never served (mirrors delete_assessment
        # and _enqueue_rollup_rebuilds_for_trace_delete).
        self._enqueue_assessment_rebuilds_for_filter(session, assessment_filter)
        session.query(SqlAssessments).filter(assessment_filter).delete(synchronize_session=False)

        run.lifecycle_stage = LifecycleStage.DELETED
        run.deleted_time = get_current_time_millis()
        session.add(run)

    def _enqueue_assessment_rebuilds_for_filter(self, session, assessment_filter) -> None:
        """Invalidate assessment partitions before bulk-deleting the matching rows.

        The rows can span multiple experiments and days, so group the denormalized
        ``experiment_id``/``trace_timestamp_ms`` by experiment and enqueue one
        ASSESSMENT rebuild batch per experiment while the source rows still exist.
        """
        if not rollups_enabled():
            return

        day_bucket = func.floor(SqlAssessments.trace_timestamp_ms / MS_PER_DAY)
        cutoff_ms = get_current_time_millis() - ROLLUP_ELIGIBILITY_LAG_MS
        affected_partitions = (
            session
            .query(SqlAssessments.experiment_id, day_bucket.label("day_bucket"))
            .filter(
                assessment_filter,
                SqlAssessments.experiment_id.isnot(None),
                SqlAssessments.trace_timestamp_ms.isnot(None),
                SqlAssessments.trace_timestamp_ms <= cutoff_ms,
            )
            .distinct()
            .order_by(SqlAssessments.experiment_id, day_bucket)
        )
        enqueue_rollup_rebuild_partitions(
            session,
            (
                (RollupFamily.ASSESSMENT, int(experiment_id), [int(bucket) * MS_PER_DAY])
                for experiment_id, bucket in affected_partitions
            ),
        )

    def _mark_run_active(self, session, run):
        run.lifecycle_stage = LifecycleStage.ACTIVE
        run.deleted_time = None
        session.add(run)

    def _list_run_infos(self, session, experiment_id):
        return (
            self
            ._get_query(session, SqlRun)
            .filter(SqlRun.experiment_id == _parse_experiment_id(experiment_id))
            .all()
        )

    def restore_experiment(self, experiment_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(session, experiment_id, ViewType.DELETED_ONLY)
            experiment.lifecycle_stage = LifecycleStage.ACTIVE
            experiment.last_update_time = get_current_time_millis()
            runs = self._list_run_infos(session, experiment_id)
            for run in runs:
                self._mark_run_active(session, run)
            session.add(experiment)

    def rename_experiment(self, experiment_id, new_name):
        _validate_experiment_name(new_name)
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(session, experiment_id, ViewType.ALL)
            if experiment.lifecycle_stage != LifecycleStage.ACTIVE:
                raise MlflowException("Cannot rename a non-active experiment.", INVALID_STATE)

            experiment.name = new_name
            experiment.last_update_time = get_current_time_millis()
            session.add(experiment)
            try:
                session.flush()
            except sqlalchemy.exc.IntegrityError as e:
                raise MlflowException(
                    f"Experiment(name={new_name}) already exists.",
                    RESOURCE_ALREADY_EXISTS,
                ) from e

    def create_run(self, experiment_id, user_id, start_time, tags, run_name):
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self.get_experiment(experiment_id)
            self._check_experiment_is_active(experiment)

            run_id = uuid.uuid4().hex
            artifact_location = append_to_uri_path(
                experiment.artifact_location,
                run_id,
                SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
            )
            # Keep the last value for duplicate tag keys; each key is one row in the tags table.
            tags = list({tag.key: tag for tag in tags or []}.values())
            run_name_tag = _get_run_name_from_tags(tags)
            if run_name and run_name_tag and (run_name != run_name_tag):
                raise MlflowException(
                    "Both 'run_name' argument and 'mlflow.runName' tag are specified, but with "
                    f"different values (run_name='{run_name}', mlflow.runName='{run_name_tag}').",
                    INVALID_PARAMETER_VALUE,
                )
            run_name = run_name or run_name_tag or _generate_random_name()
            if not run_name_tag:
                # Drop an empty `mlflow.runName` tag to avoid a duplicate tag primary key
                tags = [tag for tag in tags if tag.key != MLFLOW_RUN_NAME]
                tags.append(RunTag(key=MLFLOW_RUN_NAME, value=run_name))
            run = SqlRun(
                name=run_name,
                artifact_uri=artifact_location,
                run_uuid=run_id,
                experiment_id=experiment_id,
                source_type=SourceType.to_string(SourceType.UNKNOWN),
                source_name="",
                entry_point_name="",
                user_id=user_id,
                status=RunStatus.to_string(RunStatus.RUNNING),
                start_time=start_time,
                end_time=None,
                deleted_time=None,
                source_version="",
                lifecycle_stage=LifecycleStage.ACTIVE,
            )

            run.tags = [SqlTag(key=tag.key, value=tag.value) for tag in tags]
            session.add(run)

            run = run.to_mlflow_entity()
            inputs_list = self._get_run_inputs(session, [run_id])
            dataset_inputs = inputs_list[0] if inputs_list else []
            return Run(run.info, run.data, RunInputs(dataset_inputs=dataset_inputs))

    def _get_run(self, session, run_uuid, eager=False):
        """
        Args:
            eager: If ``True``, eagerly loads the run's summary metrics (``latest_metrics``),
                params, and tags when fetching the run. If ``False``, these attributes
                are not eagerly loaded and will be loaded when their corresponding
                object properties are accessed from the resulting ``SqlRun`` object.
        """
        query_options = self._get_eager_run_query_options() if eager else []
        runs = (
            self
            ._get_query(session, SqlRun)
            .options(*query_options)
            .filter(SqlRun.run_uuid == run_uuid)
            .all()
        )

        if len(runs) == 0:
            raise MlflowException(f"Run with id={run_uuid} not found", RESOURCE_DOES_NOT_EXIST)
        if len(runs) > 1:
            raise MlflowException(
                f"Expected only 1 run with id={run_uuid}. Found {len(runs)}.",
                INVALID_STATE,
            )

        return runs[0]

    def _trace_query(self, session, for_update_or_delete=False, workspace=None):
        query = self._get_query(session, SqlTraceInfo)
        if for_update_or_delete:
            return self._apply_trace_row_lock(query)
        return query

    def _apply_trace_row_lock(self, query):
        if self.db_type == MSSQL:
            return query.with_hint(
                SqlTraceInfo,
                "WITH (UPDLOCK, ROWLOCK)",
                dialect_name="mssql",
            )
        return query.with_for_update()

    def _trace_row_lock_query(self, session, trace_ids: list[str]):
        """
        Build a locking SELECT over the given trace_info rows, held until the transaction ends.

        log_spans() recomputes the trace-level token usage and cost from the trace's stored spans
        and overwrites the metadata, which makes it a read-modify-write. Without this lock, two
        log_spans() calls for the same trace would each miss the other's uncommitted spans, and the
        last writer would drop the other batch's usage.

        Rows are locked in request_id order so that concurrent transactions acquire them in the
        same order, and callers must lock before writing any span rows so that the trace row is
        always locked ahead of span rows, matching the order the archival paths use. Together
        these reduce the likelihood of deadlocks between overlapping transactions.

        NB: this queries SqlTraceInfo directly instead of going through `_trace_query()`, whose
        workspace-aware override joins experiments. Locking through that join would also lock the
        experiment row and serialize every trace in the experiment. Workspace scoping stays
        enforced by the `_trace_query()` fetch that resolved these trace IDs, and only rows it
        resolved are locked here.
        """
        query = (
            session
            .query(SqlTraceInfo)
            .filter(SqlTraceInfo.request_id.in_(trace_ids))
            .order_by(SqlTraceInfo.request_id)
        )
        return self._apply_trace_row_lock(query)

    def _stored_span_rows_query(self, session, trace_ids: list[str]):
        """
        Fetch the stored span rows log_spans() recomputes trace-level token usage and cost from.

        On MySQL this must be a locking read. Under InnoDB's default REPEATABLE READ, a plain
        SELECT is served from the snapshot taken at the transaction's first read, which predates
        the trace row lock, so it could miss spans committed by a log_spans() call that held the
        lock before us. A locking read always reads the latest committed rows. The other backends
        already see committed data once the lock wait ends (READ COMMITTED on PostgreSQL and SQL
        Server, a single writer on SQLite), so they keep the plain SELECT and avoid taking span
        row locks.
        """
        query = session.query(
            SqlSpan.trace_id,
            SqlSpan.span_id,
            SqlSpan.parent_span_id,
            SqlSpan.content,
        ).filter(
            SqlSpan.trace_id.in_(trace_ids),
            SqlSpan.content != "",
        )
        if self.db_type == MYSQL:
            query = query.with_for_update()
        return query

    def _stored_child_span_rows_query(
        self, session, trace_ids: list[str], parent_span_ids: list[str]
    ):
        """
        Fetch the stored spans of ``trace_ids`` whose parent is one of ``parent_span_ids``. Like
        ``_stored_span_rows_query``, this is a locking read on MySQL so it sees spans committed by
        a log_spans() call that held the trace row lock before us.
        """
        query = session.query(
            SqlSpan.trace_id,
            SqlSpan.span_id,
            SqlSpan.parent_span_id,
        ).filter(
            SqlSpan.trace_id.in_(trace_ids),
            SqlSpan.parent_span_id.in_(parent_span_ids),
            SqlSpan.content != "",
        )
        if self.db_type == MYSQL:
            query = query.with_for_update()
        return query

    def _dataset_query(self, session):
        return self._get_query(session, SqlEvaluationDataset)

    def _get_run_inputs(self, session, run_uuids):
        datasets_with_tags = (
            session
            .query(
                SqlInput.input_uuid,
                SqlInput.destination_id.label("run_uuid"),
                SqlDataset,
                SqlInputTag,
            )
            .select_from(SqlInput)
            .join(SqlDataset, SqlInput.source_id == SqlDataset.dataset_uuid)
            .outerjoin(SqlInputTag, SqlInputTag.input_uuid == SqlInput.input_uuid)
            .filter(SqlInput.destination_type == "RUN", SqlInput.destination_id.in_(run_uuids))
            .order_by("run_uuid")
        ).all()

        dataset_inputs_per_run = defaultdict(dict)
        for input_uuid, run_uuid, dataset_sql, tag_sql in datasets_with_tags:
            dataset_inputs = dataset_inputs_per_run[run_uuid]
            dataset_uuid = dataset_sql.dataset_uuid
            dataset_input = dataset_inputs.get(dataset_uuid)
            if dataset_input is None:
                dataset_entity = dataset_sql.to_mlflow_entity()
                dataset_input = DatasetInput(dataset=dataset_entity, tags=[])
                dataset_inputs[dataset_uuid] = dataset_input
            if tag_sql is not None:
                dataset_input.tags.append(tag_sql.to_mlflow_entity())
        return [list(dataset_inputs_per_run[run_uuid].values()) for run_uuid in run_uuids]

    @staticmethod
    def _get_eager_run_query_options():
        """
        A list of SQLAlchemy query options that can be used to eagerly load the following
        run attributes when fetching a run: ``latest_metrics``, ``params``, and ``tags``.
        """
        return [
            # Use a select in load rather than a joined load in order to minimize the memory
            # overhead of the eager loading procedure. For more information about relationship
            # loading techniques, see https://docs.sqlalchemy.org/en/13/orm/
            # loading_relationships.html#relationship-loading-techniques
            sqlalchemy.orm.selectinload(SqlRun.latest_metrics),
            sqlalchemy.orm.selectinload(SqlRun.params),
            sqlalchemy.orm.selectinload(SqlRun.tags),
        ]

    def _check_run_is_active(self, run):
        if run.lifecycle_stage != LifecycleStage.ACTIVE:
            raise MlflowException(
                (
                    f"The run {run.run_uuid} must be in the 'active' state. "
                    f"Current state is {run.lifecycle_stage}."
                ),
                INVALID_PARAMETER_VALUE,
            )

    def _check_experiment_is_active(self, experiment):
        if experiment.lifecycle_stage != LifecycleStage.ACTIVE:
            raise MlflowException(
                (
                    f"The experiment {experiment.experiment_id} must be in the 'active' state. "
                    f"Current state is {experiment.lifecycle_stage}."
                ),
                INVALID_PARAMETER_VALUE,
            )

    def update_run_info(self, run_id, run_status, end_time, run_name):
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            return self._update_run_info(session, run, run_status, end_time, run_name)

    def _update_run_info(self, session, run, run_status, end_time, run_name):
        if run_status is not None:
            run.status = RunStatus.to_string(run_status)
        if end_time is not None:
            run.end_time = end_time
        if run_name:
            run.name = run_name
            run_name_tag = self._try_get_run_tag(session, run.run_uuid, MLFLOW_RUN_NAME)
            if run_name_tag is None:
                run.tags.append(SqlTag(key=MLFLOW_RUN_NAME, value=run_name))
            else:
                run_name_tag.value = run_name

        session.add(run)
        return run.to_mlflow_entity().info

    def _try_get_run_tag(self, session, run_id, tagKey, eager=False):
        query_options = self._get_eager_run_query_options() if eager else []
        return (
            session
            .query(SqlTag)
            .options(*query_options)
            .filter(SqlTag.run_uuid == run_id, SqlTag.key == tagKey)
            .one_or_none()
        )

    def get_run(self, run_id):
        with self.ManagedSessionMaker() as session:
            # Load the run with the specified id and eagerly load its summary metrics, params, and
            # tags. These attributes are referenced during the invocation of
            # ``run.to_mlflow_entity()``, so eager loading helps avoid additional database queries
            # that are otherwise executed at attribute access time under a lazy loading model.
            run = self._get_run(run_uuid=run_id, session=session, eager=True)
            mlflow_run = run.to_mlflow_entity()
            # Get the run inputs and add to the run
            inputs = self._get_run_inputs(run_uuids=[run_id], session=session)[0]
            model_inputs = self._get_model_inputs(run_id, session)
            model_outputs = self._get_model_outputs(run_id, session)
            return Run(
                mlflow_run.info,
                mlflow_run.data,
                RunInputs(dataset_inputs=inputs, model_inputs=model_inputs),
                RunOutputs(model_outputs),
            )

    def restore_run(self, run_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            run.lifecycle_stage = LifecycleStage.ACTIVE
            run.deleted_time = None
            session.add(run)

    def delete_run(self, run_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._mark_run_deleted(session, run)

    def _hard_delete_run(self, run_id):
        """
        Permanently delete a run (metadata and metrics, tags, parameters).
        This is used by the ``mlflow gc`` command line and is not intended to be used elsewhere.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            # ORM delete cascades load every child row into the session, which can exhaust memory
            # for runs with large metric histories. Bulk deletes keep memory usage independent of
            # history size.
            self._get_run(run_uuid=run_id, session=session)
            for model in _RUN_DELETE_CASCADE_MODELS:
                session.query(model).filter(model.run_uuid == run_id).delete(
                    synchronize_session=False
                )
            session.query(SqlRun).filter(SqlRun.run_uuid == run_id).delete(
                synchronize_session=False
            )

    def _get_deleted_runs(self, older_than=0):
        """
        Get all deleted run ids.

        Args:
            older_than: get runs that is older than this variable in number of milliseconds.
                        defaults to 0 ms to get all deleted runs.
        """
        current_time = get_current_time_millis()
        with self.ManagedSessionMaker() as session:
            runs = (
                self
                ._get_query(session, SqlRun)
                .filter(
                    SqlRun.lifecycle_stage == LifecycleStage.DELETED,
                    SqlRun.deleted_time <= (current_time - older_than),
                )
                .all()
            )
            return [run.run_uuid for run in runs]

    def log_metric(self, run_id, metric):
        # simply call _log_metrics and let it handle the rest

        if metric.model_id is not None:
            with self.ManagedSessionMaker() as session:
                run = self._get_run(run_uuid=run_id, session=session)
                self._check_run_is_active(run)
                experiment_id = run.experiment_id
            self._log_model_metrics(run_id, [metric], experiment_id=experiment_id)

        self._log_metrics(run_id, [metric])

    def sanitize_metric_value(self, metric_value: float) -> tuple[bool, float]:
        """
        Returns a tuple of two values:
            - A boolean indicating whether the metric is NaN.
            - The metric value, which is set to 0 if the metric is NaN.
        """
        is_nan = math.isnan(metric_value)
        if is_nan:
            value = 0
        elif math.isinf(metric_value):
            #  NB: Sql can not represent Infs = > We replace +/- Inf with max/min 64b float
            # value
            value = 1.7976931348623157e308 if metric_value > 0 else -1.7976931348623157e308
        else:
            value = metric_value
        return is_nan, value

    def _log_metrics(self, run_id, metrics):
        # Retry on DB deadlock: each attempt opens a fresh session in _log_metrics_once, so the
        # victim is redriven instead of surfacing an HTTP 503.
        return self._run_with_deadlock_retry(self._log_metrics_once, run_id, metrics)

    def _log_metrics_once(self, run_id, metrics):
        # Duplicate metric values are eliminated here to maintain
        # the same behavior in log_metric
        metric_instances = []
        seen = set()
        is_single_metric = len(metrics) == 1
        for idx, metric in enumerate(metrics):
            _validate_metric(
                metric.key,
                metric.value,
                metric.timestamp,
                metric.step,
                path="" if is_single_metric else f"metrics[{idx}]",
            )
            if metric not in seen:
                is_nan, value = self.sanitize_metric_value(metric.value)
                metric_instances.append(
                    SqlMetric(
                        run_uuid=run_id,
                        key=metric.key,
                        value=value,
                        timestamp=metric.timestamp,
                        step=metric.step,
                        is_nan=is_nan,
                    )
                )
            seen.add(metric)

        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)

            def _insert_metrics(metric_instances):
                session.add_all(metric_instances)
                self._update_latest_metrics_if_necessary(metric_instances, session)
                session.commit()

            try:
                _insert_metrics(metric_instances)
            except sqlalchemy.exc.IntegrityError:
                # Primary key can be violated if it is tried to log a metric with same value,
                # timestamp, step, and key within the same run.
                # Roll back the current session to make it usable for further transactions. In
                # the event of an error during "commit", a rollback is required in order to
                # continue using the session. In this case, we re-use the session to query
                # SqlMetric
                session.rollback()
                # Determine which metrics from this batch already exist in the DB.
                # Uses chunked exact-PK lookups (OR-of-AND on all identity columns)
                # so recovery work is bounded by the batch size rather than the run's
                # history size. Each predicate matches at most one row, so recovery
                # returns at most one row per candidate identity.
                #
                # This replaces an earlier approach that scanned the full per-key
                # history and caused OOM / gateway timeouts on large runs
                # (see https://github.com/mlflow/mlflow/issues/24577).

                def _metric_id(key, timestamp, step, value, is_nan):
                    """Build the dedup identity for a metric within one run.

                    Covers metric_pk minus run_uuid: (key, timestamp, step, value, is_nan).
                    NaN metrics are stored as value=0, is_nan=True; keying on is_nan
                    (not float('nan')) avoids Python's nan != nan breaking set lookups.
                    """
                    return (key, timestamp, step, value, is_nan)

                # Build an ordered identity-to-instance mapping. Using a dict
                # preserves insertion order and deduplicates same-batch entries
                # (e.g. multiple NaN objects that sanitize to the same DB identity).
                metrics_by_id = {}
                for m in metric_instances:
                    metrics_by_id.setdefault(
                        _metric_id(m.key, m.timestamp, m.step, m.value, m.is_nan), m
                    )

                candidates = list(metrics_by_id)

                existing_ids = set()
                for i in range(0, len(candidates), _METRIC_DEDUP_CHUNK_SIZE):
                    chunk = candidates[i : i + _METRIC_DEDUP_CHUNK_SIZE]
                    row_predicates = [
                        and_(
                            SqlMetric.key == key,
                            SqlMetric.timestamp == timestamp,
                            SqlMetric.step == step,
                            SqlMetric.value == value,
                            SqlMetric.is_nan == is_nan,
                        )
                        for key, timestamp, step, value, is_nan in chunk
                    ]
                    rows = (
                        session
                        .query(
                            SqlMetric.key,
                            SqlMetric.timestamp,
                            SqlMetric.step,
                            SqlMetric.value,
                            SqlMetric.is_nan,
                        )
                        .filter(
                            SqlMetric.run_uuid == run_id,
                            or_(*row_predicates),
                        )
                        .all()
                    )
                    existing_ids.update(_metric_id(*row) for row in rows)

                metric_instances = [
                    m for metric_id, m in metrics_by_id.items() if metric_id not in existing_ids
                ]
                # if there exist metrics that were tried to be logged & rolled back even
                # though they were not violating the PK, log them
                if non_existing_metrics := metric_instances:
                    _insert_metrics(non_existing_metrics)

    def _log_model_metrics(
        self,
        run_id: str,
        metrics: list[Metric],
        experiment_id: str,
        dataset_uuid: str | None = None,
    ) -> None:
        if not metrics:
            return

        is_single_metric = len(metrics) == 1
        seen: set[tuple[Any, ...]] = set()
        sanitized_metrics: list[tuple[Metric, float | None]] = []
        for idx, metric in enumerate(metrics):
            if metric.model_id is None:
                continue

            _validate_metric(
                metric.key,
                metric.value,
                metric.timestamp,
                metric.step,
                path="" if is_single_metric else f"metrics[{idx}]",
            )
            # Key on a tuple rather than the ``Metric`` itself because NaN != NaN, so two
            # identical NaN metrics would otherwise both be inserted and violate the primary key.
            metric_id = (
                metric.model_id,
                metric.key,
                metric.timestamp,
                metric.step,
                None if math.isnan(metric.value) else metric.value,
                metric.dataset_name,
                metric.dataset_digest,
            )
            if metric_id in seen:
                continue
            seen.add(metric_id)

            is_nan, value = self.sanitize_metric_value(metric.value)
            # ``logged_model_metrics`` has no ``is_nan`` column, so NaN is stored as NULL.
            # NULL never satisfies a numeric comparison and is read back as NaN.
            sanitized_metrics.append((metric, None if is_nan else value))

        if not sanitized_metrics:
            return

        with self.ManagedSessionMaker(read_only=False) as session:
            metric_instances = [
                SqlLoggedModelMetric(
                    model_id=metric.model_id,
                    metric_name=metric.key,
                    metric_timestamp_ms=metric.timestamp,
                    metric_step=metric.step,
                    metric_value=value,
                    experiment_id=experiment_id,
                    run_id=run_id,
                    dataset_uuid=dataset_uuid,
                    dataset_name=metric.dataset_name,
                    dataset_digest=metric.dataset_digest,
                )
                for metric, value in sanitized_metrics
            ]

            # Primary key can be violated if it is tried to log a metric with same value,
            # timestamp, step, and key within the same run. Rows committed concurrently between
            # the existence query and the commit (e.g. by async logging) can violate it again,
            # so the dedup is retried a bounded number of times.
            for attempt in range(_LOGGED_MODEL_METRIC_MAX_INSERT_ATTEMPTS):
                try:
                    session.add_all(metric_instances)
                    session.commit()
                    return
                except sqlalchemy.exc.IntegrityError:
                    session.rollback()
                    if attempt == _LOGGED_MODEL_METRIC_MAX_INSERT_ATTEMPTS - 1:
                        raise
                    existing_metrics = _get_existing_logged_model_metric_ids(
                        session, run_id, metric_instances
                    )
                    remaining = [
                        m
                        for m in metric_instances
                        if _logged_model_metric_id(m) not in existing_metrics
                    ]
                    if not remaining:
                        return
                    if len(remaining) == len(metric_instances):
                        # No row in the batch matches a stored one, so the violation is not a
                        # duplicate (e.g. a different value for an existing primary key) and
                        # retrying would fail the same way.
                        raise
                    metric_instances = remaining

    def _update_latest_metrics_if_necessary(self, logged_metrics, session):
        def _compare_metrics(metric_a, metric_b):
            """
            Returns:
                True if ``metric_a`` is strictly more recent than ``metric_b``, as determined
                by ``step``, ``timestamp``, and ``value``. False otherwise.
            """
            return (metric_a.step, metric_a.timestamp, metric_a.value) > (
                metric_b.step,
                metric_b.timestamp,
                metric_b.value,
            )

        def _overwrite_metric(new_metric, old_metric):
            """
            Writes content of new_metric over old_metric. The content are `value`, `step`,
            `timestamp`, and `is_nan`.

            Returns:
                old_metric with its content updated.
            """
            old_metric.value = new_metric.value
            old_metric.step = new_metric.step
            old_metric.timestamp = new_metric.timestamp
            old_metric.is_nan = new_metric.is_nan
            return old_metric

        if not logged_metrics:
            return

        # Fetch the latest metric value corresponding to the specified run_id and metric keys and
        # lock their associated rows for the remainder of the transaction in order to ensure
        # isolation
        latest_metrics = {}
        # Globally sort + de-dup keys to prevent cross-batch deadlocks: every transaction locks
        # rows in the same order (the per-batch ORDER BY below only orders within one 500 batch).
        metric_keys = sorted({m.key for m in logged_metrics})
        # Divide metric keys into batches of 500 to avoid binding too many parameters to the SQL
        # query, which may produce limit exceeded errors or poor performance on certain database
        # platforms
        metric_key_batches = [metric_keys[i : i + 500] for i in range(0, len(metric_keys), 500)]
        for metric_key_batch in metric_key_batches:
            # First, determine which metric keys are present in the database
            latest_metrics_key_records_from_db = (
                session
                .query(SqlLatestMetric.key)
                .filter(
                    SqlLatestMetric.run_uuid == logged_metrics[0].run_uuid,
                    SqlLatestMetric.key.in_(metric_key_batch),
                )
                .all()
            )
            # Then, take a write lock on the rows corresponding to metric keys that are present,
            # ensuring that they aren't modified by another transaction until they can be
            # compared to the metric values logged by this transaction while avoiding gap locking
            # and next-key locking which may otherwise occur when issuing a `SELECT FOR UPDATE`
            # against nonexistent rows
            if len(latest_metrics_key_records_from_db) > 0:
                latest_metric_keys_from_db = [
                    record[0] for record in latest_metrics_key_records_from_db
                ]
                latest_metrics_batch = (
                    session
                    .query(SqlLatestMetric)
                    .filter(
                        SqlLatestMetric.run_uuid == logged_metrics[0].run_uuid,
                        SqlLatestMetric.key.in_(latest_metric_keys_from_db),
                    )
                    # Order by the metric run ID and key to ensure a consistent locking order
                    # across transactions, reducing deadlock likelihood
                    .order_by(SqlLatestMetric.run_uuid, SqlLatestMetric.key)
                    .with_for_update()
                    .all()
                )
                latest_metrics.update({m.key: m for m in latest_metrics_batch})

        # iterate over all logged metrics and compare them with corresponding
        # SqlLatestMetric entries
        # if there's no SqlLatestMetric entry for the current metric key,
        # create a new SqlLatestMetric instance and put it in
        # new_latest_metric_dict so that they can be saved later.
        new_latest_metric_dict = {}
        for logged_metric in logged_metrics:
            latest_metric = latest_metrics.get(logged_metric.key)
            # a metric key can be passed more then once within logged metrics
            # with different step/timestamp/value. However SqlLatestMetric
            # entries are inserted after this loop is completed.
            # so, retrieve the instances they were just created and use them
            # for comparison.
            new_latest_metric = new_latest_metric_dict.get(logged_metric.key)

            # just create a new SqlLatestMetric instance since both
            # latest_metric row or recently created instance does not exist
            if not latest_metric and not new_latest_metric:
                new_latest_metric = SqlLatestMetric(
                    run_uuid=logged_metric.run_uuid,
                    key=logged_metric.key,
                    value=logged_metric.value,
                    timestamp=logged_metric.timestamp,
                    step=logged_metric.step,
                    is_nan=logged_metric.is_nan,
                )
                new_latest_metric_dict[logged_metric.key] = new_latest_metric

            # there's no row but a new instance is recently created.
            # so, update the recent instance in new_latest_metric_dict if
            # metric comparison is successful.
            elif not latest_metric and new_latest_metric:
                if _compare_metrics(logged_metric, new_latest_metric):
                    new_latest_metric = _overwrite_metric(logged_metric, new_latest_metric)
                    new_latest_metric_dict[logged_metric.key] = new_latest_metric

            # compare with the row
            elif _compare_metrics(logged_metric, latest_metric):
                # editing the attributes of latest_metric, which is a
                # SqlLatestMetric instance will result in UPDATE in DB side.
                latest_metric = _overwrite_metric(logged_metric, latest_metric)

        if new_latest_metric_dict:
            session.add_all(new_latest_metric_dict.values())

    def get_metric_history(self, run_id, metric_key, max_results=None, page_token=None):
        """
        Return all logged values for a given metric.

        Args:
            run_id: Unique identifier for run.
            metric_key: Metric name within the run.
            max_results: An indicator for paginated results.
            page_token: Token indicating the page of metric history to fetch.

        Returns:
            A :py:class:`mlflow.store.entities.paged_list.PagedList` of
            :py:class:`mlflow.entities.Metric` entities if ``metric_key`` values
            have been logged to the ``run_id``, else an empty list.

        """
        with self.ManagedSessionMaker() as session:
            self._validate_run_accessible(session, run_id)
            query = session.query(SqlMetric).filter_by(run_uuid=run_id, key=metric_key)

            # Parse offset from page_token for pagination
            offset = SearchUtils.parse_start_offset_from_page_token(page_token)

            # Add ORDER BY clause to satisfy MSSQL requirement for OFFSET
            query = query.order_by(SqlMetric.timestamp, SqlMetric.step, SqlMetric.value)
            query = query.offset(offset)

            if max_results is not None:
                query = query.limit(max_results + 1)

            metrics = query.all()

            # Compute next token if more results are available
            next_token = None
            if max_results is not None and len(metrics) == max_results + 1:
                final_offset = offset + max_results
                next_token = SearchUtils.create_page_token(final_offset)
                metrics = metrics[:max_results]

            return PagedList([metric.to_mlflow_entity() for metric in metrics], next_token)

    def get_metric_history_bulk(self, run_ids, metric_key, max_results):
        """
        Return all logged values for a given metric.

        Args:
            run_ids: Unique identifiers of the runs from which to fetch the metric histories for
                the specified key.
            metric_key: Metric name within the runs.
            max_results: The maximum number of results to return.

        Returns:
            A List of SqlAlchemyStore.MetricWithRunId objects if metric_key values have been logged
            to one or more of the specified run_ids, else an empty list. Results are sorted by run
            ID in lexicographically ascending order, followed by timestamp, step, and value in
            numerically ascending order.
        """
        # NB: The SQLAlchemyStore does not currently support pagination for this API.
        # Raise if `page_token` is specified, as the functionality to support paged queries
        # is not implemented.
        with self.ManagedSessionMaker() as session:
            run_ids = self._filter_entity_ids(session, EntityAssociationType.RUN, list(run_ids))

            metrics = (
                session
                .query(SqlMetric)
                .filter(
                    SqlMetric.key == metric_key,
                    SqlMetric.run_uuid.in_(run_ids),
                )
                .order_by(
                    SqlMetric.run_uuid,
                    SqlMetric.timestamp,
                    SqlMetric.step,
                    SqlMetric.value,
                )
                .limit(max_results)
                .all()
            )
            return [
                MetricWithRunId(
                    run_id=metric.run_uuid,
                    metric=metric.to_mlflow_entity(),
                )
                for metric in metrics
            ]

    def get_max_step_for_metric(self, run_id, metric_key):
        with self.ManagedSessionMaker() as session:
            self._validate_run_accessible(session, run_id)
            max_step = (
                session
                .query(func.max(SqlMetric.step))
                .filter(SqlMetric.run_uuid == run_id, SqlMetric.key == metric_key)
                .scalar()
            )
            return max_step or 0

    def get_metric_history_bulk_interval_from_steps(self, run_id, metric_key, steps, max_results):
        with self.ManagedSessionMaker() as session:
            self._validate_run_accessible(session, run_id)
            metrics = (
                session
                .query(SqlMetric)
                .filter(
                    SqlMetric.key == metric_key,
                    SqlMetric.run_uuid == run_id,
                    SqlMetric.step.in_(steps),
                )
                .order_by(
                    SqlMetric.run_uuid,
                    SqlMetric.step,
                    SqlMetric.timestamp,
                    SqlMetric.value,
                )
                .limit(max_results)
                .all()
            )
            return [
                MetricWithRunId(
                    run_id=metric.run_uuid,
                    metric=metric.to_mlflow_entity(),
                )
                for metric in metrics
            ]

    def get_metric_history_bulk_interval(
        self,
        run_ids: list[str],
        metric_key: str,
        max_results: int,
        start_step: int | None,
        end_step: int | None,
    ) -> list[MetricWithRunId]:
        """Return up to ``max_results`` metrics per run, evenly sampled across the values logged
        for ``metric_key`` (optionally restricted to ``[start_step, end_step]``), always keeping
        the first and last points when ``max_results`` > 1 and returns only the last point when
        ``max_results`` == 1.

        The sampling is performed entirely in SQL using window functions, so the server
        materializes at most ~``max_results`` rows per run regardless of how many values were
        logged. The previous implementation downsampled by *distinct step* and then fetched
        every row for the sampled steps (capped at ``MAX_RESULTS_GET_METRIC_HISTORY``). That
        collapsed to a single step -- and thus returned tens of thousands of rows -- whenever
        many values shared one step (e.g. the default ``step=0`` used by ``log_metric`` without
        an explicit step), causing large memory spikes. Sampling by row instead of by step keeps
        the response bounded and representative of the whole range in that case.
        """
        if (start_step is None) != (end_step is None):
            raise MlflowException.invalid_parameter_value(
                "Both start_step and end_step must be specified together, "
                "or neither may be specified."
            )
        max_results = max(1, max_results)
        metrics_with_run_ids = []
        with self.ManagedSessionMaker() as session:
            for run_id in run_ids:
                self._validate_run_accessible(session, run_id)
            for run_id in run_ids:
                metrics_with_run_ids.extend(
                    self._sample_metric_history_single_run(
                        session, run_id, metric_key, max_results, start_step, end_step
                    )
                )
        return metrics_with_run_ids

    def _sample_metric_history_single_run(
        self, session, run_id, metric_key, max_results, start_step, end_step
    ) -> list[MetricWithRunId]:
        filters = [SqlMetric.run_uuid == run_id, SqlMetric.key == metric_key]
        if start_step is not None and end_step is not None:
            filters.append(SqlMetric.step >= start_step)
            filters.append(SqlMetric.step <= end_step)

        # ``is_nan`` is part of the metric primary key, so include it in every ordering to keep
        # sampling deterministic and preserve a NaN boundary point on ties.
        order_by = [SqlMetric.step, SqlMetric.timestamp, SqlMetric.value, SqlMetric.is_nan]

        if _supports_window_functions(session):
            rows = self._sample_rows_with_window_functions(session, filters, order_by, max_results)
        else:
            rows = self._sample_rows_in_python(session, filters, order_by, max_results)

        return [
            MetricWithRunId(
                run_id=run_id,
                metric=Metric(
                    key=metric_key,
                    value=row.value if not row.is_nan else float("nan"),
                    timestamp=row.timestamp,
                    step=row.step,
                ),
            )
            for row in rows
        ]

    def _sample_rows_with_window_functions(self, session, filters, order_by, max_results):
        # Assign each row to one of ``max_results`` evenly sized buckets across the full ordered
        # result set, then keep the first row of each bucket. NTILE produces one bucket per row
        # when there are fewer than ``max_results`` rows, so all rows are returned in that case.
        bucketed = (
            session
            .query(
                SqlMetric.value.label("value"),
                SqlMetric.timestamp.label("timestamp"),
                SqlMetric.step.label("step"),
                SqlMetric.is_nan.label("is_nan"),
                func.ntile(max_results).over(order_by=order_by).label("bucket"),
            )
            .filter(*filters)
            .subquery()
        )
        bucket_order = [bucketed.c.step, bucketed.c.timestamp, bucketed.c.value, bucketed.c.is_nan]
        ranked = session.query(
            bucketed.c.value,
            bucketed.c.timestamp,
            bucketed.c.step,
            bucketed.c.is_nan,
            func
            .row_number()
            .over(partition_by=bucketed.c.bucket, order_by=bucket_order)
            .label("rn"),
        ).subquery()
        rows = (
            session
            .query(ranked.c.value, ranked.c.timestamp, ranked.c.step, ranked.c.is_nan)
            .filter(ranked.c.rn == 1)
            .order_by(ranked.c.step, ranked.c.timestamp, ranked.c.value, ranked.c.is_nan)
            .all()
        )

        # NTILE captures each bucket's first row but not necessarily the global last (maximum) one,
        # so include it to preserve the metric's end boundary. Replace the last sampled point when
        # already at ``max_results`` so the response never exceeds the requested size.
        last_row = (
            session
            .query(SqlMetric.value, SqlMetric.timestamp, SqlMetric.step, SqlMetric.is_nan)
            .filter(*filters)
            .order_by(
                SqlMetric.step.desc(),
                SqlMetric.timestamp.desc(),
                SqlMetric.value.desc(),
                SqlMetric.is_nan.desc(),
            )
            .first()
        )

        def _row_key(row):
            value = None if row.is_nan else row.value
            return (row.step, row.timestamp, value, row.is_nan)

        if last_row is not None and (not rows or _row_key(rows[-1]) != _row_key(last_row)):
            if len(rows) >= max_results:
                rows[-1] = last_row
            else:
                rows.append(last_row)
        return rows

    def _sample_rows_in_python(self, session, filters, order_by, max_results):
        # Fallback for backends without window functions (MySQL < 8.0 / MariaDB < 10.2). The rows
        # are streamed server-side and an evenly spaced sample is kept, so the server holds at most
        # ~``max_results`` rows in memory regardless of how many values were logged.
        total = session.query(func.count()).select_from(SqlMetric).filter(*filters).scalar()
        if not total:
            return []
        target_indices = set(self._evenly_spaced_indices(total, max_results))

        rows_iter = (
            session
            .query(SqlMetric.value, SqlMetric.timestamp, SqlMetric.step, SqlMetric.is_nan)
            .filter(*filters)
            .order_by(*order_by)
            .yield_per(1000)
        )
        return [row for idx, row in enumerate(rows_iter) if idx in target_indices]

    def _search_datasets(self, experiment_ids):
        """
        Return all dataset summaries associated to the given experiments.

        Args:
            experiment_ids: List of experiment ids to scope the search

        Returns:
            A List of :py:class:`SqlAlchemyStore.DatasetSummary` entities.
        """

        MAX_DATASET_SUMMARIES_RESULTS = 1000
        experiment_ids = _parse_experiment_ids(experiment_ids)
        with self.ManagedSessionMaker() as session:
            experiment_ids = self._filter_experiment_ids(session, experiment_ids)
            # Note that the join with the input tag table is a left join. This is required so if an
            # input does not have the MLFLOW_DATASET_CONTEXT tag, we still return that entry as part
            # of the final result with the context set to None.
            summaries = (
                session
                .query(
                    SqlDataset.experiment_id,
                    SqlDataset.name,
                    SqlDataset.digest,
                    SqlInputTag.value,
                )
                .select_from(SqlDataset)
                .distinct()
                .join(SqlInput, SqlInput.source_id == SqlDataset.dataset_uuid)
                .join(
                    SqlInputTag,
                    and_(
                        SqlInput.input_uuid == SqlInputTag.input_uuid,
                        SqlInputTag.name == MLFLOW_DATASET_CONTEXT,
                    ),
                    isouter=True,
                )
                .filter(SqlDataset.experiment_id.in_(experiment_ids))
                .limit(MAX_DATASET_SUMMARIES_RESULTS)
                .all()
            )

            return [
                _DatasetSummary(
                    experiment_id=str(summary.experiment_id),
                    name=summary.name,
                    digest=summary.digest,
                    context=summary.value,
                )
                for summary in summaries
            ]

    def log_param(self, run_id, param):
        param = _validate_param(param.key, param.value)
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            # if we try to update the value of an existing param this will fail
            # because it will try to create it with same run_uuid, param key
            try:
                # This will check for various integrity checks for params table.
                # ToDo: Consider prior checks for null, type, param name validations, ... etc.
                self._get_or_create(
                    model=SqlParam,
                    session=session,
                    run_uuid=run_id,
                    key=param.key,
                    value=param.value,
                )
                # Explicitly commit the session in order to catch potential integrity errors
                # while maintaining the current managed session scope ("commit" checks that
                # a transaction satisfies uniqueness constraints and throws integrity errors
                # when they are violated; "get_or_create()" does not perform these checks). It is
                # important that we maintain the same session scope because, in the case of
                # an integrity error, we want to examine the uniqueness of parameter values using
                # the same database state that the session uses during "commit". Creating a new
                # session synchronizes the state with the database. As a result, if the conflicting
                # parameter value were to be removed prior to the creation of a new session,
                # we would be unable to determine the cause of failure for the first session's
                # "commit" operation.
                session.commit()
            except sqlalchemy.exc.IntegrityError:
                # Roll back the current session to make it usable for further transactions. In the
                # event of an error during "commit", a rollback is required in order to continue
                # using the session. In this case, we re-use the session because the SqlRun, `run`,
                # is lazily evaluated during the invocation of `run.params`.
                session.rollback()
                existing_params = [p.value for p in run.params if p.key == param.key]
                if len(existing_params) > 0:
                    old_value = existing_params[0]
                    if old_value != param.value:
                        raise MlflowException(
                            "Changing param values is not allowed. Param with key='{}' was already"
                            " logged with value='{}' for run ID='{}'. Attempted logging new value"
                            " '{}'.".format(param.key, old_value, run_id, param.value),
                            INVALID_PARAMETER_VALUE,
                        )
                else:
                    raise

    def _log_params(self, run_id, params):
        if not params:
            return

        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            existing_params = {p.key: p.value for p in run.params}
            new_params = []
            non_matching_params = []
            for param in params:
                if param.key in existing_params:
                    if param.value != existing_params[param.key]:
                        non_matching_params.append({
                            "key": param.key,
                            "old_value": existing_params[param.key],
                            "new_value": param.value,
                        })
                    continue
                new_params.append(SqlParam(run_uuid=run_id, key=param.key, value=param.value))

            if non_matching_params:
                raise MlflowException(
                    "Changing param values is not allowed. Params were already"
                    f" logged='{non_matching_params}' for run ID='{run_id}'.",
                    INVALID_PARAMETER_VALUE,
                )

            if not new_params:
                return

            session.add_all(new_params)

    def set_experiment_tag(self, experiment_id, tag):
        """
        Set a tag for the specified experiment

        Args:
            experiment_id: String ID of the experiment
            tag: ExperimentRunTag instance to log
        """
        _validate_experiment_tag(tag.key, tag.value)
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(
                session, experiment_id, ViewType.ALL
            ).to_mlflow_entity()
            self._check_experiment_is_active(experiment)
            session.merge(
                SqlExperimentTag(experiment_id=experiment_id, key=tag.key, value=tag.value)
            )

    def delete_experiment_tag(self, experiment_id, key):
        """
        Delete a tag from the specified experiment

        Args:
            experiment_id: String ID of the experiment
            key: String name of the tag to be deleted
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self._get_experiment(
                session, experiment_id, ViewType.ALL
            ).to_mlflow_entity()
            self._check_experiment_is_active(experiment)
            filtered_tags = (
                session
                .query(SqlExperimentTag)
                .filter_by(experiment_id=_parse_experiment_id(experiment_id), key=key)
                .all()
            )
            if len(filtered_tags) == 0:
                raise MlflowException(
                    f"No tag with name: {key} in experiment with id {experiment_id}",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            elif len(filtered_tags) > 1:
                raise MlflowException(
                    "Bad data in database - tags for a specific experiment must have "
                    "a single unique value. "
                    "See https://mlflow.org/docs/latest/ml/getting-started/logging-first-model/step3-create-experiment/#notes-on-tags-vs-experiments",
                    error_code=INVALID_STATE,
                )
            session.delete(filtered_tags[0])

    def set_tag(self, run_id, tag):
        """
        Set a tag on a run.

        Args:
            run_id: String ID of the run.
            tag: RunTag instance to log.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            tag = _validate_tag(tag.key, tag.value)
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            if tag.key == MLFLOW_RUN_NAME:
                self._update_run_info(session, run, None, None, tag.value)
            else:
                # NB: Updating the run_info will set the tag. No need to do it twice.
                session.merge(SqlTag(run_uuid=run_id, key=tag.key, value=tag.value))

    def _set_tags(self, run_id, tags):
        """
        Set multiple tags on a run

        Args:
            run_id: String ID of the run
            tags: List of RunTag instances to log
        """
        if not tags:
            return

        tags = [_validate_tag(t.key, t.value, path=f"tags[{idx}]") for (idx, t) in enumerate(tags)]

        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)

            def _try_insert_tags(attempt_number, max_retries):
                try:
                    current_tags = (
                        session
                        .query(SqlTag)
                        .filter(
                            SqlTag.run_uuid == run_id,
                            SqlTag.key.in_([t.key for t in tags]),
                        )
                        .all()
                    )
                    current_tags = {t.key: t for t in current_tags}

                    new_tag_dict = {}
                    for tag in tags:
                        # NB: If the run name tag is explicitly set, update the run info attribute
                        # and do not resubmit the tag for overwrite as the tag will be set within
                        # `_update_run_info()`
                        if tag.key == MLFLOW_RUN_NAME:
                            self._update_run_info(session, run, None, None, tag.value)
                        else:
                            current_tag = current_tags.get(tag.key)
                            new_tag = new_tag_dict.get(tag.key)

                            # update the SqlTag if it is already present in DB
                            if current_tag:
                                current_tag.value = tag.value
                                continue

                            # if a SqlTag instance is already present in `new_tag_dict`,
                            # this means that multiple tags with the same key were passed to
                            # `set_tags`.
                            # In this case, we resolve potential conflicts by updating the value
                            # of the existing instance to the value of `tag`
                            if new_tag:
                                new_tag.value = tag.value
                            # otherwise, put it into the dict
                            else:
                                new_tag = SqlTag(run_uuid=run_id, key=tag.key, value=tag.value)

                            new_tag_dict[tag.key] = new_tag

                    # finally, save new entries to DB.
                    session.add_all(new_tag_dict.values())
                    session.commit()
                except sqlalchemy.exc.IntegrityError:
                    session.rollback()
                    # two concurrent operations may try to attempt to insert tags.
                    # apply retry here.
                    if attempt_number > max_retries:
                        raise MlflowException(
                            "Failed to set tags with given within {} retries. Keys: {}".format(
                                max_retries, [t.key for t in tags]
                            )
                        )
                    sleep_duration = (2**attempt_number) - 1
                    sleep_duration += random.uniform(0, 1)
                    time.sleep(sleep_duration)
                    _try_insert_tags(attempt_number + 1, max_retries=max_retries)

            _try_insert_tags(attempt_number=0, max_retries=3)

    def delete_tag(self, run_id, key):
        """
        Delete a tag from a run. This is irreversible.

        Args:
            run_id: String ID of the run
            key: Name of the tag
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            filtered_tags = session.query(SqlTag).filter_by(run_uuid=run_id, key=key).all()
            if len(filtered_tags) == 0:
                raise MlflowException(
                    f"No tag with name: {key} in run with id {run_id}",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            elif len(filtered_tags) > 1:
                raise MlflowException(
                    "Bad data in database - tags for a specific run must have "
                    "a single unique value. "
                    "See https://mlflow.org/docs/latest/tracking.html#adding-tags-to-runs",
                    error_code=INVALID_STATE,
                )
            session.delete(filtered_tags[0])

    def _search_runs(
        self,
        experiment_ids,
        filter_string,
        run_view_type,
        max_results,
        order_by,
        page_token,
    ):
        def compute_next_token(current_size):
            next_token = None
            if max_results is not None and current_size == max_results + 1:
                final_offset = offset + max_results
                next_token = SearchUtils.create_page_token(final_offset)

            return next_token

        self._validate_max_results_param(max_results, allow_null=True)

        stages = set(LifecycleStage.view_type_to_stages(run_view_type))

        with self.ManagedSessionMaker() as session:
            # Fetch the appropriate runs and eagerly load their summary metrics, params, and
            # tags. These run attributes are referenced during the invocation of
            # ``run.to_mlflow_entity()``, so eager loading helps avoid additional database queries
            # that are otherwise executed at attribute access time under a lazy loading model.
            parsed_filters = SearchUtils.parse_search_filter(filter_string)
            cases_orderby, parsed_orderby, sorting_joins = _get_orderby_clauses(order_by, session)

            stmt = select(SqlRun, *cases_orderby)
            (
                attribute_filters,
                non_attribute_filters,
                dataset_filters,
            ) = _get_sqlalchemy_filter_clauses(parsed_filters, session, self._get_dialect())
            for non_attr_filter in non_attribute_filters:
                stmt = stmt.join(non_attr_filter)
            for dataset_filter in dataset_filters:
                stmt = stmt.join(
                    dataset_filter,
                    SqlRun.run_uuid == dataset_filter.c.destination_id,
                )
            # using an outer join is necessary here because we want to be able to sort
            # on a column (tag, metric or param) without removing the lines that
            # do not have a value for this column (which is what inner join would do)
            for j in sorting_joins:
                stmt = stmt.outerjoin(j)

            offset = SearchUtils.parse_start_offset_from_page_token(page_token)
            experiment_ids = _parse_experiment_ids(experiment_ids)
            experiment_ids = self._filter_experiment_ids(session, experiment_ids)
            stmt = (
                stmt
                .distinct()
                .options(*self._get_eager_run_query_options())
                .filter(
                    SqlRun.experiment_id.in_(experiment_ids),
                    SqlRun.lifecycle_stage.in_(stages),
                    *attribute_filters,
                )
                .order_by(*parsed_orderby)
                .offset(offset)
            )
            if max_results is not None:
                stmt = stmt.limit(max_results + 1)
            queried_runs = session.execute(stmt).scalars(SqlRun).all()

            runs = [run.to_mlflow_entity() for run in queried_runs]
            run_ids = [run.info.run_id for run in runs]

            # add inputs and outputs to runs
            inputs = self._get_run_inputs(run_uuids=run_ids, session=session)
            model_outputs_map = self._get_model_outputs_bulk(run_ids=run_ids, session=session)
            runs_with_inputs_outputs = []
            for i, run in enumerate(runs):
                runs_with_inputs_outputs.append(
                    Run(
                        run.info,
                        run.data,
                        RunInputs(dataset_inputs=inputs[i]),
                        RunOutputs(model_outputs_map[run.info.run_id]),
                    )
                )

            next_page_token = compute_next_token(len(runs_with_inputs_outputs))

            # Trim results if we fetched an extra row to check for more pages
            if next_page_token and max_results is not None:
                runs_with_inputs_outputs = runs_with_inputs_outputs[:max_results]

        return runs_with_inputs_outputs, next_page_token

    def log_batch(self, run_id, metrics, params, tags):
        _validate_run_id(run_id)
        metrics, params, tags = _validate_batch_log_data(metrics, params, tags)
        _validate_batch_log_limits(metrics, params, tags)
        _validate_param_keys_unique(params)

        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            experiment_id = run.experiment_id
        # Each helper owns its transaction, so release the validation connection first.
        try:
            self._log_params(run_id, params)
            self._log_metrics(run_id, metrics)
            self._log_model_metrics(run_id, metrics, experiment_id=experiment_id)
            self._set_tags(run_id, tags)
        except MlflowException as e:
            raise e
        except Exception as e:
            raise MlflowException(e, INTERNAL_ERROR)

    def record_logged_model(self, run_id, mlflow_model):
        from mlflow.models import Model

        if not isinstance(mlflow_model, Model):
            raise TypeError(
                f"Argument 'mlflow_model' should be mlflow.models.Model, got '{type(mlflow_model)}'"
            )
        model_dict = mlflow_model.get_tags_dict()
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            if previous_tag := [t for t in run.tags if t.key == MLFLOW_LOGGED_MODELS]:
                value = json.dumps(json.loads(previous_tag[0].value) + [model_dict])
            else:
                value = json.dumps([model_dict])
            _validate_tag(MLFLOW_LOGGED_MODELS, value)
            session.merge(SqlTag(key=MLFLOW_LOGGED_MODELS, value=value, run_uuid=run_id))

    def log_inputs(
        self,
        run_id: str,
        datasets: list[DatasetInput] | None = None,
        models: list[LoggedModelInput] | None = None,
    ):
        """
        Log inputs, such as datasets, to the specified run.

        Args:
            run_id: String id for the run
            datasets: List of :py:class:`mlflow.entities.DatasetInput` instances to log
                as inputs to the run.
            models: List of :py:class:`mlflow.entities.LoggedModelInput` instances to log
                as inputs to the run.

        Returns:
            None.
        """
        _validate_run_id(run_id)
        if datasets is not None:
            if not isinstance(datasets, list):
                raise TypeError(f"Argument 'datasets' should be a list, got '{type(datasets)}'")
            _validate_dataset_inputs(datasets)

        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            experiment_id = run.experiment_id
            self._check_run_is_active(run)
        # `_log_inputs_impl` owns its transaction, so release the validation connection first.
        try:
            self._log_inputs_impl(experiment_id, run_id, datasets, models)
        except MlflowException as e:
            raise e
        except Exception as e:
            raise MlflowException(e, INTERNAL_ERROR)

    def _log_inputs_impl(
        self,
        experiment_id,
        run_id,
        dataset_inputs: list[DatasetInput] | None = None,
        models: list[LoggedModelInput] | None = None,
    ):
        dataset_inputs = dataset_inputs or []
        for dataset_input in dataset_inputs:
            if dataset_input.dataset is None:
                raise MlflowException(
                    "Dataset input must have a dataset associated with it.",
                    INTERNAL_ERROR,
                )

        # dedup dataset_inputs list if two dataset inputs have the same name and digest
        # keeping the first occurrence
        name_digest_keys = {}
        for dataset_input in dataset_inputs:
            key = (dataset_input.dataset.name, dataset_input.dataset.digest)
            if key not in name_digest_keys:
                name_digest_keys[key] = dataset_input
        dataset_inputs = list(name_digest_keys.values())

        with self.ManagedSessionMaker(read_only=False) as session:
            dataset_names_to_check = [
                dataset_input.dataset.name for dataset_input in dataset_inputs
            ]
            dataset_digests_to_check = [
                dataset_input.dataset.digest for dataset_input in dataset_inputs
            ]
            # find all datasets with the same name and digest
            # if the dataset already exists, use the existing dataset uuid
            existing_datasets = (
                session
                .query(SqlDataset)
                .filter(SqlDataset.experiment_id == experiment_id)
                .filter(SqlDataset.name.in_(dataset_names_to_check))
                .filter(SqlDataset.digest.in_(dataset_digests_to_check))
                .all()
            )
            dataset_uuids = {}
            for existing_dataset in existing_datasets:
                dataset_uuids[(existing_dataset.name, existing_dataset.digest)] = (
                    existing_dataset.dataset_uuid
                )

            # collect all objects to write to DB in a single list
            objs_to_write = []

            # add datasets to objs_to_write
            for dataset_input in dataset_inputs:
                if (
                    dataset_input.dataset.name,
                    dataset_input.dataset.digest,
                ) not in dataset_uuids:
                    new_dataset_uuid = uuid.uuid4().hex
                    dataset_uuids[(dataset_input.dataset.name, dataset_input.dataset.digest)] = (
                        new_dataset_uuid
                    )
                    objs_to_write.append(
                        SqlDataset(
                            dataset_uuid=new_dataset_uuid,
                            experiment_id=experiment_id,
                            name=dataset_input.dataset.name,
                            digest=dataset_input.dataset.digest,
                            dataset_source_type=dataset_input.dataset.source_type,
                            dataset_source=dataset_input.dataset.source,
                            dataset_schema=dataset_input.dataset.schema,
                            dataset_profile=dataset_input.dataset.profile,
                        )
                    )

            # find all inputs with the same source_id and destination_id
            # if the input already exists, use the existing input uuid
            existing_inputs = (
                session
                .query(SqlInput)
                .filter(SqlInput.source_type == "DATASET")
                .filter(SqlInput.source_id.in_(dataset_uuids.values()))
                .filter(SqlInput.destination_type == "RUN")
                .filter(SqlInput.destination_id == run_id)
                .all()
            )
            input_uuids = {}
            for existing_input in existing_inputs:
                input_uuids[(existing_input.source_id, existing_input.destination_id)] = (
                    existing_input.input_uuid
                )

            # add input edges to objs_to_write
            for dataset_input in dataset_inputs:
                dataset_uuid = dataset_uuids[
                    (dataset_input.dataset.name, dataset_input.dataset.digest)
                ]
                if (dataset_uuid, run_id) not in input_uuids:
                    new_input_uuid = uuid.uuid4().hex
                    input_uuids[(dataset_input.dataset.name, dataset_input.dataset.digest)] = (
                        new_input_uuid
                    )
                    objs_to_write.append(
                        SqlInput(
                            input_uuid=new_input_uuid,
                            source_type="DATASET",
                            source_id=dataset_uuid,
                            destination_type="RUN",
                            destination_id=run_id,
                        )
                    )
                    # add input tags to objs_to_write
                    objs_to_write.extend(
                        SqlInputTag(
                            input_uuid=new_input_uuid,
                            name=input_tag.key,
                            value=input_tag.value,
                        )
                        for input_tag in dataset_input.tags
                    )

            if models:
                for model in models:
                    session.merge(
                        SqlInput(
                            input_uuid=uuid.uuid4().hex,
                            source_type="RUN_INPUT",
                            source_id=run_id,
                            destination_type="MODEL_INPUT",
                            destination_id=model.model_id,
                        )
                    )

            session.add_all(objs_to_write)

    def log_outputs(self, run_id: str, models: list[LoggedModelOutput]):
        with self.ManagedSessionMaker(read_only=False) as session:
            run = self._get_run(run_uuid=run_id, session=session)
            self._check_run_is_active(run)
            session.add_all(
                SqlInput(
                    input_uuid=uuid.uuid4().hex,
                    source_type="RUN_OUTPUT",
                    source_id=run_id,
                    destination_type="MODEL_OUTPUT",
                    destination_id=model.model_id,
                    step=model.step,
                )
                for model in models
            )

    def _get_model_inputs(
        self,
        run_id: str,
        session: sqlalchemy.orm.Session | None = None,
    ) -> list[LoggedModelInput]:
        return [
            LoggedModelInput(model_id=input.destination_id)
            for input in (
                session
                .query(SqlInput)
                .filter(
                    SqlInput.source_type == "RUN_INPUT",
                    SqlInput.source_id == run_id,
                    SqlInput.destination_type == "MODEL_INPUT",
                )
                .all()
            )
        ]

    def _get_model_outputs(
        self,
        run_id: str,
        session: sqlalchemy.orm.Session,
    ) -> list[LoggedModelOutput]:
        return [
            LoggedModelOutput(model_id=output.destination_id, step=output.step)
            for output in session
            .query(SqlInput)
            .filter(
                SqlInput.source_type == "RUN_OUTPUT",
                SqlInput.source_id == run_id,
                SqlInput.destination_type == "MODEL_OUTPUT",
            )
            .all()
        ]

    def _get_model_outputs_bulk(
        self,
        run_ids: list[str],
        session: sqlalchemy.orm.Session,
    ) -> dict[str, list[LoggedModelOutput]]:
        """
        Fetch model outputs for multiple runs in a single query.
        Returns a dict mapping run_id to list of LoggedModelOutput.
        """
        outputs = (
            session
            .query(SqlInput)
            .filter(
                SqlInput.source_type == "RUN_OUTPUT",
                SqlInput.source_id.in_(run_ids),
                SqlInput.destination_type == "MODEL_OUTPUT",
            )
            .all()
        )

        outputs_per_run = defaultdict(list)
        for output in outputs:
            outputs_per_run[output.source_id].append(
                LoggedModelOutput(model_id=output.destination_id, step=output.step)
            )

        # Ensure all run_ids are present in the result, even if they have no outputs
        return {run_id: outputs_per_run.get(run_id, []) for run_id in run_ids}

    #######################################################################################
    # Logged models
    #######################################################################################
    def create_logged_model(
        self,
        experiment_id: str,
        name: str | None = None,
        source_run_id: str | None = None,
        tags: list[LoggedModelTag] | None = None,
        params: list[LoggedModelParameter] | None = None,
        model_type: str | None = None,
    ) -> LoggedModel:
        _validate_logged_model_name(name)
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self.get_experiment(experiment_id)
            self._check_experiment_is_active(experiment)
            model_id = f"m-{str(uuid.uuid4()).replace('-', '')}"
            artifact_location = append_to_uri_path(
                experiment.artifact_location,
                SqlAlchemyStore.MODELS_FOLDER_NAME,
                model_id,
                SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
            )
            name = name or _generate_random_name()
            creation_timestamp = get_current_time_millis()
            logged_model = SqlLoggedModel(
                model_id=model_id,
                experiment_id=experiment_id,
                name=name,
                artifact_location=artifact_location,
                creation_timestamp_ms=creation_timestamp,
                last_updated_timestamp_ms=creation_timestamp,
                model_type=model_type,
                status=LoggedModelStatus.PENDING.to_int(),
                lifecycle_stage=LifecycleStage.ACTIVE,
                source_run_id=source_run_id,
            )
            session.add(logged_model)

            if params:
                session.add_all(
                    SqlLoggedModelParam(
                        model_id=logged_model.model_id,
                        experiment_id=experiment_id,
                        param_key=param.key,
                        param_value=param.value,
                    )
                    for param in params
                )

            if tags:
                session.add_all(
                    SqlLoggedModelTag(
                        model_id=logged_model.model_id,
                        experiment_id=experiment_id,
                        tag_key=tag.key,
                        tag_value=tag.value,
                    )
                    for tag in tags
                )

            session.commit()
            return logged_model.to_mlflow_entity()

    def log_logged_model_params(self, model_id: str, params: list[LoggedModelParameter]):
        with self.ManagedSessionMaker(read_only=False) as session:
            logged_model = self._get_logged_model_record(session, model_id)
            session.add_all(
                SqlLoggedModelParam(
                    model_id=model_id,
                    experiment_id=logged_model.experiment_id,
                    param_key=param.key,
                    param_value=param.value,
                )
                for param in params
            )

    def _get_logged_model_record(self, session, model_id: str) -> SqlLoggedModel:
        logged_model = (
            self
            ._get_query(session, SqlLoggedModel)
            .filter(SqlLoggedModel.model_id == model_id)
            .one_or_none()
        )
        if not logged_model:
            self._raise_model_not_found(model_id)
        return logged_model

    def _raise_model_not_found(self, model_id: str):
        raise MlflowException(
            f"Logged model with ID '{model_id}' not found.",
            RESOURCE_DOES_NOT_EXIST,
        )

    def get_logged_model(self, model_id: str, allow_deleted: bool = False) -> LoggedModel:
        with self.ManagedSessionMaker() as session:
            query = self._get_query(session, SqlLoggedModel).filter(
                SqlLoggedModel.model_id == model_id,
            )
            if not allow_deleted:
                query = query.filter(SqlLoggedModel.lifecycle_stage != LifecycleStage.DELETED)

            logged_model = query.first()
            if not logged_model:
                self._raise_model_not_found(model_id)

            return logged_model.to_mlflow_entity()

    def delete_logged_model(self, model_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            logged_model = self._get_logged_model_record(session, model_id)
            logged_model.lifecycle_stage = LifecycleStage.DELETED
            logged_model.last_updated_timestamp_ms = get_current_time_millis()
            session.commit()

    def _hard_delete_logged_model(self, model_id):
        with self.ManagedSessionMaker(read_only=False) as session:
            logged_model = session.get(SqlLoggedModel, model_id)
            if not logged_model:
                self._raise_model_not_found(model_id)
            session.delete(logged_model)

    def _get_deleted_logged_models(self, older_than=0):
        current_time = get_current_time_millis()
        with self.ManagedSessionMaker() as session:
            models = (
                self
                ._get_query(session, SqlLoggedModel)
                .filter(
                    SqlLoggedModel.lifecycle_stage == LifecycleStage.DELETED,
                    SqlLoggedModel.last_updated_timestamp_ms <= (current_time - older_than),
                )
                .all()
            )
            return [m.model_id for m in models]

    def finalize_logged_model(self, model_id: str, status: LoggedModelStatus) -> LoggedModel:
        with self.ManagedSessionMaker(read_only=False) as session:
            logged_model = self._get_logged_model_record(session, model_id)
            logged_model.status = status.to_int()
            logged_model.last_updated_timestamp_ms = get_current_time_millis()
            session.commit()
            return logged_model.to_mlflow_entity()

    def set_logged_model_tags(self, model_id: str, tags: list[LoggedModelTag]) -> None:
        with self.ManagedSessionMaker(read_only=False) as session:
            logged_model = self._get_logged_model_record(session, model_id)
            # Dedupe by key so a repeated key in one call keeps the last value (matching the
            # previous ``session.merge`` behavior); PostgreSQL's ``ON CONFLICT DO UPDATE``
            # rejects statements that touch the same row twice.
            deduped = {tag.key: tag.value for tag in tags}
            rows = [
                {
                    "model_id": model_id,
                    "experiment_id": logged_model.experiment_id,
                    "tag_key": key,
                    "tag_value": value,
                }
                for key, value in deduped.items()
            ]
            _bulk_upsert(session, SqlLoggedModelTag, rows)

    def delete_logged_model_tag(self, model_id: str, key: str) -> None:
        with self.ManagedSessionMaker(read_only=False) as session:
            self._get_logged_model_record(session, model_id)
            count = (
                session
                .query(SqlLoggedModelTag)
                .filter(
                    SqlLoggedModelTag.model_id == model_id,
                    SqlLoggedModelTag.tag_key == key,
                )
                .delete()
            )
            if count == 0:
                raise MlflowException(
                    f"No tag with key {key!r} found for model with ID {model_id!r}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

    def register_scorer(
        self, experiment_id: str, name: str, serialized_scorer: str
    ) -> ScorerVersion:
        """
        Register a scorer for an experiment.

        Args:
            experiment_id: The experiment ID.
            name: The scorer name.
            serialized_scorer: The serialized scorer string (JSON).

        Returns:
            mlflow.entities.ScorerVersion: The newly registered scorer version with scorer_id.

        Raises:
            MlflowException: If the scorer name is invalid, if the model is invalid,
                if the scorer references a gateway endpoint that does not exist, or if the
                experiment has a scorer whose name differs from ``name`` but that the database
                compares as equal (``RESOURCE_ALREADY_EXISTS``).
        """
        # Validate scorer name
        validate_scorer_name(name)

        # These lookups open their own sessions, so run them before the outer session
        # checks out a connection; nesting them deadlocks a bounded connection pool.
        # Validate experiment exists and is active
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)

        # Parse serialized_scorer and validate its contents
        serialized_data = json.loads(serialized_scorer)

        # Validate model if present
        model = extract_model_from_serialized_scorer(serialized_data)
        validate_scorer_model(model)

        endpoint_id = None
        if is_gateway_model(model):
            endpoint_name = extract_endpoint_ref(model)
            # Resolve name to ID - raises MlflowException if endpoint doesn't exist
            endpoint = self.get_gateway_endpoint(name=endpoint_name)
            endpoint_id = endpoint.endpoint_id
            # Update serialized scorer with endpoint ID instead of name
            serialized_data = update_model_in_serialized_scorer(
                serialized_data, build_gateway_model(endpoint.endpoint_id)
            )
            serialized_scorer = json.dumps(serialized_data)

        with self.ManagedSessionMaker(read_only=False) as session:
            scorer = self._find_sql_scorer_by_collation(
                session, int(experiment.experiment_id), name
            )
            if scorer is not None and scorer.scorer_name != name:
                # Only on a database that compares names without case or accents. The scorer
                # table allows one scorer per name there, so the only option would be to add a
                # version to the existing scorer, which would bypass the permission grants on its
                # real name. The message leaves out that name, which the caller may not be allowed
                # to see.
                raise MlflowException(
                    f"Experiment {experiment_id} already has a scorer whose name this database "
                    f"compares as equal to {name!r}, so a scorer named {name!r} cannot be "
                    "registered. Use a different name.",
                    RESOURCE_ALREADY_EXISTS,
                )

            if scorer is None:
                # Create the scorer record with a new UUID
                scorer_id = str(uuid.uuid4())
                scorer = SqlScorer(
                    experiment_id=int(experiment.experiment_id),
                    scorer_name=name,
                    scorer_id=scorer_id,
                )
                session.add(scorer)
                session.flush()  # Flush to get the scorer record

            # Find the maximum version for this scorer
            max_version = (
                session
                .query(func.max(SqlScorerVersion.scorer_version))
                .filter(SqlScorerVersion.scorer_id == scorer.scorer_id)
                .scalar()
            )

            # Set new version (1 if no existing scorer, otherwise max + 1)
            new_version = 1 if max_version is None else max_version + 1

            # Create and save the new scorer version record
            sql_scorer_version = SqlScorerVersion(
                scorer_id=scorer.scorer_id,
                scorer_version=new_version,
                serialized_scorer=serialized_scorer,
            )

            session.add(sql_scorer_version)

            # Create endpoint binding if scorer uses a gateway endpoint
            # Verify endpoint exists in DB (handles mocked tests and race conditions)
            if endpoint_id is not None:
                endpoint_exists = (
                    self
                    ._get_query(session, SqlGatewayEndpoint)
                    .filter(SqlGatewayEndpoint.endpoint_id == endpoint_id)
                    .first()
                )
                if endpoint_exists is not None:
                    # Delete any existing binding for this scorer (in case of re-registration)
                    # Use scorer_id for globally unique identification across experiments
                    session.query(SqlGatewayEndpointBinding).filter(
                        SqlGatewayEndpointBinding.resource_type == GatewayResourceType.SCORER.value,
                        SqlGatewayEndpointBinding.resource_id == scorer.scorer_id,
                    ).delete()

                    binding = SqlGatewayEndpointBinding(
                        endpoint_id=endpoint_id,
                        resource_type=GatewayResourceType.SCORER.value,
                        resource_id=scorer.scorer_id,
                        display_name=name,
                        created_at=get_current_time_millis(),
                        last_updated_at=get_current_time_millis(),
                    )
                    session.add(binding)

            session.flush()

            entity = sql_scorer_version.to_mlflow_entity()

        if endpoint_id is None:
            return entity
        # Reuse the endpoint fetched before the write. Looking it up again after the commit could
        # fail and report an error for a version that is already registered, so a retry would
        # create a duplicate version.
        serialized_data = update_model_in_serialized_scorer(
            serialized_data, build_gateway_model(endpoint.name)
        )
        return ScorerVersion(
            experiment_id=entity.experiment_id,
            scorer_id=entity.scorer_id,
            scorer_version=entity.scorer_version,
            scorer_name=entity.scorer_name,
            serialized_scorer=json.dumps(serialized_data),
            creation_time=entity.creation_time,
        )

    @property
    def supports_scorer_list_scope(self) -> bool:
        # Subclasses overriding listing must preserve enforcement or opt out.
        return True

    def list_scorers(
        self, experiment_id, *, scorer_scope: ScorerListScope | None = None
    ) -> list[ScorerVersion]:
        """
        List all scorers for an experiment.

        Args:
            experiment_id: The experiment ID.
            scorer_scope: Private authorization scope; None adds no restriction.

        Returns:
            List of mlflow.entities.scorer.ScorerVersion objects
            (latest version for each scorer name) with gateway endpoint IDs resolved to names.
        """
        # Validate the experiment, then delegate to the more general
        # cross-experiment query. Single-experiment ``order_by`` collapses to
        # ``scorer_name`` because every row shares the same ``experiment_id``.
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)
        kwargs = {} if scorer_scope is None else {"scorer_scope": scorer_scope}
        return self.list_scorers_across_experiments([experiment.experiment_id], **kwargs)

    # SQLite caps bound parameters at 999 by default; pick a chunk size well
    # below that so callers passing large ID lists (e.g. the admin scorer
    # picker passing up to 1000 experiment ids per page, or an authorization
    # scope with hundreds of experiment ids) don't trip
    # ``too many SQL variables``. Shared by every batch query in this class
    # that chunks an ``IN (...)`` clause.
    _ID_CHUNK_SIZE = 500

    # Batch trace queries contain one ``IN (...)`` clause for trace IDs and
    # another for experiment IDs. Keep each list well below SQLite's default
    # bound-parameter cap so their combined bindings remain safe.
    _TRACE_BATCH_QUERY_ID_CHUNK_SIZE = 400

    _SCORER_METADATA_PAGE_SIZE = 500

    def _filter_valid_scorer_experiment_ids(self, experiment_ids) -> list[str]:
        # Grant-derived identities, not caller selectors. Bound length before int/binds.
        maximum = 2**63 - 1 if self.engine.dialect.name == "sqlite" else 2**31 - 1
        return [
            e
            for e in experiment_ids
            if isinstance(e, str)
            and 0 < len(e) <= len(str(maximum))
            and e.isascii()
            and e.isdecimal()
            and 0 <= int(e) <= maximum
        ]

    def _get_scorer_names_by_ids(self, scorer_ids: list[str]) -> dict[str, str]:
        # Auth must still enforce scorer vetoes after experiment soft deletion.
        # A scorer with no versions left has no code to protect; omit only that case.
        names = {}
        with self.ManagedSessionMaker() as session:
            for chunk in chunk_list(list(dict.fromkeys(scorer_ids)), min(self._ID_CHUNK_SIZE, 400)):
                rows = (
                    session
                    .query(SqlScorer.scorer_id, SqlScorer.scorer_name)
                    .join(SqlExperiment, SqlScorer.experiment_id == SqlExperiment.experiment_id)
                    .filter(
                        SqlScorer.scorer_id.in_(chunk),
                        SqlScorer.scorer_versions.any(),
                        *self._experiment_where_clauses(),
                    )
                    .all()
                )
                names.update(rows)
        return names

    def _scorer_identity_page(self, session, selector, after):
        query = (
            session
            .query(SqlScorer.scorer_id, SqlScorer.experiment_id, SqlScorer.scorer_name)
            .join(SqlExperiment, SqlScorer.experiment_id == SqlExperiment.experiment_id)
            .filter(
                selector,
                SqlExperiment.lifecycle_stage == LifecycleStage.ACTIVE,
                *self._experiment_where_clauses(),
            )
        )
        if after is not None:
            query = query.filter(SqlScorer.scorer_id > after)
        # all() drains/closes each bounded page before the next statement, including MySQL.
        return query.order_by(SqlScorer.scorer_id).limit(self._SCORER_METADATA_PAGE_SIZE).all()

    def _selected_scorer_ids(self, session, experiment_ids, scope):
        requested = set(experiment_ids)
        whole = (
            requested
            if scope is None or scope.experiment_ids is None
            else (
                requested
                & {int(e) for e in self._filter_valid_scorer_experiment_ids(scope.experiment_ids)}
            )
        )
        pairs = []
        if scope is not None:
            valid = set(self._filter_valid_scorer_experiment_ids(e for e, _ in scope.scorer_pairs))
            pairs = sorted(
                (int(e), n)
                for e, n in scope.scorer_pairs
                if e in valid and int(e) in requested and int(e) not in whole
            )
        selected = set()
        # Reserve ample room for workspace/lifecycle/continuation/limit/offset binds.
        size = min(self._ID_CHUNK_SIZE, 400)
        selectors = [
            SqlScorer.experiment_id.in_(chunk) for chunk in chunk_list(sorted(whole), size)
        ] + [
            or_(*[and_(SqlScorer.experiment_id == e, SqlScorer.scorer_name == n) for e, n in chunk])
            for chunk in chunk_list(pairs, max(1, size // 2))
        ]
        for selector in selectors:
            after = None
            while page := self._scorer_identity_page(session, selector, after):
                for scorer_id, e, name in page:
                    # SQL name equality is only coarse preselection under some collations.
                    if scope is None or scope.permits(str(e), name):
                        selected.add(scorer_id)
                after = page[-1].scorer_id
        return sorted(selected)

    def list_scorers_across_experiments(
        self, experiment_ids: list[str], *, scorer_scope: ScorerListScope | None = None
    ) -> list[ScorerVersion]:
        """
        Batched ``list_scorers``: returns the latest-version scorer for every
        ``(experiment_id, scorer_name)`` pair across the given experiments in
        bounded metadata pages followed by approved-ID latest payload SQL. Exact
        membership applies all exclusions before any version or payload is loaded.
        Workspace and active lifecycle constrain both stages, including direct calls.
        """
        if not experiment_ids:
            return []
        # ``experiment_id`` is an INTEGER column but REST callers pass string
        # IDs. psycopg2 sent them as untyped literals PostgreSQL would
        # coerce; psycopg v3 binds them as typed VARCHAR and PostgreSQL
        # rejects the comparison ("operator does not exist:
        # integer = character varying"). Coerce with the same error contract
        # as ``_get_experiment``.
        experiment_ids = _parse_experiment_ids(experiment_ids)
        with self.ManagedSessionMaker() as session:
            scorer_ids = self._selected_scorer_ids(session, experiment_ids, scorer_scope)
            if not scorer_ids:
                return []
            # ``scorer_ids`` is also chunked for the same reason; build the
            # latest-version subquery + final query per chunk and concat.
            sql_scorer_versions = []
            for chunk in chunk_list(scorer_ids, min(self._ID_CHUNK_SIZE, 400)):
                latest_versions = (
                    session
                    .query(
                        SqlScorerVersion.scorer_id,
                        func.max(SqlScorerVersion.scorer_version).label("max_version"),
                    )
                    .filter(SqlScorerVersion.scorer_id.in_(chunk))
                    .group_by(SqlScorerVersion.scorer_id)
                    .subquery()
                )
                sql_scorer_versions.extend(
                    session
                    .query(SqlScorerVersion, SqlScorer.experiment_id, SqlScorer.scorer_name)
                    .join(
                        latest_versions,
                        (SqlScorerVersion.scorer_id == latest_versions.c.scorer_id)
                        & (SqlScorerVersion.scorer_version == latest_versions.c.max_version),
                    )
                    .join(SqlScorer, SqlScorerVersion.scorer_id == SqlScorer.scorer_id)
                    .join(SqlExperiment, SqlScorer.experiment_id == SqlExperiment.experiment_id)
                    .filter(
                        SqlExperiment.lifecycle_stage == LifecycleStage.ACTIVE,
                        *self._experiment_where_clauses(),
                    )
                    .order_by(SqlScorer.experiment_id, SqlScorer.scorer_name)
                    .all()
                )
            # Per-chunk order_by isn't globally stable across chunks, so
            # restore deterministic (experiment_id, scorer_name) ordering.
            sql_scorer_versions.sort(key=lambda row: (row.experiment_id, row.scorer_name))
            scorer_versions = [
                ScorerVersion(
                    experiment_id=str(e),
                    scorer_id=sv.scorer_id,
                    scorer_version=sv.scorer_version,
                    scorer_name=name,
                    serialized_scorer=sv.serialized_scorer,
                    creation_time=sv.creation_time,
                )
                for sv, e, name in sql_scorer_versions
            ]

        # Resolve after the session closes; the lookup checks out its own connection.
        return self._batch_resolve_endpoints_in_scorer_versions(scorer_versions)

    def filter_active_experiment_ids(self, experiment_ids: list[str]) -> list[str]:
        if not experiment_ids:
            return []
        parsed_ids = _parse_experiment_ids(experiment_ids)
        with self.ManagedSessionMaker() as session:
            active_ids: list[str] = []
            for chunk_start in range(0, len(parsed_ids), self._ID_CHUNK_SIZE):
                active_ids.extend(
                    str(experiment_id)
                    for experiment_id in self._filter_experiment_ids(
                        session,
                        parsed_ids[chunk_start : chunk_start + self._ID_CHUNK_SIZE],
                        lifecycle_stage=LifecycleStage.ACTIVE,
                    )
                )
            return active_ids

    def get_scorer(self, experiment_id, name, version=None) -> ScorerVersion:
        """
        Get a specific scorer for an experiment.

        Args:
            experiment_id: The experiment ID.
            name: The scorer name.
            version: The scorer version. If None, returns the scorer with
                maximum version.

        Returns:
            A ScorerVersion entity object with gateway endpoint IDs resolved to names.

        Raises:
            MlflowException: If scorer is not found.
        """
        # Validate experiment exists and is active
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)

        with self.ManagedSessionMaker() as session:
            scorer = self._get_sql_scorer_exact(session, int(experiment.experiment_id), name)

            if scorer is None:
                raise MlflowException(
                    f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            try:
                sql_scorer_version = self._get_scorer_version(
                    session=session,
                    scorer_id=scorer.scorer_id,
                    version=version,
                )
            except MlflowException as e:
                if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                    raise
                if version is not None:
                    raise MlflowException(
                        f"Scorer with name '{name}' and version {version} not found for "
                        f"experiment {experiment_id}.",
                        RESOURCE_DOES_NOT_EXIST,
                    ) from e
                raise MlflowException(
                    f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                ) from e

            entity = sql_scorer_version.to_mlflow_entity()

        # Resolve gateway endpoint ID to name before returning
        return self.resolve_endpoint_in_scorer(entity)

    def _get_scorer_version(
        self,
        session: Session,
        scorer_id: str,
        version: int | None = None,
    ) -> SqlScorerVersion:
        scorer = (
            self._get_query(session, SqlScorer).filter(SqlScorer.scorer_id == scorer_id).first()
        )
        if scorer is None:
            raise MlflowException(
                f"Scorer with ID '{scorer_id}' not found.",
                RESOURCE_DOES_NOT_EXIST,
            )

        query = session.query(SqlScorerVersion).filter(SqlScorerVersion.scorer_id == scorer_id)
        if version is not None:
            sql_scorer_version = query.filter(SqlScorerVersion.scorer_version == version).first()
            if sql_scorer_version is None:
                raise MlflowException(
                    f"Scorer with ID '{scorer_id}' and version {version} not found.",
                    RESOURCE_DOES_NOT_EXIST,
                )
        else:
            sql_scorer_version = query.order_by(SqlScorerVersion.scorer_version.desc()).first()
            if sql_scorer_version is None:
                raise MlflowException(
                    f"Scorer with ID '{scorer_id}' not found.",
                    RESOURCE_DOES_NOT_EXIST,
                )
        return sql_scorer_version

    def delete_scorer(self, experiment_id, name, version=None) -> None:
        """
        Delete a scorer for an experiment.

        Args:
            experiment_id: The experiment ID.
            name: The scorer name.
            version: The scorer version to delete. If None, deletes all versions.

        Raises:
            MlflowException: If scorer is not found.
        """
        # get_experiment opens its own session, so run it before the outer session checks out a
        # connection; nesting them deadlocks a bounded connection pool.
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)

        with self.ManagedSessionMaker(read_only=False) as session:
            scorer = self._get_sql_scorer_exact(session, int(experiment.experiment_id), name)

            if scorer is None:
                raise MlflowException(
                    f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            # Build the query for scorer versions
            query = session.query(SqlScorerVersion).filter(
                SqlScorerVersion.scorer_id == scorer.scorer_id
            )

            # If version is specified, filter by version
            if version is not None:
                query = query.filter(SqlScorerVersion.scorer_version == version)

            sql_scorer_versions = query.all()

            if not sql_scorer_versions:
                if version is not None:
                    raise MlflowException(
                        f"Scorer with name '{name}' and version {version} not found for"
                        f" experiment {experiment_id}.",
                        RESOURCE_DOES_NOT_EXIST,
                    )
                else:
                    raise MlflowException(
                        f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                        RESOURCE_DOES_NOT_EXIST,
                    )

            # Delete the scorer versions
            for sql_scorer_version in sql_scorer_versions:
                session.delete(sql_scorer_version)

            # If we're deleting all versions, also delete the scorer record
            # and clean up associated endpoint bindings
            if version is None:
                # Delete endpoint bindings for this scorer (resource_id stores scorer_id)
                session.query(SqlGatewayEndpointBinding).filter(
                    SqlGatewayEndpointBinding.resource_type == GatewayResourceType.SCORER.value,
                    SqlGatewayEndpointBinding.resource_id == scorer.scorer_id,
                ).delete()

                session.delete(scorer)

    def list_scorer_versions(self, experiment_id, name) -> list[ScorerVersion]:
        """
        List all versions of a specific scorer for an experiment.

        Args:
            experiment_id: The experiment ID.
            name: The scorer name.

        Returns:
            List of mlflow.entities.scorer.ScorerVersion objects for all versions of the scorer,
            with gateway endpoint IDs resolved to names.

        Raises:
            MlflowException: If scorer is not found.
        """
        # Validate experiment exists and is active
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)

        with self.ManagedSessionMaker() as session:
            scorer = self._get_sql_scorer_exact(session, int(experiment.experiment_id), name)

            if scorer is None:
                raise MlflowException(
                    f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            # Query for all versions of the scorer
            sql_scorer_versions = (
                session
                .query(SqlScorerVersion)
                .filter(SqlScorerVersion.scorer_id == scorer.scorer_id)
                .order_by(SqlScorerVersion.scorer_version.asc())
                .all()
            )

            if not sql_scorer_versions:
                raise MlflowException(
                    f"Scorer with name '{name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            scorer_versions = [sv.to_mlflow_entity() for sv in sql_scorer_versions]

        # Batch resolve gateway endpoint IDs to names
        return self._batch_resolve_endpoints_in_scorer_versions(scorer_versions)

    def get_online_scoring_configs(self, scorer_ids: list[str]) -> list[OnlineScoringConfig]:
        """
        Get online scoring configurations for multiple scorers by their IDs.

        A single scorer can have multiple configurations (e.g., running in different
        experiments or with different filter strings).

        Args:
            scorer_ids: List of scorer IDs to fetch configurations for.

        Returns:
            A list of OnlineScoringConfig objects for the specified scorers.
            Scorers without configurations are not included.
        """
        if not scorer_ids:
            return []

        with self.ManagedSessionMaker() as session:
            results = (
                self
                ._get_query(session, SqlOnlineScoringConfig)
                .filter(SqlOnlineScoringConfig.scorer_id.in_(scorer_ids))
                .all()
            )

            return [config.to_mlflow_entity() for config in results]

    @staticmethod
    def _find_sql_scorer_by_collation(session, experiment_id: int, name: str) -> SqlScorer | None:
        """Return the experiment's scorer whose name equals ``name`` in SQL.

        MySQL and SQL Server compare strings without case by default (MySQL also without accents,
        and SQL Server without trailing spaces), so the scorer's name can differ from ``name``.
        Use ``_get_sql_scorer_exact`` to act on the scorer that ``name`` names.
        """
        return (
            session
            .query(SqlScorer)
            .filter(
                # ``Experiment.experiment_id`` (the entity field) is a
                # string while the column is INTEGER; psycopg v3 binds
                # strings as typed VARCHAR, which PostgreSQL rejects
                # ("operator does not exist: integer = character
                # varying"), so callers pass int(). Safe: the id of a
                # validated experiment is always a stringified integer.
                SqlScorer.experiment_id == experiment_id,
                SqlScorer.scorer_name == name,
            )
            .first()
        )

    @classmethod
    def _get_sql_scorer_exact(cls, session, experiment_id: int, name: str) -> SqlScorer | None:
        """Return the experiment's scorer named exactly ``name``, or None.

        Permission grants on a scorer are keyed by the name in the request, so a scorer that
        matches ``name`` only under the database's collation is not found here. Otherwise a
        request for ``JUDGE`` would act on ``judge`` without the grants on ``judge``. Do not
        replace this check with a case-insensitive comparison: collations also ignore accents.
        """
        scorer = cls._find_sql_scorer_by_collation(session, experiment_id, name)
        return scorer if scorer is not None and scorer.scorer_name == name else None

    @staticmethod
    def _validate_online_judge(scorer_name: str, serialized_scorer: str) -> None:
        serialized_data = json.loads(serialized_scorer)
        model = extract_model_from_serialized_scorer(serialized_data)
        if not is_gateway_model(model):
            raise MlflowException(
                f"Scorer '{scorer_name}' does not use a gateway model. "
                "Automatic evaluation is only supported for scorers that use "
                "gateway models.",
                INVALID_PARAMETER_VALUE,
            )

        # Check if scorer requires expectations (ground truth data)
        try:
            scorer_obj = Scorer.model_validate_json(serialized_scorer)
        except Exception:
            # Deserialization should not fail for valid registered scorers. If it does,
            # fail open (skip validation) to avoid blocking users in case this is an
            # internal issue.
            scorer_obj = None

        if (
            isinstance(scorer_obj, InstructionsJudge)
            and EXPECTATIONS_FIELD in scorer_obj.get_input_fields()
        ):
            raise MlflowException(
                f"Scorer '{scorer_name}' requires expectations, but scorers with "
                "expectations are not currently supported for automatic evaluation.",
                INVALID_PARAMETER_VALUE,
            )

    @staticmethod
    def _validate_online_custom_scorer(scorer_name: str, serialized_data: dict[str, Any]) -> None:
        if not container_scoring_enabled():
            raise MlflowException(
                f"Scorer '{scorer_name}' is a custom scorer, and online scoring runs custom "
                "scorers only in job containers. To run them, an operator must set the "
                "environment variable 'MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND' to 'docker'.",
                INVALID_PARAMETER_VALUE,
            )
        if custom_scorer_execution_blocked(serialized_data):
            raise MlflowException(
                f"Scorer '{scorer_name}' is a custom scorer, and custom scorers are disabled on "
                "this server. To run them, an operator must set the environment variable "
                "'MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS' to 'true'.",
                INVALID_PARAMETER_VALUE,
            )
        if has_empty_call_source(serialized_data):
            raise MlflowException(
                custom_scorer_without_source_error_message(scorer_name), INVALID_PARAMETER_VALUE
            )
        # Online scoring jobs run custom scorers in job containers one at a time, so a custom
        # scorer in an ensemble cannot run there (the jobs skip it).
        serialized = SerializedScorer.from_dict(serialized_data)
        if not _is_decorator_scorer(serialized):
            raise MlflowException(
                f"Scorer '{scorer_name}' is not a single custom scorer (for example, it is an "
                "ensemble that includes custom scorers). Automatic evaluation supports custom "
                "scorers only on their own.",
                INVALID_PARAMETER_VALUE,
            )
        if EXPECTATIONS_FIELD.name in _signature_param_names(serialized.call_signature):
            raise MlflowException(
                f"Scorer '{scorer_name}' requires expectations, but scorers with "
                "expectations are not currently supported for automatic evaluation.",
                INVALID_PARAMETER_VALUE,
            )

    def upsert_online_scoring_config(
        self,
        experiment_id: str,
        scorer_name: str,
        sample_rate: float,
        filter_string: str | None = None,
    ) -> OnlineScoringConfig:
        """
        Create or update online scoring configuration for a scorer.

        Args:
            experiment_id: The ID of the Experiment containing the scorer.
            scorer_name: The scorer name.
            sample_rate: The sampling rate (0.0 to 1.0).
            filter_string: Optional filter expression for trace selection.

        Returns:
            The created or updated OnlineScoringConfig entity.

        Raises:
            MlflowException: If sample_rate is not a number, if sample_rate is outside
                the range [0.0, 1.0], if filter_string is not a string, if the
                filter_string syntax is invalid, if the scorer is not found, if the scorer's
                options set where its LLM client sends requests (for example ``api_base`` in a
                judge's ``inference_params``), or if the scorer does not use a gateway model.
                These checks apply only when sample_rate is greater than zero, so a scorer can
                always be turned off. When online scoring runs custom scorers
                in job containers, a custom scorer is accepted instead, unless custom scorers
                are disabled on the server, it has no source code, it is not a single custom
                scorer (for example, an ensemble that includes one), or it requires
                expectations.
        """
        if not isinstance(sample_rate, (int, float)):
            raise MlflowException.invalid_parameter_value(
                f"sample_rate must be a number, got {type(sample_rate).__name__}"
            )
        if not 0.0 <= sample_rate <= 1.0:
            raise MlflowException.invalid_parameter_value(
                f"sample_rate must be between 0.0 and 1.0, got {sample_rate}"
            )
        if filter_string:
            if not isinstance(filter_string, str):
                raise MlflowException.invalid_parameter_value(
                    f"filter_string must be a string, got {type(filter_string).__name__}"
                )
            # Validate the filter string syntax before storing
            SearchTraceUtils.parse_search_filter_for_search_traces(filter_string)

        # get_experiment opens its own session, so run it before the outer session checks out a
        # connection; nesting them deadlocks a bounded connection pool.
        experiment = self.get_experiment(experiment_id)
        self._check_experiment_is_active(experiment)

        with self.ManagedSessionMaker(read_only=False) as session:
            scorer = self._get_sql_scorer_exact(session, int(experiment.experiment_id), scorer_name)
            if scorer is None:
                raise MlflowException(
                    f"Scorer with name '{scorer_name}' not found for experiment {experiment_id}.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            # Get the latest scorer version to validate online scoring compatibility
            latest_version = (
                session
                .query(SqlScorerVersion)
                .filter(SqlScorerVersion.scorer_id == scorer.scorer_id)
                .order_by(SqlScorerVersion.scorer_version.desc())
                .first()
            )
            if latest_version is not None and sample_rate > 0:
                serialized_data = json.loads(latest_version.serialized_scorer)
                # The register handler rejects these options, but versions stored before it did
                # can still carry them, and online scoring skips such scorers. Disabling (a zero
                # sample rate) is still allowed so such a scorer can be turned off.
                try:
                    _validate_scorer_destination_options(serialized_data, show_value=False)
                except MlflowException as e:
                    raise MlflowException(
                        f"Scorer '{scorer_name}' cannot be used for automatic evaluation: "
                        f"{e.message} Register a new version of the scorer without these options.",
                        INVALID_PARAMETER_VALUE,
                    ) from None
                # Without job containers, a custom scorer gets the judge checks, so it keeps the
                # "does not use a gateway model" error on servers that do not run custom scorers.
                if (
                    _serialized_scorer_is_custom_code(serialized_data)
                    and container_scoring_enabled()
                ):
                    self._validate_online_custom_scorer(scorer_name, serialized_data)
                else:
                    self._validate_online_judge(scorer_name, latest_version.serialized_scorer)

            # Delete existing online configs for this scorer
            session.query(SqlOnlineScoringConfig).filter(
                SqlOnlineScoringConfig.scorer_id == scorer.scorer_id
            ).delete()

            # Create new online config
            config = SqlOnlineScoringConfig(
                online_scoring_config_id=uuid.uuid4().hex,
                scorer_id=scorer.scorer_id,
                sample_rate=sample_rate,
                experiment_id=_parse_experiment_id(experiment_id),
                filter_string=filter_string,
            )
            session.add(config)
            session.flush()

            return config.to_mlflow_entity()

    def get_active_online_scorers(self) -> list["OnlineScorer"]:
        """
        Get all active online scorers across all experiments.

        Active online scorers are those with a sample_rate greater than zero whose latest version
        online scoring can run. Gateway endpoint IDs in the serialized scorers are resolved to
        endpoint names.

        Returns:
            List of OnlineScorer entities with name, experiment_id, serialized_scorer,
            sample_rate, and filter_string fields populated.
        """
        with self.ManagedSessionMaker() as session:
            # Subquery to get the max version for each scorer
            max_version_subquery = (
                session
                .query(
                    SqlScorerVersion.scorer_id,
                    func.max(SqlScorerVersion.scorer_version).label("max_version"),
                )
                .group_by(SqlScorerVersion.scorer_id)
                .subquery()
            )

            # Get all online configs with sample_rate > 0, joined with their latest version
            results = (
                self
                ._get_query(session, SqlOnlineScoringConfig)
                .filter(SqlOnlineScoringConfig.sample_rate > 0)
                .join(SqlScorer, SqlOnlineScoringConfig.scorer_id == SqlScorer.scorer_id)
                .join(
                    max_version_subquery,
                    SqlScorer.scorer_id == max_version_subquery.c.scorer_id,
                )
                .join(
                    SqlScorerVersion,
                    and_(
                        SqlScorerVersion.scorer_id == max_version_subquery.c.scorer_id,
                        SqlScorerVersion.scorer_version == max_version_subquery.c.max_version,
                    ),
                )
                .with_entities(SqlOnlineScoringConfig, SqlScorer, SqlScorerVersion)
                .all()
            )

            # Filter to only include scorers whose max version uses a gateway model, or that are
            # custom scorers when online scoring runs them in job containers
            gateway_results = []
            for config, scorer, version in results:
                serialized_data = json.loads(version.serialized_scorer)
                model = extract_model_from_serialized_scorer(serialized_data)
                if is_gateway_model(model):
                    gateway_results.append((config, scorer, version))
                elif _serialized_scorer_is_custom_code(serialized_data):
                    # The latest version can be registered, or the server's settings changed,
                    # after the config was enabled, so the checks made then are made again.
                    try:
                        self._validate_online_custom_scorer(scorer.scorer_name, serialized_data)
                    except MlflowException as e:
                        _logger.warning(
                            f"Skipping online scorer '{scorer.scorer_name}' in experiment "
                            f"{config.experiment_id}: {e.message}"
                        )
                    else:
                        gateway_results.append((config, scorer, version))

            online_scorers = [
                OnlineScorer(
                    name=scorer.scorer_name,
                    serialized_scorer=version.serialized_scorer,
                    online_config=config.to_mlflow_entity(),
                    scorer_version=version.scorer_version,
                )
                for config, scorer, version in gateway_results
            ]

        # Resolve gateway endpoint IDs to names after the session closes; each lookup checks
        # out its own connection.
        for online_scorer in online_scorers:
            online_scorer.serialized_scorer = self._resolve_endpoint_in_serialized_scorer(
                online_scorer.serialized_scorer
            )
        return online_scorers

    def _resolve_endpoint_in_serialized_scorer(self, serialized_scorer: str) -> str:
        """
        Resolve gateway endpoint ID to name in a serialized scorer string.

        Args:
            serialized_scorer: Serialized scorer JSON string.

        Returns:
            Serialized scorer JSON string with resolved endpoint name.
        """
        serialized_data = json.loads(serialized_scorer)
        model = extract_model_from_serialized_scorer(serialized_data)

        if is_gateway_model(model):
            endpoint_id = extract_endpoint_ref(model)
            try:
                endpoint = self.get_gateway_endpoint(endpoint_id)
                new_model = build_gateway_model(endpoint.name)
                serialized_data = update_model_in_serialized_scorer(serialized_data, new_model)
            except MlflowException as e:
                if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                    raise
                # Endpoint not found - keep original serialized scorer

        return json.dumps(serialized_data)

    def _apply_order_by_search_logged_models(
        self,
        models: sqlalchemy.orm.Query,
        session: sqlalchemy.orm.Session,
        order_by: list[dict[str, Any]] | None = None,
        experiment_ids: list[int] | None = None,
        datasets: list[dict[str, Any]] | None = None,
    ) -> sqlalchemy.orm.Query:
        order_by_clauses = []
        datasets_filter = _get_logged_model_metric_datasets_filter(datasets)
        has_creation_timestamp = False
        has_model_id = False
        for ob in order_by or []:
            field_name = ob.get("field_name")
            ascending = ob.get("ascending", True)
            if "." not in field_name:
                name = SqlLoggedModel.ALIASES.get(field_name, field_name)
                if name == "creation_timestamp_ms":
                    has_creation_timestamp = True
                if name == "model_id":
                    has_model_id = True
                try:
                    col = getattr(SqlLoggedModel, name)
                except AttributeError:
                    # error_code is INVALID_PARAMETER_VALUE but this is an attribute lookup failure
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid order by field name: {field_name}",
                        error_class="ATTRIBUTE_NOT_FOUND",
                    )
                # Why not use `nulls_last`? Because it's not supported by all dialects (e.g., MySQL)
                order_by_clauses.extend([
                    # Sort nulls last
                    sqlalchemy.case((col.is_(None), 1), else_=0).asc(),
                    col.asc() if ascending else col.desc(),
                ])
                continue

            entity, name = field_name.split(".", 1)
            # TODO: Support filtering by other entities such as params if needed
            if entity != "metrics":
                raise MlflowException.invalid_parameter_value(
                    f"Invalid order by field name: {field_name}. Only metrics are supported."
                )

            dataset_filter = [] if datasets_filter is None else [datasets_filter]
            if dataset_name := ob.get("dataset_name"):
                dataset_filter.append(SqlLoggedModelMetric.dataset_name == dataset_name)
            if dataset_digest := ob.get("dataset_digest"):
                dataset_filter.append(SqlLoggedModelMetric.dataset_digest == dataset_digest)

            subquery = _get_latest_logged_model_metrics_subquery(
                session, name, dataset_filter, experiment_ids=experiment_ids
            )
            models = models.outerjoin(subquery)
            # Why not use `nulls_last`? Because it's not supported by all dialects (e.g., MySQL)
            order_by_clauses.extend([
                # Sort nulls last
                sqlalchemy.case((subquery.c.metric_value.is_(None), 1), else_=0).asc(),
                subquery.c.metric_value.asc() if ascending else subquery.c.metric_value.desc(),
            ])

        if not has_creation_timestamp:
            order_by_clauses.append(SqlLoggedModel.creation_timestamp_ms.desc())
        if not has_model_id:
            order_by_clauses.append(SqlLoggedModel.model_id.asc())

        return models.order_by(*order_by_clauses)

    def _apply_filter_string_datasets_search_logged_models(
        self,
        models: sqlalchemy.orm.Query,
        session: sqlalchemy.orm.Session,
        experiment_ids: list[str],
        filter_string: str | None,
        datasets: list[dict[str, Any]] | None,
    ):
        from mlflow.utils.search_logged_model_utils import EntityType, parse_filter_string

        comparisons = parse_filter_string(filter_string)
        experiment_ids = _parse_experiment_ids(experiment_ids)
        dialect = self._get_dialect()
        attr_filters: list[sqlalchemy.BinaryExpression] = []
        non_attr_filters: list[sqlalchemy.BinaryExpression] = []

        datasets_filter = _get_logged_model_metric_datasets_filter(datasets)

        has_metric_filters = False
        for comp in comparisons:
            comp_func = SearchUtils.get_sql_comparison_func(comp.op, dialect)
            if comp.entity.type == EntityType.ATTRIBUTE:
                value = comp.value
                if comp.entity.key == "status":
                    if comp.op not in ("=", "!=", "IN", "NOT IN"):
                        raise MlflowException.invalid_parameter_value(
                            f"Invalid comparison operator for status: {comp.op}"
                        )
                    values = value if comp.op in ("IN", "NOT IN") else (value,)
                    try:
                        statuses = [LoggedModelStatus(status).to_int() for status in values]
                    except ValueError as e:
                        raise MlflowException.invalid_parameter_value(
                            f"Unknown model status in filter: {value!r}"
                        ) from e
                    value = statuses if comp.op in ("IN", "NOT IN") else statuses[0]
                attr_filters.append(comp_func(getattr(SqlLoggedModel, comp.entity.key), value))
            elif comp.entity.type == EntityType.METRIC:
                has_metric_filters = True
                # Compare against the same latest value that `order_by` uses rather than
                # against every logged step. The subquery has one row per model, so joining
                # it cannot duplicate a model before OFFSET/LIMIT is applied.
                latest_metrics = _get_latest_logged_model_metrics_subquery(
                    session,
                    comp.entity.key,
                    [] if datasets_filter is None else [datasets_filter],
                    experiment_ids=experiment_ids,
                )
                val_filter = comp_func(latest_metrics.c.metric_value, comp.value)
                if comp.op == "!=":
                    # NaN metrics are stored as NULL, and NULL != x is NULL rather than true.
                    # Match them explicitly, as run metrics do.
                    val_filter = sqlalchemy.or_(val_filter, latest_metrics.c.metric_value.is_(None))
                non_attr_filters.append(
                    select(latest_metrics.c.model_id).where(val_filter).subquery()
                )
            elif comp.entity.type == EntityType.PARAM:
                non_attr_filters.append(
                    session
                    .query(SqlLoggedModelParam)
                    .filter(
                        SqlLoggedModelParam.param_key == comp.entity.key,
                        comp_func(SqlLoggedModelParam.param_value, comp.value),
                    )
                    .subquery()
                )
            elif comp.entity.type == EntityType.TAG:
                non_attr_filters.append(
                    session
                    .query(SqlLoggedModelTag)
                    .filter(
                        SqlLoggedModelTag.tag_key == comp.entity.key,
                        comp_func(SqlLoggedModelTag.tag_value, comp.value),
                    )
                    .subquery()
                )

        for f in non_attr_filters:
            models = models.join(f)

        # If there are dataset filters but no metric filters,
        # filter for models that have any metrics on the datasets
        if datasets_filter is not None and not has_metric_filters:
            subquery = (
                session
                .query(SqlLoggedModelMetric.model_id)
                .filter(datasets_filter)
                .distinct()
                .subquery()
            )
            models = models.join(subquery)

        return models.filter(
            SqlLoggedModel.lifecycle_stage != LifecycleStage.DELETED,
            SqlLoggedModel.experiment_id.in_(experiment_ids),
            *attr_filters,
        )

    def search_logged_models(
        self,
        experiment_ids: list[str],
        filter_string: str | None = None,
        datasets: list[DatasetFilter] | None = None,
        max_results: int | None = None,
        order_by: list[dict[str, Any]] | None = None,
        page_token: str | None = None,
    ) -> PagedList[LoggedModel]:
        if datasets and not all(d.get("dataset_name") for d in datasets):
            raise MlflowException(
                "`dataset_name` in the `datasets` clause must be specified.",
                INVALID_PARAMETER_VALUE,
            )
        if page_token:
            token = SearchLoggedModelsPaginationToken.decode(page_token)
            token.validate(experiment_ids, filter_string, order_by)
            offset = token.offset
        else:
            offset = 0

        max_results = max_results or SEARCH_LOGGED_MODEL_MAX_RESULTS_DEFAULT
        with self.ManagedSessionMaker() as session:
            models = self._get_query(session, SqlLoggedModel)
            models = self._apply_filter_string_datasets_search_logged_models(
                models, session, experiment_ids, filter_string, datasets
            )
            models = self._apply_order_by_search_logged_models(
                models,
                session,
                order_by,
                experiment_ids=_parse_experiment_ids(experiment_ids),
                datasets=datasets,
            )
            models = (
                models
                .options(
                    # Eagerly load the relationships read by `to_mlflow_entity` so that a page
                    # of results costs a fixed number of queries instead of three per model.
                    # Use a select in load rather than a joined load to limit memory overhead.
                    selectinload(SqlLoggedModel.tags),
                    selectinload(SqlLoggedModel.params),
                    selectinload(SqlLoggedModel.metrics),
                )
                .offset(offset)
                .limit(max_results + 1)
                .all()
            )

            if len(models) > max_results:
                token = SearchLoggedModelsPaginationToken(
                    offset=offset + max_results,
                    experiment_ids=experiment_ids,
                    filter_string=filter_string,
                    order_by=order_by,
                ).encode()
            else:
                token = None

            return PagedList([lm.to_mlflow_entity() for lm in models[:max_results]], token=token)

    #######################################################################################
    # Below are Tracing APIs. We may refactor them to be in a separate class in the future.
    #######################################################################################
    def _get_trace_artifact_location_tag(self, experiment, trace_id: str) -> SqlTraceTag:
        # Validate new trace ids before embedding them in the artifact location, like
        # FileStore.start_trace does.
        _validate_new_trace_id(trace_id)
        # Trace data is stored as file artifacts regardless of the tracking backend choice.
        # We use subdirectory "/traces" under the experiment's artifact location to isolate
        # them from run artifacts.
        artifact_uri = append_to_uri_path(
            experiment.artifact_location,
            SqlAlchemyStore.TRACE_FOLDER_NAME,
            trace_id,
            SqlAlchemyStore.ARTIFACTS_FOLDER_NAME,
        )
        return SqlTraceTag(request_id=trace_id, key=MLFLOW_ARTIFACT_LOCATION, value=artifact_uri)

    def _run_with_deadlock_retry(self, fn, *args, **kwargs):
        """Run a DB-write operation, retrying on DB deadlocks.

        The managed session (see ``mlflow/store/db/utils.py``) surfaces a psycopg2
        DeadlockDetected / SQLAlchemy OperationalError as an ``MlflowException`` with
        ``error_code == TEMPORARILY_UNAVAILABLE``. We gate on that error code AND the
        ``deadlock`` substring so only deadlocks are retried and other transient errors are
        not masked. Each attempt re-invokes ``fn`` from scratch (opening a fresh managed
        session) rather than retrying on a rolled-back session.
        """
        temporarily_unavailable = ErrorCode.Name(TEMPORARILY_UNAVAILABLE)
        for attempt in range(_DB_WRITE_MAX_DEADLOCK_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except MlflowException as e:
                is_deadlock = (
                    e.error_code == temporarily_unavailable and "deadlock" in str(e).lower()
                )
                if not is_deadlock or attempt >= _DB_WRITE_MAX_DEADLOCK_RETRIES:
                    raise
                # Exponential backoff with jitter, matching `_try_insert_tags`.
                sleep_duration = (2**attempt) - 1
                sleep_duration += random.uniform(0, 1)
                time.sleep(sleep_duration)

    def start_trace(self, trace_info: "TraceInfo") -> TraceInfo:
        """
        Create a trace using the V3 API format with a complete Trace object.

        Args:
            trace_info: The TraceInfo object to create in the backend.

        Returns:
            The created TraceInfo object from the backend.
        """
        # Retry on DB deadlocks so a concurrent log_spans()/start_trace() race does not
        # drop the trace. Each attempt opens a fresh managed session.
        return self._run_with_deadlock_retry(self._start_trace_once, trace_info)

    def _start_trace_once(self, trace_info: "TraceInfo") -> TraceInfo:
        trace_name = validate_trace_name(trace_info.tags.get(TraceTagKey.TRACE_NAME))
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self.get_experiment(trace_info.experiment_id)
            self._check_experiment_is_active(experiment)

            # Use the provided trace_id
            trace_id = trace_info.trace_id

            request_metadata = dict(trace_info.trace_metadata.items())
            analytics_columns = analytics_columns_from_metadata(request_metadata)

            # Create SqlTraceInfo with V3 fields directly
            sql_trace_info = SqlTraceInfo(
                request_id=trace_id,
                experiment_id=trace_info.experiment_id,
                timestamp_ms=trace_info.request_time,
                execution_time_ms=trace_info.execution_duration,
                status=trace_info.state.value,
                client_request_id=trace_info.client_request_id,
                request_preview=_replace_nul(trace_info.request_preview),
                response_preview=_replace_nul(trace_info.response_preview),
                trace_name=trace_name,
                **analytics_columns,
            )

            tags = [
                SqlTraceTag(request_id=trace_id, key=k, value=_stringify_trace_value(v))
                for k, v in trace_info.tags.items()
                if k != TraceTagKey.TRACE_NAME and k not in LINKED_SKILL_TRACE_TAGS
            ] + [self._get_trace_artifact_location_tag(experiment, trace_id)]
            sql_trace_info.tags = tags

            for key in PROMOTED_TRACE_METADATA_KEYS:
                request_metadata.pop(key, None)

            # Signal that start_trace() has finalized top-level trace fields. log_spans() may still
            # fill a missing session and always recomputes token usage and cost from the spans.
            request_metadata[TraceMetadataKey.TRACE_INFO_FINALIZED] = "true"

            # The caller may not always specify a trace_id on each assessment when
            # exporting traces with assessments, so backfill it on the SQL entity.
            sql_assessments = []
            for a in trace_info.assessments:
                sql_assessment = SqlAssessments.from_mlflow_entity(a)
                sql_assessment.trace_id = trace_id
                sql_assessment.experiment_id = int(trace_info.experiment_id)
                sql_assessment.trace_timestamp_ms = trace_info.request_time
                sql_assessments.append(sql_assessment)
            sql_trace_info.assessments = sql_assessments

            new_rollup_partitions = [
                (
                    family,
                    int(trace_info.experiment_id),
                    [trace_info.request_time],
                )
                for family in (RollupFamily.TRACE_METRIC, RollupFamily.ASSESSMENT)
            ]
            enqueue_rollup_rebuild_partitions(session, new_rollup_partitions)
            try:
                # Happy path: attach metadata via cascade for a single flush.
                # Emit rows in sorted key order so concurrent writers acquire the
                # trace_request_metadata PK-index locks in a consistent order across
                # transactions and cannot deadlock.
                sql_trace_info.request_metadata = [
                    SqlTraceMetadata(request_id=trace_id, key=k, value=_stringify_trace_value(v))
                    for k, v in sorted(request_metadata.items())
                ]
                session.add(sql_trace_info)
                session.flush()
            except IntegrityError:
                # Trace already exists (likely created by log_spans() racing with
                # start_trace()). Roll back the failed INSERT, lock and reread the
                # persistent row, then merge child rows additively so we never
                # mutate trace state from a stale snapshot or drop assessments
                # that were already attached to the trace.
                session.rollback()
                session.expunge_all()
                # Rebuild child rows after expunging the failed parent tree so later
                # per-row merges cannot drag its stale trace_info state back in.
                tags = [
                    SqlTraceTag(request_id=trace_id, key=tag.key, value=tag.value) for tag in tags
                ]
                sql_assessments = []
                for a in trace_info.assessments:
                    sql_assessment = SqlAssessments.from_mlflow_entity(a)
                    sql_assessment.trace_id = trace_id
                    sql_assessment.experiment_id = int(trace_info.experiment_id)
                    sql_assessment.trace_timestamp_ms = trace_info.request_time
                    sql_assessments.append(sql_assessment)
                trace_write_workspace = self._get_active_workspace()
                if rollups_enabled():
                    # Snapshot the old source partitions without taking source-row locks, then
                    # lock every old and new rebuild key before the read-modify-write lock below.
                    # A concurrent queue-first writer either commits before this lock acquisition
                    # or leaves its own marker behind, so a snapshot race cannot lose invalidation.
                    db_trace_snapshot = (
                        self
                        ._trace_query(session, workspace=trace_write_workspace)
                        .filter(SqlTraceInfo.request_id == trace_id)
                        .one_or_none()
                    )
                    if db_trace_snapshot is None:
                        raise MlflowException(
                            f"Trace with ID '{trace_id}' no longer exists.",
                            error_code=RESOURCE_DOES_NOT_EXIST,
                        )
                    previous_partition = (
                        int(db_trace_snapshot.experiment_id),
                        db_trace_snapshot.timestamp_ms,
                    )
                    previous_span_partitions = [
                        (int(experiment_id), int(start_time_unix_nano) // 1_000_000)
                        for experiment_id, start_time_unix_nano in session.query(
                            SqlSpan.experiment_id, SqlSpan.start_time_unix_nano
                        ).filter(
                            SqlSpan.trace_id == trace_id,
                            SqlSpan.experiment_id.isnot(None),
                            SqlSpan.start_time_unix_nano.isnot(None),
                        )
                    ]
                    enqueue_rollup_rebuild_partitions(
                        session,
                        [
                            *new_rollup_partitions,
                            *[
                                (family, previous_partition[0], [previous_partition[1]])
                                for family in (
                                    RollupFamily.TRACE_METRIC,
                                    RollupFamily.ASSESSMENT,
                                )
                            ],
                            *[
                                (RollupFamily.SPAN_COST, experiment_id, [timestamp_ms])
                                for experiment_id, timestamp_ms in previous_span_partitions
                            ],
                            *[
                                (
                                    RollupFamily.SPAN_COST,
                                    int(trace_info.experiment_id),
                                    [timestamp_ms],
                                )
                                for _, timestamp_ms in previous_span_partitions
                            ],
                        ],
                    )
                # Lock the reread because this is the read half of a read-modify-write
                # merge on trace_info, not a passive lookup. The db_payload_generation bump below
                # coordinates DB-backed payload generation, but this row lock also prevents
                # us from preserving top-level trace fields from a stale snapshot.
                db_sql_trace_info = (
                    self
                    ._trace_query(
                        session,
                        for_update_or_delete=True,
                        workspace=trace_write_workspace,
                    )
                    .filter(SqlTraceInfo.request_id == trace_id)
                    .one_or_none()
                )
                if db_sql_trace_info is None:
                    raise MlflowException(
                        f"Trace with ID '{trace_id}' no longer exists.",
                        error_code=RESOURCE_DOES_NOT_EXIST,
                    )
                if str(db_sql_trace_info.experiment_id) != str(trace_info.experiment_id):
                    # Only merge a racing write into the same experiment's trace; never move
                    # another experiment's trace into the caller's.
                    raise MlflowException(
                        f"Trace with ID '{trace_id}' already exists in another experiment.",
                        error_code=INVALID_PARAMETER_VALUE,
                    )
                if not self._is_sql_trace_db_backed(db_sql_trace_info):
                    raise MlflowException(
                        f"Cannot update traces that are no longer DB-backed: '{trace_id}'.",
                        error_code=INVALID_STATE,
                    )
                # Assessments are merged by ID alone, so one that belongs to another trace would
                # be moved here and overwritten.
                if assessment_ids := [a.assessment_id for a in sql_assessments]:
                    if foreign := (
                        session
                        .query(SqlAssessments.assessment_id)
                        .filter(
                            SqlAssessments.assessment_id.in_(assessment_ids),
                            SqlAssessments.trace_id != trace_id,
                        )
                        .first()
                    ):
                        raise MlflowException(
                            f"Assessment with ID '{foreign.assessment_id}' belongs to another "
                            "trace.",
                            error_code=INVALID_PARAMETER_VALUE,
                        )
                # Advance the payload generation before staging ORM writes so a concurrent archival
                # finalization cannot be hidden by autoflush re-publishing TRACKING_STORE.
                self._advance_db_payload_generations_for_db_span_writes(session, [trace_id])

                db_sql_trace_info.timestamp_ms = trace_info.request_time
                db_sql_trace_info.execution_time_ms = trace_info.execution_duration
                db_sql_trace_info.status = trace_info.state.value
                db_sql_trace_info.client_request_id = trace_info.client_request_id
                if TraceTagKey.TRACE_NAME in trace_info.tags:
                    db_sql_trace_info.trace_name = trace_name
                for column, value in analytics_columns.items():
                    setattr(db_sql_trace_info, column, value)
                if trace_info.request_preview is not None:
                    db_sql_trace_info.request_preview = _replace_nul(trace_info.request_preview)
                if trace_info.response_preview is not None:
                    db_sql_trace_info.response_preview = _replace_nul(trace_info.response_preview)

                for tag in tags:
                    session.merge(tag)
                for assessment in sql_assessments:
                    session.merge(assessment)

                # Upsert metadata individually so the complete data
                # from start_trace() overwrites any partial values from log_spans().
                # Merge in sorted key order to keep PK-index lock acquisition consistent
                # across transactions and avoid deadlocks.
                for k, v in sorted(request_metadata.items()):
                    session.merge(
                        SqlTraceMetadata(
                            request_id=trace_id, key=k, value=_stringify_trace_value(v)
                        )
                    )
                session.query(SqlSpan).filter(SqlSpan.trace_id == trace_id).update(
                    {SqlSpan.experiment_id: int(trace_info.experiment_id)},
                    synchronize_session=False,
                )
                session.query(SqlAssessments).filter(SqlAssessments.trace_id == trace_id).update(
                    {
                        SqlAssessments.experiment_id: int(trace_info.experiment_id),
                        SqlAssessments.trace_timestamp_ms: trace_info.request_time,
                    },
                    synchronize_session=False,
                )
                session.flush()
                sql_trace_info = self._get_sql_trace_info(
                    session,
                    trace_id,
                    workspace=trace_write_workspace,
                )

            return sql_trace_info.to_mlflow_entity()

    def get_trace_info(self, trace_id: str) -> TraceInfo:
        """
        Fetch the trace info for the given trace id.

        Args:
            trace_id: Unique string identifier of the trace.

        Returns:
            The TraceInfo object.
        """
        with self.ManagedSessionMaker() as session:
            trace_row = (
                self
                ._trace_query(session)
                .with_entities(*_TRACE_INFO_COLUMNS)
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )
            if trace_row is None:
                raise MlflowException(
                    f"Trace with ID '{trace_id}' not found.",
                    RESOURCE_DOES_NOT_EXIST,
                )
            return _build_trace_infos_from_rows(session, [trace_row])[0]

    def _get_sql_trace_info(
        self, session, trace_id, workspace=None, *, for_update=False
    ) -> SqlTraceInfo:
        query = self._trace_query(
            session,
            for_update_or_delete=for_update,
            workspace=workspace,
        )
        # A locking reread is used after queue-key acquisition. Force SQLAlchemy to refresh an
        # object already present in the identity map so routing comparisons never use its earlier
        # optimistic snapshot.
        if for_update:
            query = query.populate_existing()
        sql_trace_info = query.filter(SqlTraceInfo.request_id == trace_id).one_or_none()
        if sql_trace_info is None:
            raise MlflowException(
                f"Trace with ID '{trace_id}' not found.",
                RESOURCE_DOES_NOT_EXIST,
            )
        return sql_trace_info

    def _apply_trace_filter_clauses(
        self,
        statement: _SqlAlchemyStatement,
        attribute_filters: list[ColumnElement],
        non_attribute_filters: list[Subquery],
        span_attribute_filters: list[ColumnElement],
        span_filters: list[Subquery],
        run_id_filter: str | None,
    ) -> _SqlAlchemyStatement:
        """
        Apply trace filter clauses to a SQLAlchemy statement.

        This helper consolidates the logic for applying trace filters that is shared
        between search_traces(), find_completed_sessions(), and correlation queries.

        Args:
            statement: SQLAlchemy statement (Select or Query) to apply filters to
            attribute_filters: List of attribute filter conditions (e.g., WHERE clauses)
            non_attribute_filters: List of subqueries for tag/metadata filters to join
            span_attribute_filters: Filters combined in a correlated SqlSpan EXISTS clause
            span_filters: List of subqueries for non-SqlSpan filters to join
            run_id_filter: Optional run_id to filter by

        Returns:
            Modified statement with all filters applied (same type as input)
        """
        # Apply non-attribute filters (tags and metadata)
        for non_attr_filter in non_attribute_filters:
            statement = statement.join(non_attr_filter)

        # Apply direct span filters in a single correlated EXISTS clause so combined
        # predicates target the same span without duplicating matching trace rows.
        if span_attribute_filters:
            statement = statement.filter(
                exists().where(
                    SqlSpan.trace_id == SqlTraceInfo.request_id,
                    *span_attribute_filters,
                )
            )

        # Apply subquery-backed span filters with explicit join condition
        for span_filter in span_filters:
            statement = statement.join(
                span_filter, SqlTraceInfo.request_id == span_filter.c.request_id
            )

        # Build the filter conditions
        filter_conditions = [*attribute_filters]

        # If run_id filter is present, we need to handle it specially to include linked traces
        if run_id_filter:
            # Create a subquery to check if a trace is linked to the run via entity associations
            linked_trace_exists = exists().where(
                (SqlEntityAssociation.source_id == SqlTraceInfo.request_id)
                & (SqlEntityAssociation.source_type == EntityAssociationType.TRACE)
                & (SqlEntityAssociation.destination_type == EntityAssociationType.RUN)
                & (SqlEntityAssociation.destination_id == run_id_filter)
            )

            # Create a subquery to check if trace has run_id in metadata
            metadata_exists = exists().where(
                (SqlTraceMetadata.request_id == SqlTraceInfo.request_id)
                & (SqlTraceMetadata.key == TraceMetadataKey.SOURCE_RUN)
                & (SqlTraceMetadata.value == run_id_filter)
            )

            # If run_id filter is present, add OR condition for linked traces
            filter_conditions.append(
                or_(
                    linked_trace_exists,  # Trace is linked via entity associations
                    metadata_exists,  # Trace has run_id in metadata
                )
            )

        # Apply all filter conditions
        if filter_conditions:
            statement = statement.filter(*filter_conditions)

        return statement

    def search_traces(
        self,
        experiment_ids: list[str] | None = None,
        filter_string: str | None = None,
        max_results: int = SEARCH_TRACES_DEFAULT_MAX_RESULTS,
        order_by: list[str] | None = None,
        page_token: str | None = None,
        model_id: str | None = None,
        locations: list[str] | None = None,
    ) -> tuple[list[TraceInfo], str | None]:
        """
        Return traces that match the given list of search expressions within the experiments.

        Args:
            experiment_ids: List of experiment ids to scope the search.
            filter_string: A search filter string.
            max_results: Maximum number of traces desired.
            order_by: List of order_by clauses.
            page_token: Token specifying the next page of results. It should be obtained from
                a ``search_traces`` call.
            model_id: If specified, search traces associated with the given model ID.
            locations: A list of locations to search over. To search over experiments, provide
                a list of experiment IDs.

        Returns:
            A tuple of a list of :py:class:`TraceInfo <mlflow.entities.TraceInfo>` objects that
            satisfy the search expressions and a pagination token for the next page of results.
        """
        locations = _resolve_experiment_ids_and_locations(experiment_ids, locations)
        self._validate_max_results_param(max_results)

        with self.ManagedSessionMaker() as session:
            if locations is not None:
                locations = self._filter_experiment_ids(session, locations)
                locations = [int(e) for e in locations]
                location_filter = SqlTraceInfo.experiment_id.in_(locations)
            else:
                location_filter = None

            cases_orderby, parsed_orderby, sorting_joins = _get_orderby_clauses_for_search_traces(
                order_by or [], session
            )
            stmt = self._trace_query(session).with_entities(*_TRACE_INFO_COLUMNS)
            if cases_orderby:
                stmt = stmt.add_columns(*cases_orderby)

            scoped_trace_query = self._trace_query(session)
            if locations is not None:
                scoped_trace_query = scoped_trace_query.filter(location_filter)
            (
                attribute_filters,
                non_attribute_filters,
                span_attribute_filters,
                span_filters,
                run_id_filter,
            ) = _get_filter_clauses_for_search_traces(
                filter_string, session, self._get_dialect(), scoped_trace_query
            )

            stmt = self._apply_trace_filter_clauses(
                stmt,
                attribute_filters,
                non_attribute_filters,
                span_attribute_filters,
                span_filters,
                run_id_filter,
            )

            # using an outer join is necessary here because we want to be able to sort
            # on a column (tag, metric or param) without removing the lines that
            # do not have a value for this column (which is what inner join would do)
            for j in sorting_joins:
                stmt = stmt.outerjoin(j)

            offset = SearchTraceUtils.parse_start_offset_from_page_token(page_token)
            if location_filter is not None:
                stmt = stmt.filter(location_filter)

            # One row past the page, so the token is issued only when something actually follows
            # it. Reading exactly `max_results` cannot tell a full page with more behind it from
            # one that ends on the boundary, and every other paginated search in this store
            # already looks ahead this way.
            stmt = stmt.order_by(*parsed_orderby).offset(offset).limit(max_results + 1)
            stmt = self._apply_search_traces_timeout(session, stmt)

            try:
                trace_rows = stmt.all()
                # Built after trimming: the look-ahead row is only ever counted, and building its
                # trace info would read its tags, assessments and request metadata for nothing.
                trace_infos = _build_trace_infos_from_rows(session, trace_rows[:max_results])
            except sqlalchemy.exc.DBAPIError as e:
                if self._is_search_traces_timeout_error(e):
                    raise MlflowException(
                        "The trace search was cancelled because it ran longer than the "
                        f"{_get_search_traces_timeout_seconds()} second "
                        f"limit set by {MLFLOW_SQLALCHEMYSTORE_SEARCH_TRACES_TIMEOUT_SECONDS}. "
                        "Narrow the search, for example with a shorter time range or a more "
                        "selective filter, or increase the limit.",
                        error_code=DEADLINE_EXCEEDED,
                    ) from e
                raise

            # Compute next search token
            has_more = len(trace_rows) > max_results
            if has_more:
                final_offset = offset + max_results
                next_token = SearchTraceUtils.create_page_token(final_offset)
            else:
                next_token = None

            return trace_infos, next_token

    def _apply_search_traces_timeout(self, session: Session, stmt: Query) -> Query:
        timeout_seconds = _get_search_traces_timeout_seconds()
        if timeout_seconds is None:
            return stmt
        # Both databases treat 0 as "no limit", so never round a positive timeout down to it.
        timeout_ms = max(1, int(timeout_seconds * 1000))
        if self.db_type == POSTGRES:
            # `set_config(..., true)` is `SET LOCAL`: the limit ends with the search transaction
            # instead of staying on the pooled connection. Unlike `SET`, it accepts a bind param.
            session.execute(
                sql.text("SELECT set_config('statement_timeout', :timeout, true)"),
                {"timeout": str(timeout_ms)},
            )
        elif self.db_type == MYSQL:
            stmt = stmt.prefix_with(f"/*+ MAX_EXECUTION_TIME({timeout_ms}) */")
        return stmt

    def _is_search_traces_timeout_error(self, error: sqlalchemy.exc.DBAPIError) -> bool:
        if _get_search_traces_timeout_seconds() is None:
            return False
        orig = error.orig
        if self.db_type == POSTGRES:
            # SQLSTATE 57014 (query_canceled): psycopg2 exposes it as `pgcode`, psycopg as
            # `sqlstate`.
            return "57014" in (getattr(orig, "pgcode", None), getattr(orig, "sqlstate", None))
        if self.db_type == MYSQL:
            # ER_QUERY_TIMEOUT (3024): maximum statement execution time exceeded.
            return bool(getattr(orig, "args", None)) and orig.args[0] == 3024
        return False

    def find_completed_sessions(
        self,
        experiment_id: str,
        min_last_trace_timestamp_ms: int,
        max_last_trace_timestamp_ms: int,
        max_results: int | None = None,
        filter_string: str | None = None,
    ) -> list[CompletedSession]:
        """
        Find completed sessions based on their last trace timestamp.

        A completed session is one whose last trace timestamp falls within the specified
        time window [min_last_trace_timestamp_ms, max_last_trace_timestamp_ms] and has
        no traces after max_last_trace_timestamp_ms (i.e., the session is not ongoing).

        Sessions are ordered by (last_trace_timestamp_ms ASC, session_id ASC) to ensure
        deterministic and stable ordering, especially when timestamp ties occur. This is
        useful when repeatedly calling this method with a ``max_results`` limit.

        Args:
            experiment_id: The experiment to search.
            min_last_trace_timestamp_ms: Lower bound for session's last trace timestamp (inclusive).
                Sessions with last trace before this time are excluded.
            max_last_trace_timestamp_ms: Upper bound for session's last trace timestamp (inclusive).
                Sessions with any traces after this time are excluded.
            max_results: Maximum number of sessions to return. If None, returns all
                matching sessions.
            filter_string: Optional search filter string to apply to the first trace
                in each session. Only sessions whose first trace matches this filter
                will be returned.

        Returns:
            List of CompletedSession objects sorted by (last_trace_timestamp_ms ASC,
            session_id ASC).
        """
        with self.ManagedSessionMaker() as session:
            experiment_id_int = _parse_experiment_id(experiment_id)

            experiment_ids = self._filter_experiment_ids(session, [experiment_id_int])
            if not experiment_ids:
                return []
            experiment_id_int = experiment_ids[0]

            # Example: Given min=200, max=400
            #   Session A (traces at [100, 200, 300]): last=300, no traces >400 → INCLUDED
            #   Session B (traces at [100, 200, 500]): has trace >400 → EXCLUDED (ongoing)
            #   Session C (traces at [50, 100]): no traces >=200 → EXCLUDED (too old)

            # Step 1: Find sessions with at least one trace >= min timestamp (optimization)
            # Example: Sessions A, B pass (have traces >=200); Session C excluded
            candidate_sessions = self._build_candidate_sessions_subquery(
                session=session,
                experiment_id=experiment_id_int,
                min_last_trace_timestamp_ms=min_last_trace_timestamp_ms,
            )

            # Step 2: Optional filter on first trace (e.g., tags.myTag = "value")
            filtered_sessions = self._build_first_trace_filter_subquery(
                session=session,
                experiment_id=experiment_id_int,
                filter_string=filter_string,
                candidate_sessions=candidate_sessions,
            )

            # Step 3: Compute first/last trace timestamps for each session
            # Example: Session A → {first: 100, last: 300}, Session B → {first: 100, last: 500}
            sessions_with_stats = self._build_session_stats_subquery(
                session=session,
                experiment_id=experiment_id_int,
                sessions=filtered_sessions,
            )

            # Step 4: Get completed sessions (last trace <= max timestamp)
            # Example: Session A (last=300 <= 400) → INCLUDED
            #          Session B (last=500 > 400) → EXCLUDED
            query = self._build_completed_sessions_query(
                session=session,
                sessions_with_stats=sessions_with_stats,
                max_last_trace_timestamp_ms=max_last_trace_timestamp_ms,
                max_results=max_results,
            )

            results = query.all()

            return [
                CompletedSession(
                    session_id=row.session_id,
                    first_trace_timestamp_ms=row.first_trace_timestamp_ms,
                    last_trace_timestamp_ms=row.last_trace_timestamp_ms,
                )
                for row in results
            ]

    def _build_candidate_sessions_subquery(
        self,
        session: Session,
        experiment_id: str,
        min_last_trace_timestamp_ms: int,
    ) -> Subquery:
        """
        Build subquery for sessions with at least one trace after the minimum timestamp.

        This optimization avoids aggregating stats for sessions with no recent traces.
        """
        return (
            session
            .query(SqlTraceInfo.session_id.label("session_id"))
            .filter(
                SqlTraceInfo.experiment_id == experiment_id,
                SqlTraceInfo.timestamp_ms >= min_last_trace_timestamp_ms,
                SqlTraceInfo.session_id.isnot(None),
            )
            .distinct()
            .subquery()
        )

    def _build_first_trace_filter_subquery(
        self,
        session: Session,
        experiment_id: str,
        filter_string: str | None,
        candidate_sessions: Subquery,
    ) -> Subquery:
        """
        Build subquery for sessions whose first trace matches the filter.

        Returns candidate_sessions unchanged if no filter_string provided.
        """
        if not filter_string:
            return candidate_sessions

        # Parse the filter string to get filter clauses
        scoped_trace_query = self._trace_query(session).filter(
            SqlTraceInfo.experiment_id == experiment_id
        )
        (
            attribute_filters,
            non_attribute_filters,
            span_attribute_filters,
            span_filters,
            run_id_filter,
        ) = _get_filter_clauses_for_search_traces(
            filter_string, session, self._get_dialect(), scoped_trace_query
        )

        # Subquery: first trace timestamp for each session
        first_traces = (
            self
            ._trace_query(session)
            .with_entities(
                SqlTraceInfo.session_id.label("session_id"),
                func.min(SqlTraceInfo.timestamp_ms).label("first_timestamp"),
            )
            .join(
                candidate_sessions,
                SqlTraceInfo.session_id == candidate_sessions.c.session_id,
            )
            .filter(
                SqlTraceInfo.experiment_id == experiment_id,
            )
            .group_by(SqlTraceInfo.session_id)
            .subquery()
        )

        # Subquery: filter first traces using the parsed filter
        filtered_trace_query = self._trace_query(session).with_entities(
            SqlTraceInfo.session_id.label("session_id")
        )

        filtered_trace_query = self._apply_trace_filter_clauses(
            filtered_trace_query,
            attribute_filters,
            non_attribute_filters,
            span_attribute_filters,
            span_filters,
            run_id_filter,
        )

        # Join with first_traces to match only the first trace in each session
        filtered_trace_query = filtered_trace_query.join(
            first_traces,
            (SqlTraceInfo.session_id == first_traces.c.session_id)
            & (SqlTraceInfo.timestamp_ms == first_traces.c.first_timestamp),
        )

        # Apply session-specific filters
        return (
            filtered_trace_query
            .filter(
                SqlTraceInfo.experiment_id == experiment_id,
            )
            .distinct()
            .subquery()
        )

    def _build_session_stats_subquery(
        self,
        session: Session,
        experiment_id: str,
        sessions: Subquery,
    ) -> Subquery:
        """
        Build subquery aggregating first/last trace timestamps for sessions.
        """
        stats_query = (
            self
            ._trace_query(session)
            .with_entities(
                SqlTraceInfo.session_id.label("session_id"),
                func.min(SqlTraceInfo.timestamp_ms).label("first_trace_timestamp_ms"),
                func.max(SqlTraceInfo.timestamp_ms).label("last_trace_timestamp_ms"),
            )
            .join(
                sessions,
                SqlTraceInfo.session_id == sessions.c.session_id,
            )
        )

        return (
            stats_query
            .filter(SqlTraceInfo.experiment_id == experiment_id)
            .group_by(SqlTraceInfo.session_id)
            .subquery()
        )

    def _build_completed_sessions_query(
        self,
        session: Session,
        sessions_with_stats: Subquery,
        max_last_trace_timestamp_ms: int,
        max_results: int | None,
    ) -> Query:
        """
        Build main query for completed sessions.

        Returns sessions where last trace <= max timestamp, ordered by
        (last_trace_timestamp_ms ASC, session_id ASC) for deterministic pagination.
        """
        query = (
            session
            .query(
                sessions_with_stats.c.session_id,
                sessions_with_stats.c.first_trace_timestamp_ms,
                sessions_with_stats.c.last_trace_timestamp_ms,
            )
            .filter(
                sessions_with_stats.c.last_trace_timestamp_ms <= max_last_trace_timestamp_ms,
            )
            .order_by(
                sessions_with_stats.c.last_trace_timestamp_ms.asc(),
                # Use session_id as tiebreaker for deterministic ordering when multiple
                # sessions have the same timestamp. This ensures checkpoint resume works
                # correctly when max_results is hit in the middle of a timestamp group.
                sessions_with_stats.c.session_id.asc(),
            )
        )

        if max_results is not None:
            query = query.limit(max_results)

        return query

    def _validate_max_results_param(self, max_results: int, allow_null=False):
        if (not allow_null and max_results is None) or (
            max_results is not None and max_results < 1
        ):
            raise MlflowException(
                f"Invalid value {max_results} for parameter 'max_results' supplied. It must be "
                f"a positive integer",
                INVALID_PARAMETER_VALUE,
            )

        if max_results is not None and max_results > SEARCH_MAX_RESULTS_THRESHOLD:
            raise MlflowException(
                f"Invalid value {max_results} for parameter 'max_results' supplied. It must be at "
                f"most {SEARCH_MAX_RESULTS_THRESHOLD}",
                INVALID_PARAMETER_VALUE,
            )

    def query_trace_metrics(
        self,
        experiment_ids: list[str],
        view_type: MetricViewType,
        metric_name: str,
        aggregations: list[MetricAggregation],
        dimensions: list[str] | None = None,
        filters: list[str] | None = None,
        time_interval_seconds: int | None = None,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        max_results: int = MAX_RESULTS_QUERY_TRACE_METRICS,
        page_token: str | None = None,
    ) -> PagedList[list[MetricDataPoint]]:
        validate_query_trace_metrics_params(view_type, metric_name, aggregations, dimensions)
        # A dimension backed by a join (e.g. gateway_caller) would otherwise join the same aliased
        # table once per repeat, which is invalid SQL.
        if dimensions:
            dimensions = list(dict.fromkeys(dimensions))

        if time_interval_seconds and (start_time_ms is None or end_time_ms is None):
            raise MlflowException.invalid_parameter_value(
                "start_time_ms and end_time_ms are required if time_interval_seconds is set"
            )

        with self.ManagedSessionMaker() as session:
            # Rollup routing reads coverage, rebuild state, rollup rows, and raw gaps in separate
            # statements. Establish their shared snapshot before the first database read.
            configure_rollup_read_snapshot(session, self.db_type)
            experiment_ids_int = self._filter_experiment_ids(
                session, _parse_experiment_ids(experiment_ids)
            )

            def raw_query():
                if view_type == MetricViewType.ASSESSMENTS:
                    return session.query(SqlAssessments).filter(
                        SqlAssessments.experiment_id.in_(experiment_ids_int)
                    )
                return self._trace_query(session).filter(
                    SqlTraceInfo.experiment_id.in_(experiment_ids_int)
                )

            def raw_range_points(
                ranges: list[tuple[int | None, int | None]],
                range_aggregations: list[MetricAggregation] | None = None,
            ):
                return query_metrics(
                    view_type=view_type,
                    db_type=self.db_type,
                    query=raw_query(),
                    metric_name=metric_name,
                    aggregations=(
                        range_aggregations if range_aggregations is not None else aggregations
                    ),
                    dimensions=dimensions,
                    filters=filters,
                    time_interval_seconds=time_interval_seconds,
                    max_results=max_results,
                    time_ranges_ms=ranges,
                    accessible_experiment_ids=experiment_ids_int,
                )

            full_raw_range = [(start_time_ms, end_time_ms)]

            # Opt-in fast path: serve whole covered UTC days from precomputed rollups and query only
            # the partial-day edges (and any not-yet-built days) raw. resolve_rollup_read returns
            # None whenever rollups are disabled or the request is not exactly rollup-servable, so
            # the raw path below stays authoritative and results match the rollups-disabled case.
            plan = resolve_rollup_read(
                view_type=view_type,
                metric_name=metric_name,
                aggregations=aggregations,
                dimensions=dimensions,
                filters=filters,
                time_interval_seconds=time_interval_seconds,
                start_time_ms=start_time_ms,
                end_time_ms=end_time_ms,
                experiment_ids=experiment_ids_int,
                db_type=self.db_type,
            )
            sql_grouped_merge = plan is not None and requires_sql_grouped_merge(plan)
            if sql_grouped_merge:
                served = serve_sql_grouped_span_cost_read(session, plan, self.db_type, max_results)
            else:
                served = serve_rollup_read(session, plan) if plan is not None else None

            if served is not None:
                raw_points = []
                if not sql_grouped_merge:
                    range_aggregations = raw_aggregations_for_plan(plan)
                    raw_points = (
                        raw_range_points(served.raw_ranges, range_aggregations)
                        if served.raw_ranges
                        else []
                    )

                if not rollup_read_is_current(session, plan, served.served_day_starts_ms):
                    _logger.debug(
                        "SQL trace rollup routing selected the full raw path for view=%s "
                        "metric=%s: "
                        "a served day was invalidated during the read",
                        view_type.value,
                        metric_name,
                    )
                    data_points = raw_range_points(full_raw_range)
                elif sql_grouped_merge:
                    # This path already combined rollup and raw-gap contributions under the
                    # database's string collation, including global ordering and limiting.
                    data_points = served.data_points
                elif plan.bucketed:
                    # Match the single-query raw path: order by time bucket (then grouping
                    # dimensions) and apply the global max_results after merging rollup and raw
                    # contributions.
                    data_points = order_and_limit_data_points(
                        [*served.data_points, *raw_points], max_results
                    )
                else:
                    data_points = merge_unbucketed_data_points(
                        plan, served.data_points, raw_points, max_results
                    )
            else:
                data_points = raw_range_points(full_raw_range)

            # TODO: Implement pagination with page_token
            return PagedList(data_points, None)

    def set_trace_tag(self, trace_id: str, key: str, value: str):
        """
        Set a tag on the trace with the given trace_id.

        Args:
            trace_id: The ID of the trace.
            key: The string key of the tag.
            value: The string value of the tag.
        """
        key, value = _validate_trace_tag(key, value)
        if key == TraceTagKey.TRACE_NAME:
            value = validate_trace_name(value)
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_trace_accessible(session, trace_id)
            if key == TraceTagKey.TRACE_NAME:
                sql_trace_info = self._get_sql_trace_info(session, trace_id)
                sql_trace_info.trace_name = value
            else:
                session.merge(SqlTraceTag(request_id=trace_id, key=key, value=value))

    def delete_trace_tag(self, trace_id: str, key: str):
        """
        Delete a tag on the trace with the given trace_id.

        Args:
            trace_id: The ID of the trace.
            key: The string key of the tag.
        """
        _validate_writable_trace_tag_key(key)
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_trace_accessible(session, trace_id)
            if key == TraceTagKey.TRACE_NAME:
                sql_trace_info = self._get_sql_trace_info(session, trace_id)
                if sql_trace_info.trace_name is None:
                    raise MlflowException(
                        f"No trace tag with key '{key}' for trace with ID '{trace_id}'",
                        RESOURCE_DOES_NOT_EXIST,
                    )
                sql_trace_info.trace_name = None
                return
            deleted = (
                session
                .query(SqlTraceTag)
                .filter_by(request_id=trace_id, key=key)
                .delete(synchronize_session=False)
            )
            if deleted == 0:
                raise MlflowException(
                    f"No trace tag with key '{key}' for trace with ID '{trace_id}'",
                    RESOURCE_DOES_NOT_EXIST,
                )

    def _delete_traces(
        self,
        experiment_id: str,
        max_timestamp_millis: int | None = None,
        max_traces: int | None = None,
        trace_ids: list[str] | None = None,
    ) -> int:
        """
        Delete traces based on the specified criteria.

        Args:
            experiment_id: ID of the associated experiment.
            max_timestamp_millis: The maximum timestamp in milliseconds since the UNIX epoch for
                deleting traces. Traces older than or equal to this timestamp will be deleted.
            max_traces: The maximum number of traces to delete.
            trace_ids: A set of request IDs to delete.

        Returns:
            The number of traces deleted.
        """
        experiment_id_int = _parse_experiment_id(experiment_id)
        deleted_db_backed_count = 0
        selected_archived_traces: list[_TraceDeleteSelection] = []
        with self.ManagedSessionMaker(read_only=False) as session:
            filters = [SqlTraceInfo.experiment_id == experiment_id_int]
            if max_timestamp_millis is not None:
                filters.append(SqlTraceInfo.timestamp_ms <= max_timestamp_millis)
            if trace_ids:
                filters.append(SqlTraceInfo.request_id.in_(trace_ids))
            if max_traces is not None:
                limited_subquery = (
                    self
                    ._trace_query(session)
                    .with_entities(SqlTraceInfo.request_id)
                    .filter(*filters)
                    .order_by(SqlTraceInfo.timestamp_ms, SqlTraceInfo.request_id)
                    .limit(max_traces)
                    .subquery()
                )
                filters.append(SqlTraceInfo.request_id.in_(select(limited_subquery.c.request_id)))

            use_rollups = rollups_enabled()
            selected_trace_ids = self._select_trace_ids_for_delete(
                session=session,
                filters=filters,
                lock=not use_rollups,
            )
            if not selected_trace_ids:
                return 0

            if use_rollups:
                self._enqueue_rollup_rebuilds_for_trace_delete(
                    session, experiment_id_int, selected_trace_ids
                )
                selected_trace_ids = self._lock_trace_ids_for_delete(session, selected_trace_ids)
                if not selected_trace_ids:
                    return 0

            # Classify selected traces while the trace rows remain locked, then delete the
            # DB-backed subset before any slow object-store cleanup begins.
            selected_archived_traces = self._select_archived_traces_for_delete(
                session=session,
                trace_ids=selected_trace_ids,
            )
            archived_trace_ids = {
                selected_trace.trace_id for selected_trace in selected_archived_traces
            }
            db_backed_trace_ids = [
                trace_id for trace_id in selected_trace_ids if trace_id not in archived_trace_ids
            ]
            if db_backed_trace_ids:
                deleted_db_backed_count = (
                    session
                    .query(SqlTraceInfo)
                    .filter(SqlTraceInfo.request_id.in_(db_backed_trace_ids))
                    .delete(synchronize_session=False)
                )
                self._delete_review_queue_items_for_traces(session, db_backed_trace_ids)

        if not selected_archived_traces:
            return deleted_db_backed_count

        # Archived traces stay for a second phase so payload cleanup can happen outside the
        # transaction. Missing archived files are still treated as successful cleanup so
        # concurrent deleters can converge safely.
        deleted_archived_trace_ids = self._delete_archived_trace_payloads(selected_archived_traces)
        if not deleted_archived_trace_ids:
            return deleted_db_backed_count

        with self.ManagedSessionMaker(read_only=False) as session:
            self._enqueue_rollup_rebuilds_for_trace_delete(
                session, experiment_id_int, deleted_archived_trace_ids
            )
            deleted_archived_count = (
                session
                .query(SqlTraceInfo)
                .filter(SqlTraceInfo.request_id.in_(deleted_archived_trace_ids))
                .delete(synchronize_session=False)
            )
            self._delete_review_queue_items_for_traces(session, deleted_archived_trace_ids)
        return deleted_db_backed_count + deleted_archived_count

    def _delete_review_queue_items_for_traces(self, session: Session, trace_ids: list[str]) -> None:
        """Remove review-queue items pointing at traces that are being deleted.

        ``review_queue_items.item_id`` has no foreign key into ``trace_info`` (an
        item can reference a trace, session, or span), so deleting a trace does
        not cascade to its queue items. Without this cleanup the item lingers in
        its queue and any review submitted for it fails on the assessments
        foreign key (surfacing the raw SQL error to the reviewer).
        """
        # Lazy import: importing `mlflow.genai.review_queues` triggers the `mlflow.genai`
        # package init, which can pull this module back in (see `dbmodels/models.py`).
        from mlflow.genai.review_queues import ReviewItemType

        if not trace_ids:
            return
        (
            session
            .query(SqlReviewQueueItem)
            .filter(
                SqlReviewQueueItem.item_type == ReviewItemType.TRACE.value,
                SqlReviewQueueItem.item_id.in_(trace_ids),
            )
            .delete(synchronize_session=False)
        )

    def _enqueue_rollup_rebuilds_for_trace_delete(
        self, session: Session, experiment_id: int, trace_ids: list[str]
    ) -> None:
        """Invalidate trace, span-cost, and assessment partitions before source-row deletion."""
        if not rollups_enabled():
            return

        timestamps = [
            timestamp_ms
            for (timestamp_ms,) in session.query(SqlTraceInfo.timestamp_ms).filter(
                SqlTraceInfo.request_id.in_(trace_ids)
            )
        ]
        span_days_by_experiment: defaultdict[int, set[int]] = defaultdict(set)
        for span_experiment_id, start_time_unix_nano in session.query(
            SqlSpan.experiment_id, SqlSpan.start_time_unix_nano
        ).filter(
            SqlSpan.trace_id.in_(trace_ids),
            SqlSpan.experiment_id.isnot(None),
            SqlSpan.start_time_unix_nano.isnot(None),
        ):
            span_days_by_experiment[int(span_experiment_id)].add(
                int(start_time_unix_nano) // 1_000_000
            )
        assessment_days_by_experiment: defaultdict[int, set[int]] = defaultdict(set)
        for assessment_experiment_id, trace_timestamp_ms in session.query(
            SqlAssessments.experiment_id, SqlAssessments.trace_timestamp_ms
        ).filter(
            SqlAssessments.trace_id.in_(trace_ids),
            SqlAssessments.experiment_id.isnot(None),
            SqlAssessments.trace_timestamp_ms.isnot(None),
        ):
            assessment_days_by_experiment[int(assessment_experiment_id)].add(
                int(trace_timestamp_ms)
            )
        enqueue_rollup_rebuild_partitions(
            session,
            [
                (RollupFamily.TRACE_METRIC, experiment_id, timestamps),
                *[
                    (RollupFamily.SPAN_COST, span_experiment_id, span_timestamps)
                    for span_experiment_id, span_timestamps in span_days_by_experiment.items()
                ],
                *[
                    (RollupFamily.ASSESSMENT, assessment_experiment_id, assessment_timestamps)
                    for assessment_experiment_id, assessment_timestamps in (
                        assessment_days_by_experiment.items()
                    )
                ],
            ],
        )

    def _select_trace_ids_for_delete(
        self,
        *,
        session: Session,
        filters: list[ColumnElement[bool]],
        lock: bool = False,
    ) -> list[str]:
        rows = (
            self
            ._trace_query(session, for_update_or_delete=lock)
            .with_entities(SqlTraceInfo.request_id)
            .filter(and_(*filters))
            # Keep row locking deterministic so overlapping delete calls acquire trace_info locks
            # in the same order instead of deadlocking on row-locking backends.
            .order_by(SqlTraceInfo.timestamp_ms, SqlTraceInfo.request_id)
            .all()
        )
        return [trace_id for (trace_id,) in rows]

    def _lock_trace_ids_for_delete(self, session: Session, trace_ids: list[str]) -> list[str]:
        rows = (
            self
            ._trace_query(session, for_update_or_delete=True)
            .with_entities(SqlTraceInfo.request_id)
            .filter(SqlTraceInfo.request_id.in_(trace_ids))
            .order_by(SqlTraceInfo.timestamp_ms, SqlTraceInfo.request_id)
            .all()
        )
        return [trace_id for (trace_id,) in rows]

    def _select_archived_traces_for_delete(
        self,
        *,
        session: Session,
        trace_ids: list[str],
    ) -> list[_TraceDeleteSelection]:
        """
        Return archive-backed traces and their payload URIs for a delete pass.

        `_delete_traces()` calls this while the selected `trace_info` rows are still locked so it
        can classify candidates consistently, delete DB-backed rows in the same transaction, and
        leave only archive-backed traces for the slower payload cleanup phase.
        """
        if not trace_ids:
            return []
        spans_location_tag = aliased(SqlTraceTag)
        archive_location_tag = aliased(SqlTraceTag)
        rows = (
            self
            ._trace_query(session)
            .outerjoin(
                spans_location_tag,
                and_(
                    spans_location_tag.request_id == SqlTraceInfo.request_id,
                    spans_location_tag.key == TraceTagKey.SPANS_LOCATION,
                ),
            )
            .outerjoin(
                archive_location_tag,
                and_(
                    archive_location_tag.request_id == SqlTraceInfo.request_id,
                    archive_location_tag.key == TraceTagKey.ARCHIVE_LOCATION,
                ),
            )
            .with_entities(
                SqlTraceInfo.request_id,
                archive_location_tag.value,
            )
            .filter(
                SqlTraceInfo.request_id.in_(trace_ids),
                spans_location_tag.value == SpansLocation.ARCHIVE_REPO.value,
            )
            .all()
        )
        return [
            _TraceDeleteSelection(
                trace_id=trace_id,
                archived_artifact_uri=archived_artifact_uri,
            )
            for trace_id, archived_artifact_uri in rows
        ]

    @staticmethod
    def _is_missing_archived_trace_payload_delete_error(exc: Exception) -> bool:
        if isinstance(exc, FileNotFoundError):
            return True
        if isinstance(exc, MlflowException) and exc.error_code == ErrorCode.Name(
            RESOURCE_DOES_NOT_EXIST
        ):
            return True
        return "No such file or directory" in str(exc) or "No such artifact" in str(exc)

    def _delete_archived_trace_payloads(
        self, selected_traces: list[_TraceDeleteSelection]
    ) -> list[str]:
        def delete_payload(selected_trace: _TraceDeleteSelection) -> str | None:
            if selected_trace.archived_artifact_uri is None:
                return selected_trace.trace_id
            try:
                get_artifact_repository(selected_trace.archived_artifact_uri).delete_artifacts(
                    TRACE_ARCHIVAL_FILENAME
                )
            except Exception as e:
                if not self._is_missing_archived_trace_payload_delete_error(e):
                    _logger.error(
                        "Failed to clean up archived payload for trace %s; "
                        "leaving the trace row intact.",
                        selected_trace.trace_id,
                        exc_info=True,
                    )
                    return None
            return selected_trace.trace_id

        if len(selected_traces) <= 1:
            deleted_trace_ids = [delete_payload(trace) for trace in selected_traces]
        else:
            with ThreadPoolExecutor(
                max_workers=min(MLFLOW_TRACE_DELETE_MAX_WORKERS.get(), len(selected_traces)),
                thread_name_prefix="mlflow-trace-delete",
            ) as executor:
                deleted_trace_ids = list(
                    map_with_context(executor, delete_payload, selected_traces)
                )
        return [trace_id for trace_id in deleted_trace_ids if trace_id is not None]

    def create_assessment(self, assessment: Assessment) -> Assessment:
        """
        Create a new assessment in the database.

        If the assessment has an 'overrides' field set, this will also mark the
        overridden assessment as invalid.

        Args:
            assessment: The Assessment object to create (without assessment_id).

        Returns:
            The created Assessment object with backend-generated metadata.
        """

        use_rollups = rollups_enabled()
        while True:
            with self.ManagedSessionMaker(read_only=False) as session:
                self._validate_trace_accessible(session, assessment.trace_id)
                if use_rollups:
                    # Queue keys must be acquired before the trace row lock. Snapshot the routing
                    # fields optimistically, lock that assessment partition, then lock and refresh
                    # the trace. If a span writer moved the trace between those reads, retry in a
                    # fresh transaction so we never acquire another queue key while holding the
                    # source-row lock.
                    sql_trace_info = self._get_sql_trace_info(session, assessment.trace_id)
                    routing_snapshot = (
                        int(sql_trace_info.experiment_id),
                        sql_trace_info.timestamp_ms,
                    )
                    enqueue_rollup_rebuilds(
                        session,
                        RollupFamily.ASSESSMENT,
                        routing_snapshot[0],
                        [routing_snapshot[1]],
                    )
                    sql_trace_info = self._get_sql_trace_info(
                        session,
                        assessment.trace_id,
                        for_update=True,
                    )
                    current_routing = (
                        int(sql_trace_info.experiment_id),
                        sql_trace_info.timestamp_ms,
                    )
                    if current_routing != routing_snapshot:
                        session.rollback()
                        continue
                else:
                    # Preserve the pre-rollup path: one locking read protects the assessment's
                    # denormalized experiment and timestamp from concurrent span writes.
                    sql_trace_info = self._get_sql_trace_info(
                        session,
                        assessment.trace_id,
                        for_update=True,
                    )

                sql_assessment = SqlAssessments.from_mlflow_entity(assessment)
                sql_assessment.experiment_id = sql_trace_info.experiment_id
                sql_assessment.trace_timestamp_ms = sql_trace_info.timestamp_ms

                if sql_assessment.overrides:
                    update_count = (
                        session
                        .query(SqlAssessments)
                        .filter(
                            SqlAssessments.trace_id == sql_assessment.trace_id,
                            SqlAssessments.assessment_id == sql_assessment.overrides,
                        )
                        .update({"valid": False})
                    )

                    if update_count == 0:
                        raise MlflowException(
                            f"Assessment with ID '{sql_assessment.overrides}' not found "
                            f"for trace '{assessment.trace_id}'",
                            RESOURCE_DOES_NOT_EXIST,
                        )

                session.add(sql_assessment)
                # A missing trace (e.g. deleted while still attached to a review queue) trips the
                # ``trace_id`` -> ``trace_info`` foreign key on flush. Rather than leak the raw SQL
                # error, roll back and check whether the trace is actually gone: report a clean
                # "not found" if so, otherwise a generic error (the IntegrityError could also come
                # from another constraint, e.g. a caller-supplied duplicate ``assessment_id``).
                try:
                    session.flush()
                except IntegrityError as e:
                    session.rollback()
                    trace_exists = (
                        session
                        .query(SqlTraceInfo.request_id)
                        .filter(SqlTraceInfo.request_id == assessment.trace_id)
                        .first()
                    ) is not None
                    if not trace_exists:
                        raise MlflowException(
                            f"Trace with ID '{assessment.trace_id}' not found. "
                            "It may have been deleted.",
                            RESOURCE_DOES_NOT_EXIST,
                        ) from e
                    raise MlflowException(
                        f"Failed to create assessment for trace '{assessment.trace_id}' "
                        "due to a constraint violation.",
                        INTERNAL_ERROR,
                    ) from e
                return sql_assessment.to_mlflow_entity()

    def get_assessment(self, trace_id: str, assessment_id: str) -> Assessment:
        """
        Fetch the assessment for the given trace_id and assessment_id.

        Args:
            trace_id: The ID of the trace containing the assessment.
            assessment_id: The ID of the assessment to retrieve.

        Returns:
            The Assessment object.
        """
        with self.ManagedSessionMaker() as session:
            sql_assessment = self._get_sql_assessment(session, trace_id, assessment_id)
            return sql_assessment.to_mlflow_entity()

    def update_assessment(
        self,
        trace_id: str,
        assessment_id: str,
        name: str | None = None,
        expectation: ExpectationValue | None = None,
        feedback: FeedbackValue | None = None,
        rationale: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Assessment:
        """
        Updates an existing assessment with new values while preserving immutable fields.

        Only source and span_id are immutable.
        The last_update_time_ms will always be updated to the current timestamp.
        Metadata will be merged with the new metadata taking precedence.

        Args:
            trace_id: The unique identifier of the trace containing the assessment.
            assessment_id: The unique identifier of the assessment to update.
            name: The updated name of the assessment. If None, preserves existing name.
            expectation: Updated expectation value for expectation assessments.
            feedback: Updated feedback value for feedback assessments.
            rationale: Updated rationale text. If None, preserves existing rationale.
            metadata: Updated metadata dict. Will be merged with existing metadata.

        Returns:
            Assessment: The updated assessment object with new last_update_time_ms.

        Raises:
            MlflowException: If the assessment doesn't exist, if immutable fields have
                            changed, or if there's an error saving the assessment.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            existing_sql = self._get_sql_assessment(session, trace_id, assessment_id)
            existing = existing_sql.to_mlflow_entity()

            enqueue_rollup_rebuilds(
                session,
                RollupFamily.ASSESSMENT,
                existing_sql.experiment_id,
                [existing_sql.trace_timestamp_ms],
            )

            if expectation is not None and feedback is not None:
                raise MlflowException.invalid_parameter_value(
                    "Cannot specify both `expectation` and `feedback` parameters."
                )

            if expectation is not None and not isinstance(existing, Expectation):
                raise MlflowException.invalid_parameter_value(
                    "Cannot update expectation value on a Feedback assessment."
                )

            if feedback is not None and not isinstance(existing, Feedback):
                raise MlflowException.invalid_parameter_value(
                    "Cannot update feedback value on an Expectation assessment."
                )

            merged_metadata = None
            if existing.metadata or metadata:
                merged_metadata = (existing.metadata or {}).copy()
                if metadata:
                    merged_metadata.update(metadata)

            updated_timestamp = get_current_time_millis()

            if isinstance(existing, Expectation):
                new_value = expectation.value if expectation is not None else existing.value

                updated_assessment = Expectation(
                    name=name if name is not None else existing.name,
                    value=new_value,
                    source=existing.source,
                    trace_id=trace_id,
                    metadata=merged_metadata,
                    span_id=existing.span_id,
                    create_time_ms=existing.create_time_ms,
                    last_update_time_ms=updated_timestamp,
                )
            else:
                if feedback is not None:
                    new_value = feedback.value
                    new_error = feedback.error
                else:
                    new_value = existing.value
                    new_error = existing.error

                updated_assessment = Feedback(
                    name=name if name is not None else existing.name,
                    value=new_value,
                    error=new_error,
                    source=existing.source,
                    trace_id=trace_id,
                    metadata=merged_metadata,
                    span_id=existing.span_id,
                    create_time_ms=existing.create_time_ms,
                    last_update_time_ms=updated_timestamp,
                    rationale=rationale if rationale is not None else existing.rationale,
                )

            updated_assessment.assessment_id = existing.assessment_id
            updated_assessment.valid = existing.valid
            updated_assessment.overrides = existing.overrides

            if hasattr(existing, "run_id"):
                updated_assessment.run_id = existing.run_id

            if updated_assessment.feedback is not None:
                value_json = json.dumps(updated_assessment.feedback.value)
                error_json = (
                    json.dumps(updated_assessment.feedback.error.to_dictionary())
                    if updated_assessment.feedback.error
                    else None
                )
            elif updated_assessment.expectation is not None:
                value_json = json.dumps(updated_assessment.expectation.value)
                error_json = None

            metadata_json = (
                json.dumps(updated_assessment.metadata) if updated_assessment.metadata else None
            )

            aggregate_value, is_numeric_value = assessment_aggregate(new_value)
            session.query(SqlAssessments).filter(
                SqlAssessments.trace_id == trace_id, SqlAssessments.assessment_id == assessment_id
            ).update({
                "name": updated_assessment.name,
                "value": value_json,
                "error": error_json,
                "last_updated_timestamp": updated_timestamp,
                "rationale": updated_assessment.rationale,
                "assessment_metadata": metadata_json,
                "aggregate_value": aggregate_value,
                "is_numeric_value": is_numeric_value,
            })

            return updated_assessment

    def delete_assessment(self, trace_id: str, assessment_id: str) -> None:
        """
        Delete an assessment from a trace.

        If the deleted assessment was overriding another assessment, the overridden
        assessment will be restored to valid=True unless another assessment still
        overrides it.

        Args:
            trace_id: The ID of the trace containing the assessment.
            assessment_id: The ID of the assessment to delete.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_trace_accessible(session, trace_id)

            assessment_to_delete = (
                session
                .query(SqlAssessments)
                .filter_by(trace_id=trace_id, assessment_id=assessment_id)
                .first()
            )

            if assessment_to_delete is None:
                # Assessment doesn't exist - this is idempotent, so just return
                return

            enqueue_rollup_rebuilds(
                session,
                RollupFamily.ASSESSMENT,
                assessment_to_delete.experiment_id,
                [assessment_to_delete.trace_timestamp_ms],
            )

            # If this assessment was overriding another assessment, restore the original
            # unless another assessment still overrides it
            if overridden_id := assessment_to_delete.overrides:
                # Lock the trace row, as create_assessment() does after acquiring the queue key,
                # so that concurrent override creations and deletions on this trace serialize
                # before reading or locking any assessment rows.
                self._get_sql_trace_info(session, trace_id, for_update=True)
                original_query = session.query(SqlAssessments).filter_by(
                    trace_id=trace_id, assessment_id=overridden_id
                )
                # SQLite ignores row locks, so take its write lock with a no-op UPDATE before
                # checking for other overrides.
                original_query.update({"valid": SqlAssessments.valid}, synchronize_session=False)
                other_override_query = session.query(SqlAssessments.assessment_id).filter(
                    SqlAssessments.trace_id == trace_id,
                    SqlAssessments.overrides == overridden_id,
                    SqlAssessments.assessment_id != assessment_id,
                )
                # Under InnoDB's REPEATABLE READ, a plain SELECT reads the snapshot taken before
                # the trace row lock and could miss an override committed while we waited. The
                # other backends already see committed rows once the lock wait ends.
                if self.db_type == MYSQL:
                    other_override_query = other_override_query.with_for_update()
                has_other_override = other_override_query.first() is not None
                if not has_other_override:
                    original_query.update({"valid": True})

            session.delete(assessment_to_delete)
            session.commit()

    def _get_sql_assessment(self, session, trace_id: str, assessment_id: str) -> SqlAssessments:
        """Helper method to get SqlAssessments object."""
        sql_assessment = (
            session
            .query(SqlAssessments)
            .filter(
                SqlAssessments.trace_id == trace_id, SqlAssessments.assessment_id == assessment_id
            )
            .one_or_none()
        )
        if sql_assessment is None:
            trace_exists = (
                session.query(SqlTraceInfo).filter(SqlTraceInfo.request_id == trace_id).first()
                is not None
            )
            if not trace_exists:
                raise MlflowException(
                    f"Trace with request_id '{trace_id}' not found",
                    RESOURCE_DOES_NOT_EXIST,
                )
            else:
                raise MlflowException(
                    f"Assessment with ID '{assessment_id}' not found for trace '{trace_id}'",
                    RESOURCE_DOES_NOT_EXIST,
                )
        return sql_assessment

    def link_traces_to_run(self, trace_ids: list[str], run_id: str) -> None:
        """
        Link multiple traces to a run by creating entity associations.

        Args:
            trace_ids: List of trace IDs to link to the run. Maximum 100 traces allowed.
            run_id: ID of the run to link traces to.

        Raises:
            MlflowException: If more than 100 traces are provided.
        """
        if not trace_ids:
            return

        if len(trace_ids) > MAX_TRACE_LINKS_PER_REQUEST:
            raise MlflowException(
                f"Cannot link more than {MAX_TRACE_LINKS_PER_REQUEST} traces to a run in "
                f"a single request. Provided {len(trace_ids)} traces.",
                error_code=INVALID_PARAMETER_VALUE,
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_run_accessible(session, run_id)

            trace_ids = self._filter_entity_ids(
                session, EntityAssociationType.TRACE, list(trace_ids)
            )

            existing_associations = (
                session
                .query(SqlEntityAssociation)
                .filter(
                    SqlEntityAssociation.source_type == EntityAssociationType.TRACE,
                    SqlEntityAssociation.source_id.in_(trace_ids),
                    SqlEntityAssociation.destination_type == EntityAssociationType.RUN,
                    SqlEntityAssociation.destination_id == run_id,
                )
                .all()
            )
            existing_trace_ids = [association.source_id for association in existing_associations]

            trace_ids_to_add = [
                trace_id for trace_id in trace_ids if trace_id not in existing_trace_ids
            ]

            session.add_all(
                SqlEntityAssociation(
                    association_id=uuid.uuid4().hex,
                    source_type=EntityAssociationType.TRACE,
                    source_id=trace_id,
                    destination_type=EntityAssociationType.RUN,
                    destination_id=run_id,
                )
                for trace_id in trace_ids_to_add
            )

    def link_prompts_to_trace(self, trace_id: str, prompt_versions: list[PromptVersion]) -> None:
        """
        Link multiple prompt versions to a trace by creating entity associations.

        Args:
            trace_id: ID of the trace to link prompt versions to.
            prompt_versions: List of PromptVersion objects to link.
        """
        if not prompt_versions:
            return

        with self.ManagedSessionMaker(read_only=False) as session:
            trace_exists = (
                self
                ._trace_query(session)
                .with_entities(SqlTraceInfo.request_id)
                .filter(SqlTraceInfo.request_id == trace_id)
                .first()
            )
            if trace_exists is None:
                raise MlflowException(
                    f"Trace with ID '{trace_id}' not found.",
                    RESOURCE_DOES_NOT_EXIST,
                )

            # Build list of prompt version IDs (format: "name/version")
            prompt_ids = [f"{pv.name}/{pv.version}" for pv in prompt_versions]

            # Check for existing associations
            existing_associations = (
                session
                .query(SqlEntityAssociation)
                .filter(
                    SqlEntityAssociation.source_type == EntityAssociationType.TRACE,
                    SqlEntityAssociation.source_id == trace_id,
                    SqlEntityAssociation.destination_type == EntityAssociationType.PROMPT_VERSION,
                    SqlEntityAssociation.destination_id.in_(prompt_ids),
                )
                .all()
            )
            existing_prompt_ids = {
                association.destination_id for association in existing_associations
            }

            prompt_ids_to_add = [pid for pid in prompt_ids if pid not in existing_prompt_ids]

            session.add_all(
                SqlEntityAssociation(
                    association_id=uuid.uuid4().hex,
                    source_type=EntityAssociationType.TRACE,
                    source_id=trace_id,
                    destination_type=EntityAssociationType.PROMPT_VERSION,
                    destination_id=prompt_id,
                )
                for prompt_id in prompt_ids_to_add
            )

    def upsert_span_skill_links(self, trace_id: str, links: list[SpanSkillLink]) -> None:
        _validate_span_skill_links(trace_id, links)
        with self.ManagedSessionMaker(read_only=False) as session:
            trace_query = self._trace_query(session, for_update_or_delete=True).filter(
                SqlTraceInfo.request_id == trace_id
            )
            if self.db_type == SQLITE:
                # SQLite ignores FOR UPDATE. Acquire its writer lock before reading links,
                # using the same scoped no-op UPDATE pattern as trace rollup locking.
                trace_query.update(
                    {SqlTraceInfo.request_id: SqlTraceInfo.request_id}, synchronize_session=False
                )
            if trace_query.first() is None:
                raise MlflowException(
                    f"Trace with ID '{trace_id}' not found.", RESOURCE_DOES_NOT_EXIST
                )

            created_at = get_current_time_millis()
            for link in links:
                role = link.role
                values = asdict(link)
                values["role"] = role.value
                identity = {key: value for key, value in values.items() if key != "role"}
                query = session.query(SqlSpanSkillLink).filter_by(trace_id=trace_id, **identity)
                if self.db_type == MYSQL:
                    # Read the last committed value after waiting for the trace lock, even
                    # when the connection uses MySQL's default REPEATABLE READ isolation.
                    query = query.with_for_update()
                existing = query.one_or_none()
                if existing is None:
                    session.add(
                        SqlSpanSkillLink(trace_id=trace_id, created_at=created_at, **values)
                    )
                elif role == SkillLinkRole.ACTIVATION:
                    existing.role = role.value

    def calculate_trace_filter_correlation(
        self,
        experiment_ids: list[str],
        filter_string1: str,
        filter_string2: str,
        base_filter: str | None = None,
    ) -> TraceFilterCorrelationResult:
        """
        Calculate correlation between two trace filter conditions using NPMI.

        Args:
            experiment_ids: List of experiment_ids to search over
            filter_string1: First filter condition in search_traces filter syntax
            filter_string2: Second filter condition in search_traces filter syntax
            base_filter: Optional base filter that both filter1 and filter2 are tested on top of
                        (e.g. 'request_time > ... and request_time < ...' for time windows)

        Returns:
            TraceFilterCorrelationResult which containst the NPMI analytics data.
        """

        with self.ManagedSessionMaker() as session:
            experiment_ids = self._filter_experiment_ids(
                session, _parse_experiment_ids(experiment_ids)
            )
            # Keep IDs as integers when filtering trace_info.experiment_id. psycopg v3
            # rejects VARCHAR parameters compared with this INTEGER column.

            filter1_combined = (
                f"{base_filter} and {filter_string1}" if base_filter else filter_string1
            )
            filter2_combined = (
                f"{base_filter} and {filter_string2}" if base_filter else filter_string2
            )

            filter1_subquery = self._build_trace_filter_subquery(
                session, experiment_ids, filter1_combined
            )
            filter2_subquery = self._build_trace_filter_subquery(
                session, experiment_ids, filter2_combined
            )

            counts = self._get_trace_correlation_counts(
                session, experiment_ids, filter1_subquery, filter2_subquery, base_filter
            )

            npmi_result = trace_correlation.calculate_npmi_from_counts(
                counts.joint_count,
                counts.filter1_count,
                counts.filter2_count,
                counts.total_count,
            )

            return TraceFilterCorrelationResult(
                npmi=npmi_result.npmi,
                npmi_smoothed=npmi_result.npmi_smoothed,
                filter1_count=counts.filter1_count,
                filter2_count=counts.filter2_count,
                joint_count=counts.joint_count,
                total_count=counts.total_count,
            )

    def _build_trace_filter_subquery(self, session, experiment_ids: list[int], filter_string: str):
        """Build a subquery for traces that match a given filter in the specified experiments."""
        stmt = select(SqlTraceInfo.request_id).where(SqlTraceInfo.experiment_id.in_(experiment_ids))

        if filter_string:
            scoped_trace_query = self._trace_query(session).filter(
                SqlTraceInfo.experiment_id.in_(experiment_ids)
            )
            (
                attribute_filters,
                non_attribute_filters,
                span_attribute_filters,
                span_filters,
                run_id_filter,
            ) = _get_filter_clauses_for_search_traces(
                filter_string, session, self._get_dialect(), scoped_trace_query
            )

            stmt = self._apply_trace_filter_clauses(
                stmt,
                attribute_filters,
                non_attribute_filters,
                span_attribute_filters,
                span_filters,
                run_id_filter,
            )

        return stmt

    def _get_trace_correlation_counts(
        self,
        session,
        experiment_ids: list[int],
        filter1_subquery,
        filter2_subquery,
        base_filter: str | None = None,
    ) -> trace_correlation.TraceCorrelationCounts:
        """
        Get trace counts for correlation analysis using a single SQL query.

        This method efficiently calculates all necessary counts for NPMI calculation
        in a single database round-trip using LEFT JOINs instead of EXISTS subqueries
        for MSSQL compatibility.

        When base_filter is provided, the total count refers to traces matching the base filter.
        """
        f1_subq = filter1_subquery.subquery()
        f2_subq = filter2_subquery.subquery()

        filter1_alias = aliased(f1_subq)
        filter2_alias = aliased(f2_subq)

        # If base_filter is provided, use traces matching the base filter as the universe
        # Otherwise, use all traces in the experiments
        if base_filter:
            base_subquery = self._build_trace_filter_subquery(session, experiment_ids, base_filter)
            base_subq = base_subquery.subquery()
            base_table = aliased(base_subq)
            base_request_id = base_table.c.request_id
        else:
            base_table = SqlTraceInfo
            base_request_id = SqlTraceInfo.request_id

        # NB: MSSQL does not support exists queries within subjoins so a slightly
        # less efficient subquery LEFT JOIN is used to support all backends.
        query = (
            session
            .query(
                func.count(base_request_id).label("total"),
                func.count(filter1_alias.c.request_id).label("filter1"),
                func.count(filter2_alias.c.request_id).label("filter2"),
                func.count(
                    case(
                        (
                            (filter1_alias.c.request_id.isnot(None))
                            & (filter2_alias.c.request_id.isnot(None)),
                            base_request_id,
                        ),
                        else_=None,
                    )
                ).label("joint"),
            )
            .select_from(base_table)
            .outerjoin(filter1_alias, base_request_id == filter1_alias.c.request_id)
            .outerjoin(filter2_alias, base_request_id == filter2_alias.c.request_id)
        )

        # Only add experiment filter if we're using SqlTraceInfo directly (no base_filter)
        if not base_filter:
            query = query.filter(SqlTraceInfo.experiment_id.in_(experiment_ids))

        result = query.one()

        # Cast to int (some databases return Decimal)
        # Handle None values from empty result sets
        total_count = int(result.total or 0)
        filter1_count = int(result.filter1 or 0)
        filter2_count = int(result.filter2 or 0)
        joint_count = int(result.joint or 0)

        return trace_correlation.TraceCorrelationCounts(
            total_count=total_count,
            filter1_count=filter1_count,
            filter2_count=filter2_count,
            joint_count=joint_count,
        )

    def log_spans(self, location: str, spans: list[Span], tracking_uri=None) -> list[Span]:
        """
        Log multiple span entities to the tracking store.

        Spans may belong to different traces; they are grouped by trace_id internally
        and processed in a single DB session to minimize round-trips.

        Args:
            location: Experiment ID of an MLflow experiment.
            spans: List of Span entities to log.
            tracking_uri: The tracking URI to use. Default to None.

        Returns:
            List of logged Span entities.
        """
        # Retry on DB deadlocks so a concurrent start_trace()/log_spans() race does not
        # drop metadata. Each attempt opens a fresh managed session.
        logged_spans = self._run_with_deadlock_retry(
            self._log_spans_once, location, spans, tracking_uri=tracking_uri
        )
        # The trace transaction must commit before link writes open their own sessions.
        # Link failures must never roll back successfully ingested traces or spans.
        self._log_span_skill_links(logged_spans)
        return logged_spans

    def _log_span_skill_links(self, spans: list[Span]) -> None:
        links_by_trace: dict[str, list[SpanSkillLink]] = defaultdict(list)
        for span in spans:
            try:
                if links := extract_span_skill_links(span):
                    links_by_trace[span.trace_id].extend(links)
            except Exception:
                _logger.warning(
                    "Failed to extract skill links from span %s of trace %s",
                    span.span_id,
                    span.trace_id,
                    exc_info=_logger.isEnabledFor(logging.DEBUG),
                )

        for trace_id, links in links_by_trace.items():
            try:
                self.upsert_span_skill_links(trace_id, links)
            except Exception:
                _logger.warning(
                    "Failed to persist skill links for trace %s",
                    trace_id,
                    exc_info=_logger.isEnabledFor(logging.DEBUG),
                )

    def _log_spans_once(self, location: str, spans: list[Span], tracking_uri=None) -> list[Span]:
        if not spans:
            return []

        # Group spans by trace_id to handle multi-trace batches in a single session
        spans_by_trace: dict[str, list[Span]] = defaultdict(list)
        for span in spans:
            spans_by_trace[span.trace_id].append(span)

        all_trace_ids = list(spans_by_trace.keys())

        # Pre-compute per-trace aggregates outside the DB session (pure Python, no I/O)
        trace_aggregates: dict[str, _TraceAggregate] = {}
        all_span_rows = []
        for trace_id, trace_spans in spans_by_trace.items():
            min_start_ms = min(s.start_time_ns for s in trace_spans) // 1_000_000
            end_times = [s.end_time_ns for s in trace_spans if s.end_time_ns is not None]
            max_end_ms = (max(end_times) // 1_000_000) if end_times else None
            root_span_status = self._get_trace_status_from_root_span(trace_spans)

            usage_nodes: list[SpanAggregationNode] = []
            cost_nodes: list[SpanAggregationNode] = []
            session_id = None
            user_id = None
            root_span_dict = None
            trace_tags_from_root_attr: dict[str, str] = {}
            for span in trace_spans:
                span_dict = translate_span_when_storing(span)
                span_cost = None
                span_attributes = span_dict.get("attributes", {})
                # Collect a node for every span, including spans without usage or cost, so that
                # the tree-aware aggregation can traverse parent chains through them.
                usage_nodes.append(
                    _span_aggregation_node(
                        span.span_id, span.parent_id, span_attributes, SpanAttributeKey.CHAT_USAGE
                    )
                )
                cost_nodes.append(
                    _span_aggregation_node(
                        span.span_id, span.parent_id, span_attributes, SpanAttributeKey.LLM_COST
                    )
                )
                if span_attributes:
                    # Session ID from OTel semantic conventions:
                    # https://opentelemetry.io/docs/specs/semconv/registry/attributes/session/#session-id
                    if session_id is None and (
                        span_session_id := (
                            span_attributes.get(SpanAttributeKey.SESSION_ID)
                            or span_attributes.get(GenAiSemconvKey.CONVERSATION_ID)
                        )
                    ):
                        session_id = validate_session_id(_try_parse_json_string(span_session_id))
                    # user id used by OTel semantic conventions: https://opentelemetry.io/docs/specs/semconv/registry/attributes/user/#user-id
                    if user_id is None and (span_user_id := span_attributes.get("user.id")):
                        user_id = _try_parse_json_string(span_user_id)
                    # Get cost for span metrics
                    span_cost = span_attributes.get(SpanAttributeKey.LLM_COST)

                # Keep non-ASCII text unescaped so `trace.text` / `span.content` LIKE filters
                # can match it: stored as a \uXXXX escape, it never matches the text users type.
                # MSSQL keeps the escaped form: its `spans.content` column is a non-Unicode
                # VARCHAR, which would replace characters outside its code page with "?".
                content_json = json.dumps(
                    span_dict, cls=TraceJSONEncoder, ensure_ascii=self.db_type == MSSQL
                )
                if span_type := span_attributes.get(SpanAttributeKey.SPAN_TYPE):
                    span_type = _try_parse_json_string(span_type)
                span_type = span_type or span.span_type or SpanType.UNKNOWN

                model_name = bounded_model_dimension(
                    _try_parse_json_string(span_attributes.get(SpanAttributeKey.MODEL))
                )
                model_provider = bounded_model_dimension(
                    _try_parse_json_string(span_attributes.get(SpanAttributeKey.MODEL_PROVIDER))
                )
                span_cost_values = {}
                if span_cost:
                    try:
                        span_cost_values = json.loads(span_cost)
                    except (TypeError, ValueError):
                        _logger.debug("Skipping malformed cost for span %s", span.span_id)

                # experiment_id filled in after we resolve trace infos
                all_span_rows.append({
                    "trace_id": span.trace_id,
                    "experiment_id": None,
                    "span_id": span.span_id,
                    "parent_span_id": span.parent_id,
                    "name": span.name,
                    "type": span_type,
                    "status": span.status.status_code,
                    "start_time_unix_nano": span.start_time_ns,
                    "end_time_unix_nano": span.end_time_ns,
                    "content": content_json,
                    "input_cost": finite_float_or_none(span_cost_values.get("input_cost")),
                    "output_cost": finite_float_or_none(span_cost_values.get("output_cost")),
                    "total_cost": finite_float_or_none(span_cost_values.get("total_cost")),
                    "model_name": model_name,
                    "model_provider": model_provider,
                })

                if span.parent_id is None:
                    root_span_dict = span_dict
                    # Extract user-defined tags emitted by OtelSpanProcessor as
                    # individual "mlflow.traceTag.<key>" attributes on the root span (OTLP path).
                    # from_otel_proto JSON-encodes every attribute value once, so one
                    # _try_parse_json_string call is sufficient to unwrap the plain string value.
                    prefix = SpanAttributeKey.TRACE_TAG_PREFIX
                    for attr_key, attr_value in span_attributes.items():
                        if attr_key.startswith(prefix):
                            tag_key = attr_key[len(prefix) :]
                            tag_value = str(_try_parse_json_string(attr_value))
                            try:
                                tag_key, tag_value = _validate_trace_tag(tag_key, tag_value)
                            except Exception:
                                _logger.debug(
                                    "Skipping invalid trace tag from OTLP attribute %r", attr_key
                                )
                                continue
                            if tag_key == TraceTagKey.TRACE_NAME:
                                tag_value = validate_trace_name(tag_value)
                            trace_tags_from_root_attr[tag_key] = tag_value

            # Tree-aware aggregation matching the client-side aggregator
            # (aggregate_usage_from_spans): rollup autologgers (e.g. pydantic_ai, agno,
            # dspy) set cumulative usage on parent spans, so a flat sum over all spans
            # would double-count parent and children.
            trace_aggregates[trace_id] = _TraceAggregate(
                min_start_ms=min_start_ms,
                max_end_ms=max_end_ms,
                root_span_status=root_span_status,
                trace_status=root_span_status or TraceState.IN_PROGRESS.value,
                aggregated_token_usage=aggregate_usage_from_span_nodes(usage_nodes) or {},
                aggregated_cost=aggregate_cost_from_span_nodes(cost_nodes) or {},
                session_id=session_id,
                user_id=user_id,
                root_span_dict=root_span_dict,
                trace_tags=trace_tags_from_root_attr,
                usage_nodes=usage_nodes,
                cost_nodes=cost_nodes,
            )

        batch_span_keys = {(row["trace_id"], row["span_id"]) for row in all_span_rows}

        def enqueue_span_write_rollup_partitions(session: Session) -> None:
            if not rollups_enabled():
                return
            trace_snapshots = {
                request_id: (int(experiment_id), timestamp_ms)
                for request_id, experiment_id, timestamp_ms in self
                ._trace_query(session)
                .with_entities(
                    SqlTraceInfo.request_id,
                    SqlTraceInfo.experiment_id,
                    SqlTraceInfo.timestamp_ms,
                )
                .filter(SqlTraceInfo.request_id.in_(all_trace_ids))
            }
            finalized_trace_snapshots = {
                request_id
                for (request_id,) in session.query(SqlTraceMetadata.request_id).filter(
                    SqlTraceMetadata.request_id.in_(all_trace_ids),
                    SqlTraceMetadata.key == TraceMetadataKey.TRACE_INFO_FINALIZED,
                )
            }
            partitions = []
            for trace_id in all_trace_ids:
                agg = trace_aggregates[trace_id]
                snapshot = trace_snapshots.get(trace_id)
                experiment_id, old_timestamp_ms = snapshot or (int(location), agg.min_start_ms)
                timestamps = [old_timestamp_ms]
                if snapshot is None or trace_id not in finalized_trace_snapshots:
                    timestamps.append(agg.min_start_ms)
                partitions.extend(
                    (family, experiment_id, timestamps)
                    for family in (RollupFamily.TRACE_METRIC, RollupFamily.ASSESSMENT)
                )

            if batch_span_keys:
                batch_span_ids = {span_id for _, span_id in batch_span_keys}
                previous_span_rows = session.query(
                    SqlSpan.trace_id,
                    SqlSpan.span_id,
                    SqlSpan.experiment_id,
                    SqlSpan.start_time_unix_nano,
                ).filter(
                    SqlSpan.trace_id.in_(all_trace_ids),
                    SqlSpan.span_id.in_(batch_span_ids),
                )
                partitions.extend(
                    (
                        RollupFamily.SPAN_COST,
                        int(row.experiment_id),
                        [int(row.start_time_unix_nano) // 1_000_000],
                    )
                    for row in previous_span_rows
                    if (
                        (row.trace_id, row.span_id) in batch_span_keys
                        and row.experiment_id is not None
                        and row.start_time_unix_nano is not None
                    )
                )
            for row in all_span_rows:
                experiment_id = trace_snapshots.get(row["trace_id"], (int(location), None))[0]
                partitions.append((
                    RollupFamily.SPAN_COST,
                    experiment_id,
                    [int(row["start_time_unix_nano"]) // 1_000_000],
                ))
            enqueue_rollup_rebuild_partitions(session, partitions)

        with self.ManagedSessionMaker(read_only=False) as session:
            # The rebuild queue is the first lock domain for both writers and publishers.
            enqueue_span_write_rollup_partitions(session)
            # --- Phase 1: Lock and batch-fetch all existing trace infos (1 query) ---
            existing_traces = {
                t.request_id: t
                for t in self
                ._trace_query(session, for_update_or_delete=True)
                .filter(SqlTraceInfo.request_id.in_(all_trace_ids))
                .order_by(SqlTraceInfo.request_id)
                .all()
            }

            # --- Phase 2: Create missing traces ---
            # On IntegrityError (concurrent start_trace race), roll back and retry so that
            # previously flushed trace_infos (which session.rollback() would undo) are
            # re-created in the next attempt. Loop until all traces are in existing_traces.
            # Traces created by this call cannot have spans stored by earlier calls, so
            # their batch-local aggregates are authoritative (no recompute needed later).
            created_trace_ids: set[str] = set()
            if any(tid not in existing_traces for tid in all_trace_ids):
                # Reuse the write session instead of waiting for a second pooled connection.
                experiment = self._get_experiment(session, location, ViewType.ALL)
                for _attempt in range(_LOG_SPANS_MAX_TRACE_CREATE_RETRIES):
                    # Insert in request_id order, matching Phase 1's lock order, so concurrent
                    # calls creating the same new traces in a different order cannot deadlock.
                    pending = sorted(tid for tid in all_trace_ids if tid not in existing_traces)
                    if not pending:
                        break
                    conflict = None
                    for trace_id in pending:
                        agg = trace_aggregates[trace_id]
                        sql_trace_info = SqlTraceInfo(
                            request_id=trace_id,
                            experiment_id=location,
                            timestamp_ms=agg.min_start_ms,
                            execution_time_ms=(
                                (agg.max_end_ms - agg.min_start_ms) if agg.max_end_ms else None
                            ),
                            status=agg.trace_status,
                            client_request_id=None,
                        )
                        sql_trace_info.tags = [
                            self._get_trace_artifact_location_tag(experiment, trace_id)
                        ]
                        session.add(sql_trace_info)
                        try:
                            session.flush()
                        except IntegrityError:
                            # A concurrent start_trace() created this trace. Roll back
                            # the entire transaction (undoing any trace_infos we just
                            # flushed) and re-fetch to rebuild existing_traces.
                            session.rollback()
                            enqueue_span_write_rollup_partitions(session)
                            conflict = trace_id
                            break
                        existing_traces[trace_id] = sql_trace_info
                        created_trace_ids.add(trace_id)
                    if conflict is not None:
                        # The rollback undid every trace this attempt created. Traces found by
                        # the re-fetch below were created by another process.
                        created_trace_ids.clear()
                        # Re-fetch whatever now exists in DB (created by start_trace or us)
                        existing_traces = {
                            t.request_id: t
                            for t in self
                            ._trace_query(session, for_update_or_delete=True)
                            .filter(SqlTraceInfo.request_id.in_(all_trace_ids))
                            .order_by(SqlTraceInfo.request_id)
                            .all()
                        }

            # Log a warning for any traces we still couldn't create after retries
            # (e.g., concurrent start_trace hasn't committed yet). Skip their spans
            # rather than crashing with KeyError.
            if missing_trace_ids := {tid for tid in all_trace_ids if tid not in existing_traces}:
                _logger.warning(
                    "Could not create trace_info for %d trace(s) after %d retries; "
                    "spans for these traces will be dropped: %s",
                    len(missing_trace_ids),
                    _LOG_SPANS_MAX_TRACE_CREATE_RETRIES,
                    missing_trace_ids,
                )
                all_span_rows = [r for r in all_span_rows if r["trace_id"] not in missing_trace_ids]

            # Keep downstream per-trace updates aligned with the surviving span rows.
            all_trace_ids = [trace_id for trace_id in all_trace_ids if trace_id in existing_traces]

            # Only add spans to traces in the experiment being logged to; never write into a
            # trace stored in another experiment.
            if foreign_trace_ids := sorted(
                trace_id
                for trace_id in all_trace_ids
                if str(existing_traces[trace_id].experiment_id) != str(location)
            ):
                raise MlflowException(
                    f"Trace with ID '{foreign_trace_ids[0]}' already exists in another experiment.",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            # Serialize concurrent log_spans() calls for the same trace, so that Phase 5's
            # recompute of the trace-level token usage/cost sees every span committed for the
            # trace (see _trace_row_lock_query). Traces created by this call are not visible to
            # other transactions yet and cannot have spans stored by an earlier call, so only
            # pre-existing rows need the lock. Taken before any span rows are written to keep the
            # trace-row -> span-row lock order consistent with the archival paths.
            if preexisting_trace_ids := [
                trace_id for trace_id in all_trace_ids if trace_id not in created_trace_ids
            ]:
                self._trace_row_lock_query(session, preexisting_trace_ids).all()

            # Fill in experiment_id on span rows now that we have trace infos
            for row in all_span_rows:
                row["experiment_id"] = existing_traces[row["trace_id"]].experiment_id

            # --- Phase 3: Bulk upsert all spans ---
            _bulk_upsert(session, SqlSpan, all_span_rows)

            # --- Phase 4: Fetch trace finalization markers ---
            trace_ids_with_token_usage = {
                tid for tid in all_trace_ids if trace_aggregates[tid].aggregated_token_usage
            }
            trace_ids_with_cost = {
                tid for tid in all_trace_ids if trace_aggregates[tid].aggregated_cost
            }
            trace_ids_with_session = {
                tid for tid in all_trace_ids if trace_aggregates[tid].session_id
            }

            # Traces where start_trace() has already written the authoritative timestamp and
            # duration, which log_spans() must not overwrite.
            finalized_trace_ids: set[str] = set()
            if trace_ids_with_token_usage or trace_ids_with_cost or trace_ids_with_session:
                all_finalized_ids = sorted(
                    trace_ids_with_token_usage | trace_ids_with_cost | trace_ids_with_session
                )
                rows = (
                    session
                    .query(SqlTraceMetadata)
                    .filter(
                        SqlTraceMetadata.request_id.in_(all_finalized_ids),
                        SqlTraceMetadata.key == TraceMetadataKey.TRACE_INFO_FINALIZED,
                    )
                    .all()
                )
                finalized_trace_ids.update(row.request_id for row in rows)

            # For traces that existed before this call, the batch-local aggregate is not
            # authoritative: a rollup parent and its children may arrive in separate
            # batches (e.g. BatchSpanProcessor exports of a distributed trace), and
            # accumulating per-batch sums onto the stored value would double-count.
            # Fetch the trace's already-stored spans so Phase 5 can recompute the
            # tree-aware aggregate over the full span tree (stored + batch).
            #
            # Derived from preexisting_trace_ids so the recompute only reads spans for traces
            # locked above. That keeps the read from observing another log_spans() call's
            # uncommitted spans, and keeps recompute_trace_ids a subset of the locked rows by
            # construction rather than by coincidence.
            preexisting_trace_id_set = set(preexisting_trace_ids)
            recompute_token_usage_ids = trace_ids_with_token_usage & preexisting_trace_id_set
            recompute_cost_ids = trace_ids_with_cost & preexisting_trace_id_set
            # A batch span without usage/cost can still change the tree-aware aggregate when it
            # is the parent of an already-stored span: it reconnects a stored subtree to its
            # stored rollup ancestor, so a total that counted both must be recomputed.
            if connect_candidate_ids := sorted(
                preexisting_trace_id_set - (recompute_token_usage_ids & recompute_cost_ids)
            ):
                batch_span_ids = sorted({span_id for _, span_id in batch_span_keys})
                connected_trace_ids = {
                    row_trace_id
                    for trace_id_batch in chunk_list(
                        connect_candidate_ids, _TRACE_CHILD_QUERY_BATCH_SIZE
                    )
                    for span_id_batch in chunk_list(batch_span_ids, _TRACE_CHILD_QUERY_BATCH_SIZE)
                    for row_trace_id, row_span_id, row_parent_span_id in (
                        self._stored_child_span_rows_query(session, trace_id_batch, span_id_batch)
                    )
                    if (row_trace_id, row_parent_span_id) in batch_span_keys
                    and (row_trace_id, row_span_id) not in batch_span_keys
                }
                recompute_token_usage_ids |= connected_trace_ids
                recompute_cost_ids |= connected_trace_ids
            recompute_trace_ids = recompute_token_usage_ids | recompute_cost_ids
            stored_usage_nodes: defaultdict[str, list[SpanAggregationNode]] = defaultdict(list)
            stored_cost_nodes: defaultdict[str, list[SpanAggregationNode]] = defaultdict(list)
            if recompute_trace_ids:
                # Stream the rows: each one carries the full span content, so fetching them all at
                # once holds the entire stored trace in memory on every call. On MySQL this makes
                # the locking read unbuffered. It still locks each row as it is read, but the
                # connection cannot run another statement until the result is drained, so the
                # loop below must not query.
                stored_span_rows = self._stored_span_rows_query(
                    session, sorted(recompute_trace_ids)
                ).yield_per(16)
                for row_trace_id, row_span_id, row_parent_span_id, row_content in stored_span_rows:
                    # Phase 3 already upserted this batch's spans, so a span re-sent in this batch
                    # is read back here as well. Skip it, otherwise it would be counted twice: once
                    # from its stored row and once from the batch node in trace_aggregates.
                    if (row_trace_id, row_span_id) in batch_span_keys:
                        continue
                    try:
                        row_attributes = json.loads(row_content).get("attributes") or {}
                    except (json.JSONDecodeError, AttributeError):
                        _logger.debug("Skipping malformed span content for span %s", row_span_id)
                        continue
                    if row_trace_id in recompute_token_usage_ids:
                        stored_usage_nodes[row_trace_id].append(
                            _span_aggregation_node(
                                row_span_id,
                                row_parent_span_id,
                                row_attributes,
                                SpanAttributeKey.CHAT_USAGE,
                            )
                        )
                    if row_trace_id in recompute_cost_ids:
                        stored_cost_nodes[row_trace_id].append(
                            _span_aggregation_node(
                                row_span_id,
                                row_parent_span_id,
                                row_attributes,
                                SpanAttributeKey.LLM_COST,
                            )
                        )

            # --- Phase 5: Per-trace updates (UPDATE + merges) ---
            # Iterate trace_ids in sorted order, and within each trace emit
            # trace_request_metadata merges in sorted key order, so concurrent
            # start_trace()/log_spans() transactions acquire PK-index locks consistently and
            # cannot deadlock.
            for trace_id in sorted(all_trace_ids):
                agg = trace_aggregates[trace_id]
                sql_trace_info = existing_traces[trace_id]
                min_start_ms = agg.min_start_ms
                max_end_ms = agg.max_end_ms
                root_span_status = agg.root_span_status
                metadata_writes: dict[str, str] = {}

                # Atomic update of trace time range using SQLAlchemy's case expressions.
                # This is necessary to handle concurrent span additions from multiple
                # processes/threads without race conditions. The database performs the
                # min/max comparisons atomically, ensuring the trace always reflects the
                # earliest start and latest end times across all spans.
                # Skip if start_trace() has already written the authoritative timestamp
                # and duration (indicated by TRACE_INFO_FINALIZED flag).
                update_dict = {}
                trace_timestamp_may_change = False
                if trace_id not in finalized_trace_ids:
                    timestamp_update_expr = case(
                        (SqlTraceInfo.timestamp_ms > min_start_ms, min_start_ms),
                        else_=SqlTraceInfo.timestamp_ms,
                    )
                    update_dict[SqlTraceInfo.timestamp_ms] = timestamp_update_expr
                    trace_timestamp_may_change = sql_trace_info.timestamp_ms > min_start_ms
                if max_end_ms is not None and trace_id not in finalized_trace_ids:
                    update_dict[SqlTraceInfo.execution_time_ms] = (
                        case(
                            (
                                (SqlTraceInfo.timestamp_ms + SqlTraceInfo.execution_time_ms)
                                > max_end_ms,
                                SqlTraceInfo.timestamp_ms + SqlTraceInfo.execution_time_ms,
                            ),
                            else_=max_end_ms,
                        )
                        - timestamp_update_expr
                    )

                # If trace status is IN_PROGRESS or unspecified, check for root span to update it
                if sql_trace_info.status in (
                    TraceState.IN_PROGRESS.value,
                    TraceState.STATE_UNSPECIFIED.value,
                ):
                    if root_span_status:
                        update_dict[SqlTraceInfo.status] = root_span_status

                if root_span_dict := agg.root_span_dict:
                    update_dict.update(
                        self._update_trace_info_attributes(sql_trace_info, root_span_dict)
                    )
                if TraceTagKey.TRACE_NAME in agg.trace_tags:
                    update_dict[SqlTraceInfo.trace_name] = agg.trace_tags[TraceTagKey.TRACE_NAME]

                # Always recompute token usage and cost from the spans, even when start_trace()
                # has already finalized the trace: with async trace logging, spans can be stored
                # after start_trace(), and the trace-level values must still include them.
                trace_token_usage = None
                if trace_id in created_trace_ids:
                    trace_token_usage = agg.aggregated_token_usage
                elif trace_id in recompute_token_usage_ids:
                    # Recompute over the full span tree (stored + batch) instead
                    # of accumulating onto the stored value, so rollup parents
                    # arriving in a different batch than their children are
                    # de-duplicated. Spans logged by earlier calls are included
                    # via stored_usage_nodes, so overwriting is lossless.
                    trace_token_usage = aggregate_usage_from_span_nodes(
                        agg.usage_nodes + stored_usage_nodes[trace_id]
                    )
                if trace_token_usage:
                    for key, column in TOKEN_COLUMN_BY_KEY.items():
                        value = token_count_or_none(trace_token_usage.get(key))
                        # Clear optional (cache) keys absent from the recomputed aggregate, so a
                        # counter written before a rollup parent covered its span doesn't linger.
                        if value is not None or key not in trace_token_usage:
                            update_dict[getattr(SqlTraceInfo, column)] = value

                recorded_cost = None
                if trace_id in created_trace_ids:
                    recorded_cost = agg.aggregated_cost
                elif trace_id in recompute_cost_ids:
                    recorded_cost = aggregate_cost_from_span_nodes(
                        agg.cost_nodes + stored_cost_nodes[trace_id]
                    )
                if recorded_cost:
                    for key, column in COST_COLUMN_BY_KEY.items():
                        value = finite_float_or_none(recorded_cost.get(key))
                        if value is not None:
                            update_dict[getattr(SqlTraceInfo, column)] = value

                if agg.session_id and sql_trace_info.session_id is None:
                    update_dict[SqlTraceInfo.session_id] = agg.session_id

                # User ID metadata
                if agg.user_id:
                    existing_user_id = (
                        session
                        .query(SqlTraceMetadata)
                        .filter(
                            SqlTraceMetadata.request_id == trace_id,
                            SqlTraceMetadata.key == TraceMetadataKey.TRACE_USER,
                        )
                        .one_or_none()
                    )
                    if not existing_user_id:
                        metadata_writes[TraceMetadataKey.TRACE_USER] = agg.user_id

                # Emit custom metadata merges in sorted key order so PK-index lock
                # acquisition is deterministic across transactions (#24332).
                for key, value in sorted(metadata_writes.items()):
                    session.merge(SqlTraceMetadata(request_id=trace_id, key=key, value=value))

                if update_dict:
                    # `trace_id` was selected through workspace-scoped reads earlier in this
                    # call, so we can update by PK here without paying for another workspace
                    # filter on the hot path.
                    (
                        session
                        .query(SqlTraceInfo)
                        .filter(SqlTraceInfo.request_id == trace_id)
                        .update(
                            update_dict,
                            # Skip session synchronization for performance — we don't
                            # use the ORM object afterward.
                            synchronize_session=False,
                        )
                    )
                if trace_timestamp_may_change:
                    (
                        session
                        .query(SqlAssessments)
                        .filter(SqlAssessments.trace_id == trace_id)
                        .update(
                            {SqlAssessments.trace_timestamp_ms: min_start_ms},
                            synchronize_session=False,
                        )
                    )
            # Keep the authoritative archived/non-DB-backed check after the writes so the
            # generation bump closes the TOCTOU window; if it fails, the surrounding transaction
            # rolls back the earlier span and trace updates.
            self._advance_db_payload_generations_for_db_span_writes(session, all_trace_ids)

            # Re-publish TRACKING_STORE only after the conditional db_payload_generation bump
            # succeeds so
            # span writes, including span-only changes that did not update trace_info, commit
            # atomically with the new DB-backed payload generation.
            for trace_id in all_trace_ids:
                agg = trace_aggregates[trace_id]
                session.merge(
                    SqlTraceTag(
                        request_id=trace_id,
                        key=TraceTagKey.SPANS_LOCATION,
                        value=SpansLocation.TRACKING_STORE.value,
                    )
                )

                # Persist OTel resource attributes (e.g., service.name) as trace tags so
                # they are visible in the UI and available for filtering. Resource is attached
                # to every span produced from the same OTLP ResourceSpans block; use any span
                # in this trace so multi-trace batches are handled correctly.
                # These are written first so that user-defined trace tags (below) take
                # precedence over resource attributes on key collision.
                resource = next(
                    (
                        r
                        for span in spans_by_trace[trace_id]
                        if (r := getattr(span._span, "resource", None)) is not None and r.attributes
                    ),
                    None,
                )
                if resource is not None:
                    for key, value in resource.attributes.items():
                        # Skip OTel SDK internal metadata and the reserved mlflow.*
                        # namespace so a client cannot clobber bookkeeping tags
                        # (e.g. SPANS_LOCATION) via resource attributes.
                        if key.startswith(("telemetry.sdk.", "mlflow.")):
                            continue
                        str_value = value if isinstance(value, str) else json.dumps(value)
                        try:
                            key, str_value = _validate_trace_tag(key, str_value)
                        except Exception:
                            _logger.debug("Skipping invalid resource attribute %r", key)
                            continue
                        session.merge(
                            SqlTraceTag(
                                request_id=trace_id,
                                key=key,
                                value=str_value,
                            )
                        )

                # Restore user-defined tags carried via mlflow.traceTag.* attributes on the root
                # span (set by OtelSpanProcessor when the trace was exported over OTLP).
                # Written after resource attributes so user tags take precedence on collision.
                for tag_key, tag_value in agg.trace_tags.items():
                    if tag_key != TraceTagKey.TRACE_NAME:
                        session.merge(
                            SqlTraceTag(request_id=trace_id, key=tag_key, value=tag_value)
                        )

        return spans

    def _update_trace_info_attributes(
        self, sql_trace_info: SqlTraceInfo, span_dict: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Update trace info attributes based on span dictionary.

        Args:
            sql_trace_info: SqlTraceInfo object
            span_dict: Dictionary of span

        Returns:
            Dictionary of update attributes
        """
        update_dict = {}
        try:
            if sql_trace_info.request_preview is None and (
                trace_inputs := span_dict.get("attributes", {}).get(SpanAttributeKey.INPUTS)
            ):
                update_dict[SqlTraceInfo.request_preview] = _get_truncated_preview(
                    trace_inputs,
                    role="user",
                )

            if sql_trace_info.response_preview is None and (
                trace_outputs := span_dict.get("attributes", {}).get(SpanAttributeKey.OUTPUTS)
            ):
                update_dict[SqlTraceInfo.response_preview] = _get_truncated_preview(
                    trace_outputs,
                    role="assistant",
                )
        except Exception:
            _logger.debug(f"Failed to update trace info attributes: {span_dict}", exc_info=True)

        return update_dict

    def _get_trace_status_from_root_span(self, spans: list[Span]) -> str | None:
        """
        Infer trace status from root span if present.

        Returns the mapped trace status string or None if no root span found.
        """
        for span in spans:
            if span.parent_id is None:  # Found root span (no parent)
                # Map span status to trace status
                span_status = span.status.status_code
                if span_status == SpanStatusCode.ERROR:
                    return TraceState.ERROR.value
                else:
                    # Beyond ERROR, the only other valid span statuses are OK and UNSET.
                    # For both OK and UNSET span statuses, return OK trace status.
                    # UNSET is unexpected in production but we handle it gracefully.
                    return TraceState.OK.value
        return None

    def get_trace(self, trace_id: str, *, allow_partial: bool = False) -> Trace:
        if not allow_partial:
            for retry_count in range(3):
                # only retry if the spans are not fully exported
                if trace := self._get_trace(trace_id, allow_partial):
                    return trace
                elif retry_count < 2:
                    time.sleep(2**retry_count)
            raise MlflowException(
                message=f"Trace with ID {trace_id} is not fully exported yet, "
                "please try again later.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return self._get_trace(trace_id, allow_partial)

    def _get_trace(self, trace_id: str, allow_partial: bool) -> Trace | None:
        """
        Get the trace with spans for given trace id. This function should
        only return None when the spans are not fully exported. If the trace
        info doesn't exist, it should raise an exception.
        """
        with self.ManagedSessionMaker() as session:
            trace_row = (
                self
                ._trace_query(session)
                .with_entities(*_TRACE_INFO_COLUMNS)
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )

            if trace_row is None:
                raise MlflowException(
                    message=f"Trace with ID {trace_id} is not found.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            trace_info = _build_trace_infos_from_rows(session, [trace_row])[0]
            span_snapshots = []
            traces_with_cleared_payloads: set[str] = set()
            if (
                trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
                == SpansLocation.TRACKING_STORE.value
            ):
                tracking_store_span_snapshots, traces_with_cleared_payloads = (
                    self._load_tracking_store_span_snapshots(session, [trace_id])
                )
                span_snapshots = tracking_store_span_snapshots.get(trace_id, [])
            trace_snapshot = _TraceReadSnapshot(
                trace_info=trace_info,
                spans=span_snapshots,
            )

        # If archival finalized after we read trace_info but before we loaded spans, reread
        # metadata so archived traces dispatch to archive storage instead of empty DB payloads.
        trace_snapshot = self._refresh_transitioning_trace_snapshot(
            trace_snapshot,
            traces_with_cleared_payloads=traces_with_cleared_payloads,
        )

        spans = self._get_spans_with_trace_info(
            trace_snapshot.trace_info,
            trace_snapshot.spans,
            allow_partial=allow_partial,
        )
        is_archive_backed = (
            trace_snapshot.trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
            == SpansLocation.ARCHIVE_REPO.value
        )
        # Archive-backed reads may legitimately resolve to [] when the archived payload is gone;
        # keep reserving None for "not ready yet" DB-backed traces that should be retried/skipped.
        if allow_partial or spans or (spans is not None and is_archive_backed):
            return Trace(info=trace_snapshot.trace_info, data=TraceData(spans=spans))
        return None

    def _query_trace_infos_in_batches(
        self,
        session,
        trace_ids: list[str],
        experiment_ids: list[str] | None,
    ) -> list[TraceInfo]:
        """
        Run the batch trace-info query, chunking both ``trace_ids`` and the
        optional ``experiment_ids`` scope to stay under SQLite's bound-parameter cap.
        Every trace-ID chunk is queried against every experiment-ID chunk,
        then the combined results are restored to the requested trace-ID order.
        """
        trace_id_order = {trace_id: idx for idx, trace_id in enumerate(trace_ids)}
        unique_trace_ids = list(trace_id_order)
        experiment_id_chunks: list[list[int] | None] = [None]
        if experiment_ids is not None:
            parsed_ids = list(dict.fromkeys(_parse_experiment_ids(experiment_ids)))
            experiment_id_chunks = [
                parsed_ids[i : i + self._TRACE_BATCH_QUERY_ID_CHUNK_SIZE]
                for i in range(0, len(parsed_ids), self._TRACE_BATCH_QUERY_ID_CHUNK_SIZE)
            ]

        trace_rows = []
        for trace_id_start in range(
            0, len(unique_trace_ids), self._TRACE_BATCH_QUERY_ID_CHUNK_SIZE
        ):
            trace_id_chunk = unique_trace_ids[
                trace_id_start : trace_id_start + self._TRACE_BATCH_QUERY_ID_CHUNK_SIZE
            ]
            for experiment_id_chunk in experiment_id_chunks:
                filters = [SqlTraceInfo.request_id.in_(trace_id_chunk)]
                if experiment_id_chunk is not None:
                    filters.append(SqlTraceInfo.experiment_id.in_(experiment_id_chunk))
                query = self._trace_query(session).with_entities(*_TRACE_INFO_COLUMNS)
                trace_rows.extend(query.filter(*filters).all())

        trace_rows.sort(key=lambda row: trace_id_order[row.request_id])
        return _build_trace_infos_from_rows(session, trace_rows)

    def batch_get_traces(
        self,
        trace_ids: list[str],
        location: str | None = None,
        experiment_ids: list[str] | None = None,
    ) -> list[Trace]:
        """
        Get complete traces with spans for given trace ids.

        Args:
            trace_ids: The trace IDs to get.
            location: Location of the trace. Should be None for SQLAlchemy backend.
            experiment_ids: Optional list of experiment IDs to scope the query.

        Returns:
            List of Trace objects for the given trace IDs.
        """
        if not trace_ids:
            return []

        with self.ManagedSessionMaker() as session:
            # Load trace metadata first; DB-backed span rows are fetched separately only for traces
            # that still read from the tracking store.
            trace_infos = self._query_trace_infos_in_batches(session, trace_ids, experiment_ids)
            tracking_store_trace_ids = [
                trace_info.trace_id
                for trace_info in trace_infos
                if trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
                == SpansLocation.TRACKING_STORE.value
            ]
            tracking_store_span_snapshots, traces_with_cleared_payloads = (
                self._load_tracking_store_span_snapshots(session, tracking_store_trace_ids)
            )
            trace_snapshots = [
                _TraceReadSnapshot(
                    trace_info=trace_info,
                    spans=tracking_store_span_snapshots.get(trace_info.trace_id, []),
                )
                for trace_info in trace_infos
            ]

        # If archival finalized after we read trace_info but before we loaded spans, reread
        # metadata so archived traces dispatch to archive storage instead of empty DB payloads.
        trace_snapshots = [
            self._refresh_transitioning_trace_snapshot(
                trace_snapshot,
                traces_with_cleared_payloads=traces_with_cleared_payloads,
            )
            for trace_snapshot in trace_snapshots
        ]

        traces = []
        for trace_snapshot in trace_snapshots:
            trace_info = trace_snapshot.trace_info
            # batch_get_traces is depended by search_traces, so we need to return
            # complete traces only.
            spans = self._get_spans_with_trace_info(
                trace_info, trace_snapshot.spans, allow_partial=False
            )
            is_archive_backed = (
                trace_info.tags.get(TraceTagKey.SPANS_LOCATION) == SpansLocation.ARCHIVE_REPO.value
            )
            # Archive-backed traces stay visible even when the payload read resolves to [] so
            # batch reads only skip DB-backed traces that are still incomplete (`spans is None`).
            if spans or (spans is not None and is_archive_backed):
                traces.append(Trace(info=trace_info, data=TraceData(spans=spans)))

        return traces

    def batch_get_trace_infos(
        self,
        trace_ids: list[str],
        location: str | None = None,
        experiment_ids: list[str] | None = None,
    ) -> list[TraceInfo]:
        """
        Get trace metadata (TraceInfo) for given trace IDs without loading spans.

        Args:
            trace_ids: The trace IDs to get.
            location: Location of the trace. Should be None for SQLAlchemy backend.
            experiment_ids: Optional list of experiment IDs to scope the query.

        Returns:
            List of TraceInfo objects for the given trace IDs.
        """
        if not trace_ids:
            return []

        with self.ManagedSessionMaker() as session:
            return self._query_trace_infos_in_batches(session, trace_ids, experiment_ids)

    def _get_trace_ids_outside_tracking_store(
        self, session: Session, trace_ids: Iterable[str]
    ) -> dict[str, str]:
        trace_ids = list(dict.fromkeys(trace_ids))
        if not trace_ids:
            return {}

        blocked_rows = (
            session
            .query(SqlTraceTag.request_id, SqlTraceTag.value)
            .filter(
                SqlTraceTag.request_id.in_(trace_ids),
                SqlTraceTag.key == TraceTagKey.SPANS_LOCATION,
                SqlTraceTag.value != SpansLocation.TRACKING_STORE.value,
            )
            .all()
        )
        return dict(blocked_rows)

    def _get_existing_trace_ids(self, session: Session, trace_ids: Iterable[str]) -> set[str]:
        trace_ids = list(dict.fromkeys(trace_ids))
        if not trace_ids:
            return set()
        return {
            request_id
            for (request_id,) in session
            .query(SqlTraceInfo.request_id)
            .filter(SqlTraceInfo.request_id.in_(trace_ids))
            .all()
        }

    def _raise_log_spans_trace_write_conflict_error(
        self,
        *,
        blocked_trace_ids: dict[str, str],
        missing_trace_ids: list[str],
    ) -> None:
        archived_trace_ids = sorted(
            trace_id
            for trace_id, spans_location in blocked_trace_ids.items()
            if spans_location == SpansLocation.ARCHIVE_REPO.value
        )
        other_non_db_backed_trace_ids = sorted(
            trace_id
            for trace_id, spans_location in blocked_trace_ids.items()
            if spans_location != SpansLocation.ARCHIVE_REPO.value
        )

        if archived_trace_ids and not other_non_db_backed_trace_ids and not missing_trace_ids:
            archived_trace_list = ", ".join(f"'{trace_id}'" for trace_id in archived_trace_ids)
            raise MlflowException(
                f"Cannot log spans to archived traces: {archived_trace_list}.",
                error_code=INVALID_STATE,
            )

        if missing_trace_ids and not archived_trace_ids and not other_non_db_backed_trace_ids:
            missing_trace_list = ", ".join(f"'{trace_id}'" for trace_id in missing_trace_ids)
            raise MlflowException(
                f"Cannot log spans to traces that no longer exist: {missing_trace_list}.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )

        detail_groups = []
        if archived_trace_ids:
            detail_groups.append(
                "archived=" + ", ".join(f"'{trace_id}'" for trace_id in archived_trace_ids)
            )
        if other_non_db_backed_trace_ids:
            detail_groups.append(
                "other=" + ", ".join(f"'{trace_id}'" for trace_id in other_non_db_backed_trace_ids)
            )
        if missing_trace_ids:
            detail_groups.append(
                "missing=" + ", ".join(f"'{trace_id}'" for trace_id in missing_trace_ids)
            )

        detail_suffix = f": {'; '.join(detail_groups)}" if detail_groups else "."
        raise MlflowException(
            "Cannot log spans because one or more traces are unavailable for DB-backed span "
            f"writes{detail_suffix}",
            error_code=INVALID_STATE,
        )

    def _advance_db_payload_generations_for_db_span_writes(
        self, session: Session, trace_ids: Iterable[str]
    ) -> None:
        """
        Atomically advance the DB-backed payload generation for each touched trace.

        The generation bump is the writer-side guard against archival finalization: if a trace is
        no longer DB-backed at commit time, the conditional UPDATE affects fewer rows than
        expected and the whole write transaction must roll back.
        """
        trace_ids = list(dict.fromkeys(trace_ids))
        if not trace_ids:
            return

        spans_outside_tracking_store = exists().where(
            and_(
                SqlTraceTag.request_id == SqlTraceInfo.request_id,
                SqlTraceTag.key == TraceTagKey.SPANS_LOCATION,
                SqlTraceTag.value != SpansLocation.TRACKING_STORE.value,
            )
        )
        updated_rows = (
            session
            .query(SqlTraceInfo)
            .filter(
                SqlTraceInfo.request_id.in_(trace_ids),
                ~spans_outside_tracking_store,
            )
            .update(
                {SqlTraceInfo.db_payload_generation: SqlTraceInfo.db_payload_generation + 1},
                synchronize_session=False,
            )
        )
        if updated_rows == len(trace_ids):
            return

        # We intentionally pay for this reread only on the failure path because
        # archival races are rare, and we still need this post-UPDATE check to
        # distinguish archived traces from other non-DB-backed states.
        blocked_trace_ids = self._get_trace_ids_outside_tracking_store(session, trace_ids)
        existing_trace_ids = self._get_existing_trace_ids(session, trace_ids)
        missing_trace_ids = [
            trace_id for trace_id in trace_ids if trace_id not in existing_trace_ids
        ]
        self._raise_log_spans_trace_write_conflict_error(
            blocked_trace_ids=blocked_trace_ids,
            missing_trace_ids=missing_trace_ids,
        )

    def archive_traces(
        self,
        *,
        resolved_trace_archival_location: str,
        broader_retention: str,
        long_retention_allowlist: set[str] | list[str] | None = None,
        max_traces_per_pass: int | None = None,
    ) -> int:
        if max_traces_per_pass is not None and max_traces_per_pass <= 0:
            raise MlflowException.invalid_parameter_value(
                f"`max_traces_per_pass` must be a positive integer, received {max_traces_per_pass}."
            )
        if not resolved_trace_archival_location:
            raise MlflowException.invalid_parameter_value(
                "`resolved_trace_archival_location` must be provided."
            )
        resolved_trace_archival_location = _validate_trace_archival_location(
            resolved_trace_archival_location,
            parameter_name="resolved_trace_archival_location",
        )
        if not broader_retention:
            raise MlflowException.invalid_parameter_value("`broader_retention` must be provided.")
        broader_retention = _validate_trace_archival_retention_string(
            broader_retention, parameter_name="broader_retention"
        )
        now_millis = self._get_archive_traces_now_millis()
        long_retention_allowlist = {
            str(experiment_id) for experiment_id in long_retention_allowlist or []
        }
        broader_retention_millis = _parse_trace_archival_duration_millis(broader_retention)
        if broader_retention_millis is None:
            raise MlflowException(
                "Trace archival config resolution returned no archival retention.",
                error_code=INTERNAL_ERROR,
            )
        with self.ManagedSessionMaker() as session:
            archive_now_requests, candidates = self._plan_trace_archival(
                session=session,
                now_millis=now_millis,
                broader_retention_millis=broader_retention_millis,
                long_retention_allowlist=long_retention_allowlist,
                max_traces_per_pass=max_traces_per_pass,
            )
        return self._execute_trace_archival_plan(
            archive_now_requests=archive_now_requests,
            candidates=candidates,
            resolved_trace_archival_location=resolved_trace_archival_location,
            max_traces_per_pass=max_traces_per_pass,
            now_millis=now_millis,
        )

    def _plan_trace_archival(
        self,
        *,
        session: Session,
        now_millis: int,
        broader_retention_millis: int,
        long_retention_allowlist: set[str],
        max_traces_per_pass: int | None,
    ) -> tuple[list[_ArchiveNowCleanupRequest], list[_TraceArchiveCandidate]]:
        archive_now_requests: list[_ArchiveNowCleanupRequest] = []
        # Group archive-now experiments by cutoff so experiments requesting the same urgency
        # can share a candidate query instead of scanning one experiment at a time.
        archive_now_cutoff_groups: dict[int | None, list[str]] = defaultdict(list)
        regular_cutoff_groups: dict[int, list[str]] = defaultdict(list)
        for experiment_id, experiment_tags in self._get_active_experiment_trace_archival_tags(
            session
        ):
            archive_now_raw = experiment_tags.get(TraceExperimentTagKey.ARCHIVE_NOW)
            archive_now = _ArchiveNowRequest.from_tag_value(archive_now_raw)
            if archive_now and archive_now_raw is not None:
                archive_now_requests.append(
                    _ArchiveNowCleanupRequest(
                        experiment_id=experiment_id,
                        raw_value=archive_now_raw,
                        parsed_request=archive_now,
                    )
                )
                archive_now_cutoff_groups[
                    now_millis - archive_now.older_than_millis
                    if archive_now.older_than_millis is not None
                    else None
                ].append(experiment_id)

            retention_millis = self._resolve_effective_trace_archival_retention_millis(
                experiment_id=experiment_id,
                experiment_tags=experiment_tags,
                broader_retention_millis=broader_retention_millis,
                long_retention_allowlist=long_retention_allowlist,
            )
            archive_now_covers_retention = archive_now is not None and (
                archive_now.older_than_millis is None
                or archive_now.older_than_millis <= retention_millis
            )
            if retention_millis and not archive_now_covers_retention:
                regular_cutoff_groups[now_millis - retention_millis].append(experiment_id)

        archive_now_candidates = self._collect_grouped_trace_archive_candidates(
            session=session,
            cutoff_groups=archive_now_cutoff_groups,
            max_traces_per_pass=max_traces_per_pass,
        )

        regular_candidates: list[_TraceArchiveCandidate] = []
        if max_traces_per_pass is None or len(archive_now_candidates) < max_traces_per_pass:
            regular_candidates = self._collect_grouped_trace_archive_candidates(
                session=session,
                cutoff_groups=regular_cutoff_groups,
                max_traces_per_pass=max_traces_per_pass,
            )

        return (
            archive_now_requests,
            self._dedupe_trace_archive_candidates(archive_now_candidates, regular_candidates),
        )

    def _collect_grouped_trace_archive_candidates(
        self,
        *,
        session: Session,
        cutoff_groups: dict[int | None, list[str]],
        max_traces_per_pass: int | None,
    ) -> list[_TraceArchiveCandidate]:
        candidates: list[_TraceArchiveCandidate] = []
        for cutoff, experiment_ids in cutoff_groups.items():
            candidates = self._merge_limited_trace_archive_candidates(
                candidates,
                self._find_archivable_trace_candidates_for_experiments(
                    session=session,
                    experiment_ids=experiment_ids,
                    max_timestamp_millis=cutoff,
                    limit=max_traces_per_pass,
                ),
                limit=max_traces_per_pass,
            )
        return candidates

    def _execute_trace_archival_plan(
        self,
        *,
        archive_now_requests: list[_ArchiveNowCleanupRequest],
        candidates: list[_TraceArchiveCandidate],
        resolved_trace_archival_location: str,
        max_traces_per_pass: int | None,
        now_millis: int,
    ) -> int:
        archive_now_experiment_ids = {request.experiment_id for request in archive_now_requests}
        retryable_failure_experiment_ids: set[str] = set()
        archived_count = 0
        candidates_to_archive = (
            candidates if max_traces_per_pass is None else candidates[:max_traces_per_pass]
        )

        try:
            for candidate in candidates_to_archive:
                try:
                    if self._archive_trace_candidate(
                        trace_id=candidate.trace_id,
                        resolved_trace_archival_location=resolved_trace_archival_location,
                    ):
                        archived_count += 1
                except (MlflowException, SQLAlchemyError):
                    _logger.warning(
                        "Failed to archive trace %s; leaving it eligible for retry.",
                        candidate.trace_id,
                        exc_info=True,
                    )
                    if candidate.experiment_id in archive_now_experiment_ids:
                        retryable_failure_experiment_ids.add(candidate.experiment_id)
        finally:
            self._clear_completed_archive_now_requests(
                archive_now_requests=archive_now_requests,
                now_millis=now_millis,
                retryable_failure_experiment_ids=retryable_failure_experiment_ids,
            )

        return archived_count

    def _get_archive_traces_now_millis(self) -> int:
        """Return the wall-clock cutoff time for this archival pass.

        This small wrapper exists so tests can freeze the scheduler clock without
        patching the shared time utility.
        """
        return get_current_time_millis()

    def _resolve_effective_trace_archival_retention_millis(
        self,
        *,
        experiment_id: str,
        experiment_tags: dict[str, str],
        broader_retention_millis: int,
        long_retention_allowlist: set[str],
    ) -> int:
        resolved_retention = _resolve_effective_trace_archival_retention(
            experiment_id=experiment_id,
            experiment_tags=experiment_tags,
            broader_retention=_validate_trace_archival_retention_string(
                _format_trace_archival_duration_millis(broader_retention_millis)
            ),
            long_retention_allowlist=long_retention_allowlist,
        )
        resolved_retention_millis = _parse_trace_archival_duration_millis(resolved_retention)
        if resolved_retention_millis is None:
            return broader_retention_millis
        return resolved_retention_millis

    def _get_active_experiment_trace_archival_tags(
        self, session: Session
    ) -> list[tuple[str, dict[str, str]]]:
        # Fetch active experiments with only the archival-related tags consulted by the scheduler.
        # The outer join keeps experiments that inherit defaults, and the single query avoids both
        # joined-loading unrelated tags and building a large Python-side IN list.
        rows = (
            self
            ._get_query(session, SqlExperiment)
            .outerjoin(
                SqlExperimentTag,
                and_(
                    SqlExperimentTag.experiment_id == SqlExperiment.experiment_id,
                    SqlExperimentTag.key.in_([
                        TraceExperimentTagKey.ARCHIVE_NOW,
                        TraceExperimentTagKey.ARCHIVAL_RETENTION,
                    ]),
                ),
            )
            .with_entities(
                SqlExperiment.experiment_id, SqlExperimentTag.key, SqlExperimentTag.value
            )
            .filter(SqlExperiment.lifecycle_stage == LifecycleStage.ACTIVE)
            .order_by(SqlExperiment.experiment_id.asc(), SqlExperimentTag.key.asc())
            .all()
        )

        experiments: list[tuple[str, dict[str, str]]] = []
        current_experiment_id: str | None = None
        current_tags: dict[str, str] | None = None
        for experiment_id, key, value in rows:
            experiment_id = str(experiment_id)
            if experiment_id != current_experiment_id:
                current_experiment_id = experiment_id
                current_tags = {}
                experiments.append((experiment_id, current_tags))
            if key is not None:
                current_tags[key] = value

        return experiments

    @staticmethod
    def _merge_limited_trace_archive_candidates(
        existing_candidates: list[_TraceArchiveCandidate],
        new_candidates: list[_TraceArchiveCandidate],
        *,
        limit: int | None,
    ) -> list[_TraceArchiveCandidate]:
        if limit is not None and limit <= 0:
            return []

        if not existing_candidates:
            candidates = new_candidates
        elif not new_candidates:
            candidates = existing_candidates
        else:
            candidates = [*existing_candidates, *new_candidates]

        sorted_candidates = sorted(
            candidates, key=lambda candidate: (candidate.timestamp_ms, candidate.trace_id)
        )
        return sorted_candidates if limit is None else sorted_candidates[:limit]

    @staticmethod
    def _dedupe_trace_archive_candidates(
        archive_now_candidates: list[_TraceArchiveCandidate],
        regular_candidates: list[_TraceArchiveCandidate],
    ) -> list[_TraceArchiveCandidate]:
        deduped: list[_TraceArchiveCandidate] = []
        seen_trace_ids: set[str] = set()
        for candidates in (
            sorted(archive_now_candidates, key=lambda c: (c.timestamp_ms, c.trace_id)),
            sorted(regular_candidates, key=lambda c: (c.timestamp_ms, c.trace_id)),
        ):
            for candidate in candidates:
                if candidate.trace_id in seen_trace_ids:
                    continue
                deduped.append(candidate)
                seen_trace_ids.add(candidate.trace_id)
        return deduped

    def _find_archivable_trace_candidates_for_experiments(
        self,
        *,
        session: Session,
        experiment_ids: list[str],
        max_timestamp_millis: int | None,
        limit: int | None = None,
    ) -> list[_TraceArchiveCandidate]:
        if not experiment_ids:
            return []

        spans_outside_tracking_store = exists().where(
            and_(
                SqlTraceTag.request_id == SqlTraceInfo.request_id,
                SqlTraceTag.key == TraceTagKey.SPANS_LOCATION,
                SqlTraceTag.value != SpansLocation.TRACKING_STORE.value,
            )
        )
        archival_failure_exists = exists().where(
            and_(
                SqlTraceTag.request_id == SqlTraceInfo.request_id,
                SqlTraceTag.key == TraceTagKey.ARCHIVAL_FAILURE,
            )
        )
        non_empty_span_exists = exists().where(
            and_(
                SqlSpan.trace_id == SqlTraceInfo.request_id,
                SqlSpan.content != "",
            )
        )

        candidates: list[_TraceArchiveCandidate] = []
        for chunk_start in range(0, len(experiment_ids), _TRACE_ARCHIVAL_EXPERIMENT_ID_CHUNK_SIZE):
            # Query experiment ids in chunks to keep the SQL IN list bounded.
            experiment_id_chunk = [
                int(experiment_id)
                for experiment_id in experiment_ids[
                    chunk_start : chunk_start + _TRACE_ARCHIVAL_EXPERIMENT_ID_CHUNK_SIZE
                ]
            ]
            statement = (
                self
                ._trace_query(session)
                .with_entities(
                    SqlTraceInfo.request_id, SqlTraceInfo.experiment_id, SqlTraceInfo.timestamp_ms
                )
                .filter(
                    SqlTraceInfo.experiment_id.in_(experiment_id_chunk),
                    SqlTraceInfo.status != TraceState.IN_PROGRESS.value,
                    ~spans_outside_tracking_store,
                    ~archival_failure_exists,
                    non_empty_span_exists,
                )
                .order_by(SqlTraceInfo.timestamp_ms.asc(), SqlTraceInfo.request_id.asc())
            )
            if max_timestamp_millis is not None:
                statement = statement.filter(SqlTraceInfo.timestamp_ms <= max_timestamp_millis)
            if limit is not None:
                statement = statement.limit(limit)

            chunk_candidates = [
                _TraceArchiveCandidate(
                    trace_id=trace_id,
                    experiment_id=str(experiment_id),
                    timestamp_ms=timestamp_ms,
                )
                for trace_id, experiment_id, timestamp_ms in statement.all()
            ]
            if limit is None:
                candidates.extend(chunk_candidates)
            else:
                candidates = self._merge_limited_trace_archive_candidates(
                    candidates, chunk_candidates, limit=limit
                )

        if limit is None:
            return sorted(
                candidates, key=lambda candidate: (candidate.timestamp_ms, candidate.trace_id)
            )
        return candidates

    def _archive_trace_candidate(
        self,
        *,
        trace_id: str,
        resolved_trace_archival_location: str,
    ) -> bool:
        archival_data = self._load_trace_archival_data(trace_id)
        if archival_data is None:
            return False
        trace_info, db_payload_generation, span_rows = archival_data

        try:
            archived_pb = self._serialize_trace_archival_span_rows_to_pb(span_rows)
        except MlflowTraceArchivalMalformedTrace:
            _logger.warning("Marking trace %s as MALFORMED_TRACE during archival.", trace_id)
            self._mark_trace_archival_failure(
                trace_id=trace_id,
                failure_reason=TraceArchivalFailureReason.MALFORMED_TRACE.value,
                db_payload_generation=db_payload_generation,
            )
            return False

        artifact_uri = append_to_uri_path(
            resolved_trace_archival_location,
            str(trace_info.experiment_id),
            self.TRACE_FOLDER_NAME,
            trace_info.trace_id,
            self.ARTIFACTS_FOLDER_NAME,
        )
        artifact_repo = get_artifact_repository(artifact_uri)

        try:
            artifact_repo.upload_archived_trace_data_bytes(archived_pb)
        except Exception as e:
            self._delete_unreferenced_archived_trace_payload(
                trace_id=trace_id,
                artifact_uri=artifact_uri,
                artifact_repo=artifact_repo,
            )
            # Normalize backend-specific upload errors so the outer archival loop
            # can treat them as retryable without depending on repository internals.
            raise MlflowException("Trace archival upload failed.") from e

        try:
            finalized = self._finalize_archived_trace(
                trace_id=trace_id,
                artifact_uri=artifact_uri,
                db_payload_generation=db_payload_generation,
            )
        except Exception as e:
            self._delete_unreferenced_archived_trace_payload(
                trace_id=trace_id,
                artifact_uri=artifact_uri,
                artifact_repo=artifact_repo,
            )
            if isinstance(e, MlflowException):
                raise
            # Normalize unexpected finalize-time errors after cleanup so the
            # outer archival loop can retry them consistently.
            raise MlflowException("Trace archival finalization failed.") from e

        if not finalized:
            self._delete_unreferenced_archived_trace_payload(
                trace_id=trace_id,
                artifact_uri=artifact_uri,
                artifact_repo=artifact_repo,
            )

        return finalized

    def _load_trace_archival_data(
        self, trace_id: str
    ) -> tuple[TraceInfo, int, list[tuple[str, str]]] | None:
        with self.ManagedSessionMaker() as session:
            sql_trace_info = (
                self
                ._trace_query(session)
                .options(selectinload(SqlTraceInfo.tags))
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )
            if sql_trace_info is None:
                return None

            span_rows = [
                (span_id, content)
                for span_id, content in (
                    session
                    .query(SqlSpan.span_id, SqlSpan.content)
                    .filter(SqlSpan.trace_id == trace_id)
                    .order_by(SqlSpan.span_id)
                    .all()
                )
            ]

            trace_info = sql_trace_info.to_mlflow_entity()
            if not self._is_trace_actionable_for_archival(trace_info, span_rows):
                return None

            return trace_info, sql_trace_info.db_payload_generation, span_rows

    def _serialize_trace_archival_span_rows_to_pb(self, span_rows: list[tuple[str, str]]) -> bytes:
        try:
            spans = [
                Span.from_dict(translate_loaded_span(json.loads(content)))
                for _, content in span_rows
            ]
            return spans_to_traces_data_pb(spans)
        except (MlflowException, TypeError, ValueError, AttributeError) as e:
            raise MlflowTraceArchivalMalformedTrace(str(e)) from e

    def _is_trace_actionable_for_archival(
        self, trace_info: TraceInfo, span_rows: list[tuple[str, str]]
    ) -> bool:
        spans_location = trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
        if not self._is_db_backed_spans_location(spans_location):
            return False
        if TraceTagKey.ARCHIVAL_FAILURE in trace_info.tags:
            return False
        if trace_info.state == TraceState.IN_PROGRESS:
            return False
        return any(content != "" for _, content in span_rows)

    @staticmethod
    def _is_db_backed_spans_location(spans_location: str | None) -> bool:
        return spans_location in (None, SpansLocation.TRACKING_STORE.value)

    def _is_sql_trace_db_backed(self, sql_trace_info: SqlTraceInfo) -> bool:
        spans_location = next(
            (tag.value for tag in sql_trace_info.tags if tag.key == TraceTagKey.SPANS_LOCATION),
            None,
        )
        return self._is_db_backed_spans_location(spans_location)

    def _is_trace_metadata_actionable_for_archival(self, sql_trace_info: SqlTraceInfo) -> bool:
        if not self._is_sql_trace_db_backed(sql_trace_info):
            return False
        if any(tag.key == TraceTagKey.ARCHIVAL_FAILURE for tag in sql_trace_info.tags):
            return False
        return sql_trace_info.status in {
            TraceState.OK.value,
            TraceState.ERROR.value,
            TraceState.STATE_UNSPECIFIED.value,
        }

    def _trace_has_non_empty_span_content(self, session: Session, trace_id: str) -> bool:
        # Use .first() instead of a top-level EXISTS query for MSSQL compatibility.
        return (
            session
            .query(SqlSpan.span_id)
            .filter(
                SqlSpan.trace_id == trace_id,
                SqlSpan.content != "",
            )
            .first()
            is not None
        )

    def _delete_unreferenced_archived_trace_payload(
        self,
        *,
        trace_id: str,
        artifact_uri: str,
        artifact_repo,
    ) -> None:
        with self.ManagedSessionMaker() as session:
            sql_trace_info = (
                self
                ._trace_query(session)
                .options(joinedload(SqlTraceInfo.tags))
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )
            if sql_trace_info is not None:
                trace_info = sql_trace_info.to_mlflow_entity()
                if (
                    trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
                    == SpansLocation.ARCHIVE_REPO.value
                    and trace_info.tags.get(TraceTagKey.ARCHIVE_LOCATION) == artifact_uri
                ):
                    return

        try:
            artifact_repo.delete_artifacts(TRACE_ARCHIVAL_FILENAME)
        except Exception:
            _logger.warning(
                "Failed to delete unreferenced archived payload for trace %s.",
                trace_id,
                exc_info=True,
            )

    def _finalize_archived_trace(
        self,
        *,
        trace_id: str,
        artifact_uri: str,
        db_payload_generation: int,
    ) -> bool:
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_trace_info = (
                self
                ._trace_query(session, for_update_or_delete=True)
                .options(selectinload(SqlTraceInfo.tags))
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )
            if sql_trace_info is None:
                return False

            if sql_trace_info.db_payload_generation != db_payload_generation:
                return False
            if not self._is_trace_metadata_actionable_for_archival(sql_trace_info):
                return False
            # The db_payload_generation check is the primary race guard; this cheap EXISTS probe is
            # defense in depth that confirms DB-backed span content still exists without
            # triggering a second full load of potentially large span payloads.
            if not self._trace_has_non_empty_span_content(session, trace_id):
                return False

            (
                session
                .query(SqlSpan)
                .filter(SqlSpan.trace_id == trace_id)
                .update({SqlSpan.content: ""}, synchronize_session=False)
            )
            session.merge(
                SqlTraceTag(
                    request_id=trace_id,
                    key=TraceTagKey.SPANS_LOCATION,
                    value=SpansLocation.ARCHIVE_REPO.value,
                )
            )
            session.merge(
                SqlTraceTag(
                    request_id=trace_id,
                    key=TraceTagKey.ARCHIVE_LOCATION,
                    value=artifact_uri,
                )
            )
            (
                session
                .query(SqlTraceTag)
                .filter(
                    SqlTraceTag.request_id == trace_id,
                    SqlTraceTag.key == TraceTagKey.ARCHIVAL_FAILURE,
                )
                .delete(synchronize_session=False)
            )
            return True

    def _mark_trace_archival_failure(
        self, *, trace_id: str, failure_reason: str, db_payload_generation: int | None = None
    ) -> None:
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_trace_info = (
                self
                ._trace_query(session, for_update_or_delete=True)
                # Keep tags out of the locking SELECT: PostgreSQL rejects FOR UPDATE on
                # LEFT OUTER JOIN-loaded collections from the nullable side of the join.
                .options(selectinload(SqlTraceInfo.tags))
                .filter(SqlTraceInfo.request_id == trace_id)
                .one_or_none()
            )
            if sql_trace_info is None:
                return

            if not self._is_sql_trace_db_backed(sql_trace_info):
                return
            if (
                db_payload_generation is not None
                and sql_trace_info.db_payload_generation != db_payload_generation
            ):
                return

            session.merge(
                SqlTraceTag(
                    request_id=trace_id,
                    key=TraceTagKey.ARCHIVAL_FAILURE,
                    value=failure_reason,
                )
            )

    def _clear_completed_archive_now_requests(
        self,
        *,
        archive_now_requests: list[_ArchiveNowCleanupRequest],
        now_millis: int,
        retryable_failure_experiment_ids: set[str] | None = None,
    ) -> None:
        if not archive_now_requests:
            return

        with self.ManagedSessionMaker(read_only=False) as session:
            for request in archive_now_requests:
                if (
                    retryable_failure_experiment_ids
                    and request.experiment_id in retryable_failure_experiment_ids
                ):
                    continue

                older_than_cutoff = (
                    now_millis - request.parsed_request.older_than_millis
                    if request.parsed_request.older_than_millis is not None
                    else None
                )
                remaining_state = self._get_archive_now_remaining_state(
                    session=session,
                    experiment_id=request.experiment_id,
                    max_timestamp_millis=older_than_cutoff,
                )
                if remaining_state in (
                    _ArchiveNowRemainingState.ARCHIVABLE,
                    _ArchiveNowRemainingState.TRANSIENT,
                ):
                    continue
                if remaining_state == _ArchiveNowRemainingState.BLOCKED_UNMARKED:
                    _logger.warning(
                        "Clearing archive-now request %r on experiment %s. Some matching traces "
                        "still remain in the tracking store but are not currently archivable "
                        "and are not marked with an archival failure.",
                        request.raw_value,
                        request.experiment_id,
                    )

                (
                    session
                    .query(SqlExperimentTag)
                    .filter(
                        SqlExperimentTag.experiment_id == int(request.experiment_id),
                        SqlExperimentTag.key == TraceExperimentTagKey.ARCHIVE_NOW,
                        # Only clear the request we started with; a newer archive-now value may
                        # have been written while this archival pass was still running.
                        SqlExperimentTag.value == request.raw_value,
                    )
                    .delete(synchronize_session=False)
                )

    def _get_archive_now_remaining_state(
        self,
        *,
        session: Session,
        experiment_id: str,
        max_timestamp_millis: int | None,
    ) -> _ArchiveNowRemainingState:
        spans_outside_tracking_store = exists().where(
            and_(
                SqlTraceTag.request_id == SqlTraceInfo.request_id,
                SqlTraceTag.key == TraceTagKey.SPANS_LOCATION,
                SqlTraceTag.value != SpansLocation.TRACKING_STORE.value,
            )
        )
        archival_failure_exists = exists().where(
            and_(
                SqlTraceTag.request_id == SqlTraceInfo.request_id,
                SqlTraceTag.key == TraceTagKey.ARCHIVAL_FAILURE,
            )
        )
        non_empty_span_exists = exists().where(
            and_(
                SqlSpan.trace_id == SqlTraceInfo.request_id,
                SqlSpan.content != "",
            )
        )

        remaining_statement = (
            self
            ._trace_query(session)
            .with_entities(SqlTraceInfo.request_id)
            .filter(
                SqlTraceInfo.experiment_id == int(experiment_id),
                ~spans_outside_tracking_store,
            )
        )
        if max_timestamp_millis is not None:
            remaining_statement = remaining_statement.filter(
                SqlTraceInfo.timestamp_ms <= max_timestamp_millis
            )

        if remaining_statement.first() is None:
            return _ArchiveNowRemainingState.DONE

        if (
            remaining_statement.filter(
                SqlTraceInfo.status != TraceState.IN_PROGRESS.value,
                ~archival_failure_exists,
                non_empty_span_exists,
            ).first()
            is not None
        ):
            return _ArchiveNowRemainingState.ARCHIVABLE

        if (
            remaining_statement.filter(
                SqlTraceInfo.status == TraceState.IN_PROGRESS.value,
                ~archival_failure_exists,
            ).first()
            is not None
        ):
            return _ArchiveNowRemainingState.TRANSIENT

        # Only clear archive-now once the remaining traces are either fully processed
        # or explicitly marked as terminal archival failures.
        if remaining_statement.filter(~archival_failure_exists).first() is not None:
            return _ArchiveNowRemainingState.BLOCKED_UNMARKED

        return _ArchiveNowRemainingState.TERMINAL_FAILURES_ONLY

    def _get_spans_with_trace_info(
        self, trace_info: TraceInfo, spans: list[_TraceSpanSnapshot], allow_partial: bool = True
    ) -> list[Span] | None:
        spans_location = trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
        if spans_location == SpansLocation.ARCHIVE_REPO.value:
            artifact_repo = get_artifact_repository(get_archive_uri_for_trace(trace_info))
            return artifact_repo.download_archived_trace_data().spans

        # ARTIFACT_REPO traces still rely on the existing handler/client fallback path because the
        # trace artifact URI may use a proxy-only scheme such as mlflow-artifacts://.
        if spans_location != SpansLocation.TRACKING_STORE.value:
            raise MlflowTracingException("Trace data not stored in tracking store")

        span_snapshots = sorted(
            spans,
            key=lambda span: (
                # Root spans come first, then sort by start time
                0 if span.parent_span_id is None else 1,
                span.start_time_unix_nano,
            ),
        )
        # check whether all spans are logged before returning if not allow partial
        if not allow_partial and (
            trace_stats := trace_info.trace_metadata.get(TraceMetadataKey.SIZE_STATS)
        ):
            trace_stats = json.loads(trace_stats)
            num_spans = trace_stats.get(TraceSizeStatsKey.NUM_SPANS, 0)
            if len(span_snapshots) < num_spans:
                _logger.debug(
                    f"Trace {trace_info.trace_id} is not fully exported yet, "
                    f"expecting {num_spans} spans but got {len(span_snapshots)}"
                )
                return

        # Defer OTel Span reconstruction until a caller needs properties or
        # to_otel_proto(). Callers that only need dicts (e.g. TraceData.to_dict /
        # get-trace-artifact) skip Span.from_dict entirely. Unmodified stored
        # JSON is retained for artifact passthrough via TraceData.to_json_bytes().
        return [LazySpan.from_stored_content(span.content) for span in span_snapshots]

    def _load_tracking_store_span_snapshots(
        self, session: Session, trace_ids: Iterable[str]
    ) -> tuple[dict[str, list[_TraceSpanSnapshot]], set[str]]:
        trace_ids = list(dict.fromkeys(trace_ids))
        if not trace_ids:
            return {}, set()

        span_snapshots_by_trace_id: dict[str, list[_TraceSpanSnapshot]] = defaultdict(list)
        traces_with_cleared_payloads: set[str] = set()
        rows = (
            session
            .query(
                SqlSpan.trace_id,
                SqlSpan.content,
                SqlSpan.parent_span_id,
                SqlSpan.start_time_unix_nano,
            )
            .filter(SqlSpan.trace_id.in_(trace_ids))
            .all()
        )
        for trace_id, content, parent_span_id, start_time_unix_nano in rows:
            if content == "":
                traces_with_cleared_payloads.add(trace_id)
                continue
            span_snapshots_by_trace_id[trace_id].append(
                _TraceSpanSnapshot(
                    content=content,
                    parent_span_id=parent_span_id,
                    start_time_unix_nano=start_time_unix_nano,
                )
            )
        return span_snapshots_by_trace_id, traces_with_cleared_payloads

    def _refresh_transitioning_trace_snapshot(
        self,
        trace_snapshot: _TraceReadSnapshot,
        *,
        traces_with_cleared_payloads: set[str],
    ) -> _TraceReadSnapshot:
        """
        Refresh a DB-backed read snapshot when archival may have finalized mid-read.

        A trace can be observed as TRACKING_STORE in the initial metadata read, then have its
        span payloads cleared and its tags flipped to ARCHIVE_REPO before the span rows are
        loaded. When that happens, reread the trace metadata and return an archive-backed
        snapshot so the caller can fetch spans from the archive repository instead of treating
        the cleared DB rows as missing data.
        """
        trace_info = trace_snapshot.trace_info
        if (
            trace_info.tags.get(TraceTagKey.SPANS_LOCATION) != SpansLocation.TRACKING_STORE.value
            or trace_info.trace_id not in traces_with_cleared_payloads
        ):
            return trace_snapshot

        refreshed_trace_info = self.get_trace_info(trace_info.trace_id)
        if (
            refreshed_trace_info.tags.get(TraceTagKey.SPANS_LOCATION)
            == SpansLocation.TRACKING_STORE.value
        ):
            return trace_snapshot

        return _TraceReadSnapshot(
            trace_info=refreshed_trace_info,
            spans=[],
        )

    #######################################################################################
    # Entity Association Methods
    #######################################################################################

    def _search_entity_associations(
        self,
        entity_ids: str | list[str],
        entity_type: EntityAssociationType,
        target_type: EntityAssociationType,
        search_direction: str,  # "forward" or "reverse"
        max_results: int | None = None,
        page_token: str | None = None,
    ) -> PagedList[str]:
        """
        Common implementation for searching entity associations.

        Args:
            entity_ids: The ID(s) of the entity to search from. Can be a single ID or a list.
            entity_type: The type of the entity to search from.
            target_type: The type of the target entities to find.
            search_direction: "forward" to search source->destination, "reverse" for the opposite.
            max_results: Maximum number of results to return. If None, return all results.
            page_token: Token indicating the page of results to fetch.

        Returns:
            A :py:class:`mlflow.store.entities.paged_list.PagedList` of target entity IDs.
        """
        if isinstance(entity_ids, str):
            entity_ids = [entity_ids]

        with self.ManagedSessionMaker() as session:
            entity_ids = self._filter_entity_ids(session, entity_type, entity_ids)
            query = session.query(SqlEntityAssociation)

            if search_direction == "forward":
                query = query.filter(
                    SqlEntityAssociation.source_type == entity_type,
                    SqlEntityAssociation.source_id.in_(entity_ids),
                    SqlEntityAssociation.destination_type == target_type,
                )
                query = self._filter_association_query(
                    session, query, target_type, SqlEntityAssociation.destination_id
                )
                order_field = SqlEntityAssociation.destination_id
                result_field = "destination_id"
            else:
                query = query.filter(
                    SqlEntityAssociation.destination_type == entity_type,
                    SqlEntityAssociation.destination_id.in_(entity_ids),
                    SqlEntityAssociation.source_type == target_type,
                )
                query = self._filter_association_query(
                    session, query, target_type, SqlEntityAssociation.source_id
                )
                order_field = SqlEntityAssociation.source_id
                result_field = "source_id"

            offset = SearchUtils.parse_start_offset_from_page_token(page_token)

            query = query.order_by(SqlEntityAssociation.created_time, order_field)
            query = query.offset(offset)

            if max_results is not None:
                query = query.limit(max_results + 1)

            associations = query.all()

            next_token = None
            if max_results is not None and len(associations) == max_results + 1:
                final_offset = offset + max_results
                next_token = SearchUtils.create_page_token(final_offset)
                associations = associations[:max_results]

            results = list(dict.fromkeys([getattr(assoc, result_field) for assoc in associations]))
            return PagedList(results, next_token)

    def search_entities_by_source(
        self,
        source_ids: str | list[str],
        source_type: EntityAssociationType,
        destination_type: EntityAssociationType,
        max_results: int | None = None,
        page_token: str | None = None,
    ) -> PagedList[str]:
        """
        Get destination IDs associated with source entity/entities.

        Args:
            source_ids: The ID(s) of the source entity. Can be a single ID or a list.
            source_type: The type of the source entity.
            destination_type: The type of the destination entity.
            max_results: Maximum number of results to return. If None, return all results.
            page_token: Token indicating the page of results to fetch.

        Returns:
            A :py:class:`mlflow.store.entities.paged_list.PagedList` of destination IDs
            associated with the source entity/entities.
        """
        return self._search_entity_associations(
            source_ids, source_type, destination_type, "forward", max_results, page_token
        )

    def search_entities_by_destination(
        self,
        destination_ids: str | list[str],
        destination_type: EntityAssociationType,
        source_type: EntityAssociationType,
        max_results: int | None = None,
        page_token: str | None = None,
    ) -> PagedList[str]:
        """
        Get source IDs associated with destination entity/entities.

        Args:
            destination_ids: The ID(s) of the destination entity. Can be a single ID or a list.
            destination_type: The type of the destination entity.
            source_type: The type of the source entity.
            max_results: Maximum number of results to return. If None, return all results.
            page_token: Token indicating the page of results to fetch.

        Returns:
            A :py:class:`mlflow.store.entities.paged_list.PagedList` of source IDs
            associated with the destination entity/entities.
        """
        return self._search_entity_associations(
            destination_ids, destination_type, source_type, "reverse", max_results, page_token
        )

    #######################################################################################
    # Evaluation Dataset Methods
    #######################################################################################

    def _compute_dataset_digest(self, name: str, last_update_time: int) -> str:
        """
        Compute digest for an evaluation dataset.

        The digest includes the dataset name and last_update_time to ensure
        that any state change results in a different digest.

        Args:
            name: Dataset name
            last_update_time: Last update timestamp in milliseconds

        Returns:
            8-character digest string
        """
        digest_input = f"{name}:{last_update_time}".encode()
        return hashlib.sha256(digest_input).hexdigest()[:8]

    def create_dataset(
        self,
        name: str,
        tags: dict[str, str] | None = None,
        experiment_ids: list[str] | None = None,
    ) -> EvaluationDataset:
        """
        Create a new evaluation dataset in the database.

        Args:
            name: The name of the evaluation dataset.
            tags: Optional tags to associate with the dataset.
            experiment_ids: List of experiment IDs to associate with the dataset

        Returns:
            The created EvaluationDataset object with backend-generated metadata.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            dataset_id = f"{self.EVALUATION_DATASET_ID_PREFIX}{uuid.uuid4().hex}"

            current_time = get_current_time_millis()
            digest = self._compute_dataset_digest(name, current_time)

            user_id = None
            if tags and MLFLOW_USER in tags:
                user_id = tags[MLFLOW_USER]

            created_dataset = EvaluationDataset(
                dataset_id=dataset_id,
                name=name,
                digest=digest,
                created_time=current_time,
                last_update_time=current_time,
                tags=tags or {},
                schema=None,  # Schema is computed when data is added
                profile=None,  # Profile is computed when data is added
                created_by=user_id,
                last_updated_by=user_id,
            )

            sql_dataset = self._with_workspace_field(
                SqlEvaluationDataset.from_mlflow_entity(created_dataset)
            )
            session.add(sql_dataset)

            if created_dataset.tags:
                for key, value in created_dataset.tags.items():
                    tag = SqlEvaluationDatasetTag(
                        dataset_id=dataset_id,
                        key=key,
                        value=value,
                    )
                    session.add(tag)

            if experiment_ids:
                for exp_id in experiment_ids:
                    association = SqlEntityAssociation(
                        source_type=EntityAssociationType.EVALUATION_DATASET,
                        source_id=dataset_id,
                        destination_type=EntityAssociationType.EXPERIMENT,
                        destination_id=str(exp_id),
                        created_time=current_time,
                    )
                    session.add(association)

            sql_dataset_with_tags = (
                self
                ._dataset_query(session)
                .filter(SqlEvaluationDataset.dataset_id == dataset_id)
                .one()
            )

            created_dataset = sql_dataset_with_tags.to_mlflow_entity()
            created_dataset.experiment_ids = experiment_ids or []
            created_dataset._tracking_store = self

            return created_dataset

    def get_dataset(self, dataset_id: str) -> EvaluationDataset:
        """
        Get an evaluation dataset by ID.

        Args:
            dataset_id: The ID of the dataset to retrieve.

        Returns:
            The EvaluationDataset object (without records or experiment_ids - lazy loading).
        """
        with self.ManagedSessionMaker() as session:
            sql_dataset = (
                self
                ._dataset_query(session)
                .filter(SqlEvaluationDataset.dataset_id == dataset_id)
                .one_or_none()
            )

            if sql_dataset is None:
                raise MlflowException(
                    f"Evaluation dataset with id '{dataset_id}' not found",
                    RESOURCE_DOES_NOT_EXIST,
                )

            return sql_dataset.to_mlflow_entity()

    def delete_dataset(self, dataset_id: str) -> None:
        """
        Delete an evaluation dataset and all its records.

        Args:
            dataset_id: The ID of the dataset to delete.
        """

        with self.ManagedSessionMaker(read_only=False) as session:
            sql_dataset = (
                self
                ._dataset_query(session)
                .filter(SqlEvaluationDataset.dataset_id == dataset_id)
                .one_or_none()
            )

            if sql_dataset is None:
                _logger.warning(f"Evaluation dataset with id '{dataset_id}' not found.")
                return

            session.query(SqlEntityAssociation).filter(
                or_(
                    and_(
                        SqlEntityAssociation.destination_type
                        == EntityAssociationType.EVALUATION_DATASET,
                        SqlEntityAssociation.destination_id == dataset_id,
                    ),
                    and_(
                        SqlEntityAssociation.source_type
                        == EntityAssociationType.EVALUATION_DATASET,
                        SqlEntityAssociation.source_id == dataset_id,
                    ),
                )
            ).delete()

            session.delete(sql_dataset)

    def search_datasets(
        self,
        experiment_ids: list[str] | None = None,
        filter_string: str | None = None,
        max_results: int = 1000,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList[EvaluationDataset]:
        """
        Search for evaluation datasets.

        Args:
            experiment_ids: Filter by associated experiment IDs.
            filter_string: SQL-like filter string.
            max_results: Maximum number of results to return.
            order_by: List of fields to order by.
            page_token: Token for pagination.

        Returns:
            PagedList of EvaluationDataset objects (without records).
        """
        self._validate_max_results_param(max_results)

        offset = SearchUtils.parse_start_offset_from_page_token(page_token)

        with self.ManagedSessionMaker() as session:
            if filter_string:
                parsed_filters = SearchEvaluationDatasetsUtils.parse_search_filter(filter_string)
                attribute_filters, non_attribute_filters = _get_search_datasets_filter_clauses(
                    parsed_filters, self._get_dialect()
                )
            else:
                attribute_filters = []
                non_attribute_filters = []

            query = self._dataset_query(session)
            for f in non_attribute_filters:
                query = query.join(f)

            if experiment_ids:
                dataset_ids_result = self.search_entities_by_destination(
                    destination_ids=experiment_ids,
                    destination_type=EntityAssociationType.EXPERIMENT,
                    source_type=EntityAssociationType.EVALUATION_DATASET,
                )
                dataset_ids = dataset_ids_result.to_list()
                query = query.filter(SqlEvaluationDataset.dataset_id.in_(dataset_ids))

            query = query.filter(*attribute_filters)

            order_by_clauses = _get_search_datasets_order_by_clauses(order_by)
            query = query.order_by(*order_by_clauses)

            query = query.offset(offset).limit(max_results + 1)

            sql_datasets = query.all()

            next_page_token = None
            if len(sql_datasets) > max_results:
                sql_datasets = sql_datasets[:max_results]
                next_page_token = SearchUtils.create_page_token(offset + max_results)

            datasets = [sql_dataset.to_mlflow_entity() for sql_dataset in sql_datasets]

            return PagedList(datasets, next_page_token)

    def _update_dataset_schema(self, existing_schema_json, record_dicts):
        """
        Update dataset schema with new fields from records.
        This method combines schema computation and merging into a single operation
        for efficiency, since schemas are stored as JSON strings.

        Args:
            existing_schema_json: JSON string of existing schema or None
            record_dicts: List of record dictionaries being upserted

        Returns:
            Updated schema dictionary or None if no records and no existing schema
        """
        if not record_dicts and not existing_schema_json:
            return None

        schema = (
            json.loads(existing_schema_json)
            if existing_schema_json
            else {"inputs": {}, "outputs": {}, "expectations": {}, "version": "1.0"}
        )

        for record in record_dicts:
            if inputs := record.get("inputs"):
                for key, value in inputs.items():
                    if key not in schema["inputs"]:
                        schema["inputs"][key] = self._infer_field_type(value)

            if (outputs := record.get("outputs")) is not None:
                if isinstance(outputs, dict):
                    for key, value in outputs.items():
                        if key not in schema["outputs"]:
                            schema["outputs"][key] = self._infer_field_type(value)
                else:
                    if not schema["outputs"]:
                        schema["outputs"] = self._infer_field_type(outputs)

            if expectations := record.get("expectations"):
                for key, value in expectations.items():
                    if key not in schema["expectations"]:
                        schema["expectations"][key] = self._infer_field_type(value)

        return schema

    def _compute_dataset_profile(self, session, dataset_id):
        """
        Compute profile statistics for the dataset based on current state.

        Args:
            session: Database session
            dataset_id: ID of the dataset

        Returns:
            Profile dictionary with current statistics
        """
        total_records = (
            session
            .query(SqlEvaluationDatasetRecord)
            .filter(SqlEvaluationDatasetRecord.dataset_id == dataset_id)
            .count()
        )

        if total_records == 0:
            return None

        return {"num_records": total_records}

    def _infer_field_type(self, value):
        """
        Infer the type of a field value.

        Returns a string representation of the type.
        """
        if value is None:
            return "null"
        elif isinstance(value, bool):
            return "boolean"
        elif isinstance(value, int):
            return "integer"
        elif isinstance(value, float):
            return "float"
        elif isinstance(value, str):
            return "string"
        elif isinstance(value, list):
            return "array"
        elif isinstance(value, dict):
            return "object"
        else:
            return "unknown"

    def _load_dataset_records(
        self,
        dataset_id: str,
        max_results: int | None = None,
        page_token: str | None = None,
    ) -> tuple[list[DatasetRecord], str | None]:
        """
        Load dataset records with cursor-based pagination support.

        Records are ordered by (created_time, dataset_record_id) to ensure deterministic
        pagination across all database backends.

        Args:
            dataset_id: The ID of the dataset.
            max_results: Maximum number of records to return. Defaults to
                LOAD_DATASET_RECORDS_MAX_RESULTS. If explicitly set to None, returns all records.
            page_token: Cursor token for pagination in format "created_time:record_id".
                If None, starts from the beginning.

        Returns:
            Tuple of (list of DatasetRecord objects, next_page_token).
            next_page_token is None if there are no more records.
        """
        from mlflow.store.tracking import LOAD_DATASET_RECORDS_MAX_RESULTS

        # Use default if not explicitly set
        if max_results is None:
            effective_max_results = None  # Return all records for internal use
        else:
            effective_max_results = max_results or LOAD_DATASET_RECORDS_MAX_RESULTS

        with self.ManagedSessionMaker() as session:
            self._validate_dataset_accessible(session, dataset_id)

            query = (
                session
                .query(SqlEvaluationDatasetRecord)
                .filter(SqlEvaluationDatasetRecord.dataset_id == dataset_id)
                .order_by(
                    SqlEvaluationDatasetRecord.created_time,
                    SqlEvaluationDatasetRecord.dataset_record_id,
                )
            )

            if page_token:
                try:
                    decoded = base64.b64decode(page_token.encode()).decode()
                    last_created_time, last_record_id = decoded.split(":", 1)
                    last_created_time = int(last_created_time)

                    query = query.filter(
                        (SqlEvaluationDatasetRecord.created_time > last_created_time)
                        | (
                            (SqlEvaluationDatasetRecord.created_time == last_created_time)
                            & (SqlEvaluationDatasetRecord.dataset_record_id > last_record_id)
                        )
                    )
                except (ValueError, AttributeError):
                    offset = int(page_token)
                    query = query.offset(offset)

            if effective_max_results is not None:
                sql_records = query.limit(effective_max_results + 1).all()

                if len(sql_records) > effective_max_results:
                    sql_records = sql_records[:effective_max_results]
                    last_record = sql_records[-1]
                    cursor = f"{last_record.created_time}:{last_record.dataset_record_id}"
                    next_page_token = base64.b64encode(cursor.encode()).decode()
                else:
                    next_page_token = None
            else:
                sql_records = query.all()
                next_page_token = None

            records = [record.to_mlflow_entity() for record in sql_records]
            return records, next_page_token

    def delete_dataset_tag(self, dataset_id: str, key: str) -> None:
        """
        Delete a tag from an evaluation dataset.

        This operation is idempotent - if the tag doesn't exist, it's a no-op.

        Args:
            dataset_id: The ID of the dataset.
            key: The tag key to delete.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            dataset = self._dataset_query(session).filter_by(dataset_id=dataset_id).first()
            if not dataset:
                _logger.debug(
                    f"Dataset {dataset_id} not found. "
                    "It may have been deleted or is not accessible."
                )
                return

            deleted_count = (
                session
                .query(SqlEvaluationDatasetTag)
                .filter_by(dataset_id=dataset_id, key=key)
                .delete()
            )

            if deleted_count == 0:
                _logger.debug(
                    f"Tag '{key}' not found for evaluation dataset {dataset_id}. "
                    "It may have already been deleted or never existed."
                )

    def upsert_dataset_records(
        self, dataset_id: str, records: list[dict[str, Any]]
    ) -> dict[str, int]:
        """
        Bulk upsert records with input-based deduplication.

        Args:
            dataset_id: The ID of the dataset.
            records: List of record dictionaries.

        Returns:
            Dictionary with counts of inserted and updated records.
        """

        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_dataset_accessible(session, dataset_id)

            inserted_count = 0
            updated_count = 0
            current_time = get_current_time_millis()
            updated_by = None  # Track who last updated the dataset

            for record_dict in records:
                inputs_json = json.dumps(record_dict.get("inputs", {}), sort_keys=True)
                input_hash = hashlib.sha256(inputs_json.encode()).hexdigest()

                existing_record = (
                    session
                    .query(SqlEvaluationDatasetRecord)
                    .filter(
                        SqlEvaluationDatasetRecord.dataset_id == dataset_id,
                        SqlEvaluationDatasetRecord.input_hash == input_hash,
                    )
                    .one_or_none()
                )

                tags = record_dict.get("tags")
                if tags and MLFLOW_USER in tags:
                    updated_by = tags[MLFLOW_USER]

                if existing_record:
                    existing_record.merge(record_dict)
                    updated_count += 1
                else:
                    created_by = None
                    if tags and MLFLOW_USER in tags:
                        created_by = tags[MLFLOW_USER]

                    source = None
                    if source_data := record_dict.get("source"):
                        if isinstance(source_data, dict):
                            source = DatasetRecordSource.from_dict(source_data)
                        else:
                            source = source_data

                    record = DatasetRecord(
                        dataset_record_id=None,
                        dataset_id=dataset_id,
                        inputs=record_dict.get("inputs", {}),
                        outputs=record_dict.get("outputs", {}),
                        created_time=current_time,
                        last_update_time=current_time,
                        expectations=record_dict.get("expectations"),
                        tags=tags,
                        source=source,
                        created_by=created_by,
                        last_updated_by=created_by,
                    )

                    sql_record = SqlEvaluationDatasetRecord.from_mlflow_entity(record, input_hash)
                    session.add(sql_record)
                    inserted_count += 1

            dataset_info = (
                self
                ._dataset_query(session)
                .with_entities(SqlEvaluationDataset.schema, SqlEvaluationDataset.name)
                .filter(SqlEvaluationDataset.dataset_id == dataset_id)
                .first()
            )

            if dataset_info:
                existing_schema = dataset_info[0]
                dataset_name = dataset_info[1]
            else:
                existing_schema = None
                dataset_name = None

            updated_schema = self._update_dataset_schema(existing_schema, records)

            updated_profile = self._compute_dataset_profile(session, dataset_id)

            new_digest = self._compute_dataset_digest(dataset_name, current_time)

            update_fields = {
                "last_update_time": current_time,
                "last_updated_by": updated_by,
                "digest": new_digest,
            }

            if updated_schema:
                update_fields["schema"] = json.dumps(updated_schema)

            if updated_profile:
                update_fields["profile"] = json.dumps(updated_profile)

            self._dataset_query(session).filter(
                SqlEvaluationDataset.dataset_id == dataset_id
            ).update(update_fields)

            return {"inserted": inserted_count, "updated": updated_count}

    def delete_dataset_records(self, dataset_id: str, dataset_record_ids: list[str]) -> int:
        """
        Delete records from an evaluation dataset.

        Args:
            dataset_id: The ID of the dataset.
            dataset_record_ids: List of record IDs to delete.

        Returns:
            The number of records deleted.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_dataset_accessible(session, dataset_id)

            deleted_count = (
                session
                .query(SqlEvaluationDatasetRecord)
                .filter(
                    SqlEvaluationDatasetRecord.dataset_id == dataset_id,
                    SqlEvaluationDatasetRecord.dataset_record_id.in_(dataset_record_ids),
                )
                .delete(synchronize_session=False)
            )

            if deleted_count == 0:
                _logger.warning(
                    f"No records found to delete for dataset {dataset_id}. "
                    "Records may have already been deleted or never existed."
                )
                return 0

            dataset = (
                self
                ._get_query(session, SqlEvaluationDataset)
                .filter(SqlEvaluationDataset.dataset_id == dataset_id)
                .first()
            )
            if dataset:
                profile = json.loads(dataset.profile) if dataset.profile else {}
                new_count = max(0, profile.get("num_records", 0) - deleted_count)
                dataset.profile = json.dumps({"num_records": new_count} if new_count > 0 else None)
                # Refresh the digest so runs logged after the deletion don't reuse the
                # dataset input entry recorded for the previous contents.
                current_time = get_current_time_millis()
                dataset.last_update_time = current_time
                dataset.digest = self._compute_dataset_digest(dataset.name, current_time)

            return deleted_count

    def get_dataset_experiment_ids(self, dataset_id: str) -> list[str]:
        """
        Get experiment IDs associated with an evaluation dataset.
        This method is used for lazy loading of experiment_ids in the EvaluationDataset entity.

        Args:
            dataset_id: The ID of the dataset.

        Returns:
            List of experiment IDs associated with the dataset.
        """
        experiment_ids = self.search_entities_by_source(
            source_ids=dataset_id,
            source_type=EntityAssociationType.EVALUATION_DATASET,
            destination_type=EntityAssociationType.EXPERIMENT,
        )

        return experiment_ids.to_list()

    def set_dataset_tags(self, dataset_id: str, tags: dict[str, Any]) -> None:
        """
        Update tags for an evaluation dataset.
        This implements an upsert operation - existing tags are merged with new tags.

        Args:
            dataset_id: The ID of the dataset to update.
            tags: Dictionary of tags to update.

        Raises:
            MlflowException: If the dataset doesn't exist.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            # NB: Checking that the dataset exists within this API avoids
            # very confusing error messages regarding foreign key constraint
            # violations that are different for various RDBMS backends and
            # a generic error message regarding existence of a dependent key.
            # Use .first() instead of .exists() for MSSQL compatibility
            dataset = self._dataset_query(session).filter_by(dataset_id=dataset_id).first()

            if not dataset:
                raise MlflowException(
                    f"Could not find evaluation dataset with ID {dataset_id}",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            for key, value in tags.items():
                if value is not None:
                    existing_tag = (
                        session
                        .query(SqlEvaluationDatasetTag)
                        .filter_by(dataset_id=dataset_id, key=key)
                        .first()
                    )
                    if existing_tag:
                        existing_tag.value = str(value)
                    else:
                        new_tag = SqlEvaluationDatasetTag(
                            dataset_id=dataset_id,
                            key=key,
                            value=str(value),
                        )
                        session.add(new_tag)

    #######################################################################################
    # Below are legacy V2 Tracing APIs. DO NOT USE. Use the V3 APIs instead.
    #######################################################################################
    def deprecated_start_trace_v2(
        self,
        experiment_id: str,
        timestamp_ms: int,
        request_metadata: dict[str, str],
        tags: dict[str, str],
    ) -> TraceInfoV2:
        """
        DEPRECATED. DO NOT USE.

        Create an initial TraceInfo object in the database.

        Args:
            experiment_id: String id of the experiment for this run.
            timestamp_ms: Start time of the trace, in milliseconds since the UNIX epoch.
            request_metadata: Metadata of the trace.
            tags: Tags of the trace.

        Returns:
            The created TraceInfo object.
        """
        trace_name = validate_trace_name(tags.get(TraceTagKey.TRACE_NAME))
        with self.ManagedSessionMaker(read_only=False) as session:
            experiment = self.get_experiment(experiment_id)
            self._check_experiment_is_active(experiment)

            request_id = generate_request_id_v2()
            request_metadata = dict(request_metadata)
            trace_info = SqlTraceInfo(
                request_id=request_id,
                experiment_id=experiment_id,
                timestamp_ms=timestamp_ms,
                execution_time_ms=None,
                status=TraceStatus.IN_PROGRESS,
                trace_name=trace_name,
                **analytics_columns_from_metadata(request_metadata),
            )

            trace_info.tags = [
                SqlTraceTag(key=k, value=v)
                for k, v in tags.items()
                if k != TraceTagKey.TRACE_NAME and k not in LINKED_SKILL_TRACE_TAGS
            ]
            trace_info.tags.append(self._get_trace_artifact_location_tag(experiment, request_id))

            for key in PROMOTED_TRACE_METADATA_KEYS:
                request_metadata.pop(key, None)

            # Emit metadata rows in sorted key order to keep PK-index lock acquisition
            # consistent with the other trace-metadata writers and avoid deadlocks (#24332).
            trace_info.request_metadata = [
                SqlTraceMetadata(key=k, value=v) for k, v in sorted(request_metadata.items())
            ]
            enqueue_rollup_rebuilds(
                session,
                RollupFamily.TRACE_METRIC,
                int(experiment_id),
                [timestamp_ms],
            )
            session.add(trace_info)

            return TraceInfoV2.from_v3(trace_info.to_mlflow_entity())

    def deprecated_end_trace_v2(
        self,
        request_id: str,
        timestamp_ms: int,
        status: TraceStatus,
        request_metadata: dict[str, str],
        tags: dict[str, str],
    ) -> TraceInfoV2:
        """
        DEPRECATED. DO NOT USE.

        Update the TraceInfo object in the database with the completed trace info.

        Args:
            request_id: Unique string identifier of the trace.
            timestamp_ms: End time of the trace, in milliseconds. The execution time field
                in the TraceInfo will be calculated by subtracting the start time from this.
            status: Status of the trace.
            request_metadata: Metadata of the trace. This will be merged with the existing
                metadata logged during the start_trace call.
            tags: Tags of the trace. This will be merged with the existing tags logged
                during the start_trace or set_trace_tag calls.

        Returns:
            The updated TraceInfo object.
        """
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_trace_info = self._get_sql_trace_info(session, request_id)
            trace_start_time_ms = sql_trace_info.timestamp_ms
            enqueue_rollup_rebuilds(
                session,
                RollupFamily.TRACE_METRIC,
                int(sql_trace_info.experiment_id),
                [trace_start_time_ms],
            )
            execution_time_ms = timestamp_ms - trace_start_time_ms
            sql_trace_info.execution_time_ms = execution_time_ms
            sql_trace_info.status = status
            request_metadata = dict(request_metadata)
            analytics_columns = analytics_columns_from_metadata(request_metadata)
            for column, value in analytics_columns.items():
                setattr(sql_trace_info, column, value)
            for key in PROMOTED_TRACE_METADATA_KEYS:
                request_metadata.pop(key, None)

            tags = dict(tags)
            if TraceTagKey.TRACE_NAME in tags:
                sql_trace_info.trace_name = validate_trace_name(tags.pop(TraceTagKey.TRACE_NAME))
            session.merge(sql_trace_info)
            # Merge metadata in sorted key order so concurrent writers acquire the
            # trace_request_metadata PK-index locks in a consistent order and cannot
            # deadlock.
            for k, v in sorted(request_metadata.items()):
                session.merge(SqlTraceMetadata(request_id=request_id, key=k, value=v))
            for k, v in tags.items():
                if k not in LINKED_SKILL_TRACE_TAGS:
                    session.merge(SqlTraceTag(request_id=request_id, key=k, value=v))
            return TraceInfoV2.from_v3(sql_trace_info.to_mlflow_entity())

    def add_dataset_to_experiments(
        self, dataset_id: str, experiment_ids: list[str]
    ) -> EvaluationDataset:
        """
        Add a dataset to additional experiments.
        """
        from mlflow.entities.entity_type import EntityAssociationType

        with self.ManagedSessionMaker(read_only=False) as session:
            dataset = self._dataset_query(session).filter_by(dataset_id=dataset_id).first()
            if not dataset:
                raise MlflowException(
                    f"Dataset '{dataset_id}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            # ``SqlExperiment.experiment_id`` is an INTEGER column but REST callers
            # pass string IDs. psycopg2 sent them as untyped literals PostgreSQL
            # would coerce; psycopg v3 binds them as typed VARCHAR and PostgreSQL
            # rejects the comparison ("operator does not exist:
            # integer = character varying"). Coerce with the same error contract
            # as ``_get_experiment``/``list_scorers_across_experiments``.
            try:
                experiment_ids_int = [int(exp_id) for exp_id in experiment_ids]
            except (ValueError, TypeError):
                raise MlflowException(
                    "Invalid experiment IDs: experiment IDs must be valid integers.",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            # Canonical string form, derived from the coerced integers, so a
            # non-canonical input id (e.g. "007", " 5 ", "+5") is compared
            # consistently with the query above instead of against its raw form.
            experiment_ids_canonical = [str(exp_id) for exp_id in experiment_ids_int]

            accessible_exp_ids = (
                {
                    str(row[0])
                    for row in self
                    ._get_query(session, SqlExperiment)
                    .filter(SqlExperiment.experiment_id.in_(experiment_ids_int))
                    .with_entities(SqlExperiment.experiment_id)
                    .all()
                }
                if experiment_ids_int
                else set()
            )

            for exp_id in experiment_ids_canonical:
                if exp_id not in accessible_exp_ids:
                    raise MlflowException(
                        f"No Experiment with id={exp_id}",
                        error_code=RESOURCE_DOES_NOT_EXIST,
                    )

            existing_associations = (
                session
                .query(SqlEntityAssociation)
                .filter(
                    SqlEntityAssociation.source_id == dataset_id,
                    SqlEntityAssociation.source_type == EntityAssociationType.EVALUATION_DATASET,
                    SqlEntityAssociation.destination_id.in_(experiment_ids_canonical),
                    SqlEntityAssociation.destination_type == EntityAssociationType.EXPERIMENT,
                )
                .all()
            )

            existing_exp_ids = {assoc.destination_id for assoc in existing_associations}

            new_associations = [
                SqlEntityAssociation(
                    association_id=uuid.uuid4().hex,
                    source_id=dataset_id,
                    source_type=EntityAssociationType.EVALUATION_DATASET,
                    destination_id=exp_id,
                    destination_type=EntityAssociationType.EXPERIMENT,
                )
                for exp_id in experiment_ids_canonical
                if exp_id not in existing_exp_ids
            ]

            if new_associations:
                session.bulk_save_objects(new_associations)

            dataset.last_update_time = get_current_time_millis()
            session.commit()

            return dataset.to_mlflow_entity()

    def remove_dataset_from_experiments(
        self, dataset_id: str, experiment_ids: list[str]
    ) -> EvaluationDataset:
        """
        Remove a dataset from experiments (idempotent).
        """
        from mlflow.entities.entity_type import EntityAssociationType

        with self.ManagedSessionMaker(read_only=False) as session:
            dataset = self._dataset_query(session).filter_by(dataset_id=dataset_id).first()
            if not dataset:
                raise MlflowException(
                    f"Dataset '{dataset_id}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            existing_associations = (
                session
                .query(SqlEntityAssociation)
                .filter(
                    SqlEntityAssociation.source_id == dataset_id,
                    SqlEntityAssociation.source_type == EntityAssociationType.EVALUATION_DATASET,
                    SqlEntityAssociation.destination_id.in_([
                        str(exp_id) for exp_id in experiment_ids
                    ]),
                    SqlEntityAssociation.destination_type == EntityAssociationType.EXPERIMENT,
                )
                .all()
            )

            existing_exp_ids = {assoc.destination_id for assoc in existing_associations}

            for exp_id in experiment_ids:
                if str(exp_id) not in existing_exp_ids:
                    _logger.warning(
                        f"Dataset '{dataset_id}' was not associated with experiment '{exp_id}'"
                    )

            if existing_exp_ids:
                session.query(SqlEntityAssociation).filter(
                    SqlEntityAssociation.source_id == dataset_id,
                    SqlEntityAssociation.source_type == EntityAssociationType.EVALUATION_DATASET,
                    SqlEntityAssociation.destination_id.in_(list(existing_exp_ids)),
                    SqlEntityAssociation.destination_type == EntityAssociationType.EXPERIMENT,
                ).delete(synchronize_session=False)

                dataset.last_update_time = get_current_time_millis()

            session.commit()

            return dataset.to_mlflow_entity()

    # ===================================================================================
    # Issue Methods
    # ===================================================================================

    def create_issue(
        self,
        experiment_id: str,
        name: str,
        description: str,
        status: IssueStatus = IssueStatus.PENDING,
        severity: IssueSeverity | None = None,
        root_causes: list[str] | None = None,
        source_run_id: str | None = None,
        categories: list[str] | None = None,
        created_by: str | None = None,
        *,
        issue_id: str | None = None,
        last_seen_timestamp: int | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Issue:
        """
        Create a new issue in the database.

        Args:
            experiment_id: The experiment ID.
            name: Short descriptive name for the issue.
            description: Detailed description of the issue.
            status: Issue status. Defaults to IssueStatus.PENDING.
            severity: Optional severity level indicator.
            root_causes: Optional list of root cause analyses.
            source_run_id: Optional run ID that discovered this issue.
            categories: Optional list of categories for the issue.
            created_by: Optional identifier for who created this issue.
            issue_id: Optional iss-* ID (at most 36 characters); reuse returns a conflict.
            last_seen_timestamp: Latest observation in milliseconds; defaults to creation time.
            metadata: String metadata map (at most 100 entries).

        Returns:
            The created Issue entity.
        """
        validate_issue_fields(
            name=name,
            status=status,
            severity=severity,
            categories=categories,
            metadata=metadata,
            last_seen_timestamp=last_seen_timestamp,
            issue_id=issue_id,
            created_by=created_by,
        )
        status = IssueStatus(status)
        severity = IssueSeverity(severity) if severity is not None else None
        with self.ManagedSessionMaker(read_only=False) as session:
            # Verify experiment exists
            self._get_experiment(session, experiment_id, ViewType.ACTIVE_ONLY)

            # Generate issue ID
            issue_id = issue_id or f"iss-{uuid.uuid4().hex}"
            if self._get_query(session, SqlIssue).filter(SqlIssue.issue_id == issue_id).first():
                raise MlflowException("Issue ID already exists", RESOURCE_ALREADY_EXISTS)
            if source_run_id is not None:
                source_run = self._get_run(session, source_run_id)
                if str(source_run.experiment_id) != str(experiment_id):
                    raise MlflowException.invalid_parameter_value(
                        "Source run must belong to the Issue experiment"
                    )

            # Get current timestamp
            current_time = get_current_time_millis()

            # Serialize root_causes and categories to JSON
            root_causes_json = json.dumps(root_causes) if root_causes else None
            categories_json = json.dumps(categories) if categories else None

            # Create SqlIssue record
            sql_issue = SqlIssue(
                issue_id=issue_id,
                experiment_id=_parse_experiment_id(experiment_id),
                name=name,
                description=description,
                status=status.value,
                severity=severity.value if severity else None,
                root_causes=root_causes_json,
                source_run_id=source_run_id,
                categories=categories_json,
                created_timestamp=current_time,
                last_updated_timestamp=current_time,
                created_by=created_by,
                last_seen_timestamp=last_seen_timestamp
                if last_seen_timestamp is not None
                else current_time,
                last_updated_by=created_by,
                issue_metadata=json.dumps(metadata) if metadata else None,
                issue_categories=[
                    SqlIssueCategory(category=category, category_hash=category_hash)
                    for category_hash, category in {
                        issue_category_hash(category): category for category in categories or []
                    }.items()
                ],
            )

            session.add(sql_issue)
            try:
                session.flush()
            except IntegrityError as e:
                if any(
                    term in str(e.orig).lower() for term in ("unique", "duplicate", "primary key")
                ):
                    raise MlflowException("Issue ID already exists", RESOURCE_ALREADY_EXISTS) from e
                raise

            # Return Issue entity
            return sql_issue.to_mlflow_entity()

    def get_issue(self, issue_id: str) -> Issue:
        """
        Get an issue by ID.

        Args:
            issue_id: The issue ID to fetch.

        Returns:
            The Issue entity.
        """
        with self.ManagedSessionMaker() as session:
            sql_issue = (
                self._get_query(session, SqlIssue).filter(SqlIssue.issue_id == issue_id).first()
            )
            if not sql_issue:
                raise MlflowException(
                    f"Issue with ID '{issue_id}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            return sql_issue.to_mlflow_entity()

    @record_usage_event(UpdateIssueEvent)
    def update_issue(
        self,
        issue_id: str,
        status: IssueStatus | None = None,
        name: str | None = None,
        description: str | None = None,
        severity: IssueSeverity | None = None,
        *,
        categories: list[str] | None = None,
        last_seen_timestamp: int | None = None,
        last_updated_by: str | None = None,
        metadata: dict[str, str] | None = None,
        delete_metadata_keys: list[str] | None = None,
    ) -> Issue:
        """
        Update an existing issue.

        Args:
            issue_id: The ID of the issue to update.
            status: Optional new status.
            name: Optional new name for the issue.
            description: Optional new description.
            severity: Optional new severity level.
            categories: Replacement categories; [] clears them and None leaves them unchanged.
            last_seen_timestamp: Latest observation in milliseconds; never moves backwards.
            last_updated_by: Update actor, overridden by the authenticated HTTP user when available.
            metadata: Entries to merge with existing metadata.
            delete_metadata_keys: Metadata keys to remove; cannot overlap metadata updates.

        Returns:
            The updated Issue entity.
        """
        validate_issue_fields(
            name=name,
            status=status,
            severity=severity,
            categories=categories,
            metadata=metadata,
            last_seen_timestamp=last_seen_timestamp,
            delete_metadata_keys=delete_metadata_keys,
            last_updated_by=last_updated_by,
        )
        with self.ManagedSessionMaker(read_only=False) as session:
            if self.db_type == SQLITE:
                # SQLite ignores FOR UPDATE. Start a write transaction before reading maps so
                # concurrent per-key patches cannot overwrite each other's unrelated entries.
                # If the workspace-scoped query misses, the same scoped read below raises before
                # applying any changes.
                scoped_ids = (
                    self
                    ._get_query(session, SqlIssue)
                    .filter(SqlIssue.issue_id == issue_id)
                    .with_entities(SqlIssue.issue_id)
                )
                session.execute(
                    sqlalchemy
                    .update(SqlIssue)
                    .where(SqlIssue.issue_id.in_(scoped_ids))
                    .values(last_updated_timestamp=SqlIssue.last_updated_timestamp)
                    .execution_options(synchronize_session=False)
                )
            # Fetch the existing issue
            sql_issue = (
                self
                ._get_query(session, SqlIssue)
                .filter(SqlIssue.issue_id == issue_id)
                .with_hint(SqlIssue, "WITH (UPDLOCK, ROWLOCK)", dialect_name="mssql")
                .with_for_update(of=SqlIssue)
                .first()
            )
            if not sql_issue:
                raise MlflowException(
                    f"Issue with ID '{issue_id}' not found",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            # Update fields if provided
            if status is not None:
                sql_issue.status = IssueStatus(status).value
            if name is not None:
                sql_issue.name = name
            if description is not None:
                sql_issue.description = description
            if severity is not None:
                sql_issue.severity = IssueSeverity(severity).value

            if categories is not None:
                sql_issue.categories = (
                    json.dumps(list(dict.fromkeys(categories))) if categories else None
                )
                # Keep searchable categories and the legacy JSON representation in one transaction.
                existing = {entry.category_hash: entry for entry in sql_issue.issue_categories}
                indexed_categories = []
                for category_hash, category in {
                    issue_category_hash(category): category for category in categories
                }.items():
                    entry = existing.get(category_hash) or SqlIssueCategory(
                        category_hash=category_hash
                    )
                    entry.category = category
                    indexed_categories.append(entry)
                sql_issue.issue_categories = indexed_categories
            if last_seen_timestamp is not None:
                sql_issue.last_seen_timestamp = max(
                    sql_issue.last_seen_timestamp
                    if sql_issue.last_seen_timestamp is not None
                    else sql_issue.created_timestamp,
                    last_seen_timestamp,
                )
            if last_updated_by is not None:
                sql_issue.last_updated_by = last_updated_by
            if metadata is not None or delete_metadata_keys:
                merged = json.loads(sql_issue.issue_metadata) if sql_issue.issue_metadata else {}
                merged.update(metadata or {})
                for key in delete_metadata_keys or []:
                    merged.pop(key, None)
                validate_issue_fields(metadata=merged)
                sql_issue.issue_metadata = json.dumps(merged)
            # Update last_updated_timestamp
            sql_issue.last_updated_timestamp = get_current_time_millis()

            session.flush()

            return sql_issue.to_mlflow_entity()

    def search_issues(
        self,
        experiment_id: str | None = None,
        filter_string: str | None = None,
        max_results: int | None = None,
        page_token: str | None = None,
        include_trace_count: bool = False,
        *,
        name: str | None = None,
        statuses: list[str] | None = None,
        severities: list[str] | None = None,
        categories: list[str] | None = None,
        order_by: list[str] | None = None,
        include_total_count: bool = False,
        view: Literal["basic", "full"] | None = None,
    ) -> PagedList[Issue]:
        """
        Search for issues matching the given filters.

        Args:
            experiment_id: Optional experiment ID to filter by.
            filter_string: Optional filter string for advanced filtering.
                Supported filters: status, source_run_id
                Supported comparators: =, !=
                Examples:
                    - "status = 'resolved'"
                    - "source_run_id = 'run123'"
                    - "status = 'pending' AND source_run_id != 'run456'"
            max_results: Maximum number of results to return.
            page_token: Token for pagination.
            include_trace_count: Whether to include the count of traces impacted by each issue.
            name: Case-insensitive literal substring of the name (not a wildcard pattern).
            statuses: Accepted status values, ORed within the list.
            severities: Accepted severity values, ORed within the list.
            categories: Match any category, ignoring case and surrounding whitespace.
                Different filter fields are ANDed.
            order_by: Field and optional ASC/DESC; supports name, status, severity and timestamps.
                Issue ID breaks ties. Explicit ordering uses a cursor over the last row's sort
                values, so inserts or removals before it do not shift subsequent pages.
                This is a live list, not a snapshot: edits to sort/filter fields can move rows
                across the cursor. Omit to retain the legacy severity/count/creation ordering.
            include_total_count: Return the matching count before pagination in total_count.
            view: "basic" returns an empty description and omits root_causes and metadata.
                The default is "full".

        Returns:
            A PagedList of Issue entities.
        """
        self._validate_max_results_param(max_results, allow_null=True)
        if max_results is None:
            max_results = SEARCH_ISSUES_DEFAULT_MAX_RESULTS

        validate_issue_search(name, statuses, severities, order_by)
        validate_issue_fields(categories=categories)
        for value in statuses or []:
            validate_issue_fields(status=value)
        for value in severities or []:
            validate_issue_fields(severity=value)
        if view not in (None, "basic", "full"):
            raise MlflowException.invalid_parameter_value("view must be basic or full")
        enhanced = (
            any(
                value is not None
                for value in (name, statuses, severities, categories, order_by, view)
            )
            or include_total_count
        )
        fingerprint = issue_query_fingerprint(
            workspace=get_request_workspace(),
            experiment_id=experiment_id,
            filter_string=filter_string,
            name=name,
            statuses=sorted(set(statuses or [])),
            severities=sorted(set(severities or [])),
            categories=sorted({issue_category_hash(category) for category in categories or []}),
            order_by=order_by or [],
            include_trace_count=include_trace_count,
            include_total_count=include_total_count,
            view=view,
        )
        with self.ManagedSessionMaker() as session:
            position = issue_page_position(page_token, fingerprint, allow_legacy=not enhanced)

            query = self._get_query(session, SqlIssue)

            if include_trace_count:
                # A correlated subquery avoids GROUP BY, which SQL Server rejects unless every
                # selected column is grouped (it ignores primary-key functional dependency).
                trace_count_label = (
                    select(func.count(func.distinct(SqlAssessments.trace_id)))
                    .where(
                        SqlAssessments.name == SqlIssue.issue_id,
                        SqlAssessments.assessment_type == "issue",
                    )
                    .scalar_subquery()
                    .label("trace_count")
                )
                query = query.add_columns(trace_count_label)

            if experiment_id is not None:
                query = query.filter(SqlIssue.experiment_id == _parse_experiment_id(experiment_id))

            if filter_string:
                parsed_filters = SearchIssuesUtils.parse_search_filter(filter_string)
                filter_clauses = _get_search_issues_filter_clauses(
                    parsed_filters, self._get_dialect()
                )
                query = query.filter(*filter_clauses)

            if name is not None:
                escaped = name.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
                if self.db_type == MSSQL:
                    escaped = escaped.replace("[", "\\[")
                query = query.filter(SqlIssue.name.ilike(f"%{escaped}%", escape="\\"))
            if statuses:
                query = query.filter(SqlIssue.status.in_(statuses))
            if severities:
                query = query.filter(SqlIssue.severity.in_(severities))
            if categories:
                query = query.filter(
                    exists().where(
                        SqlIssueCategory.issue_id == SqlIssue.issue_id,
                        SqlIssueCategory.category_hash.in_([
                            issue_category_hash(category) for category in categories
                        ]),
                    )
                )
            total_count = query.count() if include_total_count else None

            # IssueSeverity enum is ordered from lowest to highest severity
            severity_priorities = {severity.value: severity._rank for severity in IssueSeverity}
            severity_order = case(
                severity_priorities,
                value=SqlIssue.severity,
                else_=-1,
            )

            order_clauses = [severity_order.desc()]
            if include_trace_count:
                order_clauses.append(trace_count_label.desc())
            order_clauses.extend([
                SqlIssue.created_timestamp.desc(),
                SqlIssue.issue_id.desc(),
            ])
            sort_columns = []
            if order_by:
                sortable = {
                    "name": func.lower(SqlIssue.name),
                    "status": case(
                        {"pending": 0, "rejected": 1, "resolved": 2}, value=SqlIssue.status, else_=3
                    ),
                    "severity": severity_order,
                    "created_timestamp": SqlIssue.created_timestamp,
                    "last_updated_timestamp": SqlIssue.last_updated_timestamp,
                    "last_seen_timestamp": func.coalesce(
                        SqlIssue.last_seen_timestamp, SqlIssue.created_timestamp
                    ),
                }
                order_clauses = []
                for order in order_by:
                    parts = order.split()
                    if (
                        not 1 <= len(parts) <= 2
                        or parts[0] not in sortable
                        or (len(parts) == 2 and parts[1].upper() not in ("ASC", "DESC"))
                    ):
                        raise MlflowException.invalid_parameter_value(
                            f"Invalid issue order_by: {order!r}"
                        )
                    column = sortable[parts[0]]
                    descending = len(parts) == 2 and parts[1].upper() == "DESC"
                    sort_columns.append((column, descending))
                sort_columns.append((SqlIssue.issue_id, True))
                order_clauses = [
                    column.desc() if descending else column.asc()
                    for column, descending in sort_columns
                ]
            if position.values is not None:
                value_types = [
                    str if order.split()[0] == "name" else int for order in order_by or []
                ] + [str]
                if (
                    not sort_columns
                    or len(position.values) != len(value_types)
                    or any(
                        type(value) is not expected
                        for value, expected in zip(position.values, value_types)
                    )
                ):
                    raise MlflowException.invalid_parameter_value("Invalid issue page token")
                equal_prefix = []
                after_cursor = []
                for (column, descending), value in zip(sort_columns, position.values):
                    after_cursor.append(
                        and_(*equal_prefix, column < value if descending else column > value)
                    )
                    equal_prefix.append(column == value)
                query = query.filter(or_(*after_cursor))
            if sort_columns:
                # Read the effective keys from SQL (including LOWER/COALESCE/CASE), not from
                # the entity or the anchor row on a later request; the anchor may be deleted.
                query = query.add_columns(*(column for column, _ in sort_columns))
            query = query.order_by(*order_clauses)
            if view == "basic":
                query = query.options(
                    defer(SqlIssue.description),
                    defer(SqlIssue.root_causes),
                    defer(SqlIssue.issue_metadata),
                )

            query = query.offset(position.offset).limit(max_results + 1)

            results = query.all()
            has_next_page = len(results) > max_results
            next_token = None
            if has_next_page:
                if sort_columns:
                    next_token = issue_keyset_token(
                        list(results[max_results - 1][-len(sort_columns) :]), fingerprint
                    )
                elif enhanced:
                    next_token = issue_page_token(position.offset + max_results, fingerprint)
                else:
                    next_token = SearchTraceUtils.create_page_token(position.offset + max_results)
            if sort_columns:
                # Sort keys follow the optional trace count: (SqlIssue, trace_count, *sort_keys)
                # when requested, otherwise (SqlIssue, *sort_keys).
                results = [(row[0], row[1]) if include_trace_count else row[0] for row in results]

            if include_trace_count:
                issues = [
                    sql_issue.to_mlflow_entity(trace_count=trace_count, basic=view == "basic")
                    for sql_issue, trace_count in results[:max_results]
                ]
            else:
                issues = [
                    sql_issue.to_mlflow_entity(basic=view == "basic")
                    for sql_issue in results[:max_results]
                ]

            return PagedList(issues, token=next_token, total_count=total_count)

    # ===================================================================================
    # Helper Methods for Secrets & Endpoints
    # ===================================================================================

    def _get_entity_or_raise(
        self,
        session: Session,
        model_class: type[_T],
        filters: dict[str, Any],
        entity_name: str,
    ) -> _T:
        """
        Get entity or raise RESOURCE_DOES_NOT_EXIST with descriptive message.

        Args:
            session: Database session.
            model_class: SQLAlchemy model class (e.g., SqlExperiment, SqlRun).
            filters: Dict of filter conditions (e.g., {"experiment_id": "123"}).
            entity_name: Human-readable entity name for error message (e.g., "Experiment").

        Returns:
            The entity object.

        Raises:
            MlflowException: If entity not found (RESOURCE_DOES_NOT_EXIST).
        """
        obj = self._get_query(session, model_class).filter_by(**filters).first()
        if not obj:
            filter_str = ", ".join(f"{k}='{v}'" for k, v in filters.items())
            raise MlflowException(
                f"{entity_name} not found ({filter_str})",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return obj

    def resolve_endpoint_in_scorer(self, scorer_version: ScorerVersion) -> ScorerVersion:
        """
        Resolve gateway endpoint ID to name in a scorer version.

        If the scorer's model field contains a gateway endpoint ID (gateway:/{id}),
        resolves it to the endpoint name. If the endpoint has been deleted,
        sets the model to None.

        Args:
            scorer_version: The scorer version to resolve.

        Returns:
            A new ScorerVersion with the resolved endpoint name, or the original
            if no gateway endpoint is used.
        """
        serialized_data = json.loads(scorer_version._serialized_scorer)
        model = extract_model_from_serialized_scorer(serialized_data)

        if not is_gateway_model(model):
            return scorer_version

        endpoint_ref = extract_endpoint_ref(model)

        # Try to resolve endpoint ID to name
        try:
            endpoint = self.get_gateway_endpoint(endpoint_id=endpoint_ref)
            new_model = build_gateway_model(endpoint.name)
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                raise
            # Endpoint was deleted, set model to null
            new_model = None

        serialized_data = update_model_in_serialized_scorer(serialized_data, new_model)

        return ScorerVersion(
            experiment_id=scorer_version.experiment_id,
            scorer_id=scorer_version.scorer_id,
            scorer_version=scorer_version.scorer_version,
            scorer_name=scorer_version.scorer_name,
            serialized_scorer=json.dumps(serialized_data),
            creation_time=scorer_version.creation_time,
        )

    def _batch_resolve_endpoint_in_serialized_scorers(
        self, serialized_scorers: list[str]
    ) -> list[str]:
        """
        Batch resolve gateway endpoint IDs to names in serialized scorer strings.

        Efficiently resolves endpoint IDs by fetching all endpoints once (lazily)
        and building an ID-to-name map, rather than making individual lookups.

        Args:
            serialized_scorers: List of serialized scorer JSON strings.

        Returns:
            List of serialized scorer JSON strings with resolved endpoint names.
        """
        resolved = []
        id_to_name: dict[str, str] = {}

        for serialized in serialized_scorers:
            serialized_data = json.loads(serialized)
            model = extract_model_from_serialized_scorer(serialized_data)

            if is_gateway_model(model):
                # Lazy load endpoints on first gateway model encountered
                if not id_to_name:
                    all_endpoints = self.list_gateway_endpoints()
                    id_to_name = {ep.endpoint_id: ep.name for ep in all_endpoints}

                endpoint_id = extract_endpoint_ref(model)
                endpoint_name = id_to_name.get(endpoint_id)
                new_model = build_gateway_model(endpoint_name) if endpoint_name else None
                serialized_data = update_model_in_serialized_scorer(serialized_data, new_model)

            resolved.append(json.dumps(serialized_data))

        return resolved

    def _batch_resolve_endpoints_in_scorer_versions(
        self, scorer_versions: list[ScorerVersion]
    ) -> list[ScorerVersion]:
        resolved = self._batch_resolve_endpoint_in_serialized_scorers([
            sv._serialized_scorer for sv in scorer_versions
        ])
        return [
            ScorerVersion(
                experiment_id=sv.experiment_id,
                scorer_id=sv.scorer_id,
                scorer_version=sv.scorer_version,
                scorer_name=sv.scorer_name,
                serialized_scorer=serialized,
                creation_time=sv.creation_time,
            )
            for sv, serialized in zip(scorer_versions, resolved, strict=True)
        ]

    def _cleanup_endpoint_bindings(self, session, resource_type: str, resource_id: str):
        """
        Delete all endpoint bindings for a resource.

        This should be called before deleting any resource that may have endpoint bindings
        to ensure orphaned bindings are cleaned up.

        Args:
            session: Database session.
            resource_type: Type of resource (e.g., "scorer", "experiment").
            resource_id: ID of the resource being deleted.
        """
        self._filter_endpoint_binding_query(
            session,
            session.query(SqlGatewayEndpointBinding).filter_by(
                resource_type=resource_type, resource_id=resource_id
            ),
        ).delete(synchronize_session=False)

    def _get_decrypted_secret(self, secret_id: str) -> dict[str, Any]:
        """
        Get decrypted secret value by ID.

        This is a privileged operation that decrypts a secret stored in the database.
        It should only be called server-side and never exposed to clients.

        Args:
            secret_id: ID of the secret to decrypt.

        Returns:
            Decrypted secret value as a dict.
        """
        with self.ManagedSessionMaker() as session:
            sql_secret = self._get_entity_or_raise(
                session,
                SqlGatewaySecret,
                {"secret_id": secret_id},
                "GatewaySecret",
            )

            kek_manager = KEKManager()
            return _decrypt_secret(
                encrypted_value=sql_secret.encrypted_value,
                wrapped_dek=sql_secret.wrapped_dek,
                kek_manager=kek_manager,
                secret_id=sql_secret.secret_id,
                secret_name=sql_secret.secret_name,
            )

    # ------------------------------------------------------------------
    # Label schemas: see mlflow/genai/label_schemas/ for the entity
    # dataclasses and validation rules.
    # ------------------------------------------------------------------

    def _label_schema_query(self, session):
        return self._get_query(session, SqlLabelSchema)

    def _validate_experiment_exists(self, session, experiment_id):
        # Use the canonical helper so we get lifecycle filtering (label
        # schemas can't be created against soft-deleted experiments) and
        # consistent INVALID_PARAMETER_VALUE on non-integer IDs.
        self._get_experiment(session, experiment_id, ViewType.ACTIVE_ONLY)

    def create_label_schema(
        self,
        experiment_id,
        *,
        name,
        type,
        input,
        instruction=None,
        enable_comment=False,
    ):
        from mlflow.genai.label_schemas.label_schemas import LabelSchema, LabelSchemaType
        from mlflow.genai.label_schemas.validation import validate_schema_for_create

        validate_schema_for_create(
            name=name,
            type=type,
            input=input,
            instruction=instruction,
            enable_comment=enable_comment,
        )

        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_experiment_exists(session, experiment_id)

            existing = (
                self
                ._label_schema_query(session)
                .filter(
                    SqlLabelSchema.experiment_id == int(experiment_id),
                    SqlLabelSchema.name == name,
                )
                .one_or_none()
            )
            if existing is not None:
                raise MlflowException(
                    f"Label schema with name '{name}' already exists for experiment "
                    f"'{experiment_id}'.",
                    error_code=RESOURCE_ALREADY_EXISTS,
                )

            schema_id = f"{SqlLabelSchema.LABEL_SCHEMA_ID_PREFIX}{uuid.uuid4().hex}"
            entity = LabelSchema(
                schema_id=schema_id,
                experiment_id=str(experiment_id),
                name=name,
                type=LabelSchemaType(str(type)),
                input=input,
                instruction=instruction,
                enable_comment=enable_comment,
            )
            sql_schema = SqlLabelSchema.from_mlflow_entity(entity)
            session.add(sql_schema)
            try:
                session.flush()
            except IntegrityError as e:
                # Race: another transaction inserted (experiment_id, name) between
                # the pre-check and the flush. Surface the expected MLflow error
                # code instead of the raw SQLAlchemy exception.
                raise MlflowException(
                    f"Label schema with name '{name}' already exists for experiment "
                    f"'{experiment_id}'.",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return sql_schema.to_mlflow_entity()

    def get_label_schema(self, schema_id):
        with self.ManagedSessionMaker() as session:
            sql_schema = (
                self
                ._label_schema_query(session)
                .filter(SqlLabelSchema.schema_id == schema_id)
                .one_or_none()
            )
            if sql_schema is None:
                raise MlflowException(
                    f"Label schema with id '{schema_id}' not found.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return sql_schema.to_mlflow_entity()

    def get_label_schema_by_name(self, experiment_id, name):
        with self.ManagedSessionMaker() as session:
            # Validate via the canonical helper so a non-integer experiment ID
            # raises INVALID_PARAMETER_VALUE (rather than a raw ValueError from
            # int(...)), matching the other experiment-scoped store methods.
            self._validate_experiment_exists(session, experiment_id)
            sql_schema = (
                self
                ._label_schema_query(session)
                .filter(
                    SqlLabelSchema.experiment_id == int(experiment_id),
                    SqlLabelSchema.name == name,
                )
                .one_or_none()
            )
            if sql_schema is None:
                raise MlflowException(
                    f"Label schema with name '{name}' not found for experiment '{experiment_id}'.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return sql_schema.to_mlflow_entity()

    def list_label_schemas(self, experiment_id, max_results=100, page_token=None):
        self._validate_max_results_param(max_results)
        offset = SearchUtils.parse_start_offset_from_page_token(page_token) if page_token else 0
        # Writable session: the protected default question is seeded lazily on
        # first access (see `_ensure_default_label_schema`), so a list may create
        # it. This is the SDK + REST chokepoint, so every experiment always has
        # at least one question regardless of how it's first reached.
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_experiment_exists(session, experiment_id)
            self._ensure_default_label_schema(session, experiment_id)

            results = (
                self
                ._label_schema_query(session)
                .filter(SqlLabelSchema.experiment_id == int(experiment_id))
                .order_by(SqlLabelSchema.created_time.desc(), SqlLabelSchema.schema_id.asc())
                .offset(offset)
                .limit(max_results + 1)
                .all()
            )

            next_token = None
            if len(results) > max_results:
                results = results[:max_results]
                next_token = SearchUtils.create_page_token(offset + max_results)

            entities = [r.to_mlflow_entity() for r in results]
            return PagedList(entities, next_token)

    def update_label_schema(
        self,
        schema_id,
        *,
        name=None,
        instruction=None,
        enable_comment=None,
        input=None,
    ):
        # Sparse update; ``type`` is immutable post-create and is not
        # accepted. Rename collisions are detected before the write.
        from mlflow.genai.label_schemas.validation import validate_schema_for_update

        with self.ManagedSessionMaker(read_only=False) as session:
            sql_schema = (
                self
                ._label_schema_query(session)
                .filter(SqlLabelSchema.schema_id == schema_id)
                .one_or_none()
            )
            if sql_schema is None:
                raise MlflowException(
                    f"Label schema with id '{schema_id}' not found.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            existing_entity = sql_schema.to_mlflow_entity()
            validate_schema_for_update(
                existing=existing_entity,
                name=name,
                instruction=instruction,
                enable_comment=enable_comment,
                input=input,
            )

            if name is not None and name != sql_schema.name:
                collision = (
                    self
                    ._label_schema_query(session)
                    .filter(
                        SqlLabelSchema.experiment_id == sql_schema.experiment_id,
                        SqlLabelSchema.name == name,
                        SqlLabelSchema.schema_id != schema_id,
                    )
                    .one_or_none()
                )
                if collision is not None:
                    raise MlflowException(
                        f"Label schema with name '{name}' already exists for experiment "
                        f"'{sql_schema.experiment_id}'.",
                        error_code=RESOURCE_ALREADY_EXISTS,
                    )
                sql_schema.name = name
            if instruction is not None:
                sql_schema.instruction = instruction
            if enable_comment is not None:
                sql_schema.enable_comment = enable_comment
            if input is not None:
                input_type, input_config = _input_to_dict(input)
                sql_schema.input_type = input_type
                sql_schema.input_config = input_config

            sql_schema.last_update_time = get_current_time_millis()
            try:
                session.flush()
            except IntegrityError as e:
                # Race: a concurrent create/rename claimed (experiment_id, name)
                # between the rename pre-check above and this flush. Surface the
                # expected error code instead of a raw SQLAlchemy exception, as
                # the create path does.
                raise MlflowException(
                    f"Label schema with name '{sql_schema.name}' already exists for "
                    f"experiment '{sql_schema.experiment_id}'.",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return sql_schema.to_mlflow_entity()

    def delete_label_schema(self, schema_id):
        # No-op when the schema doesn't exist. Assessments whose ``name``
        # matches this schema retain their data and render as free-form
        # values in the UI after deletion (soft reference).
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_schema = (
                self
                ._label_schema_query(session)
                .filter(SqlLabelSchema.schema_id == schema_id)
                .one_or_none()
            )
            if sql_schema is None:
                _logger.debug(f"Label schema with id '{schema_id}' not found; delete is a no-op.")
                return
            if sql_schema.is_default:
                raise MlflowException(
                    "The experiment's default question cannot be deleted.",
                    error_code=INVALID_PARAMETER_VALUE,
                )
            session.delete(sql_schema)

    def _ensure_default_label_schema(self, session, experiment_id):
        """Seed the experiment's protected default question if it's absent.

        The default question is a FEEDBACK free-text schema named
        ``DEFAULT_LABEL_SCHEMA_NAME``, marked ``is_default`` so it is undeletable
        and uneditable. It's created lazily from ``list_label_schemas`` (the SDK +
        REST chokepoint) so every experiment always presents at least one question
        on first access, without a dedicated endpoint. Idempotent: at most one row
        per experiment carries the reserved name.
        """
        from mlflow.genai.label_schemas.label_schemas import (
            InputText,
            LabelSchema,
            LabelSchemaType,
        )
        from mlflow.genai.label_schemas.validation import (
            DEFAULT_LABEL_SCHEMA_INSTRUCTION,
            DEFAULT_LABEL_SCHEMA_NAME,
        )

        # Key the idempotency check on the is_default flag (dialect-agnostic): a
        # name `==` is case-sensitive on some backends. A pre-existing user schema
        # literally named "Feedback" (only creatable before the reserved-name
        # rule) collides on the (experiment_id, name) unique constraint below, is
        # caught, and that experiment keeps its own "Feedback" with no separate
        # protected default — an accepted edge for already-created data.
        existing = (
            self
            ._label_schema_query(session)
            .filter(
                SqlLabelSchema.experiment_id == int(experiment_id),
                SqlLabelSchema.is_default == sqlalchemy.true(),
            )
            .first()
        )
        if existing is not None:
            return

        entity = LabelSchema(
            schema_id=f"{SqlLabelSchema.LABEL_SCHEMA_ID_PREFIX}{uuid.uuid4().hex}",
            experiment_id=str(experiment_id),
            name=DEFAULT_LABEL_SCHEMA_NAME,
            type=LabelSchemaType.FEEDBACK,
            input=InputText(),
            instruction=DEFAULT_LABEL_SCHEMA_INSTRUCTION,
            enable_comment=False,
            is_default=True,
        )
        try:
            # SAVEPOINT isolates this insert so a benign IntegrityError drops only
            # it, not the caller's transaction (same pattern as
            # add_items_to_review_queue). Two cases are safe to swallow: a
            # concurrent ensure won the (experiment_id, name) unique race (the
            # existing row is the default), or the experiment vanished concurrently
            # (a FK error, which the list's experiment validation then surfaces).
            with session.begin_nested():
                session.add(SqlLabelSchema.from_mlflow_entity(entity))
                session.flush()
        except IntegrityError:
            pass

    # ------------------------------------------------------------------
    # Review queues: see mlflow/genai/review_queues/ for the entity
    # dataclasses and validation rules. The parent `review_queues` table is
    # workspace-scoped via a join to `experiments` (`_review_queue_query`);
    # the three child tables are always reached through an already
    # workspace-validated `queue_id`, so they inherit that scope.
    # ------------------------------------------------------------------

    def _review_queue_query(self, session):
        return self._get_query(session, SqlReviewQueue)

    def _get_sql_review_queue(self, session, queue_id, *, for_update=False):
        """Fetch the workspace-scoped queue row or raise RESOURCE_DOES_NOT_EXIST.

        Pass ``for_update=True`` from mutating paths (attaching items, editing
        questions) to lock the queue row for the rest of the transaction. The
        question-freeze check reads the item count and then swaps the schema set;
        without the lock a concurrent attach could slip an item in between, leaving
        reviewers answering questions that were swapped out from under them. Taking
        the row lock serializes the editing and attaching paths against each other.
        """
        query = self._review_queue_query(session).filter(SqlReviewQueue.queue_id == queue_id)
        if for_update:
            query = query.with_for_update()
        sql_queue = query.one_or_none()
        if sql_queue is None:
            raise MlflowException(
                f"Review queue with id '{queue_id}' not found.",
                error_code=RESOURCE_DOES_NOT_EXIST,
            )
        return sql_queue

    def _load_users_by_queue(self, session, queue_ids):
        """Map queue_id -> ordered list of assigned users for the given queues."""
        users_by_queue = {queue_id: [] for queue_id in queue_ids}
        if not queue_ids:
            return users_by_queue
        rows = (
            session
            .query(SqlReviewQueueUser)
            .filter(SqlReviewQueueUser.queue_id.in_(queue_ids))
            .order_by(SqlReviewQueueUser.user_id.asc())
            .all()
        )
        for row in rows:
            users_by_queue[row.queue_id].append(row.user_id)
        return users_by_queue

    def _load_schema_ids_by_queue(self, session, queue_ids):
        """Map queue_id -> ordered list of attached schema ids for the queues."""
        schemas_by_queue = {queue_id: [] for queue_id in queue_ids}
        if not queue_ids:
            return schemas_by_queue
        rows = (
            session
            .query(SqlReviewQueueLabelSchema)
            .filter(SqlReviewQueueLabelSchema.queue_id.in_(queue_ids))
            .order_by(SqlReviewQueueLabelSchema.schema_id.asc())
            .all()
        )
        for row in rows:
            schemas_by_queue[row.queue_id].append(row.schema_id)
        return schemas_by_queue

    def _hydrate_review_queues(self, session, sql_queues):
        """Convert queue rows to entities, batch-loading their association sets."""
        queue_ids = [q.queue_id for q in sql_queues]
        users_by_queue = self._load_users_by_queue(session, queue_ids)
        schemas_by_queue = self._load_schema_ids_by_queue(session, queue_ids)
        return [
            q.to_mlflow_entity(
                users=users_by_queue[q.queue_id],
                schema_ids=schemas_by_queue[q.queue_id],
            )
            for q in sql_queues
        ]

    def _validate_schema_ids_exist(self, session, experiment_id, schema_ids):
        """Raise INVALID_PARAMETER_VALUE if any schema id isn't in the experiment.

        ``review_queue_label_schemas.schema_id`` is a soft reference (no foreign
        key), so the store validates both existence and same-experiment
        membership here, yielding a clear error rather than leaving a bad id to
        surface (or silently persist) at write time.
        """
        if not schema_ids:
            return
        found = (
            self
            ._label_schema_query(session)
            .filter(
                SqlLabelSchema.experiment_id == int(experiment_id),
                SqlLabelSchema.schema_id.in_(schema_ids),
            )
            .with_entities(SqlLabelSchema.schema_id)
            .all()
        )
        found_ids = {row[0] for row in found}
        if missing := [schema_id for schema_id in schema_ids if schema_id not in found_ids]:
            raise MlflowException(
                f"Label schema id(s) {missing} not found for experiment '{experiment_id}'.",
                error_code=INVALID_PARAMETER_VALUE,
            )

    def create_review_queue(
        self,
        experiment_id,
        *,
        name,
        queue_type,
        created_by=None,
        users=None,
        schema_ids=None,
    ):
        from mlflow.genai.review_queues.validation import validate_queue_for_create

        validated = validate_queue_for_create(
            name=name,
            queue_type=queue_type,
            users=users,
            schema_ids=schema_ids,
        )
        with self.ManagedSessionMaker(read_only=False) as session:
            self._validate_experiment_exists(session, experiment_id)
            self._validate_schema_ids_exist(session, experiment_id, validated.schema_ids)

            now_ms = get_current_time_millis()
            sql_queue = SqlReviewQueue(
                queue_id=f"{SqlReviewQueue.QUEUE_ID_PREFIX}{uuid.uuid4().hex}",
                experiment_id=int(experiment_id),
                # Names are unique within an experiment case-insensitively via the
                # case-folded `name_key`, which the model validator derives from
                # `name` (the display casing).
                name=validated.name,
                queue_type=str(validated.queue_type),
                created_by=created_by,
                creation_time_ms=now_ms,
                last_update_time_ms=now_ms,
            )
            # Single source for the case-fold: the validator-derived key, reused by
            # the pre-check and the disambiguation re-query below (captured rather
            # than re-read off the object, which a savepoint rollback could expire).
            name_key = sql_queue.name_key

            existing = (
                self
                ._review_queue_query(session)
                .filter(
                    SqlReviewQueue.experiment_id == int(experiment_id),
                    SqlReviewQueue.name_key == name_key,
                )
                .one_or_none()
            )
            if existing is not None:
                raise MlflowException(
                    f"Review queue with name '{validated.name}' already exists "
                    "(names are case-insensitive).",
                    error_code=RESOURCE_ALREADY_EXISTS,
                )
            try:
                # SAVEPOINT around the add+flush so an IntegrityError rolls back
                # just this insert (not the whole transaction) and leaves the
                # session usable for the disambiguating re-query below.
                with session.begin_nested():
                    session.add(sql_queue)
                    session.flush()
            except IntegrityError as e:
                # The flush violated a constraint. Disambiguate by checking which
                # one now holds rather than assuming a cause. The duplicate check
                # is on `name_key` (matching the unique constraint), so a parallel
                # create of a case-variant name (e.g. `foo` vs an existing `Foo`)
                # is correctly classified as a duplicate and translated below,
                # rather than falling through and re-raising a raw IntegrityError.
                # It is intentionally unscoped: the unique constraint is global on
                # (experiment_id, name_key), and an experiment belongs to a single
                # workspace, so any row sharing this experiment_id is in the same
                # workspace as the queue being created. The unscoped lookup
                # therefore can't surface a foreign-workspace row; workspace scoping
                # on reads is irrelevant to this disambiguation.
                duplicate = (
                    session
                    .query(SqlReviewQueue)
                    .filter(
                        SqlReviewQueue.experiment_id == int(experiment_id),
                        SqlReviewQueue.name_key == name_key,
                    )
                    .first()
                )
                if duplicate is not None:
                    # A parallel transaction won the create race.
                    raise MlflowException(
                        f"Review queue with name '{validated.name}' already exists "
                        "(names are case-insensitive).",
                        error_code=RESOURCE_ALREADY_EXISTS,
                    ) from e
                experiment_present = (
                    session
                    .query(SqlExperiment.experiment_id)
                    .filter(SqlExperiment.experiment_id == int(experiment_id))
                    .first()
                )
                if experiment_present is None:
                    # The experiment FK failed because the experiment was deleted
                    # between the pre-check and the flush.
                    raise MlflowException(
                        f"Experiment '{experiment_id}' does not exist.",
                        error_code=RESOURCE_DOES_NOT_EXIST,
                    ) from e
                # Neither known cause holds; surface the real error rather than
                # mislabeling it.
                raise

            for user in validated.users:
                session.add(SqlReviewQueueUser(queue_id=sql_queue.queue_id, user_id=user))
            for schema_id in validated.schema_ids:
                session.add(
                    SqlReviewQueueLabelSchema(queue_id=sql_queue.queue_id, schema_id=schema_id)
                )
            session.flush()
            return self._hydrate_review_queues(session, [sql_queue])[0]

    def get_or_create_user_queue(self, experiment_id, *, user):
        from mlflow.genai.review_queues import ReviewQueueType
        from mlflow.genai.review_queues.validation import normalize_user

        name = normalize_user(user)
        try:
            return self.create_review_queue(
                experiment_id,
                name=name,
                queue_type="user",
                # A user queue is owned by its user (attribution only).
                created_by=name,
            )
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(RESOURCE_ALREADY_EXISTS):
                raise
            # Lost the create race (or the queue already existed): return the
            # single existing user queue, keeping the call idempotent.
            existing = self.get_review_queue_by_name(experiment_id, name=name)
            if ReviewQueueType(existing.queue_type) != ReviewQueueType.USER:
                # A custom queue squatting on this user's name — don't hand it
                # back as if it were the user's personal queue.
                raise MlflowException(
                    f"A non-user queue named '{name}' already exists; cannot get-or-create "
                    f"a user queue with that name.",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return existing

    def get_review_queue(self, queue_id):
        with self.ManagedSessionMaker() as session:
            sql_queue = self._get_sql_review_queue(session, queue_id)
            return self._hydrate_review_queues(session, [sql_queue])[0]

    def get_review_queue_by_name(self, experiment_id, *, name):
        with self.ManagedSessionMaker() as session:
            self._validate_experiment_exists(session, experiment_id)
            sql_queue = (
                self
                ._review_queue_query(session)
                .filter(
                    SqlReviewQueue.experiment_id == int(experiment_id),
                    # Look up case-insensitively (matching the uniqueness key).
                    SqlReviewQueue.name_key == name.lower(),
                )
                .one_or_none()
            )
            if sql_queue is None:
                raise MlflowException(
                    f"Review queue with name '{name}' not found for experiment '{experiment_id}'.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )
            return self._hydrate_review_queues(session, [sql_queue])[0]

    def list_review_queues(
        self, experiment_id, *, user=None, item_id=None, max_results=None, page_token=None
    ):
        from mlflow.genai.review_queues.validation import normalize_user

        if max_results is None:
            max_results = SEARCH_MAX_RESULTS_DEFAULT
        else:
            self._validate_max_results_param(max_results)
        offset = SearchUtils.parse_start_offset_from_page_token(page_token) if page_token else 0

        with self.ManagedSessionMaker() as session:
            self._validate_experiment_exists(session, experiment_id)
            query = self._review_queue_query(session).filter(
                SqlReviewQueue.experiment_id == int(experiment_id)
            )
            if user is not None:
                # Scope to queues the user is assigned to (their own user queue
                # plus any custom queue they belong to).
                assigned_queue_ids = session.query(SqlReviewQueueUser.queue_id).filter(
                    SqlReviewQueueUser.user_id == normalize_user(user)
                )
                query = query.filter(SqlReviewQueue.queue_id.in_(assigned_queue_ids))
            if item_id is not None:
                # Scope to queues that already contain this item, via the per-item
                # index on review_queue_items, so callers can see which queues a
                # trace is already a member of.
                containing_queue_ids = session.query(SqlReviewQueueItem.queue_id).filter(
                    SqlReviewQueueItem.item_id == item_id
                )
                query = query.filter(SqlReviewQueue.queue_id.in_(containing_queue_ids))

            results = (
                query
                .order_by(
                    SqlReviewQueue.creation_time_ms.desc(),
                    SqlReviewQueue.queue_id.asc(),
                )
                .offset(offset)
                .limit(max_results + 1)
                .all()
            )

            next_token = None
            if len(results) > max_results:
                results = results[:max_results]
                next_token = SearchUtils.create_page_token(offset + max_results)
            return PagedList(self._hydrate_review_queues(session, results), next_token)

    def update_review_queue(
        self, queue_id, *, users=None, schema_ids=None, name=None, new_owner=None
    ):
        from mlflow.genai.review_queues import ReviewQueueType
        from mlflow.genai.review_queues.validation import (
            normalize_schema_ids,
            normalize_users,
            validate_custom_queue_name,
            validate_queue_owner,
        )

        with self.ManagedSessionMaker(read_only=False) as session:
            sql_queue = self._get_sql_review_queue(session, queue_id, for_update=True)
            if ReviewQueueType(sql_queue.queue_type) == ReviewQueueType.USER:
                raise MlflowException(
                    "A user queue's name, assigned user, schemas, and owner are fixed "
                    "and cannot be updated.",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            if users is None and schema_ids is None and name is None and new_owner is None:
                return self._hydrate_review_queues(session, [sql_queue])[0]

            if new_owner is not None:
                # Owner reassignment; authorization (MANAGE-only) is enforced at
                # the handler layer. Stored case-preserved (matching is
                # case-insensitive).
                sql_queue.created_by = validate_queue_owner(new_owner)

            renamed_to = None
            if name is not None:
                new_name = validate_custom_queue_name(name)
                if new_name != sql_queue.name:
                    # Assigning `name` re-derives `name_key` via the validator.
                    # Only a name_key change can violate the unique
                    # (experiment_id, name_key) constraint, so only then arm
                    # `renamed_to`, which translates a flush IntegrityError into a
                    # name collision (no upfront SELECT). A pure display-case change
                    # keeps the same name_key, so it can't collide; leaving
                    # `renamed_to` None there means an unrelated IntegrityError is
                    # surfaced untranslated, not mislabeled.
                    previous_name_key = sql_queue.name_key
                    sql_queue.name = new_name
                    if sql_queue.name_key != previous_name_key:
                        renamed_to = new_name

            if users is not None:
                normalized_users = normalize_users(users)
                session.query(SqlReviewQueueUser).filter(
                    SqlReviewQueueUser.queue_id == sql_queue.queue_id
                ).delete(synchronize_session=False)
                for user in normalized_users:
                    session.add(SqlReviewQueueUser(queue_id=sql_queue.queue_id, user_id=user))

            if schema_ids is not None:
                # A queue's questions are frozen once it has items to review:
                # changing the schema set after reviewers have started would
                # strand their answers or leave completed items with
                # never-seen questions. Editing is allowed only while the queue
                # is still empty (in setup). Assigned users stay editable.
                attached_item_count = (
                    session
                    .query(SqlReviewQueueItem)
                    .filter(SqlReviewQueueItem.queue_id == sql_queue.queue_id)
                    .count()
                )
                if attached_item_count > 0:
                    raise MlflowException(
                        "A review queue's questions are locked once items are assigned to it. "
                        "Remove the items before changing its questions.",
                        error_code=INVALID_PARAMETER_VALUE,
                    )
                normalized_schema_ids = normalize_schema_ids(schema_ids)
                self._validate_schema_ids_exist(
                    session, str(sql_queue.experiment_id), normalized_schema_ids
                )
                session.query(SqlReviewQueueLabelSchema).filter(
                    SqlReviewQueueLabelSchema.queue_id == sql_queue.queue_id
                ).delete(synchronize_session=False)
                for schema_id in normalized_schema_ids:
                    session.add(
                        SqlReviewQueueLabelSchema(queue_id=sql_queue.queue_id, schema_id=schema_id)
                    )

            sql_queue.last_update_time_ms = get_current_time_millis()
            try:
                session.flush()
            except IntegrityError as e:
                # The only unique constraint here is (experiment_id, name_key): a
                # rename to a name already taken (case-insensitively) in the
                # experiment violates it. Surface that as a clean
                # RESOURCE_ALREADY_EXISTS. If no rename was applied the
                # violation is unrelated, so re-raise it untranslated rather than
                # blaming the name.
                if renamed_to is None:
                    raise
                raise MlflowException(
                    f"Review queue with name '{renamed_to}' already exists "
                    "(names are case-insensitive).",
                    error_code=RESOURCE_ALREADY_EXISTS,
                ) from e
            return self._hydrate_review_queues(session, [sql_queue])[0]

    def delete_review_queue(self, queue_id):
        # No-op when the queue doesn't exist. Child rows (users, items,
        # schemas) are deleted explicitly so the behaviour doesn't depend on
        # DB-level ON DELETE CASCADE being honoured by the active dialect.
        # Reviewer assessments on the queue's items are untouched.
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_queue = (
                self
                ._review_queue_query(session)
                .filter(SqlReviewQueue.queue_id == queue_id)
                .one_or_none()
            )
            if sql_queue is None:
                _logger.debug(f"Review queue with id '{queue_id}' not found; delete is a no-op.")
                return
            for child_model in (
                SqlReviewQueueUser,
                SqlReviewQueueItem,
                SqlReviewQueueLabelSchema,
            ):
                session.query(child_model).filter(
                    child_model.queue_id == sql_queue.queue_id
                ).delete(synchronize_session=False)
            session.delete(sql_queue)

    def add_items_to_review_queue(self, queue_id, *, item_ids, item_type="trace"):
        from mlflow.genai.review_queues import ReviewStatus
        from mlflow.genai.review_queues.validation import (
            coerce_item_type,
            validate_item_ids_for_attach,
        )

        coerced_item_type = coerce_item_type(item_type)
        normalized_item_ids = validate_item_ids_for_attach(item_ids)

        with self.ManagedSessionMaker(read_only=False) as session:
            sql_queue = self._get_sql_review_queue(session, queue_id, for_update=True)

            existing_item_ids = {
                row.item_id
                for row in session
                .query(SqlReviewQueueItem.item_id)
                .filter(
                    SqlReviewQueueItem.queue_id == sql_queue.queue_id,
                    SqlReviewQueueItem.item_id.in_(normalized_item_ids),
                )
                .all()
            }

            now_ms = get_current_time_millis()
            for item_id in normalized_item_ids:
                if item_id in existing_item_ids:
                    # Idempotent: keep the existing row and its status.
                    continue
                try:
                    # SAVEPOINT around the add+flush so a concurrent attach of
                    # the same item (the only possible IntegrityError here —
                    # the queue FK is validated and item_id has no FK) drops
                    # just that row rather than the whole batch. The row is
                    # then picked up by the re-read below. The add lives inside
                    # the savepoint so its pending state is rolled back cleanly.
                    with session.begin_nested():
                        session.add(
                            SqlReviewQueueItem(
                                queue_id=sql_queue.queue_id,
                                item_type=str(coerced_item_type),
                                item_id=item_id,
                                status=str(ReviewStatus.PENDING),
                                creation_time_ms=now_ms,
                                last_update_time_ms=now_ms,
                            )
                        )
                        session.flush()
                except IntegrityError:
                    pass

            final_rows = (
                session
                .query(SqlReviewQueueItem)
                .filter(
                    SqlReviewQueueItem.queue_id == sql_queue.queue_id,
                    SqlReviewQueueItem.item_id.in_(normalized_item_ids),
                )
                .all()
            )
            # Usually every requested id is present now (pre-existing,
            # just-inserted, or inserted by a racing writer), but a concurrent
            # remove/delete can drop a row between the inserts above and this
            # read, so skip any id that is no longer present rather than raising
            # a KeyError.
            rows_by_item = {row.item_id: row for row in final_rows}
            return [
                rows_by_item[item_id].to_mlflow_entity()
                for item_id in normalized_item_ids
                if item_id in rows_by_item
            ]

    def remove_items_from_review_queue(self, queue_id, *, item_ids):
        from mlflow.genai.review_queues.validation import validate_item_ids_for_attach

        normalized_item_ids = validate_item_ids_for_attach(item_ids)
        with self.ManagedSessionMaker(read_only=False) as session:
            sql_queue = self._get_sql_review_queue(session, queue_id)
            session.query(SqlReviewQueueItem).filter(
                SqlReviewQueueItem.queue_id == sql_queue.queue_id,
                SqlReviewQueueItem.item_id.in_(normalized_item_ids),
            ).delete(synchronize_session=False)

    def list_review_queue_items(self, queue_id, *, status=None, max_results=None, page_token=None):
        from mlflow.genai.review_queues.validation import coerce_status

        if max_results is None:
            max_results = SEARCH_MAX_RESULTS_DEFAULT
        else:
            self._validate_max_results_param(max_results)
        offset = SearchUtils.parse_start_offset_from_page_token(page_token) if page_token else 0
        coerced_status = coerce_status(status) if status is not None else None

        with self.ManagedSessionMaker() as session:
            sql_queue = self._get_sql_review_queue(session, queue_id)
            query = session.query(SqlReviewQueueItem).filter(
                SqlReviewQueueItem.queue_id == sql_queue.queue_id
            )
            if coerced_status is not None:
                query = query.filter(SqlReviewQueueItem.status == str(coerced_status))

            results = (
                query
                .order_by(
                    SqlReviewQueueItem.creation_time_ms.desc(),
                    SqlReviewQueueItem.item_id.asc(),
                )
                .offset(offset)
                .limit(max_results + 1)
                .all()
            )

            next_token = None
            if len(results) > max_results:
                results = results[:max_results]
                next_token = SearchUtils.create_page_token(offset + max_results)
            return PagedList([row.to_mlflow_entity() for row in results], next_token)

    def set_review_queue_item_status(self, queue_id, *, item_id, status, completed_by=None):
        from mlflow.genai.review_queues import ReviewStatus
        from mlflow.genai.review_queues.validation import (
            USER_MAX_LENGTH,
            coerce_status,
            normalize_item_id,
            normalize_user,
        )

        new_status = coerce_status(status)
        item_id = normalize_item_id(item_id)
        normalized_completed_by = normalize_user(completed_by) if completed_by is not None else None

        if new_status == ReviewStatus.PENDING:
            if normalized_completed_by is not None:
                raise MlflowException(
                    "`completed_by` must not be set when reopening an item to `pending`.",
                    error_code=INVALID_PARAMETER_VALUE,
                )
        elif not normalized_completed_by:
            raise MlflowException(
                f"`completed_by` is required when setting status to `{new_status}`.",
                error_code=INVALID_PARAMETER_VALUE,
            )
        if normalized_completed_by is not None and len(normalized_completed_by) > USER_MAX_LENGTH:
            # Match the cap the assigned-user list enforces, so an over-long value
            # raises a clear error rather than failing at the VARCHAR write.
            raise MlflowException(
                f"`completed_by` must be at most {USER_MAX_LENGTH} characters; "
                f"got {len(normalized_completed_by)}.",
                error_code=INVALID_PARAMETER_VALUE,
            )

        with self.ManagedSessionMaker(read_only=False) as session:
            sql_queue = self._get_sql_review_queue(session, queue_id)
            row = (
                session
                .query(SqlReviewQueueItem)
                .filter(
                    SqlReviewQueueItem.queue_id == sql_queue.queue_id,
                    SqlReviewQueueItem.item_id == item_id,
                )
                .one_or_none()
            )
            if row is None:
                raise MlflowException(
                    f"Item '{item_id}' is not attached to review queue '{queue_id}'.",
                    error_code=RESOURCE_DOES_NOT_EXIST,
                )

            # No-op (no timestamp churn) when the status doesn't change. Making a
            # same-status write idempotent regardless of `completed_by` is what
            # protects attribution: a repeat or concurrent re-completion by a
            # different reviewer can no longer overwrite the original completer
            # (the prior `status AND completed_by` guard let it through). A genuine
            # status transition (e.g. complete -> declined, or a reopen) is a real
            # change and still re-records the actor below.
            if row.status == str(new_status):
                return row.to_mlflow_entity()

            now_ms = get_current_time_millis()
            row.status = str(new_status)
            row.last_update_time_ms = now_ms
            if new_status == ReviewStatus.PENDING:
                # Reopening clears attribution; the next completion re-records it.
                row.completed_by = None
                row.completed_time_ms = None
            else:
                # The reviewer who set the current terminal status owns attribution.
                row.completed_by = normalized_completed_by
                row.completed_time_ms = now_ms
            session.flush()
            return row.to_mlflow_entity()


def _logged_model_metric_id(
    metric: SqlLoggedModelMetric | sqlalchemy.Row[Any],
) -> tuple[Any, ...]:
    return (
        metric.model_id,
        metric.metric_name,
        metric.metric_timestamp_ms,
        metric.metric_step,
        metric.run_id,
        metric.metric_value,
        metric.dataset_name,
        metric.dataset_digest,
    )


def _get_existing_logged_model_metric_ids(
    session: Session, run_id: str, metric_instances: list[SqlLoggedModelMetric]
) -> set[tuple[Any, ...]]:
    """
    Returns the identities (see ``_logged_model_metric_id``) of the ``logged_model_metrics`` rows
    already stored for the keys in ``metric_instances``.

    Columns are selected rather than entities so that the rows are not loaded into the session's
    identity map, where they would conflict with the batch's instances when those are re-added.
    """
    existing: set[tuple[Any, ...]] = set()
    metric_keys = list(dict.fromkeys(m.metric_name for m in metric_instances))
    for i in range(0, len(metric_keys), 100):
        rows = (
            session
            .query(
                SqlLoggedModelMetric.model_id,
                SqlLoggedModelMetric.metric_name,
                SqlLoggedModelMetric.metric_timestamp_ms,
                SqlLoggedModelMetric.metric_step,
                SqlLoggedModelMetric.run_id,
                SqlLoggedModelMetric.metric_value,
                SqlLoggedModelMetric.dataset_name,
                SqlLoggedModelMetric.dataset_digest,
            )
            .filter(
                SqlLoggedModelMetric.run_id == run_id,
                SqlLoggedModelMetric.metric_name.in_(metric_keys[i : i + 100]),
            )
            .all()
        )
        # Compare column values rather than ``Metric`` entities because NaN != NaN.
        # ``metric_value`` is included so that a conflicting value for an existing primary key
        # is still rejected.
        existing.update(_logged_model_metric_id(row) for row in rows)
    return existing


def _get_logged_model_metric_datasets_filter(
    datasets: list[dict[str, Any]] | None,
) -> sqlalchemy.ColumnElement[bool] | None:
    """
    Returns a filter matching logged model metrics on any of ``datasets``, or None if no
    datasets are given.
    """
    if not datasets:
        return None
    dataset_filters = []
    for dataset in datasets:
        dataset_filter = SqlLoggedModelMetric.dataset_name == dataset["dataset_name"]
        if "dataset_digest" in dataset:
            dataset_filter = dataset_filter & (
                SqlLoggedModelMetric.dataset_digest == dataset["dataset_digest"]
            )
        dataset_filters.append(dataset_filter)
    return sqlalchemy.or_(*dataset_filters)


def _get_latest_logged_model_metrics_subquery(
    session: sqlalchemy.orm.Session,
    metric_name: str,
    filters: list[sqlalchemy.ColumnElement[bool]],
    experiment_ids: list[int] | None = None,
) -> sqlalchemy.Subquery:
    """
    Returns a subquery with the latest ``(model_id, metric_value)`` row of ``metric_name`` per
    logged model. ``filters`` (e.g. dataset filters) are applied before the latest row is
    picked.

    The latest row is the one with the highest step, then timestamp, then value, which is how
    run metrics and ``FileStore`` pick the latest value. If ``experiment_ids`` is given, only
    metrics of logged models in those experiments are ranked.
    """
    if experiment_ids is not None:
        # Scope by the model's experiment rather than `SqlLoggedModelMetric.experiment_id`,
        # which is the experiment of the run that logged the metric and can differ from the
        # model's (e.g. an evaluation run in another experiment).
        filters = [
            *filters,
            SqlLoggedModelMetric.model_id.in_(
                select(SqlLoggedModel.model_id).where(
                    SqlLoggedModel.experiment_id.in_(experiment_ids)
                )
            ),
        ]
    ranked = (
        session
        .query(
            SqlLoggedModelMetric.model_id,
            SqlLoggedModelMetric.metric_value,
            func
            .row_number()
            .over(
                partition_by=[SqlLoggedModelMetric.model_id, SqlLoggedModelMetric.metric_name],
                order_by=[
                    SqlLoggedModelMetric.metric_step.desc(),
                    SqlLoggedModelMetric.metric_timestamp_ms.desc(),
                    # NaN is stored as NULL. Rank it as 0, like run metrics do, so the result
                    # doesn't depend on how the database orders NULLs.
                    func.coalesce(SqlLoggedModelMetric.metric_value, 0).desc(),
                ],
            )
            .label("row_num"),
        )
        .filter(SqlLoggedModelMetric.metric_name == metric_name, *filters)
        .subquery()
    )
    return select(ranked.c).where(ranked.c.row_num == 1).subquery()


def _get_sqlalchemy_filter_clauses(parsed, session, dialect):
    """
    Creates run attribute filters and subqueries that will be inner-joined to SqlRun to act as
    multi-clause filters and return them as a tuple.
    """
    attribute_filters = []
    non_attribute_filters = []
    dataset_filters = []

    for sql_statement in parsed:
        key_type = sql_statement.get("type")
        key_name = sql_statement.get("key")
        value = sql_statement.get("value")
        comparator = sql_statement.get("comparator").upper()

        key_name = SearchUtils.translate_key_alias(key_name)

        if SearchUtils.is_string_attribute(
            key_type, key_name, comparator
        ) or SearchUtils.is_numeric_attribute(key_type, key_name, comparator):
            if key_name == "run_name":
                # Treat "attributes.run_name == <value>" as "tags.`mlflow.runName` == <value>".
                # The name column in the runs table is empty for runs logged in MLflow <= 1.29.0.
                key_filter = SearchUtils.get_sql_comparison_func("=", dialect)(
                    SqlTag.key, MLFLOW_RUN_NAME
                )
                val_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                    SqlTag.value, value
                )
                non_attribute_filters.append(
                    session.query(SqlTag).filter(key_filter, val_filter).subquery()
                )
            else:
                attribute = getattr(SqlRun, SqlRun.get_attribute_name(key_name))
                attr_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                    attribute, value
                )
                attribute_filters.append(attr_filter)
        else:
            if SearchUtils.is_metric(key_type, comparator):
                entity = SqlLatestMetric
                value = float(value)
            elif SearchUtils.is_param(key_type, comparator):
                entity = SqlParam
            elif SearchUtils.is_tag(key_type, comparator):
                entity = SqlTag
            elif SearchUtils.is_dataset(key_type, comparator):
                entity = SqlDataset
            else:
                raise MlflowException(
                    f"Invalid search expression type '{key_type}'",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            if comparator in ("IS NULL", "IS NOT NULL"):
                exists_subquery = select(entity.run_uuid).where(
                    entity.run_uuid == SqlRun.run_uuid,
                    entity.key == key_name,
                )
                if comparator == "IS NULL":
                    attribute_filters.append(~exists_subquery.exists())
                else:
                    attribute_filters.append(exists_subquery.exists())
            elif entity == SqlDataset:
                if key_name == "context":
                    dataset_filters.append(
                        session
                        .query(entity, SqlInput, SqlInputTag)
                        .join(SqlInput, SqlInput.source_id == SqlDataset.dataset_uuid)
                        .join(
                            SqlInputTag,
                            and_(
                                SqlInputTag.input_uuid == SqlInput.input_uuid,
                                SqlInputTag.name == MLFLOW_DATASET_CONTEXT,
                                SearchUtils.get_sql_comparison_func(comparator, dialect)(
                                    getattr(SqlInputTag, "value"), value
                                ),
                            ),
                        )
                        .subquery()
                    )
                else:
                    dataset_attr_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                        getattr(SqlDataset, key_name), value
                    )
                    dataset_filters.append(
                        session
                        .query(entity, SqlInput)
                        .join(SqlInput, SqlInput.source_id == SqlDataset.dataset_uuid)
                        .filter(dataset_attr_filter)
                        .subquery()
                    )
            else:
                key_filter = SearchUtils.get_sql_comparison_func("=", dialect)(entity.key, key_name)
                val_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                    entity.value, value
                )
                if entity is SqlLatestMetric:
                    # NaN metrics are stored as value=0 with is_nan=True. Every comparison
                    # against NaN is false except "!=", so the placeholder 0 must never
                    # satisfy a numeric filter and a NaN metric always satisfies "!=".
                    if comparator == "!=":
                        val_filter = sqlalchemy.or_(val_filter, entity.is_nan == sqlalchemy.true())
                    else:
                        val_filter = sqlalchemy.and_(
                            val_filter, entity.is_nan == sqlalchemy.false()
                        )
                non_attribute_filters.append(
                    session.query(entity).filter(key_filter, val_filter).subquery()
                )

    return attribute_filters, non_attribute_filters, dataset_filters


def _get_orderby_clauses(order_by_list, session):
    """Sorts a set of runs based on their natural ordering and an overriding set of order_bys.
    Runs are naturally ordered first by start time descending, then by run id for tie-breaking.
    """

    clauses = []
    ordering_joins = []
    clause_id = 0
    observed_order_by_clauses = set()
    select_clauses = []
    # contrary to filters, it is not easily feasible to separately handle sorting
    # on attributes and on joined tables as we must keep all clauses in the same order
    if order_by_list:
        for order_by_clause in order_by_list:
            clause_id += 1
            (key_type, key, ascending) = SearchUtils.parse_order_by_for_search_runs(order_by_clause)
            key = SearchUtils.translate_key_alias(key)
            if SearchUtils.is_string_attribute(
                key_type, key, "="
            ) or SearchUtils.is_numeric_attribute(key_type, key, "="):
                order_value = getattr(SqlRun, SqlRun.get_attribute_name(key))
            else:
                if SearchUtils.is_metric(key_type, "="):  # any valid comparator
                    entity = SqlLatestMetric
                elif SearchUtils.is_tag(key_type, "="):
                    entity = SqlTag
                elif SearchUtils.is_param(key_type, "="):
                    entity = SqlParam
                else:
                    raise MlflowException(
                        f"Invalid identifier type '{key_type}'",
                        error_code=INVALID_PARAMETER_VALUE,
                    )

                # build a subquery first because we will join it in the main request so that the
                # metric we want to sort on is available when we apply the sorting clause
                subquery = session.query(entity).filter(entity.key == key).subquery()

                ordering_joins.append(subquery)
                order_value = subquery.c.value

            # MySQL does not support NULLS LAST expression, so we sort first by
            # presence of the field (and is_nan for metrics), then by actual value
            # As the subqueries are created independently and used later in the
            # same main query, the CASE WHEN columns need to have unique names to
            # avoid ambiguity
            if SearchUtils.is_metric(key_type, "="):
                case = sql.case(
                    # Ideally the use of "IS" is preferred here but owing to sqlalchemy
                    # translation in MSSQL we are forced to use "=" instead.
                    # These 2 options are functionally identical / unchanged because
                    # the column (is_nan) is not nullable. However it could become an issue
                    # if this precondition changes in the future.
                    (subquery.c.is_nan == sqlalchemy.true(), 1),
                    (order_value.is_(None), 2),
                    else_=0,
                ).label(f"clause_{clause_id}")

            else:  # other entities do not have an 'is_nan' field
                case = sql.case((order_value.is_(None), 1), else_=0).label(f"clause_{clause_id}")
            clauses.append(case.name)
            select_clauses.append(case)
            select_clauses.append(order_value)

            if (key_type, key) in observed_order_by_clauses:
                raise MlflowException(f"`order_by` contains duplicate fields: {order_by_list}")
            observed_order_by_clauses.add((key_type, key))

            if ascending:
                clauses.append(order_value)
            else:
                clauses.append(order_value.desc())

    if (
        SearchUtils._ATTRIBUTE_IDENTIFIER,
        SqlRun.start_time.key,
    ) not in observed_order_by_clauses:
        clauses.append(SqlRun.start_time.desc())
    clauses.append(SqlRun.run_uuid)
    return select_clauses, clauses, ordering_joins


def _get_search_experiments_filter_clauses(parsed_filters, dialect):
    attribute_filters = []
    non_attribute_filters = []
    for f in parsed_filters:
        type_ = f["type"]
        key = f["key"]
        comparator = f["comparator"].upper()
        value = f["value"]
        if type_ == "attribute":
            if key == "experiment_id":
                # ``experiment_id`` is an INTEGER column but filter values are always
                # parsed as strings; only allow comparators that make sense for a
                # nominal identifier and coerce the value(s) to int before binding,
                # matching ``_parse_experiment_id``'s error contract.
                if comparator not in ("=", "!=", "IN", "NOT IN"):
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid comparator for experiment_id: {comparator}"
                    )
                value = (
                    tuple(_parse_experiment_id(v) for v in value)
                    if isinstance(value, tuple)
                    else _parse_experiment_id(value)
                )
            else:
                if SearchExperimentsUtils.is_string_attribute(
                    type_, key, comparator
                ) and comparator not in ("=", "!=", "LIKE", "ILIKE"):
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid comparator for string attribute: {comparator}"
                    )
                if SearchExperimentsUtils.is_numeric_attribute(type_, key, comparator):
                    if comparator not in ("=", "!=", "<", "<=", ">", ">="):
                        raise MlflowException.invalid_parameter_value(
                            f"Invalid comparator for numeric attribute: {comparator}"
                        )
                    if isinstance(value, float):
                        raise MlflowException.invalid_parameter_value(
                            f"Invalid value for numeric attribute '{key}': {str(value)!r}"
                        )
                    try:
                        value = int(value)
                    except (TypeError, ValueError):
                        raise MlflowException.invalid_parameter_value(
                            f"Invalid value for numeric attribute '{key}': {value!r}"
                        )
            attr = getattr(SqlExperiment, key)
            attr_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(attr, value)
            attribute_filters.append(attr_filter)
        elif type_ == "tag":
            if comparator in ("IS NULL", "IS NOT NULL"):
                tag_exists_subquery = select(SqlExperimentTag.experiment_id).where(
                    SqlExperimentTag.experiment_id == SqlExperiment.experiment_id,
                    SqlExperimentTag.key == key,
                )
                if comparator == "IS NULL":
                    attribute_filters.append(~tag_exists_subquery.exists())
                else:
                    attribute_filters.append(tag_exists_subquery.exists())
            elif comparator not in ("=", "!=", "LIKE", "ILIKE"):
                raise MlflowException.invalid_parameter_value(
                    f"Invalid comparator for tag: {comparator}"
                )
            else:
                val_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                    SqlExperimentTag.value, value
                )
                key_filter = SearchUtils.get_sql_comparison_func("=", dialect)(
                    SqlExperimentTag.key, key
                )
                non_attribute_filters.append(
                    select(SqlExperimentTag).filter(key_filter, val_filter).subquery()
                )
        else:
            raise MlflowException.invalid_parameter_value(f"Invalid token type: {type_}")

    return attribute_filters, non_attribute_filters


def _get_search_experiments_order_by_clauses(order_by):
    order_by_clauses = []
    for type_, key, ascending in map(
        SearchExperimentsUtils.parse_order_by_for_search_experiments,
        order_by or ["creation_time DESC", "experiment_id ASC"],
    ):
        if type_ == "attribute":
            order_by_clauses.append((getattr(SqlExperiment, key), ascending))
        else:
            raise MlflowException.invalid_parameter_value(f"Invalid order_by entity: {type_}")

    # Add a tie-breaker
    if not any(col == SqlExperiment.experiment_id for col, _ in order_by_clauses):
        order_by_clauses.append((SqlExperiment.experiment_id, False))

    return [col.asc() if ascending else col.desc() for col, ascending in order_by_clauses]


_TRACE_INFO_COLUMNS = tuple(SqlTraceInfo.__table__.columns)
# Keep child-query IN clauses below SQLite and MSSQL bound-parameter limits.
_TRACE_CHILD_QUERY_BATCH_SIZE = 500


_MAX_LINKED_SKILLS = 20
_MAX_LINKED_SKILLS_JSON_CHARS = 3800


def _supports_window_functions(session: Session) -> bool:
    # MySQL 5.7 and MariaDB before 10.2 do not support window functions.
    dialect = session.get_bind().dialect
    if dialect.name != MYSQL or not (version := getattr(dialect, "server_version_info", None)):
        return True
    if getattr(dialect, "_is_mariadb", False):
        return version >= (10, 2)
    return version >= (8, 0)


def _get_linked_skill_tags(session: Session, trace_ids: list[str]) -> dict[str, dict[str, str]]:
    # Only inspect links for the caller's already-scoped page of traces. Count each
    # concrete identity once, even when many spans observed it in different roles.
    link = SqlSpanSkillLink
    versions = (
        select(
            link.trace_id,
            link.skill_workspace,
            link.skill_organization,
            link.skill_name,
            link.skill_version,
        )
        .where(link.trace_id.in_(trace_ids))
        .distinct()
        .subquery()
    )
    cols = versions.c
    skill_order = (
        cols.skill_workspace,
        cols.skill_organization,
        cols.skill_name,
        cols.skill_version,
    )
    use_window_functions = _supports_window_functions(session)
    if use_window_functions:
        ranked = select(
            versions,
            func.count().over(partition_by=cols.trace_id).label("total"),
            func
            .row_number()
            .over(partition_by=cols.trace_id, order_by=skill_order)
            .label("position"),
        ).subquery()
        query = (
            select(ranked)
            .where(ranked.c.position <= _MAX_LINKED_SKILLS)
            .order_by(ranked.c.trace_id, ranked.c.position)
        )
    else:
        # Stream the distinct identities so counting all versions uses bounded memory.
        query = (
            select(versions).order_by(cols.trace_id, *skill_order).execution_options(yield_per=1000)
        )

    tags = {}
    for trace_id, skills in groupby(session.execute(query), key=lambda row: row.trace_id):
        prefix = list(islice(skills, _MAX_LINKED_SKILLS))
        total = prefix[0].total if use_window_functions else len(prefix) + sum(1 for _ in skills)
        entries = []
        size = 1  # Opening bracket. Each entry also needs a comma or the closing bracket.
        for skill in prefix:
            entry = json.dumps(
                {
                    "workspace": skill.skill_workspace,
                    "organization": skill.skill_organization,
                    "name": skill.skill_name,
                    "version": skill.skill_version,
                },
                separators=(",", ":"),
            )
            size += len(entry) + 1
            if size > _MAX_LINKED_SKILLS_JSON_CHARS:
                break
            entries.append(entry)
        tags[trace_id] = {
            MLFLOW_LINKED_SKILLS: "[" + ",".join(entries) + "]",
            MLFLOW_LINKED_SKILLS_TOTAL: str(total),
        }
    return tags


def _build_trace_infos_from_rows(session, trace_rows):
    if not trace_rows:
        return []

    trace_ids = [row.request_id for row in trace_rows]
    tags_by_trace = defaultdict(dict)
    metadata_by_trace = defaultdict(dict)
    assessments_by_trace = defaultdict(list)
    for trace_id_batch in chunk_list(trace_ids, _TRACE_CHILD_QUERY_BATCH_SIZE):
        tags_by_trace.update(_get_linked_skill_tags(session, trace_id_batch))
        for trace_id, key, value in session.execute(
            select(SqlTraceTag.request_id, SqlTraceTag.key, SqlTraceTag.value).where(
                SqlTraceTag.request_id.in_(trace_id_batch)
            )
        ):
            if key != TraceTagKey.TRACE_NAME and key not in LINKED_SKILL_TRACE_TAGS:
                tags_by_trace[trace_id][key] = value

        for trace_id, key, value in session.execute(
            select(SqlTraceMetadata.request_id, SqlTraceMetadata.key, SqlTraceMetadata.value).where(
                SqlTraceMetadata.request_id.in_(trace_id_batch)
            )
        ):
            if key not in PROMOTED_TRACE_METADATA_KEYS:
                metadata_by_trace[trace_id][key] = value

        assessments = (
            session.query(SqlAssessments).filter(SqlAssessments.trace_id.in_(trace_id_batch)).all()
        )
        for assessment in assessments:
            assessments_by_trace[assessment.trace_id].append(assessment.to_mlflow_entity())

    trace_infos = []
    for row in trace_rows:
        tags = tags_by_trace[row.request_id]
        if row.trace_name is not None:
            tags[TraceTagKey.TRACE_NAME] = row.trace_name
        trace_metadata = metadata_by_trace[row.request_id]
        trace_metadata.update(compatibility_metadata_from_columns(row))
        trace_infos.append(
            TraceInfo(
                trace_id=row.request_id,
                trace_location=TraceLocation.from_experiment_id(str(row.experiment_id)),
                request_time=row.timestamp_ms,
                execution_duration=row.execution_time_ms,
                state=TraceState(row.status),
                tags=tags,
                trace_metadata=trace_metadata,
                client_request_id=row.client_request_id,
                request_preview=row.request_preview,
                response_preview=row.response_preview,
                assessments=assessments_by_trace[row.request_id],
            )
        )
    return trace_infos


@lru_cache(maxsize=32)
def _parse_trace_order_by(order_by_clause):
    return SearchTraceUtils.parse_order_by_for_search_traces(order_by_clause)


@dataclass(frozen=True, slots=True)
class _ParsedTraceFilter:
    key_type: str
    key: str
    value: Any
    comparator: str


@lru_cache(maxsize=64)
def _parse_trace_filter(filter_string):
    return tuple(
        _ParsedTraceFilter(
            key_type=clause.get("type"),
            key=clause.get("key"),
            value=clause.get("value"),
            comparator=clause.get("comparator"),
        )
        for clause in SearchTraceUtils.parse_search_filter_for_search_traces(filter_string)
    )


def _get_orderby_clauses_for_search_traces(order_by_list: list[str], session):
    """Sorts a set of traces based on their natural ordering and an overriding set of order_bys.
    Traces are ordered first by timestamp_ms descending, then by trace_id for tie-breaking.
    """
    clauses = []
    ordering_joins = []
    observed_order_by_clauses = set()
    select_clauses = []

    for clause_id, order_by_clause in enumerate(order_by_list):
        key_type, key, ascending = _parse_trace_order_by(order_by_clause)

        if (
            SearchTraceUtils.is_request_metadata(key_type, "=")
            and key in TRACE_ANALYTICS_COLUMNS_BY_METADATA_KEY
        ):
            raise MlflowException.invalid_parameter_value(
                f"Ordering by reserved metadata '{key}' is not supported because it is "
                "represented by multiple columns."
            )
        needs_null_ordering = True
        if SearchTraceUtils.is_attribute(key_type, key, "=") and key == "end_time_ms":
            order_value = SqlTraceInfo.timestamp_ms + func.coalesce(
                SqlTraceInfo.execution_time_ms, 0
            )
            needs_null_ordering = False
        elif SearchTraceUtils.is_attribute(key_type, key, "="):
            order_value = getattr(SqlTraceInfo, key)
            needs_null_ordering = order_value.nullable
        elif SearchTraceUtils.is_tag(key_type, "=") and key == TraceTagKey.TRACE_NAME:
            order_value = SqlTraceInfo.trace_name
        elif (
            SearchTraceUtils.is_request_metadata(key_type, "=")
            and key == TraceMetadataKey.TRACE_SESSION
        ):
            order_value = SqlTraceInfo.session_id
        else:
            if SearchTraceUtils.is_tag(key_type, "="):
                entity = SqlTraceTag
            elif SearchTraceUtils.is_request_metadata(key_type, "="):
                entity = SqlTraceMetadata
            else:
                raise MlflowException(
                    f"Invalid identifier type '{key_type}'",
                    error_code=INVALID_PARAMETER_VALUE,
                )
            # Tags and request metadata requires a join to the main table (trace_info)
            subquery = session.query(entity).filter(entity.key == key).subquery()
            ordering_joins.append(subquery)
            order_value = subquery.c.value

        if needs_null_ordering:
            case = sql.case((order_value.is_(None), 1), else_=0).label(f"clause_{clause_id}")
            clauses.append(case.name)
            select_clauses.append(case)
        select_clauses.append(order_value)

        if (key_type, key) in observed_order_by_clauses:
            raise MlflowException(f"`order_by` contains duplicate fields: {order_by_list}")
        observed_order_by_clauses.add((key_type, key))
        clauses.append(order_value if ascending else order_value.desc())

    # Add descending trace start time as default ordering and a tie-breaker
    for attr, ascending in [
        (SqlTraceInfo.timestamp_ms, False),
        (SqlTraceInfo.request_id, True),
    ]:
        if (
            SearchTraceUtils._ATTRIBUTE_IDENTIFIER,
            attr.key,
        ) not in observed_order_by_clauses:
            clauses.append(attr if ascending else attr.desc())
    return select_clauses, clauses, ordering_joins


def _get_session_scoped_trace_ids(scoped_trace_query: Query, assessment_filters):
    """Find all trace IDs covered by session-scoped assessments matching the given filters.

    The supplied trace query must be limited to the active workspace and requested experiments.

    Two-step approach:
    1. Find session IDs that have a matching session-scoped assessment.
    2. Find all trace IDs belonging to those sessions.
    """
    session_ids = (
        scoped_trace_query
        .with_entities(SqlTraceInfo.session_id)
        .join(SqlAssessments, SqlAssessments.trace_id == SqlTraceInfo.request_id)
        .filter(
            SqlTraceInfo.session_id.isnot(None),
            *assessment_filters,
            SqlAssessments.assessment_metadata.isnot(None),
            SqlAssessments.assessment_metadata.contains(f'"{TraceMetadataKey.TRACE_SESSION}":'),
        )
    )
    return scoped_trace_query.with_entities(SqlTraceInfo.request_id).filter(
        SqlTraceInfo.session_id.in_(session_ids),
    )


def _get_filter_clauses_for_search_traces(filter_string, session, dialect, scoped_trace_query):
    """
    Creates trace attribute filters and subqueries that will be inner-joined
    to SqlTraceInfo to act as multi-clause filters and return them as a tuple.
    Also extracts run_id filter if present for special handling.

    Returns:
        attribute_filters: Direct filters on SqlTraceInfo attributes
        non_attribute_filters: Subqueries for tags and metadata
        span_attribute_filters: Direct filters on SqlSpan
        span_filters: Subqueries for non-SqlSpan filters
        run_id_filter: Special run_id value for linked trace handling
    """
    attribute_filters = []
    non_attribute_filters = []
    span_attribute_filters = []
    span_filters = []
    run_id_filter = None
    span_start_time_lower_bound_ms = None
    skill_identities = []

    for clause in _parse_trace_filter(filter_string):
        key_type = clause.key_type
        key_name = clause.key
        value = clause.value
        comparator = clause.comparator.upper()

        if key_type == SearchTraceUtils._ATTRIBUTE_IDENTIFIER and key_name == "skill":
            skill_identities.append(SearchTraceUtils._parse_skill_filter_identity(value))
            continue

        # Check if this is an issue filter (stored in assessments table)
        # Note: Issue filters use the format 'issue.id = "issue-123"', which differs
        # from assessment filters that use 'feedback/expectation.<key_name> <operator> <value>'.
        # Issue filters match on issue ID, which is the assessment name instead of value.
        if SearchTraceUtils.is_issue(key_type, key_name, comparator):
            # Query assessments table for issue references
            # IssueReference assessments have assessment_type='issue' and name=issue_id
            issue_subquery = (
                session
                .query(SqlAssessments.trace_id.label("request_id"))
                .filter(
                    SqlAssessments.assessment_type == "issue",
                    SqlAssessments.name == value,
                )
                .distinct()
                .subquery()
            )
            span_filters.append(issue_subquery)
            continue

        if SearchTraceUtils.is_attribute(key_type, key_name, comparator):
            if key_name == "timestamp_ms" and comparator in (">", ">="):
                span_start_time_lower_bound_ms = (
                    value
                    if span_start_time_lower_bound_ms is None
                    else max(span_start_time_lower_bound_ms, value)
                )
            if key_name in ("end_time_ms", "end_time"):
                # end_time = timestamp_ms + execution_time_ms
                attribute = SqlTraceInfo.timestamp_ms + func.coalesce(
                    SqlTraceInfo.execution_time_ms, 0
                )
            else:
                attribute = getattr(SqlTraceInfo, key_name)
            attr_filter = SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                attribute, value
            )
            attribute_filters.append(attr_filter)
        else:
            if SearchTraceUtils.is_tag(key_type, comparator) and key_name == TraceTagKey.TRACE_NAME:
                if comparator == "IS NULL":
                    attribute_filters.append(SqlTraceInfo.trace_name.is_(None))
                elif comparator == "IS NOT NULL":
                    attribute_filters.append(SqlTraceInfo.trace_name.isnot(None))
                else:
                    attribute_filters.append(
                        SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                            SqlTraceInfo.trace_name, value
                        )
                    )
                continue
            if (
                SearchTraceUtils.is_request_metadata(key_type, comparator)
                and key_name == TraceMetadataKey.TRACE_SESSION
            ):
                if comparator == "IS NULL":
                    attribute_filters.append(SqlTraceInfo.session_id.is_(None))
                elif comparator == "IS NOT NULL":
                    attribute_filters.append(SqlTraceInfo.session_id.isnot(None))
                else:
                    attribute_filters.append(
                        SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                            SqlTraceInfo.session_id, value
                        )
                    )
                continue
            if (
                SearchTraceUtils.is_request_metadata(key_type, comparator)
                and key_name in TRACE_ANALYTICS_COLUMNS_BY_METADATA_KEY
            ):
                attribute_filters.append(
                    get_trace_analytics_metadata_filter(key_name, comparator, value, SqlTraceInfo)
                )
                continue
            # Check if this is a run_id filter (stored as SOURCE_RUN in metadata)
            if (
                SearchTraceUtils.is_request_metadata(key_type, comparator)
                and key_name == TraceMetadataKey.SOURCE_RUN
                and comparator == "="
            ):
                run_id_filter = value
                # Don't add run_id filter to non_attribute_filters since we handle it specially
                continue

            if SearchTraceUtils.is_tag(key_type, comparator):
                # Special handling for prompts filter: only support exact match with name/version
                # Uses EntityAssociation table for linkage
                if key_name == TraceTagKey.LINKED_PROMPTS:
                    # Only support = comparator for prompts filter
                    if comparator != "=":
                        raise MlflowException(
                            f"Invalid comparator '{comparator}' for prompts filter. "
                            "Only '=' is supported with format: prompt = \"name/version\"",
                            error_code=INVALID_PARAMETER_VALUE,
                        )
                    # Parse the filter value to extract name/version
                    # Expected format: "name/version"
                    if value.count("/") != 1:
                        raise MlflowException(
                            f"Invalid prompts filter value '{value}'. "
                            'Expected format: prompt = "name/version"',
                            error_code=INVALID_PARAMETER_VALUE,
                        )
                    # Query EntityAssociation table for trace<>prompt linkage
                    # The prompt version ID is stored as "name/version"
                    prompt_id = value
                    association_subquery = (
                        session
                        .query(SqlEntityAssociation.source_id.label("request_id"))
                        .filter(
                            SqlEntityAssociation.source_type == EntityAssociationType.TRACE,
                            SqlEntityAssociation.destination_type
                            == EntityAssociationType.PROMPT_VERSION,
                            SqlEntityAssociation.destination_id == prompt_id,
                        )
                        .distinct()
                        .subquery()
                    )
                    span_filters.append(association_subquery)
                    continue
                if comparator in ("IS NULL", "IS NOT NULL"):
                    tag_exists_subquery = session.query(SqlTraceTag.request_id).filter(
                        SqlTraceTag.request_id == SqlTraceInfo.request_id,
                        SqlTraceTag.key == key_name,
                    )
                    if comparator == "IS NULL":
                        attribute_filters.append(~tag_exists_subquery.exists())
                    else:
                        attribute_filters.append(tag_exists_subquery.exists())
                    continue
                entity = SqlTraceTag
            elif SearchTraceUtils.is_request_metadata(key_type, comparator):
                # Handle IS NULL / IS NOT NULL for metadata
                if comparator in ("IS NULL", "IS NOT NULL"):
                    metadata_exists_subquery = session.query(SqlTraceMetadata.request_id).filter(
                        SqlTraceMetadata.request_id == SqlTraceInfo.request_id,
                        SqlTraceMetadata.key == key_name,
                    )
                    if comparator == "IS NULL":
                        attribute_filters.append(~metadata_exists_subquery.exists())
                    else:
                        attribute_filters.append(metadata_exists_subquery.exists())
                    continue
                entity = SqlTraceMetadata
            elif SearchTraceUtils.is_span(key_type, key_name, comparator):
                # Spans have specialized columns (name, type, status) unlike tags/metadata
                # which have key-value structure, so we need specialized handling

                # Handle span.attributes.<attribute> format
                if key_name.startswith("attributes."):
                    attr_name = SearchTraceUtils._trim_backticks(key_name[len("attributes.") :])
                    # Search within the content JSON for the specific attribute
                    # TODO: we should improve this by saving only the attributes into the table.
                    if comparator == "RLIKE":
                        # For RLIKE, transform the user pattern to match within JSON structure
                        # The JSON structure is: "<attr>": "\"<value>\""
                        # Values are JSON-encoded strings with escaped quotes
                        transformed_value = value
                        if value.startswith("^"):
                            transformed_value = transformed_value[1:]
                            search_prefix = '"\\\\"'
                        else:
                            search_prefix = '"\\\\".*'
                        if value.endswith("$"):
                            transformed_value = transformed_value[:-1]
                            search_suffix = '\\\\"'
                        else:
                            search_suffix = ""
                        search_pattern = (
                            f'"{attr_name}": {search_prefix}{transformed_value}{search_suffix}'
                        )
                        val_filter = SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                            SqlSpan.content, search_pattern
                        )
                    else:
                        # For LIKE/ILIKE, use wildcards for broad matching
                        val_filter = SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                            SqlSpan.content, f'%"{attr_name}"{value}%'
                        )
                else:
                    span_column = getattr(SqlSpan, key_name)
                    escape = (
                        "\\" if key_name in {"name", "type"} and comparator == "ILIKE" else None
                    )
                    val_filter = SearchTraceUtils.get_sql_comparison_func(
                        comparator, dialect, ilike_escape=escape
                    )(span_column, value)
                span_attribute_filters.append(val_filter)
                continue
            elif SearchTraceUtils.is_assessment(key_type, key_name, comparator):
                # Create subquery to find traces with matching assessments
                # Filter by assessment name and check the value
                assessment_filters = [
                    SqlAssessments.assessment_type == key_type,
                    SqlAssessments.name == key_name,
                    SqlAssessments.valid == sqlalchemy.true(),
                ]
                if comparator in ("IS NULL", "IS NOT NULL"):
                    assessment_exists_subquery = session.query(SqlAssessments.trace_id).filter(
                        SqlAssessments.trace_id == SqlTraceInfo.request_id,
                        *assessment_filters,
                    )
                    session_covered = _get_session_scoped_trace_ids(
                        scoped_trace_query, assessment_filters
                    )

                    if comparator == "IS NULL":
                        exists_clause = assessment_exists_subquery.exists()
                        attribute_filters.append(
                            sqlalchemy.and_(
                                ~exists_clause,
                                SqlTraceInfo.request_id.notin_(session_covered),
                            )
                        )
                    else:
                        direct_matches = (
                            session
                            .query(SqlAssessments.trace_id.label("request_id"))
                            .filter(*assessment_filters)
                            .distinct()
                        )
                        combined = direct_matches.union(session_covered).subquery()
                        span_filters.append(combined)
                    continue

                # Other comparators: filter by value
                if comparator in ("<", "<=", ">", ">="):
                    value_filter = sqlalchemy.and_(
                        SqlAssessments.is_numeric_value == sqlalchemy.true(),
                        SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                            SqlAssessments.aggregate_value, value
                        ),
                    )
                else:
                    value_filter = SearchTraceUtils._get_sql_json_comparison_func(
                        comparator, dialect
                    )(SqlAssessments.value, value)
                assessment_filters_with_value = [*assessment_filters, value_filter]
                direct_matches = (
                    session
                    .query(SqlAssessments.trace_id.label("request_id"))
                    .filter(*assessment_filters_with_value)
                    .distinct()
                )
                session_siblings = _get_session_scoped_trace_ids(
                    scoped_trace_query, assessment_filters_with_value
                )
                feedback_subquery = direct_matches.union(session_siblings).subquery()
                span_filters.append(feedback_subquery)
                continue
            else:
                raise MlflowException(
                    f"Invalid search expression type '{key_type}'",
                    error_code=INVALID_PARAMETER_VALUE,
                )

            key_filter = SearchTraceUtils.get_sql_comparison_func("=", dialect)(
                entity.key, key_name
            )
            val_filter = SearchTraceUtils.get_sql_comparison_func(comparator, dialect)(
                entity.value, value
            )
            non_attribute_filters.append(
                session.query(entity).filter(key_filter, val_filter).subquery()
            )

    if skill_identities:
        default_workspace = get_request_workspace() or DEFAULT_WORKSPACE_NAME

        # Use one correlated EXISTS per identity so different skill predicates can match
        # different link rows within the same trace.
        for workspace, organization, name, version in skill_identities:
            skill_link_filters = [SqlSpanSkillLink.trace_id == SqlTraceInfo.request_id]
            skill_link_filters.append(
                SearchTraceUtils.get_sql_comparison_func("=", dialect)(
                    SqlSpanSkillLink.skill_workspace, workspace or default_workspace
                )
            )
            skill_link_filters.append(
                SearchTraceUtils.get_sql_comparison_func("=", dialect)(
                    SqlSpanSkillLink.skill_organization, organization
                )
            )
            skill_link_filters.append(
                SearchTraceUtils.get_sql_comparison_func("=", dialect)(
                    SqlSpanSkillLink.skill_name, name
                )
            )
            if version is not None:
                skill_link_filters.append(SqlSpanSkillLink.skill_version == version)
            attribute_filters.append(exists().where(*skill_link_filters))

    if span_attribute_filters:
        span_scope_filters = [SqlSpan.experiment_id == SqlTraceInfo.experiment_id]
        if span_start_time_lower_bound_ms is not None:
            # Allow minor clock skew between trace and span timestamps while still pruning spans
            # that are well outside the trace search range.
            span_start_time_lower_bound_ns = (
                span_start_time_lower_bound_ms - _SPAN_SEARCH_TIMESTAMP_TOLERANCE_MS
            ) * 1_000_000
            span_scope_filters.append(
                SqlSpan.start_time_unix_nano >= span_start_time_lower_bound_ns
            )
        span_attribute_filters[:] = [*span_scope_filters, *span_attribute_filters]

    return (
        attribute_filters,
        non_attribute_filters,
        span_attribute_filters,
        span_filters,
        run_id_filter,
    )


def _get_search_datasets_filter_clauses(parsed_filters, dialect):
    """
    Creates evaluation dataset attribute filters and non-attribute filters for tags.
    """
    attribute_filters = []
    non_attribute_filters = []

    for f in parsed_filters:
        type_ = f["type"]
        key = f["key"]
        comparator = f["comparator"]
        value = f["value"]

        if type_ == "attribute":
            if (
                SearchEvaluationDatasetsUtils.is_string_attribute(type_, key, comparator)
                and comparator not in ("=", "!=", "LIKE", "ILIKE")
                and not (key == "name" and comparator == "IN")
            ):
                raise MlflowException.invalid_parameter_value(
                    f"Invalid comparator for string attribute: {comparator}"
                )
            if key in SearchEvaluationDatasetsUtils.NUMERIC_ATTRIBUTES:
                if (
                    comparator
                    not in SearchEvaluationDatasetsUtils.VALID_NUMERIC_ATTRIBUTE_COMPARATORS
                ):
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid comparator for numeric attribute: {comparator}"
                    )
                if isinstance(value, float):
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid value for numeric attribute '{key}': {str(value)!r}"
                    )
                try:
                    value = int(value)
                except (TypeError, ValueError):
                    raise MlflowException.invalid_parameter_value(
                        f"Invalid value for numeric attribute '{key}': {value!r}"
                    )
            attr = getattr(SqlEvaluationDataset, key)
            attr_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(attr, value)
            attribute_filters.append(attr_filter)
        elif type_ == "tag":
            if comparator not in ("=", "!=", "LIKE", "ILIKE"):
                raise MlflowException.invalid_parameter_value(
                    f"Invalid comparator for tag: {comparator}"
                )
            val_filter = SearchUtils.get_sql_comparison_func(comparator, dialect)(
                SqlEvaluationDatasetTag.value, value
            )
            key_filter = SearchUtils.get_sql_comparison_func("=", dialect)(
                SqlEvaluationDatasetTag.key, key
            )
            non_attribute_filters.append(
                select(SqlEvaluationDatasetTag).filter(key_filter, val_filter).subquery()
            )
        else:
            raise MlflowException.invalid_parameter_value(f"Invalid token type: {type_}")

    return attribute_filters, non_attribute_filters


def _get_search_issues_filter_clauses(parsed_filters, dialect):
    """
    Creates filter clauses for searching issues.

    Args:
        parsed_filters: List of parsed filter dictionaries from SearchIssuesUtils
        dialect: Database dialect for SQL comparison functions

    Returns:
        List of SQLAlchemy filter clauses
    """
    filter_clauses = []

    for f in parsed_filters:
        key = f["key"]
        comparator = f["comparator"]
        value = f["value"]

        # Get the appropriate SqlIssue attribute
        attr = getattr(SqlIssue, key)

        # Use SearchUtils to get the comparison function and apply it
        filter_clause = SearchUtils.get_sql_comparison_func(comparator, dialect)(attr, value)
        filter_clauses.append(filter_clause)

    return filter_clauses


def _get_search_datasets_order_by_clauses(order_by):
    """
    Creates order by clauses for searching evaluation datasets.
    """
    if not order_by:
        order_by = ["created_time DESC"]

    order_by_clauses = []

    for order in order_by:
        type_, key, ascending = (
            SearchEvaluationDatasetsUtils.parse_order_by_for_search_evaluation_datasets(order)
        )
        if type_ == "attribute":
            field = key
        else:
            raise MlflowException.invalid_parameter_value(f"Invalid order_by entity: {type_}")

        order_by_clauses.append((getattr(SqlEvaluationDataset, field), ascending))

    # Add a tie-breaker
    if not any(col == SqlEvaluationDataset.dataset_id for col, _ in order_by_clauses):
        order_by_clauses.append((SqlEvaluationDataset.dataset_id, False))

    return [col.asc() if ascending else col.desc() for col, ascending in order_by_clauses]


def _try_parse_json_string(value: str) -> str:
    try:
        parsed = json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value
    return parsed if isinstance(parsed, str) else value


def _span_aggregation_node(
    span_id: str, parent_span_id: str | None, attributes: dict[str, Any], attribute_key: str
) -> SpanAggregationNode:
    """
    Build the aggregation node for a span, whether it comes from the incoming batch or a
    stored span row. Span attributes may hold the usage/cost payload either as a dict or as
    a JSON string, depending on how the span reached the store.
    """
    value = attributes.get(attribute_key)
    if isinstance(value, str):
        value = try_json_loads(value)
    return SpanAggregationNode(
        span_id=span_id,
        parent_id=parent_span_id,
        data=value if isinstance(value, dict) else None,
    )


@dataclass
class _TraceAggregate:
    """Pre-computed per-trace aggregates used by log_spans() to minimize DB round-trips."""

    min_start_ms: int
    max_end_ms: int | None
    root_span_status: str | None
    trace_status: str
    aggregated_token_usage: dict[str, Any] = field(default_factory=dict)
    aggregated_cost: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    user_id: str | None = None
    root_span_dict: dict[str, Any] | None = None
    # User-defined tags from mlflow.update_current_trace(tags=...) carried via OTLP export
    trace_tags: dict[str, str] = field(default_factory=dict)
    # Per-span usage/cost nodes of this batch, kept so pre-existing traces can recompute
    # the tree-aware aggregate across batches (batch nodes + spans already in the DB).
    usage_nodes: list[SpanAggregationNode] = field(default_factory=list)
    cost_nodes: list[SpanAggregationNode] = field(default_factory=list)


# Maximum number of attempts to create trace_info rows in log_spans() Phase 2.
# Each IntegrityError means start_trace() raced ahead of us; we roll back and
# re-fetch before retrying. 10 attempts reduces span drops in high-concurrency
# scenarios without significant backend load increase (log_spans runs async).
_LOG_SPANS_MAX_TRACE_CREATE_RETRIES = 10
