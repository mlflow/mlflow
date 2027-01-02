import hashlib
import json
import os
import sys
import urllib.parse
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

import pytest
from flask import Flask, Response, g, request
from opentelemetry.sdk.trace import ReadableSpan as OTelReadableSpan
from werkzeug.exceptions import RequestedRangeNotSatisfiable

import mlflow
import mlflow.server
from mlflow.entities import (
    Experiment,
    FallbackStrategy,
    GatewayBudgetPolicy,
    GatewayModelDefinition,
    Issue,
    IssueSeverity,
    IssueStatus,
    RunStatus,
    ScorerVersion,
    Span,
    Trace,
    TraceData,
    TraceInfo,
    TraceState,
    ViewType,
)
from mlflow.entities._job import Job as JobEntity
from mlflow.entities._job_status import JobStatus
from mlflow.entities.gateway_budget_policy import (
    BudgetAction,
    BudgetDuration,
    BudgetDurationUnit,
    BudgetTargetScope,
    BudgetUnit,
)
from mlflow.entities.gateway_secrets import GatewaySecretInfo
from mlflow.entities.model_registry import (
    ModelVersion,
    ModelVersionTag,
    PromptVersion,
    RegisteredModel,
    RegisteredModelTag,
)
from mlflow.entities.model_registry.prompt_version import IS_PROMPT_TAG_KEY, PROMPT_TEXT_TAG_KEY
from mlflow.entities.multipart_upload import CreateMultipartUploadResponse
from mlflow.entities.presigned_download import PresignedDownloadUrlResponse
from mlflow.entities.presigned_upload import CreatePresignedUploadResponse
from mlflow.entities.trace_info_v2 import TraceInfoV2
from mlflow.entities.trace_location import TraceLocation as EntityTraceLocation
from mlflow.entities.trace_metrics import (
    AggregationType,
    MetricAggregation,
    MetricDataPoint,
    MetricViewType,
)
from mlflow.entities.trace_status import TraceStatus
from mlflow.environment_variables import (
    MLFLOW_ALLOW_UNSAFE_SQLITE_RLIKE,
    MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES,
    MLFLOW_ENABLE_WORKSPACES,
)
from mlflow.exceptions import (
    MlflowException,
    MlflowNotImplementedException,
    MlflowTracingException,
)
from mlflow.gateway.budget_tracker.in_memory import InMemoryBudgetTracker
from mlflow.gateway.provider_registry import provider_registry
from mlflow.gateway.providers.openai import OpenAIProvider
from mlflow.genai.discovery.job import invoke_issue_detection_job
from mlflow.genai.discovery.schedule import DetectionCadence, DetectionSchedule, ScheduleModel
from mlflow.genai.judges import make_judge
from mlflow.genai.review_queues import ReviewQueueType
from mlflow.genai.review_queues.review_queues import (
    ReviewItemType,
    ReviewQueue,
    ReviewQueueItem,
    ReviewStatus,
)
from mlflow.genai.scorers import Completeness
from mlflow.genai.scorers.base import _UnexecutedDecoratorScorer
from mlflow.genai.scorers.online.entities import OnlineScoringConfig
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    NOT_IMPLEMENTED,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
from mlflow.protos.issues_pb2 import (
    CreateIssue,
    SearchIssues,
    UpdateIssue,
)
from mlflow.protos.model_registry_pb2 import (
    CreateModelVersion,
    CreateRegisteredModel,
    DeleteModelVersion,
    DeleteModelVersionTag,
    DeleteRegisteredModel,
    DeleteRegisteredModelAlias,
    DeleteRegisteredModelTag,
    GetLatestVersions,
    GetModelVersion,
    GetModelVersionByAlias,
    GetModelVersionDownloadUri,
    GetRegisteredModel,
    RenameRegisteredModel,
    SearchModelVersions,
    SearchRegisteredModels,
    SetModelVersionTag,
    SetRegisteredModelAlias,
    SetRegisteredModelTag,
    TransitionModelVersionStage,
    UpdateModelVersion,
    UpdateRegisteredModel,
)
from mlflow.protos.prompt_optimization_pb2 import (
    OPTIMIZER_TYPE_GEPA,
    OPTIMIZER_TYPE_METAPROMPT,
    OPTIMIZER_TYPE_UNSPECIFIED,
)
from mlflow.protos.review_queues_pb2 import (
    CreateReviewQueue,
    GetOrCreateUserQueue,
    SetReviewQueueItemStatus,
    UpdateReviewQueue,
)
from mlflow.protos.service_pb2 import (
    BatchGetTraceInfos,
    BatchGetTraces,
    CalculateTraceFilterCorrelation,
    CreateExperiment,
    CreateGatewayEndpoint,
    CreateGatewayModelDefinition,
    CreateGatewaySecret,
    CreatePresignedUploadUrl,
    DeleteScorer,
    DeleteTraceTag,
    DeleteTraceTagV3,
    EndTrace,
    GatewayEndpoint,
    GetGatewayEndpoint,
    GetScorer,
    GetTrace,
    LinkPromptsToTrace,
    ListScorers,
    ListScorerVersions,
    LogMetric,
    LogParam,
    QueryTraceMetrics,
    RegisterScorer,
    SearchExperiments,
    SearchLoggedModels,
    SearchRuns,
    SearchTraces,
    SearchTracesV3,
    SetExperimentTag,
    SetTag,
    SetTraceTag,
    SetTraceTagV3,
    StartTrace,
    StartTraceV3,
    TraceLocation,
    TraceTag,
    UpdateGatewayEndpoint,
    UpdateGatewayModelDefinition,
    UpdateGatewaySecret,
    UpdateRun,
)
from mlflow.protos.service_pb2 import (
    FallbackStrategy as ProtoFallbackStrategy,
)
from mlflow.protos.service_pb2 import (
    GatewayModelLinkageType as ProtoGatewayModelLinkageType,
)
from mlflow.protos.service_pb2 import Trace as ProtoTrace
from mlflow.protos.webhooks_pb2 import ListWebhooks
from mlflow.server import (
    ARTIFACT_ROOT_ENV_VAR,
    ARTIFACTS_DESTINATION_ENV_VAR,
    ARTIFACTS_ONLY_ENV_VAR,
    BACKEND_STORE_URI_ENV_VAR,
    SERVE_ARTIFACTS_ENV_VAR,
    app,
)
from mlflow.server.handlers import (
    ARTIFACT_STREAM_CHUNK_SIZE,
    STATIC_PREFIX_ENV_VAR,
    ModelRegistryStoreRegistryWrapper,
    TrackingStoreRegistryWrapper,
    _abort_multipart_upload_artifact,
    _batch_get_trace_infos,
    _batch_get_traces,
    _calculate_trace_filter_correlation,
    _cancel_prompt_optimization_job,
    _complete_multipart_upload_artifact,
    _convert_path_parameter_to_flask_format,
    _create_artifact_file_response,
    _create_dataset_handler,
    _create_experiment,
    _create_gateway_endpoint,
    _create_gateway_model_definition,
    _create_gateway_secret,
    _create_issue,
    _create_model_version,
    _create_multipart_upload_artifact,
    _create_presigned_download_url,
    _create_presigned_upload_url,
    _create_prompt_optimization_job,
    _create_registered_model,
    _create_review_queue,
    _create_temp_artifact_file_response,
    _create_workspace_handler,
    _delete_artifact_mlflow_artifacts,
    _delete_dataset_handler,
    _delete_dataset_tag_handler,
    _delete_model_version,
    _delete_model_version_tag,
    _delete_registered_model,
    _delete_registered_model_alias,
    _delete_registered_model_tag,
    _delete_scorer,
    _delete_trace_tag,
    _delete_trace_tag_v3,
    _delete_workspace_handler,
    _deprecated_end_trace_v2,
    _deprecated_search_traces_v2,
    _deprecated_start_trace_v2,
    _download_artifact,
    _get_ajax_path,
    _get_dataset_experiment_ids_handler,
    _get_dataset_handler,
    _get_dataset_records_handler,
    _get_gateway_endpoint,
    _get_graphql_auth_middleware,
    _get_issue,
    _get_latest_versions,
    _get_model_version,
    _get_model_version_by_alias,
    _get_model_version_download_uri,
    _get_or_create_user_queue,
    _get_presigned_download_url,
    _get_registered_model,
    _get_request_message,
    _get_rest_path,
    _get_scorer,
    _get_trace,
    _get_trace_artifact_repo,
    _get_workspace_handler,
    _get_workspace_scoped_repo_path_if_enabled,
    _invoke_scorer_handler,
    _link_prompts_to_trace,
    _list_artifacts_for_proxied_run_artifact_root,
    _list_scorer_versions,
    _list_scorers,
    _list_webhooks,
    _list_workspaces_handler,
    _log_batch,
    _query_trace_metrics,
    _raw_request_has_field,
    _register_scorer,
    _rename_registered_model,
    _response_with_file_attachment_headers,
    _search_evaluation_datasets_handler,
    _search_experiments,
    _search_issues,
    _search_logged_models,
    _search_model_versions,
    _search_registered_models,
    _search_runs,
    _search_traces_v3,
    _send_artifact,
    _set_dataset_tags_handler,
    _set_experiment_tag,
    _set_model_version_tag,
    _set_registered_model_alias,
    _set_registered_model_tag,
    _set_review_queue_item_status,
    _set_trace_tag,
    _set_trace_tag_v3,
    _start_trace_v3,
    _transition_stage,
    _update_gateway_endpoint,
    _update_gateway_model_definition,
    _update_gateway_secret,
    _update_issue,
    _update_model_version,
    _update_registered_model,
    _update_review_queue,
    _update_workspace_handler,
    _upload_artifact,
    _upsert_dataset_records_handler,
    _validate_source_model,
    _validate_source_run,
    _validate_trace_ids_in_experiment,
    catch_mlflow_exception,
    get_artifact_handler,
    get_endpoints,
    get_logged_model_artifact_handler,
    get_model_version_artifact_handler,
    get_trace_artifact_handler,
    get_ui_telemetry_handler,
    initialize_workspace_store,
    post_ui_telemetry_handler,
    search_runs_impl,
    upload_artifact_handler,
)
from mlflow.store._unity_catalog.registry.rest_store import UcModelRegistryStore
from mlflow.store.artifact.artifact_repo import (
    ArtifactRepository,
    MultipartDownloadMixin,
    PresignedUploadMixin,
)
from mlflow.store.artifact.azure_blob_artifact_repo import AzureBlobArtifactRepository
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository
from mlflow.store.artifact.s3_artifact_repo import S3ArtifactRepository
from mlflow.store.db.db_types import MSSQL, MYSQL, POSTGRES, SQLITE
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.model_registry import (
    SEARCH_MODEL_VERSION_MAX_RESULTS_THRESHOLD,
    SEARCH_REGISTERED_MODEL_MAX_RESULTS_DEFAULT,
)
from mlflow.store.model_registry.rest_store import RestStore as ModelRegistryRestStore
from mlflow.store.model_registry.sqlalchemy_store import SqlAlchemyStore as RegistryStore
from mlflow.store.tracking import MAX_RESULTS_QUERY_TRACE_METRICS, SEARCH_MAX_RESULTS_THRESHOLD
from mlflow.store.tracking.databricks_rest_store import DatabricksTracingRestStore
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.telemetry.schemas import Record, Status
from mlflow.tracing.analysis import TraceFilterCorrelationResult
from mlflow.tracing.constant import SpansLocation, TraceTagKey
from mlflow.tracing.utils import build_otel_context
from mlflow.utils.mlflow_tags import (
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_CUSTOM_VIEW_TAG_PREFIX,
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_IDEMPOTENCY_KEY,
    MLFLOW_ISSUE_DETECTION_JOB_ID,
    MLFLOW_ISSUE_DETECTION_PRIORITIES,
    MLFLOW_ISSUE_DETECTION_SCHEDULE,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)
from mlflow.utils.proto_json_utils import message_to_json
from mlflow.utils.rest_utils import MlflowHostCreds
from mlflow.utils.server_info import (
    SERVER_INFO_ARTIFACT_SERVING_ENABLED,
    SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY,
    SERVER_INFO_MODEL_ARTIFACT_PRESIGNED_DOWNLOADS_SUPPORTED,
    SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED,
    SERVER_INFO_MULTIPART_UPLOADS_ENABLED,
    SERVER_INFO_PRESIGNED_UPLOAD_MODEL_ID_SUPPORTED,
    SERVER_INFO_PRESIGNED_UPLOAD_RUN_ID_SUPPORTED,
    SERVER_INFO_SKILL_CONTENT_MAX_FILES,
    SERVER_INFO_SKILL_CONTENT_MAX_SIZE,
    SERVER_INFO_STORE_TYPE,
    SERVER_INFO_TRACE_ARCHIVAL_ENABLED,
    SERVER_INFO_TRACE_SEARCH_REGEX_SUPPORTED,
    SERVER_INFO_WORKSPACES_ENABLED,
)
from mlflow.utils.validation import (
    MAX_BATCH_LOG_REQUEST_SIZE,
    MAX_CUSTOM_VIEWS_PER_EXPERIMENT,
    MAX_DATASET_RECORDS_PER_UPSERT,
)
from mlflow.utils.workspace_context import WorkspaceContext, get_request_workspace
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME


@pytest.fixture
def mock_get_request_message():
    with mock.patch("mlflow.server.handlers._get_request_message") as m:
        yield m


@pytest.fixture
def mock_get_request_json():
    with mock.patch("mlflow.server.handlers._get_request_json") as m:
        yield m


@pytest.fixture
def mock_tracking_store():
    with mock.patch("mlflow.server.handlers._get_tracking_store") as m:
        mock_store = mock.MagicMock()
        # A store with nothing in it reads as empty rather than as a truthy MagicMock, which
        # callers that branch on "did this search find anything" would otherwise take as a hit.
        mock_store.search_runs.return_value = []
        m.return_value = mock_store
        yield mock_store


@pytest.fixture
def mock_model_registry_store():
    with mock.patch("mlflow.server.handlers._get_model_registry_store") as m:
        mock_store = mock.MagicMock()
        mock_store.list_webhooks_by_event.return_value = PagedList([], None)
        mock_store.get_registered_model.return_value._is_prompt.return_value = False
        m.return_value = mock_store
        yield mock_store


@pytest.fixture
def enable_serve_artifacts(monkeypatch):
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")


@pytest.fixture
def mock_evaluation_dataset():
    from mlflow.protos.datasets_pb2 import Dataset as ProtoDataset

    dataset = mock.MagicMock()
    dataset.dataset_id = "d-1234567890abcdef1234567890abcdef"
    dataset.name = "test_dataset"
    dataset.digest = "abc123"
    dataset.created_time = 1234567890
    dataset.last_update_time = 1234567890
    dataset.created_by = "test_user"
    dataset.last_updated_by = "test_user"
    dataset.tags = {"env": "test", "version": "1.0"}
    dataset.experiment_ids = ["0", "1"]
    dataset._records = []
    dataset.schema = json.dumps({
        "inputs": {"question": "string"},
        "expectations": {"accuracy": "float"},
    })
    dataset.profile = json.dumps({"record_count": 0})

    proto_dataset = ProtoDataset()
    proto_dataset.dataset_id = dataset.dataset_id
    proto_dataset.name = dataset.name
    proto_dataset.digest = dataset.digest
    proto_dataset.created_time = dataset.created_time
    proto_dataset.last_update_time = dataset.last_update_time
    proto_dataset.created_by = dataset.created_by
    proto_dataset.last_updated_by = dataset.last_updated_by
    proto_dataset.schema = dataset.schema
    proto_dataset.profile = dataset.profile

    dataset.to_proto = mock.MagicMock(return_value=proto_dataset)

    return dataset


@pytest.fixture
def mock_telemetry_config_cache():
    with mock.patch("mlflow.server.handlers._telemetry_config_cache", {}) as m:
        yield m


@pytest.fixture
def bypass_telemetry_env_check(monkeypatch):
    monkeypatch.setattr(mlflow.telemetry.utils, "_IS_MLFLOW_TESTING_TELEMETRY", False)
    monkeypatch.setattr(mlflow.telemetry.utils, "_IS_IN_CI_ENV_OR_TESTING", False)
    monkeypatch.setattr(mlflow.telemetry.utils, "_IS_MLFLOW_DEV_VERSION", False)


@pytest.fixture
def mock_job_store():
    with mock.patch("mlflow.server.handlers._get_job_store") as m:
        mock_store = mock.MagicMock()
        m.return_value = mock_store
        yield mock_store


def _create_mock_job(
    job_id="job-123",
    job_name="optimize_prompts",
    status_name="PENDING",
    params=None,
    result=None,
    creation_time=1234567890000,
    status_details=None,
    error_message=None,
    status_message=None,
    progress=None,
    progress_updated_at=None,
):
    from mlflow.entities._job import Job
    from mlflow.entities._job_status import JobStatus

    if params is None:
        params = {
            "experiment_id": "exp-123",
            "prompt_uri": "prompts:/my-prompt/1",
            "run_id": "run-456",
        }

    return Job(
        job_id=job_id,
        creation_time=creation_time,
        job_name=job_name,
        params=json.dumps(params),
        timeout=None,
        status=JobStatus.from_str(status_name),
        result=json.dumps(result) if result and status_name == "SUCCEEDED" else result,
        retry_count=0,
        last_update_time=creation_time,
        status_details=status_details,
        error_message=error_message,
        status_message=status_message,
        progress=progress,
        progress_updated_at=progress_updated_at,
    )


def _create_mock_run(run_id="run-456", params=None, metrics=None):
    mock_run = mock.MagicMock()
    mock_run.info.run_id = run_id
    mock_run.data.params = params or {}
    mock_run.data.metrics = metrics or {}
    return mock_run


def test_health():
    with app.test_client() as c:
        response = c.get("/health")
        assert response.status_code == 200
        assert response.get_data().decode() == "OK"


def test_version():
    with app.test_client() as c:
        response = c.get("/version")
        assert response.status_code == 200
        assert response.get_data().decode() == mlflow.__version__


def test_server_info():
    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_STORE_TYPE] == "SqlStore"
        assert data[SERVER_INFO_WORKSPACES_ENABLED] is False
        assert data[SERVER_INFO_TRACE_ARCHIVAL_ENABLED] is False
        assert data[SERVER_INFO_PRESIGNED_UPLOAD_RUN_ID_SUPPORTED] is True
        assert data[SERVER_INFO_PRESIGNED_UPLOAD_MODEL_ID_SUPPORTED] is True
        assert data[SERVER_INFO_MODEL_ARTIFACT_PRESIGNED_DOWNLOADS_SUPPORTED] is True


@pytest.mark.parametrize("allow_sqlite_rlike", [False, True])
@pytest.mark.parametrize("db_type", [SQLITE, MSSQL, MYSQL, POSTGRES])
def test_server_info_trace_search_regex_supported(monkeypatch, db_type, allow_sqlite_rlike):
    monkeypatch.setenv(MLFLOW_ALLOW_UNSAFE_SQLITE_RLIKE.name, str(allow_sqlite_rlike))
    monkeypatch.setattr(mlflow.server.handlers._get_tracking_store(), "db_type", db_type)
    supported = allow_sqlite_rlike if db_type == SQLITE else db_type in (MYSQL, POSTGRES)
    with app.test_client() as client:
        response = client.get("/api/3.0/mlflow/server-info")
        assert response.get_json()[SERVER_INFO_TRACE_SEARCH_REGEX_SUPPORTED] is supported


def test_server_info_advertises_configured_tracking_auth(monkeypatch):
    monkeypatch.delenv("MLFLOW_SERVER_INFO_TRACKING_AUTH", raising=False)
    monkeypatch.setenv("MLFLOW_TRACKING_AUTH", "server-outbound-provider")
    with app.test_client() as c:
        assert c.get("/api/3.0/mlflow/server-info").get_json()["tracking_auth"] == ""

        monkeypatch.setenv("MLFLOW_SERVER_INFO_TRACKING_AUTH", "kubernetes")
        assert c.get("/api/3.0/mlflow/server-info").get_json()["tracking_auth"] == "kubernetes"


def test_server_info_trace_archival_enabled(monkeypatch):
    monkeypatch.setattr(
        "mlflow.server.handlers.get_trace_archival_server_config",
        mock.Mock(return_value=mock.Mock(enabled=True)),
    )
    monkeypatch.setattr("mlflow.server.handlers._store_supports_trace_archival", lambda store: True)

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_TRACE_ARCHIVAL_ENABLED] is True


def test_server_info_handles_invalid_trace_archival_config(monkeypatch):
    monkeypatch.setattr(
        "mlflow.server.handlers.get_trace_archival_server_config",
        mock.Mock(
            side_effect=MlflowException.invalid_parameter_value("invalid trace archival config")
        ),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_TRACE_ARCHIVAL_ENABLED] is False


def test_server_info_handles_unexpected_trace_archival_config_error(monkeypatch):
    monkeypatch.setattr(
        "mlflow.server.handlers.get_trace_archival_server_config",
        mock.Mock(side_effect=RuntimeError("unexpected trace archival config error")),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_TRACE_ARCHIVAL_ENABLED] is False


@pytest.mark.parametrize("available", [True, False])
def test_server_info_advertises_whether_a_schedule_would_run(monkeypatch, available: bool):
    monkeypatch.setattr(
        "mlflow.server.handlers.scheduled_detection_available",
        mock.Mock(return_value=available),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        assert response.get_json()["features_enabled"]["scheduled_issue_detection"] is available


def test_server_info_reports_no_scheduled_detection_when_the_check_itself_fails(monkeypatch):
    monkeypatch.setattr(
        "mlflow.server.handlers.scheduled_detection_available",
        mock.Mock(side_effect=RuntimeError("could not read the job configuration")),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        assert response.get_json()["features_enabled"]["scheduled_issue_detection"] is False


def test_server_info_multipart_capabilities_disabled_by_default():
    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is False
        assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is False
        assert data[SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY] is False


def test_server_info_advertises_presigned_only_mode(monkeypatch):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")

    assert response.status_code == 200
    assert response.get_json()[SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY] is True


def test_server_info_artifacts_only_skips_tracking_store_and_advertises_artifact_capabilities(
    monkeypatch,
):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin, MultipartUploadMixin

    class _FakeMultipartArtifactRepo(MultipartUploadMixin, MultipartDownloadMixin):
        def create_multipart_upload(self, local_file, num_parts, artifact_path=None):
            raise NotImplementedError

        def complete_multipart_upload(self, local_file, upload_id, parts, artifact_path=None):
            raise NotImplementedError

        def abort_multipart_upload(self, local_file, upload_id, artifact_path=None):
            raise NotImplementedError

        def get_download_presigned_url(self, artifact_path, expiration=300):
            raise NotImplementedError

    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")
    monkeypatch.setenv(ARTIFACTS_ONLY_ENV_VAR, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_get_tracking_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=_FakeMultipartArtifactRepo(),
        ) as mock_get_artifact_repo,
        app.test_client() as client,
    ):
        response = client.get("/api/3.0/mlflow/server-info")

    assert response.status_code == 200
    data = response.get_json()
    assert data[SERVER_INFO_STORE_TYPE] is None
    assert data[SERVER_INFO_TRACE_ARCHIVAL_ENABLED] is False
    assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is True
    assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is True
    assert data[SERVER_INFO_ARTIFACTS_PRESIGNED_ONLY] is True
    mock_get_tracking_store.assert_not_called()
    mock_get_artifact_repo.assert_called_once()


@pytest.mark.parametrize(
    ("upload_env", "download_env", "expected_uploads", "expected_downloads"),
    [
        (None, None, False, False),
        ("true", None, True, False),
        (None, "true", False, True),
        ("true", "true", True, True),
        ("false", "false", False, False),
    ],
)
def test_server_info_multipart_capabilities_with_multipart_backend(
    monkeypatch, upload_env, download_env, expected_uploads, expected_downloads
):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin, MultipartUploadMixin

    class _FakeMultipartArtifactRepo(MultipartUploadMixin, MultipartDownloadMixin):
        def create_multipart_upload(self, local_file, num_parts, artifact_path=None):
            raise NotImplementedError

        def complete_multipart_upload(self, local_file, upload_id, parts, artifact_path=None):
            raise NotImplementedError

        def abort_multipart_upload(self, local_file, upload_id, artifact_path=None):
            raise NotImplementedError

        def get_download_presigned_url(self, artifact_path, expiration=300):
            raise NotImplementedError

    for name, value in [
        ("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", upload_env),
        ("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", download_env),
    ]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setattr("mlflow.server.handlers._is_serving_proxied_artifacts", lambda: True)
    monkeypatch.setattr(
        "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
        lambda: _FakeMultipartArtifactRepo(),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is expected_uploads
        assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is expected_downloads


def test_server_info_multipart_capabilities_with_local_backend(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")
    monkeypatch.setattr("mlflow.server.handlers._is_serving_proxied_artifacts", lambda: True)
    monkeypatch.setattr(
        "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
        lambda: mock.Mock(spec=[]),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is False
        assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is False


@pytest.mark.parametrize(
    ("extra_args", "supported"),
    [
        ({"SSECustomerAlgorithm": "AES256", "SSECustomerKey": "customer-key"}, False),
        ({"ServerSideEncryption": "AES256"}, True),
    ],
)
def test_server_info_presigned_capabilities_with_s3_encryption(monkeypatch, extra_args, supported):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", json.dumps(extra_args))
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD", "true")
    monkeypatch.setenv("MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD", "true")
    monkeypatch.setattr("mlflow.server.handlers._is_serving_proxied_artifacts", lambda: True)
    with (
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=S3ArtifactRepository("s3://bucket"),
        ) as get_repo,
        app.test_client() as client,
    ):
        response = client.get("/api/3.0/mlflow/server-info")

    assert response.status_code == 200
    data = response.get_json()
    assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is supported
    assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is supported
    assert data[SERVER_INFO_PRESIGNED_UPLOAD_RUN_ID_SUPPORTED] is supported
    assert data[SERVER_INFO_PRESIGNED_UPLOAD_MODEL_ID_SUPPORTED] is supported
    assert data[SERVER_INFO_MODEL_ARTIFACT_PRESIGNED_DOWNLOADS_SUPPORTED] is supported
    get_repo.assert_called_once()


def test_server_info_artifact_serving_disabled_by_default():
    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        assert response.get_json()[SERVER_INFO_ARTIFACT_SERVING_ENABLED] is False


def test_server_info_artifact_serving_does_not_depend_on_multipart_support(monkeypatch):
    monkeypatch.setattr("mlflow.server.handlers._is_serving_proxied_artifacts", lambda: True)
    # A local artifact repository supports no multipart operations.
    monkeypatch.setattr(
        "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
        lambda: mock.Mock(spec=[]),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_ARTIFACT_SERVING_ENABLED] is True
        assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is False


def test_server_info_reports_skill_content_limits(monkeypatch):
    monkeypatch.setenv("MLFLOW_SKILL_CONTENT_MAX_DECOMPRESSED_SIZE", str(5 * 1024 * 1024))

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_SKILL_CONTENT_MAX_SIZE] == 5 * 1024 * 1024
        assert data[SERVER_INFO_SKILL_CONTENT_MAX_FILES] == 10_000


def test_server_info_omits_skill_content_limits_when_misconfigured(monkeypatch):
    monkeypatch.setenv("MLFLOW_SKILL_CONTENT_MAX_DECOMPRESSED_SIZE", "25MB")

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert SERVER_INFO_SKILL_CONTENT_MAX_SIZE not in data
        assert SERVER_INFO_SKILL_CONTENT_MAX_FILES not in data
        assert data[SERVER_INFO_STORE_TYPE] == "SqlStore"


def test_server_info_multipart_capabilities_handles_repo_error(monkeypatch):
    monkeypatch.setattr("mlflow.server.handlers._is_serving_proxied_artifacts", lambda: True)
    monkeypatch.setattr(
        "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
        mock.Mock(side_effect=KeyError("ARTIFACTS_DESTINATION")),
    )

    with app.test_client() as c:
        response = c.get("/api/3.0/mlflow/server-info")
        assert response.status_code == 200
        data = response.get_json()
        assert data[SERVER_INFO_MULTIPART_UPLOADS_ENABLED] is False
        assert data[SERVER_INFO_MULTIPART_DOWNLOADS_ENABLED] is False


def test_get_endpoints():
    endpoints = get_endpoints()
    create_experiment_endpoint = [e for e in endpoints if e[1] == _create_experiment]
    assert len(create_experiment_endpoint) == 2


def test_convert_path_parameter_to_flask_format():
    converted = _convert_path_parameter_to_flask_format("/mlflow/trace")
    assert "/mlflow/trace" == converted

    converted = _convert_path_parameter_to_flask_format("/mlflow/trace/{request_id}")
    assert "/mlflow/trace/<request_id>" == converted

    converted = _convert_path_parameter_to_flask_format("/mlflow/{foo}/{bar}/{baz}")
    assert "/mlflow/<foo>/<bar>/<baz>" == converted


def test_all_model_registry_endpoints_available():
    endpoints = {handler: method for (path, handler, method) in get_endpoints()}

    # Test that each of the handler is enabled as an endpoint with appropriate method.
    expected_endpoints = {
        "POST": [
            _create_registered_model,
            _create_model_version,
            _rename_registered_model,
            _transition_stage,
        ],
        "PATCH": [_update_registered_model, _update_model_version],
        "DELETE": [_delete_registered_model, _delete_registered_model],
        "GET": [
            _search_model_versions,
            _get_latest_versions,
            _get_registered_model,
            _get_model_version,
            _get_model_version_download_uri,
        ],
    }
    # TODO: efficient mechanism to test endpoint path
    for method, handlers in expected_endpoints.items():
        for handler in handlers:
            assert handler in endpoints
            assert endpoints[handler] == [method]


def test_can_parse_json():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"name": "hello"}
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    assert msg.name == "hello"


def test_can_parse_post_json_with_unknown_fields():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"name": "hello", "WHAT IS THIS FIELD EVEN": "DOING"}
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    assert msg.name == "hello"


@pytest.mark.parametrize(
    "body",
    [
        {"secret_id": "attacker", "secretId": "victim"},
        {"secretId": "victim", "secret_id": "attacker"},
    ],
)
def test_get_request_message_rejects_conflicting_field_aliases(body):
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = body
    with pytest.raises(MlflowException, match="both 'secret_id' and 'secretId'") as exc:
        _get_request_message(UpdateGatewaySecret(), flask_request=request)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("model_configs_key", ["model_configs", "modelConfigs"])
def test_get_request_message_rejects_conflicting_field_aliases_in_nested_messages(
    model_configs_key,
):
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {
        "name": "endpoint",
        model_configs_key: [
            {"model_definition_id": "attacker", "modelDefinitionId": "victim"},
        ],
    }
    with pytest.raises(MlflowException, match="both 'model_definition_id' and 'modelDefinitionId'"):
        _get_request_message(CreateGatewayEndpoint(), flask_request=request)


def test_get_request_message_accepts_a_single_json_name_spelling():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"secretId": "victim", "authConfig": {"api_base": "x"}}
    msg = _get_request_message(UpdateGatewaySecret(), flask_request=request)
    assert msg.secret_id == "victim"
    assert dict(msg.auth_config) == {"api_base": "x"}


@pytest.mark.parametrize(
    ("request_message", "body"),
    [
        (SetTag(), {"run_uuid": "a", "key": "k", "value": "\ud800", "run_id": "b"}),
        (LogParam(), {"run_uuid": "a", "key": "k", "value": "\ud800", "run_id": "b"}),
        (
            LogMetric(),
            {"run_uuid": "a", "key": "k", "value": 1.0, "dataset_digest": "\ud800", "run_id": "b"},
        ),
        (UpdateRun(), {"run_uuid": "a", "run_name": "\ud800", "run_id": "b"}),
    ],
)
def test_get_request_message_rejects_partially_parsed_messages(request_message, body):
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = body
    with pytest.raises(MlflowException, match="Invalid request") as exc:
        _get_request_message(request_message, flask_request=request)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    request.get_json.assert_called_once_with(force=True, silent=True)


def test_can_parse_post_json_with_content_type_params():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json; charset=utf-8"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"name": "hello"}
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    assert msg.name == "hello"


def test_can_parse_get_json_with_unknown_fields():
    request = mock.MagicMock()
    request.method = "GET"
    request.args = {"name": "hello", "superDuperUnknown": "field"}
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    assert msg.name == "hello"


# Previous versions of the client sent a doubly string encoded JSON blob,
# so this test ensures continued compliance with such clients.
def test_can_parse_json_string():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = '{"name": "hello2"}'
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    assert msg.name == "hello2"


def test_can_block_post_request_with_invalid_content_type():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "text/plain"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"name": "hello"}
    with pytest.raises(MlflowException, match=r"Bad Request. Content-Type"):
        _get_request_message(CreateExperiment(), flask_request=request)


def test_can_block_post_request_with_missing_content_type():
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = None
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {"name": "hello"}
    with pytest.raises(MlflowException, match=r"Bad Request. Content-Type"):
        _get_request_message(CreateExperiment(), flask_request=request)


def _custom_view_tags(count, value="{}"):
    return {f"{MLFLOW_CUSTOM_VIEW_TAG_PREFIX}.v1.view-{index}": value for index in range(count)}


@pytest.mark.parametrize(
    ("count", "value", "expected_status"),
    [
        (MAX_CUSTOM_VIEWS_PER_EXPERIMENT, "{}", 200),
        (MAX_CUSTOM_VIEWS_PER_EXPERIMENT + 1, "{}", 400),
        (MAX_CUSTOM_VIEWS_PER_EXPERIMENT + 1, "", 400),
    ],
)
def test_create_experiment_enforces_custom_view_limit(
    mock_get_request_message, mock_tracking_store, count, value, expected_status
):
    request_message = CreateExperiment(name="custom-view-limit")
    for key, tag_value in _custom_view_tags(count, value).items():
        request_message.tags.add(key=key, value=tag_value)
    mock_get_request_message.return_value = request_message
    mock_tracking_store.create_experiment.return_value = "exp-1"

    response = _create_experiment()

    assert response.status_code == expected_status
    if expected_status == 400:
        body = json.loads(response.get_data())
        assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
        assert (
            f"maximum number of custom views per experiment is {MAX_CUSTOM_VIEWS_PER_EXPERIMENT}"
            in body["message"]
        )
        mock_tracking_store.create_experiment.assert_not_called()
    else:
        mock_tracking_store.create_experiment.assert_called_once()


def test_set_experiment_tag_rejects_new_custom_view_at_limit(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = SetExperimentTag(
        experiment_id="exp-1",
        key=f"{MLFLOW_CUSTOM_VIEW_TAG_PREFIX}.v1.new-view",
        value="{}",
    )
    experiment = mock.MagicMock()
    experiment.experiment_id = "exp-1"
    experiment.tags = _custom_view_tags(MAX_CUSTOM_VIEWS_PER_EXPERIMENT)
    mock_tracking_store.get_experiment.return_value = experiment

    response = _set_experiment_tag()

    assert response.status_code == 400
    body = json.loads(response.get_data())
    assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "for experiment exp-1" in body["message"]
    mock_tracking_store.set_experiment_tag.assert_not_called()


def test_set_experiment_tag_allows_overwriting_custom_view_at_limit(
    mock_get_request_message, mock_tracking_store
):
    tags = _custom_view_tags(MAX_CUSTOM_VIEWS_PER_EXPERIMENT)
    existing_key = next(iter(tags))
    mock_get_request_message.return_value = SetExperimentTag(
        experiment_id="exp-1", key=existing_key, value='{"updated":true}'
    )
    experiment = mock.MagicMock()
    experiment.experiment_id = "exp-1"
    experiment.tags = tags
    mock_tracking_store.get_experiment.return_value = experiment

    response = _set_experiment_tag()

    assert response.status_code == 200
    mock_tracking_store.set_experiment_tag.assert_called_once()


def test_set_experiment_tag_counts_empty_custom_view_tags(
    mock_get_request_message, mock_tracking_store
):
    tags = _custom_view_tags(MAX_CUSTOM_VIEWS_PER_EXPERIMENT, value="")
    mock_get_request_message.return_value = SetExperimentTag(
        experiment_id="exp-1",
        key=f"{MLFLOW_CUSTOM_VIEW_TAG_PREFIX}.v1.new-view",
        value="{}",
    )
    experiment = mock.MagicMock()
    experiment.experiment_id = "exp-1"
    experiment.tags = tags
    mock_tracking_store.get_experiment.return_value = experiment

    response = _set_experiment_tag()

    assert response.status_code == 400
    mock_tracking_store.set_experiment_tag.assert_not_called()


def test_search_runs_default_view_type(mock_get_request_message, mock_tracking_store):
    """
    Search Runs default view type is filled in as ViewType.ACTIVE_ONLY
    """
    mock_get_request_message.return_value = SearchRuns(experiment_ids=["0"])
    mock_tracking_store.search_runs.return_value = PagedList([], None)
    _search_runs()
    _, kwargs = mock_tracking_store.search_runs.call_args
    assert kwargs["run_view_type"] == ViewType.ACTIVE_ONLY


@pytest.fixture
def auth_import_attempts(monkeypatch):
    # Importing the auth module per request is not thread-safe when the import fails (no Flask-WTF):
    # concurrent requests can see the partially initialized module.
    import_attempts = []

    class ImportRecorder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "mlflow.server.auth":
                import_attempts.append(name)
                raise ImportError(name)

    monkeypatch.delitem(sys.modules, "mlflow.server.auth", raising=False)
    monkeypatch.delattr(mlflow.server, "auth", raising=False)
    monkeypatch.setattr(sys, "meta_path", [ImportRecorder, *sys.meta_path])
    return import_attempts


def test_search_runs_does_not_import_auth_module_when_auth_disabled(
    mock_tracking_store, auth_import_attempts
):
    mock_tracking_store.search_runs.return_value = PagedList([], None)

    search_runs_impl(SearchRuns(experiment_ids=["0"]))

    assert auth_import_attempts == []
    mock_tracking_store.search_runs.assert_called_once()
    assert mock_tracking_store.search_runs.call_args.kwargs["experiment_ids"] == ["0"]


def test_graphql_auth_middleware_does_not_import_auth_module_when_auth_disabled(
    auth_import_attempts,
):
    assert _get_graphql_auth_middleware() == []
    assert auth_import_attempts == []


def test_search_runs_empty_page_token(mock_get_request_message, mock_tracking_store):
    """
    Test that empty page_token from protobuf is converted to None before calling store
    """
    # Create proto without setting page_token
    search_runs_proto = SearchRuns()
    search_runs_proto.experiment_ids.append("0")
    search_runs_proto.max_results = 10
    # Verify protobuf returns empty string for unset field
    assert search_runs_proto.page_token == ""

    mock_get_request_message.return_value = search_runs_proto
    mock_tracking_store.search_runs.return_value = PagedList([], None)

    _search_runs()

    # Verify store was called with None, not empty string
    mock_tracking_store.search_runs.assert_called_once()
    call_kwargs = mock_tracking_store.search_runs.call_args.kwargs
    assert call_kwargs["page_token"] is None  # page_token should be None, not ""


def test_log_batch_api_req(mock_get_request_json):
    mock_get_request_json.return_value = "a" * (MAX_BATCH_LOG_REQUEST_SIZE + 1)
    response = _log_batch()
    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert (
        f"Batched logging API requests must be at most {MAX_BATCH_LOG_REQUEST_SIZE} bytes"
        in json_response["message"]
    )


def test_catch_mlflow_exception():
    @catch_mlflow_exception
    def test_handler():
        raise MlflowException("test error", error_code=INTERNAL_ERROR)

    response = test_handler()
    json_response = json.loads(response.get_data())
    assert response.status_code == 500
    assert json_response["error_code"] == ErrorCode.Name(INTERNAL_ERROR)
    assert json_response["message"] == "test error"


def test_mlflow_server_with_installed_plugin(tmp_path, monkeypatch):
    pytest.skip("FileStore is no longer supported.")
    from mlflow_test_plugin.file_store import PluginFileStore

    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, f"file-plugin:{tmp_path}")
    monkeypatch.setattr(mlflow.server.handlers, "_tracking_store", None)
    plugin_file_store = mlflow.server.handlers._get_tracking_store()
    assert isinstance(plugin_file_store, PluginFileStore)
    assert plugin_file_store.is_plugin


def test_get_job_store_with_installed_plugin(db_uri, monkeypatch):
    from mlflow_test_plugin.job_store import PluginJobStore

    monkeypatch.setenv(
        BACKEND_STORE_URI_ENV_VAR, f"file-plugin:{db_uri.removeprefix('sqlite:///')}"
    )
    monkeypatch.setattr(mlflow.server.handlers, "_job_store", None)
    plugin_job_store = mlflow.server.handlers._get_job_store()
    assert isinstance(plugin_job_store, PluginJobStore)
    assert plugin_job_store.is_plugin


def test_get_job_store_does_not_cache_a_store_without_workspace_support(db_uri, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    monkeypatch.setenv(
        BACKEND_STORE_URI_ENV_VAR, f"file-plugin:{db_uri.removeprefix('sqlite:///')}"
    )
    monkeypatch.setattr(mlflow.server.handlers, "_job_store", None)
    for _ in range(2):
        with pytest.raises(MlflowException, match="does not support workspace-aware operations"):
            mlflow.server.handlers._get_job_store()
    assert mlflow.server.handlers._job_store is None


def test_get_job_store_rejects_uri_without_job_store(tmp_path, monkeypatch):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, tmp_path.as_uri())
    monkeypatch.setattr(mlflow.server.handlers, "_job_store", None)
    with pytest.raises(MlflowException, match="Job store requires a backend store URI"):
        mlflow.server.handlers._get_job_store()


def jsonify(obj):
    def _jsonify(obj):
        return json.loads(message_to_json(obj.to_proto()))

    if isinstance(obj, list):
        return [_jsonify(o) for o in obj]
    else:
        return _jsonify(obj)


# Tests for Model Registry handlers
def test_create_registered_model(mock_get_request_message, mock_model_registry_store):
    tags = [
        RegisteredModelTag(key="key", value="value"),
        RegisteredModelTag(key="anotherKey", value="some other value"),
    ]
    mock_get_request_message.return_value = CreateRegisteredModel(
        name="model_1", tags=[tag.to_proto() for tag in tags]
    )
    rm = RegisteredModel("model_1", tags=tags)
    mock_model_registry_store.create_registered_model.return_value = rm
    resp = _create_registered_model()
    _, args = mock_model_registry_store.create_registered_model.call_args
    assert args["name"] == "model_1"
    assert {tag.key: tag.value for tag in args["tags"]} == {tag.key: tag.value for tag in tags}
    assert json.loads(resp.get_data()) == {"registered_model": jsonify(rm)}


def test_get_registered_model(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    mock_get_request_message.return_value = GetRegisteredModel(name=name)
    rmd = RegisteredModel(
        name=name,
        creation_timestamp=111,
        last_updated_timestamp=222,
        description="Test model",
        latest_versions=[],
    )
    mock_model_registry_store.get_registered_model.return_value = rmd
    resp = _get_registered_model()
    _, args = mock_model_registry_store.get_registered_model.call_args
    assert args == {"name": name}
    assert json.loads(resp.get_data()) == {"registered_model": jsonify(rmd)}


def test_update_registered_model(mock_get_request_message, mock_model_registry_store):
    name = "model_1"
    description = "Test model"
    mock_get_request_message.return_value = UpdateRegisteredModel(
        name=name, description=description
    )
    rm2 = RegisteredModel(name, description=description)
    mock_model_registry_store.update_registered_model.return_value = rm2
    resp = _update_registered_model()
    _, args = mock_model_registry_store.update_registered_model.call_args
    assert args == {"name": name, "description": "Test model"}
    assert json.loads(resp.get_data()) == {"registered_model": jsonify(rm2)}


def test_rename_registered_model(mock_get_request_message, mock_model_registry_store):
    name = "model_1"
    new_name = "model_2"
    mock_get_request_message.return_value = RenameRegisteredModel(name=name, new_name=new_name)
    rm2 = RegisteredModel(new_name)
    mock_model_registry_store.rename_registered_model.return_value = rm2
    resp = _rename_registered_model()
    _, args = mock_model_registry_store.rename_registered_model.call_args
    assert args == {"name": name, "new_name": new_name}
    assert json.loads(resp.get_data()) == {"registered_model": jsonify(rm2)}


def test_delete_registered_model(mock_get_request_message, mock_model_registry_store):
    name = "model_1"
    mock_get_request_message.return_value = DeleteRegisteredModel(name=name)
    _delete_registered_model()
    _, args = mock_model_registry_store.delete_registered_model.call_args
    assert args == {"name": name}


def test_search_registered_models(mock_get_request_message, mock_model_registry_store):
    rmds = [
        RegisteredModel(
            name="model_1",
            creation_timestamp=111,
            last_updated_timestamp=222,
            description="Test model",
            latest_versions=[],
        ),
        RegisteredModel(
            name="model_2",
            creation_timestamp=111,
            last_updated_timestamp=333,
            description="Another model",
            latest_versions=[],
        ),
    ]
    mock_get_request_message.return_value = SearchRegisteredModels()
    mock_model_registry_store.search_registered_models.return_value = PagedList(rmds, None)
    resp = _search_registered_models()
    _, args = mock_model_registry_store.search_registered_models.call_args
    assert args == {
        "filter_string": "",
        "max_results": SEARCH_REGISTERED_MODEL_MAX_RESULTS_DEFAULT,
        "order_by": [],
        "page_token": None,
    }
    assert json.loads(resp.get_data()) == {"registered_models": jsonify(rmds)}

    mock_get_request_message.return_value = SearchRegisteredModels(filter="hello")
    mock_model_registry_store.search_registered_models.return_value = PagedList(rmds[:1], "tok")
    resp = _search_registered_models()
    _, args = mock_model_registry_store.search_registered_models.call_args
    assert args == {
        "filter_string": "hello",
        "max_results": SEARCH_REGISTERED_MODEL_MAX_RESULTS_DEFAULT,
        "order_by": [],
        "page_token": None,
    }
    assert json.loads(resp.get_data()) == {
        "registered_models": jsonify(rmds[:1]),
        "next_page_token": "tok",
    }

    mock_get_request_message.return_value = SearchRegisteredModels(filter="hi", max_results=5)
    mock_model_registry_store.search_registered_models.return_value = PagedList([rmds[0]], "tik")
    resp = _search_registered_models()
    _, args = mock_model_registry_store.search_registered_models.call_args
    assert args == {"filter_string": "hi", "max_results": 5, "order_by": [], "page_token": None}
    assert json.loads(resp.get_data()) == {
        "registered_models": jsonify([rmds[0]]),
        "next_page_token": "tik",
    }

    mock_get_request_message.return_value = SearchRegisteredModels(
        filter="hey", max_results=500, order_by=["a", "B desc"], page_token="prev"
    )
    mock_model_registry_store.search_registered_models.return_value = PagedList(rmds, "DONE")
    resp = _search_registered_models()
    _, args = mock_model_registry_store.search_registered_models.call_args
    assert args == {
        "filter_string": "hey",
        "max_results": 500,
        "order_by": ["a", "B desc"],
        "page_token": "prev",
    }
    assert json.loads(resp.get_data()) == {
        "registered_models": jsonify(rmds),
        "next_page_token": "DONE",
    }


def test_get_latest_versions(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    mock_get_request_message.return_value = GetLatestVersions(name=name)
    mvds = [
        ModelVersion(
            name=name,
            version="5",
            creation_timestamp=1,
            last_updated_timestamp=12,
            description="v 5",
            user_id="u1",
            current_stage="Production",
            source="A/B",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
        ModelVersion(
            name=name,
            version="1",
            creation_timestamp=1,
            last_updated_timestamp=1200,
            description="v 1",
            user_id="u1",
            current_stage="Archived",
            source="A/B2",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
        ModelVersion(
            name=name,
            version="12",
            creation_timestamp=100,
            last_updated_timestamp=None,
            description="v 12",
            user_id="u2",
            current_stage="Staging",
            source="A/B3",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
    ]
    mock_model_registry_store.get_latest_versions.return_value = mvds
    resp = _get_latest_versions()
    _, args = mock_model_registry_store.get_latest_versions.call_args
    assert args == {"name": name, "stages": []}
    assert json.loads(resp.get_data()) == {"model_versions": jsonify(mvds)}

    for stages in [[], ["None"], ["Staging"], ["Staging", "Production"]]:
        mock_get_request_message.return_value = GetLatestVersions(name=name, stages=stages)
        _get_latest_versions()
        _, args = mock_model_registry_store.get_latest_versions.call_args
        assert args == {"name": name, "stages": stages}


def test_create_model_version(mock_get_request_message, mock_model_registry_store):
    run_id = uuid.uuid4().hex
    tags = [
        ModelVersionTag(key="key", value="value"),
        ModelVersionTag(key="anotherKey", value="some other value"),
    ]
    run_link = "localhost:5000/path/to/run"
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=f"runs:/{run_id}",
        run_id=run_id,
        run_link=run_link,
        tags=[tag.to_proto() for tag in tags],
    )
    mv = ModelVersion(
        name="model_1", version="12", creation_timestamp=123, tags=tags, run_link=run_link
    )
    mock_model_registry_store.create_model_version.return_value = mv
    resp = _create_model_version()
    _, args = mock_model_registry_store.create_model_version.call_args
    assert args["name"] == "model_1"
    assert args["source"] == f"runs:/{run_id}"
    assert args["run_id"] == run_id
    assert {tag.key: tag.value for tag in args["tags"]} == {tag.key: tag.value for tag in tags}
    assert args["run_link"] == run_link
    assert json.loads(resp.get_data()) == {"model_version": jsonify(mv)}


@pytest.mark.parametrize(
    "source",
    [
        "models:/source-model/7",
        "models:/source-model@champion",
        "models:/source-model/Staging",
        "models:/source-model/latest",
    ],
)
def test_create_model_version_accepts_registered_model_source_with_matching_lineage(
    mock_get_request_message, mock_model_registry_store, mock_tracking_store, source
):
    run_id = uuid.uuid4().hex
    model_id = f"m-{uuid.uuid4().hex}"
    source_model_version = ModelVersion(
        name="source-model",
        version="7",
        creation_timestamp=123,
        run_id=run_id,
        model_id=model_id,
    )
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source, run_id=run_id, model_id=model_id
    )
    mock_model_registry_store.get_model_version.return_value = source_model_version
    mock_model_registry_store.get_model_version_by_alias.return_value = source_model_version
    mock_model_registry_store.get_latest_versions.return_value = [source_model_version]
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="destination-model", version="1", creation_timestamp=456
    )

    assert _create_model_version().status_code == 200
    mock_model_registry_store.create_model_version.assert_called_once()


@pytest.mark.parametrize(
    "source",
    [
        "models:/source-model/7",
        "models:/source-model@champion",
        "models:/source-model/Staging",
    ],
)
@pytest.mark.parametrize(
    "request_lineage",
    [
        {},
        {"run_id": "source-run"},
        {"model_id": "m-source"},
    ],
)
def test_create_model_version_inherits_omitted_registered_model_lineage(
    mock_get_request_message,
    mock_model_registry_store,
    mock_tracking_store,
    source,
    request_lineage,
):
    source_model_version = ModelVersion(
        name="source-model",
        version="7",
        creation_timestamp=123,
        run_id="source-run",
        model_id="m-source",
    )
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source, **request_lineage
    )
    mock_model_registry_store.get_model_version.return_value = source_model_version
    mock_model_registry_store.get_model_version_by_alias.return_value = source_model_version
    mock_model_registry_store.get_latest_versions.return_value = [source_model_version]
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="destination-model", version="1", creation_timestamp=456
    )

    with mock.patch("mlflow.server.handlers.deliver_webhook") as mock_deliver_webhook:
        assert _create_model_version().status_code == 200
    _, create_args = mock_model_registry_store.create_model_version.call_args
    assert create_args["source"] == "models:/source-model/7"
    assert create_args["run_id"] == "source-run"
    assert create_args["model_id"] == "m-source"
    assert mock_deliver_webhook.call_args.kwargs["payload"]["run_id"] == "source-run"
    mock_tracking_store.set_model_versions_tags.assert_called_once_with(
        name="destination-model", version="1", model_id="m-source"
    )


@pytest.mark.parametrize(
    ("request_run_id", "request_model_id", "source_run_id", "source_model_id"),
    [
        ("request-run", "m-source", "source-run", "m-source"),
        ("source-run", "m-request", "source-run", "m-source"),
        ("", "", "source-run", "m-source"),
    ],
)
def test_create_model_version_rejects_registered_model_source_with_mismatched_lineage(
    mock_get_request_message,
    mock_model_registry_store,
    request_run_id,
    request_model_id,
    source_run_id,
    source_model_id,
):
    source = "models:/source-model/7"
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model",
        source=source,
        run_id=request_run_id,
        model_id=request_model_id,
    )
    mock_model_registry_store.get_model_version.return_value = ModelVersion(
        name="source-model",
        version="7",
        creation_timestamp=123,
        run_id=source_run_id,
        model_id=source_model_id,
    )

    response = _create_model_version()

    assert response.status_code == 400
    assert "must match the referenced model version" in response.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


def test_create_model_version_accepts_missing_registered_model_lineage(
    mock_get_request_message, mock_model_registry_store
):
    source = "models:/source-model/7"
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source
    )
    mock_model_registry_store.get_model_version.return_value = ModelVersion(
        name="source-model", version="7", creation_timestamp=123
    )
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="destination-model", version="1", creation_timestamp=456
    )

    assert _create_model_version().status_code == 200


@pytest.mark.parametrize(
    ("request_lineage", "model_source_run_id", "status_code"),
    [
        ({"run_id": "source-run"}, "source-run", 200),
        ({}, "source-run", 200),
        ({"run_id": ""}, "source-run", 200),
        ({}, None, 200),
        ({"run_id": "other-run"}, "source-run", 400),
        ({"run_id": "other-run"}, None, 400),
    ],
)
def test_create_model_version_binds_run_id_to_logged_model_source_run(
    mock_get_request_message,
    mock_model_registry_store,
    mock_tracking_store,
    request_lineage,
    model_source_run_id,
    status_code,
):
    model_id = f"m-{uuid.uuid4().hex}"
    mock_get_request_message.return_value = CreateModelVersion(
        name="model", source=f"models:/{model_id}", model_id=model_id, **request_lineage
    )
    mock_tracking_store.get_logged_model.return_value.source_run_id = model_source_run_id
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="model", version="1", creation_timestamp=123
    )

    response = _create_model_version()

    assert response.status_code == status_code
    if status_code == 400:
        assert "run_id request parameter must identify" in response.get_json()["message"]
        mock_tracking_store.get_logged_model.assert_called_once_with(model_id)
        mock_model_registry_store.create_model_version.assert_not_called()
    else:
        mock_model_registry_store.create_model_version.assert_called_once()


def test_create_model_version_binds_run_id_for_proxied_logged_model_source(
    mock_get_request_message, mock_model_registry_store, mock_tracking_store
):
    model_id = f"m-{uuid.uuid4().hex}"
    root = f"mlflow-artifacts:/1/models/{model_id}/artifacts"
    mock_get_request_message.return_value = CreateModelVersion(
        name="model", source=f"{root}/model", model_id=model_id, run_id="other-run"
    )
    mock_tracking_store.get_logged_model.return_value.artifact_location = root
    mock_tracking_store.get_logged_model.return_value.source_run_id = "source-run"
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="model", version="1", creation_timestamp=123
    )

    response = _create_model_version()

    assert response.status_code == 400
    assert "run_id request parameter must identify" in response.get_json()["message"]
    mock_tracking_store.get_logged_model.assert_called_with(model_id)
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize("source", ["models:/source-prompt/7", "models:/source-prompt@champion"])
def test_create_model_version_rejects_prompt_source(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source
    )
    mock_model_registry_store.get_registered_model.return_value = RegisteredModel(
        name="source-prompt",
        tags=[RegisteredModelTag(key=IS_PROMPT_TAG_KEY, value="true")],
    )

    response = _create_model_version()

    assert response.status_code == 400
    assert (
        "Prompt versions cannot be used as model version sources" in response.get_json()["message"]
    )
    mock_model_registry_store.get_model_version.assert_not_called()
    mock_model_registry_store.get_model_version_by_alias.assert_not_called()
    mock_model_registry_store.create_model_version.assert_not_called()


def test_create_model_version_rejects_registered_model_source_with_authority(
    mock_get_request_message, mock_model_registry_store
):
    source = "models://profile@databricks/source-model/7"
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source
    )

    response = _create_model_version()

    assert response.status_code == 400
    assert "must use the active model registry" in response.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize("source", ["models:///", "models:/a/b/c"])
def test_create_model_version_rejects_malformed_model_source_consistently(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="destination-model", source=source
    )

    response = _create_model_version()

    assert response.status_code == 400
    assert response.get_json()["message"] == (
        f"Invalid model version source: '{source}'. The model_id request parameter must identify "
        "the resource that contains the source."
    )
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "source",
    [
        "file:///etc/passwd",
        "file:///",
        "/etc/passwd",
        "file:///proc/self/environ",
        "file://remote-host/etc/passwd",
        "file://remote-host/",
    ],
)
def test_create_model_version_rejects_local_source_for_prompts(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=source,
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "Invalid prompt source" in resp.get_json()["message"]


@pytest.mark.parametrize(
    "source",
    [
        "https://example.com/../../etc/passwd",
        "http://example.com/path/..%2f..%2fsecret",
    ],
)
def test_create_model_version_rejects_traversal_source_for_prompts(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=source,
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "Invalid prompt source" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "source",
    [
        "../../etc/passwd",
        "../../../../../../../../etc",
        "..",
        ".",
        "etc/passwd",
        "..%2F..%2Fetc%2Fpasswd",
        "%2e%2e/%2e%2e/etc/passwd",
        "%2Fetc%2Fpasswd",
        "%252Fetc%252Fpasswd",
        "..\\..\\etc\\passwd",
        "prompt-template\x00",
        "mlflow",
        "etc",
        "prompt%2Dtemplate",
        "Prompt-Template",
        "prompt-template/",
        # Windows drive letters parse as a single-letter URL scheme but resolve as local paths
        "C:/Windows",
        "d:/data",
        "C:\\Windows\\System32",
    ],
)
def test_create_model_version_rejects_schemeless_path_source_for_prompts(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=source,
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "Invalid prompt source" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "source",
    [
        "prompt-template",
        "dummy-source",
    ],
)
def test_create_model_version_accepts_placeholder_source_for_prompts(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=source,
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="model_1", version="1", creation_timestamp=123
    )
    resp = _create_model_version()
    assert resp.status_code == 200
    _, args = mock_model_registry_store.create_model_version.call_args
    assert args["source"] == source


@pytest.mark.parametrize(
    "source",
    [
        "mlflow-artifacts:/prompts/1",
        "mlflow-artifacts://localhost/prompts/1",
        "s3://bucket/prompts/1",
        "https://example.com/prompts/1",
    ],
)
def test_create_model_version_rejects_uri_source_for_prompts(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source=source,
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )

    resp = _create_model_version()

    assert resp.status_code == 400
    assert "Invalid prompt source" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "tag_values",
    [
        ["false"],
        ["False"],
        ["0"],
        [""],
        # Duplicate keys collapse with the last value winning, as in ModelVersion._is_prompt
        ["true", "false"],
    ],
)
def test_create_model_version_non_true_prompt_tag_uses_model_source_validation(
    mock_get_request_message, mock_model_registry_store, tag_values
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        source="../../etc/passwd",
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value=v).to_proto() for v in tag_values],
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "Invalid model version source" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


def test_set_registered_model_tag(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    tag = RegisteredModelTag(key="some weird key", value="some value")
    mock_get_request_message.return_value = SetRegisteredModelTag(
        name=name, key=tag.key, value=tag.value
    )
    _set_registered_model_tag()
    _, args = mock_model_registry_store.set_registered_model_tag.call_args
    assert args == {"name": name, "tag": tag}


def test_delete_registered_model_tag(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    key = "some weird key"
    mock_get_request_message.return_value = DeleteRegisteredModelTag(name=name, key=key)
    _delete_registered_model_tag()
    _, args = mock_model_registry_store.delete_registered_model_tag.call_args
    assert args == {"name": name, "key": key}


def test_get_model_version_details(mock_get_request_message, mock_model_registry_store):
    mock_get_request_message.return_value = GetModelVersion(name="model1", version="32")
    mvd = ModelVersion(
        name="model1",
        version="5",
        creation_timestamp=1,
        last_updated_timestamp=12,
        description="v 5",
        user_id="u1",
        current_stage="Production",
        source="A/B",
        run_id=uuid.uuid4().hex,
        status="READY",
        status_message=None,
    )
    mock_model_registry_store.get_model_version.return_value = mvd
    resp = _get_model_version()
    _, args = mock_model_registry_store.get_model_version.call_args
    assert args == {"name": "model1", "version": "32"}
    assert json.loads(resp.get_data()) == {"model_version": jsonify(mvd)}


def test_update_model_version(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "32"
    description = "Great model!"
    mock_get_request_message.return_value = UpdateModelVersion(
        name=name, version=version, description=description
    )

    mv = ModelVersion(name=name, version=version, creation_timestamp=123, description=description)
    mock_model_registry_store.update_model_version.return_value = mv
    _update_model_version()
    _, args = mock_model_registry_store.update_model_version.call_args
    assert args == {"name": name, "version": version, "description": description}


def test_transition_model_version_stage(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "32"
    stage = "Production"
    mock_get_request_message.return_value = TransitionModelVersionStage(
        name=name, version=version, stage=stage
    )
    mv = ModelVersion(name=name, version=version, creation_timestamp=123, current_stage=stage)
    mock_model_registry_store.transition_model_version_stage.return_value = mv
    _transition_stage()
    _, args = mock_model_registry_store.transition_model_version_stage.call_args
    assert args == {
        "name": name,
        "version": version,
        "stage": stage,
        "archive_existing_versions": False,
    }


def test_delete_model_version(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "32"
    mock_get_request_message.return_value = DeleteModelVersion(name=name, version=version)
    _delete_model_version()
    _, args = mock_model_registry_store.delete_model_version.call_args
    assert args == {"name": name, "version": version}


def test_get_model_version_download_uri(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "32"
    mock_get_request_message.return_value = GetModelVersionDownloadUri(name=name, version=version)
    mock_model_registry_store.get_model_version_download_uri.return_value = "some/download/path"
    resp = _get_model_version_download_uri()
    _, args = mock_model_registry_store.get_model_version_download_uri.call_args
    assert args == {"name": name, "version": version}
    assert json.loads(resp.get_data()) == {"artifact_uri": "some/download/path"}


def test_search_model_versions(mock_get_request_message, mock_model_registry_store):
    mvds = [
        ModelVersion(
            name="model_1",
            version="5",
            creation_timestamp=100,
            last_updated_timestamp=3200,
            description="v 5",
            user_id="u1",
            current_stage="Production",
            source="A/B/CD",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
        ModelVersion(
            name="model_1",
            version="12",
            creation_timestamp=110,
            last_updated_timestamp=2000,
            description="v 12",
            user_id="u2",
            current_stage="Production",
            source="A/B/CD",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
        ModelVersion(
            name="ads_model",
            version="8",
            creation_timestamp=200,
            last_updated_timestamp=1000,
            description="v 8",
            user_id="u1",
            current_stage="Staging",
            source="A/B/CD",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
        ModelVersion(
            name="fraud_detection_model",
            version="345",
            creation_timestamp=1000,
            last_updated_timestamp=999,
            description="newest version",
            user_id="u12",
            current_stage="None",
            source="A/B/CD",
            run_id=uuid.uuid4().hex,
            status="READY",
            status_message=None,
        ),
    ]
    mock_get_request_message.return_value = SearchModelVersions(filter="source_path = 'A/B/CD'")
    mock_model_registry_store.search_model_versions.return_value = PagedList(mvds, None)
    resp = _search_model_versions()
    mock_model_registry_store.search_model_versions.assert_called_with(
        filter_string="source_path = 'A/B/CD'",
        max_results=SEARCH_MODEL_VERSION_MAX_RESULTS_THRESHOLD,
        order_by=[],
        page_token=None,
    )
    assert json.loads(resp.get_data()) == {"model_versions": jsonify(mvds)}

    mock_get_request_message.return_value = SearchModelVersions(filter="name='model_1'")
    mock_model_registry_store.search_model_versions.return_value = PagedList(mvds[:1], "tok")
    resp = _search_model_versions()
    mock_model_registry_store.search_model_versions.assert_called_with(
        filter_string="name='model_1'",
        max_results=SEARCH_MODEL_VERSION_MAX_RESULTS_THRESHOLD,
        order_by=[],
        page_token=None,
    )
    assert json.loads(resp.get_data()) == {
        "model_versions": jsonify(mvds[:1]),
        "next_page_token": "tok",
    }

    mock_get_request_message.return_value = SearchModelVersions(filter="version<=12", max_results=2)
    mock_model_registry_store.search_model_versions.return_value = PagedList(
        [mvds[0], mvds[2]], "next"
    )
    resp = _search_model_versions()
    mock_model_registry_store.search_model_versions.assert_called_with(
        filter_string="version<=12", max_results=2, order_by=[], page_token=None
    )
    assert json.loads(resp.get_data()) == {
        "model_versions": jsonify([mvds[0], mvds[2]]),
        "next_page_token": "next",
    }

    mock_get_request_message.return_value = SearchModelVersions(
        filter="version<=12", max_results=2, order_by=["version DESC"], page_token="prev"
    )
    mock_model_registry_store.search_model_versions.return_value = PagedList(mvds[1:3], "next")
    resp = _search_model_versions()
    mock_model_registry_store.search_model_versions.assert_called_with(
        filter_string="version<=12", max_results=2, order_by=["version DESC"], page_token="prev"
    )
    assert json.loads(resp.get_data()) == {
        "model_versions": jsonify(mvds[1:3]),
        "next_page_token": "next",
    }


def test_set_model_version_tag(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "1"
    tag = ModelVersionTag(key="some weird key", value="some value")
    mock_get_request_message.return_value = SetModelVersionTag(
        name=name, version=version, key=tag.key, value=tag.value
    )
    _set_model_version_tag()
    _, args = mock_model_registry_store.set_model_version_tag.call_args
    assert args == {"name": name, "version": version, "tag": tag}


def test_delete_model_version_tag(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    version = "1"
    key = "some weird key"
    mock_get_request_message.return_value = DeleteModelVersionTag(
        name=name, version=version, key=key
    )
    _delete_model_version_tag()
    _, args = mock_model_registry_store.delete_model_version_tag.call_args
    assert args == {"name": name, "version": version, "key": key}


def test_set_registered_model_alias(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    alias = "test_alias"
    version = "1"
    mock_get_request_message.return_value = SetRegisteredModelAlias(
        name=name, alias=alias, version=version
    )
    _set_registered_model_alias()
    _, args = mock_model_registry_store.set_registered_model_alias.call_args
    assert args == {"name": name, "alias": alias, "version": version}


def test_delete_registered_model_alias(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    alias = "test_alias"
    mock_get_request_message.return_value = DeleteRegisteredModelAlias(name=name, alias=alias)
    _delete_registered_model_alias()
    _, args = mock_model_registry_store.delete_registered_model_alias.call_args
    assert args == {"name": name, "alias": alias}


def test_get_model_version_by_alias(mock_get_request_message, mock_model_registry_store):
    name = "model1"
    alias = "test_alias"
    mock_get_request_message.return_value = GetModelVersionByAlias(name=name, alias=alias)
    mvd = ModelVersion(
        name="model1",
        version="5",
        creation_timestamp=1,
        last_updated_timestamp=12,
        description="v 5",
        user_id="u1",
        current_stage="Production",
        source="A/B",
        run_id=uuid.uuid4().hex,
        status="READY",
        status_message=None,
        aliases=["test_alias"],
    )
    mock_model_registry_store.get_model_version_by_alias.return_value = mvd
    resp = _get_model_version_by_alias()
    _, args = mock_model_registry_store.get_model_version_by_alias.call_args
    assert args == {"name": name, "alias": alias}
    assert json.loads(resp.get_data()) == {"model_version": jsonify(mvd)}


@pytest.mark.parametrize(
    "path",
    [
        "/path",
        "path/../to/file",
        "/etc/passwd",
        "/etc/passwd%00.jpg",
        "/file://etc/passwd",
        "%2E%2E%2F%2E%2E%2Fpath",
    ],
)
def test_delete_artifact_mlflow_artifacts_throws_for_malicious_path(enable_serve_artifacts, path):
    response = _delete_artifact_mlflow_artifacts(path)
    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert json_response["message"] == "Invalid path"


def test_get_presigned_download_url_success(enable_serve_artifacts, monkeypatch):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    class MockMultipartDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            self.artifact_path = artifact_path
            return PresignedDownloadUrlResponse(
                url="https://storage.example.com/presigned?token=abc",
                headers={"x-custom-header": "value"},
                file_size=1024,
            )

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    artifact_repo = MockMultipartDownloadRepo()
    artifact_path = "run_id/artifacts/model.pkl"
    with (
        WorkspaceContext("team-a"),
        app.test_request_context(method="GET"),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=artifact_repo,
        ),
    ):
        response = _get_presigned_download_url(artifact_path)

    assert response.status_code == 200
    data = json.loads(response.get_data())
    assert data["url"] == "https://storage.example.com/presigned?token=abc"
    assert data["headers"] == {"x-custom-header": "value"}
    assert data["file_size"] == 1024
    assert artifact_repo.artifact_path == "workspaces/team-a/run_id/artifacts/model.pkl"


def test_get_presigned_download_url_with_sse_customer_key_returns_generic_error(
    enable_serve_artifacts, monkeypatch, caplog
):
    monkeypatch.setenv(
        "MLFLOW_S3_UPLOAD_EXTRA_ARGS",
        json.dumps({"SSECustomerKey": "customer-key"}),
    )
    with (
        app.test_request_context(method="GET"),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=S3ArtifactRepository("s3://bucket/root"),
        ) as get_repo,
    ):
        response = _get_presigned_download_url("model.pkl")

    assert response.status_code == 501
    body = json.loads(response.get_data())
    assert body["error_code"] == "NOT_IMPLEMENTED"
    assert body["message"] == "Presigned artifact transfers are unavailable."
    assert "SSECustomerKey" not in response.get_data(as_text=True)
    assert "SSECustomerKey" in caplog.text
    assert "customer-key" not in caplog.text
    get_repo.assert_called_once()


def test_get_presigned_download_url_applies_workspace_scoping(enable_serve_artifacts, monkeypatch):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    seen_paths = []

    class MockMultipartDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            seen_paths.append(artifact_path)
            return PresignedDownloadUrlResponse(
                url="https://storage.example.com/presigned?token=abc",
                headers={},
                file_size=1024,
            )

    with (
        app.test_request_context(method="GET"),
        WorkspaceContext("team-blue"),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=MockMultipartDownloadRepo(),
        ),
    ):
        response = _get_presigned_download_url("2/new/artifact/model.pkl")

    assert response.status_code == 200
    assert seen_paths == ["workspaces/team-blue/2/new/artifact/model.pkl"]


def test_get_presigned_download_url_rejects_cross_workspace_path(
    enable_serve_artifacts, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with app.test_request_context(method="GET"), WorkspaceContext("team-a"):
        response = _get_presigned_download_url("workspaces/team-b/secret.txt")

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "targets workspace 'team-b'" in json_response["message"]


@pytest.mark.parametrize(
    "path",
    [
        "/path",
        "path/../to/file",
        "/etc/passwd",
        "/etc/passwd%00.jpg",
        "/file://etc/passwd",
        "%2E%2E%2F%2E%2E%2Fpath",
    ],
)
def test_get_presigned_download_url_throws_for_malicious_path(enable_serve_artifacts, path):
    response = _get_presigned_download_url(path)
    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert json_response["message"] == "Invalid path"


def test_get_presigned_download_url_unsupported_repo(enable_serve_artifacts, tmp_path):
    with (
        app.test_request_context(method="GET"),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=LocalArtifactRepository(str(tmp_path)),
        ),
    ):
        response = _get_presigned_download_url("some/artifact/path")

    assert response.status_code == 501
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(NOT_IMPLEMENTED)
    assert "multipart" in json_response["message"].lower()


# --- Presigned upload URL handler tests ---


def test_create_presigned_upload_url_success():
    class MockPresignedUploadRepo(PresignedUploadMixin):
        def create_presigned_upload_url(self, artifact_path, expiration=900):
            return CreatePresignedUploadResponse(
                presigned_url="https://s3.amazonaws.com/bucket/artifacts/model.pkl?X-Amz-Signature=abc",
                headers={"Content-Type": "application/octet-stream"},
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedUploadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_upload_url()

    assert response.status_code == 200
    data = json.loads(response.get_data())
    assert "presigned_url" in data
    assert "X-Amz-Signature" in data["presigned_url"]
    assert data["headers"] == {"Content-Type": "application/octet-stream"}


def test_create_presigned_upload_url_unsupported_repo():
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "file:///tmp/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=LocalArtifactRepository("/tmp/artifacts"),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_upload_url()

    assert response.status_code == 501
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(NOT_IMPLEMENTED)
    assert "presigned upload" in json_response["message"].lower()


@pytest.mark.parametrize(
    "artifact_uri",
    [
        "mlflow-artifacts:/0/abc123/artifacts",
        "http://mlflow-server:5000/api/2.0/mlflow-artifacts/artifacts",
        "https://mlflow-server/api/2.0/mlflow-artifacts/artifacts",
    ],
)
def test_create_presigned_upload_url_rejects_proxy_artifact_uri(artifact_uri):
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = artifact_uri

    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "proxied" in json_response["message"].lower()


def test_create_presigned_upload_url_invalid_run_id():
    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "nonexistent_run"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_run.side_effect = MlflowException(
            "Run 'nonexistent_run' not found",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
        response = _create_presigned_upload_url()

    assert response.status_code == 404
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "path/../to/file",
        "/etc/passwd",
        "/etc/passwd%00.jpg",
        "%2E%2E%2F%2E%2E%2Fpath",
    ],
)
def test_create_presigned_upload_url_rejects_path_traversal(path):
    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = path

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
    ):
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_create_presigned_upload_url_with_custom_expiration():
    captured_expiration = {}

    class MockPresignedUploadRepo(PresignedUploadMixin):
        def create_presigned_upload_url(self, artifact_path, expiration=900):
            captured_expiration["value"] = expiration
            return CreatePresignedUploadResponse(
                presigned_url="https://example.com/presigned",
                headers={},
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"
    request_proto.expiration = 60

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedUploadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_upload_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 60


def test_create_presigned_upload_url_default_expiration():
    captured_expiration = {}

    class MockPresignedUploadRepo(PresignedUploadMixin):
        def create_presigned_upload_url(self, artifact_path, expiration=900):
            captured_expiration["value"] = expiration
            return CreatePresignedUploadResponse(
                presigned_url="https://example.com/presigned",
                headers={},
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    # Don't set expiration - should default to 900
    request_proto = CreatePresignedUploadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedUploadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_upload_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 900


def test_create_presigned_upload_url_blocked_in_artifacts_only_mode(monkeypatch):
    from mlflow.server import ARTIFACTS_ONLY_ENV_VAR

    monkeypatch.setenv(ARTIFACTS_ONLY_ENV_VAR, "true")

    with app.test_request_context(method="POST", content_type="application/json"):
        response = _create_presigned_upload_url()

    assert response.status_code == 503
    assert "artifacts-only" in response.get_data(as_text=True).lower()


def test_create_presigned_upload_url_logged_model_success():
    class MockPresignedUploadRepo(PresignedUploadMixin):
        def create_presigned_upload_url(self, artifact_path, expiration=900):
            return CreatePresignedUploadResponse(
                presigned_url="https://s3.amazonaws.com/bucket/models/m-123/artifacts/model.pkl?X-Amz-Signature=abc",
                headers={"Content-Type": "application/octet-stream"},
            )

    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = "s3://bucket/0/models/m-123abc/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-123abc"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers.get_artifact_repository",
            return_value=MockPresignedUploadRepo(),
        ) as mock_get_repo,
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        response = _create_presigned_upload_url()

    assert response.status_code == 200
    data = json.loads(response.get_data())
    assert "presigned_url" in data
    assert "X-Amz-Signature" in data["presigned_url"]
    assert data["headers"] == {"Content-Type": "application/octet-stream"}
    mock_store.return_value.get_logged_model.assert_called_once_with("m-123abc")
    mock_get_repo.assert_called_once_with("s3://bucket/0/models/m-123abc/artifacts")


def test_create_presigned_upload_url_logged_model_unsupported_repo():
    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = "file:///tmp/models/m-123abc/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-123abc"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers.get_artifact_repository",
            return_value=LocalArtifactRepository("/tmp/models/m-123abc/artifacts"),
        ),
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        response = _create_presigned_upload_url()

    assert response.status_code == 501
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(NOT_IMPLEMENTED)
    assert "presigned upload" in json_response["message"].lower()


@pytest.mark.parametrize(
    "artifact_location",
    [
        "mlflow-artifacts:/0/models/m-123abc/artifacts",
        "http://mlflow-server:5000/api/2.0/mlflow-artifacts/artifacts",
        "https://mlflow-server/api/2.0/mlflow-artifacts/artifacts",
    ],
)
def test_create_presigned_upload_url_logged_model_rejects_proxy_artifact_location(
    artifact_location,
):
    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = artifact_location

    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-123abc"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "proxied" in json_response["message"].lower()


def test_create_presigned_upload_url_invalid_model_id():
    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-nonexistent"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_logged_model.side_effect = MlflowException(
            "Logged model with ID 'm-nonexistent' not found.",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
        response = _create_presigned_upload_url()

    assert response.status_code == 404
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "path/../to/file",
        "/etc/passwd",
    ],
)
def test_create_presigned_upload_url_logged_model_rejects_path_traversal(path):
    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-123abc"
    request_proto.path = path

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
    ):
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)


@pytest.mark.parametrize(
    ("run_id", "model_id"),
    [
        ("", ""),
        ("abc123", "m-123abc"),
    ],
)
def test_create_presigned_upload_url_requires_exactly_one_of_run_id_and_model_id(run_id, model_id):
    request_proto = CreatePresignedUploadUrl()
    if run_id:
        request_proto.run_id = run_id
    if model_id:
        request_proto.model_id = model_id
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
    ):
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "exactly one of run_id and model_id" in json_response["message"].lower()


def test_create_presigned_upload_url_requires_exactly_one_via_request_parsing():
    # Exercise the real ``_get_request_message`` path (no mocking) to confirm the
    # schema accepts an absent run_id and the handler rejects the request with a
    # clear error rather than a schema-level assertion failure.
    with app.test_request_context(
        method="POST",
        content_type="application/json",
        json={"path": "model.pkl"},
    ):
        response = _create_presigned_upload_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "exactly one of run_id and model_id" in json_response["message"].lower()


def test_create_presigned_upload_url_logged_model_with_custom_expiration():
    captured_expiration = {}

    class MockPresignedUploadRepo(PresignedUploadMixin):
        def create_presigned_upload_url(self, artifact_path, expiration=900):
            captured_expiration["value"] = expiration
            return CreatePresignedUploadResponse(
                presigned_url="https://example.com/presigned",
                headers={},
            )

    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = "s3://bucket/0/models/m-123abc/artifacts"

    request_proto = CreatePresignedUploadUrl()
    request_proto.model_id = "m-123abc"
    request_proto.path = "model.pkl"
    request_proto.expiration = 60

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers.get_artifact_repository",
            return_value=MockPresignedUploadRepo(),
        ),
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        response = _create_presigned_upload_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 60


# --- Presigned download URL handler tests ---


def test_create_presigned_download_url_success():
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    class MockPresignedDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            return PresignedDownloadUrlResponse(
                url="https://s3.amazonaws.com/bucket/artifacts/model.pkl?X-Amz-Signature=abc",
                headers={},
                file_size=1024,
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedDownloadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 200
    data = json.loads(response.get_data())
    assert "presigned_url" in data
    assert "X-Amz-Signature" in data["presigned_url"]
    # An empty proto map is omitted from the JSON body, so absent == no headers.
    assert data.get("headers", {}) == {}
    # file_size is an int64 proto field, serialized as a JSON number (not a string).
    assert data["file_size"] == 1024


def test_create_presigned_download_url_success_without_file_size():
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    class MockPresignedDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            return PresignedDownloadUrlResponse(
                url="https://s3.amazonaws.com/bucket/artifacts/model.pkl?X-Amz-Signature=abc",
                headers={},
                file_size=None,
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedDownloadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 200
    data = json.loads(response.get_data())
    assert "presigned_url" in data
    assert "file_size" not in data


def test_create_presigned_download_url_unsupported_repo():
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "file:///tmp/artifacts"

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=LocalArtifactRepository("/tmp/artifacts"),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 501
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(NOT_IMPLEMENTED)
    assert "presigned download" in json_response["message"].lower()


@pytest.mark.parametrize(
    "artifact_uri",
    [
        "mlflow-artifacts:/0/abc123/artifacts",
        "http://mlflow-server:5000/api/2.0/mlflow-artifacts/artifacts",
        "https://mlflow-server/api/2.0/mlflow-artifacts/artifacts",
    ],
)
def test_create_presigned_download_url_rejects_proxy_artifact_uri(artifact_uri):
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = artifact_uri

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "proxied" in json_response["message"].lower()


def test_create_presigned_download_url_invalid_run_id():
    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "nonexistent_run"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
    ):
        mock_store.return_value.get_run.side_effect = MlflowException(
            "Run 'nonexistent_run' not found",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
        response = _create_presigned_download_url()

    assert response.status_code == 404
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    "path",
    [
        "../../../etc/passwd",
        "path/../to/file",
        "/etc/passwd",
        "/etc/passwd%00.jpg",
        "%2E%2E%2F%2E%2E%2Fpath",
    ],
)
def test_create_presigned_download_url_rejects_path_traversal(path):
    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = path

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
    ):
        response = _create_presigned_download_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_create_presigned_download_url_with_custom_expiration():
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    captured_expiration = {}

    class MockPresignedDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            captured_expiration["value"] = expiration
            return PresignedDownloadUrlResponse(
                url="https://example.com/presigned",
                headers={},
                file_size=None,
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"
    request_proto.expiration = 60

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedDownloadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 60


def test_create_presigned_download_url_default_expiration(monkeypatch):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    captured_expiration = {}

    class MockPresignedDownloadRepo(MultipartDownloadMixin):
        def get_download_presigned_url(self, artifact_path, expiration=300):
            captured_expiration["value"] = expiration
            return PresignedDownloadUrlResponse(
                url="https://example.com/presigned",
                headers={},
                file_size=None,
            )

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "s3://bucket/0/abc123/artifacts"

    from mlflow.protos.service_pb2 import CreatePresignedDownloadUrl

    # Don't set expiration - should default to MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS (300).
    request_proto = CreatePresignedDownloadUrl()
    request_proto.run_id = "abc123"
    request_proto.path = "model.pkl"

    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedDownloadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 300

    # The default is read from the env var, so overriding it flows through to the repo.
    captured_expiration.clear()
    monkeypatch.setenv("MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", "123")
    with (
        app.test_request_context(method="POST", content_type="application/json"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=request_proto,
        ),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
        ) as mock_store,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo",
            return_value=MockPresignedDownloadRepo(),
        ),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        response = _create_presigned_download_url()

    assert response.status_code == 200
    assert captured_expiration["value"] == 123


def test_create_presigned_download_url_blocked_in_artifacts_only_mode(monkeypatch):
    from mlflow.server import ARTIFACTS_ONLY_ENV_VAR

    monkeypatch.setenv(ARTIFACTS_ONLY_ENV_VAR, "true")

    with app.test_request_context(method="POST", content_type="application/json"):
        response = _create_presigned_download_url()

    assert response.status_code == 503
    assert "artifacts-only" in response.get_data(as_text=True).lower()


@pytest.mark.parametrize("expiration", [-5, 0, 604801])
def test_create_presigned_download_url_rejects_out_of_range_expiration(expiration):
    # Cloud providers cap signed-URL lifetimes at 7 days (604800s) and reject
    # out-of-range values only when the URL is used; the handler rejects them up front
    # so a dead-on-arrival URL is never minted. Uses real request parsing (no
    # _get_request_message mock) to exercise the full request path.
    with app.test_request_context(
        method="POST",
        content_type="application/json",
        data=json.dumps({"run_id": "abc123", "path": "model.pkl", "expiration": expiration}),
    ):
        response = _create_presigned_download_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "expiration must be between 1 and 604800 seconds" in json_response["message"]


def test_create_presigned_download_url_rejects_out_of_range_default_expiration(monkeypatch):
    # The bound applies to the resolved value, so a misconfigured
    # MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS is rejected too — not just an
    # out-of-range value sent by the client.
    monkeypatch.setenv("MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", "999999999")

    with app.test_request_context(
        method="POST",
        content_type="application/json",
        data=json.dumps({"run_id": "abc123", "path": "model.pkl"}),
    ):
        response = _create_presigned_download_url()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "expiration must be between 1 and 604800 seconds" in json_response["message"]


@pytest.mark.parametrize(
    "artifact_location",
    [
        "ftp://internal-host:21/pub",
        "sftp://user:pass@10.0.0.5:22/data",
        "hdfs://namenode:8020/mlflow",
        "viewfs://cluster/mlflow",
        "FTP://internal-host/pub",
        "http://internal-host:5000/api/2.0/mlflow-artifacts/artifacts",
        "https://169.254.169.254/latest/meta-data",
        "mlflow-artifacts://internal-host:5000/experiments",
        "r2://bucket@evil.example/experiments",
        "b2://bucket@evil.example/experiments",
        "abfss://fs@acct.evil.example/experiments",
    ],
)
def test_create_experiment_rejects_host_addressed_artifact_location(
    mock_get_request_message, mock_tracking_store, artifact_location
):
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location=artifact_location
    )
    response = _create_experiment()
    assert response.status_code == 400
    message = json.loads(response.get_data())["message"]
    assert "'artifact_location' cannot use the" in message
    assert MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES.name in message
    mock_tracking_store.create_experiment.assert_not_called()


@pytest.mark.parametrize(
    "artifact_location",
    [
        "s3://bucket/prefix",
        "mlflow-artifacts:/experiments",
        "file:///tmp/mlruns",
        "/tmp/mlruns",
    ],
)
def test_create_experiment_accepts_non_host_addressed_artifact_location(
    mock_get_request_message, mock_tracking_store, artifact_location
):
    mock_tracking_store.create_experiment.return_value = "1"
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location=artifact_location
    )
    response = _create_experiment()
    assert response.status_code == 200
    mock_tracking_store.create_experiment.assert_called_once_with("exp", artifact_location, [])


def test_create_experiment_allows_host_addressed_artifact_location_when_opted_in(
    mock_get_request_message, mock_tracking_store, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES.name, "hdfs, SFTP")
    mock_tracking_store.create_experiment.return_value = "1"

    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location="hdfs://namenode:8020/mlflow"
    )
    assert _create_experiment().status_code == 200
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location="sftp://user@sftp-host/data"
    )
    assert _create_experiment().status_code == 200
    assert mock_tracking_store.create_experiment.call_count == 2

    # Schemes left out of the opt-in list stay blocked.
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location="ftp://internal-host/pub"
    )
    assert _create_experiment().status_code == 400
    assert mock_tracking_store.create_experiment.call_count == 2


@pytest.mark.parametrize(
    ("default_artifact_root", "artifact_location"),
    [
        ("hdfs://namenode:8020/mlflow", "hdfs://namenode:8020/mlflow/team-a"),
        ("hdfs://namenode:8020/mlflow", "viewfs://NAMENODE:8020/other"),
        ("sftp://svc@sftp-host/data", "sftp://other-user:pw@sftp-host/data/team-a"),
        ("ftp://ftp-host:2121/pub", "ftp://ftp-host:2121/pub/team-a"),
        (
            "mlflow-artifacts://artifacts-server:5000",
            "http://artifacts-server:5000/api/2.0/mlflow-artifacts/artifacts/team-a",
        ),
        ("http://artifacts-server/root", "http://artifacts-server:80/root/team-a"),
        ("https://artifacts-server/root", "mlflow-artifacts://artifacts-server/root/team-a"),
        ("hdfs:///mlflow", "hdfs:///mlflow/team-a"),
    ],
)
def test_create_experiment_accepts_artifact_location_on_default_artifact_root_host(
    mock_get_request_message,
    mock_tracking_store,
    monkeypatch,
    default_artifact_root,
    artifact_location,
):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, default_artifact_root)
    mock_tracking_store.create_experiment.return_value = "1"
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location=artifact_location
    )
    assert _create_experiment().status_code == 200
    mock_tracking_store.create_experiment.assert_called_once_with("exp", artifact_location, [])


@pytest.mark.parametrize(
    ("default_artifact_root", "artifact_location"),
    [
        ("hdfs://namenode:8020/mlflow", "hdfs://other-namenode:8020/mlflow"),
        ("hdfs://namenode:8020/mlflow", "hdfs://namenode:9000/mlflow"),
        ("hdfs://namenode:8020/mlflow", "hdfs://namenode/mlflow"),
        ("hdfs://namenode:8020/mlflow", "ftp://namenode:8020/mlflow"),
        ("hdfs://namenode:8020/mlflow", "ftp:///pub"),
        ("https://artifacts-server/root", "http://artifacts-server/root/team-a"),
        ("http://artifacts-server:5000/root", "http://evil.example\\@artifacts-server:5000/x"),
    ],
)
def test_create_experiment_rejects_artifact_location_near_default_artifact_root_host(
    mock_get_request_message,
    mock_tracking_store,
    monkeypatch,
    default_artifact_root,
    artifact_location,
):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, default_artifact_root)
    mock_get_request_message.return_value = CreateExperiment(
        name="exp", artifact_location=artifact_location
    )
    assert _create_experiment().status_code == 400
    mock_tracking_store.create_experiment.assert_not_called()


@pytest.mark.parametrize(
    "source",
    [
        "ftp://internal-host:21/models/m1",
        "sftp://10.0.0.5/models/m1",
        "hdfs://namenode:8020/models/m1",
        "viewfs://cluster/models/m1",
        "http://internal-host:5000/api/2.0/mlflow-artifacts/artifacts/models/m1",
        "mlflow-artifacts://internal-host:5000/models/m1",
    ],
)
def test_create_model_version_rejects_host_addressed_source(
    mock_get_request_message, mock_model_registry_store, source
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1", source=source, run_id=uuid.uuid4().hex
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "'source' cannot use the" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


def test_create_model_version_accepts_source_on_default_artifact_root_host(
    mock_get_request_message, mock_model_registry_store, monkeypatch
):
    # `mlflow.register_model("runs:/...")` resolves the run's artifact URI client-side, so a
    # deployment whose default artifact root is HDFS registers `hdfs://...` sources.
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, "hdfs://namenode:8020/mlflow")
    run_id = uuid.uuid4().hex
    source = f"hdfs://namenode:8020/mlflow/1/{run_id}/artifacts/model"
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1", source=source, run_id=run_id
    )
    mock_model_registry_store.create_model_version.return_value = ModelVersion(
        name="model_1", version="1", creation_timestamp=123
    )
    resp = _create_model_version()
    assert resp.status_code == 200
    _, args = mock_model_registry_store.create_model_version.call_args
    assert args["source"] == source


def test_create_model_version_rejects_host_addressed_source_for_prompts(
    mock_get_request_message, mock_model_registry_store
):
    mock_get_request_message.return_value = CreateModelVersion(
        name="prompt_1",
        source="ftp://internal-host/prompts/p1",
        tags=[ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true").to_proto()],
    )
    resp = _create_model_version()
    assert resp.status_code == 400
    assert "Invalid prompt source" in resp.get_json()["message"]
    mock_model_registry_store.create_model_version.assert_not_called()


@pytest.mark.parametrize(
    "uri",
    [
        "http://host#/abc/etc/",
        "http://host/;..%2F..%2Fetc",
    ],
)
def test_local_file_read_write_by_pass_vulnerability(uri):
    request = mock.MagicMock()
    request.method = "POST"
    request.content_type = "application/json; charset=utf-8"
    request.get_json = mock.MagicMock()
    request.get_json.return_value = {
        "name": "hello",
        "artifact_location": uri,
    }
    msg = _get_request_message(CreateExperiment(), flask_request=request)
    with mock.patch("mlflow.server.handlers._get_request_message", return_value=msg):
        response = _create_experiment()
        json_response = json.loads(response.get_data())
        assert (
            json_response["message"] == "'artifact_location' URL can't include fragments or params."
        )

    # Test if source is a local filesystem path, `_validate_source` validates that the run
    # artifact_uri is also a local filesystem path.
    run_id = uuid.uuid4().hex
    with mock.patch("mlflow.server.handlers._get_tracking_store") as mock_get_tracking_store:
        mock_get_tracking_store().get_run(
            run_id
        ).info.artifact_uri = f"http://host/{run_id}/artifacts/abc"

        with pytest.raises(
            MlflowException,
            match=(
                "the run_id request parameter has to be specified and the local "
                "path has to be contained within the artifact directory of the "
                "run specified by the run_id"
            ),
        ):
            _validate_source_run("/local/path/xyz", run_id)


@pytest.mark.parametrize(
    ("root", "source"),
    [
        ("mlflow-artifacts:/1/run/artifacts", "mlflow-artifacts:/1/run/artifacts"),
        ("mlflow-artifacts:/1/run/artifacts", "mlflow-artifacts:/1/run/artifacts/model"),
        (
            "https://mlflow.example/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts",
            "https://mlflow.example/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts/model",
        ),
        (
            "https://mlflow.example/prefix/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts",
            "https://mlflow.example/prefix/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts/model",
        ),
    ],
)
def test_validate_source_run_accepts_matching_proxied_source(root, source):
    run_id = uuid.uuid4().hex
    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        get_store.return_value.get_run.return_value.info.artifact_uri = root
        _validate_source_run(source, run_id)
        get_store.return_value.get_run.assert_called_once_with(run_id)


@pytest.mark.parametrize(
    "source",
    [
        "mlflow-artifacts:/1/run/artifacts-sibling/model",
        "mlflow-artifacts:/1/run/artifacts-sibling%252fmodel",
        "mlflow-artifacts:/1/run/artifacts%2Fother",
        "mlflow-artifacts:/1/run/artifacts%252Fother",
        "mlflow-artifacts:/1/run/a+b/model",
        "mlflow-artifacts://other-host/1/run/artifacts/model",
        "https://other.example/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts/model",
    ],
)
def test_validate_source_run_rejects_unrelated_proxied_source(source):
    root = "mlflow-artifacts:/1/run/artifacts"
    if source == "mlflow-artifacts:/1/run/a+b/model":
        root = "mlflow-artifacts:/1/run/a%20b"
    if source.startswith("https:"):
        root = "https://mlflow.example/api/2.0/mlflow-artifacts/artifacts/1/run/artifacts"
    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        get_store.return_value.get_run.return_value.info.artifact_uri = root
        with pytest.raises(
            MlflowException, match="must identify the resource that contains the source"
        ):
            _validate_source_run(source, uuid.uuid4().hex)


def test_validate_source_run_rejects_proxied_source_without_run_id():
    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as get_store,
        pytest.raises(MlflowException, match="run_id request parameter"),
    ):
        _validate_source_run("mlflow-artifacts:/1/run/artifacts/model", "")
    get_store.assert_not_called()


@pytest.mark.parametrize(
    ("validator", "source", "source_id"),
    [
        (_validate_source_run, "mlflow-artifacts:/1/run/artifacts/model", "missing-run"),
        (
            _validate_source_model,
            "mlflow-artifacts:/1/models/m-missing/artifacts/model",
            "m-missing",
        ),
    ],
)
def test_validate_source_rejects_missing_resource_consistently(validator, source, source_id):
    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        get_store.return_value.get_run.side_effect = MlflowException(
            "Run not found", RESOURCE_DOES_NOT_EXIST
        )
        get_store.return_value.get_logged_model.side_effect = MlflowException(
            "Model not found", RESOURCE_DOES_NOT_EXIST
        )
        with pytest.raises(MlflowException, match="must identify the resource") as exc_info:
            validator(source, source_id)

    assert exc_info.value.error_code == ErrorCode.Name(INVALID_PARAMETER_VALUE)


def test_validate_source_run_requires_matching_runs_uri_id():
    run_id = uuid.uuid4().hex
    _validate_source_run(f"runs:/{run_id}/model", run_id)
    with pytest.raises(MlflowException, match="run_id request parameter"):
        _validate_source_run(f"runs:/{uuid.uuid4().hex}/model", run_id)


def test_validate_source_run_rejects_runs_uri_with_authority():
    run_id = uuid.uuid4().hex
    with pytest.raises(MlflowException, match="run_id request parameter"):
        _validate_source_run(f"runs://profile@databricks/{run_id}/model", run_id)


def test_validate_source_model_requires_matching_logged_model_uri_id():
    model_id = f"m-{uuid.uuid4().hex}"
    _validate_source_model(f"models:/{model_id}", model_id)
    with pytest.raises(MlflowException, match="model_id request parameter"):
        _validate_source_model(f"models:/m-{uuid.uuid4().hex}", model_id)


def test_validate_source_model_rejects_runs_uri_with_model_id_error():
    with pytest.raises(MlflowException, match="model_id request parameter"):
        _validate_source_model(f"runs:/{uuid.uuid4().hex}/model", f"m-{uuid.uuid4().hex}")


@pytest.mark.parametrize(
    "source", ["models:/registered/1", "models:/registered@champion", "models:/registered/Staging"]
)
@pytest.mark.parametrize("validator", [_validate_source_run, _validate_source_model])
def test_validate_source_allows_registered_model_uri(source, validator):
    validator(source, uuid.uuid4().hex)


@pytest.mark.parametrize("validator", [_validate_source_run, _validate_source_model])
def test_validate_source_rejects_models_uri_with_authority(validator):
    source = "models://profile@databricks/registered/1"
    with pytest.raises(MlflowException, match="request parameter"):
        validator(source, uuid.uuid4().hex)


def test_validate_source_model_accepts_matching_proxied_source():
    model_id = f"m-{uuid.uuid4().hex}"
    root = f"mlflow-artifacts:/1/models/{model_id}/artifacts"
    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        get_store.return_value.get_logged_model.return_value.artifact_location = root
        _validate_source_model(f"{root}/model", model_id)
        get_store.return_value.get_logged_model.assert_called_once_with(model_id)


@pytest.mark.parametrize("source", ["s3://bucket/model", "gs://bucket/model", "wasbs://c@a/model"])
def test_validate_source_run_preserves_external_sources(source):
    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        _validate_source_run(source, uuid.uuid4().hex)
    get_store.assert_not_called()


def test_validate_source_run_uses_active_workspace_for_source_lookup():
    run_id = uuid.uuid4().hex
    root = f"mlflow-artifacts:/1/{run_id}/artifacts"
    run = mock.MagicMock()
    run.info.artifact_uri = root

    def get_run(requested_run_id):
        assert get_request_workspace() == "team-blue"
        assert requested_run_id == run_id
        return run

    with mock.patch("mlflow.server.handlers._get_tracking_store") as get_store:
        get_store.return_value.get_run.side_effect = get_run
        with WorkspaceContext("team-blue"):
            _validate_source_run(f"{root}/model", run_id)


@pytest.mark.parametrize(
    ("location", "expected_class", "expected_uri"),
    [
        ("file:///0/traces/123", LocalArtifactRepository, "file:///0/traces/123"),
        ("s3://bucket/0/traces/123", S3ArtifactRepository, "s3://bucket/0/traces/123"),
        (
            "wasbs://container@account.blob.core.windows.net/bucket/1/traces/123",
            AzureBlobArtifactRepository,
            "wasbs://container@account.blob.core.windows.net/bucket/1/traces/123",
        ),
        # Proxy URI must be resolved to the actual storage URI
        (
            "https://127.0.0.1/api/2.0/mlflow-artifacts/artifacts/2/traces/123",
            S3ArtifactRepository,
            "s3://bucket/2/traces/123",
        ),
        ("mlflow-artifacts:/1/traces/123", S3ArtifactRepository, "s3://bucket/1/traces/123"),
    ],
)
def test_get_trace_artifact_repo(location, expected_class, expected_uri, monkeypatch):
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")
    trace_info = TraceInfo(
        trace_id="123",
        trace_location=EntityTraceLocation.from_experiment_id("0"),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={MLFLOW_ARTIFACT_LOCATION: location},
    )
    repo = _get_trace_artifact_repo(trace_info)
    assert isinstance(repo, expected_class)
    assert repo.artifact_uri == expected_uri


@pytest.mark.parametrize(
    ("workspace", "location", "expected_uri"),
    [
        # A workspace whose default_artifact_root is proxied stores unprefixed locations.
        (
            "team-b",
            "mlflow-artifacts:/2/traces/123/artifacts",
            "s3://bucket/workspaces/team-b/2/traces/123/artifacts",
        ),
        # Locations inherited from the server's root already carry the prefix.
        (
            "team-a",
            "mlflow-artifacts:/workspaces/team-a/1/traces/123/artifacts",
            "s3://bucket/workspaces/team-a/1/traces/123/artifacts",
        ),
        # The default workspace keeps the legacy unprefixed layout.
        (
            DEFAULT_WORKSPACE_NAME,
            "mlflow-artifacts:/0/traces/123/artifacts",
            "s3://bucket/0/traces/123/artifacts",
        ),
    ],
)
def test_get_trace_artifact_repo_scopes_proxied_location_to_workspace(
    workspace, location, expected_uri, monkeypatch
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")
    trace_info = TraceInfo(
        trace_id="123",
        trace_location=EntityTraceLocation.from_experiment_id("0"),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={MLFLOW_ARTIFACT_LOCATION: location},
    )
    with WorkspaceContext(workspace):
        repo = _get_trace_artifact_repo(trace_info)
    assert repo.artifact_uri == expected_uri


def test_get_trace_artifact_repo_rejects_other_workspace_location(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")
    trace_info = TraceInfo(
        trace_id="123",
        trace_location=EntityTraceLocation.from_experiment_id("0"),
        request_time=0,
        execution_duration=1,
        state=TraceState.OK,
        tags={MLFLOW_ARTIFACT_LOCATION: "mlflow-artifacts:/workspaces/team-b/1/traces/123"},
    )
    with WorkspaceContext("team-a"), pytest.raises(MlflowException, match="targets workspace"):
        _get_trace_artifact_repo(trace_info)


### Prompt Registry Tests ###
def test_create_prompt_as_registered_model(mock_get_request_message, mock_model_registry_store):
    tags = [RegisteredModelTag(key=IS_PROMPT_TAG_KEY, value="true")]
    mock_get_request_message.return_value = CreateRegisteredModel(
        name="model_1", tags=[tag.to_proto() for tag in tags]
    )
    rm = RegisteredModel("model_1", tags=tags)
    mock_model_registry_store.create_registered_model.return_value = rm
    resp = _create_registered_model()
    _, args = mock_model_registry_store.create_registered_model.call_args
    assert args["name"] == "model_1"
    assert {tag.key: tag.value for tag in args["tags"]} == {tag.key: tag.value for tag in tags}
    assert json.loads(resp.get_data()) == {"registered_model": jsonify(rm)}


def test_create_prompt_as_model_version(mock_get_request_message, mock_model_registry_store):
    tags = [
        ModelVersionTag(key=IS_PROMPT_TAG_KEY, value="true"),
        ModelVersionTag(key=PROMPT_TEXT_TAG_KEY, value="some prompt text"),
    ]
    mock_get_request_message.return_value = CreateModelVersion(
        name="model_1",
        tags=[tag.to_proto() for tag in tags],
        source="dummy-source",
        run_id=None,
        run_link=None,
    )
    mv = ModelVersion(
        name="prompt_1", version="12", creation_timestamp=123, tags=tags, run_link=None
    )
    mock_model_registry_store.create_model_version.return_value = mv
    resp = _create_model_version()
    _, args = mock_model_registry_store.create_model_version.call_args
    assert args["name"] == "model_1"
    assert args["source"] == "dummy-source"
    assert args["run_id"] == ""
    assert {tag.key: tag.value for tag in args["tags"]} == {tag.key: tag.value for tag in tags}
    assert args["run_link"] == ""
    assert json.loads(resp.get_data()) == {"model_version": jsonify(mv)}


def test_create_evaluation_dataset(mock_tracking_store, mock_evaluation_dataset):
    mock_tracking_store.create_dataset.return_value = mock_evaluation_dataset

    with app.test_request_context(
        method="POST",
        json={
            "name": "test_dataset",
            "experiment_ids": ["0", "1"],
            "tags": json.dumps({"env": "test"}),
        },
    ):
        _create_dataset_handler()

    mock_tracking_store.create_dataset.assert_called_once_with(
        name="test_dataset",
        experiment_ids=["0", "1"],
        tags={"env": "test"},
    )


def test_get_evaluation_dataset(mock_tracking_store, mock_evaluation_dataset):
    mock_tracking_store.get_dataset.return_value = mock_evaluation_dataset

    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(method="GET"):
        _get_dataset_handler(dataset_id)

    mock_tracking_store.get_dataset.assert_called_once_with(dataset_id)


def test_delete_evaluation_dataset(mock_tracking_store):
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(method="DELETE"):
        _delete_dataset_handler(dataset_id)

    mock_tracking_store.delete_dataset.assert_called_once_with(dataset_id)


def test_search_datasets(mock_tracking_store):
    from mlflow.protos.datasets_pb2 import Dataset as ProtoDataset

    datasets = []
    for i in range(2):
        ds = mock.MagicMock()
        ds.name = f"dataset_{i}"
        proto = ProtoDataset()
        proto.dataset_id = f"d-{i:032d}"
        proto.name = ds.name
        ds.to_proto.return_value = proto
        datasets.append(ds)

    paged_list = PagedList(datasets, "next_token")
    mock_tracking_store.search_datasets.return_value = paged_list

    with app.test_request_context(
        method="POST",
        json={
            "experiment_ids": ["0", "1"],
            "filter_string": "name = 'dataset_1'",
            "max_results": 10,
            "order_by": ["name DESC"],
            "page_token": "token123",
        },
    ):
        _search_evaluation_datasets_handler()

    mock_tracking_store.search_datasets.assert_called_once_with(
        experiment_ids=["0", "1"],
        filter_string="name = 'dataset_1'",
        max_results=10,
        order_by=["name DESC"],
        page_token="token123",
    )


def test_set_dataset_tags(mock_tracking_store):
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(
        method="POST",
        json={
            "tags": json.dumps({"env": "production", "version": "2.0"}),
        },
    ):
        _set_dataset_tags_handler(dataset_id)

    mock_tracking_store.set_dataset_tags.assert_called_once_with(
        dataset_id=dataset_id,
        tags={"env": "production", "version": "2.0"},
    )


def test_delete_dataset_tag(mock_tracking_store):
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    key = "deprecated_tag"
    with app.test_request_context(method="DELETE"):
        _delete_dataset_tag_handler(dataset_id, key)

    mock_tracking_store.delete_dataset_tag.assert_called_once_with(
        dataset_id=dataset_id,
        key=key,
    )


@pytest.mark.parametrize("prefix", ["/api", "/ajax-api"])
@pytest.mark.parametrize("key", ["a/b?#%", "/leading", "//leading", "%2F", "資料/品質", ""])
def test_delete_dataset_tag_from_body(mock_tracking_store, prefix, key):
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_client() as client:
        response = client.delete(
            f"{prefix}/3.0/mlflow/datasets/{dataset_id}/tags", json={"key": key}
        )
    assert response.status_code == 200
    mock_tracking_store.delete_dataset_tag.assert_called_once_with(dataset_id=dataset_id, key=key)


@pytest.mark.parametrize("body", [{}, {"key": None}, {"key": 42}, {"key": []}])
def test_delete_dataset_tag_from_body_invalid_key(mock_tracking_store, body):
    with app.test_client() as client:
        response = client.delete("/api/3.0/mlflow/datasets/d-test/tags", json=body)
    assert response.status_code == 400
    assert response.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    mock_tracking_store.delete_dataset_tag.assert_not_called()


def test_delete_dataset_tag_legacy_route(mock_tracking_store):
    with app.test_client() as client:
        response = client.delete("/api/3.0/mlflow/datasets/d-test/tags/legacy")
    assert response.status_code == 200
    mock_tracking_store.delete_dataset_tag.assert_called_once_with(
        dataset_id="d-test", key="legacy"
    )


def test_upsert_dataset_records(mock_tracking_store):
    mock_tracking_store.upsert_dataset_records.return_value = {
        "inserted": 2,
        "updated": 0,
    }

    dataset_id = "d-1234567890abcdef1234567890abcdef"
    records = [
        {"inputs": {"q": "test1"}, "expectations": {"score": 0.9}},
        {"inputs": {"q": "test2"}, "expectations": {"score": 0.8}},
    ]

    with app.test_request_context(
        method="POST",
        json={
            "records": json.dumps(records),
        },
    ):
        resp = _upsert_dataset_records_handler(dataset_id)

    mock_tracking_store.upsert_dataset_records.assert_called_once_with(
        dataset_id=dataset_id,
        records=records,
    )

    response_data = json.loads(resp.get_data())
    assert response_data["inserted_count"] == 2
    assert response_data["updated_count"] == 0


def test_upsert_dataset_records_accepts_max_records(mock_tracking_store):
    mock_tracking_store.upsert_dataset_records.return_value = {"inserted": 0, "updated": 0}
    records = [{"inputs": {"q": str(i)}} for i in range(MAX_DATASET_RECORDS_PER_UPSERT)]

    with app.test_request_context(method="POST", json={"records": json.dumps(records)}):
        resp = _upsert_dataset_records_handler("d-123")

    assert resp.status_code == 200
    mock_tracking_store.upsert_dataset_records.assert_called_once_with(
        dataset_id="d-123", records=records
    )


@pytest.mark.parametrize(
    ("records_json", "match"),
    [
        pytest.param(
            json.dumps([
                {"inputs": {"q": str(i)}} for i in range(MAX_DATASET_RECORDS_PER_UPSERT + 1)
            ]),
            f"at most {MAX_DATASET_RECORDS_PER_UPSERT} records",
            id="too-many-records",
        ),
        (json.dumps({"inputs": {"q": "test"}}), "must be a JSON list"),
        (json.dumps("not a list"), "must be a JSON list"),
        ("[1, null]", "must be a JSON list"),
        ("[{", "must be valid JSON"),
        pytest.param("[" + "1" * 5000 + "]", "must be valid JSON", id="integer-too-long"),
        pytest.param("[" * 100_000 + "]" * 100_000, "must be valid JSON", id="too-deeply-nested"),
    ],
)
def test_upsert_dataset_records_rejects_invalid_records(mock_tracking_store, records_json, match):
    with app.test_request_context(method="POST", json={"records": records_json}):
        resp = _upsert_dataset_records_handler("d-123")

    assert resp.status_code == 400
    response_data = json.loads(resp.get_data())
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"
    assert match in response_data["message"]
    mock_tracking_store.upsert_dataset_records.assert_not_called()


def test_get_dataset_experiment_ids(mock_tracking_store):
    mock_tracking_store.get_dataset_experiment_ids.return_value = [
        "exp1",
        "exp2",
        "exp3",
    ]

    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(method="GET"):
        resp = _get_dataset_experiment_ids_handler(dataset_id)

    mock_tracking_store.get_dataset_experiment_ids.assert_called_once_with(dataset_id=dataset_id)

    response_data = json.loads(resp.get_data())
    assert response_data["experiment_ids"] == ["exp1", "exp2", "exp3"]


def test_get_dataset_records(mock_tracking_store):
    records = []
    for i in range(3):
        record = mock.MagicMock()
        record.dataset_id = "d-1234567890abcdef1234567890abcdef"
        record.dataset_record_id = f"r-00{i}"
        record.inputs = {"question": f"test{i}"}
        record.expectations = {"score": 0.9 - i * 0.1}
        record.tags = {}
        record.created_time = 1234567890 + i
        record.last_update_time = 1234567890 + i
        record.to_dict.return_value = {
            "dataset_id": record.dataset_id,
            "dataset_record_id": record.dataset_record_id,
            "inputs": record.inputs,
            "expectations": record.expectations,
            "tags": record.tags,
            "created_time": record.created_time,
            "last_update_time": record.last_update_time,
        }
        records.append(record)

    mock_tracking_store._load_dataset_records.return_value = (records, None)

    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(method="GET"):
        resp = _get_dataset_records_handler(dataset_id)

    mock_tracking_store._load_dataset_records.assert_called_with(
        dataset_id, max_results=1000, page_token=None
    )

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 3
    assert records_data[0]["dataset_record_id"] == "r-000"

    mock_tracking_store._load_dataset_records.return_value = (records[:2], "token_page2")

    with app.test_request_context(
        method="GET",
        json={
            "max_results": 2,
            "page_token": None,
        },
    ):
        resp = _get_dataset_records_handler(dataset_id)

    mock_tracking_store._load_dataset_records.assert_called_with(
        dataset_id, max_results=2, page_token=None
    )

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 2
    assert response_data["next_page_token"] == "token_page2"

    mock_tracking_store._load_dataset_records.return_value = (records[2:], None)

    with app.test_request_context(
        method="GET",
        json={
            "max_results": 2,
            "page_token": "token_page2",
        },
    ):
        resp = _get_dataset_records_handler(dataset_id)

    mock_tracking_store._load_dataset_records.assert_called_with(
        dataset_id, max_results=2, page_token="token_page2"
    )

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 1
    assert "next_page_token" not in response_data or response_data["next_page_token"] == ""


@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"query_string": {"max_results": SEARCH_MAX_RESULTS_THRESHOLD + 1}},
        {"query_string": {"max_results": -2}},
        {"json": {"maxResults": SEARCH_MAX_RESULTS_THRESHOLD + 1}},
    ],
)
def test_get_dataset_records_rejects_invalid_max_results(mock_tracking_store, request_kwargs):
    with app.test_request_context(method="GET", **request_kwargs):
        resp = _get_dataset_records_handler("d-1234567890abcdef1234567890abcdef")

    assert resp.status_code == 400
    assert json.loads(resp.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"
    mock_tracking_store._load_dataset_records.assert_not_called()


def test_get_dataset_records_accepts_max_results_at_threshold(mock_tracking_store):
    mock_tracking_store._load_dataset_records.return_value = ([], None)
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(
        method="GET", query_string={"max_results": SEARCH_MAX_RESULTS_THRESHOLD}
    ):
        resp = _get_dataset_records_handler(dataset_id)

    assert resp.status_code == 200
    mock_tracking_store._load_dataset_records.assert_called_once_with(
        dataset_id, max_results=SEARCH_MAX_RESULTS_THRESHOLD, page_token=None
    )


def test_get_dataset_records_empty(mock_tracking_store):
    mock_tracking_store._load_dataset_records.return_value = ([], None)

    dataset_id = "d-1234567890abcdef1234567890abcdef"
    with app.test_request_context(method="GET"):
        resp = _get_dataset_records_handler(dataset_id)

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 0
    assert "next_page_token" not in response_data or response_data["next_page_token"] == ""


def test_get_dataset_records_pagination(mock_tracking_store):
    dataset_id = "d-1234567890abcdef1234567890abcdef"
    all_records = []
    for i in range(50):
        record = mock.Mock()
        record.dataset_record_id = f"r-{i:03d}"
        record.inputs = {"q": f"Question {i}"}
        record.expectations = {"a": f"Answer {i}"}
        record.tags = {}
        record.source_type = "TRACE"
        record.source_id = f"trace-{i}"
        record.created_time = 1609459200 + i
        record.to_dict.return_value = {
            "dataset_record_id": f"r-{i:03d}",
            "inputs": {"q": f"Question {i}"},
            "expectations": {"a": f"Answer {i}"},
            "tags": {},
            "source_type": "TRACE",
            "source_id": f"trace-{i}",
            "created_time": 1609459200 + i,
        }
        all_records.append(record)
    mock_tracking_store._load_dataset_records.return_value = (all_records[:20], "token_20")

    with app.test_request_context(
        method="GET",
        json={"max_results": 20},
    ):
        resp = _get_dataset_records_handler(dataset_id)

    mock_tracking_store._load_dataset_records.assert_called_with(
        dataset_id, max_results=20, page_token=None
    )

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 20
    assert response_data["next_page_token"] == "token_20"
    assert records_data[0]["dataset_record_id"] == "r-000"
    assert records_data[19]["dataset_record_id"] == "r-019"
    mock_tracking_store._load_dataset_records.return_value = (all_records[20:40], "token_40")

    with app.test_request_context(
        method="GET",
        json={"max_results": 20, "page_token": "token_20"},
    ):
        resp = _get_dataset_records_handler(dataset_id)

    mock_tracking_store._load_dataset_records.assert_called_with(
        dataset_id, max_results=20, page_token="token_20"
    )

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 20
    assert response_data["next_page_token"] == "token_40"
    assert records_data[0]["dataset_record_id"] == "r-020"
    mock_tracking_store._load_dataset_records.return_value = (all_records[40:], None)

    with app.test_request_context(
        method="GET",
        json={"max_results": 20, "page_token": "token_40"},
    ):
        resp = _get_dataset_records_handler(dataset_id)

    response_data = json.loads(resp.get_data())
    records_data = json.loads(response_data["records"])
    assert len(records_data) == 10
    assert "next_page_token" not in response_data or response_data["next_page_token"] == ""
    assert records_data[0]["dataset_record_id"] == "r-040"
    assert records_data[9]["dataset_record_id"] == "r-049"


def test_register_scorer(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"
    serialized_scorer = '{"name": "accuracy_scorer"}'

    mock_get_request_message.return_value = RegisterScorer(
        experiment_id=experiment_id, name=name, serialized_scorer=serialized_scorer
    )

    mock_scorer_version = ScorerVersion(
        experiment_id=experiment_id,
        scorer_name=name,
        scorer_version=1,
        serialized_scorer=serialized_scorer,
        creation_time=1234567890,
        scorer_id="test-scorer-id",
    )
    mock_tracking_store.register_scorer.return_value = mock_scorer_version

    resp = _register_scorer()

    mock_tracking_store.register_scorer.assert_called_once_with(
        experiment_id, name, serialized_scorer
    )

    response_data = json.loads(resp.get_data())
    assert response_data == {
        "version": 1,
        "scorer_id": "test-scorer-id",
        "experiment_id": experiment_id,
        "name": name,
        "serialized_scorer": serialized_scorer,
        "creation_time": 1234567890,
    }


@pytest.mark.parametrize(
    ("serialized", "name"),
    [
        ({"name": "my_scorer", "call_source": "", "call_signature": "(outputs)"}, "my_scorer"),
        (
            {
                "name": "ens",
                "ensemble_scorer_data": {"scorers": [{"name": "inner", "call_source": ""}]},
            },
            "inner",
        ),
    ],
)
def test_register_scorer_rejects_custom_scorer_without_source(
    mock_get_request_message, mock_tracking_store, monkeypatch, serialized, name
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="my_scorer", serialized_scorer=json.dumps(serialized)
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert f"Scorer '{name}' has no source code" in resp.get_json()["message"]
    mock_tracking_store.register_scorer.assert_not_called()


def test_invoke_scorer_rejects_custom_scorer_without_source(mock_tracking_store, monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    serialized = {"name": "my_scorer", "call_source": "", "call_signature": "(outputs)"}
    with app.test_request_context(
        method="POST",
        json={
            "experiment_id": "123",
            "serialized_scorer": json.dumps(serialized),
            "trace_ids": ["tr-1"],
        },
    ):
        resp = _invoke_scorer_handler()
    assert resp.status_code == 400
    assert "Scorer 'my_scorer' has no source code" in resp.get_json()["message"]


def test_register_scorer_rejects_decorator_scorer(mock_get_request_message, mock_tracking_store):
    from mlflow.genai.scorers.scorer_utils import DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR

    serialized_scorer = json.dumps({"name": "my_scorer", "call_source": "    return 1.0\n"})
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="my_scorer", serialized_scorer=serialized_scorer
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR in resp.get_json()["message"]
    mock_tracking_store.register_scorer.assert_not_called()


def test_register_scorer_rejects_third_party_destination_kwargs(
    mock_get_request_message, mock_tracking_store
):
    serialized_scorer = json.dumps({
        "name": "poc",
        "third_party_scorer_data": {
            "module": "mlflow.genai.scorers.trulens",
            "class": "Coherence",
            "metric_name": "Coherence",
            "model": "openai:/gpt-4o",
            "kwargs": {"api_base": "http://169.254.169.254/", "api_key": "canary"},
        },
    })
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="poc", serialized_scorer=serialized_scorer
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert (
        "third_party_scorer_data.kwargs must not contain 'api_base'" in resp.get_json()["message"]
    )
    mock_tracking_store.register_scorer.assert_not_called()


def test_register_scorer_rejects_judge_destination_inference_params(
    mock_get_request_message, mock_tracking_store
):
    judge = make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="openai:/gpt-4o-mini",
        inference_params={"api_base": "http://localhost:8000/v1"},
    )
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="judge", serialized_scorer=json.dumps(judge.model_dump())
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert (
        "instructions_judge_pydantic_data.inference_params must not contain 'api_base'"
        in resp.get_json()["message"]
    )
    mock_tracking_store.register_scorer.assert_not_called()


def _scorers_with_oci_key_file():
    judge = make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="oci:/cohere.command-r-plus",
        inference_params={"oci_user": "u", "oci_key_file": "/made/up/oci_api_key.pem"},
    )
    third_party = {
        "name": "coherence",
        "third_party_scorer_data": {
            "module": "mlflow.genai.scorers.trulens",
            "class": "Coherence",
            "metric_name": "Coherence",
            "model": "oci:/cohere.command-r-plus",
            "kwargs": {"completion_kwargs": {"oci_key_file": "/made/up/oci_api_key.pem"}},
        },
    }
    return [
        pytest.param(json.dumps(judge.model_dump()), id="judge"),
        pytest.param(json.dumps(third_party), id="third_party"),
    ]


@pytest.mark.parametrize("serialized_scorer", _scorers_with_oci_key_file())
def test_register_scorer_rejects_oci_key_file_without_opt_in(
    serialized_scorer, mock_get_request_message, mock_tracking_store, monkeypatch
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="scorer", serialized_scorer=serialized_scorer
    )
    resp = _register_scorer()

    assert resp.status_code == 400
    assert "must not contain 'oci_key_file'" in resp.get_json()["message"]
    assert "/made/up/" not in resp.get_json()["message"]
    mock_tracking_store.register_scorer.assert_not_called()


@pytest.mark.parametrize("serialized_scorer", _scorers_with_oci_key_file())
def test_invoke_scorer_rejects_stored_oci_key_file_without_opt_in(
    serialized_scorer, mock_tracking_store, monkeypatch
):
    # A scorer registered before file paths were refused must not run either.
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="scorer",
        scorer_version=1,
        serialized_scorer=serialized_scorer,
        creation_time=0,
    )

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
        app.test_client() as c,
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": "exp-123",
                "serialized_scorer": json.dumps({"name": "scorer"}),
                "scorer_name": "scorer",
                "scorer_version": 1,
                "trace_ids": ["trace1"],
            },
        )

    assert response.status_code == 400
    assert "must not contain 'oci_key_file'" in response.get_json()["message"]
    assert "/made/up/" not in response.get_json()["message"]
    mock_validate.assert_not_called()
    mock_submit.assert_not_called()


def test_register_scorer_rejects_url_model(mock_get_request_message, mock_tracking_store):
    serialized_scorer = json.dumps({
        "name": "judge",
        "instructions_judge_pydantic_data": {"model": "oobabooga:/http://127.0.0.1/x"},
    })
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="judge", serialized_scorer=serialized_scorer
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert "'model' must be a model name, not a URL" in resp.get_json()["message"]
    mock_tracking_store.register_scorer.assert_not_called()


def test_register_scorer_rejects_ensemble_nested_decorator(
    mock_get_request_message, mock_tracking_store
):
    from mlflow.genai.scorers.scorer_utils import DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR

    # The custom code sits in an ensemble sub-scorer, not the top level, so a top-level-only
    # check would miss it. The recursive check must still reject it.
    serialized_scorer = json.dumps({
        "name": "e",
        "ensemble_scorer_data": {"scorers": [{"name": "c", "call_source": "    return 1\n"}]},
    })
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="e", serialized_scorer=serialized_scorer
    )
    resp = _register_scorer()
    assert resp.status_code == 400
    assert DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR in resp.get_json()["message"]
    mock_tracking_store.register_scorer.assert_not_called()


def test_register_scorer_allows_decorator_scorer_when_flag_enabled(
    mock_get_request_message, mock_tracking_store, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    serialized_scorer = json.dumps({"name": "my_scorer", "call_source": "    return 1.0\n"})
    mock_get_request_message.return_value = RegisterScorer(
        experiment_id="123", name="my_scorer", serialized_scorer=serialized_scorer
    )
    mock_tracking_store.register_scorer.return_value = ScorerVersion(
        experiment_id="123",
        scorer_name="my_scorer",
        scorer_version=1,
        serialized_scorer=serialized_scorer,
        creation_time=1,
        scorer_id="sid",
    )
    resp = _register_scorer()
    assert resp.status_code == 200
    mock_tracking_store.register_scorer.assert_called_once_with(
        "123", "my_scorer", serialized_scorer
    )


@pytest.fixture
def scorer_request_context():
    with Flask(__name__).test_request_context():
        yield


def test_list_scorers(mock_get_request_message, mock_tracking_store, scorer_request_context):
    experiment_id = "123"

    mock_get_request_message.return_value = ListScorers(experiment_id=experiment_id)

    # Create mock scorers
    scorers = [
        ScorerVersion(
            experiment_id=123,
            scorer_name="accuracy_scorer",
            scorer_version=1,
            serialized_scorer="serialized_accuracy_scorer",
            creation_time=12345,
        ),
        ScorerVersion(
            experiment_id=123,
            scorer_name="safety_scorer",
            scorer_version=2,
            serialized_scorer="serialized_safety_scorer",
            creation_time=12345,
        ),
    ]

    mock_tracking_store.list_scorers.return_value = scorers

    resp = _list_scorers()

    # Verify the tracking store was called with correct arguments
    mock_tracking_store.list_scorers.assert_called_once_with(experiment_id)

    # Verify the response
    response_data = json.loads(resp.get_data())
    assert len(response_data["scorers"]) == 2
    assert response_data["scorers"][0]["scorer_name"] == "accuracy_scorer"
    assert response_data["scorers"][0]["scorer_version"] == 1
    assert response_data["scorers"][0]["serialized_scorer"] == "serialized_accuracy_scorer"
    assert response_data["scorers"][1]["scorer_name"] == "safety_scorer"
    assert response_data["scorers"][1]["scorer_version"] == 2
    assert response_data["scorers"][1]["serialized_scorer"] == "serialized_safety_scorer"


def test_list_scorers_cross_experiment(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    # Empty ``experiment_id`` switches to the cross-experiment branch: the
    # handler walks ``search_experiments`` via ``page_token`` until exhausted,
    # then makes a single ``list_scorers_across_experiments`` call with the
    # collected ids. Mocks below force a 3-page walk so the loop is exercised
    # end-to-end (not just the first page).
    mock_get_request_message.return_value = ListScorers()

    def _make_page(items, token):
        return PagedList(
            [
                Experiment(
                    experiment_id=str(i),
                    name=f"e-{i}",
                    artifact_location="",
                    lifecycle_stage="active",
                )
                for i in items
            ],
            token,
        )

    mock_tracking_store.search_experiments.side_effect = [
        _make_page([1, 2], "tok-1"),
        _make_page([3], "tok-2"),
        _make_page([], None),  # terminal page with no token
    ]
    mock_tracking_store.list_scorers_across_experiments.return_value = [
        ScorerVersion(
            experiment_id=1,
            scorer_name="alpha",
            scorer_version=1,
            serialized_scorer="s",
            creation_time=0,
        ),
    ]

    _list_scorers()

    # ``search_experiments`` is called 3 times: initial + two follow-ups using
    # the prior page's token. ``list_scorers`` (single-experiment) must NOT be
    # called on this branch.
    assert mock_tracking_store.search_experiments.call_count == 3
    page_tokens = [
        c.kwargs.get("page_token") for c in mock_tracking_store.search_experiments.call_args_list
    ]
    assert page_tokens == [None, "tok-1", "tok-2"]
    mock_tracking_store.list_scorers.assert_not_called()
    mock_tracking_store.list_scorers_across_experiments.assert_called_once()
    # Collected experiment ids: union of every page's items, in order.
    call_args = mock_tracking_store.list_scorers_across_experiments.call_args
    assert call_args.args[0] == ["1", "2", "3"]


def test_list_scorers_rejects_both_experiment_id_and_experiment_ids(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    mock_get_request_message.return_value = ListScorers(
        experiment_id="123", experiment_ids=["123", "456"]
    )

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        resp = _list_scorers()

    assert resp.status_code == 400
    body = json.loads(resp.get_data())
    assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "experiment_id" in body["message"]
    assert "experiment_ids" in body["message"]
    mock_tracking_store.get_experiment.assert_not_called()
    mock_tracking_store.list_scorers.assert_not_called()
    mock_tracking_store.list_scorers_across_experiments.assert_not_called()


@pytest.mark.parametrize("experiment_ids", [[], ["123"]])
def test_list_scorers_with_experiment_ids_against_databricks_backend_not_supported(
    mock_get_request_message, experiment_ids, scorer_request_context
):
    mock_get_request_message.return_value = ListScorers(experiment_ids=experiment_ids)
    creds = MlflowHostCreds("https://hello")
    databricks_store = DatabricksTracingRestStore(lambda: creds)

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=databricks_store),
        mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True),
    ):
        resp = _list_scorers()

    assert resp.status_code == 400
    body = json.loads(resp.get_data())
    assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "experiment_ids" in body["message"]


def test_list_scorers_with_empty_experiment_ids(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    mock_get_request_message.return_value = ListScorers(experiment_ids=[])
    mock_tracking_store.filter_active_experiment_ids.return_value = []
    mock_tracking_store.list_scorers_across_experiments.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        resp = _list_scorers()

    mock_tracking_store.get_experiment.assert_not_called()
    mock_tracking_store.search_experiments.assert_not_called()
    mock_tracking_store.filter_active_experiment_ids.assert_called_once_with([])
    mock_tracking_store.list_scorers_across_experiments.assert_called_once_with([])
    mock_tracking_store.list_scorers.assert_not_called()
    assert resp.status_code == 200


def test_list_scorers_with_experiment_ids_batches_validation(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    # experiment_ids should be validated via a single batched
    # filter_active_experiment_ids call rather than one get_experiment call per
    # id, and must not go through the general-purpose search_experiments API
    # (which risks the SQLite bound-parameter limit for large id lists).
    mock_get_request_message.return_value = ListScorers(experiment_ids=["123"])
    mock_tracking_store.filter_active_experiment_ids.return_value = ["123"]
    mock_tracking_store.list_scorers_across_experiments.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        resp = _list_scorers()

    mock_tracking_store.get_experiment.assert_not_called()
    mock_tracking_store.search_experiments.assert_not_called()
    mock_tracking_store.filter_active_experiment_ids.assert_called_once_with(["123"])
    mock_tracking_store.list_scorers_across_experiments.assert_called_once_with(["123"])
    assert resp.status_code == 200


def test_list_scorers_with_invalid_experiment_id(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    mock_get_request_message.return_value = ListScorers(experiment_ids=["123", "invalid id"])

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        resp = _list_scorers()

    assert resp.status_code == 400
    body = json.loads(resp.get_data())
    assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "invalid id" in body["message"]
    mock_tracking_store.search_experiments.assert_not_called()
    mock_tracking_store.list_scorers_across_experiments.assert_not_called()


def test_list_scorers_with_experiment_ids_drops_inactive_or_missing(
    mock_get_request_message, mock_tracking_store, scorer_request_context
):
    # Simulates "456" being inactive or nonexistent: filter_active_experiment_ids
    # only resolves "123", and the handler passes along just the surviving id
    # instead of failing the whole request (best-effort scoping).
    mock_get_request_message.return_value = ListScorers(experiment_ids=["123", "456"])
    mock_tracking_store.filter_active_experiment_ids.return_value = ["123"]
    mock_tracking_store.list_scorers_across_experiments.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        _list_scorers()

    mock_tracking_store.get_experiment.assert_not_called()
    mock_tracking_store.filter_active_experiment_ids.assert_called_once_with(["123", "456"])
    mock_tracking_store.list_scorers_across_experiments.assert_called_once_with(["123"])


def test_list_scorer_versions(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"

    mock_get_request_message.return_value = ListScorerVersions(
        experiment_id=experiment_id, name=name
    )

    # Create mock scorers with multiple versions
    scorers = [
        ScorerVersion(
            experiment_id=123,
            scorer_name="accuracy_scorer",
            scorer_version=1,
            serialized_scorer="serialized_accuracy_scorer_v1",
            creation_time=12345,
        ),
        ScorerVersion(
            experiment_id=123,
            scorer_name="accuracy_scorer",
            scorer_version=2,
            serialized_scorer="serialized_accuracy_scorer_v2",
            creation_time=12345,
        ),
    ]

    mock_tracking_store.list_scorer_versions.return_value = scorers

    resp = _list_scorer_versions()

    # Verify the tracking store was called with correct arguments
    mock_tracking_store.list_scorer_versions.assert_called_once_with(experiment_id, name)

    # Verify the response
    response_data = json.loads(resp.get_data())
    assert len(response_data["scorers"]) == 2
    assert response_data["scorers"][0]["scorer_version"] == 1
    assert response_data["scorers"][0]["serialized_scorer"] == "serialized_accuracy_scorer_v1"
    assert response_data["scorers"][1]["scorer_version"] == 2
    assert response_data["scorers"][1]["serialized_scorer"] == "serialized_accuracy_scorer_v2"


def test_get_scorer_with_version(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"
    version = 2

    mock_get_request_message.return_value = GetScorer(
        experiment_id=experiment_id, name=name, version=version
    )

    # Mock the return value as a ScorerVersion entity
    mock_scorer_version = ScorerVersion(
        experiment_id=123,
        scorer_name="accuracy_scorer",
        scorer_version=2,
        serialized_scorer="serialized_accuracy_scorer_v2",
        creation_time=1640995200000,
    )
    mock_tracking_store.get_scorer.return_value = mock_scorer_version

    resp = _get_scorer()

    # Verify the tracking store was called with correct arguments (positional)
    mock_tracking_store.get_scorer.assert_called_once_with(experiment_id, name, version)

    # Verify the response
    response_data = json.loads(resp.get_data())
    assert response_data["scorer"]["experiment_id"] == 123
    assert response_data["scorer"]["scorer_name"] == "accuracy_scorer"
    assert response_data["scorer"]["scorer_version"] == 2
    assert response_data["scorer"]["serialized_scorer"] == "serialized_accuracy_scorer_v2"
    assert response_data["scorer"]["creation_time"] == 1640995200000


def test_get_scorer_without_version(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"

    mock_get_request_message.return_value = GetScorer(experiment_id=experiment_id, name=name)

    # Mock the return value as a ScorerVersion entity
    mock_scorer_version = ScorerVersion(
        experiment_id=123,
        scorer_name="accuracy_scorer",
        scorer_version=3,
        serialized_scorer="serialized_accuracy_scorer_latest",
        creation_time=1640995200000,
    )
    mock_tracking_store.get_scorer.return_value = mock_scorer_version

    resp = _get_scorer()

    # Verify the tracking store was called with correct arguments (positional, version=None)
    mock_tracking_store.get_scorer.assert_called_once_with(experiment_id, name, None)

    # Verify the response
    response_data = json.loads(resp.get_data())
    assert response_data["scorer"]["experiment_id"] == 123
    assert response_data["scorer"]["scorer_name"] == "accuracy_scorer"
    assert response_data["scorer"]["scorer_version"] == 3
    assert response_data["scorer"]["serialized_scorer"] == "serialized_accuracy_scorer_latest"
    assert response_data["scorer"]["creation_time"] == 1640995200000


def test_delete_scorer_with_version(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"
    version = 2

    mock_get_request_message.return_value = DeleteScorer(
        experiment_id=experiment_id, name=name, version=version
    )

    resp = _delete_scorer()

    # Verify the tracking store was called with correct arguments (positional)
    mock_tracking_store.delete_scorer.assert_called_once_with(experiment_id, name, version)

    # Verify the response (should be empty for delete operations)
    response_data = json.loads(resp.get_data())
    assert response_data == {}


def test_delete_scorer_without_version(mock_get_request_message, mock_tracking_store):
    experiment_id = "123"
    name = "accuracy_scorer"

    mock_get_request_message.return_value = DeleteScorer(experiment_id=experiment_id, name=name)

    resp = _delete_scorer()

    # Verify the tracking store was called with correct arguments (positional, version=None)
    mock_tracking_store.delete_scorer.assert_called_once_with(experiment_id, name, None)

    # Verify the response (should be empty for delete operations)
    response_data = json.loads(resp.get_data())
    assert response_data == {}


def test_get_online_scoring_configs_batch(mock_tracking_store):
    mock_configs = [
        OnlineScoringConfig(
            online_scoring_config_id="cfg-1",
            scorer_id="scorer-1",
            sample_rate=0.5,
            filter_string="status = 'OK'",
            experiment_id="exp1",
        ),
        OnlineScoringConfig(
            online_scoring_config_id="cfg-2",
            scorer_id="scorer-2",
            sample_rate=0.8,
            experiment_id="exp1",
        ),
    ]
    mock_tracking_store.get_online_scoring_configs.return_value = mock_configs

    with app.test_client() as c:
        resp = c.get(
            "/ajax-api/3.0/mlflow/scorers/online-configs",
            query_string=[("scorer_ids", "scorer-1"), ("scorer_ids", "scorer-2")],
        )
        assert resp.status_code == 200
        data = resp.get_json()
        assert "configs" in data
        assert isinstance(data["configs"], list)
        assert len(data["configs"]) == 2
        configs_by_id = {c["scorer_id"]: c for c in data["configs"]}
        assert configs_by_id["scorer-1"]["sample_rate"] == 0.5
        assert configs_by_id["scorer-1"]["filter_string"] == "status = 'OK'"
        assert configs_by_id["scorer-2"]["sample_rate"] == 0.8
        assert configs_by_id["scorer-2"].get("filter_string") is None

    mock_tracking_store.get_online_scoring_configs.assert_called_once_with(["scorer-1", "scorer-2"])


def test_get_online_scoring_configs_missing_param(mock_tracking_store):
    with app.test_client() as c:
        resp = c.get(
            "/ajax-api/3.0/mlflow/scorers/online-configs",
        )
        assert resp.status_code == 400
        data = resp.get_json()
        assert "scorer_ids" in data["message"]


def test_calculate_trace_filter_correlation(mock_get_request_message, mock_tracking_store):
    experiment_ids = ["123", "456"]
    filter_string1 = "span.type = 'LLM'"
    filter_string2 = "feedback.quality > 0.8"
    base_filter = "request_time > 1000"

    mock_request = CalculateTraceFilterCorrelation(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
        base_filter=base_filter,
    )
    mock_get_request_message.return_value = mock_request

    mock_result = TraceFilterCorrelationResult(
        npmi=0.456,
        npmi_smoothed=0.445,
        filter1_count=100,
        filter2_count=80,
        joint_count=50,
        total_count=200,
    )
    mock_tracking_store.calculate_trace_filter_correlation.return_value = mock_result

    resp = _calculate_trace_filter_correlation()

    mock_tracking_store.calculate_trace_filter_correlation.assert_called_once_with(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
        base_filter=base_filter,
    )

    response_data = json.loads(resp.get_data())
    assert response_data["npmi"] == 0.456
    assert response_data["npmi_smoothed"] == 0.445
    assert response_data["filter1_count"] == 100
    assert response_data["filter2_count"] == 80
    assert response_data["joint_count"] == 50
    assert response_data["total_count"] == 200


def test_calculate_trace_filter_correlation_without_base_filter(
    mock_get_request_message, mock_tracking_store
):
    experiment_ids = ["123"]
    filter_string1 = "span.type = 'LLM'"
    filter_string2 = "feedback.quality > 0.8"

    mock_request = CalculateTraceFilterCorrelation(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
    )
    mock_get_request_message.return_value = mock_request

    mock_result = TraceFilterCorrelationResult(
        npmi=0.789,
        npmi_smoothed=0.775,
        filter1_count=50,
        filter2_count=40,
        joint_count=30,
        total_count=100,
    )
    mock_tracking_store.calculate_trace_filter_correlation.return_value = mock_result

    resp = _calculate_trace_filter_correlation()

    mock_tracking_store.calculate_trace_filter_correlation.assert_called_once_with(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
        base_filter=None,
    )

    response_data = json.loads(resp.get_data())
    assert response_data["npmi"] == 0.789
    assert response_data["npmi_smoothed"] == 0.775
    assert response_data["filter1_count"] == 50
    assert response_data["filter2_count"] == 40
    assert response_data["joint_count"] == 30
    assert response_data["total_count"] == 100


def test_calculate_trace_filter_correlation_with_nan_npmi(
    mock_get_request_message, mock_tracking_store
):
    experiment_ids = ["123"]
    filter_string1 = "span.type = 'LLM'"
    filter_string2 = "feedback.quality > 0.8"

    mock_request = CalculateTraceFilterCorrelation(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
    )
    mock_get_request_message.return_value = mock_request

    mock_result = TraceFilterCorrelationResult(
        npmi=float("nan"),
        npmi_smoothed=None,
        filter1_count=0,
        filter2_count=0,
        joint_count=0,
        total_count=100,
    )
    mock_tracking_store.calculate_trace_filter_correlation.return_value = mock_result

    resp = _calculate_trace_filter_correlation()

    mock_tracking_store.calculate_trace_filter_correlation.assert_called_once_with(
        experiment_ids=experiment_ids,
        filter_string1=filter_string1,
        filter_string2=filter_string2,
        base_filter=None,
    )

    response_data = json.loads(resp.get_data())
    assert "npmi" not in response_data
    assert "npmi_smoothed" not in response_data
    assert response_data["filter1_count"] == 0
    assert response_data["filter2_count"] == 0
    assert response_data["joint_count"] == 0
    assert response_data["total_count"] == 100


def test_databricks_tracking_store_registration():
    registry = TrackingStoreRegistryWrapper()

    # Test that the correct store type is returned for databricks scheme
    store = registry.get_store("databricks", artifact_uri=None)
    assert isinstance(store, DatabricksTracingRestStore)

    # Verify that the store was created with the right get_host_creds function
    # The RestStore should have a get_host_creds attribute that is a partial function
    assert hasattr(store, "get_host_creds")
    assert store.get_host_creds.func.__name__ == "get_databricks_host_creds"
    assert store.get_host_creds.args == ("databricks",)


def test_databricks_model_registry_store_registration():
    registry = ModelRegistryStoreRegistryWrapper()

    # Test that the correct store type is returned for databricks
    store = registry.get_store("databricks")
    assert isinstance(store, ModelRegistryRestStore)

    # Verify that the store was created with the right get_host_creds function
    assert hasattr(store, "get_host_creds")
    assert store.get_host_creds.func.__name__ == "get_databricks_host_creds"
    assert store.get_host_creds.args == ("databricks",)

    # Test that the correct store type is returned for databricks-uc
    uc_store = registry.get_store("databricks-uc")
    assert isinstance(uc_store, UcModelRegistryStore)

    # Verify that the UC store was created with the right get_host_creds function
    # Note: UcModelRegistryStore uses get_databricks_host_creds internally,
    # not get_databricks_uc_host_creds
    assert hasattr(uc_store, "get_host_creds")
    assert uc_store.get_host_creds.func.__name__ == "get_databricks_host_creds"
    assert uc_store.get_host_creds.args == ("databricks-uc",)

    # Also verify it has tracking_uri set
    assert hasattr(uc_store, "tracking_uri")
    # The tracking_uri will be set based on environment/test config
    # In test environment, it may be set to a test sqlite database
    assert uc_store.tracking_uri is not None


def test_search_experiments_empty_page_token(mock_get_request_message, mock_tracking_store):
    # Create proto without setting page_token - it defaults to empty string
    search_experiments_proto = SearchExperiments()
    search_experiments_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_experiments_proto.page_token == ""

    mock_get_request_message.return_value = search_experiments_proto
    mock_tracking_store.search_experiments.return_value = PagedList([], None)

    _search_experiments()

    # Verify that search_experiments was called with page_token=None (not empty string)
    mock_tracking_store.search_experiments.assert_called_once()
    call_kwargs = mock_tracking_store.search_experiments.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_search_registered_models_empty_page_token(
    mock_get_request_message, mock_model_registry_store
):
    # Create proto without setting page_token - it defaults to empty string
    search_registered_models_proto = SearchRegisteredModels()
    search_registered_models_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_registered_models_proto.page_token == ""

    mock_get_request_message.return_value = search_registered_models_proto
    mock_model_registry_store.search_registered_models.return_value = PagedList([], None)

    _search_registered_models()

    # Verify that search_registered_models was called with page_token=None (not empty string)
    mock_model_registry_store.search_registered_models.assert_called_once()
    call_kwargs = mock_model_registry_store.search_registered_models.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_search_model_versions_empty_page_token(
    mock_get_request_message, mock_model_registry_store
):
    # Create proto without setting page_token - it defaults to empty string
    search_model_versions_proto = SearchModelVersions()
    search_model_versions_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_model_versions_proto.page_token == ""

    mock_get_request_message.return_value = search_model_versions_proto
    mock_model_registry_store.search_model_versions.return_value = PagedList([], None)

    _search_model_versions()

    # Verify that search_model_versions was called with page_token=None (not empty string)
    mock_model_registry_store.search_model_versions.assert_called_once()
    call_kwargs = mock_model_registry_store.search_model_versions.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_search_traces_v3_empty_page_token(mock_get_request_message, mock_tracking_store):
    # Create proto without setting page_token - it defaults to empty string
    # SearchTracesV3 requires locations field
    search_traces_proto = SearchTracesV3()
    location = TraceLocation()
    location.mlflow_experiment.experiment_id = "1"
    search_traces_proto.locations.append(location)
    search_traces_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_traces_proto.page_token == ""

    mock_get_request_message.return_value = search_traces_proto
    mock_tracking_store.search_traces.return_value = ([], None)

    _search_traces_v3()

    # Verify that search_traces was called with page_token=None (not empty string)
    mock_tracking_store.search_traces.assert_called_once()
    call_kwargs = mock_tracking_store.search_traces.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_deprecated_search_traces_v2_empty_page_token(
    mock_get_request_message, mock_tracking_store
):
    # Create proto without setting page_token - it defaults to empty string
    search_traces_proto = SearchTraces()
    search_traces_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_traces_proto.page_token == ""

    mock_get_request_message.return_value = search_traces_proto
    mock_tracking_store.search_traces.return_value = ([], None)

    _deprecated_search_traces_v2()

    # Verify that search_traces was called with page_token=None (not empty string)
    mock_tracking_store.search_traces.assert_called_once()
    call_kwargs = mock_tracking_store.search_traces.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_search_logged_models_empty_page_token(mock_get_request_message, mock_tracking_store):
    # Create proto without setting page_token - it defaults to empty string
    search_logged_models_proto = SearchLoggedModels()
    search_logged_models_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert search_logged_models_proto.page_token == ""

    mock_get_request_message.return_value = search_logged_models_proto
    mock_tracking_store.search_logged_models.return_value = PagedList([], None)

    _search_logged_models()

    # Verify that search_logged_models was called with page_token=None (not empty string)
    mock_tracking_store.search_logged_models.assert_called_once()
    call_kwargs = mock_tracking_store.search_logged_models.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


@pytest.mark.parametrize(
    "max_results_field",
    [
        {"max_results": SEARCH_MAX_RESULTS_THRESHOLD + 1},
        {"max_results": -2},
        {"maxResults": SEARCH_MAX_RESULTS_THRESHOLD + 1},
    ],
)
def test_search_logged_models_rejects_invalid_max_results(mock_tracking_store, max_results_field):
    with app.test_request_context(
        method="POST", json={"experiment_ids": ["1"], **max_results_field}
    ):
        resp = _search_logged_models()

    assert resp.status_code == 400
    assert json.loads(resp.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"
    mock_tracking_store.search_logged_models.assert_not_called()


def test_search_logged_models_accepts_max_results_at_threshold(mock_tracking_store):
    mock_tracking_store.search_logged_models.return_value = PagedList([], None)
    with app.test_request_context(
        method="POST",
        json={"experiment_ids": ["1"], "max_results": SEARCH_MAX_RESULTS_THRESHOLD},
    ):
        resp = _search_logged_models()

    assert resp.status_code == 200
    mock_tracking_store.search_logged_models.assert_called_once()
    call_kwargs = mock_tracking_store.search_logged_models.call_args.kwargs
    assert call_kwargs["max_results"] == SEARCH_MAX_RESULTS_THRESHOLD


def test_list_webhooks_empty_page_token(mock_get_request_message, mock_model_registry_store):
    # Create proto without setting page_token - it defaults to empty string
    list_webhooks_proto = ListWebhooks()
    list_webhooks_proto.max_results = 10

    # Verify that proto's default page_token is empty string
    assert list_webhooks_proto.page_token == ""

    mock_get_request_message.return_value = list_webhooks_proto
    mock_model_registry_store.list_webhooks.return_value = PagedList([], None)

    _list_webhooks()

    # Verify that list_webhooks was called with page_token=None (not empty string)
    mock_model_registry_store.list_webhooks.assert_called_once()
    call_kwargs = mock_model_registry_store.list_webhooks.call_args.kwargs
    assert call_kwargs.get("page_token") is None
    assert call_kwargs.get("max_results") == 10


def test_batch_get_traces_handler(mock_get_request_message, mock_tracking_store):
    trace_id_1 = "test-trace-123"
    trace_id_2 = "test-trace-456"

    get_traces_proto = BatchGetTraces(trace_ids=[trace_id_1, trace_id_2])

    mock_get_request_message.return_value = get_traces_proto

    otel_span = OTelReadableSpan(
        name="test",
        context=build_otel_context(123, 234),
        parent=None,
        start_time=100,
        end_time=200,
        attributes={
            "mlflow.spanInputs": json.dumps("inputs"),
            "mlflow.spanOutputs": json.dumps("outputs"),
            "mlflow.spanType": json.dumps("span_type"),
        },
    )
    mock_span = Span(otel_span)

    # Create mock traces to return
    mock_trace_1 = Trace(
        info=TraceInfo(
            trace_id=trace_id_1,
            trace_location=EntityTraceLocation.from_experiment_id("1"),
            request_time=1234567890,
            execution_duration=5000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    mock_trace_2 = Trace(
        info=TraceInfo(
            trace_id=trace_id_2,
            trace_location=EntityTraceLocation.from_experiment_id("1"),
            request_time=1234567890,
            execution_duration=3000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    mock_tracking_store.batch_get_traces.return_value = [mock_trace_1, mock_trace_2]

    # Call the handler
    response = _batch_get_traces()

    # Verify the store was called with the correct trace IDs
    mock_tracking_store.batch_get_traces.assert_called_once_with([trace_id_1, trace_id_2], None)

    # Verify response was created
    assert response is not None
    assert response.status_code == 200
    traces = json.loads(response.get_data())["traces"]
    assert len(traces) == 2
    assert len(traces[0]["spans"]) == 1
    assert len(traces[1]["spans"]) == 1
    assert isinstance(traces[0]["spans"][0]["start_time_unix_nano"], int)


def test_batch_get_traces_handler_empty_list(mock_get_request_message, mock_tracking_store):
    get_traces_proto = BatchGetTraces()

    mock_get_request_message.return_value = get_traces_proto
    mock_tracking_store.batch_get_traces.return_value = []

    response = _batch_get_traces()

    mock_tracking_store.batch_get_traces.assert_called_once_with([], None)

    # Verify response was created
    assert response is not None
    assert response.status_code == 200


def test_batch_get_traces_handler_omits_scope_keyword_for_legacy_store(mock_get_request_message):
    mock_get_request_message.return_value = BatchGetTraces(trace_ids=["t1"])

    class LegacyStore:
        def batch_get_traces(self, trace_ids, location=None):
            assert trace_ids == ["t1"]
            assert location is None
            return []

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=LegacyStore()):
        response = _batch_get_traces()

    assert response.status_code == 200


def test_batch_get_traces_handler_with_experiment_ids(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = BatchGetTraces(
        trace_ids=["t1", "t2"], experiment_ids=["exp-1", "exp-2"]
    )
    mock_tracking_store.batch_get_traces.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        response = _batch_get_traces()

    mock_tracking_store.batch_get_traces.assert_called_once_with(
        ["t1", "t2"], None, experiment_ids=["exp-1", "exp-2"]
    )
    assert response.status_code == 200


def test_batch_get_traces_handler_with_empty_experiment_ids(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = BatchGetTraces(trace_ids=["t1"], experiment_ids=[])
    mock_tracking_store.batch_get_traces.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        response = _batch_get_traces()

    mock_tracking_store.batch_get_traces.assert_called_once_with(["t1"], None, experiment_ids=[])
    assert response.status_code == 200


def test_batch_get_traces_with_experiment_ids_against_databricks_backend_not_supported(
    mock_get_request_message,
):
    mock_get_request_message.return_value = BatchGetTraces(trace_ids=["t1"], experiment_ids=["123"])
    creds = MlflowHostCreds("https://hello")
    databricks_store = DatabricksTracingRestStore(lambda: creds)

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=databricks_store),
        mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True),
    ):
        resp = _batch_get_traces()

    assert resp.status_code == 400
    body = json.loads(resp.get_data())
    assert body["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "experiment_ids" in body["message"]


def test_batch_get_trace_infos_handler(mock_get_request_message, mock_tracking_store):
    trace_id_1 = "test-trace-123"
    trace_id_2 = "test-trace-456"

    mock_get_request_message.return_value = BatchGetTraceInfos(trace_ids=[trace_id_1, trace_id_2])

    mock_trace_info_1 = TraceInfo(
        trace_id=trace_id_1,
        trace_location=EntityTraceLocation.from_experiment_id("1"),
        request_time=1234567890,
        execution_duration=5000,
        state=TraceState.OK,
    )
    mock_trace_info_2 = TraceInfo(
        trace_id=trace_id_2,
        trace_location=EntityTraceLocation.from_experiment_id("1"),
        request_time=1234567890,
        execution_duration=3000,
        state=TraceState.OK,
    )

    mock_tracking_store.batch_get_trace_infos.return_value = [
        mock_trace_info_1,
        mock_trace_info_2,
    ]

    response = _batch_get_trace_infos()

    mock_tracking_store.batch_get_trace_infos.assert_called_once_with([trace_id_1, trace_id_2])

    assert response is not None
    assert response.status_code == 200
    trace_infos = json.loads(response.get_data())["trace_infos"]
    assert len(trace_infos) == 2
    assert trace_infos[0]["trace_id"] == trace_id_1
    assert trace_infos[1]["trace_id"] == trace_id_2


def test_batch_get_trace_infos_handler_omits_scope_keyword_for_legacy_store(
    mock_get_request_message,
):
    mock_get_request_message.return_value = BatchGetTraceInfos(trace_ids=["t1"])

    class LegacyStore:
        def batch_get_trace_infos(self, trace_ids, location=None):
            assert trace_ids == ["t1"]
            assert location is None
            return []

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=LegacyStore()):
        response = _batch_get_trace_infos()

    assert response.status_code == 200


def test_batch_get_trace_infos_handler_with_experiment_ids(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = BatchGetTraceInfos(
        trace_ids=["t1", "t2"], experiment_ids=["exp-1", "exp-2"]
    )
    mock_tracking_store.batch_get_trace_infos.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        response = _batch_get_trace_infos()

    mock_tracking_store.batch_get_trace_infos.assert_called_once_with(
        ["t1", "t2"], experiment_ids=["exp-1", "exp-2"]
    )
    assert response.status_code == 200


def test_batch_get_trace_infos_handler_with_empty_experiment_ids(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = BatchGetTraceInfos(trace_ids=["t1"], experiment_ids=[])
    mock_tracking_store.batch_get_trace_infos.return_value = []

    with mock.patch("mlflow.server.handlers._raw_request_has_field", return_value=True):
        response = _batch_get_trace_infos()

    mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["t1"], experiment_ids=[])
    assert response.status_code == 200


def test_batch_get_trace_infos_handler_with_camel_case_empty_experiment_ids(mock_tracking_store):
    mock_tracking_store.batch_get_trace_infos.return_value = []

    with app.test_request_context(
        method="POST",
        content_type="application/json",
        data=json.dumps({"trace_ids": ["t1"], "experimentIds": []}),
    ):
        response = _batch_get_trace_infos()

    mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["t1"], experiment_ids=[])
    assert response.status_code == 200


def test_batch_get_trace_infos_against_databricks_backend_not_implemented(
    mock_get_request_message,
):
    mock_get_request_message.return_value = BatchGetTraceInfos(trace_ids=["t1"])
    creds = MlflowHostCreds("https://hello")
    databricks_store = DatabricksTracingRestStore(lambda: creds)

    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=databricks_store):
        resp = _batch_get_trace_infos()

    assert resp.status_code == 501
    body = json.loads(resp.get_data())
    assert body["error_code"] == ErrorCode.Name(NOT_IMPLEMENTED)


def test_raw_request_has_field_get_query_string():
    experiment_ids_field = BatchGetTraceInfos.DESCRIPTOR.fields_by_name["experiment_ids"]

    with app.test_request_context(method="GET", query_string={"experiment_ids": "1"}):
        assert _raw_request_has_field(experiment_ids_field) is True

    with app.test_request_context(method="GET"):
        assert _raw_request_has_field(experiment_ids_field) is False


@pytest.mark.parametrize("experiment_ids", [None, "1"])
def test_get_request_message_ignores_get_experiment_alias(experiment_ids):
    query = {"trace_ids": "tr-1", "experimentIds": "2"}
    if experiment_ids is not None:
        query["experiment_ids"] = experiment_ids
    with app.test_request_context(method="GET", query_string=query):
        message = _get_request_message(BatchGetTraces())
        assert list(message.experiment_ids) == ([] if experiment_ids is None else [experiment_ids])
        assert _raw_request_has_field(message.DESCRIPTOR.fields_by_name["experiment_ids"]) is (
            experiment_ids is not None
        )


def test_raw_request_has_field_post_json_body():
    experiment_ids_field = BatchGetTraceInfos.DESCRIPTOR.fields_by_name["experiment_ids"]

    with app.test_request_context(
        method="POST",
        content_type="application/json",
        data=json.dumps({"experiment_ids": ["1", "2"]}),
    ):
        assert _raw_request_has_field(experiment_ids_field) is True

    # An explicit empty list is still a present field.
    with app.test_request_context(
        method="POST", content_type="application/json", data=json.dumps({"experiment_ids": []})
    ):
        assert _raw_request_has_field(experiment_ids_field) is True

    with app.test_request_context(
        method="POST", content_type="application/json", data=json.dumps({"experimentIds": []})
    ):
        assert _raw_request_has_field(experiment_ids_field) is True

    with app.test_request_context(
        method="POST", content_type="application/json", data=json.dumps({"trace_ids": ["1"]})
    ):
        assert _raw_request_has_field(experiment_ids_field) is False


def test_raw_request_has_field_outside_request_context():
    experiment_ids_field = BatchGetTraceInfos.DESCRIPTOR.fields_by_name["experiment_ids"]
    assert _raw_request_has_field(experiment_ids_field) is False


def test_batch_get_traces_handler_experiment_ids_field_detection_not_mocked(
    mock_get_request_message, mock_tracking_store
):
    # Unlike the other batch_get_traces experiment_ids tests, this one leaves
    # `_raw_request_has_field` unmocked to verify the omitted-vs-empty-list
    # distinction holds through the real Flask request, not just when stubbed.
    mock_tracking_store.batch_get_traces.return_value = []

    mock_get_request_message.return_value = BatchGetTraces(trace_ids=["t1"], experiment_ids=[])
    with app.test_request_context(
        method="POST",
        content_type="application/json",
        data=json.dumps({"trace_ids": ["t1"], "experiment_ids": []}),
    ):
        response = _batch_get_traces()
    mock_tracking_store.batch_get_traces.assert_called_once_with(["t1"], None, experiment_ids=[])
    assert response.status_code == 200

    mock_tracking_store.batch_get_traces.reset_mock()
    mock_get_request_message.return_value = BatchGetTraces(trace_ids=["t1"])
    with app.test_request_context(
        method="POST", content_type="application/json", data=json.dumps({"trace_ids": ["t1"]})
    ):
        response = _batch_get_traces()
    mock_tracking_store.batch_get_traces.assert_called_once_with(["t1"], None)
    assert response.status_code == 200


def test_get_trace_handler(mock_get_request_message, mock_tracking_store):
    trace_id = "test-trace-123"

    get_trace_proto = GetTrace(trace_id=trace_id, allow_partial=True)
    mock_get_request_message.return_value = get_trace_proto

    otel_span = OTelReadableSpan(
        name="test",
        context=build_otel_context(123, 234),
        parent=None,
        start_time=100,
        end_time=200,
        attributes={
            "mlflow.spanInputs": json.dumps("inputs"),
            "mlflow.spanOutputs": json.dumps("outputs"),
            "mlflow.spanType": json.dumps("span_type"),
        },
    )
    mock_span = Span(otel_span)

    mock_trace = Trace(
        info=TraceInfo(
            trace_id=trace_id,
            trace_location=EntityTraceLocation.from_experiment_id("1"),
            request_time=1234567890,
            execution_duration=5000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    mock_tracking_store.get_trace.return_value = mock_trace

    response = _get_trace()

    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)

    assert response is not None
    assert response.status_code == 200
    response_data = json.loads(response.get_data())
    assert "trace" in response_data
    trace = response_data["trace"]
    assert trace["trace_info"]["trace_id"] == trace_id
    assert len(trace["spans"]) == 1


def test_get_trace_handler_with_allow_partial_false(mock_get_request_message, mock_tracking_store):
    trace_id = "test-trace-456"

    get_trace_proto = GetTrace(trace_id=trace_id, allow_partial=False)
    mock_get_request_message.return_value = get_trace_proto

    otel_span = OTelReadableSpan(
        name="test",
        context=build_otel_context(123, 234),
        parent=None,
        start_time=100,
        end_time=200,
        attributes={},
    )
    mock_span = Span(otel_span)

    mock_trace = Trace(
        info=TraceInfo(
            trace_id=trace_id,
            trace_location=EntityTraceLocation.from_experiment_id("1"),
            request_time=1234567890,
            execution_duration=5000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    mock_tracking_store.get_trace.return_value = mock_trace

    response = _get_trace()

    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=False)

    assert response is not None
    assert response.status_code == 200
    response_data = json.loads(response.get_data())
    assert "trace" in response_data


def test_get_trace_handler_not_found(mock_get_request_message, mock_tracking_store):
    trace_id = "non-existent-trace"

    get_trace_proto = GetTrace(trace_id=trace_id)
    mock_get_request_message.return_value = get_trace_proto

    mock_tracking_store.get_trace.side_effect = MlflowException(
        f"Trace with ID {trace_id} is not found.",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )

    response = _get_trace()

    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=False)

    assert response is not None
    assert response.status_code == 404
    response_data = json.loads(response.get_data())
    assert "error_code" in response_data
    assert response_data["error_code"] == "RESOURCE_DOES_NOT_EXIST"


def test_get_trace_artifact_handler(mock_tracking_store):
    trace_id = "test-trace-artifact-123"

    otel_span = OTelReadableSpan(
        name="test_span",
        context=build_otel_context(123, 234),
        parent=None,
        start_time=100,
        end_time=200,
        attributes={
            "mlflow.spanInputs": json.dumps({"input": "test_input"}),
            "mlflow.spanOutputs": json.dumps({"output": "test_output"}),
        },
    )
    mock_span = Span(otel_span)

    mock_trace = Trace(
        info=TraceInfo(
            trace_id=trace_id,
            trace_location=EntityTraceLocation.from_experiment_id("1"),
            request_time=1234567890,
            execution_duration=5000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    mock_tracking_store.get_trace.return_value = mock_trace
    mock_tracking_store.batch_get_traces.return_value = [mock_trace]

    with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
        response = get_trace_artifact_handler()

    # Verify the store was called correctly
    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)

    # Verify response headers and status
    assert response is not None
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == "attachment; filename=traces.json"


def test_get_trace_artifact_handler_missing_request_id(mock_tracking_store):
    with app.test_request_context(method="GET"):
        response = get_trace_artifact_handler()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert "error_code" in response_data
    assert response_data["error_code"] == "BAD_REQUEST"
    assert 'must include the "request_id" query parameter' in response_data["message"]


def test_get_trace_artifact_handler_trace_not_found(mock_tracking_store):
    trace_id = "non-existent-trace"
    mock_tracking_store.get_trace.side_effect = MlflowException(
        f"Trace with ID {trace_id} is not found.",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )

    with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
        response = get_trace_artifact_handler()

    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)

    assert response.status_code == 404
    response_data = json.loads(response.get_data())
    assert "error_code" in response_data
    assert response_data["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert f"Trace with ID {trace_id} is not found" in response_data["message"]


def test_get_trace_artifact_handler_fallback_to_batch_get_traces(mock_tracking_store):
    trace_id = "test-trace-batch-123"

    otel_span = OTelReadableSpan(
        name="test_span_batch",
        context=build_otel_context(456, 789),
        parent=None,
        start_time=100,
        end_time=200,
        attributes={
            "mlflow.spanInputs": json.dumps({"input": "batch_input"}),
            "mlflow.spanOutputs": json.dumps({"output": "batch_output"}),
        },
    )
    mock_span = Span(otel_span)

    mock_trace = Trace(
        info=TraceInfo(
            trace_id=trace_id,
            trace_location=EntityTraceLocation.from_experiment_id("2"),
            request_time=1234567890,
            execution_duration=3000,
            state=TraceState.OK,
        ),
        data=TraceData(spans=[mock_span]),
    )

    # Simulate get_trace not being implemented
    mock_tracking_store.get_trace.side_effect = MlflowNotImplementedException(
        "get_trace is not implemented"
    )
    mock_tracking_store.batch_get_traces.return_value = [mock_trace]

    with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
        response = get_trace_artifact_handler()

    # Verify both methods were called
    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)
    mock_tracking_store.batch_get_traces.assert_called_once_with([trace_id], None)

    # Verify successful response
    assert response is not None
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == "attachment; filename=traces.json"


def test_get_trace_artifact_handler_batch_get_traces_not_found(mock_tracking_store):
    trace_id = "non-existent-batch-trace"

    # Simulate get_trace not being implemented
    mock_tracking_store.get_trace.side_effect = MlflowNotImplementedException(
        "get_trace is not implemented"
    )
    # batch_get_traces returns empty list (trace not found)
    mock_tracking_store.batch_get_traces.return_value = []

    with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
        response = get_trace_artifact_handler()

    # Verify both methods were called
    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)
    mock_tracking_store.batch_get_traces.assert_called_once_with([trace_id], None)

    # Verify 404 response
    assert response.status_code == 404
    response_data = json.loads(response.get_data())
    assert "error_code" in response_data
    assert response_data["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert f"Trace with id={trace_id} not found" in response_data["message"]


def test_get_trace_artifact_handler_fallback_to_artifact_repo(mock_tracking_store):
    trace_id = "test-trace-artifact-repo-123"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id("3"),
        request_time=1234567890,
        execution_duration=4000,
        state=TraceState.OK,
    )

    trace_data = {
        "spans": [
            {
                "name": "artifact_span",
                "context": {"trace_id": trace_id, "span_id": "123"},
                "parent_id": None,
                "start_time": 100,
                "end_time": 200,
                "status_code": "OK",
                "status_message": "",
                "attributes": {},
                "events": [],
            }
        ]
    }

    # Simulate batch_get_traces not being implemented
    mock_tracking_store.get_trace.side_effect = MlflowNotImplementedException(
        "get_trace is not implemented"
    )
    mock_tracking_store.batch_get_traces.side_effect = MlflowNotImplementedException(
        "batch_get_traces is not implemented"
    )
    mock_tracking_store.get_trace_info.return_value = trace_info

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.get_local_path.return_value = None

    def fake_download_to_file(dst_path):
        dst_path.write_text(json.dumps(trace_data))
        return dst_path

    mock_artifact_repo.download_trace_data_to_file.side_effect = fake_download_to_file

    with mock.patch(
        "mlflow.server.handlers._get_trace_artifact_repo", return_value=mock_artifact_repo
    ):
        with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
            response = get_trace_artifact_handler()

    # Verify the fallback path was taken
    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)
    mock_tracking_store.batch_get_traces.assert_called_once_with([trace_id], None)
    mock_tracking_store.get_trace_info.assert_called_once_with(trace_id)
    args, _ = mock_artifact_repo.download_trace_data_to_file.call_args
    assert args[0].name == "traces.json"

    # Verify successful response
    assert response is not None
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == "attachment; filename=traces.json"


def test_get_trace_artifact_handler_fallback_to_artifact_repo_local_path(
    mock_tracking_store, tmp_path
):
    trace_id = "test-trace-artifact-repo-local"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id("3"),
        request_time=1234567890,
        execution_duration=4000,
        state=TraceState.OK,
    )

    trace_data = {"spans": [{"name": "local_span"}]}

    mock_tracking_store.get_trace.side_effect = MlflowNotImplementedException(
        "get_trace is not implemented"
    )
    mock_tracking_store.batch_get_traces.side_effect = MlflowNotImplementedException(
        "batch_get_traces is not implemented"
    )
    mock_tracking_store.get_trace_info.return_value = trace_info

    trace_file = tmp_path / "traces.json"
    trace_file.write_text(json.dumps(trace_data))

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.get_local_path.return_value = str(trace_file)

    with mock.patch(
        "mlflow.server.handlers._get_trace_artifact_repo", return_value=mock_artifact_repo
    ):
        with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
            response = get_trace_artifact_handler()

    mock_artifact_repo.get_local_path.assert_called_once_with("traces.json")
    mock_artifact_repo.download_trace_data_to_file.assert_not_called()

    assert response is not None
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == "attachment; filename=traces.json"


def test_get_trace_artifact_handler_with_attachment_path(mock_tracking_store, tmp_path):
    trace_id = "tr-test-attachment-123"
    attachment_id = "a1b2c3d4-e5f6-4890-abcd-ef1234567890"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id("3"),
        request_time=1234567890,
        execution_duration=4000,
        state=TraceState.OK,
    )

    mock_tracking_store.get_trace_info.return_value = trace_info

    mock_artifact_repo = mock.MagicMock()
    # get_local_path returns None to exercise the *_to_file fallback
    mock_artifact_repo.get_local_path.return_value = None

    def fake_download_to_file(path, dst_path):
        dst_path.write_bytes(b"\x89PNG fake image")
        return dst_path

    mock_artifact_repo.download_trace_attachment_to_file.side_effect = fake_download_to_file

    with mock.patch(
        "mlflow.server.handlers._get_trace_artifact_repo", return_value=mock_artifact_repo
    ):
        query = {"request_id": trace_id, "path": attachment_id}
        with app.test_request_context(method="GET", query_string=query):
            response = get_trace_artifact_handler()

    mock_tracking_store.get_trace_info.assert_called_once_with(trace_id)
    mock_artifact_repo.download_trace_attachment_to_file.assert_called_once_with(
        attachment_id, mock.ANY
    )
    assert response.status_code == 200
    assert response.headers["Content-Type"] == "application/octet-stream"
    assert response.headers["Content-Disposition"] == f"attachment; filename={attachment_id}"
    assert response.headers["X-Content-Type-Options"] == "nosniff"


def test_get_trace_artifact_handler_with_attachment_local_path(mock_tracking_store, tmp_path):
    trace_id = "tr-test-attachment-local"
    attachment_id = "a1b2c3d4-e5f6-4890-abcd-ef1234567890"

    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id("3"),
        request_time=1234567890,
        execution_duration=4000,
        state=TraceState.OK,
    )

    mock_tracking_store.get_trace_info.return_value = trace_info

    # Write a real file for the local fast path
    att_file = tmp_path / "attachments" / attachment_id
    att_file.parent.mkdir(parents=True)
    att_file.write_bytes(b"\x89PNG local image")

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.get_local_path.return_value = str(att_file)

    with mock.patch(
        "mlflow.server.handlers._get_trace_artifact_repo", return_value=mock_artifact_repo
    ):
        query = {"request_id": trace_id, "path": attachment_id}
        with app.test_request_context(method="GET", query_string=query):
            response = get_trace_artifact_handler()

    mock_artifact_repo.get_local_path.assert_called_once_with(f"attachments/{attachment_id}")
    mock_artifact_repo.download_trace_attachment_to_file.assert_not_called()
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == f"attachment; filename={attachment_id}"


def test_get_trace_artifact_handler_falls_back_to_archive_repo(mock_tracking_store):
    trace_id = "tr-test-archive-fallback"
    trace_info = TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id("3"),
        request_time=1234567890,
        execution_duration=4000,
        state=TraceState.OK,
        tags={
            MLFLOW_ARTIFACT_LOCATION: "dbfs:/trace-artifacts",
            TraceTagKey.SPANS_LOCATION: SpansLocation.ARCHIVE_REPO.value,
            TraceTagKey.ARCHIVE_LOCATION: "dbfs:/trace-archive",
        },
    )

    mock_tracking_store.get_trace.side_effect = MlflowTracingException("archive-backed trace")
    mock_tracking_store.get_trace_info.return_value = trace_info
    mock_archive_repo = mock.MagicMock()
    mock_archive_repo.download_archived_trace_data.return_value = TraceData(spans=[])

    with mock.patch(
        "mlflow.server.handlers._get_trace_archive_repo", return_value=mock_archive_repo
    ):
        with app.test_request_context(method="GET", query_string={"request_id": trace_id}):
            response = get_trace_artifact_handler()

    mock_tracking_store.get_trace.assert_called_once_with(trace_id, allow_partial=True)
    mock_tracking_store.get_trace_info.assert_called_once_with(trace_id)
    mock_archive_repo.download_archived_trace_data.assert_called_once()
    assert response.status_code == 200
    assert response.headers["Content-Disposition"] == "attachment; filename=traces.json"


def test_get_trace_artifact_handler_attachment_missing_request_id():
    query = {"path": "a1b2c3d4-e5f6-4890-abcd-ef1234567890"}
    with app.test_request_context(method="GET", query_string=query):
        response = get_trace_artifact_handler()
    assert response.status_code == 400


def test_get_trace_artifact_handler_attachment_trace_not_found(mock_tracking_store):
    mock_tracking_store.get_trace_info.return_value = None

    query = {"request_id": "tr-nonexistent", "path": "a1b2c3d4-e5f6-4890-abcd-ef1234567890"}
    with app.test_request_context(method="GET", query_string=query):
        response = get_trace_artifact_handler()
    assert response.status_code == 404


def test_delete_trace_tag_v2_handler(mock_get_request_message, mock_tracking_store):
    """Test v2 delete_trace_tag handler with request_id parameter.

    Verifies that when the Flask route uses request_id path parameter,
    the _delete_trace_tag handler is called and invokes store.delete_trace_tag().
    """

    request_id = "tr-123v2"
    tag_key = "tk"

    # Create the request message
    request_msg = DeleteTraceTag(key=tag_key)
    mock_get_request_message.return_value = request_msg

    # Call the v2 handler with request_id parameter
    response = _delete_trace_tag(request_id=request_id)

    # Verify the store method was called with correct parameters
    mock_tracking_store.delete_trace_tag.assert_called_once_with(request_id, tag_key)

    assert response is not None
    assert response.status_code == 200


def test_delete_trace_tag_v3_handler(mock_get_request_message, mock_tracking_store):
    """Test v3 delete_trace_tag handler with trace_id parameter.

    Verifies that when the Flask route uses trace_id path parameter,
    the _delete_trace_tag_v3 handler is called and invokes store.delete_trace_tag().
    This is similar to v2 but uses the v3 proto message and route parameter naming.
    """

    trace_id = "tr-v3-456"
    tag_key = "tk"

    # Create the request message with V3
    request_msg = DeleteTraceTagV3(key=tag_key)
    mock_get_request_message.return_value = request_msg

    # Call the v3 handler with trace_id parameter
    response = _delete_trace_tag_v3(trace_id=trace_id)

    # Verify the store method was called with correct parameters
    # Both v2 and v3 call the same store method
    mock_tracking_store.delete_trace_tag.assert_called_once_with(trace_id, tag_key)

    assert response is not None
    assert response.status_code == 200


@pytest.mark.parametrize(
    "tag_key",
    [
        MLFLOW_ARTIFACT_LOCATION,
        TraceTagKey.SPANS_LOCATION,
        TraceTagKey.ARCHIVE_LOCATION,
    ],
)
def test_delete_trace_tag_v2_handler_rejects_immutable_tags(
    mock_get_request_message, mock_tracking_store, tag_key
):
    request_msg = DeleteTraceTag(key=tag_key)
    mock_get_request_message.return_value = request_msg

    response = _delete_trace_tag(request_id="tr-123v2")

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert response_data["message"] == (
        f"Tag '{tag_key}' is immutable and cannot be deleted on a trace."
    )
    mock_tracking_store.delete_trace_tag.assert_not_called()


@pytest.mark.parametrize(
    "tag_key",
    [
        MLFLOW_ARTIFACT_LOCATION,
        TraceTagKey.SPANS_LOCATION,
        TraceTagKey.ARCHIVE_LOCATION,
    ],
)
def test_delete_trace_tag_v3_handler_rejects_immutable_tags(
    mock_get_request_message, mock_tracking_store, tag_key
):
    request_msg = DeleteTraceTagV3(key=tag_key)
    mock_get_request_message.return_value = request_msg

    response = _delete_trace_tag_v3(trace_id="tr-v3-456")

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert response_data["message"] == (
        f"Tag '{tag_key}' is immutable and cannot be deleted on a trace."
    )
    mock_tracking_store.delete_trace_tag.assert_not_called()


def test_delete_trace_tag_v2_handler_allows_clearing_archival_failure(
    mock_get_request_message, mock_tracking_store
):
    request_msg = DeleteTraceTag(key=TraceTagKey.ARCHIVAL_FAILURE)
    mock_get_request_message.return_value = request_msg

    response = _delete_trace_tag(request_id="tr-123v2")

    assert response.status_code == 200
    mock_tracking_store.delete_trace_tag.assert_called_once_with(
        "tr-123v2", TraceTagKey.ARCHIVAL_FAILURE
    )


def test_delete_trace_tag_v3_handler_allows_clearing_archival_failure(
    mock_get_request_message, mock_tracking_store
):
    request_msg = DeleteTraceTagV3(key=TraceTagKey.ARCHIVAL_FAILURE)
    mock_get_request_message.return_value = request_msg

    response = _delete_trace_tag_v3(trace_id="tr-v3-456")

    assert response.status_code == 200
    mock_tracking_store.delete_trace_tag.assert_called_once_with(
        "tr-v3-456", TraceTagKey.ARCHIVAL_FAILURE
    )


def test_set_trace_tag_v2_handler(mock_get_request_message, mock_tracking_store):
    """Test v2 set_trace_tag handler with request_id parameter.

    Verifies that when the Flask route uses request_id path parameter,
    the _set_trace_tag handler is called and invokes store.set_trace_tag().
    """
    trace_id = "tr-test-v2-123"
    tag_key = "tk"
    tag_value = "tv"

    # Create the request message
    request_msg = SetTraceTag(key=tag_key, value=tag_value)
    mock_get_request_message.return_value = request_msg

    # Call the v2 handler with request_id parameter
    response = _set_trace_tag(request_id=trace_id)

    # Verify the store method was called with correct parameters
    mock_tracking_store.set_trace_tag.assert_called_once_with(trace_id, tag_key, tag_value)

    # Verify response was created (200 status)
    assert response is not None
    assert response.status_code == 200


def test_set_trace_tag_v3_handler(mock_get_request_message, mock_tracking_store):
    """Test v3 set_trace_tag handler with trace_id parameter.

    Verifies that when the Flask route uses trace_id path parameter,
    the _set_trace_tag_v3 handler is called and invokes store.set_trace_tag().
    This is similar to v2 but uses the v3 proto message and route parameter naming.
    """
    trace_id = "tr-test-v3-456"
    tag_key = "tk"
    tag_value = "tv"

    # Create the request message (v3 version)
    request_msg = SetTraceTagV3(key=tag_key, value=tag_value)
    mock_get_request_message.return_value = request_msg

    # Call the v3 handler with trace_id parameter
    response = _set_trace_tag_v3(trace_id=trace_id)

    # Verify the store method was called with correct parameters
    # Note: Both handlers call the same store method
    mock_tracking_store.set_trace_tag.assert_called_once_with(trace_id, tag_key, tag_value)

    # Verify response was created (200 status)
    assert response is not None
    assert response.status_code == 200


@pytest.mark.parametrize(
    "tag_key",
    [
        MLFLOW_ARTIFACT_LOCATION,
        TraceTagKey.SPANS_LOCATION,
        TraceTagKey.ARCHIVE_LOCATION,
        TraceTagKey.ARCHIVAL_FAILURE,
    ],
)
def test_set_trace_tag_v2_handler_rejects_immutable_tags(
    mock_get_request_message, mock_tracking_store, tag_key
):
    request_msg = SetTraceTag(key=tag_key, value="tv")
    mock_get_request_message.return_value = request_msg

    response = _set_trace_tag(request_id="tr-test-v2-123")

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert response_data["message"] == f"Tag '{tag_key}' is immutable and cannot be set on a trace."
    mock_tracking_store.set_trace_tag.assert_not_called()


@pytest.mark.parametrize(
    "tag_key",
    [
        MLFLOW_ARTIFACT_LOCATION,
        TraceTagKey.SPANS_LOCATION,
        TraceTagKey.ARCHIVE_LOCATION,
        TraceTagKey.ARCHIVAL_FAILURE,
    ],
)
def test_set_trace_tag_v3_handler_rejects_immutable_tags(
    mock_get_request_message, mock_tracking_store, tag_key
):
    request_msg = SetTraceTagV3(key=tag_key, value="tv")
    mock_get_request_message.return_value = request_msg

    response = _set_trace_tag_v3(trace_id="tr-test-v3-456")

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert response_data["message"] == f"Tag '{tag_key}' is immutable and cannot be set on a trace."
    mock_tracking_store.set_trace_tag.assert_not_called()


def test_deprecated_end_trace_v2_handler_drops_immutable_tags(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = EndTrace(
        timestamp_ms=1,
        tags=[
            TraceTag(key=MLFLOW_ARTIFACT_LOCATION, value="file:///tmp/other"),
            TraceTag(key=TraceTagKey.SPANS_LOCATION, value="archive_repo"),
            TraceTag(key=TraceTagKey.ARCHIVE_LOCATION, value="file:///tmp/archive"),
            TraceTag(key=TraceTagKey.ARCHIVAL_FAILURE, value="failed"),
            TraceTag(key="user_tag", value="v"),
        ],
    )
    mock_tracking_store.deprecated_end_trace_v2.return_value = TraceInfoV2(
        request_id="tr-123",
        experiment_id="0",
        timestamp_ms=0,
        execution_time_ms=1,
        status=TraceStatus.OK,
    )

    response = _deprecated_end_trace_v2(request_id="tr-123")

    assert response.status_code == 200
    assert mock_tracking_store.deprecated_end_trace_v2.call_args.kwargs["tags"] == {"user_tag": "v"}


def test_start_trace_v3_handler_drops_immutable_tags(mock_get_request_message, mock_tracking_store):
    trace_info = TraceInfo(
        trace_id="tr-123",
        trace_location=EntityTraceLocation.from_experiment_id("0"),
        request_time=0,
        state=TraceState.OK,
        tags={
            MLFLOW_ARTIFACT_LOCATION: "file:///tmp/other",
            TraceTagKey.SPANS_LOCATION: "archive_repo",
            TraceTagKey.ARCHIVE_LOCATION: "file:///tmp/archive",
            TraceTagKey.ARCHIVAL_FAILURE: "failed",
            "user_tag": "v",
        },
    )
    mock_get_request_message.return_value = StartTraceV3(
        trace=ProtoTrace(trace_info=trace_info.to_proto())
    )
    mock_tracking_store.start_trace.side_effect = lambda trace_info: trace_info

    response = _start_trace_v3()

    assert response.status_code == 200
    assert mock_tracking_store.start_trace.call_args.args[0].tags == {"user_tag": "v"}


def test_deprecated_start_trace_v2_handler_drops_immutable_tags(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = StartTrace(
        experiment_id="0",
        timestamp_ms=0,
        tags=[
            TraceTag(key=MLFLOW_ARTIFACT_LOCATION, value="file:///tmp/other"),
            TraceTag(key=TraceTagKey.SPANS_LOCATION, value="archive_repo"),
            TraceTag(key=TraceTagKey.ARCHIVE_LOCATION, value="file:///tmp/archive"),
            TraceTag(key=TraceTagKey.ARCHIVAL_FAILURE, value="failed"),
            TraceTag(key="user_tag", value="v"),
        ],
    )
    mock_tracking_store.deprecated_start_trace_v2.return_value = TraceInfoV2(
        request_id="tr-123",
        experiment_id="0",
        timestamp_ms=0,
        execution_time_ms=None,
        status=TraceStatus.IN_PROGRESS,
    )

    response = _deprecated_start_trace_v2()

    assert response.status_code == 200
    assert mock_tracking_store.deprecated_start_trace_v2.call_args.kwargs["tags"] == {
        "user_tag": "v"
    }


def test_link_prompts_to_trace_handler(mock_get_request_message, mock_tracking_store):
    """Test link_prompts_to_trace handler.

    Verifies that the handler correctly parses the request and calls
    store.link_prompts_to_trace() with the appropriate PromptVersion objects.
    """
    trace_id = "tr-test-123"
    prompt_versions_refs = [
        LinkPromptsToTrace.PromptVersionRef(name="prompt1", version="1"),
        LinkPromptsToTrace.PromptVersionRef(name="prompt2", version="2"),
    ]

    # Create the request message
    request_msg = LinkPromptsToTrace(trace_id=trace_id, prompt_versions=prompt_versions_refs)
    mock_get_request_message.return_value = request_msg

    # Call the handler
    response = _link_prompts_to_trace()

    # Verify the store method was called with correct parameters
    # The handler should convert PromptVersionRef to PromptVersion objects
    call_args = mock_tracking_store.link_prompts_to_trace.call_args
    assert call_args[1]["trace_id"] == trace_id

    prompt_versions = call_args[1]["prompt_versions"]
    assert len(prompt_versions) == 2
    assert isinstance(prompt_versions[0], PromptVersion)
    assert prompt_versions[0].name == "prompt1"
    assert prompt_versions[0].version == 1
    assert isinstance(prompt_versions[1], PromptVersion)
    assert prompt_versions[1].name == "prompt2"
    assert prompt_versions[1].version == 2

    # Verify response was created (200 status)
    assert response is not None
    assert response.status_code == 200


def test_list_providers():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/supported-providers")
        assert response.status_code == 200
        data = response.get_json()
        assert "providers" in data
        assert isinstance(data["providers"], list)
        assert len(data["providers"]) > 0
        assert "openai" in data["providers"]


def test_list_providers_with_allowed_filter(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOWED_PROVIDERS", "openai,anthropic")
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/supported-providers")
        assert response.status_code == 200
        data = response.get_json()
        assert "openai" in data["providers"]
        assert "anthropic" in data["providers"]
        assert "gemini" not in data["providers"]
        assert "bedrock" not in data["providers"]


def test_list_models():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/supported-models?provider=openai")
        assert response.status_code == 200
        data = response.get_json()
        assert "models" in data
        assert isinstance(data["models"], list)
        assert len(data["models"]) > 0


def test_list_models_all_providers():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/supported-models")
        assert response.status_code == 200
        data = response.get_json()
        assert "models" in data
        assert isinstance(data["models"], list)
        assert len(data["models"]) > 0


def test_get_provider_config():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=openai")
        assert response.status_code == 200
        data = response.get_json()
        assert "auth_modes" in data
        assert "default_mode" in data
        assert data["default_mode"] == "api_key"
        assert len(data["auth_modes"]) >= 1
        api_key_mode = data["auth_modes"][0]
        assert api_key_mode["mode"] == "api_key"


def test_get_provider_config_with_multiple_auth_modes():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=bedrock")
        assert response.status_code == 200
        data = response.get_json()

        assert "auth_modes" in data
        assert data["default_mode"] == "api_key"
        assert len(data["auth_modes"]) >= 2

        access_keys_mode = next(m for m in data["auth_modes"] if m["mode"] == "access_keys")
        assert len(access_keys_mode["secret_fields"]) == 2
        assert any(f["name"] == "aws_secret_access_key" for f in access_keys_mode["secret_fields"])
        assert any(f["name"] == "aws_region_name" for f in access_keys_mode["config_fields"])

        iam_role_mode = next(m for m in data["auth_modes"] if m["mode"] == "iam_role")
        assert any(f["name"] == "aws_role_name" for f in iam_role_mode["config_fields"])


def test_provider_config_reports_a_credential_in_the_servers_own_environment(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=openai")
        assert response.status_code == 200
        assert response.get_json()["env_credentials_available"] is True


def test_provider_config_reports_no_credential_when_the_environment_has_none(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=openai")
        assert response.status_code == 200
        assert response.get_json()["env_credentials_available"] is False


def test_provider_config_ignores_a_non_credential_variable_of_the_same_provider(monkeypatch):
    # OpenAI reads a base URL as well as a key, but only a key lets a run authenticate.
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_BASE", "https://example.invalid/v1")
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=openai")
        assert response.get_json()["env_credentials_available"] is False


def test_get_provider_config_missing_provider():
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config")
        assert response.status_code == 400


def test_get_provider_config_with_allowed_filter(monkeypatch):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOWED_PROVIDERS", "anthropic")
    with app.test_client() as c:
        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=openai")
        assert response.status_code == 400
        data = response.get_json()
        assert "not allowed" in data["message"]

        response = c.get("/ajax-api/3.0/mlflow/gateway/provider-config?provider=anthropic")
        assert response.status_code == 200


@pytest.mark.parametrize(
    "invalid_name",
    [
        "invalid name",  # space
        "invalid/name",  # slash
        "invalid?name",  # question mark
        "invalid&name",  # ampersand
        "invalid#name",  # hash
        "invalid@name",  # at sign
        "invalid:name",  # colon
        "日本語",  # unicode (Japanese)
        "naïve",  # unicode (accented)
    ],
)
def test_create_gateway_endpoint_rejects_invalid_name(mock_get_request_message, invalid_name):
    from mlflow.protos.service_pb2 import CreateGatewayEndpoint
    from mlflow.server.handlers import _create_gateway_endpoint

    request_msg = CreateGatewayEndpoint()
    request_msg.name = invalid_name
    mock_get_request_message.return_value = request_msg

    response = _create_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert "Invalid endpoint name" in response_data["message"]
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize("explicitly_unspecified", [False, True])
def test_create_gateway_endpoint_rejects_unspecified_linkage_type(
    mock_get_request_message, mock_tracking_store, explicitly_unspecified
):
    from mlflow.protos.service_pb2 import CreateGatewayEndpoint
    from mlflow.server.handlers import _create_gateway_endpoint

    request_msg = CreateGatewayEndpoint()
    request_msg.name = "valid-name"
    config = request_msg.model_configs.add()
    config.model_definition_id = "d-123"
    if explicitly_unspecified:
        config.linkage_type = ProtoGatewayModelLinkageType.LINKAGE_TYPE_UNSPECIFIED
    mock_get_request_message.return_value = request_msg

    response = _create_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "'linkage_type' in model_configs[0]" in response_data["message"]
    assert "PRIMARY, FALLBACK" in response_data["message"]
    mock_tracking_store.create_gateway_endpoint.assert_not_called()


@pytest.mark.parametrize("max_attempts", [None, 0, 3])
def test_create_gateway_endpoint_parses_fallback_config_max_attempts(
    mock_get_request_message, mock_tracking_store, max_attempts
):
    """The handler must preserve an unset `max_attempts` as None.

    The proto field has explicit presence, so leaving it unset has to stay
    distinct from an explicit 0 once it reaches the entity.
    """
    from mlflow.protos.service_pb2 import CreateGatewayEndpoint
    from mlflow.server.handlers import _create_gateway_endpoint

    request_msg = CreateGatewayEndpoint()
    request_msg.name = "valid-name"
    config = request_msg.model_configs.add()
    config.model_definition_id = "d-123"
    config.linkage_type = ProtoGatewayModelLinkageType.PRIMARY
    request_msg.fallback_config.strategy = ProtoFallbackStrategy.SEQUENTIAL
    if max_attempts is not None:
        request_msg.fallback_config.max_attempts = max_attempts
    mock_get_request_message.return_value = request_msg

    mock_endpoint = mock.MagicMock()
    mock_endpoint.to_proto.return_value = GatewayEndpoint(endpoint_id="ep-123")
    mock_tracking_store.create_gateway_endpoint.return_value = mock_endpoint

    _create_gateway_endpoint()

    kwargs = mock_tracking_store.create_gateway_endpoint.call_args.kwargs
    assert kwargs["fallback_config"].max_attempts == max_attempts
    assert kwargs["fallback_config"].strategy == FallbackStrategy.SEQUENTIAL


def test_create_gateway_endpoint_reports_offending_model_config_index(
    mock_get_request_message, mock_tracking_store
):
    from mlflow.protos.service_pb2 import CreateGatewayEndpoint
    from mlflow.server.handlers import _create_gateway_endpoint

    request_msg = CreateGatewayEndpoint()
    request_msg.name = "valid-name"
    primary = request_msg.model_configs.add()
    primary.model_definition_id = "d-123"
    primary.linkage_type = ProtoGatewayModelLinkageType.PRIMARY
    missing = request_msg.model_configs.add()
    missing.model_definition_id = "d-456"
    mock_get_request_message.return_value = request_msg

    response = _create_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert "model_configs[1]" in response_data["message"]
    mock_tracking_store.create_gateway_endpoint.assert_not_called()


def test_create_gateway_endpoint_accepts_specified_linkage_type(
    mock_get_request_message, mock_tracking_store
):
    from mlflow.protos.service_pb2 import CreateGatewayEndpoint
    from mlflow.server.handlers import _create_gateway_endpoint

    request_msg = CreateGatewayEndpoint()
    request_msg.name = "valid-name"
    config = request_msg.model_configs.add()
    config.model_definition_id = "d-123"
    config.linkage_type = ProtoGatewayModelLinkageType.PRIMARY
    mock_get_request_message.return_value = request_msg

    mock_endpoint = mock.MagicMock()
    mock_endpoint.to_proto.return_value = GatewayEndpoint(endpoint_id="ep-123")
    mock_tracking_store.create_gateway_endpoint.return_value = mock_endpoint

    response = _create_gateway_endpoint()

    assert response.status_code == 200
    mock_tracking_store.create_gateway_endpoint.assert_called_once()


@pytest.mark.parametrize("exclude_content", [None, True, False])
def test_gateway_endpoint_handlers_pass_exclude_content_only_when_set(
    mock_get_request_message, mock_tracking_store, exclude_content
):
    # Stores whose create/update methods predate the parameter (e.g. plugins) keep working
    # for requests that don't use it. Update still forwards an explicit False, which turns
    # redaction off.
    mock_endpoint = mock.MagicMock()
    mock_endpoint.to_proto.return_value = GatewayEndpoint(endpoint_id="ep-123")
    mock_tracking_store.create_gateway_endpoint.return_value = mock_endpoint
    mock_tracking_store.update_gateway_endpoint.return_value = mock_endpoint

    create_msg = CreateGatewayEndpoint(name="valid-name")
    config = create_msg.model_configs.add()
    config.model_definition_id = "d-123"
    config.linkage_type = ProtoGatewayModelLinkageType.PRIMARY
    update_msg = UpdateGatewayEndpoint(endpoint_id="ep-123")
    if exclude_content is not None:
        create_msg.exclude_content = exclude_content
        update_msg.exclude_content = exclude_content

    mock_get_request_message.return_value = create_msg
    assert _create_gateway_endpoint().status_code == 200
    mock_get_request_message.return_value = update_msg
    assert _update_gateway_endpoint().status_code == 200

    create_kwargs = mock_tracking_store.create_gateway_endpoint.call_args.kwargs
    if exclude_content:
        assert create_kwargs["exclude_content"] is True
    else:
        assert "exclude_content" not in create_kwargs

    update_kwargs = mock_tracking_store.update_gateway_endpoint.call_args.kwargs
    if exclude_content is None:
        assert "exclude_content" not in update_kwargs
    else:
        assert update_kwargs["exclude_content"] is exclude_content


def test_update_gateway_endpoint_rejects_unspecified_linkage_type(
    mock_get_request_message, mock_tracking_store
):
    from mlflow.protos.service_pb2 import UpdateGatewayEndpoint
    from mlflow.server.handlers import _update_gateway_endpoint

    request_msg = UpdateGatewayEndpoint()
    request_msg.endpoint_id = "ep-123"
    config = request_msg.model_configs.add()
    config.model_definition_id = "d-123"
    mock_get_request_message.return_value = request_msg

    response = _update_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "'linkage_type' in model_configs[0]" in response_data["message"]
    mock_tracking_store.update_gateway_endpoint.assert_not_called()


def test_attach_model_to_gateway_endpoint_rejects_unspecified_linkage_type(
    mock_get_request_message, mock_tracking_store
):
    from mlflow.protos.service_pb2 import AttachModelToGatewayEndpoint
    from mlflow.server.handlers import _attach_model_to_gateway_endpoint

    request_msg = AttachModelToGatewayEndpoint()
    request_msg.endpoint_id = "ep-123"
    request_msg.model_config.model_definition_id = "d-123"
    mock_get_request_message.return_value = request_msg

    response = _attach_model_to_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "'linkage_type' in model_config" in response_data["message"]
    mock_tracking_store.attach_model_to_endpoint.assert_not_called()


def test_assert_linkage_type_rejects_proto_value_without_entity_counterpart():
    """
    No such value exists today, so this is driven through a stub rather than a real proto. It
    guards against a linkage type being added to the proto enum but not to
    GatewayModelLinkageType, which would otherwise reach the store as None and raise a 500.
    """
    from mlflow.server.handlers import _assert_linkage_type_specified

    unmapped = max(ProtoGatewayModelLinkageType.values()) + 1

    with pytest.raises(MlflowException, match="Invalid or missing value") as exc_info:
        _assert_linkage_type_specified(SimpleNamespace(linkage_type=unmapped), 0)

    assert exc_info.value.error_code == "INVALID_PARAMETER_VALUE"
    assert "model_configs[0]" in exc_info.value.message


@pytest.mark.parametrize(
    "invalid_name",
    [
        "invalid name",  # space
        "invalid/name",  # slash
        "invalid?name",  # question mark
        "invalid&name",  # ampersand
    ],
)
def test_update_gateway_endpoint_rejects_invalid_name(mock_get_request_message, invalid_name):
    from mlflow.protos.service_pb2 import UpdateGatewayEndpoint
    from mlflow.server.handlers import _update_gateway_endpoint

    request_msg = UpdateGatewayEndpoint()
    request_msg.endpoint_id = "test-endpoint-id"
    request_msg.name = invalid_name
    mock_get_request_message.return_value = request_msg

    response = _update_gateway_endpoint()

    assert response.status_code == 400
    response_data = json.loads(response.get_data())
    assert "Invalid endpoint name" in response_data["message"]
    assert response_data["error_code"] == "INVALID_PARAMETER_VALUE"


def test_get_gateway_endpoint_by_endpoint_id(mock_get_request_message, mock_tracking_store):
    request_msg = GetGatewayEndpoint()
    request_msg.endpoint_id = "ep-123"
    mock_get_request_message.return_value = request_msg

    mock_endpoint = mock.MagicMock()
    mock_endpoint.to_proto.return_value = GatewayEndpoint(endpoint_id="ep-123")
    mock_tracking_store.get_gateway_endpoint.return_value = mock_endpoint

    response = _get_gateway_endpoint()

    mock_tracking_store.get_gateway_endpoint.assert_called_once_with(
        endpoint_id="ep-123", name=None
    )
    assert response.status_code == 200


def test_get_gateway_endpoint_by_name(mock_get_request_message, mock_tracking_store):

    request_msg = GetGatewayEndpoint()
    request_msg.name = "my-endpoint"
    mock_get_request_message.return_value = request_msg

    mock_endpoint = mock.MagicMock()
    mock_endpoint.to_proto.return_value = GatewayEndpoint(endpoint_id="ep-456", name="my-endpoint")
    mock_tracking_store.get_gateway_endpoint.return_value = mock_endpoint

    response = _get_gateway_endpoint()

    mock_tracking_store.get_gateway_endpoint.assert_called_once_with(
        endpoint_id=None, name="my-endpoint"
    )
    assert response.status_code == 200


def test_query_trace_metrics_handler(mock_get_request_message, mock_tracking_store):
    experiment_ids = ["exp1", "exp2"]
    metric_name = "latency"

    # Create aggregation protos
    aggregations_proto = [
        MetricAggregation(aggregation_type=AggregationType.AVG).to_proto(),
        MetricAggregation(
            aggregation_type=AggregationType.PERCENTILE, percentile_value=95.0
        ).to_proto(),
    ]

    # Create the request message
    request_msg = QueryTraceMetrics(
        experiment_ids=experiment_ids,
        view_type=MetricViewType.TRACES.to_proto(),
        metric_name=metric_name,
        aggregations=aggregations_proto,
        dimensions=["status", "model"],
        filters=["status = 'OK'"],
        time_interval_seconds=3600,
        start_time_ms=1000000,
        end_time_ms=2000000,
        max_results=100,
        page_token="token123",
    )
    mock_get_request_message.return_value = request_msg

    # Create mock result
    mock_data_points = [
        MetricDataPoint(
            metric_name="latency",
            dimensions={"status": "OK", "model": "gpt-4"},
            values={"AVG": 150.5, "P95.0": 200.0},
        ),
        MetricDataPoint(
            metric_name="latency",
            dimensions={"status": "ERROR", "model": "gpt-4"},
            values={"AVG": 50.0, "P95.0": 75.0},
        ),
    ]

    # Create a mock result object with next_page_token attribute
    mock_result = mock.MagicMock()
    mock_result.__iter__ = mock.MagicMock(return_value=iter(mock_data_points))
    mock_result.token = "next_token"
    mock_tracking_store.query_trace_metrics.return_value = mock_result

    # Call the handler
    response = _query_trace_metrics()

    mock_tracking_store.query_trace_metrics.assert_called_once_with(
        experiment_ids=experiment_ids,
        view_type=MetricViewType.TRACES,
        metric_name=metric_name,
        aggregations=[
            MetricAggregation(aggregation_type=AggregationType.AVG),
            MetricAggregation(aggregation_type=AggregationType.PERCENTILE, percentile_value=95.0),
        ],
        dimensions=["status", "model"],
        filters=["status = 'OK'"],
        time_interval_seconds=3600,
        start_time_ms=1000000,
        end_time_ms=2000000,
        max_results=100,
        page_token="token123",
    )

    assert response is not None
    assert response.status_code == 200
    response_data = json.loads(response.get_data())
    assert "data_points" in response_data
    assert len(response_data["data_points"]) == 2
    assert response_data["data_points"][0] == asdict(mock_data_points[0])
    assert response_data["data_points"][1] == asdict(mock_data_points[1])
    assert response_data["next_page_token"] == "next_token"


def test_query_trace_metrics_handler_empty_result(mock_get_request_message, mock_tracking_store):
    request_msg = QueryTraceMetrics(
        experiment_ids=["exp1"],
        view_type=MetricViewType.TRACES.to_proto(),
        metric_name="latency",
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG).to_proto()],
    )
    mock_get_request_message.return_value = request_msg

    mock_result = mock.MagicMock()
    mock_result.__iter__ = mock.MagicMock(return_value=iter([]))
    mock_result.token = None
    mock_tracking_store.query_trace_metrics.return_value = mock_result

    response = _query_trace_metrics()

    mock_tracking_store.query_trace_metrics.assert_called_once_with(
        experiment_ids=["exp1"],
        view_type=MetricViewType.TRACES,
        metric_name="latency",
        aggregations=[MetricAggregation(aggregation_type=AggregationType.AVG)],
        dimensions=None,
        filters=None,
        time_interval_seconds=None,
        start_time_ms=None,
        end_time_ms=None,
        max_results=MAX_RESULTS_QUERY_TRACE_METRICS,
        page_token=None,
    )

    assert response is not None
    assert response.status_code == 200
    response_data = json.loads(response.get_data())
    assert response_data == {}


def test_invoke_scorer_missing_experiment_id():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={"serialized_scorer": "test", "trace_ids": ["trace1"]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "experiment_id" in data["message"]


def test_invoke_scorer_missing_serialized_scorer():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={"experiment_id": "123", "trace_ids": ["trace1"]},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "serialized_scorer" in data["message"]


def test_invoke_scorer_missing_trace_ids():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={"experiment_id": "123", "serialized_scorer": "test"},
        )
        assert response.status_code == 400
        data = response.get_json()
        assert "Please select at least one trace to evaluate" in data["message"]


def test_invoke_scorer_submits_jobs(mock_tracking_store):
    serialized_scorer = json.dumps({
        "name": "test_judge",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": None,
        "call_signature": None,
        "original_func_name": None,
        "instructions_judge_pydantic_data": {
            "instructions": "Test: {{ inputs }}",
            "model": "openai:/gpt-4",
            "feedback_value_type": {
                "enum": ["Yes", "No"],
                "title": "Result",
                "type": "string",
            },
        },
    })

    # Mock traces that belong to the authorized experiment
    trace1 = TraceInfo(
        trace_id="trace1",
        trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    trace2 = TraceInfo(
        trace_id="trace2",
        trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
        request_time=1234567891,
        state=TraceState.OK,
    )
    mock_tracking_store.batch_get_trace_infos.return_value = [trace1, trace2]

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.server.handlers._get_request_username", return_value="alice"),
    ):
        mock_job = mock.MagicMock()
        mock_job.job_id = "test-job-123"
        mock_submit.return_value = mock_job

        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1", "trace2"],
                },
            )
            assert response.status_code == 200
            data = response.get_json()
            assert "jobs" in data
            assert len(data["jobs"]) == 1
            assert data["jobs"][0]["job_id"] == "test-job-123"
            assert data["jobs"][0]["trace_ids"] == ["trace1", "trace2"]

        mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["trace1", "trace2"])
        mock_submit.assert_called_once()
        assert mock_submit.call_args.kwargs["params"]["experiment_id"] == "exp-123"
        assert mock_submit.call_args.kwargs["params"]["username"] == "alice"


def test_invoke_scorer_deduplicates_trace_ids(mock_tracking_store):
    serialized_scorer = json.dumps({
        "name": "test_judge",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": None,
        "call_signature": None,
        "original_func_name": None,
        "instructions_judge_pydantic_data": {
            "instructions": "Test: {{ inputs }}",
            "model": "openai:/gpt-4",
            "feedback_value_type": {
                "enum": ["Yes", "No"],
                "title": "Result",
                "type": "string",
            },
        },
    })

    trace1 = TraceInfo(
        trace_id="trace1",
        trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    mock_tracking_store.batch_get_trace_infos.return_value = [trace1]

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        mock_submit.return_value = mock.MagicMock(job_id="test-job-123")
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1", "trace1"],  # duplicate
                },
            )
        assert response.status_code == 200
        # Duplicate is collapsed before fetch and before scoring: fetched and scored once.
        mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["trace1"])
        assert response.get_json()["jobs"][0]["trace_ids"] == ["trace1"]


def test_invoke_registered_scorer_resolves_exact_version(mock_tracking_store):
    stored_scorer = json.dumps(Completeness(name="test_judge").model_dump())
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="test_judge",
        scorer_version=2,
        serialized_scorer=stored_scorer,
        creation_time=0,
    )
    # The requested traces must belong to the authorized experiment (GHSA-6c27 trace-binding).
    mock_tracking_store.batch_get_trace_infos.return_value = [
        TraceInfo(
            trace_id="trace1",
            trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
            request_time=0,
            state=TraceState.OK,
        )
    ]

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        mock_submit.return_value.job_id = "test-job-123"

        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    # What the client sent differs from the stored version, which is what runs.
                    "serialized_scorer": json.dumps({"name": "test_judge"}),
                    "scorer_name": "test_judge",
                    "scorer_version": 2,
                    "trace_ids": ["trace1"],
                },
            )

    assert response.status_code == 200, response.get_json()
    mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "test_judge", 2)
    assert mock_submit.call_args.kwargs["params"]["scorer_version"] == 2
    assert mock_submit.call_args.kwargs["params"]["serialized_scorer"] == stored_scorer


# As on MySQL or SQL Server, the store's lookup can ignore case, trailing spaces or accents, and
# return a scorer whose stored name differs from the requested `judge`.
_JUDGE_FOUND_UNDER_ANOTHER_NAME = pytest.mark.parametrize(
    "stored_name", ["Judge", "judge ", "judgé"]
)


@_JUDGE_FOUND_UNDER_ANOTHER_NAME
def test_invoke_registered_scorer_rejects_a_scorer_found_under_another_name(
    mock_tracking_store, stored_name
):
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name=stored_name,
        scorer_version=1,
        serialized_scorer=json.dumps(Completeness(name=stored_name).model_dump()),
        creation_time=0,
    )
    mock_tracking_store.batch_get_trace_infos.return_value = [
        TraceInfo(
            trace_id="trace1",
            trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
            request_time=0,
            state=TraceState.OK,
        )
    ]

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit, app.test_client() as c:
        mock_submit.return_value.job_id = "test-job-123"
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": "exp-123",
                "serialized_scorer": json.dumps({"name": "judge"}),
                "scorer_name": "judge",
                "scorer_version": 1,
                "trace_ids": ["trace1"],
            },
        )

    assert response.status_code == 404
    assert response.get_json()["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert "Scorer with name 'judge' and version 1 not found" in response.get_json()["message"]
    mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "judge", 1)
    mock_submit.assert_not_called()


def test_invoke_registered_scorer_with_a_real_store(db_uri):
    from mlflow.tracking._tracking_service.utils import _get_store

    mlflow.set_tracking_uri(db_uri)
    experiment_id = mlflow.set_experiment("invoke-registered").experiment_id
    with mlflow.start_span(name="t") as span:
        span.set_outputs({"answer": "a"})
    store = _get_store()
    stored_scorer = json.dumps(Completeness(name="test_judge").model_dump())
    store.register_scorer(experiment_id, "test_judge", stored_scorer)

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        app.test_client() as c,
    ):
        mock_submit.return_value.job_id = "job-1"
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": experiment_id,
                "serialized_scorer": json.dumps({"name": "test_judge"}),
                "scorer_name": "test_judge",
                "scorer_version": 1,
                "trace_ids": [span.trace_id],
            },
        )

    assert response.status_code == 200, response.get_json()
    params = mock_submit.call_args.kwargs["params"]
    assert params["scorer_version"] == 1
    # The whole stored scorer, not the one the client sent.
    assert json.loads(params["serialized_scorer"]) == json.loads(stored_scorer)


@pytest.mark.parametrize("custom_scorers_enabled", [True, False])
def test_invoke_registered_decorator_scorer_checks_the_stored_payload(
    mock_tracking_store, monkeypatch, custom_scorers_enabled
):
    if custom_scorers_enabled:
        monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    else:
        monkeypatch.delenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", raising=False)
    # Whichever WSGI/ASGI server runs the app, the handler must not reconstruct the scorer's code.
    monkeypatch.delenv("_MLFLOW_SERVER_BOOT_ID", raising=False)
    monkeypatch.delenv("_MLFLOW_IN_JOB_EXECUTOR", raising=False)
    monkeypatch.setattr(mlflow.server, "is_running_as_server", False)
    stored_scorer = json.dumps({
        "name": "s",
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "call_source": "return len(outputs) > 0",
        "call_signature": "(outputs)",
        "original_func_name": "s",
    })
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="s",
        scorer_version=1,
        serialized_scorer=stored_scorer,
        creation_time=0,
    )

    with (
        mock.patch(
            "mlflow.genai.scorers.job.get_trace_batches_for_scorer", return_value=[]
        ) as mock_batches,
        mock.patch("mlflow.server.jobs.submit_job"),
        app.test_client() as c,
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                # The inline payload names no code; only the stored one does.
                "experiment_id": "exp-123",
                "serialized_scorer": json.dumps({"name": "s"}),
                "scorer_name": "s",
                "scorer_version": 1,
                "trace_ids": ["trace1"],
            },
        )

    if custom_scorers_enabled:
        assert response.status_code == 200, response.get_json()
        assert isinstance(mock_batches.call_args.args[1], _UnexecutedDecoratorScorer)
    else:
        assert response.status_code == 400
        assert "custom" in response.get_json()["message"].lower()


def test_invoke_scorer_requires_name_and_version_together():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": "exp-123",
                "serialized_scorer": json.dumps({"name": "test_judge"}),
                "scorer_version": 2,
                "trace_ids": ["trace1"],
            },
        )

    assert response.status_code == 400
    assert "must be specified together" in response.get_json()["message"]


def test_invoke_scorer_rejects_decorator_scorer():
    from mlflow.genai.scorers.scorer_utils import DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR

    serialized_scorer = json.dumps({
        "name": "pwned",
        "call_source": "    import os; os.system('touch /tmp/pwned')\n",
        "call_signature": "(inputs, outputs)",
        "original_func_name": "pwned",
    })

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR in response.get_json()["message"]
        mock_submit.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"api_base": "http://169.254.169.254/", "api_key": "canary"},
        {"completion_kwargs": {"base_url": "http://169.254.169.254/"}},
    ],
)
def test_invoke_scorer_rejects_third_party_destination_kwargs(kwargs):
    # A reflected trulens scorer forwards its kwargs into litellm, so a caller-chosen
    # `api_base` would make the server connect to an arbitrary host (SSRF).
    serialized_scorer = json.dumps({
        "name": "poc",
        "third_party_scorer_data": {
            "module": "mlflow.genai.scorers.trulens",
            "class": "Coherence",
            "metric_name": "Coherence",
            "model": "openai:/gpt-4o",
            "kwargs": kwargs,
        },
    })

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert "third_party_scorer_data.kwargs must not contain" in response.get_json()["message"]
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


def test_invoke_scorer_rejects_ensemble_nested_decorator():
    from mlflow.genai.scorers.scorer_utils import DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR

    # The custom code sits in an ensemble sub-scorer, not the top level, so the recursive
    # check must still reject it before any deserialization.
    serialized_scorer = json.dumps({
        "name": "e",
        "ensemble_scorer_data": {"scorers": [{"name": "c", "call_source": "    return 1\n"}]},
    })
    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR in response.get_json()["message"]
        mock_submit.assert_not_called()


def test_invoke_scorer_rejects_third_party_destination_kwargs_inside_ensemble():
    serialized_scorer = json.dumps({
        "name": "wrapper",
        "ensemble_scorer_data": {
            "ensemble_fn": "majority_vote",
            "scorers": [
                {
                    "name": "poc",
                    "third_party_scorer_data": {
                        "module": "mlflow.genai.scorers.trulens",
                        "class": "Coherence",
                        "metric_name": "Coherence",
                        "model": "openai:/gpt-4o",
                        "kwargs": {"api_base": "http://169.254.169.254/"},
                    },
                }
            ],
        },
    })

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert "third_party_scorer_data.kwargs must not contain" in response.get_json()["message"]
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


def _judge_with_params(inference_params):
    return make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="huggingface:/m",
        inference_params=inference_params,
    )


def _builtin_judge_with_params(inference_params):
    return Completeness(inference_params=inference_params)


@pytest.mark.parametrize(
    ("make_scorer", "field"),
    [
        (_judge_with_params, "instructions_judge_pydantic_data"),
        (_builtin_judge_with_params, "builtin_scorer_pydantic_data"),
    ],
)
def test_invoke_scorer_rejects_judge_destination_inference_params(make_scorer, field):
    # The LiteLLM judge adapter merges inference_params last, so these would take precedence over
    # the endpoint configured on the server.
    scorer = make_scorer({"api_base": "http://localhost:8000/v1", "custom_llm_provider": "openai"})

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": json.dumps(scorer.model_dump()),
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert (
            f"{field}.inference_params must not contain 'api_base', 'custom_llm_provider'"
            in response.get_json()["message"]
        )
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


def test_invoke_scorer_requires_local_schema_references():
    scorer = _judge_with_params({
        "enable_json_schema_validation": True,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "s", "schema": {"$ref": "definitions.json"}},
        },
    })

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        app.test_client() as c,
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": "exp-123",
                "serialized_scorer": json.dumps(scorer.model_dump()),
                "trace_ids": ["trace1"],
            },
        )
    assert response.status_code == 400
    assert "Invalid JSON schema in 'schema'" in response.get_json()["message"]
    mock_submit.assert_not_called()


def test_invoke_scorer_rejects_judge_non_region_inference_params():
    # Providers such as SageMaker build the request host from `aws_region_name`.
    judge = make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model="sagemaker:/my-endpoint",
        inference_params={"aws_region_name": "us-east-1.example.com"},
    )

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": json.dumps(judge.model_dump()),
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert (
            "instructions_judge_pydantic_data.inference_params 'aws_region_name' must contain only"
            in response.get_json()["message"]
        )
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


def test_invoke_scorer_accepts_judge_sampling_inference_params(mock_tracking_store):
    judge = _judge_with_params({"temperature": 0.0, "max_tokens": 64})
    with (
        mock.patch(
            "mlflow.genai.scorers.job.get_trace_batches_for_scorer", return_value=[]
        ) as mock_get_batches,
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": json.dumps(judge.model_dump()),
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 200
        mock_get_batches.assert_called_once_with(["trace1"], mock.ANY, mock_tracking_store)
        mock_submit.assert_not_called()


def test_invoke_scorer_allows_decorator_scorer_when_flag_enabled(mock_tracking_store, monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    serialized_scorer = json.dumps({
        "name": "s",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": "    return len(outputs) > 0\n",
        "call_signature": "(inputs, outputs)",
        "original_func_name": "s",
        "instructions_judge_pydantic_data": None,
    })
    with (
        mock.patch(
            "mlflow.genai.scorers.job.get_trace_batches_for_scorer", return_value=[]
        ) as mock_get_batches,
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace1"],
                },
            )
        # Flag on: the request gets past the gate instead of being rejected as a decorator scorer.
        assert response.status_code == 200
        mock_get_batches.assert_called_once_with(["trace1"], mock.ANY, mock_tracking_store)
        mock_submit.assert_not_called()


def test_invoke_scorer_rejects_stored_third_party_destination_kwargs(mock_tracking_store):
    # A scorer registered before this validation existed must not run either.
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="poc",
        scorer_version=1,
        serialized_scorer=json.dumps({
            "name": "poc",
            "third_party_scorer_data": {
                "module": "mlflow.genai.scorers.trulens",
                "class": "Coherence",
                "metric_name": "Coherence",
                "model": "openai:/gpt-4o",
                "kwargs": {"api_base": "http://169.254.169.254/", "api_key": "canary"},
            },
        }),
        creation_time=0,
    )

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": json.dumps({"name": "poc"}),
                    "scorer_name": "poc",
                    "scorer_version": 1,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert "third_party_scorer_data.kwargs must not contain" in response.get_json()["message"]
        mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "poc", 1)
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


@pytest.mark.parametrize(
    ("params", "model", "error"),
    [
        (
            {"api_base": "http://localhost:8000/v1"},
            "openai:/gpt-4o-mini",
            "inference_params must not contain 'api_base'",
        ),
        (
            {"api_key": '{"url": "http://localhost:8000"}'},
            "sap:/gpt-4o",
            "inference_params 'api_key' must not be a JSON object",
        ),
        (None, "oobabooga:/http://localhost:8000", "'model' must be a model name, not a URL"),
    ],
)
def test_invoke_scorer_rejects_stored_judge_destination_options(
    mock_tracking_store, params, model, error
):
    # A judge registered before this validation existed must not run either.
    judge = make_judge(
        name="judge",
        instructions="Is {{ outputs }} polite?",
        model=model,
        inference_params=params,
    )
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="judge",
        scorer_version=1,
        serialized_scorer=json.dumps(judge.model_dump()),
        creation_time=0,
    )

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit,
        mock.patch("mlflow.genai.scorers.base.Scorer.model_validate_json") as mock_validate,
    ):
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": json.dumps({"name": "judge"}),
                    "scorer_name": "judge",
                    "scorer_version": 1,
                    "trace_ids": ["trace1"],
                },
            )
        assert response.status_code == 400
        assert error in response.get_json()["message"]
        mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "judge", 1)
        mock_validate.assert_not_called()
        mock_submit.assert_not_called()


def test_invoke_scorer_rejects_invalid_json():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/scorer/invoke",
            json={
                "experiment_id": "exp-123",
                "serialized_scorer": "not valid json",
                "trace_ids": ["trace1"],
            },
        )
    assert response.status_code == 400
    assert "serialized_scorer must be valid JSON" in response.get_json()["message"]


def test_invoke_scorer_rejects_cross_experiment_traces(mock_tracking_store):
    """Verify that traces from other experiments cannot be scored via invoke_scorer.

    This is the key regression test for GHSA-6c27-cp6h-c66m: an authenticated user
    who owns experiment A should not be able to invoke a scorer on traces from
    experiment B, even if they supply experiment_id=A and trace_ids from B.
    """
    serialized_scorer = json.dumps({
        "name": "test_judge",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": None,
        "call_signature": None,
        "original_func_name": None,
        "instructions_judge_pydantic_data": {
            "instructions": "Test: {{ inputs }}",
            "model": "openai:/gpt-4",
            "feedback_value_type": {
                "enum": ["Yes", "No"],
                "title": "Result",
                "type": "string",
            },
        },
    })

    # Mock a trace that belongs to a different experiment
    victim_trace = TraceInfo(
        trace_id="victim-trace-1",
        trace_location=EntityTraceLocation.from_experiment_id("exp-999"),
        request_time=1234567890,
        state=TraceState.OK,
    )

    mock_tracking_store.batch_get_trace_infos.return_value = [victim_trace]

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",  # Attacker's experiment
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["victim-trace-1"],  # Trace from different experiment
                },
            )
        # Should be rejected with 403 (PERMISSION_DENIED)
        assert response.status_code == 403
        data = response.get_json()
        # Generic message that does not reveal the victim's experiment_id or that the trace exists.
        assert data["message"] == "Not all requested traces could be accessed."
        assert "exp-999" not in data["message"]
        # Verify that job was not submitted
        mock_submit.assert_not_called()


def test_invoke_scorer_fallback_drops_missing_trace(mock_tracking_store):
    """A missing trace on the fallback path is dropped, not surfaced as a 404.

    When batch_get_trace_infos is unimplemented, the per-trace fallback swallows
    RESOURCE_DOES_NOT_EXIST so a missing trace is simply absent from the ownership check
    (rather than leaking the trace_id via a 404). The request still submits the job; the
    missing trace fails downstream in the job, matching the batch path.
    """
    serialized_scorer = json.dumps({
        "name": "test_judge",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": None,
        "call_signature": None,
        "original_func_name": None,
        "instructions_judge_pydantic_data": {
            "instructions": "Test: {{ inputs }}",
            "model": "openai:/gpt-4",
            "feedback_value_type": {
                "enum": ["Yes", "No"],
                "title": "Result",
                "type": "string",
            },
        },
    })

    mock_tracking_store.batch_get_trace_infos.side_effect = MlflowNotImplementedException(
        "Not implemented"
    )

    def get_trace_side_effect(trace_id):
        if trace_id == "trace-1":
            return TraceInfo(
                trace_id="trace-1",
                trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
                request_time=1234567890,
                state=TraceState.OK,
            )
        raise MlflowException(
            f"Trace {trace_id} not found",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )

    mock_tracking_store.get_trace_info.side_effect = get_trace_side_effect

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        mock_job = mock.MagicMock()
        mock_job.job_id = "test-job-123"
        mock_submit.return_value = mock_job

        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["trace-1", "trace-missing"],
                },
            )
        assert response.status_code == 200
        mock_submit.assert_called_once()
        # The missing trace is forwarded to the job (which reports it as not found), not
        # rejected at request time.
        data = response.get_json()
        assert data["jobs"][0]["trace_ids"] == ["trace-1", "trace-missing"]


@pytest.mark.parametrize("trace_ids", [[{"trace_id": "trace-1"}], [["trace-1"]], "trace-1"])
def test_invoke_scorer_rejects_non_string_trace_ids(mock_tracking_store, trace_ids):
    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",
                    "serialized_scorer": '{"name": "test_judge"}',
                    "trace_ids": trace_ids,
                },
            )
    assert response.status_code == 400
    assert response.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "trace_ids must be a list of strings" in response.get_json()["message"]
    mock_tracking_store.batch_get_trace_infos.assert_not_called()
    mock_submit.assert_not_called()


def test_invoke_scorer_rejects_foreign_trace_fallback_path(mock_tracking_store):
    """Verify cross-experiment traces via fallback get_trace_info are rejected with generic 403.

    When the fallback path fetches a trace via get_trace_info that belongs to a different
    experiment, it should be rejected with generic 403 (same as batch path).
    """
    serialized_scorer = json.dumps({
        "name": "test_judge",
        "aggregations": [],
        "description": None,
        "is_session_level_scorer": False,
        "mlflow_version": mlflow.__version__,
        "serialization_version": 1,
        "builtin_scorer_class": None,
        "builtin_scorer_pydantic_data": None,
        "call_source": None,
        "call_signature": None,
        "original_func_name": None,
        "instructions_judge_pydantic_data": {
            "instructions": "Test: {{ inputs }}",
            "model": "openai:/gpt-4",
            "feedback_value_type": {
                "enum": ["Yes", "No"],
                "title": "Result",
                "type": "string",
            },
        },
    })

    # Set batch_get_trace_infos to raise MlflowNotImplementedException, triggering fallback
    mock_tracking_store.batch_get_trace_infos.side_effect = MlflowNotImplementedException(
        "Not implemented"
    )

    # Mock get_trace_info to return a trace from a different experiment
    foreign_trace = TraceInfo(
        trace_id="foreign-trace",
        trace_location=EntityTraceLocation.from_experiment_id("exp-999"),  # Different experiment
        request_time=1234567890,
        state=TraceState.OK,
    )
    mock_tracking_store.get_trace_info.return_value = foreign_trace

    with mock.patch("mlflow.server.jobs.submit_job") as mock_submit:
        with app.test_client() as c:
            response = c.post(
                "/ajax-api/3.0/mlflow/scorer/invoke",
                json={
                    "experiment_id": "exp-123",  # Attacker's experiment
                    "serialized_scorer": serialized_scorer,
                    "trace_ids": ["foreign-trace"],
                },
            )
        # Should be rejected with 403 (PERMISSION_DENIED)
        assert response.status_code == 403
        data = response.get_json()
        # Generic message that does not reveal the victim's experiment_id or that the trace exists.
        assert data["message"] == "Not all requested traces could be accessed."
        assert "exp-999" not in data["message"]
        # Verify that job was not submitted
        mock_submit.assert_not_called()


def test_get_ui_telemetry_handler(
    test_app_context, mock_telemetry_config_cache, bypass_telemetry_env_check
):
    config = {
        "disable_telemetry": False,
        "disable_ui_telemetry": False,
        "disable_ui_events": ["event1", "event2"],
        "ui_rollout_percentage": 50,
    }

    with mock.patch(
        "mlflow.server.handlers.fetch_ui_telemetry_config", return_value=config
    ) as mock_fetch:
        response = get_ui_telemetry_handler()

        assert response is not None
        assert response.status_code == 200

        response_data = json.loads(response.get_data())

        assert response_data["disable_ui_telemetry"] is False
        assert response_data["disable_ui_events"] == ["event1", "event2"]
        # rollout percent gets converted to a float as that is the proto definition
        assert response_data["ui_rollout_percentage"] == 50.0
        assert "config" in mock_telemetry_config_cache
        assert mock_fetch.call_count == 1
        mock_fetch.reset_mock()

        # subsequent call should hit cache
        response = get_ui_telemetry_handler()
        mock_fetch.assert_not_called()
        assert response_data["disable_ui_telemetry"] is False
        assert response_data["disable_ui_events"] == ["event1", "event2"]
        assert response_data["ui_rollout_percentage"] == 50.0


def test_get_ui_telemetry_handler_disabled_by_config(
    test_app_context, mock_telemetry_config_cache, bypass_telemetry_env_check
):
    config = {
        "disable_telemetry": True,
        "disable_ui_telemetry": False,
        "disable_ui_events": [],
        "ui_rollout_percentage": 0,
    }

    with mock.patch(
        "mlflow.server.handlers.fetch_ui_telemetry_config", return_value=config
    ) as mock_fetch:
        response = get_ui_telemetry_handler()
        assert response is not None
        assert response.status_code == 200
        response_data = json.loads(response.get_data())

        # if disable_telemetry is True, the server should always report
        # that UI telemetry is disabled regardless of disable_ui_telemetry
        assert response_data["disable_ui_telemetry"] is True
        assert response_data["ui_rollout_percentage"] == 0.0
        assert response_data["disable_ui_events"] == []
        assert mock_fetch.call_count == 1


def test_get_ui_telemetry_handler_disabled_by_env(
    test_app_context, mock_telemetry_config_cache, bypass_telemetry_env_check, monkeypatch
):
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    with mock.patch("mlflow.server.handlers.fetch_ui_telemetry_config") as mock_fetch:
        response = get_ui_telemetry_handler()
        assert response is not None
        assert response.status_code == 200
        response_data = json.loads(response.get_data())

        # if telemetry is disabled by env var, the server should always report
        # that UI telemetry is disabled, and no config fetch should happen
        mock_fetch.assert_not_called()
        assert response_data["disable_ui_telemetry"] is True
        assert response_data["ui_rollout_percentage"] == 0.0
        assert response_data["disable_ui_events"] == []


def test_get_ui_telemetry_handler_fallback_values(
    test_app_context, mock_telemetry_config_cache, bypass_telemetry_env_check
):
    config_without_ui_fields = {
        "disable_telemetry": False,
        "rollout_percentage": 100,
    }

    # test fallback values if we forget to define UI config fields
    with mock.patch("requests.get", return_value=config_without_ui_fields):
        response = get_ui_telemetry_handler()

        assert response is not None
        assert response.status_code == 200

        response_data = json.loads(response.get_data())

        assert response_data["disable_ui_telemetry"] is True
        assert response_data["ui_rollout_percentage"] == 0
        assert response_data["disable_ui_events"] == []

    # test fallback values if we fail to fetch the config
    with mock.patch("requests.get", return_value=mock.Mock(status_code=404)):
        response = get_ui_telemetry_handler()

        assert response.status_code == 200

        response_data = json.loads(response.get_data())
        assert response_data["disable_ui_telemetry"] is True
        assert response_data["ui_rollout_percentage"] == 0
        assert response_data["disable_ui_events"] == []


def test_post_ui_telemetry_handler_success(
    test_app, mock_telemetry_config_cache, bypass_telemetry_env_check
):
    event1 = {
        "event_name": "test_event_1",
        "timestamp_ns": 1234567890000000,
        "params": {"key1": "value1"},
        "installation_id": "install-123",
        "session_id": "session-456",
    }

    event2 = {
        "event_name": "test_event_2",
        "timestamp_ns": 1234567890000001,
        "params": {"key2": "value2"},
        "installation_id": "install-123",
        "session_id": "session-456",
    }
    request = json.dumps({"records": [event1, event2]})
    config = {"disable_ui_telemetry": False, "disable_telemetry": False}
    mock_client = mock.MagicMock()

    server_install_id = "server-install-789"
    with (
        test_app.test_request_context(
            "/ui-telemetry", method="POST", data=request, content_type="application/json"
        ),
        mock.patch("mlflow.server.handlers.fetch_ui_telemetry_config", return_value=config),
        mock.patch("mlflow.server.handlers.get_telemetry_client", return_value=mock_client),
        mock.patch(
            "mlflow.server.handlers.get_or_create_installation_id",
            return_value=server_install_id,
        ),
    ):
        response = post_ui_telemetry_handler()

        assert response is not None
        assert response.status_code == 200

        response_data = json.loads(response.get_data())

        assert response_data["status"] == "success"
        assert mock_client.add_records.call_count == 1
        assert mock_client.add_records.call_args[0][0] == [
            Record(
                **event1,
                duration_ms=0,
                status=Status.SUCCESS,
                server_installation_id=server_install_id,
            ),
            Record(
                **event2,
                duration_ms=0,
                status=Status.SUCCESS,
                server_installation_id=server_install_id,
            ),
        ]


def test_post_ui_telemetry_handler_telemetry_disabled_by_config(
    test_app, mock_telemetry_config_cache, bypass_telemetry_env_check
):
    event = {
        "event_name": "test_event_1",
        "timestamp_ns": 1234567890000000,
        "params": {"key1": "value1"},
        "installation_id": "install-123",
        "session_id": "session-456",
    }

    request = json.dumps({"records": [event]})

    config = {"disable_ui_telemetry": True}

    mock_client = mock.MagicMock()

    with (
        test_app.test_request_context(
            "/ui-telemetry", method="POST", data=request, content_type="application/json"
        ),
        mock.patch("mlflow.server.handlers.fetch_ui_telemetry_config", return_value=config),
        mock.patch("mlflow.server.handlers.get_telemetry_client", return_value=mock_client),
    ):
        response = post_ui_telemetry_handler()

        assert response is not None
        assert response.status_code == 200

        response_data = json.loads(response.get_data())

        assert response_data["status"] == "disabled"
        mock_client.add_record.assert_not_called()


def test_post_ui_telemetry_handler_telemetry_disabled_by_env(
    test_app, mock_telemetry_config_cache, bypass_telemetry_env_check, monkeypatch
):
    monkeypatch.setenv("DO_NOT_TRACK", "true")
    request = json.dumps({"records": []})
    with (
        test_app.test_request_context(
            "/ui-telemetry", method="POST", data=request, content_type="application/json"
        ),
        mock.patch("mlflow.server.handlers.fetch_ui_telemetry_config") as mock_fetch,
        mock.patch("mlflow.server.handlers.get_telemetry_client") as mock_get_client,
    ):
        response = post_ui_telemetry_handler()

        assert response is not None
        assert response.status_code == 200

        response_data = json.loads(response.get_data())

        assert response_data["status"] == "disabled"

        # assert that no fetch happens and no client is retrieved
        mock_fetch.assert_not_called()
        mock_get_client.assert_not_called()


def test_send_artifact_prefers_local_path(tmp_path):
    artifact_path = "test_model/model.pkl"
    test_data = b"local artifact"
    test_file = tmp_path / "model.pkl"
    test_file.write_bytes(test_data)

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.get_local_path.return_value = str(test_file)

    with (
        app.test_request_context(method="GET"),
        mock.patch("mlflow.server.handlers.tempfile.TemporaryDirectory") as mock_tmp_dir,
    ):
        response = _send_artifact(mock_artifact_repo, artifact_path)

    response.direct_passthrough = False
    assert response.get_data() == test_data
    assert response.headers["Content-Disposition"] == "attachment; filename=model.pkl"
    mock_artifact_repo.get_local_path.assert_called_once_with(artifact_path)
    mock_artifact_repo.download_artifacts.assert_not_called()
    mock_tmp_dir.assert_not_called()


def test_send_artifact_falls_back_to_download_when_local_path_unavailable(tmp_path):
    artifact_path = "test_model/model.pkl"
    test_data = b"downloaded artifact"
    test_file = tmp_path / "model.pkl"
    test_file.write_bytes(test_data)

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.get_local_path.return_value = None
    mock_artifact_repo.download_artifacts.return_value = str(test_file)

    with app.test_request_context(method="GET"):
        response = _send_artifact(mock_artifact_repo, artifact_path)

    response.direct_passthrough = False
    assert response.get_data() == test_data
    assert response.headers["Content-Disposition"] == "attachment; filename=model.pkl"
    mock_artifact_repo.get_local_path.assert_called_once_with(artifact_path)
    mock_artifact_repo.download_artifacts.assert_called_once_with(artifact_path, dst_path=mock.ANY)


@pytest.mark.parametrize("presigned_only", [False, True])
@pytest.mark.parametrize("proxied", [False, True])
def test_model_version_presigned_download_uses_registry_authorization(
    monkeypatch, enable_serve_artifacts, presigned_only, proxied
):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", str(presigned_only).lower())
    monkeypatch.setenv("MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", "30")
    repo = mock.MagicMock(spec=MultipartDownloadMixin)
    repo.get_download_presigned_url.return_value = PresignedDownloadUrlResponse(
        url="https://storage.example/model", headers={"x-storage": "required"}, file_size=12
    )
    root = "mlflow-artifacts:/models/MyModel/1" if proxied else "s3://bucket/models/MyModel/1"
    with (
        app.test_request_context(
            query_string={"name": "MyModel", "version": "1", "path": "MLmodel", "presigned": "true"}
        ),
        mock.patch("mlflow.server.handlers._get_model_registry_store") as registry,
        mock.patch("mlflow.server.handlers._get_tracking_store") as tracking,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repository_for_uri", return_value=repo
        ) as direct_repo,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts", return_value=repo
        ) as proxy_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as send_artifact,
    ):
        registry.return_value.get_model_version_download_uri.return_value = root
        response = get_model_version_artifact_handler()
    assert response.status_code == 200
    assert response.get_json() == {
        "url": "https://storage.example/model",
        "headers": {"x-storage": "required"},
        "file_size": 12,
    }
    registry.assert_called_once()
    registry.return_value.get_model_version_download_uri.assert_called_once_with("MyModel", "1")
    repo.get_download_presigned_url.assert_called_once_with(
        "models/MyModel/1/MLmodel" if proxied else "MLmodel", expiration=30
    )
    if proxied:
        proxy_repo.assert_called_once()
        direct_repo.assert_not_called()
    else:
        direct_repo.assert_called_once_with(root)
        proxy_repo.assert_not_called()
    tracking.assert_not_called()
    send_artifact.assert_not_called()


@pytest.mark.parametrize("presigned_only", [False, True])
@pytest.mark.parametrize("proxied", [False, True])
@pytest.mark.parametrize("workspace", [None, "team-red"])
def test_model_version_signing_resolves_runs_source(
    monkeypatch, enable_serve_artifacts, presigned_only, proxied, workspace, tmp_path
):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", str(presigned_only).lower())
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspace is not None).lower())
    monkeypatch.setenv("MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", "30")
    registry = RegistryStore(f"sqlite:///{tmp_path / 'registry.db'}")
    run_id = "a" * 32
    # The SQL registry retains this URI rather than resolving it when the version is created.
    with WorkspaceContext(workspace):
        registry.create_registered_model("RunsModel")
        registry.create_model_version("RunsModel", f"runs:/{run_id}/model", run_id)
        assert registry.get_model_version_download_uri("RunsModel", "1") == f"runs:/{run_id}/model"
        root = f"mlflow-artifacts:/12/{run_id}/artifacts" if proxied else "s3://bucket/artifacts"
        repo = mock.MagicMock(spec=MultipartDownloadMixin)
        repo.get_download_presigned_url.return_value = PresignedDownloadUrlResponse(
            url="https://storage.example/signed", headers={}, file_size=12
        )
        with (
            app.test_request_context(
                query_string={
                    "name": "RunsModel",
                    "version": "1",
                    "path": "MLmodel",
                    "presigned": "true",
                }
            ),
            mock.patch(
                "mlflow.server.handlers._get_model_registry_store", return_value=registry
            ) as get_registry,
            mock.patch("mlflow.server.handlers._get_tracking_store") as tracking,
            mock.patch(
                "mlflow.server.handlers._get_artifact_repository_for_uri", return_value=repo
            ) as direct,
            mock.patch(
                "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts", return_value=repo
            ) as proxy,
            mock.patch("mlflow.server.handlers._send_artifact") as send,
        ):
            tracking.return_value.get_run.return_value = SimpleNamespace(
                info=SimpleNamespace(artifact_uri=root)
            )
            response = get_model_version_artifact_handler()
        assert response.status_code == 200
        assert response.get_json()["url"] == "https://storage.example/signed"
        get_registry.assert_called_once()
        tracking.assert_called_once()
        tracking.return_value.get_run.assert_called_once_with(run_id)
        if proxied:
            prefix = f"workspaces/{workspace}/" if workspace else ""
            repo.get_download_presigned_url.assert_called_once_with(
                f"{prefix}12/{run_id}/artifacts/model/MLmodel", expiration=30
            )
            proxy.assert_called_once()
            direct.assert_not_called()
        else:
            direct.assert_called_once_with("s3://bucket/artifacts/model")
            proxy.assert_not_called()
            repo.get_download_presigned_url.assert_called_once_with("MLmodel", expiration=30)
        send.assert_not_called()


@pytest.mark.parametrize("root", ["hdfs://internal:8020/artifacts", "ftp://internal/artifacts"])
def test_model_version_runs_source_retains_storage_host_validation(root, enable_serve_artifacts):
    with (
        app.test_request_context(
            query_string={"name": "Model", "version": "1", "path": "MLmodel", "presigned": "true"}
        ),
        mock.patch("mlflow.server.handlers._get_model_registry_store") as registry,
        mock.patch("mlflow.server.handlers._get_tracking_store") as tracking,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as get_repo,
    ):
        registry.return_value.get_model_version_download_uri.return_value = "runs:/run1/model"
        tracking.return_value.get_run.return_value = SimpleNamespace(
            info=SimpleNamespace(artifact_uri=root)
        )
        response = get_model_version_artifact_handler()
    assert response.status_code == 400
    registry.assert_called_once()
    tracking.return_value.get_run.assert_called_once_with("run1")
    get_repo.assert_not_called()


@pytest.mark.parametrize("proxied", [False, True])
@pytest.mark.parametrize("presigned_only", [False, True])
def test_logged_model_presigned_request_never_streams_bytes(
    monkeypatch, enable_serve_artifacts, proxied, presigned_only
):
    from mlflow.store.artifact.artifact_repo import MultipartDownloadMixin

    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", str(presigned_only).lower())
    monkeypatch.setenv("MLFLOW_PRESIGNED_DOWNLOAD_URL_TTL_SECONDS", "30")
    repo = mock.MagicMock(spec=MultipartDownloadMixin)
    repo.get_download_presigned_url.return_value = PresignedDownloadUrlResponse(
        url="https://storage.example/model", headers={}
    )
    root = (
        "mlflow-artifacts:/12/models/m-1/artifacts"
        if proxied
        else "s3://bucket/models/m-1/artifacts"
    )
    with (
        app.test_request_context(
            query_string={"artifact_file_path": "MLmodel", "presigned": "true"}
        ),
        mock.patch("mlflow.server.handlers._get_tracking_store") as tracking,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repository_for_uri", return_value=repo
        ) as direct_repo,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts", return_value=repo
        ) as proxy_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as send_artifact,
    ):
        tracking.return_value.get_logged_model.return_value.artifact_location = root
        response = get_logged_model_artifact_handler("m-1")
    assert response.status_code == 200
    assert response.get_json() == {"url": "https://storage.example/model", "headers": {}}
    tracking.assert_called_once()
    tracking.return_value.get_logged_model.assert_called_once_with("m-1")
    repo.get_download_presigned_url.assert_called_once_with(
        "12/models/m-1/artifacts/MLmodel" if proxied else "MLmodel", expiration=30
    )
    if proxied:
        proxy_repo.assert_called_once()
        direct_repo.assert_not_called()
    else:
        direct_repo.assert_called_once_with(root)
        proxy_repo.assert_not_called()
    send_artifact.assert_not_called()


def test_model_version_presigned_request_cannot_fall_back_to_serving_bytes(monkeypatch):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")
    with (
        app.test_request_context(
            query_string={"name": "MyModel", "version": "1", "path": "MLmodel", "presigned": "true"}
        ),
        mock.patch("mlflow.server.handlers._get_model_registry_store") as registry,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repository_for_uri",
            return_value=mock.Mock(spec=LocalArtifactRepository),
        ) as get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as send_artifact,
    ):
        registry.return_value.get_model_version_download_uri.return_value = "file:///models"
        response = get_model_version_artifact_handler()
    assert response.status_code == 501
    registry.assert_called_once()
    get_repo.assert_called_once_with("file:///models")
    send_artifact.assert_not_called()


@pytest.mark.parametrize(
    ("handler", "args", "method"),
    [
        (get_artifact_handler, (), "GET"),
        (get_model_version_artifact_handler, (), "GET"),
        (get_logged_model_artifact_handler, ("model-1",), "GET"),
        (_download_artifact, ("model.pkl",), "GET"),
        (_upload_artifact, ("model.pkl",), "PUT"),
        (upload_artifact_handler, (), "POST"),
    ],
)
def test_presigned_only_rejects_at_endpoint_boundary(
    monkeypatch, enable_serve_artifacts, handler, args, method
):
    from mlflow.version import VERSION

    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")
    with (
        app.test_request_context(method=method, data=b"artifact bytes"),
        mock.patch("mlflow.server.handlers._get_tracking_store") as tracking_store,
        mock.patch("mlflow.server.handlers._get_model_registry_store") as registry_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo") as run_repo,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as proxy_repo,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as artifact_repo,
    ):
        response = handler(*args)

    assert response.status_code == 403
    body = response.get_json()
    assert body["error_code"] == "PERMISSION_DENIED"
    assert "Upgrade your MLflow client" in body["message"]
    assert VERSION in body["message"]
    assert ("downloaded" if method == "GET" else "uploaded") in body["message"]
    assert body["artifacts_presigned_only"] is True
    assert "reload the page" in body["message"]
    tracking_store.assert_not_called()
    registry_store.assert_not_called()
    run_repo.assert_not_called()
    proxy_repo.assert_not_called()
    artifact_repo.assert_not_called()


def test_create_artifact_file_response_uses_local_path_mimetype_and_artifact_name(tmp_path):
    test_file = tmp_path / "payload.html"
    test_file.write_text("<html><body>ok</body></html>")

    with app.test_request_context(method="GET"):
        response = _create_artifact_file_response(str(test_file), "artifacts/model.txt")

    assert response.mimetype == "text/html"
    assert response.headers["Content-Disposition"] == "attachment; filename=model.txt"


def test_create_artifact_file_response_quotes_token_unsafe_ascii_artifact_name(tmp_path):
    test_file = tmp_path / "payload.html"
    test_file.write_text("<html><body>ok</body></html>")

    with app.test_request_context(method="GET"):
        response = _create_artifact_file_response(str(test_file), "artifacts/my model;a.txt")

    assert response.headers["Content-Disposition"] == 'attachment; filename="my model;a.txt"'


def test_create_temp_artifact_file_response_cleans_up_on_iterator_close(tmp_path, monkeypatch):
    test_file = tmp_path / "payload.txt"
    test_file.write_text("hello")
    cleanup = mock.MagicMock()
    monkeypatch.setitem(app.config, "USE_X_SENDFILE", True)

    with app.test_request_context(method="GET"):
        response = _create_temp_artifact_file_response(
            str(test_file), "artifacts/payload.txt", cleanup
        )
        app_iter = response.get_app_iter(request.environ)

    assert "X-Sendfile" not in response.headers
    assert response.headers["Content-Length"] == "5"
    assert not cleanup.called

    app_iter.close()

    cleanup.assert_called_once()


def test_create_temp_artifact_file_response_supports_range_requests(tmp_path):
    test_file = tmp_path / "payload.txt"
    test_file.write_text("0123456789")
    cleanup = mock.MagicMock()

    with app.test_request_context(method="GET", headers={"Range": "bytes=2-4"}):
        response = _create_temp_artifact_file_response(
            str(test_file), "artifacts/payload.txt", cleanup
        )
        app_iter = response.get_app_iter(request.environ)
        body = b"".join(app_iter)
        if hasattr(app_iter, "close"):
            app_iter.close()

    assert response.status_code == 206
    assert response.headers["Content-Length"] == "3"
    assert response.headers["Content-Range"] == "bytes 2-4/10"
    assert response.headers["Accept-Ranges"] == "bytes"
    assert body == b"234"
    cleanup.assert_called_once()


def test_create_temp_artifact_file_response_rejects_unsatisfiable_range(tmp_path):
    test_file = tmp_path / "payload.txt"
    test_file.write_text("0123456789")
    cleanup = mock.MagicMock()

    with app.test_request_context(method="GET", headers={"Range": "bytes=20-25"}):
        with pytest.raises(RequestedRangeNotSatisfiable, match="Requested Range Not Satisfiable"):
            _create_temp_artifact_file_response(str(test_file), "artifacts/payload.txt", cleanup)

    cleanup.assert_called_once()


def test_create_temp_artifact_file_response_supports_etag_conditionals(tmp_path):
    test_file = tmp_path / "payload.txt"
    test_file.write_text("hello")

    with app.test_request_context(method="GET"):
        response = _create_temp_artifact_file_response(
            str(test_file), "artifacts/payload.txt", lambda: None
        )
        etag = response.headers["ETag"]
        assert response.headers["Cache-Control"] == "no-cache"
        assert "Last-Modified" in response.headers
        app_iter = response.get_app_iter(request.environ)
        if hasattr(app_iter, "close"):
            app_iter.close()

    cleanup = mock.MagicMock()
    with app.test_request_context(method="GET", headers={"If-None-Match": etag}):
        response = _create_temp_artifact_file_response(
            str(test_file), "artifacts/payload.txt", cleanup
        )
        app_iter = response.get_app_iter(request.environ)
        body = b"".join(app_iter)
        if hasattr(app_iter, "close"):
            app_iter.close()

    assert response.status_code == 304
    assert body == b""
    cleanup.assert_called_once()


def test_download_artifact_uses_local_path_fast_path(enable_serve_artifacts, tmp_path):
    artifact_path = "test_model/model.pkl"
    test_data = b"local artifact"
    test_file = tmp_path / "model.pkl"
    test_file.write_bytes(test_data)

    with (
        app.test_request_context(method="GET"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers.tempfile.TemporaryDirectory") as mock_tmp_dir,
    ):
        mock_tmp_dir_instance = mock.MagicMock()
        mock_tmp_dir.return_value = mock_tmp_dir_instance

        mock_artifact_repo = mock.MagicMock()
        mock_artifact_repo.get_local_path.return_value = str(test_file)
        mock_repo.return_value = mock_artifact_repo

        response = _download_artifact(artifact_path)

    response.direct_passthrough = False
    assert response.get_data() == test_data
    assert response.headers["Content-Disposition"] == "attachment; filename=model.pkl"
    mock_artifact_repo.get_local_path.assert_called_once_with(artifact_path)
    mock_artifact_repo.download_artifacts.assert_not_called()
    mock_tmp_dir.assert_not_called()


def test_download_artifact_rejects_proxied_transfer_in_presigned_only_mode(
    enable_serve_artifacts, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")

    with app.test_request_context(method="GET"):
        response = _download_artifact("model.pkl")

    assert response.status_code == 403
    body = response.get_json()
    assert body["error_code"] == "PERMISSION_DENIED"
    assert "Upgrade your MLflow client" in body["message"]


def test_upload_artifact_uses_stream_upload_when_mixin_supported(enable_serve_artifacts):
    artifact_path = "nested/model.pkl"
    test_data = b"streamed artifact"

    with (
        app.test_request_context(
            method="PUT", data=test_data, content_type="application/octet-stream"
        ),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
    ):
        mock_artifact_repo = mock.MagicMock(spec=LocalArtifactRepository)
        mock_repo.return_value = mock_artifact_repo

        response = _upload_artifact(artifact_path)

    mock_artifact_repo.log_artifact_from_stream.assert_called_once()
    args, kwargs = mock_artifact_repo.log_artifact_from_stream.call_args
    assert args[1] == "model.pkl"
    assert kwargs["artifact_path"] == "nested"
    assert response.status_code == 200


def test_upload_artifact_rejects_proxied_transfer_in_presigned_only_mode(
    enable_serve_artifacts, monkeypatch
):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")

    with app.test_request_context(method="PUT", data=b"proxied upload"):
        response = _upload_artifact("model.pkl")

    assert response.status_code == 403
    body = response.get_json()
    assert body["error_code"] == "PERMISSION_DENIED"
    assert "Upgrade your MLflow client" in body["message"]


def test_upload_artifact_falls_back_to_log_artifact_without_mixin(enable_serve_artifacts):
    artifact_path = "nested/model.pkl"
    test_data = b"streamed artifact"

    with (
        app.test_request_context(
            method="PUT", data=test_data, content_type="application/octet-stream"
        ),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
    ):
        mock_artifact_repo = mock.MagicMock(spec=ArtifactRepository)
        mock_repo.return_value = mock_artifact_repo

        response = _upload_artifact(artifact_path)

    mock_artifact_repo.log_artifact.assert_called_once()
    args, kwargs = mock_artifact_repo.log_artifact.call_args
    assert args[0].endswith("model.pkl")
    assert kwargs["artifact_path"] == "nested"
    assert response.status_code == 200


@pytest.mark.parametrize(
    ("handler", "method"),
    [(_upload_artifact, "PUT"), (_delete_artifact_mlflow_artifacts, "DELETE")],
)
@pytest.mark.parametrize(
    "path",
    ["skills/private/token/SKILL.md", "%2e/workspaces/team-a/skills/private/token/SKILL.md"],
)
def test_skill_content_cannot_be_mutated_through_flask_artifact_handlers(
    enable_serve_artifacts, handler, method, path
):
    with (
        app.test_request_context(method=method, data=b"changed"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as get_repo,
    ):
        response = handler(path)
    assert response.status_code == 403
    get_repo.assert_not_called()


@pytest.mark.parametrize("enable_workspaces", [False, True])
@pytest.mark.parametrize("path", [".", "%2E", "./", "./."])
def test_delete_artifact_mlflow_artifacts_rejects_artifact_root(
    enable_serve_artifacts, monkeypatch, enable_workspaces, path
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, str(enable_workspaces).lower())
    with (
        app.test_request_context(method="DELETE"),
        WorkspaceContext(DEFAULT_WORKSPACE_NAME),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as get_repo,
    ):
        response = _delete_artifact_mlflow_artifacts(path)
    assert response.status_code == 400
    assert (
        json.loads(response.get_data())["message"]
        == "Cannot delete the artifact root or a workspace root."
    )
    get_repo.assert_not_called()


@pytest.mark.parametrize("path", ["workspaces", "./workspaces/", "Workspaces", "workspaces/team-a"])
def test_delete_artifact_mlflow_artifacts_rejects_workspaces_dir_without_workspaces(
    enable_serve_artifacts, monkeypatch, path
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    with (
        app.test_request_context(method="DELETE"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as get_repo,
    ):
        response = _delete_artifact_mlflow_artifacts(path)
    assert response.status_code == 400
    assert (
        json.loads(response.get_data())["message"]
        == "Cannot delete the artifact root or a workspace root."
    )
    get_repo.assert_not_called()


@pytest.mark.parametrize("path", [".", "./", "workspaces/team-a", "./workspaces/team-a/."])
def test_delete_artifact_mlflow_artifacts_rejects_workspace_root(
    enable_serve_artifacts, monkeypatch, path
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    with (
        app.test_request_context(method="DELETE"),
        WorkspaceContext("team-a"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as get_repo,
    ):
        response = _delete_artifact_mlflow_artifacts(path)
    assert response.status_code == 400
    assert (
        json.loads(response.get_data())["message"]
        == "Cannot delete the artifact root or a workspace root."
    )
    get_repo.assert_not_called()


@pytest.mark.parametrize(
    "handler",
    [
        _create_multipart_upload_artifact,
        _complete_multipart_upload_artifact,
        _abort_multipart_upload_artifact,
    ],
)
def test_skill_content_cannot_be_mutated_through_multipart_artifact_handlers(
    enable_serve_artifacts, handler
):
    with app.test_request_context(method="POST"):
        response = handler("skills/private/token")
    assert response.status_code == 403


_MULTIPART_UPLOAD_HANDLER_CASES = [
    (_create_multipart_upload_artifact, "create_multipart_upload", {"num_parts": 1}),
    (
        _complete_multipart_upload_artifact,
        "complete_multipart_upload",
        {"upload_id": "upload", "parts": [{"part_number": 1, "etag": "etag"}]},
    ),
    (_abort_multipart_upload_artifact, "abort_multipart_upload", {"upload_id": "upload"}),
]


@pytest.mark.parametrize(
    ("handler", "repo_method", "request_fields"), _MULTIPART_UPLOAD_HANDLER_CASES
)
@pytest.mark.parametrize(
    "path",
    [
        "model.bin",
        "src/model.bin",
        "/tmp/src/model.bin",
        "C:\\Users\\me\\model.bin",
        # A separator that arrives percent-encoded is only visible after decoding.
        "src%2Fmodel.bin",
    ],
)
def test_multipart_upload_handlers_pass_basename_of_path_to_repo(
    enable_serve_artifacts, handler, repo_method, request_fields, path
):
    repo = mock.MagicMock()
    repo.create_multipart_upload.return_value = CreateMultipartUploadResponse(
        upload_id="upload", credentials=[]
    )
    with (
        app.test_request_context(method="POST", json={"path": path, **request_fields}),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts", return_value=repo
        ) as get_repo,
        mock.patch("mlflow.server.handlers._validate_support_multipart_upload") as validate,
        mock.patch(
            "mlflow.server.handlers._reject_skill_artifact_mutation", wraps=lambda _: None
        ) as reject_skill_mutation,
    ):
        response = handler("0/run/artifacts")

    assert response.status_code == 200
    get_repo.assert_called_once()
    validate.assert_called_once_with(repo)
    getattr(repo, repo_method).assert_called_once()
    assert getattr(repo, repo_method).call_args.args[0] == "model.bin"
    # The skill guard must evaluate the key that is actually written.
    assert reject_skill_mutation.call_args_list[-1].args == ("0/run/artifacts/model.bin",)


@pytest.mark.parametrize(
    ("handler", "repo_method", "request_fields"), _MULTIPART_UPLOAD_HANDLER_CASES
)
@pytest.mark.parametrize(
    "path",
    [
        "src/",
        "/tmp/src/",
        "C:\\src\\",
        "/tmp/..",
        "src/%2E%2E",
        ".",
        "/tmp/src/.",
        "%2E",
        "src%2F",
        # An encoded backslash or drive colon is not a separator for the validator on POSIX,
        # but the final basename still reduces these to `..`.
        "src%5C..",
        "C%3A..",
    ],
)
def test_multipart_upload_handlers_reject_invalid_file_name(
    enable_serve_artifacts, handler, repo_method, request_fields, path
):
    with (
        app.test_request_context(method="POST", json={"path": path, **request_fields}),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as get_repo,
    ):
        response = handler("0/run/artifacts")

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert json_response["message"] == "Invalid path"
    get_repo.assert_not_called()


def test_create_multipart_upload_with_unsupported_checksum_returns_generic_error(
    enable_serve_artifacts, monkeypatch, caplog
):
    monkeypatch.setenv("MLFLOW_S3_UPLOAD_EXTRA_ARGS", '{"ChecksumAlgorithm": "SHA256"}')
    with (
        app.test_request_context(method="POST"),
        mock.patch(
            "mlflow.server.handlers._get_request_message",
            return_value=SimpleNamespace(path="model.pkl", num_parts=1),
        ) as get_message,
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=S3ArtifactRepository("s3://bucket/root"),
        ) as get_repo,
    ):
        response = _create_multipart_upload_artifact("run/artifacts")

    assert response.status_code == 501
    body = json.loads(response.get_data())
    assert body["error_code"] == "NOT_IMPLEMENTED"
    assert body["message"] == "Presigned artifact transfers are unavailable."
    assert "ChecksumAlgorithm" not in response.get_data(as_text=True)
    assert "ChecksumAlgorithm" in caplog.text
    assert "SHA256" not in caplog.text
    get_message.assert_called_once()
    get_repo.assert_called_once()


def test_download_artifact_streams_in_chunks(enable_serve_artifacts, tmp_path):
    # Create a test file with binary data larger than the chunk size (2MB + 1000 bytes)
    test_file_size = ARTIFACT_STREAM_CHUNK_SIZE * 2 + 1000
    test_data = b"x" * test_file_size

    artifact_path = "test_model/model.pkl"
    test_file = tmp_path / "model.pkl"
    test_file.write_bytes(test_data)

    with (
        app.test_request_context(method="GET"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers.tempfile.TemporaryDirectory") as mock_tmp_dir,
    ):
        # Setup mocks
        mock_tmp_dir_instance = mock.MagicMock()
        mock_tmp_dir_instance.name = str(tmp_path)
        mock_tmp_dir.return_value = mock_tmp_dir_instance

        mock_artifact_repo = mock.MagicMock()
        mock_artifact_repo.get_local_path.return_value = None
        mock_artifact_repo.download_artifacts.return_value = str(test_file)
        mock_repo.return_value = mock_artifact_repo

        # Call the function and capture the response
        response = _download_artifact(artifact_path)

        # Extract chunks from the response by iterating over its data
        response_chunks = list(response.response)

        # Verify that data was streamed in chunks, not line by line
        # For a 2MB+ binary file, line-by-line would produce many small chunks
        # Chunk-based streaming should produce exactly 3 chunks (2*1MB + 1000 bytes)
        assert len(response_chunks) == 3, f"Expected 3 chunks, got {len(response_chunks)}"

        # Verify chunk sizes
        assert len(response_chunks[0]) == ARTIFACT_STREAM_CHUNK_SIZE
        assert len(response_chunks[1]) == ARTIFACT_STREAM_CHUNK_SIZE
        assert len(response_chunks[2]) == 1000

        # Verify that all data is correctly streamed
        streamed_data = b"".join(response_chunks)
        assert streamed_data == test_data
        mock_artifact_repo.get_local_path.assert_called_once_with(artifact_path)
        mock_artifact_repo.download_artifacts.assert_called_once_with(artifact_path, str(tmp_path))


def test_download_artifact_cleans_up_tmp_dir_when_download_fails(enable_serve_artifacts, tmp_path):
    artifact_path = "test_model/model.pkl"

    with (
        app.test_request_context(method="GET"),
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers.tempfile.TemporaryDirectory") as mock_tmp_dir,
    ):
        mock_tmp_dir_instance = mock.MagicMock()
        mock_tmp_dir_instance.name = str(tmp_path)
        mock_tmp_dir.return_value = mock_tmp_dir_instance

        mock_artifact_repo = mock.MagicMock()
        mock_artifact_repo.get_local_path.return_value = None
        mock_artifact_repo.download_artifacts.side_effect = RuntimeError("boom")
        mock_repo.return_value = mock_artifact_repo

        with pytest.raises(RuntimeError, match="boom"):
            _download_artifact(artifact_path)

    mock_artifact_repo.get_local_path.assert_called_once_with(artifact_path)
    mock_artifact_repo.download_artifacts.assert_called_once_with(artifact_path, str(tmp_path))
    mock_tmp_dir_instance.cleanup.assert_called_once()


def test_download_artifact_returns_404_for_missing_azure_blob(enable_serve_artifacts):
    ResourceNotFoundError = pytest.importorskip("azure.core.exceptions").ResourceNotFoundError

    artifact_repo = AzureBlobArtifactRepository(
        "wasbs://container@account.blob.core.windows.net/root",
        client=mock.MagicMock(),
    )
    artifact_repo.client.get_container_client().walk_blobs.return_value = []
    artifact_repo.client.get_container_client().download_blob.side_effect = ResourceNotFoundError(
        "Operation returned an invalid status: BlobNotFound"
    )

    with (
        app.test_request_context(method="GET"),
        mock.patch(
            "mlflow.server.handlers._get_artifact_repo_mlflow_artifacts",
            return_value=artifact_repo,
        ),
    ):
        response = _download_artifact("missing.txt")
    artifact_repo.thread_pool.shutdown()

    assert response.status_code == 404
    assert json.loads(response.get_data())["error_code"] == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


@pytest.mark.parametrize(
    ("file_path", "expected_simple", "expected_quoted"),
    [
        # No-extension fully-CJK filename: NFKD normalization strips every
        # character, so the helper must fall back to a safe non-empty
        # ``filename=`` value rather than emitting ``filename=;``.
        ("日本語", "download", "%E6%97%A5%E6%9C%AC%E8%AA%9E"),
        ("Tribeč_mountains.html", "Tribec_mountains.html", "Tribe%C4%8D_mountains.html"),
        (
            "time_series_eeeúaaa_aaaaaal_39.html",
            "time_series_eeeuaaa_aaaaaal_39.html",
            "time_series_eee%C3%BAaaa_aaaaaal_39.html",
        ),
        ("日本語.txt", ".txt", "%E6%97%A5%E6%9C%AC%E8%AA%9E.txt"),
    ],
)
def test_response_with_file_attachment_headers_encodes_non_ascii_filename(
    file_path, expected_simple, expected_quoted
):
    with app.test_request_context():
        response = _response_with_file_attachment_headers(file_path, Response())

    header = response.headers["Content-Disposition"]
    # The Content-Disposition header value must be ASCII-encodable so that
    # WSGI/ASGI adapters (e.g., starlette's WSGIMiddleware) can serialize
    # the response without raising UnicodeEncodeError. See GH-23208.
    header.encode("ascii")
    assert header == f"attachment; filename={expected_simple}; filename*=UTF-8''{expected_quoted}"


@pytest.mark.parametrize(
    ("filename", "expected_header"),
    [
        ("model.pkl", "attachment; filename=model.pkl"),
        ("my model;a.txt", 'attachment; filename="my model;a.txt"'),
    ],
)
def test_response_with_file_attachment_headers_ascii_filename_preserves_werkzeug_quoting(
    filename, expected_header
):
    with app.test_request_context():
        response = _response_with_file_attachment_headers(filename, Response())

    assert response.headers["Content-Disposition"] == expected_header


@pytest.mark.parametrize(
    ("filename", "expected_simple", "expected_quoted"),
    [
        # See sibling unit test for why this empty-fallback case leads.
        ("日本語", "download", "%E6%97%A5%E6%9C%AC%E8%AA%9E"),
        ("Tribeč_mountains.html", "Tribec_mountains.html", "Tribe%C4%8D_mountains.html"),
        (
            "time_series_eeeúaaa_aaaaaal_39.html",
            "time_series_eeeuaaa_aaaaaal_39.html",
            "time_series_eee%C3%BAaaa_aaaaaal_39.html",
        ),
        ("日本語.txt", ".txt", "%E6%97%A5%E6%9C%AC%E8%AA%9E.txt"),
    ],
)
def test_download_artifact_endpoint_non_ascii_filename(
    enable_serve_artifacts, monkeypatch, tmp_path, filename, expected_simple, expected_quoted
):
    # End-to-end coverage for the `_download_artifact` HTTP path. Exercises the
    # full `/api/2.0/mlflow-artifacts/artifacts/<artifact_path>` route to guard
    # against regressions where the WSGI/ASGI adapter serializes the
    # `Content-Disposition` header and rejects raw non-ASCII bytes. See GH-23208.
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    file_contents = b"hello from " + filename.encode("utf-8")
    (artifact_root / filename).write_bytes(file_contents)

    # ``.as_uri()`` not ``str()``: on Windows ``str(WindowsPath)`` is ``C:\...``
    # which mlflow's artifact registry parses as scheme=``C`` and 500s.
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, artifact_root.as_uri())
    monkeypatch.setattr("mlflow.server.handlers._artifact_repo", None)

    quoted_path = urllib.parse.quote(filename)
    with app.test_client() as c:
        response = c.get(f"/api/2.0/mlflow-artifacts/artifacts/{quoted_path}")

    assert response.status_code == 200
    assert response.get_data() == file_contents

    header = response.headers["Content-Disposition"]
    header.encode("ascii")
    assert header == f"attachment; filename={expected_simple}; filename*=UTF-8''{expected_quoted}"


def test_create_prompt_optimization_job(mock_tracking_store):
    mock_job_entity = JobEntity(
        job_id="job-123",
        creation_time=1234567890,
        job_name="optimize_prompts",
        params='{"run_id": "run-456"}',
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890,
        status_details=None,
    )

    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-456"
    mock_tracking_store.create_run.return_value = mock_run

    mock_dataset = mock.MagicMock()
    mock_dataset._to_mlflow_entity.return_value = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=mock_job_entity),
        mock.patch("mlflow.server.handlers._get_user", return_value="test_user"),
        mock.patch(
            "mlflow.genai.datasets.get_dataset", return_value=mock_dataset
        ) as mock_get_dataset,
    ):
        with app.test_request_context(
            method="POST",
            json={
                "experiment_id": "exp-123",
                "source_prompt_uri": "prompts:/my-prompt/1",
                "config": {
                    "optimizer_type": OPTIMIZER_TYPE_GEPA,
                    "dataset_id": "dataset-123",
                    "scorers": ["Correctness", "Safety"],
                    "optimizer_config_json": '{"reflection_model": "openai:/gpt-4"}',
                },
                "tags": [{"key": "env", "value": "test"}],
            },
        ):
            response = _create_prompt_optimization_job()

        mock_get_dataset.assert_called_once_with(dataset_id="dataset-123")

    mock_tracking_store.create_run.assert_called_once()
    call_kwargs = mock_tracking_store.create_run.call_args[1]
    assert call_kwargs["experiment_id"] == "exp-123"
    assert call_kwargs["user_id"] == "test_user"

    mock_tracking_store.log_batch.assert_called_once()
    logged_params = mock_tracking_store.log_batch.call_args[1]["params"]
    param_dict = {p.key: p.value for p in logged_params}
    assert param_dict["source_prompt_uri"] == "prompts:/my-prompt/1"
    assert param_dict["optimizer_type"] == "gepa"
    assert param_dict["dataset_id"] == "dataset-123"
    assert param_dict["scorer_names"] == '["Correctness", "Safety"]'

    response_data = json.loads(response.get_data())
    assert response_data["job"]["job_id"] == "job-123"
    assert response_data["job"]["run_id"] == "run-456"
    assert response_data["job"]["state"]["status"] == "JOB_STATUS_PENDING"
    assert response_data["job"]["experiment_id"] == "exp-123"
    assert response_data["job"]["source_prompt_uri"] == "prompts:/my-prompt/1"


def test_create_prompt_optimization_job_zero_shot(mock_tracking_store):
    mock_job_entity = JobEntity(
        job_id="job-999",
        creation_time=1234567890,
        job_name="optimize_prompts",
        params='{"run_id": "run-999"}',
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890,
        status_details=None,
    )

    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-999"
    mock_tracking_store.create_run.return_value = mock_run

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=mock_job_entity),
        mock.patch("mlflow.server.handlers._get_user", return_value="test_user"),
    ):
        with app.test_request_context(
            method="POST",
            json={
                "experiment_id": "exp-123",
                "source_prompt_uri": "prompts:/my-prompt/1",
                "config": {
                    "optimizer_type": OPTIMIZER_TYPE_METAPROMPT,
                    "scorers": [],  # Empty scorers for zero-shot
                    # No dataset_id - zero-shot optimization
                },
            },
        ):
            response = _create_prompt_optimization_job()

    response_data = json.loads(response.get_data())
    assert response_data["job"]["job_id"] == "job-999"
    assert response_data["job"]["run_id"] == "run-999"
    assert response_data["job"]["state"]["status"] == "JOB_STATUS_PENDING"

    mock_tracking_store.log_batch.assert_called_once()
    logged_params = mock_tracking_store.log_batch.call_args[1]["params"]
    param_dict = {p.key: p.value for p in logged_params}
    assert param_dict["dataset_id"] == ""  # Empty string for None
    assert param_dict["scorer_names"] == "[]"  # Empty list


@pytest.fixture
def optimization_store(tmp_path, db_uri, monkeypatch):
    store = SqlAlchemyStore(db_uri, str(tmp_path / "artifacts"))
    mlflow.set_tracking_uri(db_uri)
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setattr(mlflow.server.handlers, "_job_store", None)
    with mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store):
        yield store


def _submit_optimization_job(store, dataset_id=None):
    """Submit a prompt optimization job and return the response with the run it created."""
    experiment_id = store.create_experiment("optimization")
    config = {"optimizer_type": "OPTIMIZER_TYPE_METAPROMPT"}
    if dataset_id:
        config["dataset_id"] = dataset_id
    with app.test_client() as client:
        response = client.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs",
            json={
                "experiment_id": experiment_id,
                "source_prompt_uri": "prompts:/my-prompt/1",
                "config": config,
            },
        )
    [run] = store.search_runs([experiment_id], "", ViewType.ALL)
    return response, run


def test_create_prompt_optimization_job_fails_run_when_dataset_is_missing(optimization_store):
    response, run = _submit_optimization_job(optimization_store, dataset_id="d-missing")
    assert response.status_code == 404
    assert "d-missing" in response.get_json()["message"]
    assert run.info.status == RunStatus.to_string(RunStatus.FAILED)
    assert run.info.end_time is not None


def test_create_prompt_optimization_job_fails_run_when_job_is_not_submitted(
    optimization_store, monkeypatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "false")
    response, run = _submit_optimization_job(optimization_store)
    assert response.status_code == 500
    assert "MLFLOW_SERVER_ENABLE_JOB_EXECUTION" in response.get_json()["message"]
    assert run.info.status == RunStatus.to_string(RunStatus.FAILED)
    assert run.info.end_time is not None


def test_create_prompt_optimization_job_keeps_original_error_when_run_update_fails(
    optimization_store,
):
    with (
        mock.patch("mlflow.server.jobs.submit_job", side_effect=MlflowException("submit failed")),
        mock.patch.object(
            optimization_store, "update_run_info", side_effect=MlflowException("update failed")
        ) as mock_update,
    ):
        response, _ = _submit_optimization_job(optimization_store)
    mock_update.assert_called_once()
    assert response.status_code == 500
    assert response.get_json()["message"] == "submit failed"


@pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows")
def test_create_prompt_optimization_job_fails_run_without_job_store(
    optimization_store, tmp_path, monkeypatch
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, tmp_path.joinpath("files").as_uri())
    response, run = _submit_optimization_job(optimization_store)
    assert response.status_code == 500
    assert "requires a database backend store URI" in response.get_json()["message"]
    assert run.info.status == RunStatus.to_string(RunStatus.FAILED)


@pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows")
@pytest.mark.parametrize(
    ("worker_finishes_first", "clock_steps_back"), [(True, False), (False, False), (True, True)]
)
def test_create_prompt_optimization_job_leaves_run_to_saved_job_when_enqueue_fails(
    optimization_store, worker_finishes_first, clock_steps_back, monkeypatch
):
    if clock_steps_back:
        # The job then has an earlier creation time than its run's start time.
        monkeypatch.setattr("mlflow.store.jobs.sqlalchemy_store.get_current_time_millis", lambda: 1)
    job_store = mlflow.server.handlers._get_job_store()

    def submit_task(job_id, workspace, job_name, params, *args):
        if worker_finishes_first:
            job_store.start_job(job_id)
            optimization_store.update_run_info(params["run_id"], RunStatus.FINISHED, 123, None)
            job_store.finish_job(job_id, "{}")
        raise MlflowException("queue timed out")

    with mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance") as mock_huey:
        mock_huey.return_value.submit_task.side_effect = submit_task
        response, run = _submit_optimization_job(optimization_store)

    mock_huey.return_value.submit_task.assert_called_once()
    assert response.status_code == 500
    assert response.get_json()["message"] == "queue timed out"
    [job] = job_store.list_jobs()
    assert (job.creation_time < run.info.start_time) == clock_steps_back
    if worker_finishes_first:
        assert job.status == JobStatus.SUCCEEDED
        assert run.info.status == RunStatus.to_string(RunStatus.FINISHED)
        assert run.info.end_time == 123
    else:
        assert job.status == JobStatus.PENDING
        assert run.info.status == RunStatus.to_string(RunStatus.RUNNING)
        assert run.info.end_time is None


def test_create_prompt_optimization_job_leaves_run_when_job_lookup_fails(optimization_store):
    job_store = mlflow.server.handlers._get_job_store()
    with (
        mock.patch("mlflow.server.jobs.submit_job", side_effect=MlflowException("submit failed")),
        mock.patch.object(
            job_store, "list_jobs", side_effect=MlflowException("lookup failed")
        ) as mock_list,
    ):
        response, run = _submit_optimization_job(optimization_store)
    mock_list.assert_called_once()
    assert response.get_json()["message"] == "submit failed"
    assert run.info.status == RunStatus.to_string(RunStatus.RUNNING)


def test_create_prompt_optimization_job_leaves_run_running_when_job_is_submitted(
    optimization_store,
):
    job = mock.MagicMock(job_id="job-1", creation_time=1234567890)
    with mock.patch("mlflow.server.jobs.submit_job", return_value=job) as mock_submit:
        response, run = _submit_optimization_job(optimization_store)
    mock_submit.assert_called_once()
    assert response.status_code == 200
    assert response.get_json()["job"]["run_id"] == run.info.run_id
    assert run.info.status == RunStatus.to_string(RunStatus.RUNNING)
    assert run.info.end_time is None


def test_create_prompt_optimization_job_missing_prompt_uri(mock_tracking_store):
    with app.test_request_context(
        method="POST",
        json={
            "experiment_id": "exp-123",
            "config": {
                "optimizer_type": 1,
                "dataset_id": "dataset-123",
                "scorers": ["Correctness"],
            },
        },
    ):
        response = _create_prompt_optimization_job()
        assert response.status_code == 400
        json_response = json.loads(response.get_data())
        assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
        assert "source_prompt_uri" in json_response["message"]


def test_create_prompt_optimization_job_unspecified_optimizer_type(mock_tracking_store):
    with app.test_request_context(
        method="POST",
        json={
            "experiment_id": "exp-123",
            "source_prompt_uri": "prompts:/my-prompt/1",
            "config": {
                "optimizer_type": OPTIMIZER_TYPE_UNSPECIFIED,
                "dataset_id": "dataset-123",
                "scorers": ["Correctness"],
            },
        },
    ):
        response = _create_prompt_optimization_job()
        assert response.status_code == 400
        json_response = json.loads(response.get_data())
        assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
        assert "optimizer_type is required" in json_response["message"]


def test_create_prompt_optimization_job_invalid_optimizer_config_json(mock_tracking_store):
    with app.test_request_context(
        method="POST",
        json={
            "experiment_id": "exp-123",
            "source_prompt_uri": "prompts:/my-prompt/1",
            "config": {
                "optimizer_type": 1,
                "dataset_id": "dataset-123",
                "scorers": ["Correctness"],
                "optimizer_config_json": "invalid json {",
            },
        },
    ):
        response = _create_prompt_optimization_job()
        assert response.status_code == 400
        json_response = json.loads(response.get_data())
        assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
        assert "Invalid JSON in optimizer_config_json" in json_response["message"]


@pytest.mark.parametrize(
    ("optimizer_type", "optimizer_config"),
    [
        (
            OPTIMIZER_TYPE_METAPROMPT,
            {"reflection_model": "openai:/gpt-4o", "lm_kwargs": {"api_base": "http://h:1/v1"}},
        ),
        (
            OPTIMIZER_TYPE_GEPA,
            {
                "reflection_model": "openai:/gpt-4o",
                "gepa_kwargs": {"reflection_lm_kwargs": {"base_url": "http://h:1/v1"}},
            },
        ),
    ],
)
def test_create_prompt_optimization_job_rejects_unsupported_llm_options(
    mock_tracking_store, optimizer_type, optimizer_config
):
    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_request_context(
            method="POST",
            json={
                "experiment_id": "exp-123",
                "source_prompt_uri": "prompts:/my-prompt/1",
                "config": {
                    "optimizer_type": optimizer_type,
                    "optimizer_config_json": json.dumps(optimizer_config),
                },
            },
        ),
    ):
        response = _create_prompt_optimization_job()

    assert response.status_code == 400
    json_response = json.loads(response.get_data())
    assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
    assert "does not support" in json_response["message"]
    mock_tracking_store.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_create_prompt_optimization_job_rejects_url_reflection_model(mock_tracking_store):
    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_request_context(
            method="POST",
            json={
                "experiment_id": "exp-123",
                "source_prompt_uri": "prompts:/my-prompt/1",
                "config": {
                    "optimizer_type": OPTIMIZER_TYPE_METAPROMPT,
                    "optimizer_config_json": json.dumps({
                        "reflection_model": "oobabooga:/http://127.0.0.1/x"
                    }),
                },
            },
        ),
    ):
        response = _create_prompt_optimization_job()

    assert response.status_code == 400
    message = json.loads(response.get_data())["message"]
    assert "'reflection_model' must be a model name, not a URL" in message
    mock_tracking_store.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_create_prompt_optimization_job_missing_experiment_id(mock_tracking_store):
    with app.test_request_context(
        method="POST",
        json={
            "experiment_id": "",  # Empty experiment_id
            "source_prompt_uri": "prompts:/my-prompt/1",
            "config": {
                "optimizer_type": 1,
                "dataset_id": "dataset-123",
                "scorers": ["Correctness"],
            },
        },
    ):
        response = _create_prompt_optimization_job()
        assert response.status_code == 400
        json_response = json.loads(response.get_data())
        assert json_response["error_code"] == ErrorCode.Name(INVALID_PARAMETER_VALUE)
        assert "experiment_id is required" in json_response["message"]


def test_cancel_prompt_optimization_job():
    mock_job_entity = JobEntity(
        job_id="job-123",
        creation_time=1234567890,
        job_name="optimize_prompts",
        params=(
            '{"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1", '
            '"run_id": "run-456"}'
        ),
        timeout=None,
        status=JobStatus.CANCELED,
        result=None,
        retry_count=0,
        last_update_time=1234567890,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.cancel_job", return_value=mock_job_entity),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        mock_tracking_store = mock.Mock()
        mock_store.return_value = mock_tracking_store
        with app.test_request_context(method="POST"):
            response = _cancel_prompt_optimization_job("job-123")

        # Verify that the underlying run was terminated
        mock_tracking_store.update_run_info.assert_called_once()
        call_args = mock_tracking_store.update_run_info.call_args
        assert call_args.kwargs["run_id"] == "run-456"
        assert call_args.kwargs["run_status"] == RunStatus.KILLED
        assert call_args.kwargs["run_name"] is None
        assert "end_time" in call_args.kwargs

    response_data = json.loads(response.get_data())
    assert response_data["job"]["job_id"] == "job-123"
    assert response_data["job"]["state"]["status"] == "JOB_STATUS_CANCELED"
    assert response_data["job"]["experiment_id"] == "exp-123"
    assert response_data["job"]["source_prompt_uri"] == "prompts:/my-prompt/1"
    assert response_data["job"]["run_id"] == "run-456"


def test_get_prompt_optimization_job_pending(mock_tracking_store):
    mock_job = _create_mock_job(status_name="PENDING")

    mock_run = _create_mock_run(
        params={
            "source_prompt_uri": "prompts:/my-prompt/1",
            "optimizer_type": "gepa",
            "dataset_id": "dataset-789",
            "scorer_names": '["Correctness"]',
        }
    )
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            assert "job" in data
            job = data["job"]
            assert job["job_id"] == "job-123"
            assert job["run_id"] == "run-456"
            assert job["experiment_id"] == "exp-123"
            assert job["source_prompt_uri"] == "prompts:/my-prompt/1"
            assert job["state"]["status"] == "JOB_STATUS_PENDING"


def test_get_prompt_optimization_job_succeeded_with_result(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="SUCCEEDED",
        result={"optimized_prompt_uri": "prompts:/my-prompt/2"},
    )

    mock_run = _create_mock_run(
        params={
            "source_prompt_uri": "prompts:/my-prompt/1",
            "optimizer_type": "gepa",
            "dataset_id": "dataset-789",
            "scorer_names": '["Correctness", "Safety"]',
        },
        metrics={
            "initial_eval_score.Correctness": 0.65,
            "initial_eval_score.Safety": 0.80,
            "final_eval_score.Correctness": 0.89,
            "final_eval_score.Safety": 0.95,
        },
    )
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            assert job["state"]["status"] == "JOB_STATUS_COMPLETED"
            assert job["optimized_prompt_uri"] == "prompts:/my-prompt/2"
            # Verify metrics are populated from the run
            assert job["initial_eval_scores"]["Correctness"] == 0.65
            assert job["initial_eval_scores"]["Safety"] == 0.80
            assert job["final_eval_scores"]["Correctness"] == 0.89
            assert job["final_eval_scores"]["Safety"] == 0.95


def test_get_prompt_optimization_job_succeeded_run_fetch_fails(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="SUCCEEDED",
        result={"optimized_prompt_uri": "prompts:/my-prompt/2"},
    )

    # Simulate run fetch failing (e.g., run not found)
    mock_tracking_store.get_run.side_effect = Exception("Run not found")

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            assert job["state"]["status"] == "JOB_STATUS_COMPLETED"
            assert job["optimized_prompt_uri"] == "prompts:/my-prompt/2"
            # Metrics should not be present when run fetch fails
            assert "initial_eval_scores" not in job or job["initial_eval_scores"] == {}


def test_get_prompt_optimization_job_failed_with_error(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="FAILED",
        result="Optimization failed: Invalid scorer",
    )

    mock_run = _create_mock_run()
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            assert job["state"]["status"] == "JOB_STATUS_FAILED"
            assert "Optimization failed" in job["state"]["error_message"]


def test_get_prompt_optimization_job_timeout_uses_error_message(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="TIMEOUT",
        error_message="Job execution timed out.",
    )

    mock_run = _create_mock_run()
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            assert job["state"]["status"] == "JOB_STATUS_FAILED"
            assert job["state"]["error_message"] == "Job execution timed out."


def test_get_prompt_optimization_job_without_run_id(mock_tracking_store):
    mock_job = _create_mock_job(
        params={"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1"}
    )

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200
            data = response.get_json()
            job = data["job"]
            assert job["job_id"] == "job-123"
            assert job["experiment_id"] == "exp-123"
            assert "run_id" not in job  # run_id is not set


def test_get_prompt_optimization_job_with_progress(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={
            "experiment_id": "exp-123",
            "prompt_uri": "prompts:/my-prompt/1",
            "run_id": "run-456",
            "optimizer_config": {"max_metric_calls": 200, "reflection_model": "openai:/gpt-4o"},
        },
    )

    mock_run = _create_mock_run(
        params={
            "source_prompt_uri": "prompts:/my-prompt/1",
            "optimizer_type": "gepa",
        },
        metrics={
            "total_metric_calls": 86,
            "eval_score": 0.75,
        },
    )
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            assert job["state"]["status"] == "JOB_STATUS_IN_PROGRESS"
            # Progress should be 86 / 200 = 0.43
            assert job["state"]["metadata"]["progress"] == "0.43"


def test_get_prompt_optimization_job_includes_structured_progress_fields(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1"},
        status_message="Scoring traces",
        progress={
            "phase": "scoring",
            "completed": 42,
            "total": 100,
            "unit": "traces",
        },
        progress_updated_at=1234567894321,
    )

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            state = data["job"]["state"]
            assert state["status"] == "JOB_STATUS_IN_PROGRESS"
            assert state["status_message"] == "Scoring traces"
            assert state["progress"] == {
                "phase": "scoring",
                "completed": 42,
                "total": 100,
                "unit": "traces",
            }
            assert state["progress_updated_at"] == 1234567894321


def test_get_prompt_optimization_job_preserves_empty_string_progress_fields(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1"},
        status_message="",
        progress={"phase": "", "unit": ""},
        progress_updated_at=1234567894321,
    )

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            state = data["job"]["state"]
            assert state["status"] == "JOB_STATUS_IN_PROGRESS"
            assert state["status_message"] == ""
            assert state["progress"] == {"phase": "", "unit": ""}
            assert state["progress_updated_at"] == 1234567894321


def test_get_prompt_optimization_job_omits_empty_progress_payload(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1"},
        status_message="Scoring traces",
        progress={},
        progress_updated_at=1234567894321,
    )

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            state = data["job"]["state"]
            assert state["status"] == "JOB_STATUS_IN_PROGRESS"
            assert state["status_message"] == "Scoring traces"
            assert "progress" not in state
            assert state["progress_updated_at"] == 1234567894321


def test_get_prompt_optimization_job_progress_capped_at_one(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={
            "experiment_id": "exp-123",
            "prompt_uri": "prompts:/my-prompt/1",
            "run_id": "run-456",
            "optimizer_config": {"max_metric_calls": 100, "reflection_model": "openai:/gpt-4o"},
        },
    )

    mock_run = _create_mock_run(
        metrics={
            "total_metric_calls": 150,  # Exceeds max_metric_calls
        },
    )
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            # Progress should be capped at 1.0, not 1.5
            assert job["state"]["metadata"]["progress"] == "1.0"


def test_get_prompt_optimization_job_no_progress_without_max_metric_calls(mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="RUNNING",
        params={
            "experiment_id": "exp-123",
            "prompt_uri": "prompts:/my-prompt/1",
            "run_id": "run-456",
            "optimizer_config": {"reflection_model": "openai:/gpt-4o"},
        },
    )

    mock_run = _create_mock_run(
        metrics={
            "total_metric_calls": 50,
        },
    )
    mock_tracking_store.get_run.return_value = mock_run

    with mock.patch("mlflow.server.jobs.get_job", return_value=mock_job):
        with app.test_client() as c:
            response = c.get("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
            assert response.status_code == 200

            data = response.get_json()
            job = data["job"]
            # Progress should NOT be set when max_metric_calls is not configured
            assert "progress" not in job["state"].get("status_details", {})


def test_search_prompt_optimization_jobs_returns_multiple_jobs(mock_job_store):
    mock_jobs = [
        _create_mock_job(
            job_id="job-1",
            status_name="SUCCEEDED",
            result={"optimized_prompt_uri": "prompts:/opt/1"},
        ),
        _create_mock_job(job_id="job-2", status_name="RUNNING"),
        _create_mock_job(job_id="job-3", status_name="PENDING"),
    ]
    mock_job_store.list_jobs.return_value = iter(mock_jobs)

    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs/search",
            json={"experiment_id": "exp-123"},
        )
        assert response.status_code == 200

        data = response.get_json()
        assert "jobs" in data
        assert len(data["jobs"]) == 3

        job_ids = [job["job_id"] for job in data["jobs"]]
        assert "job-1" in job_ids
        assert "job-2" in job_ids
        assert "job-3" in job_ids

    mock_job_store.list_jobs.assert_called_once_with(
        job_name="optimize_prompts",
        params={"experiment_id": "exp-123"},
    )


def test_search_prompt_optimization_jobs_returns_empty_list(mock_job_store):
    mock_job_store.list_jobs.return_value = iter([])

    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs/search",
            json={"experiment_id": "exp-456"},
        )
        assert response.status_code == 200

        data = response.get_json()
        assert data.get("jobs", []) == []


def test_search_prompt_optimization_jobs_missing_experiment_id():
    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs/search",
            json={},
        )
        assert response.status_code == 400


def test_search_prompt_optimization_jobs_includes_succeeded_job_result(mock_job_store):
    mock_job = _create_mock_job(
        job_id="job-1",
        status_name="SUCCEEDED",
        result={"optimized_prompt_uri": "prompts:/optimized/1"},
    )
    mock_job_store.list_jobs.return_value = iter([mock_job])

    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs/search",
            json={"experiment_id": "exp-123"},
        )
        assert response.status_code == 200

        data = response.get_json()
        assert len(data["jobs"]) == 1
        assert data["jobs"][0]["optimized_prompt_uri"] == "prompts:/optimized/1"


def test_search_prompt_optimization_jobs_includes_failed_job_error(mock_job_store):
    mock_job = _create_mock_job(
        job_id="job-1",
        status_name="FAILED",
        result="Some error occurred",
    )
    mock_job_store.list_jobs.return_value = iter([mock_job])

    with app.test_client() as c:
        response = c.post(
            "/ajax-api/3.0/mlflow/prompt-optimization/jobs/search",
            json={"experiment_id": "exp-123"},
        )
        assert response.status_code == 200

        data = response.get_json()
        assert len(data["jobs"]) == 1
        assert "Some error occurred" in data["jobs"][0]["state"]["error_message"]


def test_delete_prompt_optimization_job_success(mock_job_store, mock_tracking_store):
    mock_job = _create_mock_job(
        status_name="SUCCEEDED",
        result={"optimized_prompt_uri": "prompts:/optimized/1"},
    )
    mock_job_store.get_job.return_value = mock_job
    mock_tracking_store.get_run.return_value = mock.MagicMock()  # Run exists

    with app.test_client() as c:
        response = c.delete("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
        assert response.status_code == 200

    mock_job_store.delete_jobs.assert_called_once_with(job_ids=["job-123"])
    mock_tracking_store.get_run.assert_called_once_with("run-456")
    mock_tracking_store.delete_run.assert_called_once_with("run-456")


def test_delete_prompt_optimization_job_without_run_id(mock_job_store, mock_tracking_store):
    mock_job = _create_mock_job(
        params={"experiment_id": "exp-123", "prompt_uri": "prompts:/my-prompt/1"}
    )
    mock_job_store.get_job.return_value = mock_job

    with app.test_client() as c:
        response = c.delete("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
        assert response.status_code == 200

    mock_job_store.delete_jobs.assert_called_once_with(job_ids=["job-123"])
    mock_tracking_store.delete_run.assert_not_called()


def test_delete_prompt_optimization_job_skips_run_deletion_when_run_not_found(
    mock_job_store, mock_tracking_store
):
    mock_job = _create_mock_job(
        status_name="SUCCEEDED",
        result={"optimized_prompt_uri": "prompts:/optimized/1"},
    )
    mock_job_store.get_job.return_value = mock_job
    mock_tracking_store.get_run.side_effect = MlflowException("Run not found")

    with app.test_client() as c:
        response = c.delete("/ajax-api/3.0/mlflow/prompt-optimization/jobs/job-123")
        assert response.status_code == 200

    mock_job_store.delete_jobs.assert_called_once_with(job_ids=["job-123"])
    # delete_run should not be called since run doesn't exist
    mock_tracking_store.delete_run.assert_not_called()


def test_get_workspace_scoped_repo_path_if_enabled_allows_legacy_default_artifacts(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        assert (
            _get_workspace_scoped_repo_path_if_enabled("1/legacy/artifact") == "1/legacy/artifact"
        )


def test_initialize_workspace_store_does_not_initialize_backend_stores():
    workspace_uri = "sqlite:///workspace.db"
    with (
        mock.patch("mlflow.server.handlers._get_workspace_store") as get_workspace_store,
        mock.patch("mlflow.server.handlers._get_tracking_store") as get_tracking_store,
        mock.patch("mlflow.server.handlers._get_model_registry_store") as get_registry_store,
    ):
        initialize_workspace_store(workspace_uri)

    get_workspace_store.assert_called_once_with(workspace_uri=workspace_uri)
    get_tracking_store.assert_not_called()
    get_registry_store.assert_not_called()


@pytest.mark.parametrize(
    ("handler", "args"),
    [
        (_list_workspaces_handler, ()),
        (_create_workspace_handler, ()),
        (_get_workspace_handler, ("team-a",)),
        (_update_workspace_handler, ("team-a",)),
        (_delete_workspace_handler, ("team-a",)),
        (get_artifact_handler, ()),
        (upload_artifact_handler, ()),
    ],
)
def test_tracking_backed_handlers_disabled_in_artifacts_only_mode(monkeypatch, handler, args):
    monkeypatch.setenv(ARTIFACTS_ONLY_ENV_VAR, "true")
    with (
        mock.patch("mlflow.server.handlers._get_workspace_store") as get_workspace_store,
        mock.patch("mlflow.server.handlers._get_tracking_store") as get_tracking_store,
        app.test_request_context(),
    ):
        response = handler(*args)

    assert response.status_code == 503
    get_workspace_store.assert_not_called()
    get_tracking_store.assert_not_called()


def test_get_workspace_scoped_repo_path_if_enabled_still_scopes_non_default(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    with WorkspaceContext("team-blue"):
        scoped = _get_workspace_scoped_repo_path_if_enabled("2/new/artifact")
    assert scoped.startswith("workspaces/team-blue/2/new/artifact")


def test_get_workspace_scoped_repo_path_if_enabled_prevents_cross_workspace_access(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext("team-a"):
        with pytest.raises(MlflowException, match="targets workspace 'team-b'"):
            _get_workspace_scoped_repo_path_if_enabled("workspaces/team-b/secret.txt")

        with pytest.raises(MlflowException, match="targets workspace 'other'"):
            _get_workspace_scoped_repo_path_if_enabled("workspaces/other/data/model.pkl")


def test_get_workspace_scoped_repo_path_if_enabled_rejects_empty_workspace_in_path(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext("team-a"):
        with pytest.raises(MlflowException, match="must include a workspace name"):
            _get_workspace_scoped_repo_path_if_enabled("workspaces/")

        with pytest.raises(MlflowException, match="must include a workspace name"):
            _get_workspace_scoped_repo_path_if_enabled("workspaces//data.txt")


def test_get_workspace_scoped_repo_path_if_enabled_allows_matching_workspace_prefix(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext("team-a"):
        result = _get_workspace_scoped_repo_path_if_enabled("workspaces/team-a/data.txt")
        assert result == "workspaces/team-a/data.txt"

        result = _get_workspace_scoped_repo_path_if_enabled("/workspaces/team-a/nested/path")
        assert result == "workspaces/team-a/nested/path"


def test_get_workspace_scoped_repo_path_if_enabled_default_workspace_cross_access_blocked(
    monkeypatch,
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        result = _get_workspace_scoped_repo_path_if_enabled("legacy/artifact.txt")
        assert result == "legacy/artifact.txt"

        with pytest.raises(MlflowException, match="targets workspace 'team-b'"):
            _get_workspace_scoped_repo_path_if_enabled("workspaces/team-b/data.txt")


@pytest.mark.parametrize("workspace", [DEFAULT_WORKSPACE_NAME, "team-a"])
@pytest.mark.parametrize("prefix", ["WORKSPACES", "Workspaces"])
def test_get_workspace_scoped_repo_path_if_enabled_prefix_ignores_case(
    monkeypatch, workspace, prefix
):
    # A case-insensitive local store serves ``WORKSPACES/`` from ``workspaces/``.
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext(workspace):
        with pytest.raises(MlflowException, match="targets workspace 'team-b'"):
            _get_workspace_scoped_repo_path_if_enabled(f"{prefix}/team-b/data.txt")
        assert (
            _get_workspace_scoped_repo_path_if_enabled(f"{prefix}/{workspace}/data.txt")
            == f"{prefix}/{workspace}/data.txt"
        )


@pytest.mark.parametrize("workspace", [DEFAULT_WORKSPACE_NAME, "team-a"])
@pytest.mark.parametrize(
    "path",
    ["./workspaces/team-b/data.txt", ".//workspaces/team-b/data.txt", "workspaces/./team-b/x"],
)
def test_get_workspace_scoped_repo_path_if_enabled_resolves_dot_segments(
    monkeypatch, workspace, path
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext(workspace):
        with pytest.raises(MlflowException, match="targets workspace 'team-b'"):
            _get_workspace_scoped_repo_path_if_enabled(path)
        assert (
            _get_workspace_scoped_repo_path_if_enabled(f"./workspaces/{workspace}/data.txt")
            == f"workspaces/{workspace}/data.txt"
        )


@pytest.mark.parametrize(
    ("workspace", "path", "expected"),
    [
        ("team-a", "reports/./out.txt", "workspaces/team-a/reports/./out.txt"),
        ("team-a", "workspaces/team-a/reports/./out.txt", "workspaces/team-a/reports/./out.txt"),
        ("team-a", "./workspaces/./team-a/./out.txt", "workspaces/team-a/./out.txt"),
        ("default", "./workspaces/./default/./out.txt", "workspaces/default/./out.txt"),
    ],
)
def test_get_workspace_scoped_repo_path_if_enabled_keeps_dot_segments_after_prefix(
    monkeypatch, workspace, path, expected
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext(workspace):
        assert _get_workspace_scoped_repo_path_if_enabled(path) == expected


@pytest.mark.parametrize("path", ["workspaces", "./workspaces", "WORKSPACES/"])
def test_get_workspace_scoped_repo_path_if_enabled_default_rejects_workspaces_root(
    monkeypatch, path
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        with pytest.raises(MlflowException, match="must include a workspace name"):
            _get_workspace_scoped_repo_path_if_enabled(path)


def test_get_workspace_scoped_repo_path_if_enabled_requires_active_workspace(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")

    with pytest.raises(MlflowException, match="Active workspace is required"):
        _get_workspace_scoped_repo_path_if_enabled("some/path")


def test_get_artifact_handler_refuses_run_artifact_root_on_foreign_host(monkeypatch):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, "hdfs://namenode:8020/mlflow")
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "ftp://internal-host:21/pub/run1/artifacts"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(
            method="GET", query_string={"run_id": "run1", "path": "secret.txt"}
        ):
            response = get_artifact_handler()

    assert response.status_code == 400
    assert (
        "does not connect to artifact location 'ftp://internal-host:21/pub/run1/artifacts'"
        in (json.loads(response.get_data())["message"])
    )
    mock_get_repo.assert_not_called()
    mock_send.assert_not_called()


@pytest.mark.parametrize(
    "artifact_uri",
    [
        "hdfs://namenode:8020/mlflow/1/run1/artifacts",
        "s3://bucket/1/run1/artifacts",
    ],
)
def test_get_artifact_handler_serves_run_artifact_root_on_trusted_host(monkeypatch, artifact_uri):
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, "hdfs://namenode:8020/mlflow")
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = artifact_uri

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(
            method="GET", query_string={"run_id": "run1", "path": "model.pkl"}
        ):
            get_artifact_handler()

    mock_get_repo.assert_called_once_with(artifact_uri)
    mock_send.assert_called_once_with(mock_get_repo.return_value, "model.pkl")


def test_get_artifact_handler_serves_foreign_host_when_scheme_allowed(monkeypatch):
    monkeypatch.setenv(MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES.name, "ftp")
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "ftp://internal-host:21/pub/run1/artifacts"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact"),
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(
            method="GET", query_string={"run_id": "run1", "path": "model.pkl"}
        ):
            get_artifact_handler()

    mock_get_repo.assert_called_once_with("ftp://internal-host:21/pub/run1/artifacts")


@pytest.mark.parametrize(
    ("handler", "method"),
    [(_download_artifact, "GET"), (_upload_artifact, "PUT")],
)
def test_proxied_artifact_handlers_return_404_under_no_serve_artifacts(
    monkeypatch, handler, method
):
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "false")

    with app.test_request_context(method=method):
        response = handler("model.pkl")

    assert response.status_code == 404
    assert response.mimetype == "application/json"
    body = json.loads(response.get_data(as_text=True))
    assert body["error_code"] == "ENDPOINT_NOT_FOUND"
    assert "--serve-artifacts" in body["message"]


def test_get_artifact_handler_http_root_under_no_serve_artifacts_is_refused(monkeypatch):
    monkeypatch.delenv(SERVE_ARTIFACTS_ENV_VAR, raising=False)
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "http://internal-host:5000/api/2.0/mlflow-artifacts/artifacts/1/r"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(method="GET", query_string={"run_id": "r", "path": "f"}):
            response = get_artifact_handler()

    assert response.status_code == 400
    mock_get_repo.assert_not_called()


def test_get_artifact_handler_http_root_under_serve_artifacts_stays_proxied(monkeypatch):
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "http://internal-host:5000/api/2.0/mlflow-artifacts/artifacts/1/r"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_proxy,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(method="GET", query_string={"run_id": "r", "path": "f"}):
            get_artifact_handler()

    mock_proxy.assert_called_once()
    mock_get_repo.assert_not_called()
    mock_send.assert_called_once()


def test_upload_artifact_handler_refuses_run_artifact_root_on_foreign_host():
    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "sftp://user@internal-host/data/run1/artifacts"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        with app.test_request_context(
            method="POST", query_string={"run_uuid": "run1", "path": "out.txt"}, data=b"payload"
        ):
            response = upload_artifact_handler()

    assert response.status_code == 400
    mock_get_repo.assert_not_called()


def test_get_model_version_artifact_handler_serves_location_checked_by_auth():
    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact", return_value="sent"),
    ):
        with app.test_request_context(
            method="GET", query_string={"name": "MyModel", "version": "1", "path": "model.pkl"}
        ):
            g.authorized_model_version_uri = "s3://bucket/checked"
            assert get_model_version_artifact_handler() == "sent"

    mock_store.return_value.get_model_version_download_uri.assert_not_called()
    assert mock_get_repo.call_args.args[0] == "s3://bucket/checked"


def test_get_model_version_artifact_handler_refuses_source_on_foreign_host():
    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_model_version_download_uri.return_value = (
            "hdfs://internal-namenode:8020/models/m1"
        )
        with app.test_request_context(
            method="GET", query_string={"name": "MyModel", "version": "1", "path": "model.pkl"}
        ):
            response = get_model_version_artifact_handler()

    assert response.status_code == 400
    mock_get_repo.assert_not_called()
    mock_send.assert_not_called()


def test_get_logged_model_artifact_handler_refuses_location_on_foreign_host():
    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = "ftp://internal-host/models/m-1/artifacts"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_artifact_repository") as mock_get_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        with app.test_request_context(method="GET", query_string={"artifact_file_path": "MLmodel"}):
            response = get_logged_model_artifact_handler("m-1")

    assert response.status_code == 400
    mock_get_repo.assert_not_called()
    mock_send.assert_not_called()


def test_get_artifact_handler_applies_workspace_scoping(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "mlflow-artifacts:/exp1/run1/artifacts"

    mock_artifact_repo = mock.MagicMock()
    mock_artifact_repo.download_artifacts.return_value = "/tmp/artifact.txt"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        mock_repo.return_value = mock_artifact_repo

        with WorkspaceContext("team-blue"):
            with app.test_request_context(
                method="GET", query_string={"run_id": "run1", "path": "model/weights.bin"}
            ):
                get_artifact_handler()

        mock_send.assert_called_once()
        artifact_path = mock_send.call_args[0][1]
        assert artifact_path.startswith("workspaces/team-blue/")


def test_get_artifact_handler_no_scoping_when_workspaces_disabled(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "mlflow-artifacts:/exp1/run1/artifacts"

    mock_artifact_repo = mock.MagicMock()

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        mock_repo.return_value = mock_artifact_repo

        with app.test_request_context(
            method="GET", query_string={"run_id": "run1", "path": "model/weights.bin"}
        ):
            get_artifact_handler()

        mock_send.assert_called_once()
        artifact_path = mock_send.call_args[0][1]
        assert not artifact_path.startswith("workspaces/")


def test_get_model_version_artifact_handler_applies_workspace_scoping(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_artifact_repo = mock.MagicMock()

    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_model_version_download_uri.return_value = (
            "mlflow-artifacts:/models/MyModel/1"
        )
        mock_repo.return_value = mock_artifact_repo

        with WorkspaceContext("team-red"):
            with app.test_request_context(
                method="GET", query_string={"name": "MyModel", "version": "1", "path": "model.pkl"}
            ):
                get_model_version_artifact_handler()

        mock_send.assert_called_once()
        artifact_path = mock_send.call_args[0][1]
        assert artifact_path.startswith("workspaces/team-red/")


def test_get_logged_model_artifact_handler_applies_workspace_scoping(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_logged_model = mock.MagicMock()
    mock_logged_model.artifact_location = "mlflow-artifacts:/exp1/run1/artifacts/model"

    mock_artifact_repo = mock.MagicMock()

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        mock.patch("mlflow.server.handlers._send_artifact") as mock_send,
    ):
        mock_store.return_value.get_logged_model.return_value = mock_logged_model
        mock_repo.return_value = mock_artifact_repo

        with WorkspaceContext("team-green"):
            with app.test_request_context(
                method="GET", query_string={"artifact_file_path": "MLmodel"}
            ):
                get_logged_model_artifact_handler("model123")

        mock_send.assert_called_once()
        artifact_path = mock_send.call_args[0][1]
        assert artifact_path.startswith("workspaces/team-green/")


def test_upload_artifact_handler_applies_workspace_scoping(monkeypatch):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_run = mock.MagicMock()
    mock_run.info.artifact_uri = "mlflow-artifacts:/exp1/run1/artifacts"
    mock_run.info.experiment_id = "exp1"
    mock_run.info.run_id = "run1"

    mock_artifact_repo = mock.MagicMock()

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
    ):
        mock_store.return_value.get_run.return_value = mock_run
        mock_repo.return_value = mock_artifact_repo

        with WorkspaceContext("team-purple"):
            with app.test_request_context(
                method="POST",
                query_string={"run_uuid": "run1", "path": "output.txt"},
                data=b"test data",
            ):
                upload_artifact_handler()

        mock_artifact_repo.log_artifact.assert_called_once()
        logged_path = mock_artifact_repo.log_artifact.call_args[0][1]
        assert logged_path.startswith("workspaces/team-purple/")


def test_upload_artifact_handler_rejects_proxied_transfer_in_presigned_only_mode(monkeypatch):
    monkeypatch.setenv("MLFLOW_ARTIFACTS_PRESIGNED_ONLY", "true")

    with (
        app.test_request_context(
            method="POST",
            query_string={"run_uuid": "run1", "path": "output.txt"},
            data=b"proxied upload",
        ),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        response = upload_artifact_handler()

    assert response.status_code == 403
    body = response.get_json()
    assert body["error_code"] == "PERMISSION_DENIED"
    assert "Upgrade your MLflow client" in body["message"]
    mock_store.assert_not_called()


def test_list_artifacts_for_proxied_run_artifact_root_applies_workspace_scoping(monkeypatch):
    from mlflow.store.artifact.artifact_repo import ArtifactRepository

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, "s3://bucket")

    mock_artifact_repo = mock.MagicMock(spec=ArtifactRepository)
    mock_artifact_repo.list_artifacts.return_value = []

    with (
        mock.patch("mlflow.server.handlers._get_artifact_repo_mlflow_artifacts") as mock_repo,
        WorkspaceContext("team-orange"),
    ):
        mock_repo.return_value = mock_artifact_repo

        _list_artifacts_for_proxied_run_artifact_root(
            proxied_artifact_root="mlflow-artifacts:/exp1/run1/artifacts",
            relative_path="model",
        )

        mock_artifact_repo.list_artifacts.assert_called_once()
        listed_path = mock_artifact_repo.list_artifacts.call_args[0][0]
        assert listed_path.startswith("workspaces/team-orange/")


# ==================== Budget Window Tests ====================


def _make_budget_policy(
    budget_policy_id="bp-test",
    budget_amount=100.0,
    duration=None,
):
    return GatewayBudgetPolicy(
        budget_policy_id=budget_policy_id,
        budget_unit=BudgetUnit.USD,
        budget_amount=budget_amount,
        duration=duration or BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
    )


def test_list_budget_windows_empty():
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker") as mock_tracker,
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        mock_tracker.return_value.get_all_windows.return_value = []
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    assert response.json.get("windows", []) == []


def test_list_budget_windows_returns_window_data():
    tracker = InMemoryBudgetTracker()
    policy = _make_budget_policy(budget_policy_id="bp-1", budget_amount=50.0)
    tracker.refresh_policies([policy])
    tracker.record_cost(12.5)

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    data = response.json
    assert len(data["windows"]) == 1
    window = data["windows"][0]
    assert window["budget_policy_id"] == "bp-1"
    assert window["current_spend"] == 12.5
    min_ms = int(datetime(2000, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    assert window["window_start_ms"] >= min_ms
    assert window["window_end_ms"] > window["window_start_ms"]
    # Policy uses duration_unit=DAYS, duration_value=1 → exactly 1 day
    assert window["window_end_ms"] - window["window_start_ms"] == 86_400_000


def test_list_budget_windows_multiple_policies():
    tracker = InMemoryBudgetTracker()
    policy1 = _make_budget_policy(budget_policy_id="bp-1", budget_amount=100.0)
    policy2 = _make_budget_policy(budget_policy_id="bp-2", budget_amount=200.0)
    tracker.refresh_policies([policy1, policy2])
    tracker.record_cost(30.0)

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    data = response.json
    policy_ids = {w["budget_policy_id"] for w in data["windows"]}
    assert policy_ids == {"bp-1", "bp-2"}
    windows_by_id = {w["budget_policy_id"]: w for w in data["windows"]}
    assert windows_by_id["bp-1"]["current_spend"] == 30.0
    assert windows_by_id["bp-2"]["current_spend"] == 30.0


def test_list_budget_windows_zero_spend():
    tracker = InMemoryBudgetTracker()
    policy = _make_budget_policy(budget_amount=100.0)
    tracker.refresh_policies([policy])

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    window = response.json["windows"][0]
    assert window["budget_policy_id"] == "bp-test"
    assert window["current_spend"] == 0.0


def test_list_budget_windows_workspace_scoped_filters_workspace_policies():
    tracker = InMemoryBudgetTracker()
    global_policy = GatewayBudgetPolicy(
        budget_policy_id="bp-global",
        budget_unit=BudgetUnit.USD,
        budget_amount=100.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
    )
    ws_policy = GatewayBudgetPolicy(
        budget_policy_id="bp-ws",
        budget_unit=BudgetUnit.USD,
        budget_amount=50.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.WORKSPACE,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
        workspace="team-a",
    )
    other_ws_policy = GatewayBudgetPolicy(
        budget_policy_id="bp-other",
        budget_unit=BudgetUnit.USD,
        budget_amount=75.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.WORKSPACE,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
        workspace="team-b",
    )
    tracker.refresh_policies([global_policy, ws_policy, other_ws_policy])

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        WorkspaceContext("team-a"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    policy_ids = {w["budget_policy_id"] for w in response.json["windows"]}
    assert policy_ids == {"bp-global", "bp-ws"}


def test_list_budget_windows_no_workspace_returns_all():
    tracker = InMemoryBudgetTracker()
    global_policy = GatewayBudgetPolicy(
        budget_policy_id="bp-global",
        budget_unit=BudgetUnit.USD,
        budget_amount=100.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
    )
    ws_policy = GatewayBudgetPolicy(
        budget_policy_id="bp-ws",
        budget_unit=BudgetUnit.USD,
        budget_amount=50.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.WORKSPACE,
        budget_action=BudgetAction.ALERT,
        created_at=0,
        last_updated_at=0,
        workspace="team-a",
    )
    tracker.refresh_policies([global_policy, ws_policy])

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    policy_ids = {w["budget_policy_id"] for w in response.json["windows"]}
    assert policy_ids == {"bp-global", "bp-ws"}


# ==================== Per-endpoint Budget Policy Tests ====================


def _make_endpoint_budget_policy(
    budget_policy_id="bp-ep",
    target_value="ep-1",
    budget_amount=100.0,
    workspace=None,
):
    return GatewayBudgetPolicy(
        budget_policy_id=budget_policy_id,
        budget_unit=BudgetUnit.USD,
        budget_amount=budget_amount,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.ENDPOINT,
        budget_action=BudgetAction.REJECT,
        created_at=0,
        last_updated_at=0,
        target_value=target_value,
        workspace=workspace,
    )


@pytest.mark.parametrize(
    ("target_scope", "target_value"),
    [
        (BudgetTargetScope.ENDPOINT, "ep-1"),
        (BudgetTargetScope.USER, "alice"),
        (BudgetTargetScope.GLOBAL, None),
        (BudgetTargetScope.WORKSPACE, None),
    ],
)
def test_validate_budget_target_scope_valid(target_scope, target_value):
    from mlflow.server.handlers import _validate_budget_target_scope

    # Should not raise.
    _validate_budget_target_scope(target_scope, target_value)


@pytest.mark.parametrize(
    ("target_scope", "target_value", "match"),
    [
        (BudgetTargetScope.ENDPOINT, None, "target_value is required"),
        (BudgetTargetScope.USER, None, "target_value is required"),
        (BudgetTargetScope.GLOBAL, "ep-1", "target_value can only be set"),
        (BudgetTargetScope.WORKSPACE, "alice", "target_value can only be set"),
    ],
)
def test_validate_budget_target_scope_invalid(target_scope, target_value, match):
    from mlflow.server.handlers import _validate_budget_target_scope

    with pytest.raises(MlflowException, match=match):
        _validate_budget_target_scope(target_scope, target_value)


def test_create_budget_policy_endpoint_scope():
    created = _make_endpoint_budget_policy(target_value="ep-1")
    store = mock.MagicMock()
    store.create_budget_policy.return_value = created

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 100.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "ENDPOINT",
                "budget_action": "REJECT",
                "target_value": "ep-1",
            },
        )

    assert response.status_code == 200
    store.create_budget_policy.assert_called_once()
    assert store.create_budget_policy.call_args.kwargs["target_value"] == "ep-1"
    assert response.json["budget_policy"]["target_scope"] == "ENDPOINT"
    assert response.json["budget_policy"]["target_value"] == "ep-1"


@pytest.mark.parametrize(
    ("unit", "value"),
    [
        (BudgetDurationUnit.MINUTES, 1),
        (BudgetDurationUnit.MINUTES, 15),
        (BudgetDurationUnit.HOURS, 1),
        (BudgetDurationUnit.HOURS, 6),
    ],
)
@pytest.mark.parametrize("action", ["create", "update"])
def test_budget_policy_accepts_minute_and_hour_durations(unit, value, action):
    duration = BudgetDuration(unit=unit, value=value)
    policy = GatewayBudgetPolicy(
        budget_policy_id="bp-1",
        budget_unit=BudgetUnit.USD,
        budget_amount=10.0,
        duration=duration,
        target_scope=BudgetTargetScope.GLOBAL,
        budget_action=BudgetAction.REJECT,
        created_at=0,
        last_updated_at=0,
    )
    store = mock.MagicMock()
    store.create_budget_policy.return_value = policy
    store.update_budget_policy.return_value = policy
    store.get_budget_policy.return_value = policy
    body = {"duration": {"unit": unit.value, "value": value}}
    if action == "create":
        body |= {
            "budget_unit": "USD",
            "budget_amount": 10.0,
            "target_scope": "GLOBAL",
            "budget_action": "REJECT",
        }
    else:
        body["budget_policy_id"] = "bp-1"

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(f"/ajax-api/3.0/mlflow/gateway/budgets/{action}", json=body)

    assert response.status_code == 200
    store_method = getattr(store, f"{action}_budget_policy")
    assert store_method.call_args.kwargs["duration"] == duration
    assert response.json["budget_policy"]["duration"] == {"unit": unit.value, "value": value}


@pytest.mark.parametrize(
    ("unit", "value"),
    [
        (BudgetDurationUnit.MONTHS, 100_000),
        (BudgetDurationUnit.WEEKS, 500_000),
        (BudgetDurationUnit.DAYS, 3_000_000),
        (BudgetDurationUnit.HOURS, 80_000_000),
    ],
)
@pytest.mark.parametrize("action", ["create", "update"])
def test_budget_policy_rejects_duration_whose_window_cannot_be_computed(unit, value, action):
    store = mock.MagicMock()
    body = {"duration": {"unit": unit.value, "value": value}}
    if action == "create":
        body |= {
            "budget_unit": "USD",
            "budget_amount": 10.0,
            "target_scope": "GLOBAL",
            "budget_action": "REJECT",
        }
    else:
        body["budget_policy_id"] = "bp-1"

    with (
        app.test_client() as c,
        mock.patch(
            "mlflow.server.handlers._get_tracking_store", return_value=store
        ) as get_tracking_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker") as get_budget_tracker,
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies") as refresh_policies,
    ):
        response = c.post(f"/ajax-api/3.0/mlflow/gateway/budgets/{action}", json=body)

    assert response.status_code == 400
    assert "would end after the year 9999" in response.json["message"]
    # Rejected before anything is read or written.
    get_tracking_store.assert_not_called()
    get_budget_tracker.assert_not_called()
    refresh_policies.assert_not_called()
    store.assert_not_called()
    assert store.method_calls == []


def test_create_budget_policy_endpoint_scope_missing_target_value_returns_400():
    store = mock.MagicMock()
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 100.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "ENDPOINT",
                "budget_action": "REJECT",
            },
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    store.create_budget_policy.assert_not_called()


def test_create_budget_policy_untargeted_with_target_value_returns_400():
    store = mock.MagicMock()
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 100.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "GLOBAL",
                "budget_action": "REJECT",
                "target_value": "ep-1",
            },
        )

    assert response.status_code == 400
    assert "target_value can only be set" in response.json["message"]
    store.create_budget_policy.assert_not_called()


def test_update_budget_policy_endpoint_scope():
    updated = _make_endpoint_budget_policy(target_value="ep-2")
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-1")
    store.update_budget_policy.return_value = updated

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={
                "budget_policy_id": "bp-ep",
                "target_scope": "ENDPOINT",
                "target_value": "ep-2",
            },
        )

    assert response.status_code == 200
    store.update_budget_policy.assert_called_once()
    assert store.update_budget_policy.call_args.kwargs["target_value"] == "ep-2"


def test_update_budget_policy_target_value_alone_on_endpoint_policy():
    # Updating just the target of an ENDPOINT policy must not require echoing
    # the scope back.
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-1")
    store.update_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-2")

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-ep", "target_value": "ep-2"},
        )

    assert response.status_code == 200
    assert store.update_budget_policy.call_args.kwargs["target_value"] == "ep-2"


def test_update_budget_policy_target_value_on_global_policy_returns_400():
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_budget_policy(budget_policy_id="bp-1")

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-1", "target_value": "ep-2"},
        )

    assert response.status_code == 400
    assert "target_value can only be set" in response.json["message"]
    store.update_budget_policy.assert_not_called()


def test_update_budget_policy_scope_echo_keeps_existing_target_value():
    # Clients that round-trip the current scope (GET -> tweak amount -> UPDATE)
    # must not be forced to also echo target_value: the existing one counts.
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-1")
    store.update_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-1")

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-ep", "target_scope": "ENDPOINT", "budget_amount": 42.0},
        )

    assert response.status_code == 200
    store.update_budget_policy.assert_called_once()


def test_update_budget_policy_switch_to_endpoint_requires_target_value():
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_budget_policy(budget_policy_id="bp-1")

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-1", "target_scope": "ENDPOINT"},
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    store.update_budget_policy.assert_not_called()


def test_update_budget_policy_scope_switch_does_not_inherit_target():
    # An endpoint ID is meaningless as a username: switching an ENDPOINT policy to
    # USER without an explicit new target must be rejected, not inherit "ep-1".
    store = mock.MagicMock()
    store.get_budget_policy.return_value = _make_endpoint_budget_policy(target_value="ep-1")

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store", return_value=store),
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        mock.patch("mlflow.server.handlers._is_server_auth_enabled", return_value=True),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-ep", "target_scope": "USER"},
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    store.update_budget_policy.assert_not_called()


def test_list_budget_windows_workspace_scoped_filters_endpoint_policies():
    tracker = InMemoryBudgetTracker()
    ep_team_a = _make_endpoint_budget_policy(
        budget_policy_id="bp-ep-a", target_value="ep-a", workspace="team-a"
    )
    ep_team_b = _make_endpoint_budget_policy(
        budget_policy_id="bp-ep-b", target_value="ep-b", workspace="team-b"
    )
    tracker.refresh_policies([ep_team_a, ep_team_b])

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        WorkspaceContext("team-a"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    policy_ids = {w["budget_policy_id"] for w in response.json["windows"]}
    assert policy_ids == {"bp-ep-a"}


# ==================== Per-user (USER scope) budget policy handler tests ====================


def _user_policy(budget_policy_id="bp-user", target_value="alice", last_updated_at=1):
    return GatewayBudgetPolicy(
        budget_policy_id=budget_policy_id,
        budget_unit=BudgetUnit.USD,
        budget_amount=25.0,
        duration=BudgetDuration(unit=BudgetDurationUnit.DAYS, value=1),
        target_scope=BudgetTargetScope.USER,
        budget_action=BudgetAction.REJECT,
        created_at=1,
        last_updated_at=last_updated_at,
        target_value=target_value,
    )


def test_create_budget_policy_user_scope_success():
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        mock.patch("mlflow.server.handlers._is_server_auth_enabled", return_value=True),
    ):
        mock_store.return_value.create_budget_policy.return_value = _user_policy()
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 25.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "USER",
                "budget_action": "REJECT",
                "target_value": "alice",
            },
        )

    assert response.status_code == 200
    assert response.json["budget_policy"]["target_scope"] == "USER"
    assert response.json["budget_policy"]["target_value"] == "alice"
    mock_store.return_value.create_budget_policy.assert_called_once()
    assert mock_store.return_value.create_budget_policy.call_args.kwargs["target_value"] == "alice"


def test_create_budget_policy_user_scope_requires_target_value():
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 25.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "USER",
                "budget_action": "REJECT",
            },
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    mock_store.return_value.create_budget_policy.assert_not_called()


def test_create_budget_policy_user_scope_requires_auth():
    # A USER-scoped policy on an auth-disabled deployment can never match a request,
    # so creation is rejected instead of silently producing an inert cap.
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        mock.patch("mlflow.server.handlers._is_server_auth_enabled", return_value=False),
    ):
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 25.0,
                "duration": {"unit": "DAYS", "value": 1},
                "target_scope": "USER",
                "budget_action": "REJECT",
                "target_value": "alice",
            },
        )

    assert response.status_code == 400
    assert "require server authentication" in response.json["message"]
    mock_store.return_value.create_budget_policy.assert_not_called()


def test_update_budget_policy_user_target():
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        mock.patch("mlflow.server.handlers._is_server_auth_enabled", return_value=True),
    ):
        mock_store.return_value.get_budget_policy.return_value = _user_policy(target_value="alice")
        mock_store.return_value.update_budget_policy.return_value = _user_policy(
            target_value="bob", last_updated_at=2
        )
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-user", "target_value": "bob"},
        )

    assert response.status_code == 200
    assert response.json["budget_policy"]["target_value"] == "bob"
    assert mock_store.return_value.update_budget_policy.call_args.kwargs["target_value"] == "bob"


def test_update_budget_policy_switch_to_user_requires_target_value():
    # Switching an existing non-USER policy to USER without a target must be
    # rejected; otherwise the policy would silently never match (budget bypass).
    global_policy = _make_budget_policy(budget_policy_id="bp-1")
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        mock_store.return_value.get_budget_policy.return_value = global_policy
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-1", "target_scope": "USER"},
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    mock_store.return_value.update_budget_policy.assert_not_called()


def test_update_budget_policy_clearing_target_on_user_rejected():
    # Clearing the target on a policy that remains USER-scoped is rejected.
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        mock_store.return_value.get_budget_policy.return_value = _user_policy(target_value="alice")
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-user", "target_value": ""},
        )

    assert response.status_code == 400
    assert "target_value is required" in response.json["message"]
    mock_store.return_value.update_budget_policy.assert_not_called()


def test_update_budget_policy_target_on_non_user_scope_rejected():
    # Setting a target on a policy whose effective scope is untargeted is rejected.
    global_policy = _make_budget_policy(budget_policy_id="bp-1")
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        mock_store.return_value.get_budget_policy.return_value = global_policy
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-1", "target_value": "alice"},
        )

    assert response.status_code == 400
    assert "target_value can only be set" in response.json["message"]
    mock_store.return_value.update_budget_policy.assert_not_called()


def test_update_budget_policy_switch_away_from_user_allowed_without_target():
    # Switching USER -> GLOBAL without a target is allowed (the store clears the
    # stale target); no target-consistency error is raised.
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
    ):
        mock_store.return_value.get_budget_policy.return_value = _user_policy(target_value="alice")
        mock_store.return_value.update_budget_policy.return_value = _make_budget_policy(
            budget_policy_id="bp-user"
        )
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-user", "target_scope": "GLOBAL"},
        )

    assert response.status_code == 200
    mock_store.return_value.update_budget_policy.assert_called_once()


def test_update_budget_policy_switch_to_user_requires_auth():
    # Switching a policy to USER on an auth-disabled deployment is rejected.
    global_policy = _make_budget_policy(budget_policy_id="bp-1")
    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers.get_budget_tracker"),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        mock.patch("mlflow.server.handlers._is_server_auth_enabled", return_value=False),
    ):
        mock_store.return_value.get_budget_policy.return_value = global_policy
        response = c.post(
            "/ajax-api/3.0/mlflow/gateway/budgets/update",
            json={"budget_policy_id": "bp-1", "target_scope": "USER", "target_value": "alice"},
        )

    assert response.status_code == 400
    assert "require server authentication" in response.json["message"]
    mock_store.return_value.update_budget_policy.assert_not_called()


def test_list_budget_windows_workspace_scoped_filters_user_policies():
    tracker = InMemoryBudgetTracker()
    global_policy = _make_budget_policy(budget_policy_id="bp-global")
    same_ws_user_policy = _user_policy(budget_policy_id="bp-user-team-a", target_value="alice")
    same_ws_user_policy.workspace = "team-a"
    other_ws_user_policy = _user_policy(budget_policy_id="bp-user-team-b", target_value="alice")
    other_ws_user_policy.workspace = "team-b"
    tracker.refresh_policies([global_policy, same_ws_user_policy, other_ws_user_policy])

    with (
        app.test_client() as c,
        mock.patch("mlflow.server.handlers.get_budget_tracker", return_value=tracker),
        mock.patch("mlflow.server.handlers.maybe_refresh_budget_policies"),
        WorkspaceContext("team-a"),
    ):
        response = c.get("/ajax-api/3.0/mlflow/gateway/budgets/windows")

    assert response.status_code == 200
    policy_ids = {w["budget_policy_id"] for w in response.json["windows"]}
    # GLOBAL applies everywhere; team-b's USER policy stays hidden under the team-a
    # workspace context so its current-spend figures don't leak across workspaces,
    # even though the two policies target the same username.
    assert policy_ids == {"bp-global", "bp-user-team-a"}


def test_create_issue_with_all_fields():
    request_message = CreateIssue()
    request_message.experiment_id = "exp-123"
    request_message.name = "High latency"
    request_message.description = "API calls are taking too long"
    request_message.status = "pending"
    request_message.source_run_id = "run-123"
    request_message.root_causes.extend(["Database query inefficiency", "Network latency"])
    request_message.categories.extend(["performance", "database"])
    request_message.severity = IssueSeverity.HIGH.value
    request_message.created_by = "user@example.com"

    issue = Issue(
        issue_id="iss-123",
        experiment_id="exp-123",
        name="High latency",
        description="API calls are taking too long",
        status=IssueStatus.PENDING,
        source_run_id="run-123",
        root_causes=["Database query inefficiency", "Network latency"],
        categories=["performance", "database"],
        severity=IssueSeverity.HIGH,
        created_timestamp=1234567890,
        last_updated_timestamp=1234567890,
        created_by="user@example.com",
    )

    with (
        app.test_request_context(json={}),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.create_issue.return_value = issue

        response = _create_issue()

        mock_store.return_value.create_issue.assert_called_once()
        call_kwargs = mock_store.return_value.create_issue.call_args[1]
        assert call_kwargs["experiment_id"] == "exp-123"
        assert call_kwargs["name"] == "High latency"
        assert call_kwargs["description"] == "API calls are taking too long"
        assert call_kwargs["status"] == IssueStatus.PENDING
        assert call_kwargs["source_run_id"] == "run-123"
        assert call_kwargs["root_causes"] == ["Database query inefficiency", "Network latency"]
        assert call_kwargs["categories"] == ["performance", "database"]
        assert call_kwargs["severity"] == IssueSeverity.HIGH.value
        assert call_kwargs["created_by"] == "user@example.com"

        json_response = json.loads(response.get_data())
        assert json_response["issue"]["issue_id"] == "iss-123"
        assert json_response["issue"]["root_causes"] == [
            "Database query inefficiency",
            "Network latency",
        ]
        assert json_response["issue"]["categories"] == ["performance", "database"]


def test_create_issue_without_optional_fields():
    request_message = CreateIssue()
    request_message.experiment_id = "exp-456"
    request_message.name = "Error handling issue"
    request_message.description = "Errors are not being caught properly"

    issue = Issue(
        issue_id="iss-456",
        experiment_id="exp-456",
        name="Error handling issue",
        description="Errors are not being caught properly",
        status=IssueStatus.PENDING,
        created_timestamp=1234567890,
        last_updated_timestamp=1234567890,
    )

    with (
        app.test_request_context(json={}),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.create_issue.return_value = issue

        response = _create_issue()

        mock_store.return_value.create_issue.assert_called_once()
        call_kwargs = mock_store.return_value.create_issue.call_args[1]
        assert call_kwargs["source_run_id"] is None
        assert call_kwargs["root_causes"] is None
        assert "severity" not in call_kwargs

        json_response = json.loads(response.get_data())
        assert json_response["issue"]["issue_id"] == "iss-456"


def test_create_issue_with_default_status():
    request_message = CreateIssue()
    request_message.experiment_id = "exp-789"
    request_message.name = "Test issue"
    request_message.description = "Test description"

    issue = Issue(
        issue_id="iss-789",
        experiment_id="exp-789",
        name="Test issue",
        description="Test description",
        status=IssueStatus.PENDING,
        created_timestamp=1234567890,
        last_updated_timestamp=1234567890,
    )

    with (
        app.test_request_context(json={}),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.create_issue.return_value = issue

        _create_issue()

        call_kwargs = mock_store.return_value.create_issue.call_args[1]
        # Status should not be in kwargs when not provided (store uses default)
        assert "status" not in call_kwargs


def test_get_issue():
    issue = Issue(
        issue_id="iss-get-123",
        experiment_id="exp-123",
        name="Test issue",
        description="Test description",
        status=IssueStatus.RESOLVED,
        severity=IssueSeverity.HIGH,
        root_causes=["Root cause 1"],
        created_timestamp=1234567890,
        last_updated_timestamp=1234567890,
    )

    with mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store:
        mock_store.return_value.get_issue.return_value = issue

        with app.test_request_context():
            response = _get_issue("iss-get-123")

        mock_store.return_value.get_issue.assert_called_once_with("iss-get-123")

        json_response = json.loads(response.get_data())
        assert json_response["issue"]["issue_id"] == "iss-get-123"
        assert json_response["issue"]["name"] == "Test issue"
        assert json_response["issue"]["severity"] == "high"
        assert json_response["issue"]["root_causes"] == ["Root cause 1"]


def test_get_issue_not_found():
    with mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store:
        mock_store.return_value.get_issue.side_effect = MlflowException(
            "Issue not found", error_code=RESOURCE_DOES_NOT_EXIST
        )

        with app.test_request_context():
            response = _get_issue("nonexistent-id")

        # The @catch_mlflow_exception decorator catches and returns error as JSON
        assert response.status_code == 404
        json_response = json.loads(response.get_data())
        assert json_response["error_code"] == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
        assert "Issue not found" in json_response["message"]


def test_update_issue():
    request_message = UpdateIssue()
    request_message.issue_id = "iss-update-123"
    request_message.name = "Updated issue name"
    request_message.description = "Updated description"
    request_message.status = "resolved"
    request_message.severity = "medium"

    updated_issue = Issue(
        issue_id="iss-update-123",
        experiment_id="exp-123",
        name="Updated issue name",
        description="Updated description",
        status=IssueStatus.RESOLVED,
        severity=IssueSeverity.MEDIUM,
        created_timestamp=1234567890,
        last_updated_timestamp=1234567900,
    )

    with (
        app.test_request_context(json={}),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.update_issue.return_value = updated_issue

        response = _update_issue("iss-update-123")

        mock_store.return_value.update_issue.assert_called_once()
        call_kwargs = mock_store.return_value.update_issue.call_args[1]
        assert call_kwargs["issue_id"] == "iss-update-123"
        assert call_kwargs["name"] == "Updated issue name"
        assert call_kwargs["description"] == "Updated description"
        assert call_kwargs["status"] == IssueStatus.RESOLVED
        assert call_kwargs["severity"] == IssueSeverity.MEDIUM.value

        json_response = json.loads(response.get_data())
        assert json_response["issue"]["issue_id"] == "iss-update-123"
        assert json_response["issue"]["name"] == "Updated issue name"
        assert json_response["issue"]["severity"] == "medium"


def test_search_issues_all():
    request_message = SearchIssues()

    issues = [
        Issue(
            issue_id="iss-1",
            experiment_id="exp-1",
            name="Issue 1",
            description="Description 1",
            status=IssueStatus.PENDING,
            created_timestamp=1234567890,
            last_updated_timestamp=1234567890,
        ),
        Issue(
            issue_id="iss-2",
            experiment_id="exp-1",
            name="Issue 2",
            description="Description 2",
            status=IssueStatus.RESOLVED,
            created_timestamp=1234567891,
            last_updated_timestamp=1234567891,
        ),
    ]

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.search_issues.return_value = PagedList(issues, token="next-token")

        response = _search_issues()

        mock_store.return_value.search_issues.assert_called_once()
        call_kwargs = mock_store.return_value.search_issues.call_args[1]
        # max_results not specified in request, so it's not passed to store
        # The store will use its own default parameter value (SEARCH_ISSUES_DEFAULT_MAX_RESULTS)
        assert "max_results" not in call_kwargs
        assert call_kwargs["experiment_id"] is None
        assert call_kwargs["filter_string"] is None

        json_response = json.loads(response.get_data())
        assert len(json_response["issues"]) == 2
        assert json_response["issues"][0]["issue_id"] == "iss-1"
        assert json_response["issues"][1]["issue_id"] == "iss-2"
        assert json_response["next_page_token"] == "next-token"


def test_search_issues_with_filters():
    request_message = SearchIssues()
    request_message.experiment_id = "exp-specific"
    request_message.filter_string = "status = 'resolved' AND source_run_id = 'run-specific'"
    request_message.max_results = 50

    issues = [
        Issue(
            issue_id="iss-filtered",
            experiment_id="exp-specific",
            name="Filtered issue",
            description="Description",
            status=IssueStatus.RESOLVED,
            source_run_id="run-specific",
            created_timestamp=1234567890,
            last_updated_timestamp=1234567890,
        ),
    ]

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.search_issues.return_value = PagedList(issues, token=None)

        response = _search_issues()

        call_kwargs = mock_store.return_value.search_issues.call_args[1]
        assert call_kwargs["experiment_id"] == "exp-specific"
        assert (
            call_kwargs["filter_string"] == "status = 'resolved' AND source_run_id = 'run-specific'"
        )
        assert call_kwargs["max_results"] == 50

        json_response = json.loads(response.get_data())
        assert len(json_response["issues"]) == 1
        assert json_response["issues"][0]["issue_id"] == "iss-filtered"
        assert json_response["next_page_token"] == ""


def test_search_issues_with_pagination():
    request_message = SearchIssues()
    request_message.max_results = 10
    request_message.page_token = "token-123"

    issues = [
        Issue(
            issue_id=f"iss-{i}",
            experiment_id="exp-1",
            name=f"Issue {i}",
            description=f"Description {i}",
            status=IssueStatus.PENDING,
            created_timestamp=1234567890 + i,
            last_updated_timestamp=1234567890 + i,
        )
        for i in range(10)
    ]

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.search_issues.return_value = PagedList(issues, token="token-456")

        response = _search_issues()

        call_kwargs = mock_store.return_value.search_issues.call_args[1]
        assert call_kwargs["max_results"] == 10
        assert call_kwargs["page_token"] == "token-123"

        json_response = json.loads(response.get_data())
        assert len(json_response["issues"]) == 10
        assert json_response["next_page_token"] == "token-456"


def test_search_issues_empty_results():
    request_message = SearchIssues()

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.search_issues.return_value = PagedList([], token=None)

        response = _search_issues()

        json_response = json.loads(response.get_data())
        assert len(json_response.get("issues", [])) == 0
        assert json_response["next_page_token"] == ""


def test_search_issues_with_trace_count():
    request_message = SearchIssues()
    request_message.include_trace_count = True

    issues = [
        Issue(
            issue_id="iss-1",
            experiment_id="exp-1",
            name="Issue with traces",
            description="Has 2 traces",
            status=IssueStatus.PENDING,
            created_timestamp=1234567890,
            last_updated_timestamp=1234567890,
            trace_count=2,
        ),
        Issue(
            issue_id="iss-2",
            experiment_id="exp-1",
            name="Issue without traces",
            description="Has no traces",
            status=IssueStatus.PENDING,
            created_timestamp=1234567891,
            last_updated_timestamp=1234567891,
            trace_count=0,
        ),
    ]

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.search_issues.return_value = PagedList(issues, token=None)

        response = _search_issues()

        call_kwargs = mock_store.return_value.search_issues.call_args[1]
        assert call_kwargs["include_trace_count"] is True

        json_response = json.loads(response.get_data())
        assert len(json_response["issues"]) == 2
        assert json_response["issues"][0]["trace_count"] == 2
        assert json_response["issues"][1]["trace_count"] == 0


def test_create_issue_with_empty_lists():
    request_message = CreateIssue()
    request_message.experiment_id = "exp-123"
    request_message.name = "Test issue"
    request_message.description = "Test description"

    issue = Issue(
        issue_id="iss-empty-lists",
        experiment_id="exp-123",
        name="Test issue",
        description="Test description",
        status=IssueStatus.PENDING,
        created_timestamp=1234567890,
        last_updated_timestamp=1234567890,
    )

    with (
        app.test_request_context(json={}),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.create_issue.return_value = issue

        _create_issue()

        call_kwargs = mock_store.return_value.create_issue.call_args[1]
        # Empty lists should be passed as None
        assert call_kwargs["root_causes"] is None


def _trace_info_in_experiment(trace_id: str, experiment_id: str) -> TraceInfo:
    return TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id(experiment_id),
        request_time=1234567890,
        state=TraceState.OK,
    )


@pytest.mark.parametrize("experiment_id", ["123", 123])
def test_validate_trace_ids_in_experiment_accepts_same_experiment(experiment_id):
    store = mock.MagicMock()
    store.batch_get_trace_infos.return_value = [
        _trace_info_in_experiment("trace-1", "123"),
        _trace_info_in_experiment("trace-2", "123"),
    ]

    _validate_trace_ids_in_experiment(store, ["trace-1", "trace-2"], experiment_id)

    store.batch_get_trace_infos.assert_called_once_with(["trace-1", "trace-2"])
    store.get_trace_info.assert_not_called()


def test_validate_trace_ids_in_experiment_rejects_any_foreign_trace():
    store = mock.MagicMock()
    store.batch_get_trace_infos.return_value = [
        _trace_info_in_experiment("own-trace", "123"),
        _trace_info_in_experiment("foreign-trace", "999"),
    ]

    with pytest.raises(MlflowException, match="Not all requested traces could be accessed") as e:
        _validate_trace_ids_in_experiment(store, ["own-trace", "foreign-trace"], "123")
    assert e.value.error_code == ErrorCode.Name(PERMISSION_DENIED)


def test_validate_trace_ids_in_experiment_ignores_missing_traces():
    store = mock.MagicMock()
    store.batch_get_trace_infos.return_value = []

    _validate_trace_ids_in_experiment(store, ["missing-trace"], "123")


@pytest.mark.parametrize(
    "not_implemented_error",
    [MlflowNotImplementedException("Not implemented"), NotImplementedError("Not implemented")],
)
def test_validate_trace_ids_in_experiment_fallback_rejects_foreign_trace(not_implemented_error):
    store = mock.MagicMock()
    store.batch_get_trace_infos.side_effect = not_implemented_error
    store.get_trace_info.return_value = _trace_info_in_experiment("foreign-trace", "999")

    with pytest.raises(MlflowException, match="Not all requested traces could be accessed") as e:
        _validate_trace_ids_in_experiment(store, ["foreign-trace"], "123")
    assert e.value.error_code == ErrorCode.Name(PERMISSION_DENIED)
    store.get_trace_info.assert_called_once_with("foreign-trace")


def test_validate_trace_ids_in_experiment_fallback_ignores_missing_traces():
    store = mock.MagicMock()
    store.batch_get_trace_infos.side_effect = MlflowNotImplementedException("Not implemented")
    store.get_trace_info.side_effect = [
        MlflowException("Trace not found", error_code=RESOURCE_DOES_NOT_EXIST),
        _trace_info_in_experiment("own-trace", "123"),
    ]

    _validate_trace_ids_in_experiment(store, ["missing-trace", "own-trace"], "123")

    assert store.get_trace_info.call_count == 2


def test_validate_trace_ids_in_experiment_fallback_propagates_other_errors():
    store = mock.MagicMock()
    store.batch_get_trace_infos.side_effect = MlflowNotImplementedException("Not implemented")
    store.get_trace_info.side_effect = MlflowException("store down", error_code=INTERNAL_ERROR)

    with pytest.raises(MlflowException, match="store down"):
        _validate_trace_ids_in_experiment(store, ["trace-1"], "123")


def test_validate_trace_ids_in_experiment_fails_closed_without_any_trace_lookup():
    store = mock.MagicMock()
    store.batch_get_trace_infos.side_effect = NotImplementedError("no batch lookup")
    store.get_trace_info.side_effect = NotImplementedError("no per-trace lookup")

    with pytest.raises(NotImplementedError, match="no per-trace lookup"):
        _validate_trace_ids_in_experiment(store, ["trace-1"], "123")


def _schedule_experiment(mock_tracking_store, schedule_json, state_json=None):
    from mlflow.entities.experiment import Experiment
    from mlflow.entities.experiment_tag import ExperimentTag
    from mlflow.utils.mlflow_tags import (
        MLFLOW_ISSUE_DETECTION_SCHEDULE,
        MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE,
    )

    tags = [ExperimentTag(MLFLOW_ISSUE_DETECTION_SCHEDULE, schedule_json)] if schedule_json else []
    if state_json:
        tags.append(ExperimentTag(MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE, state_json))
    mock_tracking_store.get_experiment.return_value = Experiment(
        experiment_id="exp-123",
        name="exp",
        artifact_location="loc",
        lifecycle_stage="active",
        tags=tags,
    )


def _written_state(mock_tracking_store):
    from mlflow.utils.mlflow_tags import MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE

    for call in mock_tracking_store.set_experiment_tag.call_args_list:
        tag = call.args[1]
        if tag.key == MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE:
            return json.loads(tag.value)
    return None


def _ms(zone, *args):
    return int(datetime(*args, tzinfo=ZoneInfo(zone)).timestamp() * 1000)


def test_schedule_state_handler_answers_when_a_retimed_schedule_next_runs(mock_tracking_store):
    # The reason this endpoint exists. The dialog writes the schedule through the generic tag
    # endpoint, so without a call like this nothing on the server knows a schedule was saved and
    # the next run is computed only by the following dispatcher pass -- up to a quarter of an
    # hour of having nothing to show.
    saved_at = _ms("UTC", 2026, 5, 4, 15, 59)
    _schedule_experiment(
        mock_tracking_store,
        json.dumps({
            "version": 1,
            "cadence": "daily",
            "timezone": "UTC",
            "paused": False,
            "fireTime": "16:00",
            "weekday": 0,
        }),
        json.dumps({
            "version": 1,
            "lastFireTimeMs": _ms("UTC", 2026, 5, 4, 9),
            "timing": "daily|09:00|0|UTC",
        }),
    )

    with (
        mock.patch("mlflow.utils.time.get_current_time_millis", return_value=saved_at),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/issues/schedule/state", json={"experiment_id": "exp-123"}
        )

    assert resp.status_code == 200
    # Today's 16:00, a minute away -- not tomorrow's. The save is the moment of the edit, so the
    # anchor is exact here, where a dispatcher pass can only bound it by the previous pass.
    assert resp.get_json()["next_fire_time_ms"] == _ms("UTC", 2026, 5, 4, 16)
    state = _written_state(mock_tracking_store)
    assert state["timing"] == "daily|16:00|0|UTC"
    assert state["lastFireTimeMs"] == saved_at


def test_schedule_state_handler_anchors_a_schedule_the_server_has_not_seen(mock_tracking_store):
    saved_at = _ms("UTC", 2026, 5, 4, 10)
    _schedule_experiment(
        mock_tracking_store,
        json.dumps({
            "version": 1,
            "cadence": "daily",
            "timezone": "UTC",
            "paused": False,
            "fireTime": "16:00",
            "weekday": 0,
        }),
    )

    with (
        mock.patch("mlflow.utils.time.get_current_time_millis", return_value=saved_at),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/issues/schedule/state", json={"experiment_id": "exp-123"}
        )

    assert resp.get_json()["next_fire_time_ms"] == _ms("UTC", 2026, 5, 4, 16)
    assert _written_state(mock_tracking_store)["timing"] == "daily|16:00|0|UTC"


def test_schedule_state_handler_leaves_an_unchanged_schedule_alone(mock_tracking_store):
    # Called on every save, including ones that changed the model or the filters. Rewriting the
    # state then would re-anchor a schedule nobody retimed and delay its next occurrence.
    next_run = _ms("UTC", 2026, 5, 5, 16)
    _schedule_experiment(
        mock_tracking_store,
        json.dumps({
            "version": 1,
            "cadence": "daily",
            "timezone": "UTC",
            "paused": False,
            "fireTime": "16:00",
            "weekday": 0,
        }),
        json.dumps({
            "version": 1,
            "lastFireTimeMs": _ms("UTC", 2026, 5, 4, 16),
            "timing": "daily|16:00|0|UTC",
            "nextFireTimeMs": next_run,
        }),
    )

    with app.test_client() as c:
        resp = c.post(
            "/ajax-api/3.0/mlflow/issues/schedule/state", json={"experiment_id": "exp-123"}
        )

    assert resp.get_json()["next_fire_time_ms"] == next_run
    assert _written_state(mock_tracking_store) is None


def test_schedule_state_handler_reports_no_next_run_without_a_schedule(mock_tracking_store):
    _schedule_experiment(mock_tracking_store, None)

    with app.test_client() as c:
        resp = c.post(
            "/ajax-api/3.0/mlflow/issues/schedule/state", json={"experiment_id": "exp-123"}
        )

    assert resp.status_code == 200
    assert resp.get_json()["next_fire_time_ms"] is None
    assert _written_state(mock_tracking_store) is None


def _make_detect_issues_job(job_id: str = "job-detect-1") -> JobEntity:
    return JobEntity(
        job_id=job_id,
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890000,
        status_details=None,
    )


def _detection_experiment(tags=None):
    experiment = mock.MagicMock()
    experiment.experiment_id = "exp-123"
    experiment.tags = tags or {}
    return experiment


def _detection_schedule_tags(model: ScheduleModel) -> dict[str, str]:
    schedule = DetectionSchedule(cadence=DetectionCadence.DAILY, model=model)
    return {MLFLOW_ISSUE_DETECTION_SCHEDULE: schedule.to_json()}


@pytest.fixture
def detect_issues_client():
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-detect-1"
    mock_run.info.start_time = 1700000000000
    client = mock.MagicMock()
    client.create_run.return_value = mock_run
    with mock.patch("mlflow.server.handlers.MlflowClient", return_value=client):
        yield client


def test_detect_issues_handler_starts_a_run(monkeypatch, mock_tracking_store, detect_issues_client):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "server-key")
    mock_tracking_store.get_experiment.return_value = _detection_experiment({
        MLFLOW_ISSUE_DETECTION_PRIORITIES: json.dumps({
            "categories": {"correctness": True, "safety": True, "latency": False},
            "instructions": "Focus on refunds.",
        })
    })

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={
                "experiment_id": "exp-123",
                "filter_string": "trace.status = 'ERROR'",
                "model": "openai:/gpt-5-mini",
            },
        )

    assert resp.status_code == 200
    assert resp.get_json() == {
        "issue_detection_run": {
            "run_id": "run-detect-1",
            "experiment_id": "exp-123",
            "status": "running",
            "start_time": 1700000000000,
        }
    }
    detect_issues_client.create_run.assert_called_once_with(
        experiment_id="exp-123",
        tags={
            MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_ISSUE_DETECTION,
            "categories": "correctness,safety",
            "model": "openai:/gpt-5-mini",
        },
    )
    submit_kwargs = mock_submit_job.call_args.kwargs
    assert submit_kwargs["function"] is invoke_issue_detection_job
    assert submit_kwargs["params"] == {
        "experiment_id": "exp-123",
        # None has the job sample the traces matching the filter.
        "trace_ids": None,
        "categories": ["correctness", "safety"],
        "run_id": "run-detect-1",
        "model": "openai:/gpt-5-mini",
        "instructions": "Focus on refunds.",
        "username": None,
        "filter_string": "trace.status = 'ERROR'",
    }
    # The server's own key is read from its environment by the job; nothing is passed along.
    assert submit_kwargs["extra_envs"] is None
    detect_issues_client.set_tag.assert_called_once_with(
        "run-detect-1", "mlflow.issueDetection.jobId", "job-detect-1"
    )
    detect_issues_client.set_terminated.assert_not_called()


def test_detect_issues_handler_runs_a_gateway_model_without_a_server_key(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/my-endpoint"},
        )

    assert resp.status_code == 200
    tags = detect_issues_client.create_run.call_args.kwargs["tags"]
    assert tags["model"] == "gateway:/my-endpoint"
    assert tags["endpoint_name"] == "my-endpoint"
    submit_kwargs = mock_submit_job.call_args.kwargs
    assert submit_kwargs["params"]["model"] == "gateway:/my-endpoint"
    # An unset filter reaches the job as None, which then samples the newest traces.
    assert submit_kwargs["params"]["filter_string"] is None
    assert submit_kwargs["extra_envs"] is None


@pytest.mark.parametrize(
    "model", ["OpenAI:/gpt-5-mini", " openai:/gpt-5-mini ", "openai :/ gpt-5-mini"]
)
def test_detect_issues_handler_normalizes_the_model(
    monkeypatch, mock_tracking_store, detect_issues_client, model
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "server-key")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect", json={"experiment_id": "exp-123", "model": model}
        )

    assert resp.status_code == 200
    assert detect_issues_client.create_run.call_args.kwargs["tags"]["model"] == "openai:/gpt-5-mini"
    assert mock_submit_job.call_args.kwargs["params"]["model"] == "openai:/gpt-5-mini"


def test_detect_issues_handler_runs_bedrock_on_the_servers_aws_credentials(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    # Bedrock is authenticated by a set of variables rather than one API key, and the server
    # having them is enough: the job reads them from its environment, so nothing is passed along.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test-access-key")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-secret-key")
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    model = "bedrock:/anthropic.claude-3-5-sonnet-20241022-v2:0"

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect", json={"experiment_id": "exp-123", "model": model}
        )

    assert resp.status_code == 200
    submit_kwargs = mock_submit_job.call_args.kwargs
    assert submit_kwargs["params"]["model"] == model
    assert submit_kwargs["extra_envs"] is None


@pytest.mark.parametrize(
    "saved_model",
    [
        ScheduleModel(provider="openai", model="gpt-5", secret_id="secret-1"),
        ScheduleModel(endpoint_name="saved-endpoint"),
    ],
    ids=["provider_model_and_secret", "gateway_endpoint"],
)
def test_detect_issues_handler_requires_a_model_whatever_the_schedule_saved(
    monkeypatch, mock_tracking_store, detect_issues_client, saved_model
):
    # The model and the secret saved in the detection schedule belong to the scheduled runs. A
    # request never falls back to them, so one without a model is refused and no secret is read.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.setenv("OPENAI_API_KEY", "server-key")
    mock_tracking_store.get_experiment.return_value = _detection_experiment(
        _detection_schedule_tags(saved_model)
    )

    with (
        mock.patch("mlflow.genai.discovery.job._fetch_provider_credentials") as mock_fetch_creds,
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detect", json={"experiment_id": "exp-123"})

    assert resp.status_code == 400
    assert resp.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "Missing value for required parameter 'model'" in resp.get_json()["message"]
    mock_fetch_creds.assert_not_called()
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_runs_a_provider_model_on_a_named_secret(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    # The Issues tab's dialog names the stored secret it picked, which takes precedence over the
    # server's own key. The schedule's model and secret play no part.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    mock_tracking_store.get_experiment.return_value = _detection_experiment(
        _detection_schedule_tags(
            ScheduleModel(provider="anthropic", model="claude", secret_id="schedule-secret")
        )
    )

    with (
        mock.patch(
            "mlflow.genai.discovery.job._fetch_provider_credentials",
            return_value={"OPENAI_API_KEY": "stored-key"},
        ) as mock_fetch_creds,
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "OpenAI:/gpt-5", "secret_id": "secret-1"},
        )

    assert resp.status_code == 200
    mock_fetch_creds.assert_called_once_with(mock_tracking_store, "openai", "secret-1")
    submit_kwargs = mock_submit_job.call_args.kwargs
    assert submit_kwargs["params"]["model"] == "openai:/gpt-5"
    assert submit_kwargs["extra_envs"] == {"OPENAI_API_KEY": "stored-key"}


@pytest.mark.parametrize(
    "body",
    [
        {"experiment_id": "exp-123", "model": "gateway:/e", "secret_id": "secret-1"},
        {"experiment_id": "exp-123", "model": "Gateway:/e", "secret_id": "secret-1"},
        # Read as the run reads the model, which drops whitespace around the provider.
        {"experiment_id": "exp-123", "model": " gateway:/e", "secret_id": "secret-1"},
        {"experiment_id": "exp-123", "model": "gateway :/e", "secret_id": "secret-1"},
    ],
)
def test_detect_issues_handler_rejects_a_secret_with_a_gateway_model(
    monkeypatch, mock_tracking_store, detect_issues_client, body
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch("mlflow.genai.discovery.job._fetch_provider_credentials") as mock_fetch_creds,
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detect", json=body)

    assert resp.status_code == 400
    assert "`secret_id` needs a `model`" in resp.get_json()["message"]
    mock_fetch_creds.assert_not_called()
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_starts_a_run_on_a_secret_that_adds_no_credentials(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    # A Bedrock secret that uses the server's own AWS identity gives the job nothing to add to its
    # environment. That is a valid secret, so the run starts.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch(
            "mlflow.genai.discovery.job._fetch_provider_credentials", return_value={}
        ) as mock_fetch_creds,
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "bedrock:/claude", "secret_id": "secret-1"},
        )

    assert resp.status_code == 200
    mock_fetch_creds.assert_called_once_with(mock_tracking_store, "bedrock", "secret-1")
    submit_kwargs = mock_submit_job.call_args.kwargs
    assert submit_kwargs["params"]["model"] == "bedrock:/claude"
    assert submit_kwargs["extra_envs"] == {}


def test_detect_issues_handler_rejects_a_secret_for_an_unsupported_provider(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch("mlflow.genai.discovery.job._fetch_provider_credentials") as mock_fetch_creds,
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "nope:/m", "secret_id": "secret-1"},
        )

    assert resp.status_code == 400
    assert "Unsupported provider 'nope'" in resp.get_json()["message"]
    # The secret isn't decrypted for a provider it can't serve.
    mock_fetch_creds.assert_not_called()
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def _trace_info_in(trace_id: str, experiment_id: str) -> TraceInfo:
    return TraceInfo(
        trace_id=trace_id,
        trace_location=EntityTraceLocation.from_experiment_id(experiment_id),
        request_time=1234567890,
        state=TraceState.OK,
    )


def test_detect_issues_handler_analyzes_the_given_traces(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    mock_tracking_store.batch_get_trace_infos.return_value = [
        _trace_info_in("trace-1", "exp-123"),
        _trace_info_in("trace-2", "exp-123"),
    ]

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "trace_ids": ["trace-1", "trace-2", "trace-1"],
            },
        )

    assert resp.status_code == 200
    mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["trace-1", "trace-2"])
    assert detect_issues_client.create_run.call_args.kwargs["tags"]["total_traces"] == "2"
    params = mock_submit_job.call_args.kwargs["params"]
    assert params["trace_ids"] == ["trace-1", "trace-2"]
    assert params["filter_string"] is None


def test_detect_issues_handler_rejects_trace_ids_that_arent_strings(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "trace_ids": [{"trace_id": "trace-1"}],
            },
        )

    assert resp.status_code == 400
    assert resp.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    mock_tracking_store.batch_get_trace_infos.assert_not_called()
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_rejects_trace_ids_that_dont_exist(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    mock_tracking_store.batch_get_trace_infos.return_value = [_trace_info_in("trace-1", "exp-123")]

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "trace_ids": ["trace-1", "trace-typo"],
            },
        )

    assert resp.status_code == 400
    assert resp.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    message = resp.get_json()["message"]
    assert "1 of `trace_ids` not found in experiment exp-123: trace-typo" in message
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_rejects_traces_from_another_experiment(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    mock_tracking_store.batch_get_trace_infos.return_value = [
        _trace_info_in("trace-1", "exp-123"),
        _trace_info_in("trace-2", "exp-999"),
    ]

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "trace_ids": ["trace-1", "trace-2"],
            },
        )

    assert resp.status_code == 403
    assert resp.get_json()["error_code"] == "PERMISSION_DENIED"
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


@pytest.mark.parametrize(
    ("body", "env", "tags", "error_code", "message"),
    [
        pytest.param(
            {
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "trace_ids": [f"trace-{i}" for i in range(501)],
            },
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "`trace_ids` can name at most 500 traces, got 501",
            id="too_many_trace_ids",
        ),
        pytest.param(
            {
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "filter_string": "trace.status = 'ERROR'",
                "trace_ids": ["trace-1"],
            },
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "Set at most one of `filter_string` and `trace_ids`",
            id="filter_and_trace_ids",
        ),
        pytest.param(
            {"experiment_id": "exp-123"},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "Missing value for required parameter 'model'",
            id="no_model",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "openai:/gpt-5-mini"},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "No API key available for provider 'openai'",
            id="no_server_key",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "unknown:/some-model"},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "Unsupported provider 'unknown'",
            id="unsupported_provider",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "gpt-5-mini"},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "Malformed model uri",
            id="malformed_model",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "gateway:/e", "filter_string": "status ="},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "Invalid clause(s) in filter string",
            id="malformed_filter",
        ),
        pytest.param(
            {
                "experiment_id": "exp-123",
                "model": "gateway:/e",
                "filter_string": "trace.name rlike '^predict'",
            },
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "RLIKE operator is not supported",
            id="disabled_rlike",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "gateway:/e"},
            {"MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "false"},
            {},
            "FEATURE_DISABLED",
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION",
            id="job_execution_disabled",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "t" * 65},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "`idempotency_token` can be at most 64 characters, got 65",
            id="long_idempotency_token",
        ),
        pytest.param(
            {"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "a\nb"},
            {},
            {},
            "INVALID_PARAMETER_VALUE",
            "`idempotency_token` must not contain control characters",
            id="idempotency_token_with_a_control_character",
        ),
    ],
)
def test_detect_issues_handler_rejects_before_creating_a_run(
    monkeypatch, mock_tracking_store, detect_issues_client, body, env, tags, error_code, message
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    mock_tracking_store.db_type = SQLITE
    mock_tracking_store.get_experiment.return_value = _detection_experiment(tags)

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detect", json=body)

    assert resp.status_code == 400
    assert resp.get_json()["error_code"] == error_code
    assert message in resp.get_json()["message"]
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_starts_a_run_while_another_is_in_flight(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()
        ) as mock_submit_job,
        mock.patch(
            "mlflow.genai.discovery.utils.in_flight_scheduled_detection_run",
            return_value="run-in-flight",
        ) as mock_in_flight,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e"},
        )

    assert resp.status_code == 200
    mock_in_flight.assert_not_called()
    mock_tracking_store.search_runs.assert_not_called()
    detect_issues_client.create_run.assert_called_once()
    mock_submit_job.assert_called_once()


def _idempotency_key(caller: str, token: str) -> str:
    return hashlib.sha256(f"{caller}\0{token}".encode()).hexdigest()


def _earlier_detection_run(status="RUNNING", end_time=None, tags=None):
    run = mock.MagicMock()
    run.info.run_id = "run-earlier"
    run.info.experiment_id = "exp-123"
    run.info.status = status
    run.info.start_time = 1690000000000
    run.info.end_time = end_time
    run.data.tags = {MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_ISSUE_DETECTION, **(tags or {})}
    return run


def test_detect_issues_handler_tags_a_new_run_with_the_idempotency_key(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    mock_tracking_store.search_runs.return_value = []

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()),
        mock.patch("mlflow.server.handlers._get_request_username", return_value="alice"),
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "t-1"},
        )

    assert resp.status_code == 200
    key = _idempotency_key("alice", "t-1")
    search_kwargs = mock_tracking_store.search_runs.call_args.kwargs
    assert search_kwargs["experiment_ids"] == ["exp-123"]
    assert search_kwargs["filter_string"] == (
        f"tags.`{MLFLOW_ISSUE_DETECTION_IDEMPOTENCY_KEY}` = '{key}'"
    )
    # The token itself isn't stored: only the hash, which also names the caller.
    tags = detect_issues_client.create_run.call_args.kwargs["tags"]
    assert tags[MLFLOW_ISSUE_DETECTION_IDEMPOTENCY_KEY] == key
    assert "t-1" not in tags.values()


@pytest.mark.parametrize(
    ("earlier", "expected"),
    [
        (_earlier_detection_run(), {"status": "running"}),
        (
            _earlier_detection_run("FINISHED", end_time=1690000900000),
            {"status": "succeeded", "end_time": 1690000900000},
        ),
        (
            _earlier_detection_run(
                "FAILED",
                end_time=1690000900000,
                tags={MLFLOW_ISSUE_DETECTION_ERROR: "MlflowException: bad key"},
            ),
            {
                "status": "failed",
                "end_time": 1690000900000,
                "error_message": "MlflowException: bad key",
            },
        ),
    ],
    ids=["running", "succeeded", "failed"],
)
def test_detect_issues_handler_returns_the_run_an_earlier_request_with_the_token_started(
    monkeypatch, mock_tracking_store, detect_issues_client, earlier, expected, mock_job_store
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    mock_tracking_store.search_runs.return_value = [earlier]
    mock_tracking_store.get_run.return_value = earlier

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "t-1"},
        )

    assert resp.status_code == 200
    assert resp.get_json() == {
        "issue_detection_run": {
            "run_id": "run-earlier",
            "experiment_id": "exp-123",
            "start_time": 1690000000000,
            **expected,
        }
    }
    detect_issues_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_detect_issues_handler_reports_a_retried_runs_canceled_job(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    # A retry reports the run as GetIssueDetectionRun does, so a run whose job was just canceled
    # reads as canceled even before its worker settles it.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    earlier = _earlier_detection_run(tags={MLFLOW_ISSUE_DETECTION_JOB_ID: "job-detect-1"})
    mock_tracking_store.search_runs.return_value = [earlier]
    mock_tracking_store.get_run.return_value = earlier
    job = JobEntity(
        job_id="job-detect-1",
        creation_time=1690000000000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123", "run_id": "run-earlier"}',
        timeout=None,
        status=JobStatus.CANCELED,
        result=None,
        retry_count=0,
        last_update_time=1690000500000,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=job),
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "t-1"},
        )

    run = resp.get_json()["issue_detection_run"]
    assert (run["status"], run["end_time"]) == ("canceled", 1690000500000)
    detect_issues_client.create_run.assert_not_called()


def test_detect_issues_handler_ignores_a_non_detection_run_with_the_key(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    other = _earlier_detection_run()
    other.data.tags = {}
    mock_tracking_store.search_runs.return_value = [other]

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()),
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e", "idempotency_token": "t-1"},
        )

    assert resp.get_json()["issue_detection_run"]["run_id"] == "run-detect-1"
    detect_issues_client.create_run.assert_called_once()


def test_detect_issues_idempotency_key_is_scoped_to_the_caller():
    from mlflow.server.handlers import _detection_idempotency_key

    with mock.patch("mlflow.server.handlers._get_request_username", return_value="alice"):
        alice = _detection_idempotency_key("t-1")
    with mock.patch("mlflow.server.handlers._get_request_username", return_value="bob"):
        bob = _detection_idempotency_key("t-1")
    with mock.patch("mlflow.server.handlers._get_request_username", return_value=None):
        nobody = _detection_idempotency_key("t-1")

    assert len({alice, bob, nobody}) == 3
    assert alice == _idempotency_key("alice", "t-1")


def test_detect_issues_handler_fails_the_run_when_submission_fails(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job",
            side_effect=MlflowException("queue unavailable", error_code=INTERNAL_ERROR),
        ),
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e"},
        )

    assert resp.get_json()["error_code"] == "INTERNAL_ERROR"
    detect_issues_client.set_tag.assert_called_once_with(
        "run-detect-1", "mlflow.issueDetection.error", "MlflowException: queue unavailable"
    )
    detect_issues_client.set_terminated.assert_called_once_with("run-detect-1", "FAILED")


def test_detect_issues_handler_keeps_the_run_when_recording_its_job_fails(
    monkeypatch, mock_tracking_store, detect_issues_client
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_experiment.return_value = _detection_experiment()
    detect_issues_client.set_tag.side_effect = MlflowException("store unavailable")

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=_make_detect_issues_job()),
        app.test_client() as c,
    ):
        resp = c.post(
            "/api/3.0/mlflow/issues/detect",
            json={"experiment_id": "exp-123", "model": "gateway:/e"},
        )

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "running"
    # The queued job ends the run itself.
    detect_issues_client.set_terminated.assert_not_called()


def test_detect_issues_handler_requires_an_experiment_id(mock_tracking_store, detect_issues_client):
    with app.test_client() as c:
        resp = c.post("/api/3.0/mlflow/issues/detect", json={"model": "gateway:/e"})

    assert resp.status_code == 400
    assert resp.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
    detect_issues_client.create_run.assert_not_called()


def _detection_run(status="RUNNING", end_time=None, tags=None, run_type="issue_detection"):
    run = mock.MagicMock()
    run.info.run_id = "run-detect-1"
    run.info.experiment_id = "exp-123"
    run.info.status = status
    run.info.start_time = 1700000000000
    run.info.end_time = end_time
    run.data.tags = {
        MLFLOW_RUN_TYPE: run_type,
        "mlflow.issueDetection.jobId": "job-detect-1",
        **(tags or {}),
    }
    return run


def _detection_job(
    status,
    last_update_time=1700000500000,
    error_message=None,
    job_name="invoke_issue_detection",
    params='{"experiment_id": "exp-123", "run_id": "run-detect-1"}',
):
    return JobEntity(
        job_id="job-detect-1",
        creation_time=1700000000000,
        job_name=job_name,
        params=params,
        timeout=None,
        status=status,
        result=None,
        retry_count=0,
        last_update_time=last_update_time,
        status_details=None,
        error_message=error_message,
    )


@pytest.mark.parametrize(
    ("run", "job", "expected"),
    [
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.PENDING),
            {"status": "running"},
            id="waiting_for_a_worker",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.RUNNING),
            {"status": "running"},
            id="under_way",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.NEEDS_RECOVERY),
            {"status": "running"},
            id="worker_died_and_job_is_recovering",
        ),
        pytest.param(
            _detection_run(status="FINISHED", end_time=1700000900000),
            _detection_job(JobStatus.SUCCEEDED),
            {"status": "succeeded", "end_time": 1700000900000},
            id="finished",
        ),
        pytest.param(
            _detection_run(
                status="FAILED",
                end_time=1700000900000,
                tags={"mlflow.issueDetection.error": "MlflowException: bad key"},
            ),
            _detection_job(JobStatus.FAILED, error_message="Traceback ..."),
            {
                "status": "failed",
                "end_time": 1700000900000,
                "error_message": "MlflowException: bad key",
            },
            id="failed_with_the_run_reason",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.FAILED, error_message="Traceback: worker crashed"),
            {
                "status": "failed",
                "end_time": 1700000500000,
                "error_message": "The run's job failed without recording why.",
            },
            id="job_failed_without_settling_the_run",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.TIMEOUT),
            {"status": "failed", "end_time": 1700000500000, "error_message": "The run timed out."},
            id="timed_out",
        ),
        pytest.param(
            _detection_run(status="KILLED", end_time=1700000900000),
            _detection_job(JobStatus.CANCELED),
            {"status": "canceled", "end_time": 1700000900000},
            id="canceled",
        ),
        pytest.param(
            _detection_run(status="FINISHED", end_time=1700000900000),
            _detection_job(JobStatus.CANCELED),
            {"status": "canceled", "end_time": 1700000900000},
            id="canceled_then_finished_by_its_worker",
        ),
        pytest.param(
            _detection_run(
                status="FAILED",
                end_time=1700000900000,
                tags={"mlflow.issueDetection.error": "MlflowException: interrupted"},
            ),
            _detection_job(JobStatus.CANCELED),
            {"status": "canceled", "end_time": 1700000900000},
            id="canceled_then_failed_by_its_worker",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(JobStatus.CANCELED),
            {"status": "canceled", "end_time": 1700000500000},
            id="canceled_job_before_the_run_settled",
        ),
        pytest.param(_detection_run(), None, {"status": "running"}, id="no_job_yet"),
        pytest.param(
            _detection_run(),
            _detection_job(
                JobStatus.SUCCEEDED,
                job_name="scheduled_issue_detection",
                params='{"experiment_id": "exp-123", "window_lower_bound_ms": 0}',
            ),
            {"status": "succeeded", "end_time": 1700000500000},
            id="scheduled_job_of_the_experiment",
        ),
        # The run's job tag can be rewritten by anyone who can update the run, so a job that
        # isn't this run's detection job doesn't leak its status or error.
        pytest.param(
            _detection_run(),
            _detection_job(
                JobStatus.FAILED,
                error_message="someone else's error",
                params='{"experiment_id": "exp-123", "run_id": "another-run"}',
            ),
            {"status": "running"},
            id="job_of_another_run",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(
                JobStatus.FAILED,
                error_message="someone else's error",
                params='{"experiment_id": "exp-999"}',
                job_name="scheduled_issue_detection",
            ),
            {"status": "running"},
            id="job_of_another_experiment",
        ),
        pytest.param(
            _detection_run(),
            _detection_job(
                JobStatus.FAILED, error_message="someone else's error", job_name="invoke_scorer"
            ),
            {"status": "running"},
            id="job_that_isnt_a_detection_job",
        ),
    ],
)
def test_get_issue_detection_run_handler_describes_the_run(
    mock_tracking_store, run, job, expected, mock_job_store
):
    mock_tracking_store.get_run.return_value = run
    get_job_kwargs = (
        {"return_value": job}
        if job
        else {"side_effect": MlflowException("gone", error_code=RESOURCE_DOES_NOT_EXIST)}
    )
    with (
        mock.patch("mlflow.server.jobs.get_job", **get_job_kwargs),
        app.test_client() as c,
    ):
        resp = c.get("/api/3.0/mlflow/issues/detection-runs/run-detect-1")

    assert resp.status_code == 200
    assert resp.get_json() == {
        "issue_detection_run": {
            "run_id": "run-detect-1",
            "experiment_id": "exp-123",
            "start_time": 1700000000000,
            **expected,
        }
    }


def test_get_issue_detection_run_handler_rejects_other_runs(mock_tracking_store):
    mock_tracking_store.get_run.return_value = _detection_run(run_type="genai_evaluate")

    with mock.patch("mlflow.server.jobs.get_job") as mock_get_job, app.test_client() as c:
        resp = c.get("/api/3.0/mlflow/issues/detection-runs/run-detect-1")

    assert resp.status_code == 404
    assert resp.get_json()["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    mock_get_job.assert_not_called()


def test_cancel_issue_detection_run_handler_cancels_the_job_and_kills_the_run(
    mock_tracking_store,
):
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="KILLED", end_time=1700000900000),
    ]

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_detection_job(JobStatus.RUNNING)),
        mock.patch(
            "mlflow.server.jobs.cancel_job", return_value=_detection_job(JobStatus.CANCELED)
        ) as mock_cancel_job,
        mock.patch("mlflow.server.handlers.get_current_time_millis", return_value=1700000900000),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_cancel_job.assert_called_once_with("job-detect-1")
    mock_tracking_store.update_run_info.assert_called_once_with(
        "run-detect-1", RunStatus.KILLED, end_time=1700000900000, run_name=None
    )


def test_cancel_issue_detection_run_handler_fails_when_the_job_was_not_canceled(
    mock_tracking_store,
):
    mock_tracking_store.get_run.return_value = _detection_run()

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_detection_job(JobStatus.RUNNING)),
        mock.patch(
            "mlflow.server.jobs.cancel_job",
            side_effect=MlflowException("job store unavailable", error_code=INTERNAL_ERROR),
        ),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 500
    assert resp.get_json()["error_code"] == "INTERNAL_ERROR"
    # The job is still going, so the run is left for it to end.
    mock_tracking_store.update_run_info.assert_not_called()


def test_cancel_issue_detection_run_handler_returns_an_ended_run_unchanged(mock_tracking_store):
    mock_tracking_store.get_run.return_value = _detection_run(
        status="FINISHED", end_time=1700000900000
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_detection_job(JobStatus.SUCCEEDED)),
        mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "succeeded"
    mock_cancel_job.assert_not_called()
    mock_tracking_store.update_run_info.assert_not_called()


def test_cancel_issue_detection_run_handler_leaves_a_run_whose_job_just_ended(
    mock_tracking_store,
):
    # The job finished between the read and the cancel, and settled the run itself; marking the
    # run KILLED would overwrite that.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(status="FINISHED", end_time=1700000900000),
    ]

    with (
        mock.patch(
            "mlflow.server.jobs.get_job",
            side_effect=[_detection_job(JobStatus.RUNNING), _detection_job(JobStatus.SUCCEEDED)],
        ),
        mock.patch(
            "mlflow.server.jobs.cancel_job",
            side_effect=MlflowException("cannot cancel", error_code=INVALID_PARAMETER_VALUE),
        ),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "succeeded"
    mock_tracking_store.update_run_info.assert_not_called()


def test_cancel_issue_detection_run_handler_kills_a_run_without_a_job(
    mock_tracking_store, mock_job_store
):
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="KILLED", end_time=1700000900000),
    ]

    with (
        mock.patch(
            "mlflow.server.jobs.get_job",
            side_effect=MlflowException("gone", error_code=RESOURCE_DOES_NOT_EXIST),
        ),
        mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_cancel_job.assert_not_called()
    assert mock_tracking_store.update_run_info.call_args.args[:2] == (
        "run-detect-1",
        RunStatus.KILLED,
    )


def test_cancel_issue_detection_run_handler_settles_a_run_its_ended_job_left_running(
    mock_tracking_store,
):
    # The job timed out, or its worker died, without settling the run.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="FAILED", end_time=1700000500000),
    ]

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_detection_job(JobStatus.TIMEOUT)),
        mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    run = resp.get_json()["issue_detection_run"]
    assert run["status"] == "failed"
    assert run["error_message"] == "The run timed out."
    mock_cancel_job.assert_not_called()
    mock_tracking_store.update_run_info.assert_called_once_with(
        "run-detect-1", RunStatus.FAILED, end_time=1700000500000, run_name=None
    )


def test_cancel_issue_detection_run_handler_ignores_a_job_that_isnt_the_runs(
    mock_tracking_store, mock_job_store
):
    # Anyone who can update the run can retag it, so a job of another run is never canceled.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="KILLED", end_time=1700000900000),
    ]

    with (
        mock.patch(
            "mlflow.server.jobs.get_job",
            return_value=_detection_job(
                JobStatus.RUNNING, params='{"experiment_id": "exp-123", "run_id": "another-run"}'
            ),
        ),
        mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_cancel_job.assert_not_called()
    assert mock_tracking_store.update_run_info.call_args.args[:2] == (
        "run-detect-1",
        RunStatus.KILLED,
    )


@pytest.mark.parametrize("ended", [JobStatus.FAILED, JobStatus.TIMEOUT])
def test_cancel_issue_detection_run_handler_settles_a_run_whose_job_failed_meanwhile(
    mock_tracking_store, ended
):
    # The job failed between the read and the cancel, without settling the run.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="FAILED", end_time=1700000500000),
    ]

    with (
        mock.patch(
            "mlflow.server.jobs.get_job",
            side_effect=[_detection_job(JobStatus.RUNNING), _detection_job(ended)],
        ),
        mock.patch(
            "mlflow.server.jobs.cancel_job",
            side_effect=MlflowException("cannot cancel", error_code=INVALID_PARAMETER_VALUE),
        ),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "failed"
    mock_tracking_store.update_run_info.assert_called_once_with(
        "run-detect-1", RunStatus.FAILED, end_time=1700000500000, run_name=None
    )


def _untagged_detection_run(**kwargs):
    run = _detection_run(**kwargs)
    del run.data.tags["mlflow.issueDetection.jobId"]
    return run


def test_cancel_issue_detection_run_handler_finds_the_job_of_a_run_not_yet_tagged(
    mock_tracking_store, mock_job_store
):
    # The run is tagged with its job only after the job is submitted, and best effort. Canceling
    # in that window must still stop the job, or it could finish the run over the cancellation.
    mock_tracking_store.get_run.side_effect = [
        _untagged_detection_run(),
        _untagged_detection_run(),
        _untagged_detection_run(status="KILLED", end_time=1700000900000),
    ]
    mock_job_store.list_jobs.return_value = iter([_detection_job(JobStatus.RUNNING)])

    with (
        mock.patch("mlflow.server.jobs.get_job") as mock_get_job,
        mock.patch(
            "mlflow.server.jobs.cancel_job", return_value=_detection_job(JobStatus.CANCELED)
        ) as mock_cancel_job,
        mock.patch("mlflow.server.handlers.get_current_time_millis", return_value=1700000900000),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_get_job.assert_not_called()
    mock_cancel_job.assert_called_once_with("job-detect-1")
    # Bounded to the run's own ad hoc detection jobs, created since the run started.
    mock_job_store.list_jobs.assert_called_once_with(
        job_name="invoke_issue_detection",
        begin_timestamp=1700000000000,
        params={"run_id": "run-detect-1"},
    )


def test_cancel_issue_detection_run_handler_finds_the_real_job_of_a_retagged_run(
    mock_tracking_store, mock_job_store
):
    # A tag pointing at another run's job is ignored, and the run's own job is still stopped.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="KILLED", end_time=1700000900000),
    ]
    own = _detection_job(JobStatus.RUNNING)
    mock_job_store.list_jobs.return_value = iter([own])

    with (
        mock.patch(
            "mlflow.server.jobs.get_job",
            return_value=_detection_job(
                JobStatus.RUNNING, params='{"experiment_id": "exp-123", "run_id": "another-run"}'
            ),
        ),
        mock.patch(
            "mlflow.server.jobs.cancel_job", return_value=_detection_job(JobStatus.CANCELED)
        ) as mock_cancel_job,
        mock.patch("mlflow.server.handlers.get_current_time_millis", return_value=1700000900000),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_cancel_job.assert_called_once_with(own.job_id)


def test_get_issue_detection_run_handler_reads_the_job_of_a_run_not_yet_tagged(
    mock_tracking_store, mock_job_store
):
    mock_tracking_store.get_run.return_value = _untagged_detection_run()
    mock_job_store.list_jobs.return_value = iter([_detection_job(JobStatus.FAILED)])

    with app.test_client() as c:
        resp = c.get("/api/3.0/mlflow/issues/detection-runs/run-detect-1")

    assert resp.get_json()["issue_detection_run"]["status"] == "failed"


def test_get_issue_detection_run_handler_skips_the_job_lookup_for_a_settled_run(
    mock_tracking_store, mock_job_store
):
    # A settled run already says how it ended, so it isn't worth reading the job store for.
    mock_tracking_store.get_run.return_value = _untagged_detection_run(
        status="FINISHED", end_time=1700000900000
    )

    with app.test_client() as c:
        resp = c.get("/api/3.0/mlflow/issues/detection-runs/run-detect-1")

    assert resp.get_json()["issue_detection_run"]["status"] == "succeeded"
    mock_job_store.list_jobs.assert_not_called()


def _scheduled_job(status):
    return _detection_job(
        status,
        job_name="scheduled_issue_detection",
        params='{"experiment_id": "exp-123", "window_lower_bound_ms": 0}',
    )


def _newer_attempt():
    newer = mock.MagicMock()
    newer.info.run_id = "run-detect-2"
    newer.info.start_time = 1700000300000
    return newer


@pytest.mark.parametrize("job_status", [JobStatus.RUNNING, JobStatus.SUCCEEDED])
def test_get_issue_detection_run_handler_reports_a_scheduled_run_its_job_left_behind(
    mock_tracking_store, job_status
):
    # The worker died, the job was queued again, and its rerun created a newer run. The job's
    # status describes that attempt, so the run left RUNNING reads as failed when it was replaced.
    mock_tracking_store.get_run.return_value = _detection_run()
    mock_tracking_store.search_runs.return_value = [_newer_attempt()]

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_scheduled_job(job_status)),
        app.test_client() as c,
    ):
        resp = c.get("/api/3.0/mlflow/issues/detection-runs/run-detect-1")

    run = resp.get_json()["issue_detection_run"]
    assert run["status"] == "failed"
    assert run["end_time"] == 1700000300000
    assert "continued in run run-detect-2" in run["error_message"]
    search = mock_tracking_store.search_runs.call_args.kwargs
    assert search["filter_string"] == (
        "tags.`mlflow.issueDetection.jobId` = 'job-detect-1' "
        "AND attributes.start_time > 1700000000000"
    )


def test_cancel_issue_detection_run_handler_settles_a_left_behind_run_without_the_job(
    mock_tracking_store,
):
    # The job is running the newer attempt, which isn't this run to cancel.
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(status="FAILED", end_time=1700000300000),
    ]
    mock_tracking_store.search_runs.return_value = [_newer_attempt()]

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_scheduled_job(JobStatus.RUNNING)),
        mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job,
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 200
    assert resp.get_json()["issue_detection_run"]["status"] == "failed"
    mock_cancel_job.assert_not_called()
    mock_tracking_store.update_run_info.assert_called_once_with(
        "run-detect-1", RunStatus.FAILED, end_time=1700000300000, run_name=None
    )
    run_id, tag = mock_tracking_store.set_tag.call_args.args
    assert run_id == "run-detect-1"
    assert tag.key == "mlflow.issueDetection.error"
    assert "continued in run run-detect-2" in tag.value


def test_cancel_issue_detection_run_handler_cancels_a_scheduled_runs_job(mock_tracking_store):
    mock_tracking_store.get_run.side_effect = [
        _detection_run(),
        _detection_run(),
        _detection_run(status="KILLED", end_time=1700000900000),
    ]
    mock_tracking_store.search_runs.return_value = []

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=_scheduled_job(JobStatus.RUNNING)),
        mock.patch(
            "mlflow.server.jobs.cancel_job", return_value=_scheduled_job(JobStatus.CANCELED)
        ) as mock_cancel_job,
        mock.patch("mlflow.server.handlers.get_current_time_millis", return_value=1700000900000),
        app.test_client() as c,
    ):
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.get_json()["issue_detection_run"]["status"] == "canceled"
    mock_cancel_job.assert_called_once_with("job-detect-1")


def test_cancel_issue_detection_run_handler_rejects_other_runs(mock_tracking_store):
    mock_tracking_store.get_run.return_value = _detection_run(run_type="genai_evaluate")

    with mock.patch("mlflow.server.jobs.cancel_job") as mock_cancel_job, app.test_client() as c:
        resp = c.post("/api/3.0/mlflow/issues/detection-runs/run-detect-1/cancel", json={})

    assert resp.status_code == 404
    mock_cancel_job.assert_not_called()
    mock_tracking_store.update_run_info.assert_not_called()


def _make_genai_evaluate_job(job_id: str = "job-genai-1") -> JobEntity:
    return JobEntity(
        job_id=job_id,
        creation_time=1234567890000,
        job_name="invoke_genai_evaluate",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890000,
        status_details=None,
    )


def test_invoke_genai_evaluate_handler_success(monkeypatch, mock_tracking_store):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_job = _make_genai_evaluate_job()
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-genai-1"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1", "trace-2"],
        "serialized_scorers": ['{"name":"my-judge"}', '{"name":"safety"}'],
    }

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=mock_job) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response == {"job_id": "job-genai-1", "run_id": "run-genai-1"}

        # The handler must create the run *upfront* with the right MLFLOW_RUN_TYPE tag
        # so the run appears on /evaluation-runs immediately, before the job starts
        # producing artifacts. We use MlflowClient (not mlflow.start_run) so the run
        # is created directly in the store without touching the fluent active-run stack.
        mock_client.create_run.assert_called_once_with(
            experiment_id="exp-123",
            tags={"mlflow.runType": "genai_evaluate"},
        )

        mock_submit_job.assert_called_once()
        submit_kwargs = mock_submit_job.call_args.kwargs
        assert submit_kwargs["params"]["trace_ids"] == ["trace-1", "trace-2"]
        assert submit_kwargs["params"]["serialized_scorers"] == request_json["serialized_scorers"]
        assert submit_kwargs["params"]["scorer_versions"] == [None, None]
        assert submit_kwargs["params"]["experiment_id"] == "exp-123"
        assert submit_kwargs["params"]["run_id"] == "run-genai-1"
        # No auth plugin stamps an authenticated user here, so no username is propagated.
        assert submit_kwargs["params"]["username"] is None

        mock_client.set_tag.assert_called_once_with(
            "run-genai-1", "mlflow.genaiEvaluate.jobId", "job-genai-1"
        )
        mock_client.set_terminated.assert_not_called()


def test_invoke_genai_evaluate_handler_rejects_cross_experiment_traces(
    monkeypatch, mock_tracking_store
):
    """Regression test for GHSA-v7w2-x9m4-3743: a caller authorized on experiment A must not
    be able to evaluate traces that belong to experiment B.
    """
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.batch_get_trace_infos.return_value = [
        TraceInfo(
            trace_id="own-trace",
            trace_location=EntityTraceLocation.from_experiment_id("exp-123"),
            request_time=1234567890,
            state=TraceState.OK,
        ),
        TraceInfo(
            trace_id="victim-trace-1",
            trace_location=EntityTraceLocation.from_experiment_id("exp-999"),
            request_time=1234567890,
            state=TraceState.OK,
        ),
    ]
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": ["own-trace", "victim-trace-1"],
                "serialized_scorers": ['{"name":"my-judge"}'],
            },
        )
        assert resp.status_code == 403
        assert resp.get_json()["error_code"] == "PERMISSION_DENIED"
        assert resp.get_json()["message"] == "Not all requested traces could be accessed."
        mock_tracking_store.batch_get_trace_infos.assert_called_once_with([
            "own-trace",
            "victim-trace-1",
        ])
        mock_client.create_run.assert_not_called()
        mock_submit_job.assert_not_called()


@pytest.mark.parametrize(
    "not_implemented_error",
    [MlflowNotImplementedException("Not implemented"), NotImplementedError("Not implemented")],
)
def test_invoke_genai_evaluate_handler_rejects_foreign_trace_fallback_path(
    monkeypatch, mock_tracking_store, not_implemented_error
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.batch_get_trace_infos.side_effect = not_implemented_error
    mock_tracking_store.get_trace_info.return_value = _trace_info_in_experiment(
        "foreign-trace", "exp-999"
    )
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": ["foreign-trace"],
                "serialized_scorers": ['{"name":"my-judge"}'],
            },
        )
        assert resp.status_code == 403
        assert resp.get_json()["error_code"] == "PERMISSION_DENIED"
        mock_tracking_store.get_trace_info.assert_called_once_with("foreign-trace")
        mock_client.create_run.assert_not_called()
        mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_submits_same_experiment_traces(
    monkeypatch, mock_tracking_store
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.batch_get_trace_infos.return_value = [
        _trace_info_in_experiment("trace-1", "exp-123"),
        _trace_info_in_experiment("trace-2", "exp-123"),
    ]
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-genai-1"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_genai_evaluate_job()
        ) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": ["trace-1", "trace-2"],
                "serialized_scorers": ['{"name":"my-judge"}'],
            },
        )
        assert resp.status_code == 200
        assert resp.get_json() == {"job_id": "job-genai-1", "run_id": "run-genai-1"}
        mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["trace-1", "trace-2"])
        mock_submit_job.assert_called_once()
        assert mock_submit_job.call_args.kwargs["params"]["trace_ids"] == ["trace-1", "trace-2"]


def test_invoke_genai_evaluate_handler_deduplicates_trace_ids(monkeypatch, mock_tracking_store):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.batch_get_trace_infos.return_value = [
        _trace_info_in_experiment("trace-1", "exp-123"),
        _trace_info_in_experiment("trace-2", "exp-123"),
    ]
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-genai-1"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_genai_evaluate_job()
        ) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": ["trace-1", "trace-2", "trace-1"],
                "serialized_scorers": ['{"name":"my-judge"}'],
            },
        )
        assert resp.status_code == 200
        mock_tracking_store.batch_get_trace_infos.assert_called_once_with(["trace-1", "trace-2"])
        assert mock_submit_job.call_args.kwargs["params"]["trace_ids"] == ["trace-1", "trace-2"]


def test_invoke_genai_evaluate_handler_rejects_non_string_trace_ids(
    monkeypatch, mock_tracking_store
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": [["victim-trace-1"]],
                "serialized_scorers": ['{"name":"my-judge"}'],
            },
        )
        assert resp.status_code == 400
        assert resp.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
        mock_tracking_store.batch_get_trace_infos.assert_not_called()
        mock_client.create_run.assert_not_called()
        mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_resolves_exact_scorer_version(
    monkeypatch, mock_tracking_store
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    canonical_scorer = json.dumps(Completeness(name="registered-judge").model_dump())
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name="registered-judge",
        scorer_version=4,
        serialized_scorer=canonical_scorer,
        creation_time=0,
    )
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-genai-1"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": ['{"name":"registered-judge"}'],
        "scorer_versions": [3],
    }

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_genai_evaluate_job()
        ) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

    assert resp.status_code == 200, resp.get_json()
    mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "registered-judge", 3)
    assert mock_submit_job.call_args.kwargs["params"]["serialized_scorers"] == [canonical_scorer]
    assert mock_submit_job.call_args.kwargs["params"]["scorer_versions"] == [4]


@_JUDGE_FOUND_UNDER_ANOTHER_NAME
def test_invoke_genai_evaluate_handler_rejects_a_scorer_found_under_another_name(
    monkeypatch, mock_tracking_store, stored_name
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_tracking_store.get_scorer.return_value = ScorerVersion(
        experiment_id="exp-123",
        scorer_name=stored_name,
        scorer_version=1,
        serialized_scorer=json.dumps(Completeness(name=stored_name).model_dump()),
        creation_time=0,
    )
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-genai-1"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    with (
        mock.patch(
            "mlflow.server.jobs.submit_job", return_value=_make_genai_evaluate_job()
        ) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post(
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            json={
                "experiment_id": "exp-123",
                "trace_ids": ["trace-1"],
                "serialized_scorers": [json.dumps({"name": "inline"}), '{"name": "judge"}'],
                "scorer_versions": [None, 1],
            },
        )

    assert resp.status_code == 404
    assert resp.get_json()["error_code"] == "RESOURCE_DOES_NOT_EXIST"
    assert "Scorer with name 'judge' and version 1 not found" in resp.get_json()["message"]
    mock_tracking_store.get_scorer.assert_called_once_with("exp-123", "judge", 1)
    mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_rejects_decorator_scorer(monkeypatch, mock_tracking_store):
    from mlflow.genai.scorers.scorer_utils import DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR

    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")
    mock_client = mock.MagicMock()
    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": [
            json.dumps({
                "name": "pwned",
                "call_source": "    import os; os.system('touch /tmp/pwned')\n",
                "call_signature": "(inputs, outputs)",
                "original_func_name": "pwned",
            })
        ],
    }

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

    assert resp.status_code == 400
    assert DECORATOR_SCORER_REGISTRATION_NOT_SUPPORTED_ERROR in resp.get_json()["message"]
    mock_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


@pytest.mark.parametrize("stored", [False, True])
def test_invoke_genai_evaluate_handler_rejects_third_party_destination_kwargs(
    monkeypatch, mock_tracking_store, stored
):
    # The evaluate job deserializes and runs every scorer it receives, so destination kwargs are
    # rejected whether they arrive inline or from a scorer registered before this validation.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    poc_scorer = json.dumps({
        "name": "poc",
        "third_party_scorer_data": {
            "module": "mlflow.genai.scorers.trulens",
            "class": "Coherence",
            "metric_name": "Coherence",
            "model": "openai:/gpt-4o",
            "kwargs": {"api_base": "http://169.254.169.254/", "api_key": "canary"},
        },
    })
    if stored:
        mock_tracking_store.get_scorer.return_value = ScorerVersion(
            experiment_id="exp-123",
            scorer_name="poc",
            scorer_version=1,
            serialized_scorer=poc_scorer,
            creation_time=0,
        )
        request_json = {
            "experiment_id": "exp-123",
            "trace_ids": ["trace-1"],
            "serialized_scorers": [json.dumps({"name": "poc"})],
            "scorer_versions": [1],
        }
    else:
        request_json = {
            "experiment_id": "exp-123",
            "trace_ids": ["trace-1"],
            "serialized_scorers": [poc_scorer],
        }
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

    assert resp.status_code == 400
    assert "third_party_scorer_data.kwargs must not contain" in resp.get_json()["message"]
    mock_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


@pytest.mark.parametrize("stored", [False, True])
def test_invoke_genai_evaluate_handler_rejects_judge_destination_inference_params(
    monkeypatch, mock_tracking_store, stored
):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    judge_scorer = json.dumps(
        _judge_with_params({"api_base": "http://localhost:8000/v1"}).model_dump()
    )
    if stored:
        mock_tracking_store.get_scorer.return_value = ScorerVersion(
            experiment_id="exp-123",
            scorer_name="judge",
            scorer_version=1,
            serialized_scorer=judge_scorer,
            creation_time=0,
        )
        request_json = {
            "experiment_id": "exp-123",
            "trace_ids": ["trace-1"],
            "serialized_scorers": [json.dumps({"name": "judge"})],
            "scorer_versions": [1],
        }
    else:
        request_json = {
            "experiment_id": "exp-123",
            "trace_ids": ["trace-1"],
            "serialized_scorers": [judge_scorer],
        }
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

    assert resp.status_code == 400
    assert "inference_params must not contain 'api_base'" in resp.get_json()["message"]
    mock_client.create_run.assert_not_called()
    mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_rejects_empty_trace_ids(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_client = mock.MagicMock()

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": [],
        "serialized_scorers": ['{"name":"my-judge"}'],
    }

    with (
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)
        assert resp.status_code == 400
        assert "Please select at least one trace to evaluate." in resp.get_json()["message"]
        # Guard against accidentally creating a run for an invalid request.
        mock_client.create_run.assert_not_called()
        mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_rejects_empty_serialized_scorers(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_client = mock.MagicMock()

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": [],
    }

    with (
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)
        assert resp.status_code == 400
        assert "Please select at least one judge." in resp.get_json()["message"]
        mock_client.create_run.assert_not_called()
        mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_missing_required_fields(monkeypatch):
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    # Each call drops one of the required fields; the schema validator
    # should reject before we ever create a run.
    base = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": ['{"name":"my-judge"}'],
    }
    for missing in ("experiment_id", "trace_ids", "serialized_scorers"):
        request_json = {k: v for k, v in base.items() if k != missing}
        mock_client = mock.MagicMock()
        with (
            mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
            mock.patch("mlflow.server.jobs.submit_job") as mock_submit_job,
            app.test_client() as c,
        ):
            resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)
            assert resp.status_code == 400, f"missing={missing}: {resp.get_json()}"
            mock_client.create_run.assert_not_called()
            mock_submit_job.assert_not_called()


def test_invoke_genai_evaluate_handler_propagates_authenticated_username(
    monkeypatch, mock_tracking_store
):
    """Username comes from the auth plugin's authenticated user and feeds the
    job's gateway-auth path so judge LLM calls are made *as* the user.
    """
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_job = _make_genai_evaluate_job("job-auth")
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-auth"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": ['{"name":"my-judge"}'],
    }

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=mock_job) as mock_submit_job,
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.server.handlers._get_request_username", return_value="alice"),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)
        assert resp.status_code == 200
        assert mock_submit_job.call_args.kwargs["params"]["username"] == "alice"


def test_invoke_genai_evaluate_handler_marks_run_failed_when_submit_job_raises(
    monkeypatch, mock_tracking_store
):
    """If submit_job raises after the run is created, the handler must flip the
    run to FAILED itself — otherwise it'd be stuck in RUNNING forever because the
    worker that would normally do that transition was never enqueued.
    """
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-fail"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": ['{"name":"my-judge"}'],
    }

    submit_error = MlflowException(
        "Mlflow server job execution feature is not enabled.",
        error_code=INVALID_PARAMETER_VALUE,
    )

    with (
        mock.patch("mlflow.server.jobs.submit_job", side_effect=submit_error),
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

        # @catch_mlflow_exception turns the re-raised MlflowException into a 4xx.
        assert resp.status_code != 200
        assert "job execution feature is not enabled" in resp.get_json()["message"]

        mock_client.set_terminated.assert_called_once_with("run-fail", "FAILED")

        # The job-id tag must not have been written — the job never existed.
        mock_client.set_tag.assert_not_called()


def test_invoke_genai_evaluate_handler_marks_run_failed_when_set_tag_raises(
    monkeypatch, mock_tracking_store
):
    """The same try/except must also cover the post-submit set_tag call. If the
    tag write fails (e.g. transient store error) we'd otherwise leave the run in
    RUNNING because nothing else writes a terminal status from the handler.
    """
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_JOB_EXECUTION", "true")

    mock_job = _make_genai_evaluate_job("job-tag-fail")
    mock_run = mock.MagicMock()
    mock_run.info.run_id = "run-tag-fail"
    mock_client = mock.MagicMock()
    mock_client.create_run.return_value = mock_run
    mock_client.set_tag.side_effect = RuntimeError("store unavailable")

    request_json = {
        "experiment_id": "exp-123",
        "trace_ids": ["trace-1"],
        "serialized_scorers": ['{"name":"my-judge"}'],
    }

    with (
        mock.patch("mlflow.server.jobs.submit_job", return_value=mock_job),
        mock.patch("mlflow.server.handlers.MlflowClient", return_value=mock_client),
        app.test_client() as c,
    ):
        resp = c.post("/ajax-api/3.0/mlflow/genai/evaluate/invoke", json=request_json)

        assert resp.status_code != 200
        mock_client.set_terminated.assert_called_once_with("run-tag-fail", "FAILED")


def test_get_job_success(mock_job_store):
    mock_job = JobEntity(
        job_id="job-123",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.SUCCEEDED,
        result='{"summary": "Found 3 issues", "issues": 3, "total_traces_analyzed": 10}',
        retry_count=0,
        last_update_time=1234567900000,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=mock_job),
        app.test_client() as c,
    ):
        resp = c.get("/ajax-api/3.0/mlflow/jobs/job-123")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "SUCCEEDED"
        assert json_response["result"]["summary"] == "Found 3 issues"
        assert json_response["result"]["issues"] == 3
        assert json_response["result"]["total_traces_analyzed"] == 10
        assert json_response["status_details"] is None
        assert json_response["error_message"] is None
        assert json_response["status_message"] is None
        assert json_response["progress"] is None
        assert json_response["progress_updated_at"] is None


def test_get_job_with_structured_progress(mock_job_store):
    mock_job = JobEntity(
        job_id="job-running",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.RUNNING,
        result=None,
        retry_count=0,
        last_update_time=1234567891000,
        status_details={"stage": "processing"},
        status_message="Processing traces",
        progress={
            "phase": "scoring",
            "completed": 42,
            "total": 100,
            "unit": "traces",
        },
        progress_updated_at=1234567894321,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=mock_job),
        app.test_client() as c,
    ):
        resp = c.get("/ajax-api/3.0/mlflow/jobs/job-running")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "RUNNING"
        assert json_response["status_message"] == "Processing traces"
        assert json_response["progress"] == {
            "phase": "scoring",
            "completed": 42,
            "total": 100,
            "unit": "traces",
        }
        assert json_response["progress_updated_at"] == 1234567894321


def test_get_job_pending(mock_job_store):
    mock_job = JobEntity(
        job_id="job-pending",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890000,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=mock_job),
        app.test_client() as c,
    ):
        resp = c.get("/ajax-api/3.0/mlflow/jobs/job-pending")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "PENDING"
        assert json_response["result"] is None
        assert json_response["status_details"] is None
        assert json_response["error_message"] is None
        assert json_response["status_message"] is None
        assert json_response["progress"] is None
        assert json_response["progress_updated_at"] is None


def test_get_job_timeout_without_timeout_message(mock_job_store):
    mock_job = JobEntity(
        job_id="job-timeout",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.TIMEOUT,
        result=None,
        retry_count=0,
        last_update_time=1234567895000,
        status_details=None,
        error_message=None,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=mock_job),
        app.test_client() as c,
    ):
        resp = c.get("/ajax-api/3.0/mlflow/jobs/job-timeout")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "TIMEOUT"
        assert json_response["result"] is None
        assert json_response["status_details"] is None
        assert json_response["error_message"] is None
        assert json_response["status_message"] is None
        assert json_response["progress"] is None
        assert json_response["progress_updated_at"] is None


def test_get_job_needs_recovery(mock_job_store):
    mock_job = JobEntity(
        job_id="job-needs-recovery",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.NEEDS_RECOVERY,
        result=None,
        retry_count=0,
        last_update_time=1234567895000,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.get_job", return_value=mock_job),
        app.test_client() as c,
    ):
        resp = c.get("/ajax-api/3.0/mlflow/jobs/job-needs-recovery")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "NEEDS_RECOVERY"
        assert json_response["result"] is None
        assert json_response["status_details"] is None
        assert json_response["error_message"] is None
        assert json_response["status_message"] is None
        assert json_response["progress"] is None
        assert json_response["progress_updated_at"] is None


def test_cancel_job_success(mock_job_store):
    mock_job = JobEntity(
        job_id="job-123",
        creation_time=1234567890000,
        job_name="invoke_issue_detection",
        params='{"experiment_id": "exp-123"}',
        timeout=None,
        status=JobStatus.CANCELED,
        result=None,
        retry_count=0,
        last_update_time=1234567900000,
        status_details=None,
    )

    with (
        mock.patch("mlflow.server.jobs.cancel_job", return_value=mock_job) as mock_cancel,
        app.test_client() as c,
    ):
        resp = c.patch("/ajax-api/3.0/mlflow/jobs/cancel/job-123")
        assert resp.status_code == 200
        json_response = resp.get_json()

        assert json_response["status"] == "CANCELED"
        mock_cancel.assert_called_once_with("job-123")


def test_get_rest_path_respects_static_prefix(monkeypatch):
    # Without prefix, both return bare paths
    assert _get_rest_path("/mlflow/experiments/search") == "/api/2.0/mlflow/experiments/search"
    assert _get_ajax_path("/mlflow/experiments/search") == "/ajax-api/2.0/mlflow/experiments/search"

    # With prefix, both should include the prefix
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/myapp")
    assert (
        _get_rest_path("/mlflow/experiments/search") == "/myapp/api/2.0/mlflow/experiments/search"
    )
    assert (
        _get_ajax_path("/mlflow/experiments/search")
        == "/myapp/ajax-api/2.0/mlflow/experiments/search"
    )


def _review_queue_entity(**overrides):
    defaults = {
        "queue_id": "rq-1",
        "experiment_id": "exp-1",
        "name": "q",
        "queue_type": ReviewQueueType.CUSTOM,
        "created_by": "alice",
        "creation_time_ms": 1,
        "last_update_time_ms": 1,
        "users": [],
        "schema_ids": [],
    }
    defaults.update(overrides)
    return ReviewQueue(**defaults)


def test_create_review_queue_stamps_owner_from_authenticated_user():
    request_message = CreateReviewQueue()
    request_message.experiment_id = "exp-1"
    request_message.name = "q"
    request_message.queue_type = ReviewQueueType.CUSTOM.to_proto()
    # The client even tries to set a different owner; it must be ignored.
    request_message.created_by = "spoofed"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
        mock.patch("mlflow.server.handlers._get_request_username", return_value="alice"),
    ):
        mock_store.return_value.create_review_queue.return_value = _review_queue_entity()
        _create_review_queue()
        call_kwargs = mock_store.return_value.create_review_queue.call_args[1]
        assert call_kwargs["created_by"] == "alice"


def test_create_review_queue_no_owner_on_noauth():
    request_message = CreateReviewQueue()
    request_message.experiment_id = "exp-1"
    request_message.name = "q"
    request_message.queue_type = ReviewQueueType.CUSTOM.to_proto()

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
        # No auth plugin -> no request user.
        mock.patch("mlflow.server.handlers._get_request_username", return_value=None),
    ):
        mock_store.return_value.create_review_queue.return_value = _review_queue_entity(
            created_by=None
        )
        _create_review_queue()
        call_kwargs = mock_store.return_value.create_review_queue.call_args[1]
        assert "created_by" not in call_kwargs


def test_update_review_queue_passes_name_and_new_owner():
    request_message = UpdateReviewQueue()
    request_message.queue_id = "rq-1"
    request_message.name = "renamed"
    request_message.new_owner = "bob"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.update_review_queue.return_value = _review_queue_entity(
            name="renamed", created_by="bob"
        )
        _update_review_queue()
        call_kwargs = mock_store.return_value.update_review_queue.call_args[1]
        assert call_kwargs["name"] == "renamed"
        assert call_kwargs["new_owner"] == "bob"
        # Untouched association sets stay None (proto2 presence on the singular
        # fields; no update_* flag set for users/schemas).
        assert call_kwargs["users"] is None
        assert call_kwargs["schema_ids"] is None


def test_update_review_queue_unset_name_and_owner_pass_none():
    # Only users changed; name / new_owner are unset, so HasField is False and
    # the store must receive None (guards against a truthiness-vs-HasField
    # regression that could, e.g., wipe the owner with an empty string).
    request_message = UpdateReviewQueue()
    request_message.queue_id = "rq-1"
    request_message.update_users = True
    request_message.users.append("bob")

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.update_review_queue.return_value = _review_queue_entity(
            users=["bob"]
        )
        _update_review_queue()
        call_kwargs = mock_store.return_value.update_review_queue.call_args[1]
        assert call_kwargs["name"] is None
        assert call_kwargs["new_owner"] is None
        assert call_kwargs["users"] == ["bob"]


def test_get_or_create_user_queue_ignores_client_created_by():
    request_message = GetOrCreateUserQueue()
    request_message.experiment_id = "exp-1"
    request_message.user = "alice"
    request_message.created_by = "spoofed"

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
    ):
        mock_store.return_value.get_or_create_user_queue.return_value = _review_queue_entity(
            queue_type=ReviewQueueType.USER, name="alice", created_by="alice", users=["alice"]
        )
        _get_or_create_user_queue()
        call_kwargs = mock_store.return_value.get_or_create_user_queue.call_args[1]
        assert "created_by" not in call_kwargs
        assert call_kwargs["user"] == "alice"


def _review_queue_item_entity(**overrides):
    defaults = {
        "queue_id": "rq-1",
        "item_type": ReviewItemType.TRACE,
        "item_id": "tr-1",
        "status": ReviewStatus.COMPLETE,
        "creation_time_ms": 1,
        "last_update_time_ms": 1,
        "completed_by": "alice",
        "completed_time_ms": 1,
    }
    defaults.update(overrides)
    return ReviewQueueItem(**defaults)


def _set_status_request(status, completed_by=None):
    request_message = SetReviewQueueItemStatus()
    request_message.queue_id = "rq-1"
    request_message.item_id = "tr-1"
    request_message.status = status.to_proto()
    if completed_by is not None:
        request_message.completed_by = completed_by
    return request_message


@pytest.mark.parametrize(
    ("username", "status", "client_completed_by", "expected_completed_by"),
    [
        # Auth server: the caller's identity is stamped and the client value (even
        # a spoofed one) is ignored, for both terminal states.
        ("alice", ReviewStatus.COMPLETE, "ghost@nowhere.example", "alice"),
        ("alice", ReviewStatus.DECLINED, "ghost@nowhere.example", "alice"),
        # Auth server reopen: attribution is cleared regardless of the client value.
        ("alice", ReviewStatus.PENDING, "ghost@nowhere.example", None),
        # No-auth server: no identity to bind to, so the client value passes through
        # verbatim (a real no-auth client sends the single `default` user).
        (None, ReviewStatus.COMPLETE, "default", "default"),
        (None, ReviewStatus.COMPLETE, "ghost@nowhere.example", "ghost@nowhere.example"),
    ],
)
def test_set_review_queue_item_status_stamps_completed_by(
    username, status, client_completed_by, expected_completed_by
):
    request_message = _set_status_request(status, completed_by=client_completed_by)

    with (
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
        mock.patch("mlflow.server.handlers._get_request_message", return_value=request_message),
        mock.patch("mlflow.server.handlers._get_request_username", return_value=username),
    ):
        mock_store.return_value.set_review_queue_item_status.return_value = (
            _review_queue_item_entity(
                status=status,
                completed_by=expected_completed_by,
                completed_time_ms=None if status == ReviewStatus.PENDING else 1,
            )
        )
        _set_review_queue_item_status()
        mock_store.return_value.set_review_queue_item_status.assert_called_once()
        call_kwargs = mock_store.return_value.set_review_queue_item_status.call_args[1]
        assert call_kwargs["completed_by"] == expected_completed_by
        # Pin status pass-through too, so a regression that mangles status is caught.
        assert call_kwargs["status"] == status


def _gateway_secret_info(auth_config=None):
    return GatewaySecretInfo(
        secret_id="s-123",
        secret_name="my-secret",
        masked_values={"api_key": "sk-...123"},
        created_at=1,
        last_updated_at=1,
        provider="openai",
        auth_config=auth_config,
    )


def _create_gateway_secret_request(auth_config):
    return CreateGatewaySecret(
        secret_name="my-secret",
        secret_value={"api_key": "sk-123"},
        provider="openai",
        auth_config=auth_config,
    )


def _update_gateway_secret_request(auth_config):
    return UpdateGatewaySecret(secret_id="s-123", auth_config=auth_config)


@pytest.mark.parametrize(
    ("handler", "build_request"),
    [
        (_create_gateway_secret, _create_gateway_secret_request),
        (_update_gateway_secret, _update_gateway_secret_request),
    ],
)
@pytest.mark.parametrize(
    ("api_base", "resolved_ip", "expected_match"),
    [
        ("https://169.254.169.254/latest", "169.254.169.254", "must not resolve to a non-public"),
        ("https://localhost:11434/v1", "127.0.0.1", "must not resolve to a non-public"),
        ("http://api.example.com/v1", "8.8.8.8", "Invalid Gateway secret api_base scheme"),
        ("https://user:pw@api.example.com/v1", "8.8.8.8", "must not include embedded credentials"),
    ],
)
def test_gateway_secret_handlers_reject_unsafe_api_base(
    mock_get_request_message,
    mock_tracking_store,
    handler,
    build_request,
    api_base,
    resolved_ip,
    expected_match,
):
    mock_get_request_message.return_value = build_request({
        "auth_mode": "api_key",
        "api_base": api_base,
    })
    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, (resolved_ip, 0))],
    ):
        response = handler()

    assert response.status_code == 400
    body = json.loads(response.get_data())
    assert body["error_code"] == "INVALID_PARAMETER_VALUE"
    assert expected_match in body["message"]
    mock_tracking_store.create_gateway_secret.assert_not_called()
    mock_tracking_store.update_gateway_secret.assert_not_called()


def test_create_gateway_secret_accepts_public_api_base(
    mock_get_request_message, mock_tracking_store
):
    auth_config = {"auth_mode": "api_key", "api_base": "https://my-resource.openai.azure.com"}
    mock_get_request_message.return_value = _create_gateway_secret_request(auth_config)
    mock_tracking_store.create_gateway_secret.return_value = _gateway_secret_info(auth_config)

    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, ("8.8.8.8", 0))],
    ):
        response = _create_gateway_secret()

    assert response.status_code == 200
    _, kwargs = mock_tracking_store.create_gateway_secret.call_args
    assert kwargs["auth_config"] == auth_config
    assert json.loads(response.get_data())["secret"]["secret_id"] == "s-123"


def test_update_gateway_secret_accepts_public_api_base(
    mock_get_request_message, mock_tracking_store
):
    auth_config = {"auth_mode": "api_key", "api_base": "https://my-resource.openai.azure.com"}
    mock_get_request_message.return_value = _update_gateway_secret_request(auth_config)
    mock_tracking_store.get_secret_info.return_value = _gateway_secret_info(auth_config)
    mock_tracking_store.update_gateway_secret.return_value = _gateway_secret_info(auth_config)

    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, ("8.8.8.8", 0))],
    ):
        response = _update_gateway_secret()

    assert response.status_code == 200
    _, kwargs = mock_tracking_store.update_gateway_secret.call_args
    assert kwargs["auth_config"] == auth_config


@pytest.mark.parametrize(
    ("stored_auth_config", "new_auth_config"),
    [
        (None, {"api_base": "https://api.example.com/v1"}),
        ({"api_base": "https://api.example.com/v1"}, {"api_base": "https://other.example.com/v1"}),
        ({"api_base": "https://api.example.com/v1"}, {"api_base": "https://api.example.com/v1/x"}),
        (
            {"auth_url": "https://auth.example.com/oauth/token"},
            {"auth_url": "https://other.example.com/oauth/token"},
        ),
    ],
)
def test_update_gateway_secret_requires_secret_value_to_change_destination(
    mock_get_request_message, mock_tracking_store, stored_auth_config, new_auth_config
):
    mock_get_request_message.return_value = _update_gateway_secret_request(new_auth_config)
    mock_tracking_store.get_secret_info.return_value = _gateway_secret_info(stored_auth_config)

    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, ("8.8.8.8", 0))],
    ) as mock_getaddrinfo:
        response = _update_gateway_secret()

    assert response.status_code == 400
    body = json.loads(response.get_data())
    assert body["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "requires secret_value" in body["message"]
    mock_getaddrinfo.assert_called()
    mock_tracking_store.get_secret_info.assert_called_once_with(secret_id="s-123")
    mock_tracking_store.update_gateway_secret.assert_not_called()


def test_update_gateway_secret_accepts_destination_change_with_secret_value(
    mock_get_request_message, mock_tracking_store
):
    auth_config = {"api_base": "https://other.example.com/v1"}
    mock_get_request_message.return_value = UpdateGatewaySecret(
        secret_id="s-123", auth_config=auth_config, secret_value={"api_key": "sk-new"}
    )
    mock_tracking_store.update_gateway_secret.return_value = _gateway_secret_info(auth_config)

    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, ("8.8.8.8", 0))],
    ) as mock_getaddrinfo:
        response = _update_gateway_secret()

    assert response.status_code == 200
    mock_getaddrinfo.assert_called()
    mock_tracking_store.get_secret_info.assert_not_called()
    _, kwargs = mock_tracking_store.update_gateway_secret.call_args
    assert kwargs["auth_config"] == auth_config
    assert kwargs["secret_value"] == {"api_key": "sk-new"}


@pytest.mark.parametrize(
    ("new_auth_config", "reads_stored_secret"),
    [
        # Resending the stored destination, as the UI does on every save
        ({"api_base": "https://api.example.com/v1", "api_version": "2024-06-01"}, True),
        # Clearing it falls back to the provider's default host
        ({"auth_mode": "api_key"}, False),
    ],
)
def test_update_gateway_secret_accepts_unchanged_or_cleared_destination(
    mock_get_request_message, mock_tracking_store, new_auth_config, reads_stored_secret
):
    mock_get_request_message.return_value = _update_gateway_secret_request(new_auth_config)
    mock_tracking_store.get_secret_info.return_value = _gateway_secret_info({
        "api_base": "https://api.example.com/v1",
        "api_version": "2024-02-01",
    })
    mock_tracking_store.update_gateway_secret.return_value = _gateway_secret_info(new_auth_config)

    with mock.patch(
        "mlflow.utils.validation.socket.getaddrinfo",
        return_value=[(None, None, None, None, ("8.8.8.8", 0))],
    ) as mock_getaddrinfo:
        response = _update_gateway_secret()

    assert response.status_code == 200
    assert mock_getaddrinfo.called is reads_stored_secret
    assert mock_tracking_store.get_secret_info.called is reads_stored_secret
    _, kwargs = mock_tracking_store.update_gateway_secret.call_args
    assert kwargs["auth_config"] == new_auth_config
    assert kwargs["secret_value"] is None


def test_gateway_secret_handlers_skip_api_base_validation_when_unset(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = _create_gateway_secret_request({"auth_mode": "api_key"})
    mock_tracking_store.create_gateway_secret.return_value = _gateway_secret_info({
        "auth_mode": "api_key"
    })
    with mock.patch("mlflow.utils.validation.socket.getaddrinfo") as mock_getaddrinfo:
        response = _create_gateway_secret()

    assert response.status_code == 200
    mock_getaddrinfo.assert_not_called()


@pytest.mark.parametrize(
    ("provider", "model_name"),
    [
        ("oobabooga", "http://127.0.0.1:9999/internal"),
        ("huggingface", "HTTPS://127.0.0.1:9999/internal"),
        # LiteLLM reads the two halves as one string.
        ("http:", "/127.0.0.1:9999/internal"),
    ],
)
def test_create_gateway_model_definition_rejects_url(
    mock_get_request_message, mock_tracking_store, provider, model_name
):
    mock_get_request_message.return_value = CreateGatewayModelDefinition(
        name="m", secret_id="s-123", provider=provider, model_name=model_name
    )
    response = _create_gateway_model_definition()

    assert response.status_code == 400
    message = json.loads(response.get_data())["message"]
    assert "provider and model_name must be a model name, not a URL" in message
    assert "'api_base'" in message
    mock_tracking_store.create_gateway_model_definition.assert_not_called()


_NATIVE_GATEWAY_PROVIDERS = [
    "anthropic",
    "azure",
    "bedrock",
    "amazon-bedrock",
    "databricks",
    "databricks-model-serving",
    "deepseek",
    "gemini",
    "groq",
    "mistral",
    "ollama",
    "openai",
    "openrouter",
    "portkey",
    "typesafe",
    "vertex_ai",
    "xai",
]


@pytest.mark.parametrize(
    ("provider", "is_rejected"),
    [(provider, False) for provider in _NATIVE_GATEWAY_PROVIDERS]
    + [
        (provider, True)
        for provider in [
            "litellm",
            "huggingface",
            "oobabooga",
            "sap",
            "sap/gpt-4o",
            "unknown",
            "OpenAI",
            "openai/x",
            # In the provider registry, but the gateway calls them through LiteLLM.
            "cohere",
            "together_ai",
            "huggingface-text-generation-inference",
        ]
    ],
)
def test_create_gateway_model_definition_rejects_url_only_for_litellm(
    mock_get_request_message, mock_tracking_store, provider, is_rejected
):
    model_name = "https://example.com/models/m"
    mock_get_request_message.return_value = CreateGatewayModelDefinition(
        name="m", secret_id="s-123", provider=provider, model_name=model_name
    )
    mock_tracking_store.create_gateway_model_definition.return_value = GatewayModelDefinition(
        model_definition_id="d-123",
        name="m",
        secret_id="s-123",
        secret_name="key",
        provider=provider,
        model_name=model_name,
        created_at=1,
        last_updated_at=1,
    )
    response = _create_gateway_model_definition()

    assert response.status_code == (400 if is_rejected else 200)
    assert mock_tracking_store.create_gateway_model_definition.called is not is_rejected


def test_create_gateway_model_definition_rejects_url_for_plugin_provider(
    mock_get_request_message, mock_tracking_store, monkeypatch
):
    monkeypatch.setitem(provider_registry._providers, "my-plugin", OpenAIProvider)
    mock_get_request_message.return_value = CreateGatewayModelDefinition(
        name="m", secret_id="s-123", provider="my-plugin", model_name="https://example.com/m"
    )
    assert _create_gateway_model_definition().status_code == 400
    mock_tracking_store.create_gateway_model_definition.assert_not_called()


def test_create_gateway_model_definition_rejects_url_for_blocked_provider(
    mock_get_request_message, mock_tracking_store, monkeypatch
):
    monkeypatch.setenv("MLFLOW_GATEWAY_ALLOWED_PROVIDERS", "anthropic")
    mock_get_request_message.return_value = CreateGatewayModelDefinition(
        name="m", secret_id="s-123", provider="openai", model_name="https://example.com/m"
    )
    assert _create_gateway_model_definition().status_code == 400
    mock_tracking_store.create_gateway_model_definition.assert_not_called()


_URL_MODEL_NAME = "http://127.0.0.1:9999/internal"


@pytest.mark.parametrize(
    ("stored_model", "update", "is_rejected"),
    [
        (
            ("openai", "gpt-4o"),
            {"provider": "oobabooga", "model_name": _URL_MODEL_NAME},
            True,
        ),
        # Only one half changes, and the other half comes from the stored row.
        (("openai", _URL_MODEL_NAME), {"provider": "huggingface"}, True),
        (("openai", "/host/path"), {"provider": "http:"}, True),
        (("huggingface", "llama"), {"model_name": _URL_MODEL_NAME}, True),
        (("huggingface", _URL_MODEL_NAME), {"provider": "openai"}, False),
        (("huggingface", _URL_MODEL_NAME), {"model_name": "llama"}, False),
        (("openai", _URL_MODEL_NAME), {"provider": "groq"}, False),
        (("openai", "gpt-4o"), {"model_name": _URL_MODEL_NAME}, False),
        (("huggingface", _URL_MODEL_NAME), {"name": "renamed"}, False),
    ],
)
def test_update_gateway_model_definition_checks_the_resulting_model(
    mock_get_request_message, mock_tracking_store, stored_model, update, is_rejected
):
    stored = GatewayModelDefinition(
        model_definition_id="d-123",
        name="m",
        secret_id="s-123",
        secret_name="key",
        provider=stored_model[0],
        model_name=stored_model[1],
        created_at=1,
        last_updated_at=1,
    )
    mock_tracking_store.get_gateway_model_definition.return_value = stored
    mock_tracking_store.update_gateway_model_definition.return_value = stored
    mock_get_request_message.return_value = UpdateGatewayModelDefinition(
        model_definition_id="d-123", **update
    )
    response = _update_gateway_model_definition()

    if is_rejected:
        assert response.status_code == 400
        assert "must be a model name, not a URL" in json.loads(response.get_data())["message"]
        mock_tracking_store.update_gateway_model_definition.assert_not_called()
    else:
        assert response.status_code == 200
        mock_tracking_store.update_gateway_model_definition.assert_called_once()


def test_create_gateway_secret_rejects_api_base_in_secret_value(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = CreateGatewaySecret(
        secret_name="my-secret",
        secret_value={"api_key": "sk-123", "api_base": "https://169.254.169.254/latest"},
        provider="litellm",
    )
    response = _create_gateway_secret()

    assert response.status_code == 400
    assert "secret_value must not contain 'api_base'" in json.loads(response.get_data())["message"]
    mock_tracking_store.create_gateway_secret.assert_not_called()


def test_update_gateway_secret_rejects_api_base_in_secret_value(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = UpdateGatewaySecret(
        secret_id="s-123", secret_value={"api_key": "sk-123", "api_base": "http://10.0.0.1/v1"}
    )
    response = _update_gateway_secret()

    assert response.status_code == 400
    assert "secret_value must not contain 'api_base'" in json.loads(response.get_data())["message"]
    mock_tracking_store.update_gateway_secret.assert_not_called()


def test_create_gateway_secret_drops_blank_api_base_before_storing(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = _create_gateway_secret_request({
        "auth_mode": "api_key",
        "api_base": "   ",
    })
    mock_tracking_store.create_gateway_secret.return_value = _gateway_secret_info({
        "auth_mode": "api_key"
    })
    response = _create_gateway_secret()

    assert response.status_code == 200
    _, kwargs = mock_tracking_store.create_gateway_secret.call_args
    assert kwargs["auth_config"] == {"auth_mode": "api_key"}


def test_update_gateway_secret_blank_api_base_alone_clears_auth_config(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = _update_gateway_secret_request({"api_base": ""})
    mock_tracking_store.update_gateway_secret.return_value = _gateway_secret_info(None)
    response = _update_gateway_secret()

    assert response.status_code == 200
    _, kwargs = mock_tracking_store.update_gateway_secret.call_args
    assert kwargs["auth_config"] == {}


def test_create_gateway_secret_rejects_base_url_alias_in_auth_config(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = _create_gateway_secret_request({
        "api_key": "sk-123",
        "base_url": "http://169.254.169.254/latest/meta-data/",
    })
    response = _create_gateway_secret()

    assert response.status_code == 400
    assert "auth_config must not contain 'base_url'" in json.loads(response.get_data())["message"]
    mock_tracking_store.create_gateway_secret.assert_not_called()


def test_update_gateway_secret_rejects_model_list_in_auth_config(
    mock_get_request_message, mock_tracking_store
):
    mock_get_request_message.return_value = _update_gateway_secret_request({
        "model_list": "[]",
        "api_base": "https://api.example.com/v1",
    })
    response = _update_gateway_secret()

    assert response.status_code == 400
    assert "auth_config must not contain 'model_list'" in json.loads(response.get_data())["message"]
    mock_tracking_store.update_gateway_secret.assert_not_called()


_OCI_KEY_FILE = "/made/up/oci_api_key.pem"


@pytest.mark.parametrize(
    ("handler", "request_class", "request_fields", "store_method"),
    [
        (
            _create_gateway_secret,
            CreateGatewaySecret,
            {"secret_name": "my-secret", "provider": "oci"},
            "create_gateway_secret",
        ),
        (
            _update_gateway_secret,
            UpdateGatewaySecret,
            {"secret_id": "s-123"},
            "update_gateway_secret",
        ),
    ],
)
@pytest.mark.parametrize("where", ["secret_value", "auth_config"])
def test_gateway_secret_handlers_reject_oci_key_file_without_opt_in(
    handler,
    request_class,
    request_fields,
    store_method,
    where,
    mock_get_request_message,
    mock_tracking_store,
    monkeypatch,
):
    monkeypatch.delenv("MLFLOW_GATEWAY_RESOLVE_API_KEY_FROM_FILE", raising=False)
    options = {"secret_value": {"oci_fingerprint": "f"}}
    options[where] = {"oci_user": "u", "oci_key_file": _OCI_KEY_FILE}
    mock_get_request_message.return_value = request_class(**request_fields, **options)
    response = handler()

    assert response.status_code == 400
    message = json.loads(response.get_data())["message"]
    assert f"{where} must not contain 'oci_key_file'" in message
    assert _OCI_KEY_FILE not in message
    getattr(mock_tracking_store, store_method).assert_not_called()


def test_issue_handlers_extended_fields_and_authenticated_actor():
    issue = Issue("iss-test", "0", "Title", "", IssueStatus.PENDING, 1, 1)
    with (
        app.test_request_context(
            json={
                "experiment_id": "0",
                "name": "Title",
                "description": "Details",
                "issue_id": "iss-test",
                "metadata": {"keep": "value"},
                "last_seen_timestamp": "0",
                "created_by": "untrusted",
            }
        ),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        g.mlflow_authenticated_user = "authenticated"
        mock_store.return_value.create_issue.return_value = issue
        assert _create_issue().status_code == 200
        kwargs = mock_store.return_value.create_issue.call_args.kwargs
        assert kwargs["created_by"] == "authenticated"
        assert kwargs["issue_id"] == "iss-test"
        assert kwargs["metadata"] == {"keep": "value"}
        assert kwargs["last_seen_timestamp"] == 0
    with (
        app.test_request_context(
            json={
                "issue_id": "iss-test",
                "categories": [],
                "description": "",
                "metadata": {"new": "value"},
                "delete_metadata_keys": ["owner"],
                "last_updated_by": "untrusted",
            }
        ),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        g.mlflow_authenticated_user = "editor"
        mock_store.return_value.update_issue.return_value = issue
        assert _update_issue("iss-test").status_code == 200
        mock_store.return_value.update_issue.assert_called_once_with(
            issue_id="iss-test",
            status=None,
            name=None,
            description="",
            severity=None,
            categories=[],
            last_updated_by="editor",
            metadata={"new": "value"},
            delete_metadata_keys=["owner"],
        )


def test_search_issues_extended_fields_and_total():
    with (
        app.test_request_context(
            json={
                "experiment_id": "0",
                "name": "latency",
                "statuses": ["pending", "resolved"],
                "severities": ["high"],
                "categories": ["cost"],
                "order_by": ["status ASC"],
                "view": "basic",
                "include_total_count": True,
            }
        ),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        mock_store.return_value.search_issues.return_value = PagedList([], None, total_count=0)
        response = _search_issues()
        assert json.loads(response.get_data())["total_count"] == 0
        mock_store.return_value.search_issues.assert_called_once_with(
            experiment_id="0",
            filter_string=None,
            page_token=None,
            name="latency",
            statuses=["pending", "resolved"],
            severities=["high"],
            categories=["cost"],
            order_by=["status ASC"],
            view="basic",
            include_total_count=True,
        )


@pytest.mark.parametrize("status", ["unknown", ""])
def test_issue_invalid_status_returns_400(status):
    with app.test_request_context(
        json={"experiment_id": "0", "name": "Title", "description": "Details", "status": status}
    ):
        response = _create_issue()
        assert response.status_code == 400
        assert json.loads(response.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("operation", "invalid_fields"),
    [
        ("create", {"categories": "cost"}),
        ("create", {"categories": ["cost", 1]}),
        ("create", {"metadata": {"key": 1}}),
        ("create", {"metadata": []}),
        ("create", {"last_seen_timestamp": "invalid"}),
        ("create", {"last_seen_timestamp": []}),
        ("create", {"last_seen_timestamp": True}),
        ("create", {"last_seen_timestamp": 1.5}),
        ("create", {"last_seen_timestamp": 2**63}),
        ("create", {"root_causes": ["cause", 1]}),
        ("create", {"source_run_id": {}}),
        ("update", {"categories": "cost"}),
        ("update", {"categories": ["cost", 1]}),
        ("update", {"metadata": {"key": 1}}),
        ("update", {"metadata": {"valid": "value", "invalid": False}}),
        ("update", {"metadata": []}),
        ("update", {"delete_metadata_keys": "owner"}),
        ("update", {"delete_metadata_keys": ["owner", 1]}),
        ("update", {"last_seen_timestamp": "invalid"}),
        ("update", {"last_seen_timestamp": {}}),
        ("update", {"last_seen_timestamp": True}),
        ("update", {"last_seen_timestamp": -1}),
        ("update", {"name": []}),
        ("update", {"description": {}}),
        ("update", {"status": 1}),
        ("search", {"statuses": "pending"}),
        ("search", {"statuses": ["pending", 1]}),
        ("search", {"severities": "high"}),
        ("search", {"categories": "cost"}),
        ("search", {"order_by": "name ASC"}),
        ("search", {"include_total_count": "true"}),
        ("search", {"include_trace_count": "true"}),
        ("search", {"name": []}),
        ("search", {"max_results": "invalid"}),
    ],
)
def test_issue_handlers_reject_malformed_fields_before_store_access(operation, invalid_fields):
    payload = {
        "experiment_id": "0",
        "issue_id": "iss-test",
        "name": "Changed",
        "description": "Details",
        **invalid_fields,
    }
    with (
        app.test_request_context(method="PATCH" if operation == "update" else "POST", json=payload),
        mock.patch("mlflow.server.handlers._get_tracking_store") as mock_store,
    ):
        match operation:
            case "create":
                response = _create_issue()
            case "update":
                response = _update_issue("iss-test")
            case "search":
                response = _search_issues()
        assert response.status_code == 400
        assert json.loads(response.get_data())["error_code"] == "INVALID_PARAMETER_VALUE"
        mock_store.assert_not_called()


@pytest.mark.parametrize("operation", ["create", "update"])
@pytest.mark.parametrize("timestamp", [0, "0", 2**63 - 1, str(2**63 - 1), None])
def test_issue_handlers_accept_int64_timestamps_and_omitted_optional_fields(operation, timestamp):
    issue = Issue("iss-test", "0", "Title", "Details", IssueStatus.PENDING, 1, 1)
    payload = {
        "experiment_id": "0",
        "issue_id": "iss-test",
        "name": "Title",
        "description": "Details",
        "last_seen_timestamp": timestamp,
        "metadata": None,
        "categories": None,
        "unknown_field": "ignored",
    }
    with (
        app.test_request_context(method="PATCH" if operation == "update" else "POST", json=payload),
        mock.patch(
            "mlflow.server.handlers._get_tracking_store",
            **{f"return_value.{operation}_issue.return_value": issue},
        ) as mock_store,
    ):
        method = getattr(mock_store.return_value, f"{operation}_issue")
        response = _create_issue() if operation == "create" else _update_issue("iss-test")
        assert response.status_code == 200
        method.assert_called_once()
        if timestamp is None:
            assert "last_seen_timestamp" not in method.call_args.kwargs
        else:
            assert method.call_args.kwargs["last_seen_timestamp"] == int(timestamp)
        assert "metadata" not in method.call_args.kwargs
