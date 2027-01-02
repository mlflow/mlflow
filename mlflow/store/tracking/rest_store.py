import functools
import json
import logging
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import quote

from mlflow.entities.model_registry.prompt_version import PromptVersion

if TYPE_CHECKING:
    from mlflow.entities import DatasetRecord, EvaluationDataset
    from mlflow.genai.scorers.online.entities import OnlineScoringConfig

from google.protobuf.empty_pb2 import Empty
from google.protobuf.struct_pb2 import Value
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from packaging.version import Version

from mlflow.entities import (
    DatasetInput,
    Experiment,
    Issue,
    IssueDetectionRun,
    LoggedModel,
    LoggedModelInput,
    LoggedModelOutput,
    LoggedModelParameter,
    LoggedModelStatus,
    LoggedModelTag,
    Metric,
    Run,
    RunInfo,
    ScorerVersion,
    ViewType,
)
from mlflow.entities.issue import IssueSeverity, IssueStatus
from mlflow.exceptions import MlflowNotImplementedException

# Constants for Databricks API disabled decorator
_DATABRICKS_DATASET_API_NAME = "Evaluation dataset APIs"
_DATABRICKS_DATASET_ALTERNATIVE = "Use the databricks-agents library for dataset operations."
from mlflow.entities.assessment import Assessment, Expectation, Feedback
from mlflow.entities.span import Span
from mlflow.entities.trace import Trace
from mlflow.entities.trace_data import TraceData
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_info_v2 import TraceInfoV2
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_metrics import MetricAggregation, MetricDataPoint, MetricViewType
from mlflow.entities.trace_status import TraceStatus
from mlflow.environment_variables import (
    _MLFLOW_CREATE_LOGGED_MODEL_PARAMS_BATCH_SIZE,
    _MLFLOW_DELETE_TRACES_MAX_BATCH_SIZE,
    _MLFLOW_LOG_LOGGED_MODEL_PARAMS_BATCH_SIZE,
    MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT,
)
from mlflow.exceptions import MlflowException
from mlflow.protos import databricks_pb2
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR
from mlflow.protos.issues_pb2 import (
    CancelIssueDetectionRun,
    CreateIssue,
    DetectIssues,
    GetIssue,
    GetIssueDetectionRun,
    SearchIssues,
    UpdateIssue,
)
from mlflow.protos.label_schemas_pb2 import (
    CreateLabelSchema,
    DeleteLabelSchema,
    GetLabelSchema,
    GetLabelSchemaByName,
    ListLabelSchemas,
    UpdateLabelSchema,
)
from mlflow.protos.review_queues_pb2 import (
    AddItemsToReviewQueue,
    CreateReviewQueue,
    DeleteReviewQueue,
    GetOrCreateUserQueue,
    GetReviewQueue,
    GetReviewQueueByName,
    GetReviewQueueItem,
    ListReviewQueueItems,
    ListReviewQueues,
    RemoveItemsFromReviewQueue,
    SetReviewQueueItemStatus,
    UpdateReviewQueue,
)
from mlflow.protos.service_pb2 import (
    AddDatasetToExperiments,
    BatchGetTraceInfos,
    BatchGetTraces,
    CalculateTraceFilterCorrelation,
    CreateAssessment,
    CreateDataset,
    CreateExperiment,
    CreateLoggedModel,
    CreateRun,
    DeleteAssessment,
    DeleteDataset,
    DeleteDatasetRecords,
    DeleteDatasetTag,
    DeleteExperiment,
    DeleteExperimentTag,
    DeleteLoggedModel,
    DeleteLoggedModelTag,
    DeleteRun,
    DeleteScorer,
    DeleteTag,
    DeleteTraces,
    DeleteTraceTag,
    EndTrace,
    FinalizeLoggedModel,
    GetAssessmentRequest,
    GetDataset,
    GetDatasetExperimentIds,
    GetDatasetRecords,
    GetExperiment,
    GetExperimentByName,
    GetLoggedModel,
    GetMetricHistory,
    GetRun,
    GetScorer,
    GetTrace,
    GetTraceInfo,
    GetTraceInfoV3,
    LinkPromptsToTrace,
    LinkTracesToRun,
    ListScorers,
    ListScorerVersions,
    LogBatch,
    LogInputs,
    LogLoggedModelParamsRequest,
    LogMetric,
    LogModel,
    LogOutputs,
    LogParam,
    MlflowService,
    QueryTraceMetrics,
    RegisterScorer,
    RemoveDatasetFromExperiments,
    RestoreExperiment,
    RestoreRun,
    SearchEvaluationDatasets,
    SearchExperiments,
    SearchLoggedModels,
    SearchRuns,
    SearchTraces,
    SearchTracesV3,
    SetDatasetTags,
    SetExperimentTag,
    SetLoggedModelTags,
    SetTag,
    SetTraceTag,
    StartTrace,
    StartTraceV3,
    TraceRequestMetadata,
    TraceTag,
    UpdateAssessment,
    UpdateExperiment,
    UpdateRun,
    UpsertDatasetRecords,
)
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracking import MAX_RESULTS_QUERY_TRACE_METRICS, SEARCH_TRACES_DEFAULT_MAX_RESULTS
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.store.tracking.gateway.rest_mixin import RestGatewayStoreMixin
from mlflow.store.tracking.mcp_server_registry.rest_mixin import RestMCPServerRegistryMixin
from mlflow.store.tracking.scorer_list_scope import (
    ScorerListScope,
    reject_unsupported_scorer_scope,
)
from mlflow.store.tracking.skill_registry.rest_mixin import RestSkillRegistryMixin
from mlflow.store.workspace_rest_store_mixin import WorkspaceRestStoreMixin
from mlflow.tracing.analysis import TraceFilterCorrelationResult
from mlflow.tracing.utils import generate_assessment_id
from mlflow.tracing.utils.otlp import (
    MLFLOW_EXPERIMENT_ID_HEADER,
    OTLP_TRACES_PATH,
    resource_to_otel_proto,
)
from mlflow.utils.databricks_utils import databricks_api_disabled
from mlflow.utils.proto_json_utils import message_to_dict, message_to_json, parse_dict
from mlflow.utils.rest_utils import (
    _REST_API_PATH_PREFIX,
    _V3_ISSUES_REST_API_PATH_PREFIX,
    _V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX,
    _V3_REST_API_PATH_PREFIX,
    _V3_REVIEW_QUEUES_REST_API_PATH_PREFIX,
    _V3_TRACE_REST_API_PATH_PREFIX,
    MlflowHostCreds,
    call_endpoint,
    extract_api_info_for_service,
    get_logged_model_endpoint,
    get_single_assessment_endpoint,
    get_single_trace_endpoint,
    get_trace_tag_endpoint,
    http_request,
    http_request_safe,
    verify_rest_response,
)
from mlflow.utils.validation import (
    _resolve_experiment_ids_and_locations,
    validate_delete_traces_parameters,
)

_logger = logging.getLogger(__name__)

_UPSERT_DATASET_RECORDS_CHUNK_SIZE = 1000


# MRO Note: RestGatewayStoreMixin must be listed before AbstractStore in the inheritance chain.
# AbstractStore inherits from GatewayStoreMixin which defines abstract Gateway methods.
# RestGatewayStoreMixin provides concrete implementations of those methods. For Python's MRO
# to correctly resolve the Gateway methods to RestGatewayStoreMixin's implementations,
# RestGatewayStoreMixin must appear first in the parent class list.
class RestStore(
    WorkspaceRestStoreMixin,
    RestGatewayStoreMixin,
    RestMCPServerRegistryMixin,
    RestSkillRegistryMixin,
    AbstractStore,
):
    """
    Client for a remote tracking server accessed via REST API calls

    Args
        get_host_creds: Method to be invoked prior to every REST request to get the
            :py:class:`mlflow.rest_utils.MlflowHostCreds` for the request. Note that this
            is a function so that we can obtain fresh credentials in the case of expiry.
    """

    _METHOD_TO_INFO = extract_api_info_for_service(MlflowService, _REST_API_PATH_PREFIX)
    _V3_METHOD_TO_INFO = extract_api_info_for_service(MlflowService, _V3_REST_API_PATH_PREFIX)

    # Set of v3 APIs - includes Gateway APIs from mixin
    _V3_APIS = RestGatewayStoreMixin._V3_GATEWAY_APIS

    def __init__(self, get_host_creds):
        super().__init__()
        self.get_host_creds = get_host_creds

    @staticmethod
    @functools.lru_cache
    def _get_server_version(host_creds: MlflowHostCreds) -> Version | None:
        """
        Get the MLflow server version with caching.

        Args:
            host_creds: MlflowHostCreds object

        Returns:
            Version object if successful, None if failed to retrieve version.
        """
        try:
            response = http_request(
                host_creds=host_creds,
                endpoint="/version",
                method="GET",
                timeout=3,  # Short timeout to fail fast if server version API isn't available
                # Disable non-DB SDK retries; default retry policy takes minutes, which is too long
                max_retries=0,
                # Approximately disable DB SDK retries (0 is interpreted as 'unspecified', so use 1)
                retry_timeout_seconds=1,
                raise_on_status=True,
            )
            return Version(response.text)
        except Exception as e:
            _logger.debug(f"Failed to retrieve server version: {e}")

        return None

    def _call_endpoint(
        self,
        api,
        json_body=None,
        endpoint=None,
        retry_timeout_seconds=None,
        response_proto=None,
    ):
        # Route v3 APIs to v3 endpoints, all others to v2 endpoints
        method_to_info = self._V3_METHOD_TO_INFO if api in self._V3_APIS else self._METHOD_TO_INFO
        self._validate_workspace_support_if_specified()

        if endpoint:
            # Allow customizing the endpoint for compatibility with dynamic endpoints, such as
            # /mlflow/traces/{trace_id}/info.
            _, method = method_to_info[api]
        else:
            endpoint, method = method_to_info[api]
        response_proto = response_proto or api.Response()
        return call_endpoint(
            self.get_host_creds(),
            endpoint,
            method,
            json_body,
            response_proto,
            retry_timeout_seconds=retry_timeout_seconds,
        )

    def search_experiments(
        self,
        view_type=ViewType.ACTIVE_ONLY,
        max_results=None,
        filter_string=None,
        order_by=None,
        page_token=None,
    ):
        req_body = message_to_json(
            SearchExperiments(
                view_type=view_type,
                max_results=max_results,
                page_token=page_token,
                order_by=order_by,
                filter=filter_string,
            )
        )
        response_proto = self._call_endpoint(SearchExperiments, req_body)
        experiments = [Experiment.from_proto(x) for x in response_proto.experiments]
        token = (
            response_proto.next_page_token if response_proto.HasField("next_page_token") else None
        )
        return PagedList(experiments, token)

    def create_experiment(self, name, artifact_location=None, tags=None):
        """
        Create a new experiment.
        If an experiment with the given name already exists, throws exception.

        Args:
            name: Desired name for an experiment.
            artifact_location: Location to store run artifacts.
            tags: A list of :py:class:`mlflow.entities.ExperimentTag` instances to set for the
                experiment.

        Returns:
            experiment_id for the newly created experiment if successful, else None
        """
        tag_protos = [tag.to_proto() for tag in tags] if tags else []
        req_body = message_to_json(
            CreateExperiment(name=name, artifact_location=artifact_location, tags=tag_protos)
        )
        response_proto = self._call_endpoint(CreateExperiment, req_body)
        return response_proto.experiment_id

    def get_experiment(self, experiment_id):
        """
        Fetch the experiment from the backend store.

        Args:
            experiment_id: String id for the experiment

        Returns:
            A single :py:class:`mlflow.entities.Experiment` object if it exists,
            otherwise raises an Exception.
        """
        req_body = message_to_json(GetExperiment(experiment_id=str(experiment_id)))
        response_proto = self._call_endpoint(GetExperiment, req_body)
        return Experiment.from_proto(response_proto.experiment)

    def delete_experiment(self, experiment_id):
        req_body = message_to_json(DeleteExperiment(experiment_id=str(experiment_id)))
        self._call_endpoint(DeleteExperiment, req_body)

    def restore_experiment(self, experiment_id):
        req_body = message_to_json(RestoreExperiment(experiment_id=str(experiment_id)))
        self._call_endpoint(RestoreExperiment, req_body)

    def rename_experiment(self, experiment_id, new_name):
        req_body = message_to_json(
            UpdateExperiment(experiment_id=str(experiment_id), new_name=new_name)
        )
        self._call_endpoint(UpdateExperiment, req_body)

    def get_run(self, run_id):
        """
        Fetch the run from backend store

        Args:
            run_id: Unique identifier for the run

        Returns:
            A single Run object if it exists, otherwise raises an Exception
        """
        req_body = message_to_json(GetRun(run_uuid=run_id, run_id=run_id))
        response_proto = self._call_endpoint(GetRun, req_body)
        return Run.from_proto(response_proto.run)

    def update_run_info(self, run_id, run_status, end_time, run_name):
        """Updates the metadata of the specified run."""
        req_body = message_to_json(
            UpdateRun(
                run_uuid=run_id,
                run_id=run_id,
                status=run_status,
                end_time=end_time,
                run_name=run_name,
            )
        )
        response_proto = self._call_endpoint(UpdateRun, req_body)
        return RunInfo.from_proto(response_proto.run_info)

    def create_run(self, experiment_id, user_id, start_time, tags, run_name):
        """
        Create a run under the specified experiment ID, setting the run's status to "RUNNING"
        and the start time to the current time.

        Args:
            experiment_id: ID of the experiment for this run.
            user_id: ID of the user launching this run.
            start_time: timestamp of the initialization of the run.
            tags: tags to apply to this run at initialization.
            run_name: Name of this run.

        Returns:
            The created Run object.
        """

        tag_protos = [tag.to_proto() for tag in tags]
        req_body = message_to_json(
            CreateRun(
                experiment_id=str(experiment_id),
                user_id=user_id,
                start_time=start_time,
                tags=tag_protos,
                run_name=run_name,
            )
        )
        response_proto = self._call_endpoint(CreateRun, req_body)
        return Run.from_proto(response_proto.run)

    def start_trace(self, trace_info: TraceInfo) -> TraceInfo:
        """
        Create a new trace using the V3 API format.

        NB: The backend API is named "StartTraceV3" for some internal reason, but actually
        it is supposed to be called at the end of the trace.

        Args:
            trace_info: The TraceInfo object to create in the backend.

        Returns:
            The returned TraceInfo object from the backend.
        """
        return self._start_trace_v3(trace_info, assign_missing_assessment_ids=True)

    def _start_trace_v3(
        self, trace_info: TraceInfo, *, assign_missing_assessment_ids: bool
    ) -> TraceInfo:
        # NB: The Databricks backend expects a Trace object, not a TraceInfo object, although
        # it doesn't use the data field at all. Trace data increases the payload size significantly,
        # so we create a Trace object with an empty data field here.
        trace_proto = Trace(info=trace_info, data=TraceData(spans=[])).to_proto()
        if assign_missing_assessment_ids:
            # Assessments logged during the trace don't have IDs yet. Assign them in the request,
            # not on the caller's objects, so that if the request is retried after the server
            # stored it, the server updates the same assessments instead of adding new ones.
            for assessment in trace_proto.trace_info.assessments:
                if not assessment.assessment_id:
                    assessment.assessment_id = generate_assessment_id()
        req_body = message_to_json(StartTraceV3(trace=trace_proto))

        try:
            response_proto = self._call_endpoint(
                # NB: _call_endpoint doesn't handle versioning between v2 and v3 endpoint
                # yet, so manually passing the v3 endpoint here.
                StartTraceV3,
                req_body,
                endpoint=_V3_TRACE_REST_API_PATH_PREFIX,
                retry_timeout_seconds=MLFLOW_ASYNC_TRACE_LOGGING_RETRY_TIMEOUT.get(),
            )
            return TraceInfo.from_proto(response_proto.trace.trace_info)
        except MlflowException as e:
            if e.error_code == databricks_pb2.ErrorCode.Name(databricks_pb2.ENDPOINT_NOT_FOUND):
                _logger.debug(
                    "Server does not support StartTraceV3 API yet. Falling back to V2 API."
                )
                return self._create_trace_v2_fallback(trace_info)
            raise

    def _create_trace_v2_fallback(self, trace_info: TraceInfo) -> TraceInfo:
        """
        Create a new trace using the V2 API format. This is a fallback for the case where the
        client is v3 but the tracking server does not support v3 yet(<= 3.2.0).
        """
        trace_info_v2 = self.deprecated_start_trace_v2(
            experiment_id=trace_info.experiment_id,
            timestamp_ms=trace_info.request_time,
            request_metadata=trace_info.trace_metadata,
            tags=trace_info.tags,
        )
        self.deprecated_end_trace_v2(
            request_id=trace_info_v2.request_id,
            timestamp_ms=trace_info.request_time + trace_info.execution_duration,
            status=trace_info.status,
            request_metadata=trace_info.trace_metadata,
            tags=trace_info.tags,
        )
        return trace_info_v2.to_v3()

    def delete_traces(
        self,
        experiment_id: str,
        max_timestamp_millis: int | None = None,
        max_traces: int | None = None,
        trace_ids: list[str] | None = None,
    ) -> int:
        validate_delete_traces_parameters(max_timestamp_millis, max_traces, trace_ids)
        # If deleting by trace_ids, split into batches to avoid hitting the
        # Databricks server limit
        if trace_ids:
            batch_size = _MLFLOW_DELETE_TRACES_MAX_BATCH_SIZE.get()
            total_deleted = 0
            for i in range(0, len(trace_ids), batch_size):
                batch = trace_ids[i : i + batch_size]
                req_body = message_to_json(
                    DeleteTraces(
                        experiment_id=experiment_id,
                        max_timestamp_millis=max_timestamp_millis,
                        max_traces=max_traces,
                        request_ids=batch,
                    )
                )
                res = self._call_endpoint(DeleteTraces, req_body)
                total_deleted += res.traces_deleted
            return total_deleted
        else:
            req_body = message_to_json(
                DeleteTraces(
                    experiment_id=experiment_id,
                    max_timestamp_millis=max_timestamp_millis,
                    max_traces=max_traces,
                    request_ids=trace_ids,
                )
            )
            res = self._call_endpoint(DeleteTraces, req_body)
            return res.traces_deleted

    def get_trace_info(self, trace_id: str) -> TraceInfo:
        """
        Get the trace matching the `trace_id`.

        Args:
            trace_id: String id of the trace to fetch.

        Returns:
            The fetched Trace object, of type ``mlflow.entities.TraceInfo``.
        """
        trace_v3_req_body = message_to_json(GetTraceInfoV3(trace_id=trace_id))
        trace_v3_endpoint = get_single_trace_endpoint(trace_id)
        try:
            trace_v3_response_proto = self._call_endpoint(
                GetTraceInfoV3, trace_v3_req_body, endpoint=trace_v3_endpoint
            )
            return TraceInfo.from_proto(trace_v3_response_proto.trace.trace_info)
        except MlflowException as e:
            # If the tracking server does not support V3 trace API yet, fallback to V2 API.
            if e.error_code != databricks_pb2.ErrorCode.Name(databricks_pb2.ENDPOINT_NOT_FOUND):
                raise
            _logger.debug("Server does not support GetTraceInfoV3 API yet. Falling back to V2 API.")

        req_body = message_to_json(GetTraceInfo(request_id=trace_id))
        endpoint = get_single_trace_endpoint(trace_id, use_v3=False)
        response_proto = self._call_endpoint(GetTraceInfo, req_body, endpoint=endpoint)
        return TraceInfoV2.from_proto(response_proto.trace_info).to_v3()

    def get_trace(self, trace_id: str, *, allow_partial: bool = False) -> Trace:
        req_body = message_to_json(GetTrace(trace_id=trace_id, allow_partial=allow_partial))
        try:
            response_proto = self._call_endpoint(
                GetTrace, req_body, endpoint=f"{_V3_TRACE_REST_API_PATH_PREFIX}/get"
            )
            return Trace.from_proto(response_proto.trace)
        except MlflowException as e:
            # Note: Old servers might match the route pattern /mlflow/traces/{trace_id} and
            # interpret "get" as the trace_id parameter, we should catch this and raise
            # NotImplementedException for downstream handling.
            if (
                e.error_code
                == databricks_pb2.ErrorCode.Name(databricks_pb2.RESOURCE_DOES_NOT_EXIST)
                and "Trace with ID 'get' not found" in e.message
            ):
                raise MlflowNotImplementedException()
            raise

    def batch_get_traces(
        self,
        trace_ids: list[str],
        location: str | None = None,
        experiment_ids: list[str] | None = None,
    ) -> list[Trace]:
        """
        Get a batch of complete traces with spans for given trace ids.

        Args:
            trace_ids: List of trace IDs to fetch.
            location: Location of the trace. Should be None for OSS backend.
            experiment_ids: Optional list of experiment IDs to scope the query to. Forwarded
                to the remote backend only when explicitly set; a value of None is not
                forwarded, since it has different semantics (no restriction) than an
                explicit empty list (deny all, which is resolved locally without a request).

        Returns:
            List of Trace objects.
        """
        if experiment_ids is not None and not experiment_ids:
            return []
        request = BatchGetTraces(trace_ids=trace_ids)
        if experiment_ids is not None:
            request.experiment_ids.extend(experiment_ids)
        req_body = message_to_json(request)
        response_proto = self._call_endpoint(
            BatchGetTraces, req_body, endpoint=f"{_V3_TRACE_REST_API_PATH_PREFIX}/batchGet"
        )
        return [Trace.from_proto(proto) for proto in response_proto.traces]

    def batch_get_trace_infos(
        self,
        trace_ids: list[str],
        location: str | None = None,
        experiment_ids: list[str] | None = None,
    ) -> list[TraceInfo]:
        """
        Get trace metadata (TraceInfo) for given trace IDs without loading spans.

        Args:
            trace_ids: List of trace IDs to fetch.
            location: Location of the trace. Should be None for OSS backend.
            experiment_ids: Optional list of experiment IDs to scope the query to. Forwarded
                to the remote backend only when explicitly set; a value of None is not
                forwarded, since it has different semantics (no restriction) than an
                explicit empty list (deny all, which is resolved locally without a request).

        Returns:
            List of TraceInfo objects.
        """
        if experiment_ids is not None and not experiment_ids:
            return []
        request = BatchGetTraceInfos(trace_ids=trace_ids)
        if experiment_ids is not None:
            request.experiment_ids.extend(experiment_ids)
        req_body = message_to_json(request)
        response_proto = self._call_endpoint(
            BatchGetTraceInfos,
            req_body,
            endpoint=f"{_V3_TRACE_REST_API_PATH_PREFIX}/batchGetInfos",
        )
        return [TraceInfo.from_proto(proto) for proto in response_proto.trace_infos]

    def search_traces(
        self,
        experiment_ids: list[str] | None = None,
        filter_string: str | None = None,
        max_results: int = SEARCH_TRACES_DEFAULT_MAX_RESULTS,
        order_by: list[str] | None = None,
        page_token: str | None = None,
        model_id: str | None = None,
        locations: list[str] | None = None,
    ):
        locations = _resolve_experiment_ids_and_locations(experiment_ids, locations)

        if model_id is not None:
            raise MlflowException.invalid_parameter_value(
                "Searching traces by model_id is not supported on the current tracking server.",
            )

        return self._search_traces(
            locations=locations,
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by,
            page_token=page_token,
        )

    def _search_traces(
        self,
        locations: list[str],
        filter_string: str | None = None,
        max_results: int = SEARCH_TRACES_DEFAULT_MAX_RESULTS,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> tuple[list[TraceInfo], str | None]:
        # Create trace_locations from experiment_ids for the V3 API
        trace_locations = []
        for exp_id in locations:
            try:
                location = TraceLocation.from_experiment_id(exp_id)
                proto_location = location.to_proto()
                trace_locations.append(proto_location)
            except Exception as e:
                raise MlflowException(
                    f"Invalid experiment ID format: {exp_id}. Error: {e!s}"
                ) from e

        # Create V3 request message using protobuf
        request = SearchTracesV3(
            locations=trace_locations,
            filter=filter_string,
            max_results=max_results,
            order_by=order_by,
            page_token=page_token,
        )

        req_body = message_to_json(request)
        v3_endpoint = f"{_V3_TRACE_REST_API_PATH_PREFIX}/search"

        try:
            response_proto = self._call_endpoint(SearchTracesV3, req_body, v3_endpoint)
        except MlflowException as e:
            if e.error_code == databricks_pb2.ErrorCode.Name(databricks_pb2.ENDPOINT_NOT_FOUND):
                _logger.debug(
                    "Server does not support SearchTracesV3 API yet. Falling back to V2 API."
                )
                v2_request = SearchTraces(
                    experiment_ids=locations,
                    filter=filter_string,
                    max_results=max_results,
                    order_by=order_by,
                    page_token=page_token,
                )
                v2_req_body = message_to_json(v2_request)
                response_proto = self._call_endpoint(SearchTraces, v2_req_body)
            else:
                raise

        trace_infos = [TraceInfo.from_proto(t) for t in response_proto.traces]
        return trace_infos, response_proto.next_page_token or None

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

        Returns:
            TraceFilterCorrelationResult containing NPMI analytics data.
        """
        request = CalculateTraceFilterCorrelation(
            experiment_ids=experiment_ids,
            filter_string1=filter_string1,
            filter_string2=filter_string2,
        )
        if base_filter is not None:
            request.base_filter = base_filter

        req_body = message_to_json(request)
        v3_endpoint = f"{_V3_TRACE_REST_API_PATH_PREFIX}/calculate-filter-correlation"
        response_proto = self._call_endpoint(CalculateTraceFilterCorrelation, req_body, v3_endpoint)
        return TraceFilterCorrelationResult.from_proto(response_proto)

    def set_trace_tag(self, trace_id: str, key: str, value: str):
        """
        Set a tag on the trace with the given trace_id.

        Args:
            trace_id: The ID of the trace.
            key: The string key of the tag.
            value: The string value of the tag.
        """
        # Always use v2 endpoint
        req_body = message_to_json(SetTraceTag(key=key, value=value))
        self._call_endpoint(SetTraceTag, req_body, endpoint=get_trace_tag_endpoint(trace_id))

    def delete_trace_tag(self, trace_id: str, key: str):
        """
        Delete a tag on the trace with the given trace_id.

        Args:
            trace_id: The ID of the trace.
            key: The string key of the tag.
        """
        # Always use v2 endpoint
        req_body = message_to_json(DeleteTraceTag(key=key))
        self._call_endpoint(DeleteTraceTag, req_body, endpoint=get_trace_tag_endpoint(trace_id))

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
    ) -> PagedList[MetricDataPoint]:
        max_results = max_results or MAX_RESULTS_QUERY_TRACE_METRICS
        request = QueryTraceMetrics(
            experiment_ids=experiment_ids,
            view_type=view_type.to_proto(),
            metric_name=metric_name,
            aggregations=[agg.to_proto() for agg in aggregations],
            max_results=max_results,
        )
        if dimensions:
            request.dimensions.extend(dimensions)
        if filters:
            request.filters.extend(filters)
        if time_interval_seconds is not None:
            request.time_interval_seconds = time_interval_seconds
        if start_time_ms is not None:
            request.start_time_ms = start_time_ms
        if end_time_ms is not None:
            request.end_time_ms = end_time_ms
        if page_token is not None:
            request.page_token = page_token

        req_body = message_to_json(request)
        endpoint = f"{_V3_TRACE_REST_API_PATH_PREFIX}/metrics"
        response_proto = self._call_endpoint(QueryTraceMetrics, req_body, endpoint)

        data_points = [MetricDataPoint.from_proto(dp) for dp in response_proto.data_points]
        token = response_proto.next_page_token or None
        return PagedList(data_points, token)

    def get_assessment(self, trace_id: str, assessment_id: str) -> Assessment:
        """
        Get an assessment entity from the backend store.
        """
        req_body = message_to_json(
            GetAssessmentRequest(trace_id=trace_id, assessment_id=assessment_id)
        )
        response_proto = self._call_endpoint(
            GetAssessmentRequest,
            req_body,
            endpoint=get_single_assessment_endpoint(trace_id, assessment_id),
        )
        return Assessment.from_proto(response_proto.assessment)

    def create_assessment(self, assessment: Assessment) -> Assessment:
        """
        Create an assessment entity in the backend store.

        Args:
            assessment: The assessment to log (without an assessment_id).

        Returns:
            The created Assessment object.
        """
        req_body = message_to_json(CreateAssessment(assessment=assessment.to_proto()))
        response_proto = self._call_endpoint(
            CreateAssessment,
            req_body,
            endpoint=f"{_V3_TRACE_REST_API_PATH_PREFIX}/{assessment.trace_id}/assessments",
        )
        return Assessment.from_proto(response_proto.assessment)

    def update_assessment(
        self,
        trace_id: str,
        assessment_id: str,
        name: str | None = None,
        expectation: Expectation | None = None,
        feedback: Feedback | None = None,
        rationale: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> Assessment:
        """
        Update an existing assessment entity in the backend store.

        Args:
            trace_id: The ID of the trace.
            assessment_id: The ID of the assessment to update.
            name: The updated name of the assessment.
            expectation: The updated expectation value of the assessment.
            feedback: The updated feedback value of the assessment.
            rationale: The updated rationale of the assessment.
            metadata: Additional metadata for the assessment.
        """
        if expectation is not None and feedback is not None:
            raise MlflowException.invalid_parameter_value(
                "Exactly one of `expectation` or `feedback` should be specified."
            )

        update = UpdateAssessment()

        # The assessment object to be sent to the backend (only contains fields to update and IDs)
        assessment = update.assessment
        # Field mask specifies which fields to update.
        mask = update.update_mask

        assessment.assessment_id = assessment_id
        assessment.trace_id = trace_id

        if name is not None:
            assessment.assessment_name = name
            mask.paths.append("assessment_name")
        if expectation is not None:
            assessment.expectation.CopyFrom(expectation.to_proto())
            mask.paths.append("expectation")
        if feedback is not None:
            assessment.feedback.CopyFrom(feedback.to_proto())
            mask.paths.append("feedback")
        if rationale is not None:
            assessment.rationale = rationale
            mask.paths.append("rationale")
        if metadata is not None:
            assessment.metadata.update({k: str(v) for k, v in metadata.items()})
            mask.paths.append("metadata")

        req_body = message_to_json(update)
        response_proto = self._call_endpoint(
            UpdateAssessment,
            req_body,
            endpoint=get_single_assessment_endpoint(trace_id, assessment_id),
        )
        return Assessment.from_proto(response_proto.assessment)

    def delete_assessment(self, trace_id: str, assessment_id: str):
        """
        Delete an assessment associated with a trace.

        Args:
            trace_id: String ID of the trace.
            assessment_id: String ID of the assessment to delete.
        """
        req_body = message_to_json(DeleteAssessment(trace_id=trace_id, assessment_id=assessment_id))
        self._call_endpoint(
            DeleteAssessment,
            req_body,
            endpoint=get_single_assessment_endpoint(trace_id, assessment_id),
        )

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
        Create a new issue.

        Args:
            experiment_id: The experiment ID.
            name: Short descriptive name for the issue.
            description: Detailed description of the issue.
            status: Issue status. Defaults to IssueStatus.PENDING.
            severity: Optional severity level indicator.
            root_causes: Optional list of root cause analyses.
            source_run_id: Optional MLflow run ID that discovered this issue.
            categories: Optional list of categories for the issue.
            created_by: Optional identifier for who created this issue.
            issue_id: Optional iss-* ID (at most 36 characters); reuse returns a conflict.
            last_seen_timestamp: Latest observation in milliseconds; defaults to creation time.
            metadata: String metadata map (at most 100 entries).

        Returns:
            The created Issue entity.
        """
        req_body = message_to_json(
            CreateIssue(
                experiment_id=experiment_id,
                name=name,
                description=description,
                status=str(status),
                severity=str(severity) if severity is not None else None,
                root_causes=root_causes or [],
                source_run_id=source_run_id,
                categories=categories or [],
                created_by=created_by,
                issue_id=issue_id,
                last_seen_timestamp=last_seen_timestamp,
                metadata=metadata,
            )
        )
        response_proto = self._call_endpoint(
            CreateIssue, req_body, endpoint=_V3_ISSUES_REST_API_PATH_PREFIX
        )
        return Issue.from_proto(response_proto.issue)

    def get_issue(self, issue_id: str) -> Issue:
        """
        Get an issue by ID.

        Args:
            issue_id: The ID of the issue to retrieve.

        Returns:
            The Issue entity.
        """
        req_body = message_to_json(GetIssue(issue_id=issue_id))
        response_proto = self._call_endpoint(
            GetIssue, req_body, endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/{issue_id}"
        )
        return Issue.from_proto(response_proto.issue)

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
        req_body = message_to_json(
            UpdateIssue(
                issue_id=issue_id,
                status=str(status) if status is not None else None,
                name=name,
                description=description,
                severity=str(severity) if severity is not None else None,
                categories=categories,
                last_seen_timestamp=last_seen_timestamp,
                last_updated_by=last_updated_by,
                metadata=metadata,
                delete_metadata_keys=delete_metadata_keys,
            )
        )
        # Protobuf JSON omits empty repeated fields; retain an explicit clear operation.
        if categories is not None:
            body = json.loads(req_body)
            body["categories"] = categories
            req_body = json.dumps(body)
        response_proto = self._call_endpoint(
            UpdateIssue, req_body, endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/{issue_id}"
        )
        return Issue.from_proto(response_proto.issue)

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
            max_results: Maximum number of results to return.
            page_token: Token for pagination.
            include_trace_count: Whether to include the count of traces impacted by each issue.
            name: Case-insensitive literal substring of the name (not a wildcard pattern).
            statuses: Accepted status values, ORed within the list.
            severities: Accepted severity values, ORed within the list.
            categories: Match any category, ignoring case and surrounding whitespace.
                Different filter fields are ANDed.
            order_by: Field and optional ASC/DESC; supports name, status, severity and timestamps.
                Issue ID breaks ties. Omit to retain the legacy severity/count/creation ordering.
            include_total_count: Return the matching count before pagination in total_count.
            view: "basic" returns an empty description and omits root_causes and metadata.
                The default is "full".

        Returns:
            A PagedList of Issue entities.
        """
        req_body = message_to_json(
            SearchIssues(
                experiment_id=experiment_id,
                filter_string=filter_string,
                max_results=max_results,
                page_token=page_token,
                include_trace_count=include_trace_count,
                name=name,
                statuses=statuses,
                severities=severities,
                categories=categories,
                order_by=order_by,
                include_total_count=True if include_total_count else None,
                view=view,
            )
        )
        response_proto = self._call_endpoint(
            SearchIssues, req_body, endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/search"
        )
        issues = [Issue.from_proto(issue_proto) for issue_proto in response_proto.issues]
        return PagedList(
            issues,
            response_proto.next_page_token or None,
            total_count=response_proto.total_count
            if response_proto.HasField("total_count")
            else None,
        )

    def detect_issues(
        self,
        experiment_id: str,
        *,
        filter_string: str | None = None,
        model: str | None = None,
        trace_ids: list[str] | None = None,
        idempotency_token: str | None = None,
    ) -> IssueDetectionRun:
        """
        Start an issue detection run over an experiment's traces.

        Args:
            experiment_id: The experiment whose traces to analyze.
            filter_string: Restricts the run to traces matching this ``search_traces`` filter.
            model: The model to analyze traces with, as ``"<provider>:/<model>"`` or
                ``"gateway:/<endpoint>"``. Required.
            trace_ids: The IDs of the traces to analyze. Cannot be combined with
                ``filter_string``.
            idempotency_token: Makes the request safe to retry: a request with the same token
                as the caller's earlier one returns the run that request started.

        Returns:
            The run, which has just started.
        """
        # The server refuses a request without a model too. Refusing it here says what to pass.
        if not model:
            raise MlflowException.invalid_parameter_value(
                "`model` is required to detect issues on an MLflow tracking server. Pass it as "
                "'<provider>:/<model>' or 'gateway:/<endpoint>'."
            )
        req_body = message_to_json(
            DetectIssues(
                experiment_id=experiment_id,
                filter_string=filter_string,
                model=model,
                trace_ids=trace_ids or [],
                idempotency_token=idempotency_token,
            )
        )
        response_proto = self._call_endpoint(
            DetectIssues, req_body, endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/detect"
        )
        return IssueDetectionRun.from_proto(response_proto.issue_detection_run)

    def get_issue_detection_run(self, run_id: str) -> IssueDetectionRun:
        """
        Get an issue detection run.

        Args:
            run_id: ID of the run.

        Returns:
            The run.
        """
        req_body = message_to_json(GetIssueDetectionRun(run_id=run_id))
        response_proto = self._call_endpoint(
            GetIssueDetectionRun,
            req_body,
            endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/detection-runs/{run_id}",
        )
        return IssueDetectionRun.from_proto(response_proto.issue_detection_run)

    def cancel_issue_detection_run(self, run_id: str) -> IssueDetectionRun:
        """
        Cancel an issue detection run. Canceling a run that has ended returns it unchanged.

        Args:
            run_id: ID of the run.

        Returns:
            The run.
        """
        req_body = message_to_json(CancelIssueDetectionRun(run_id=run_id))
        response_proto = self._call_endpoint(
            CancelIssueDetectionRun,
            req_body,
            endpoint=f"{_V3_ISSUES_REST_API_PATH_PREFIX}/detection-runs/{run_id}/cancel",
        )
        return IssueDetectionRun.from_proto(response_proto.issue_detection_run)

    # ----- Label schemas (tracking-store CRUD) -----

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
        # Lazy import — mlflow.genai.__init__ transitively imports the
        # artifact-repo registry, which imports RestStore, so a top-level
        # import here creates a circular load.
        from mlflow.genai.label_schemas.label_schemas import (
            LabelSchema,
            LabelSchemaType,
            _input_to_proto,
        )

        type_proto = LabelSchemaType(str(type)).to_proto()
        req = CreateLabelSchema(
            experiment_id=str(experiment_id),
            name=name,
            type=type_proto,
            input=_input_to_proto(input),
            enable_comment=enable_comment,
        )
        if instruction is not None:
            req.instruction = instruction
        response_proto = self._call_endpoint(
            CreateLabelSchema,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/create",
        )
        return LabelSchema.from_proto(response_proto.label_schema)

    def get_label_schema(self, schema_id):
        from mlflow.genai.label_schemas.label_schemas import LabelSchema

        req = GetLabelSchema(schema_id=schema_id)
        response_proto = self._call_endpoint(
            GetLabelSchema,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/get",
        )
        return LabelSchema.from_proto(response_proto.label_schema)

    def get_label_schema_by_name(self, experiment_id, name):
        from mlflow.genai.label_schemas.label_schemas import LabelSchema

        req = GetLabelSchemaByName(experiment_id=str(experiment_id), name=name)
        response_proto = self._call_endpoint(
            GetLabelSchemaByName,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/get-by-name",
        )
        return LabelSchema.from_proto(response_proto.label_schema)

    def list_label_schemas(self, experiment_id, max_results=100, page_token=None):
        from mlflow.genai.label_schemas.label_schemas import LabelSchema

        req = ListLabelSchemas(experiment_id=str(experiment_id), max_results=max_results)
        if page_token is not None:
            req.page_token = page_token
        response_proto = self._call_endpoint(
            ListLabelSchemas,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/list",
        )
        schemas = [LabelSchema.from_proto(s) for s in response_proto.label_schemas]
        return PagedList(schemas, response_proto.next_page_token or None)

    def update_label_schema(
        self,
        schema_id,
        *,
        name=None,
        instruction=None,
        enable_comment=None,
        input=None,
    ):
        from mlflow.genai.label_schemas.label_schemas import LabelSchema, _input_to_proto

        req = UpdateLabelSchema(schema_id=schema_id)
        if name is not None:
            req.name = name
        if instruction is not None:
            req.instruction = instruction
        if enable_comment is not None:
            req.enable_comment = enable_comment
        if input is not None:
            req.input.CopyFrom(_input_to_proto(input))
        response_proto = self._call_endpoint(
            UpdateLabelSchema,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/update",
        )
        return LabelSchema.from_proto(response_proto.label_schema)

    def delete_label_schema(self, schema_id):
        req = DeleteLabelSchema(schema_id=schema_id)
        self._call_endpoint(
            DeleteLabelSchema,
            message_to_json(req),
            endpoint=f"{_V3_LABEL_SCHEMAS_REST_API_PATH_PREFIX}/delete",
        )

    # ------------------------------------------------------------------
    # Review queues. See mlflow/genai/review_queues/. Lazy entity imports
    # avoid the mlflow.genai -> artifact-repo-registry -> RestStore cycle.
    # ------------------------------------------------------------------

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
        from mlflow.genai.review_queues import ReviewQueue
        from mlflow.genai.review_queues.validation import coerce_queue_type

        req = CreateReviewQueue(
            experiment_id=str(experiment_id),
            name=name,
            queue_type=coerce_queue_type(queue_type).to_proto(),
            users=list(users) if users is not None else [],
            schema_ids=list(schema_ids) if schema_ids is not None else [],
        )
        if created_by is not None:
            req.created_by = created_by
        response_proto = self._call_endpoint(
            CreateReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/create",
        )
        return ReviewQueue.from_proto(response_proto.review_queue)

    def get_or_create_user_queue(self, experiment_id, *, user):
        from mlflow.genai.review_queues import ReviewQueue

        req = GetOrCreateUserQueue(experiment_id=str(experiment_id), user=user)
        response_proto = self._call_endpoint(
            GetOrCreateUserQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/get-or-create-user",
        )
        return ReviewQueue.from_proto(response_proto.review_queue)

    def get_review_queue(self, queue_id, *, with_item_counts=True):
        from mlflow.genai.review_queues import ReviewQueue

        req = GetReviewQueue(queue_id=queue_id)
        response_proto = self._call_endpoint(
            GetReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/get",
        )
        return ReviewQueue.from_proto(response_proto.review_queue)

    def get_review_queue_by_name(self, experiment_id, *, name, with_item_counts=True):
        from mlflow.genai.review_queues import ReviewQueue

        req = GetReviewQueueByName(experiment_id=str(experiment_id), name=name)
        response_proto = self._call_endpoint(
            GetReviewQueueByName,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/get-by-name",
        )
        return ReviewQueue.from_proto(response_proto.review_queue)

    def list_review_queues(
        self, experiment_id, *, user=None, item_id=None, max_results=None, page_token=None
    ):
        from mlflow.genai.review_queues import ReviewQueue

        req = ListReviewQueues(experiment_id=str(experiment_id))
        if user is not None:
            req.user = user
        if item_id is not None:
            req.item_id = item_id
        if max_results is not None:
            req.max_results = max_results
        if page_token is not None:
            req.page_token = page_token
        response_proto = self._call_endpoint(
            ListReviewQueues,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/list",
        )
        queues = [ReviewQueue.from_proto(q) for q in response_proto.review_queues]
        return PagedList(queues, response_proto.next_page_token or None)

    def update_review_queue(
        self, queue_id, *, name=None, new_owner=None, users=None, schema_ids=None
    ):
        from mlflow.genai.review_queues import ReviewQueue

        req = UpdateReviewQueue(queue_id=queue_id)
        if name is not None:
            req.name = name
        if new_owner is not None:
            req.new_owner = new_owner
        if users is not None:
            req.update_users = True
            req.users.extend(users)
        if schema_ids is not None:
            req.update_schema_ids = True
            req.schema_ids.extend(schema_ids)
        response_proto = self._call_endpoint(
            UpdateReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/update",
        )
        return ReviewQueue.from_proto(response_proto.review_queue)

    def delete_review_queue(self, queue_id):
        req = DeleteReviewQueue(queue_id=queue_id)
        self._call_endpoint(
            DeleteReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/delete",
        )

    def add_items_to_review_queue(self, queue_id, *, item_ids, item_type="trace"):
        from mlflow.genai.review_queues import ReviewQueueItem
        from mlflow.genai.review_queues.validation import coerce_item_type

        req = AddItemsToReviewQueue(
            queue_id=queue_id,
            item_type=coerce_item_type(item_type).to_proto(),
            item_ids=list(item_ids),
        )
        response_proto = self._call_endpoint(
            AddItemsToReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/items/add",
        )
        return [ReviewQueueItem.from_proto(i) for i in response_proto.items]

    def remove_items_from_review_queue(self, queue_id, *, item_ids):
        req = RemoveItemsFromReviewQueue(queue_id=queue_id, item_ids=list(item_ids))
        self._call_endpoint(
            RemoveItemsFromReviewQueue,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/items/remove",
        )

    def list_review_queue_items(self, queue_id, *, status=None, max_results=None, page_token=None):
        from mlflow.genai.review_queues import ReviewQueueItem
        from mlflow.genai.review_queues.validation import coerce_status

        req = ListReviewQueueItems(queue_id=queue_id)
        if status is not None:
            req.status = coerce_status(status).to_proto()
        if max_results is not None:
            req.max_results = max_results
        if page_token is not None:
            req.page_token = page_token
        self._validate_workspace_support_if_specified()
        # Assignees are an opt-in JSON extension of the protobuf response.
        response = http_request_safe(
            host_creds=self.get_host_creds(),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/items/list",
            method="GET",
            params={**message_to_dict(req), "include_assignees": "true"},
            raise_on_status=False,
        )
        body = response.json()
        response_proto = ListReviewQueueItems.Response()
        parse_dict(body, response_proto)
        items = [ReviewQueueItem.from_proto(item) for item in response_proto.items]
        for item, entry in zip(items, body.get("items") or [], strict=True):
            item.assignees = entry.get("assignees")
        return PagedList(items, response_proto.next_page_token or None)

    def get_review_queue_item(self, queue_id, *, item_id):
        from mlflow.genai.review_queues import ReviewQueueItem

        req = GetReviewQueueItem(queue_id=queue_id, item_id=item_id)
        self._validate_workspace_support_if_specified()
        # Assignees are the same opt-in JSON extension as list, so the two return equal items.
        response = http_request_safe(
            host_creds=self.get_host_creds(),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/items/get",
            method="GET",
            params={**message_to_dict(req), "include_assignees": "true"},
            raise_on_status=False,
        )
        body = response.json()
        response_proto = GetReviewQueueItem.Response()
        parse_dict(body, response_proto)
        item = ReviewQueueItem.from_proto(response_proto.item)
        item.assignees = body.get("item", {}).get("assignees")
        return item

    def set_review_queue_item_status(self, queue_id, *, item_id, status, completed_by=None):
        from mlflow.genai.review_queues import ReviewQueueItem
        from mlflow.genai.review_queues.validation import coerce_status

        req = SetReviewQueueItemStatus(
            queue_id=queue_id,
            item_id=item_id,
            status=coerce_status(status).to_proto(),
        )
        if completed_by is not None:
            req.completed_by = completed_by
        response_proto = self._call_endpoint(
            SetReviewQueueItemStatus,
            message_to_json(req),
            endpoint=f"{_V3_REVIEW_QUEUES_REST_API_PATH_PREFIX}/items/set-status",
        )
        return ReviewQueueItem.from_proto(response_proto.item)

    def log_metric(self, run_id: str, metric: Metric):
        """
        Log a metric for the specified run

        Args:
            run_id: String id for the run
            metric: Metric instance to log
        """
        req_body = message_to_json(
            LogMetric(
                run_uuid=run_id,
                run_id=run_id,
                key=metric.key,
                value=metric.value,
                timestamp=metric.timestamp,
                step=metric.step,
                model_id=metric.model_id,
                dataset_name=metric.dataset_name,
                dataset_digest=metric.dataset_digest,
            )
        )
        self._call_endpoint(LogMetric, req_body)

    def log_param(self, run_id, param):
        """
        Log a param for the specified run

        Args:
            run_id: String id for the run
            param: Param instance to log
        """
        req_body = message_to_json(
            LogParam(run_uuid=run_id, run_id=run_id, key=param.key, value=param.value)
        )
        self._call_endpoint(LogParam, req_body)

    def set_experiment_tag(self, experiment_id, tag):
        """
        Set a tag for the specified experiment

        Args:
            experiment_id: String ID of the experiment
            tag: ExperimentRunTag instance to log
        """
        req_body = message_to_json(
            SetExperimentTag(experiment_id=experiment_id, key=tag.key, value=tag.value)
        )
        self._call_endpoint(SetExperimentTag, req_body)

    def delete_experiment_tag(self, experiment_id, key):
        """
        Delete a tag from the specified experiment

        Args:
            experiment_id: String ID of the experiment
            key: String name of the tag to be deleted
        """
        req_body = message_to_json(DeleteExperimentTag(experiment_id=experiment_id, key=key))
        self._call_endpoint(DeleteExperimentTag, req_body)

    def set_tag(self, run_id, tag):
        """
        Set a tag for the specified run

        Args:
            run_id: String ID of the run
            tag: RunTag instance to log
        """
        req_body = message_to_json(
            SetTag(run_uuid=run_id, run_id=run_id, key=tag.key, value=tag.value)
        )
        self._call_endpoint(SetTag, req_body)

    def delete_tag(self, run_id, key):
        """
        Delete a tag from a run. This is irreversible.

        Args:
            run_id: String ID of the run.
            key: Name of the tag.
        """
        req_body = message_to_json(DeleteTag(run_id=run_id, key=key))
        self._call_endpoint(DeleteTag, req_body)

    def get_metric_history(self, run_id, metric_key, max_results=None, page_token=None):
        """
        Return all logged values for a given metric.

        Args:
            run_id: Unique identifier for run.
            metric_key: Metric name within the run.
            max_results: Maximum number of metric history events (steps) to return per paged
                query. Only supported in 'databricks' backend.
            page_token: A Token specifying the next paginated set of results of metric history.

        Returns:
            A PagedList of :py:class:`mlflow.entities.Metric` entities if a paginated request
            is made by setting ``max_results`` to a value other than ``None``, a List of
            :py:class:`mlflow.entities.Metric` entities if ``max_results`` is None, else, if no
            metrics of the ``metric_key`` have been logged to the ``run_id``, an empty list.
        """
        req_body = message_to_json(
            GetMetricHistory(
                run_uuid=run_id,
                run_id=run_id,
                metric_key=metric_key,
                max_results=max_results,
                page_token=page_token,
            )
        )
        response_proto = self._call_endpoint(GetMetricHistory, req_body)

        metric_history = [Metric.from_proto(metric) for metric in response_proto.metrics]
        return PagedList(metric_history, response_proto.next_page_token or None)

    def _search_runs(
        self, experiment_ids, filter_string, run_view_type, max_results, order_by, page_token
    ):
        experiment_ids = [str(experiment_id) for experiment_id in experiment_ids]
        sr = SearchRuns(
            experiment_ids=experiment_ids,
            filter=filter_string,
            run_view_type=ViewType.to_proto(run_view_type),
            max_results=max_results,
            order_by=order_by,
            page_token=page_token,
        )
        req_body = message_to_json(sr)
        response_proto = self._call_endpoint(SearchRuns, req_body)
        runs = [Run.from_proto(proto_run) for proto_run in response_proto.runs]
        # If next_page_token is not set, we will see it as "". We need to convert this to None.
        next_page_token = None
        if response_proto.next_page_token:
            next_page_token = response_proto.next_page_token
        return runs, next_page_token

    def delete_run(self, run_id):
        req_body = message_to_json(DeleteRun(run_id=run_id))
        self._call_endpoint(DeleteRun, req_body)

    def restore_run(self, run_id):
        req_body = message_to_json(RestoreRun(run_id=run_id))
        self._call_endpoint(RestoreRun, req_body)

    def get_experiment_by_name(self, experiment_name):
        try:
            req_body = message_to_json(GetExperimentByName(experiment_name=experiment_name))
            response_proto = self._call_endpoint(GetExperimentByName, req_body)
            return Experiment.from_proto(response_proto.experiment)
        except MlflowException as e:
            if e.error_code == databricks_pb2.ErrorCode.Name(
                databricks_pb2.RESOURCE_DOES_NOT_EXIST
            ):
                return None
            else:
                raise

    def log_batch(self, run_id, metrics, params, tags):
        metric_protos = [metric.to_proto() for metric in metrics]
        param_protos = [param.to_proto() for param in params]
        tag_protos = [tag.to_proto() for tag in tags]
        req_body = message_to_json(
            LogBatch(metrics=metric_protos, params=param_protos, tags=tag_protos, run_id=run_id)
        )
        self._call_endpoint(LogBatch, req_body)

    def record_logged_model(self, run_id, mlflow_model):
        req_body = message_to_json(
            LogModel(run_id=run_id, model_json=json.dumps(mlflow_model.get_tags_dict()))
        )
        self._call_endpoint(LogModel, req_body)

    def create_logged_model(
        self,
        experiment_id: str,
        name: str | None = None,
        source_run_id: str | None = None,
        tags: list[LoggedModelTag] | None = None,
        params: list[LoggedModelParameter] | None = None,
        model_type: str | None = None,
    ) -> LoggedModel:
        """
        Create a new logged model.

        Args:
            experiment_id: ID of the experiment to which the model belongs.
            name: Name of the model. If not specified, a random name will be generated.
            source_run_id: ID of the run that produced the model.
            tags: Tags to set on the model.
            params: Parameters to set on the model.
            model_type: Type of the model.

        Returns:
            The created model.
        """
        # Include the first 100 params in the initial request
        initial_params = []
        remaining_params = []
        if params:
            initial_batch_size = _MLFLOW_CREATE_LOGGED_MODEL_PARAMS_BATCH_SIZE.get()
            initial_params = params[:initial_batch_size]
            remaining_params = params[initial_batch_size:]

        req_body = message_to_json(
            CreateLoggedModel(
                experiment_id=experiment_id,
                name=name,
                model_type=model_type,
                source_run_id=source_run_id,
                params=[p.to_proto() for p in initial_params],
                tags=[t.to_proto() for t in tags or []],
            )
        )

        response_proto = self._call_endpoint(CreateLoggedModel, req_body)
        model = LoggedModel.from_proto(response_proto.model)

        # Log remaining params if there are any
        if remaining_params:
            self.log_logged_model_params(model_id=model.model_id, params=remaining_params)
            model = self.get_logged_model(model_id=model.model_id)

        return model

    def log_logged_model_params(self, model_id: str, params: list[LoggedModelParameter]) -> None:
        """
        Log parameters for a logged model in batches of 100.

        Args:
            model_id: ID of the model to log parameters for.
            params: List of parameters to log.

        Returns:
            None
        """
        # Process params in batches to avoid exceeding per-request backend limits
        batch_size = _MLFLOW_LOG_LOGGED_MODEL_PARAMS_BATCH_SIZE.get()
        endpoint = get_logged_model_endpoint(model_id)
        for i in range(0, len(params), batch_size):
            batch = params[i : i + batch_size]
            req_body = message_to_json(
                LogLoggedModelParamsRequest(
                    model_id=model_id,
                    params=[p.to_proto() for p in batch],
                )
            )
            self._call_endpoint(
                LogLoggedModelParamsRequest, json_body=req_body, endpoint=f"{endpoint}/params"
            )

    def get_logged_model(self, model_id: str, allow_deleted: bool = False) -> LoggedModel:
        """
        Fetch the logged model with the specified ID.

        Args:
            model_id: ID of the model to fetch.
            allow_deleted: If ``True``, allow fetching logged models in the deleted lifecycle
                stage. Defaults to ``False``.

        Returns:
            The fetched model.
        """
        endpoint = get_logged_model_endpoint(model_id)
        if allow_deleted:
            endpoint = f"{endpoint}?allow_deleted=true"
        response_proto = self._call_endpoint(GetLoggedModel, endpoint=endpoint)
        return LoggedModel.from_proto(response_proto.model)

    def delete_logged_model(self, model_id) -> None:
        request = DeleteLoggedModel(model_id=model_id)
        endpoint = get_logged_model_endpoint(model_id)
        self._call_endpoint(
            DeleteLoggedModel, endpoint=endpoint, json_body=message_to_json(request)
        )

    def search_logged_models(
        self,
        experiment_ids: list[str],
        filter_string: str | None = None,
        datasets: list[dict[str, Any]] | None = None,
        max_results: int | None = None,
        order_by: list[dict[str, Any]] | None = None,
        page_token: str | None = None,
    ) -> PagedList[LoggedModel]:
        """
        Search for logged models that match the specified search criteria.

        Args:
            experiment_ids: List of experiment ids to scope the search.
            filter_string: A search filter string.
            datasets: List of dictionaries to specify datasets on which to apply metrics filters.
                The following fields are supported:

                dataset_name (str): Required. Name of the dataset.
                dataset_digest (str): Optional. Digest of the dataset.
            max_results: Maximum number of logged models desired.
            order_by: List of dictionaries to specify the ordering of the search results.
                The following fields are supported:

                field_name (str): Required. Name of the field to order by, e.g. "metrics.accuracy".
                ascending: (bool): Optional. Whether the order is ascending or not.
                dataset_name: (str): Optional. If ``field_name`` refers to a metric, this field
                    specifies the name of the dataset associated with the metric. Only metrics
                    associated with the specified dataset name will be considered for ordering.
                    This field may only be set if ``field_name`` refers to a metric.
                dataset_digest (str): Optional. If ``field_name`` refers to a metric, this field
                    specifies the digest of the dataset associated with the metric. Only metrics
                    associated with the specified dataset name and digest will be considered for
                    ordering. This field may only be set if ``dataset_name`` is also set.
            page_token: Token specifying the next page of results.

        Returns:
            A :py:class:`PagedList <mlflow.store.entities.PagedList>` of
            :py:class:`LoggedModel <mlflow.entities.LoggedModel>` objects.
        """
        req_body = message_to_json(
            SearchLoggedModels(
                experiment_ids=experiment_ids,
                filter=filter_string,
                datasets=[
                    SearchLoggedModels.Dataset(
                        dataset_name=d["dataset_name"],
                        dataset_digest=d.get("dataset_digest"),
                    )
                    for d in datasets or []
                ],
                max_results=max_results,
                order_by=[
                    SearchLoggedModels.OrderBy(
                        field_name=d["field_name"],
                        ascending=d.get("ascending", True),
                        dataset_name=d.get("dataset_name"),
                        dataset_digest=d.get("dataset_digest"),
                    )
                    for d in order_by or []
                ],
                page_token=page_token,
            )
        )
        if experiment_ids == []:
            # Protobuf omits empty repeated fields, but this required scope must stay explicit.
            req_body = json.dumps({**json.loads(req_body), "experiment_ids": []})
        response_proto = self._call_endpoint(SearchLoggedModels, req_body)
        models = [LoggedModel.from_proto(x) for x in response_proto.models]
        return PagedList(models, response_proto.next_page_token or None)

    def finalize_logged_model(self, model_id: str, status: LoggedModelStatus) -> LoggedModel:
        """
        Finalize a model by updating its status.

        Args:
            model_id: ID of the model to finalize.
            status: Final status to set on the model.

        Returns:
            The updated model.
        """
        endpoint = get_logged_model_endpoint(model_id)
        json_body = message_to_json(
            FinalizeLoggedModel(model_id=model_id, status=status.to_proto())
        )
        response_proto = self._call_endpoint(
            FinalizeLoggedModel, json_body=json_body, endpoint=endpoint
        )
        return LoggedModel.from_proto(response_proto.model)

    def set_logged_model_tags(self, model_id: str, tags: list[LoggedModelTag]) -> None:
        """
        Set tags on the specified logged model.

        Args:
            model_id: ID of the model.
            tags: Tags to set on the model.

        Returns:
            None
        """
        endpoint = get_logged_model_endpoint(model_id)
        json_body = message_to_json(SetLoggedModelTags(tags=[tag.to_proto() for tag in tags]))
        self._call_endpoint(SetLoggedModelTags, json_body=json_body, endpoint=f"{endpoint}/tags")

    def delete_logged_model_tag(self, model_id: str, key: str) -> None:
        """
        Delete a tag from the specified logged model.

        Args:
            model_id: ID of the model.
            key: Key of the tag to delete.

        Returns:
            The model with the specified tag removed.
        """
        endpoint = get_logged_model_endpoint(model_id)
        self._call_endpoint(DeleteLoggedModelTag, endpoint=f"{endpoint}/tags/{key}")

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
            models: List of :py:class:`mlflow.entities.LoggedModelInput` instances to log.

        Returns:
            None.
        """
        datasets_protos = [dataset.to_proto() for dataset in datasets or []]
        models_protos = [model.to_proto() for model in models or []]
        req_body = message_to_json(
            LogInputs(
                run_id=run_id,
                datasets=datasets_protos,
                models=models_protos,
            )
        )
        self._call_endpoint(LogInputs, req_body)

    def log_outputs(self, run_id: str, models: list[LoggedModelOutput]):
        """
        Log outputs, such as models, to the specified run.

        Args:
            run_id: String id for the run
            models: List of :py:class:`mlflow.entities.LoggedModelOutput` instances to log
                as outputs of the run.

        Returns:
            None.
        """
        req_body = message_to_json(LogOutputs(run_id=run_id, models=[m.to_proto() for m in models]))
        self._call_endpoint(LogOutputs, req_body)

    ############################################################################################
    # Scorer Management APIs
    ############################################################################################

    def register_scorer(
        self, experiment_id: str, name: str, serialized_scorer: str
    ) -> ScorerVersion:
        """
        Register a scorer for an experiment.

        Args:
            experiment_id: String ID of the experiment.
            name: String name of the scorer.
            serialized_scorer: String containing the serialized scorer data.

        Returns:
            ScorerVersion: The newly registered scorer version object.
        """
        req_body = message_to_json(
            RegisterScorer(
                experiment_id=experiment_id,
                name=name,
                serialized_scorer=serialized_scorer,
            )
        )
        # Scorer APIs are v3.0 endpoints
        response_proto = self._call_endpoint(
            RegisterScorer,
            req_body,
            endpoint="/api/3.0/mlflow/scorers/register",
        )

        return ScorerVersion(
            experiment_id=response_proto.experiment_id,
            scorer_name=response_proto.name,
            scorer_version=response_proto.version,
            serialized_scorer=response_proto.serialized_scorer,
            creation_time=response_proto.creation_time,
            scorer_id=response_proto.scorer_id,
        )

    def _read_scorer_response(self, route, request) -> dict[str, Any]:
        # Preserve REST-only tags before converting to the generated scorer proto.
        response = self._call_endpoint(
            type(request),
            message_to_json(request),
            endpoint=f"/api/3.0/mlflow/scorers/{route}",
            response_proto=Value(),
        )
        return message_to_dict(response)

    def list_scorers(
        self, experiment_id: str, *, scorer_scope: ScorerListScope | None = None
    ) -> list[ScorerVersion]:
        """
        List all scorers for an experiment (latest version for each scorer name).

        Args:
            experiment_id: String ID of the experiment.
            scorer_scope: Private authorization scope; unsupported concrete values reject.

        Returns:
            List of Scorer entities.
        """
        reject_unsupported_scorer_scope(scorer_scope)
        response = self._read_scorer_response("list", ListScorers(experiment_id=experiment_id))
        return [ScorerVersion._from_json(scorer) for scorer in response.get("scorers", [])]

    def list_scorer_versions(self, experiment_id: str, name: str) -> list[ScorerVersion]:
        """
        List all versions of a specific scorer for an experiment.

        Args:
            experiment_id: String ID of the experiment.
            name: String name of the scorer.

        Returns:
            List of Scorer entities for all versions.
        """
        response = self._read_scorer_response(
            "versions", ListScorerVersions(experiment_id=experiment_id, name=name)
        )
        return [ScorerVersion._from_json(scorer) for scorer in response.get("scorers", [])]

    def get_scorer(
        self, experiment_id: str, name: str, version: int | None = None
    ) -> ScorerVersion:
        """
        Get a specific scorer for an experiment.

        Args:
            experiment_id: String ID of the experiment.
            name: String name of the scorer.
            version: Integer version of the scorer. If None, returns the scorer
               with maximum version.

        Returns:
            A ScorerVersion entity object.
        """
        response = self._read_scorer_response(
            "get", GetScorer(experiment_id=experiment_id, name=name, version=version)
        )
        return ScorerVersion._from_json(response.get("scorer", {}))

    def update_scorer_tags(
        self, experiment_id: str, name: str, tags: dict[str, str], delete_keys: list[str]
    ) -> None:
        self._validate_workspace_support_if_specified()
        call_endpoint(
            self.get_host_creds(),
            "/api/3.0/mlflow/scorers/update-tags",
            "POST",
            json.dumps({
                "experiment_id": experiment_id,
                "name": name,
                "tags": tags,
                "delete_keys": delete_keys,
            }),
            Empty(),
        )

    def delete_scorer(self, experiment_id: str, name: str, version: int | None = None) -> None:
        """
        Delete a scorer for an experiment.

        Args:
            experiment_id: String ID of the experiment.
            name: String name of the scorer.
            version: Integer version of the scorer to delete. If None, deletes all versions.

        Returns:
            None.
        """
        req_body = message_to_json(
            DeleteScorer(experiment_id=experiment_id, name=name, version=version)
        )
        # Scorer APIs are v3.0 endpoints
        self._call_endpoint(
            DeleteScorer,
            req_body,
            endpoint="/api/3.0/mlflow/scorers/delete",
        )

    def upsert_online_scoring_config(
        self,
        experiment_id: str,
        scorer_name: str,
        sample_rate: float,
        filter_string: str | None = None,
    ) -> "OnlineScoringConfig":
        """
        Create or update the online scoring configuration for a registered scorer.

        Args:
            experiment_id: The ID of the Experiment containing the scorer.
            scorer_name: The scorer name.
            sample_rate: The sampling rate (0.0 to 1.0).
            filter_string: Optional filter expression for trace selection.

        Returns:
            The created or updated OnlineScoringConfig object.
        """
        endpoint = "/api/3.0/mlflow/scorers/online-config"
        request_body = {
            "experiment_id": experiment_id,
            "name": scorer_name,
            "sample_rate": sample_rate,
        }
        if filter_string is not None:
            request_body["filter_string"] = filter_string

        response = http_request(
            host_creds=self.get_host_creds(),
            endpoint=endpoint,
            method="PUT",
            json=request_body,
        )

        verify_rest_response(response, endpoint)
        return self._parse_online_scoring_config_from_response(response, endpoint)

    def get_online_scoring_configs(self, scorer_ids: list[str]) -> list["OnlineScoringConfig"]:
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
        # Import locally to avoid circular import of RestStore
        from mlflow.genai.scorers.online.entities import OnlineScoringConfig

        if not scorer_ids:
            return []

        endpoint = "/api/3.0/mlflow/scorers/online-configs"
        response = http_request(
            host_creds=self.get_host_creds(),
            endpoint=endpoint,
            method="GET",
            params=[("scorer_ids", sid) for sid in scorer_ids],
        )

        verify_rest_response(response, endpoint)
        try:
            configs_list = response.json()["configs"]
            return [
                OnlineScoringConfig(
                    online_scoring_config_id=config["online_scoring_config_id"],
                    scorer_id=config["scorer_id"],
                    sample_rate=config["sample_rate"],
                    filter_string=config.get("filter_string"),
                    experiment_id=config["experiment_id"],
                )
                for config in configs_list
            ]
        except (KeyError, TypeError, ValueError) as e:
            raise MlflowException(
                f"Unexpected malformed response from {endpoint}: {e}",
                error_code=INTERNAL_ERROR,
            ) from e

    def _parse_online_scoring_config_from_response(self, response, endpoint: str):
        """
        Parse an OnlineScoringConfig from an HTTP response.

        Args:
            response: The HTTP response object.
            endpoint: The API endpoint for error reporting.

        Returns:
            An OnlineScoringConfig instance.

        Raises:
            MlflowException: If the response is malformed.
        """
        # Import locally to avoid circular import of RestStore
        from mlflow.genai.scorers.online.entities import OnlineScoringConfig

        try:
            config_dict = response.json()["config"]
            return OnlineScoringConfig(
                online_scoring_config_id=config_dict["online_scoring_config_id"],
                scorer_id=config_dict["scorer_id"],
                sample_rate=config_dict["sample_rate"],
                filter_string=config_dict.get("filter_string"),
                experiment_id=config_dict["experiment_id"],
            )
        except (KeyError, TypeError, ValueError) as e:
            raise MlflowException(
                f"Unexpected malformed response from {endpoint}: {e}",
                error_code=INTERNAL_ERROR,
            ) from e

    ############################################################################################
    # Deprecated MLflow Tracing APIs. Kept for backward compatibility but do not use.
    ############################################################################################
    def deprecated_start_trace_v2(
        self,
        experiment_id: str,
        timestamp_ms: int,
        request_metadata: dict[str, str],
        tags: dict[str, str],
    ) -> TraceInfoV2:
        """
        DEPRECATED. DO NOT USE.

        Start an initial TraceInfo object in the backend store.

        Args:
            experiment_id: String id of the experiment for this run.
            timestamp_ms: Start time of the trace, in milliseconds since the UNIX epoch.
            request_metadata: Metadata of the trace.
            tags: Tags of the trace.

        Returns:
            The created TraceInfo object.
        """
        request_metadata_proto = []
        for key, value in request_metadata.items():
            attr = TraceRequestMetadata()
            attr.key = key
            attr.value = str(value)
            request_metadata_proto.append(attr)

        tags_proto = []
        for key, value in tags.items():
            tag = TraceTag()
            tag.key = key
            tag.value = str(value)
            tags_proto.append(tag)

        req_body = message_to_json(
            StartTrace(
                experiment_id=str(experiment_id),
                timestamp_ms=timestamp_ms,
                request_metadata=request_metadata_proto,
                tags=tags_proto,
            )
        )
        response_proto = self._call_endpoint(StartTrace, req_body)
        return TraceInfoV2.from_proto(response_proto.trace_info)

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

        Update the TraceInfo object in the backend store with the completed trace info.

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
        request_metadata_proto = []
        for key, value in request_metadata.items():
            attr = TraceRequestMetadata()
            attr.key = key
            attr.value = str(value)
            request_metadata_proto.append(attr)

        tags_proto = []
        for key, value in tags.items():
            tag = TraceTag()
            tag.key = key
            tag.value = str(value)
            tags_proto.append(tag)

        req_body = message_to_json(
            EndTrace(
                request_id=request_id,
                timestamp_ms=timestamp_ms,
                status=status.to_proto(),
                request_metadata=request_metadata_proto,
                tags=tags_proto,
            )
        )
        # EndTrace endpoint is a dynamic path built with the request_id
        # Always use v2 endpoint (not v3) for this endpoint to maintain compatibility
        endpoint = f"{_REST_API_PATH_PREFIX}/mlflow/traces/{request_id}"
        response_proto = self._call_endpoint(EndTrace, req_body, endpoint=endpoint)
        return TraceInfoV2.from_proto(response_proto.trace_info)

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def create_dataset(
        self,
        name: str,
        tags: dict[str, str] | None = None,
        experiment_ids: list[str] | None = None,
    ) -> "EvaluationDataset":
        """
        Create an evaluation dataset.

        Args:
            name: The name of the evaluation dataset.
            tags: Optional tags to associate with the dataset.
            experiment_ids: List of experiment IDs to associate with the dataset.

        Returns:
            The created EvaluationDataset.
        """
        from mlflow.entities import EvaluationDataset

        req = CreateDataset(
            name=name,
            experiment_ids=experiment_ids or [],
        )

        if tags:
            req.tags = json.dumps(tags)

        req_body = message_to_json(req)
        # Dataset APIs are v3.0 endpoints
        response_proto = self._call_endpoint(
            CreateDataset, req_body, endpoint="/api/3.0/mlflow/datasets/create"
        )
        return EvaluationDataset.from_proto(response_proto.dataset)

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def get_dataset(self, dataset_id: str) -> "EvaluationDataset":
        """
        Get an evaluation dataset by ID.

        Args:
            dataset_id: The ID of the dataset to retrieve.

        Returns:
            The EvaluationDataset object.
        """
        from mlflow.entities import EvaluationDataset

        # GetDataset uses path parameter, not request body
        response_proto = self._call_endpoint(
            GetDataset, None, endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}"
        )
        return EvaluationDataset.from_proto(response_proto.dataset)

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def delete_dataset(self, dataset_id: str) -> None:
        """
        Delete an evaluation dataset.

        Args:
            dataset_id: The ID of the dataset to delete.
        """
        # DeleteDataset uses path parameter, not request body
        self._call_endpoint(DeleteDataset, None, endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}")

    def search_datasets(
        self,
        experiment_ids: list[str] | None = None,
        filter_string: str | None = None,
        max_results: int = 1000,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> PagedList["EvaluationDataset"]:
        """
        Search for evaluation datasets.

        Args:
            experiment_ids: List of experiment IDs to filter by.
            filter_string: Filter string for dataset names.
            max_results: Maximum number of results to return.
            order_by: Ordering criteria.
            page_token: Token for retrieving the next page of results.

        Returns:
            A PagedList of evaluation datasets.
        """
        from mlflow.entities import EvaluationDataset

        req = SearchEvaluationDatasets(
            experiment_ids=experiment_ids or [],
            filter_string=filter_string,
            max_results=max_results,
            order_by=order_by or [],
            page_token=page_token,
        )
        req_body = message_to_json(req)
        response_proto = self._call_endpoint(
            SearchEvaluationDatasets, req_body, endpoint="/api/3.0/mlflow/datasets/search"
        )
        datasets = [EvaluationDataset.from_proto(ds) for ds in response_proto.datasets]
        return PagedList(datasets, response_proto.next_page_token)

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def upsert_dataset_records(
        self, dataset_id: str, records: list[dict[str, Any]]
    ) -> dict[str, int]:
        """
        Upsert evaluation dataset records.

        Args:
            dataset_id: The ID of the dataset.
            records: List of record dictionaries to upsert.

        Returns:
            Dictionary with 'inserted' and 'updated' counts, summed across all requests.

        .. note::
            Records are sent in chunks of up to 1,000 per request, and each chunk is committed
            independently. If a request fails, records from earlier chunks remain committed.
        """
        # Send at least one request so an empty upsert still reaches the server.
        chunks = [
            records[i : i + _UPSERT_DATASET_RECORDS_CHUNK_SIZE]
            for i in range(0, len(records), _UPSERT_DATASET_RECORDS_CHUNK_SIZE)
        ] or [records]
        # Serialize every chunk up front so that unserializable records fail before any request
        # is sent, rather than after earlier chunks have been committed.
        req_bodies = [message_to_json(UpsertDatasetRecords(records=json.dumps(c))) for c in chunks]
        inserted = updated = committed = 0
        for chunk, req_body in zip(chunks, req_bodies):
            try:
                response_proto = self._call_endpoint(
                    UpsertDatasetRecords,
                    req_body,
                    endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/records",
                )
            except MlflowException as e:
                if committed:
                    # Add progress to the original exception so its type and the server-provided
                    # error code, SQLSTATE, and error class are preserved.
                    e.message = (
                        f"Failed to upsert records into dataset {dataset_id} after {committed} "
                        f"of {len(records)} records were committed. Retrying the upsert is safe "
                        f"because records are deduplicated by their inputs. Error: {e.message}"
                    )
                    e.args = (e.message, *e.args[1:])
                raise
            committed += len(chunk)
            inserted += response_proto.inserted_count
            updated += response_proto.updated_count
        return {"inserted": inserted, "updated": updated}

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def delete_dataset_records(self, dataset_id: str, dataset_record_ids: list[str]) -> int:
        """
        Delete records from an evaluation dataset.

        Args:
            dataset_id: The ID of the dataset.
            dataset_record_ids: List of record IDs to delete.

        Returns:
            The number of records deleted.
        """
        req = DeleteDatasetRecords(
            dataset_record_ids=dataset_record_ids,
        )
        req_body = message_to_json(req)
        response_proto = self._call_endpoint(
            DeleteDatasetRecords,
            req_body,
            endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/records",
        )
        return response_proto.deleted_count

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def set_dataset_tags(self, dataset_id: str, tags: dict[str, Any]) -> None:
        """
        Set tags for an evaluation dataset.

        This implements an upsert operation - existing tags are merged with new tags.

        Args:
            dataset_id: The ID of the dataset to update.
            tags: Dictionary of tags to update. Setting a value to None removes the tag.
        """
        req = SetDatasetTags(
            tags=json.dumps(tags),
        )
        req_body = message_to_json(req)
        self._call_endpoint(
            SetDatasetTags, req_body, endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/tags"
        )

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def delete_dataset_tag(self, dataset_id: str, key: str) -> None:
        """
        Delete a tag from an evaluation dataset.

        Args:
            dataset_id: The ID of the dataset.
            key: The tag key to delete.
        """
        endpoint = f"/api/3.0/mlflow/datasets/{dataset_id}/tags"
        if key and "/" not in key and key not in (".", ".."):
            self._call_endpoint(
                DeleteDatasetTag, None, endpoint=f"{endpoint}/{quote(key, safe='')}"
            )
            return

        req_body = message_to_json(DeleteDatasetTag(key=key))
        self._call_endpoint(DeleteDatasetTag, req_body, endpoint=endpoint)

    @databricks_api_disabled(_DATABRICKS_DATASET_API_NAME, _DATABRICKS_DATASET_ALTERNATIVE)
    def get_dataset_experiment_ids(self, dataset_id: str) -> list[str]:
        """
        Get experiment IDs associated with an evaluation dataset.

        Args:
            dataset_id: The ID of the dataset.

        Returns:
            List of experiment IDs associated with the dataset.
        """
        response_proto = self._call_endpoint(
            GetDatasetExperimentIds,
            None,
            endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/experiment-ids",
        )
        return list(response_proto.experiment_ids)

    def _load_dataset_records(
        self, dataset_id: str, max_results: int | None = None, page_token: str | None = None
    ) -> tuple["list[DatasetRecord]", str | None]:
        """
        Load dataset records with pagination support.

        Args:
            dataset_id: The ID of the dataset.
            max_results: Maximum number of records to return. If None, returns all records.
            page_token: Token for pagination. If None, starts from the beginning.

        Returns:
            Tuple of (list of DatasetRecord objects, next_page_token).
            next_page_token is None if there are no more records.
        """
        from mlflow.entities.dataset_record import DatasetRecord

        if max_results is None:
            # No pagination requested - fetch all records
            all_records = []
            current_page_token = page_token

            while True:
                req = GetDatasetRecords(max_results=1000)
                if current_page_token:
                    req.page_token = current_page_token

                req_body = message_to_json(req)
                response_proto = self._call_endpoint(
                    GetDatasetRecords,
                    req_body,
                    endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/records",
                )

                if response_proto.records:
                    records_dicts = json.loads(response_proto.records)
                    all_records.extend(
                        DatasetRecord.from_dict(record_dict) for record_dict in records_dicts
                    )

                if response_proto.next_page_token:
                    current_page_token = response_proto.next_page_token
                else:
                    break

            return all_records, None
        else:
            # Paginated request - fetch only requested page
            req = GetDatasetRecords(max_results=max_results)
            if page_token:
                req.page_token = page_token

            req_body = message_to_json(req)
            response_proto = self._call_endpoint(
                GetDatasetRecords,
                req_body,
                endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/records",
            )

            records = []
            if response_proto.records:
                records_dicts = json.loads(response_proto.records)
                records.extend(
                    DatasetRecord.from_dict(record_dict) for record_dict in records_dicts
                )

            next_page_token = response_proto.next_page_token or None
            return records, next_page_token

    def link_traces_to_run(self, trace_ids: list[str], run_id: str) -> None:
        """
        Link multiple traces to a run by creating entity associations.

        Args:
            trace_ids: List of trace IDs to link to the run. Maximum 100 traces allowed.
            run_id: ID of the run to link traces to.

        Raises:
            MlflowException: If more than 100 traces are provided.
        """
        req_body = message_to_json(
            LinkTracesToRun(
                trace_ids=trace_ids,
                run_id=run_id,
            )
        )
        self._call_endpoint(LinkTracesToRun, req_body)

    def link_prompts_to_trace(self, trace_id: str, prompt_versions: list[PromptVersion]) -> None:
        """
        Link multiple prompt versions to a trace by creating entity associations.

        Args:
            trace_id: ID of the trace to link prompt versions to.
            prompt_versions: List of PromptVersion objects to link.
        """
        # Convert PromptVersion objects to PromptVersionRef proto messages
        prompt_refs = [
            LinkPromptsToTrace.PromptVersionRef(name=pv.name, version=str(pv.version))
            for pv in prompt_versions
        ]

        req_body = message_to_json(
            LinkPromptsToTrace(
                trace_id=trace_id,
                prompt_versions=prompt_refs,
            )
        )
        self._call_endpoint(LinkPromptsToTrace, req_body)

    def add_dataset_to_experiments(
        self, dataset_id: str, experiment_ids: list[str]
    ) -> "EvaluationDataset":
        """
        Add a dataset to additional experiments via REST API.
        """
        # NB: Local import to avoid circular dependency:
        # rest_store -> EvaluationDataset -> mlflow.data -> artifact_repository_registry
        # -> dbfs_artifact_repo -> rest_store
        from mlflow.entities.evaluation_dataset import EvaluationDataset

        req_body = message_to_json(
            AddDatasetToExperiments(
                dataset_id=dataset_id,
                experiment_ids=experiment_ids,
            )
        )
        response = self._call_endpoint(
            AddDatasetToExperiments,
            req_body,
            endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/add-experiments",
        )
        return EvaluationDataset.from_proto(response.dataset)

    def remove_dataset_from_experiments(
        self, dataset_id: str, experiment_ids: list[str]
    ) -> "EvaluationDataset":
        """
        Remove a dataset from experiments via REST API.
        """
        # NB: Local import to avoid circular dependency:
        # rest_store -> EvaluationDataset -> mlflow.data -> artifact_repository_registry
        # -> dbfs_artifact_repo -> rest_store
        from mlflow.entities.evaluation_dataset import EvaluationDataset

        req_body = message_to_json(
            RemoveDatasetFromExperiments(
                dataset_id=dataset_id,
                experiment_ids=experiment_ids,
            )
        )
        response = self._call_endpoint(
            RemoveDatasetFromExperiments,
            req_body,
            endpoint=f"/api/3.0/mlflow/datasets/{dataset_id}/remove-experiments",
        )
        return EvaluationDataset.from_proto(response.dataset)

    def log_spans(self, location: str, spans: list[Span], tracking_uri=None) -> list[Span]:
        """
        Log multiple span entities to the tracking store via the OTel API.

        Args:
            location: Experiment ID of an MLflow experiment.
            spans: List of Span entities to log.
            tracking_uri: The tracking URI to use. Default to None.

        Returns:
            List of logged Span entities.
        """
        if not spans:
            return []

        self._validate_workspace_support_if_specified()

        server_version = self._get_server_version(self.get_host_creds())
        if server_version is None:
            raise NotImplementedError(
                "log_spans is not supported: could not identify MLflow server version"
            )
        elif server_version < Version("3.4"):
            raise NotImplementedError(
                f"log_spans is not supported: MLflow server version {server_version} is"
                f" less than 3.4"
            )

        request = ExportTraceServiceRequest()
        resource_spans = request.resource_spans.add()
        resource = getattr(spans[0]._span, "resource", None)
        resource_spans.resource.CopyFrom(resource_to_otel_proto(resource))
        scope_spans = resource_spans.scope_spans.add()
        # The server-side strip arrived in 3.7. A 3.6 server JSON-encodes every wire attribute
        # again without stripping, so it needs the plain typed encoding. 3.4 and 3.5 servers
        # store attributes as-is and accept either encoding.
        serialize_strings = server_version >= Version("3.7")
        scope_spans.spans.extend(
            span.to_otel_proto(serialize_strings=serialize_strings) for span in spans
        )

        response = http_request(
            host_creds=self.get_host_creds(),
            endpoint=OTLP_TRACES_PATH,
            method="POST",
            data=request.SerializeToString(),
            extra_headers={
                "Content-Type": "application/x-protobuf",
                MLFLOW_EXPERIMENT_ID_HEADER: location,
            },
        )

        verify_rest_response(response, OTLP_TRACES_PATH)
        return spans
