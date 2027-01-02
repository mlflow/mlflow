"""
Usage
-----

.. code-block:: bash

    export MLFLOW_AUTH_ADMIN_PASSWORD="<strong-password>"  # required on first start
    mlflow server --app-name basic-auth
"""

from __future__ import annotations

import asyncio
import base64
import functools
import hmac
import importlib
import inspect
import itertools
import json
import logging
import os
import pathlib
import re
import secrets
import threading
import urllib.parse
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from http import HTTPStatus
from typing import Any, Awaitable, Callable, Literal

import sqlalchemy
from cachetools import TTLCache
from fastapi import FastAPI
from fastapi import HTTPException as FastAPIHTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.responses import Response as FilteredResponse
from flask import (
    Flask,
    Request,
    Response,
    flash,
    g,
    has_request_context,
    jsonify,
    make_response,
    render_template_string,
    request,
)
from starlette.requests import Request as StarletteRequest
from starlette.responses import Response as StarletteResponse
from starlette.routing import BaseRoute, Match, Mount
from werkzeug.datastructures import Authorization

from mlflow import MlflowException
from mlflow.entities.evaluation_dataset import EvaluationDataset
from mlflow.entities.experiment import Experiment
from mlflow.entities.lifecycle_stage import LifecycleStage
from mlflow.entities.mcp_server import MCPStatus
from mlflow.entities.skill import Skill
from mlflow.environment_variables import (
    _MLFLOW_AUTH_ADMIN_BOOTSTRAPPED,
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    _MLFLOW_SGI_NAME,
    MLFLOW_AUTH_ADMIN_PASSWORD,
    MLFLOW_AUTH_ADMIN_USERNAME,
    MLFLOW_AUTH_CONFIG_PATH,
    MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY,
    MLFLOW_BASIC_AUTH_FAIL_CLOSED,
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_FLASK_SERVER_SECRET_KEY,
    MLFLOW_RBAC_SEED_DEFAULT_ROLES,
    MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH,
    MLFLOW_SERVER_ENABLE_MCP,
)
from mlflow.genai.discovery.schedule import (
    DetectionScheduleOwner,
    only_pauses_detection_schedule,
    read_detection_schedule_owner,
    scheduled_detection_endpoint_name,
    scheduled_detection_secret_id,
    write_detection_schedule_owner,
)
from mlflow.prompt.constants import IS_PROMPT_TAG_KEY
from mlflow.protos.databricks_pb2 import (
    BAD_REQUEST,
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    PERMISSION_DENIED,
    RESOURCE_ALREADY_EXISTS,
    RESOURCE_DOES_NOT_EXIST,
    ErrorCode,
)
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
from mlflow.protos.mlflow_artifacts_pb2 import (
    ListArtifacts as ListArtifactsMlflowArtifacts,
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
from mlflow.protos.review_queues_pb2 import (
    AddItemsToReviewQueue,
    CreateReviewQueue,
    DeleteReviewQueue,
    GetOrCreateUserQueue,
    GetReviewQueue,
    GetReviewQueueByName,
    ListReviewQueueItems,
    ListReviewQueues,
    RemoveItemsFromReviewQueue,
    SetReviewQueueItemStatus,
    UpdateReviewQueue,
)
from mlflow.protos.service_pb2 import (
    AddDatasetToExperiments,
    AddGuardrailToEndpoint,
    AttachModelToGatewayEndpoint,
    BatchGetTraceInfos,
    BatchGetTraces,
    CalculateTraceFilterCorrelation,
    CancelPromptOptimizationJob,
    CreateAssessment,
    CreateDataset,
    CreateExperiment,
    CreateGatewayBudgetPolicy,
    CreateGatewayEndpoint,
    CreateGatewayEndpointBinding,
    CreateGatewayGuardrail,
    CreateGatewayModelDefinition,
    CreateGatewaySecret,
    CreateLoggedModel,
    CreatePresignedDownloadUrl,
    CreatePresignedUploadUrl,
    CreatePromptOptimizationJob,
    CreateRun,
    CreateWorkspace,
    DeleteAssessment,
    DeleteDataset,
    DeleteDatasetRecords,
    DeleteDatasetTag,
    DeleteExperiment,
    DeleteExperimentTag,
    DeleteGatewayBudgetPolicy,
    DeleteGatewayEndpoint,
    DeleteGatewayEndpointBinding,
    DeleteGatewayEndpointTag,
    DeleteGatewayGuardrail,
    DeleteGatewayModelDefinition,
    DeleteGatewaySecret,
    DeleteLoggedModel,
    DeleteLoggedModelTag,
    DeletePromptOptimizationJob,
    DeleteRun,
    DeleteScorer,
    DeleteTag,
    DeleteTraces,
    DeleteTracesV3,
    DeleteTraceTag,
    DeleteTraceTagV3,
    DeleteWorkspace,
    DetachModelFromGatewayEndpoint,
    EndTrace,
    FinalizeLoggedModel,
    GatewayEndpointModelConfig,
    GetAssessmentRequest,
    GetDataset,
    GetDatasetExperimentIds,
    GetDatasetRecords,
    GetExperiment,
    GetExperimentByName,
    GetGatewayEndpoint,
    GetGatewayGuardrail,
    GetGatewayModelDefinition,
    GetGatewaySecretInfo,
    GetLoggedModel,
    GetMetricHistory,
    GetPromptOptimizationJob,
    GetRun,
    GetScorer,
    GetTrace,
    GetTraceInfo,
    GetTraceInfoV3,
    GetWorkspace,
    LinkPromptsToTrace,
    LinkTracesToRun,
    ListArtifacts,
    ListEndpointGuardrailConfigs,
    ListGatewayEndpointBindings,
    ListGatewayGuardrails,
    ListLoggedModelArtifacts,
    ListScorers,
    ListScorerVersions,
    ListWorkspaces,
    LogBatch,
    LogInputs,
    LogLoggedModelParamsRequest,
    LogMetric,
    LogModel,
    LogOutputs,
    LogParam,
    MetricViewType,
    QueryTraceMetrics,
    RegisterScorer,
    RemoveDatasetFromExperiments,
    RemoveGuardrailFromEndpoint,
    RestoreExperiment,
    RestoreRun,
    SearchEvaluationDatasets,
    SearchExperiments,
    SearchLoggedModels,
    SearchPromptOptimizationJobs,
    SearchRuns,
    SearchTraces,
    SearchTracesV3,
    SetDatasetTags,
    SetExperimentTag,
    SetGatewayEndpointTag,
    SetLoggedModelTags,
    SetTag,
    SetTraceTag,
    SetTraceTagV3,
    StartTrace,
    StartTraceV3,
    UpdateAssessment,
    UpdateEndpointGuardrailConfig,
    UpdateExperiment,
    UpdateGatewayBudgetPolicy,
    UpdateGatewayEndpoint,
    UpdateGatewayModelDefinition,
    UpdateGatewaySecret,
    UpdateRun,
    UpdateWorkspace,
    UpsertDatasetRecords,
)
from mlflow.protos.service_pb2 import (
    GetGatewayBudgetPolicy as GetGatewayBudgetPolicy,
)
from mlflow.protos.service_pb2 import (
    ListGatewayBudgetPolicies as ListGatewayBudgetPolicies,
)
from mlflow.protos.service_pb2 import (
    ListGatewayBudgetWindows as ListGatewayBudgetWindows,
)
from mlflow.protos.service_pb2 import (
    ListGatewayEndpoints as ListGatewayEndpoints,
)
from mlflow.protos.service_pb2 import (
    ListGatewayModelDefinitions as ListGatewayModelDefinitions,
)
from mlflow.protos.service_pb2 import (
    ListGatewaySecretInfos as ListGatewaySecretInfos,
)
from mlflow.protos.webhooks_pb2 import (
    CreateWebhook,
    DeleteWebhook,
    GetWebhook,
    ListWebhooks,
    TestWebhook,
    UpdateWebhook,
    WebhookService,
)
from mlflow.server import ARTIFACTS_DESTINATION_ENV_VAR, app
from mlflow.server import skill_registry_api as _skill_registry_api
from mlflow.server._request_keys import (
    MCP_SERVER_ALLOWED_ACTIONS,
    MCP_SERVER_DESCRIPTION_SOURCES,
    SCOPED_EXPERIMENT_FILTER,
    SCOPED_EXPERIMENT_IDS,
    SCOPED_MCP_ACCESS_ENDPOINT_FILTER,
    SCOPED_MCP_SERVER_FILTER,
    SCOPED_REGISTERED_MODEL_FILTER,
    SCOPED_SCORER_LIST,
    SCORER_LIST_SCOPE_REQUIRED,
)
from mlflow.server.asgi_utils import get_routed_asgi_path
from mlflow.server.auth.config import DEFAULT_AUTHORIZATION_FUNCTION, read_auth_config
from mlflow.server.auth.entities import GetUserPermissionResult, Role, User
from mlflow.server.auth.logo import MLFLOW_LOGO
from mlflow.server.auth.permissions import (
    DENY as DENY,
)
from mlflow.server.auth.permissions import (
    MANAGE,
    NO_PERMISSIONS,
    RESOURCE_TYPE_ASSESSMENT,
    RESOURCE_TYPE_EXPERIMENT,
    RESOURCE_TYPE_GATEWAY_ENDPOINT,
    RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION,
    RESOURCE_TYPE_GATEWAY_SECRET,
    RESOURCE_TYPE_LOGGED_MODEL,
    RESOURCE_TYPE_MCP_SERVER,
    RESOURCE_TYPE_MCP_SERVER_VERSION,
    RESOURCE_TYPE_PROMPT,
    RESOURCE_TYPE_PROMPT_VERSION,
    RESOURCE_TYPE_REGISTERED_MODEL,
    RESOURCE_TYPE_REGISTERED_MODEL_VERSION,
    RESOURCE_TYPE_REVIEW_QUEUE,
    RESOURCE_TYPE_RUN,
    RESOURCE_TYPE_SCORER,
    RESOURCE_TYPE_SCORER_VERSION,
    RESOURCE_TYPE_SKILL,
    RESOURCE_TYPE_TRACE,
    RESOURCE_TYPE_WORKSPACE,
    USE,
    GrantLoadKey,
    Permission,
    _format_skill_registry_resource_key,
    _parse_skill_registry_resource_key,
    _validate_resource_type,
    canonical_resource_id,
    get_permission,
)
from mlflow.server.auth.permissions import (
    matches as matches,
)
from mlflow.server.auth.permissions import (
    max_permission as max_permission,
)
from mlflow.server.auth.requirements import (
    ACTION_NOT_DENIED,
    Requirement,
    action_met,
    floor_positive_permission,
    fold_grants_for_key,
    governing_permission_and_action,
    is_workspace_admin_grant,
    requirement_met,
    requirement_satisfied,
    requirement_to_grant_load_keys,
    requirements_to_grant_load_keys,
)
from mlflow.server.auth.requirements import (
    requirement_to_grant_load_keys as requirement_to_grant_load_keys,
)
from mlflow.server.auth.routes import (
    ADD_ROLE_PERMISSION,
    AJAX_ADD_ROLE_PERMISSION,
    AJAX_ASSIGN_ROLE,
    AJAX_AUTO_ASSIGN_REVIEW_QUEUE_ITEMS,
    AJAX_CREATE_ROLE,
    AJAX_CREATE_USER,
    AJAX_DELETE_ROLE,
    AJAX_DELETE_USER,
    AJAX_GET_CURRENT_USER,
    AJAX_GET_ROLE,
    AJAX_GET_USER,
    AJAX_GET_USER_PERMISSION,
    AJAX_GRANT_USER_PERMISSION,
    AJAX_LIST_CURRENT_USER_PERMISSIONS,
    AJAX_LIST_ROLE_PERMISSIONS,
    AJAX_LIST_ROLE_USERS,
    AJAX_LIST_ROLES,
    AJAX_LIST_USER_PERMISSIONS,
    AJAX_LIST_USER_ROLES,
    AJAX_LIST_USERS,
    AJAX_ONLINE_SCORING_CONFIG,
    AJAX_ONLINE_SCORING_CONFIGS,
    AJAX_REMOVE_ROLE_PERMISSION,
    AJAX_REVOKE_USER_PERMISSION,
    AJAX_SET_REVIEW_QUEUE_ITEM_ASSIGNEES,
    AJAX_UNASSIGN_ROLE,
    AJAX_UPDATE_ROLE,
    AJAX_UPDATE_ROLE_PERMISSION,
    AJAX_UPDATE_SCORER_TAGS,
    AJAX_UPDATE_USER_ADMIN,
    AJAX_UPDATE_USER_PASSWORD,
    ASSIGN_ROLE,
    AUTO_ASSIGN_REVIEW_QUEUE_ITEMS,
    CREATE_PROMPTLAB_RUN,
    CREATE_ROLE,
    CREATE_USER,
    CREATE_USER_UI,
    DELETE_ROLE,
    DELETE_USER,
    DEMO_DELETE,
    DEMO_GENERATE,
    GATEWAY_PROVIDER_CONFIG,
    GATEWAY_PROXY,
    GATEWAY_SECRETS_CONFIG,
    GATEWAY_SUPPORTED_MODELS,
    GATEWAY_SUPPORTED_PROVIDERS,
    GET_ARTIFACT,
    GET_CURRENT_USER,
    GET_METRIC_HISTORY_BULK,
    GET_METRIC_HISTORY_BULK_INTERVAL,
    GET_METRIC_HISTORY_BULK_INTERVAL_REST,
    GET_MODEL_VERSION_ARTIFACT,
    GET_ROLE,
    GET_TRACE_ARTIFACT,
    GET_TRACE_ARTIFACT_V3,
    GET_USER,
    GET_USER_PERMISSION,
    GRANT_USER_PERMISSION,
    HOME,
    INVOKE_GENAI_EVALUATE,
    INVOKE_SCORER,
    JOB_CANCEL,
    JOB_GET,
    LIST_CURRENT_USER_PERMISSIONS,
    LIST_ROLE_PERMISSIONS,
    LIST_ROLE_USERS,
    LIST_ROLES,
    LIST_USER_PERMISSIONS,
    LIST_USER_ROLES,
    LIST_USERS,
    ONLINE_SCORING_CONFIG,
    ONLINE_SCORING_CONFIGS,
    REMOVE_ROLE_PERMISSION,
    REVOKE_USER_PERMISSION,
    SEARCH_DATASETS,
    SERVER_VERSION,
    SET_REVIEW_QUEUE_ITEM_ASSIGNEES,
    SIGNUP,
    SYNC_ISSUE_DETECTION_SCHEDULE_STATE,
    UI_TELEMETRY,
    UNASSIGN_ROLE,
    UPDATE_ROLE,
    UPDATE_ROLE_PERMISSION,
    UPDATE_SCORER_TAGS,
    UPDATE_USER_ADMIN,
    UPDATE_USER_PASSWORD,
    UPLOAD_ARTIFACT,
)
from mlflow.server.auth.sqlalchemy_store import NamedRoleGrant, SqlAlchemyStore
from mlflow.server.auth.sqlalchemy_store import RoleGrantRow as RoleGrantRow
from mlflow.server.fastapi_app import create_fastapi_app
from mlflow.server.gateway_api import list_models as _list_gateway_models_endpoint
from mlflow.server.handlers import (
    STATIC_PREFIX_ENV_VAR,
    _add_static_prefix,
    _assert_array,
    _assert_intlike,
    _assert_item_type_string,
    _assert_required,
    _assert_string,
    _get_ajax_path,
    _get_list_scorers_request,
    _get_model_registry_store,
    _get_normalized_request_json,
    _get_request_message,
    _get_scoped_experiment_ids,
    _get_scorer_tag_update,
    _get_tracking_store,
    _get_validated_flask_request_json,
    _is_mlflow_artifact_source,
    _iteratively_unquote,
    _raw_request_has_field,
    catch_mlflow_exception,
    get_endpoints,
    get_service_endpoints,
)
from mlflow.server.handlers import (
    _disable_if_workspaces_disabled as _disable_if_workspaces_disabled,
)
from mlflow.server.issue_merge_api import ISSUE_MERGE_WEBHOOK_PATH
from mlflow.server.job_api import search_jobs as _search_jobs_endpoint
from mlflow.server.jobs import get_job
from mlflow.server.mcp_server_api import (
    create_mcp_access_endpoint as _create_mcp_access_endpoint_endpoint,
)
from mlflow.server.mcp_server_api import (
    create_mcp_server as _create_mcp_server_endpoint,
)
from mlflow.server.mcp_server_api import (
    get_mcp_access_endpoint as _get_mcp_access_endpoint_endpoint,
)
from mlflow.server.mcp_server_api import (
    get_mcp_server as _get_mcp_server_endpoint,
)
from mlflow.server.mcp_server_api import (
    get_mcp_server_api_route_prefixes,
    is_mcp_server_api_path,
    scoped_mcp_search_limit_error,
)
from mlflow.server.mcp_server_api import (
    search_all_access_endpoints as _search_all_access_endpoints_endpoint,
)
from mlflow.server.mcp_server_api import (
    search_mcp_servers as _search_mcp_servers_endpoint,
)
from mlflow.server.mcp_server_api import (
    search_server_access_endpoints as _search_server_access_endpoints_endpoint,
)
from mlflow.server.mcp_server_api import (
    update_mcp_access_endpoint as _update_mcp_access_endpoint_endpoint,
)
from mlflow.server.mcp_server_api import (
    update_mcp_server as _update_mcp_server_endpoint,
)
from mlflow.server.skill_registry_api import is_skill_registry_api_path
from mlflow.server.workspace_helpers import (
    WORKSPACE_HEADER_NAME,
    _get_workspace_store,
    resolve_workspace_for_request_if_enabled,
)
from mlflow.store.artifact.host_policy import validate_artifact_uri_host
from mlflow.store.artifact.runs_artifact_repo import RunsArtifactRepository
from mlflow.store.artifact.utils.models import _parse_model_uri
from mlflow.store.entities import PagedList
from mlflow.store.model_registry import SEARCH_REGISTERED_MODEL_MAX_RESULTS_THRESHOLD
from mlflow.store.model_registry.file_store import FileStore as FileModelRegistryStore
from mlflow.store.model_registry.sqlalchemy_store import (
    SqlAlchemyStore as SqlAlchemyModelRegistryStore,
)
from mlflow.store.tracking.databricks_rest_store import DatabricksTracingRestStore
from mlflow.store.tracking.scorer_list_scope import (
    ScorerListScope,
    is_canonical_scorer_experiment_id,
    parse_scorer_row_key,
    scorer_row_key,
)
from mlflow.store.tracking.skill_registry.artifact_paths import (
    SkillArtifactIdentity,
    is_skill_upload_namespace,
    parse_skill_upload_path,
)
from mlflow.store.tracking.sqlalchemy_store import (
    SqlAlchemyStore as SqlAlchemyTrackingStore,
)
from mlflow.store.workspace.utils import get_default_workspace_optional
from mlflow.utils import workspace_context
from mlflow.utils.crypto import (
    AES_256_KEY_LENGTH,
    _encrypt_with_aes_gcm,
    decrypt_with_aes_gcm,
)
from mlflow.utils.file_utils import local_file_uri_to_path
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_SCHEDULE,
    MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER,
    MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE,
)
from mlflow.utils.proto_json_utils import message_to_json, parse_dict
from mlflow.utils.rest_utils import _REST_API_PATH_PREFIX
from mlflow.utils.search_utils import (
    SearchExperimentsUtils,
    SearchMCPAccessEndpointUtils,
    SearchMCPServerUtils,
    SearchModelUtils,
)
from mlflow.utils.uri import (
    _decode,
    append_to_uri_path,
    get_uri_scheme,
    is_local_uri,
    is_models_uri,
    validate_path_is_safe,
)
from mlflow.utils.validation import (
    _MAX_BULK_REGISTER_SKILLS,
    _parse_experiment_id,
    _validate_organization_name,
    _validate_password,
    _validate_skill_name,
)
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

try:
    from flask_wtf.csrf import CSRFProtect
except ImportError as e:
    raise ImportError(
        "The MLflow basic auth app requires the Flask-WTF package to perform CSRF "
        "validation. Please run `pip install mlflow[auth]` to install it."
    ) from e

_logger = logging.getLogger(__name__)

auth_config = read_auth_config()
store = SqlAlchemyStore()

# Cache for resource_id -> workspace_name mapping. The relationship between a resource
# (experiment, registered model) and its workspace is immutable.
_RESOURCE_WORKSPACE_CACHE: TTLCache[str, str] = TTLCache(
    maxsize=auth_config.workspace_cache_max_size,
    ttl=auth_config.workspace_cache_ttl_seconds,
)

# Cache for successful basic-auth credential checks. Keys derive from the password via
# HMAC-SHA256 using a per-process secret, so the plaintext password is not stored in the
# cache key *and* the digest is not usable for offline dictionary attack if process memory
# is ever compromised (an attacker without the HMAC key cannot recompute the digest).
# Skipping the PBKDF2 hash comparison inside ``store.authenticate_user`` on cache hits is
# the dominant cost saving — a single check_password_hash call costs tens of milliseconds
# by design.
_USER_AUTH_CACHE: TTLCache[tuple[str, bytes], User] | None = (
    TTLCache(
        maxsize=auth_config.auth_cache_max_size,
        ttl=auth_config.auth_cache_ttl_seconds,
    )
    if auth_config.auth_cache_ttl_seconds > 0
    else None
)
# cachetools.TTLCache is not thread-safe — Flask handlers run under gunicorn's thread
# pool, so every touch of the cache needs to hold this lock.
_USER_AUTH_CACHE_LOCK = threading.Lock()
# Random per-process key for the HMAC that turns the password into a cache-key digest.
# Regenerated at every server start; the cache is ephemeral anyway (process-local, TTL'd),
# so invalidating the key on restart costs nothing beyond a one-time re-auth for each
# active credential.
_USER_AUTH_CACHE_HMAC_KEY = secrets.token_bytes(32)


def _auth_cache_key(username: str, password: str) -> tuple[str, bytes]:
    digest = hmac.new(_USER_AUTH_CACHE_HMAC_KEY, password.encode("utf-8"), "sha256").digest()
    return (username, digest)


from mlflow.gateway.constants import MLFLOW_GATEWAY_AUTH_HEADER


def _authenticate_cached(username: str, password: str) -> User | None:
    """Run basic-auth verification with the credential cache in front of it.

    Used by both the Flask (``authenticate_request_basic_auth``) and FastAPI
    (``_authenticate_fastapi_request``) auth paths so neither pays the PBKDF2
    cost twice for the same credential within ``auth_cache_ttl_seconds``.

    Returns the ``User`` on success, or ``None`` when the credential is invalid
    or the user has been deleted between ``authenticate_user`` and ``get_user``.
    """
    if _USER_AUTH_CACHE is None:
        if not store.authenticate_user(username, password):
            return None
        try:
            user = store.get_user(username)
        except MlflowException:
            return None
        return None if _is_disabled_legacy_admin_login(username, password, user) else user

    key = _auth_cache_key(username, password)
    with _USER_AUTH_CACHE_LOCK:
        cached = _USER_AUTH_CACHE.get(key)
    if cached is not None:
        return cached

    # Keep the PBKDF2 comparison outside the lock so concurrent verifications for
    # *different* credentials still run in parallel.
    if not store.authenticate_user(username, password):
        return None
    try:
        user = store.get_user(username)
    except MlflowException:
        # User was deleted between authenticate_user and get_user — treat as auth
        # failure and don't cache anything.
        return None
    if _is_disabled_legacy_admin_login(username, password, user):
        # A rejected credential must not be cached as valid either.
        return None
    with _USER_AUTH_CACHE_LOCK:
        _USER_AUTH_CACHE[key] = user
    return user


def _invalidate_user_auth_cache(username: str) -> None:
    """Drop every cached credential for ``username``.

    Called from user-mutation routes (password change, admin flag change, deletion)
    so those changes take effect immediately instead of after ``auth_cache_ttl_seconds``.
    """
    if _USER_AUTH_CACHE is None:
        return
    with _USER_AUTH_CACHE_LOCK:
        for key in [k for k in _USER_AUTH_CACHE if k[0] == username]:
            _USER_AUTH_CACHE.pop(key, None)


_UNPROTECTED_PATH_PREFIXES = ("/static", "/favicon.ico", "/health")


def is_unprotected_route(path: str) -> bool:
    # When ``_MLFLOW_STATIC_PREFIX`` is set, the health/static routes are
    # actually served from e.g. ``/mlflow/health``, not ``/health``. Strip the
    # prefix before matching: matching the full path would let a prefix that
    # itself starts with an exempt path (e.g. ``/static-ui``) exempt every route.
    bare_path = _strip_static_prefix(path)
    if bare_path.startswith(_UNPROTECTED_PATH_PREFIXES):
        return True
    # Server-info is public, including on a basic-auth server, so a client can read
    # how the server is configured before logging in. Keep the payload free of
    # secrets; see build_server_info_payload.
    return _matches_route_suffix(bare_path, _PUBLIC_ROUTE_SUFFIXES)


def make_basic_auth_response() -> Response:
    res = make_response(
        "You are not authenticated. Please see "
        "https://www.mlflow.org/docs/latest/auth/index.html#authenticating-to-mlflow "
        "on how to authenticate."
    )
    res.status_code = 401
    res.headers["WWW-Authenticate"] = 'Basic realm="mlflow"'
    return res


def make_forbidden_response() -> Response:
    res = make_response("Permission denied")
    res.status_code = 403
    return res


def _get_delete_request_args():
    # DELETE handlers read the body as JSON regardless of Content-Type (including
    # double-encoded bodies), so authorize against the same values they will act on.
    if not request.get_data():
        return request.args
    body = _get_normalized_request_json()
    return body if isinstance(body, dict) else {}


def _snake_to_camel(name: str) -> str:
    parts = name.split("_")
    return parts[0] + "".join(p.capitalize() for p in parts[1:])


def _get_request_param(param: str) -> str:
    if request.method == "GET":
        args = request.args
    elif request.method in ("POST", "PATCH"):
        # Coerce null/empty/non-dict JSON bodies to {} so callers get a 400, not
        # a 500 from the dict-merge below.
        body = request.get_json(silent=True)
        args = body if isinstance(body, dict) else {}
    elif request.method == "DELETE":
        args = _get_delete_request_args()
    else:
        raise MlflowException(
            f"Unsupported HTTP method '{request.method}'",
            BAD_REQUEST,
        )

    args = args | (request.view_args or {})
    if param not in args:
        # Handlers parse a body as protobuf JSON, which also accepts the lowerCamelCase name.
        # GET handlers read only the snake_case query keys, so don't look it up there.
        if request.method != "GET" and (camel_param := _snake_to_camel(param)) in args:
            return args[camel_param]
        # Special handling for run_id
        if param == "run_id":
            return _get_request_param("run_uuid")
        raise MlflowException(
            f"Missing value for required parameter '{param}'. "
            "See the API docs for more information about request parameters.",
            INVALID_PARAMETER_VALUE,
        )
    return args[param]


def _get_int_request_param(param: str) -> int:
    """
    Extract an integer request parameter or raise ``INVALID_PARAMETER_VALUE``.

    Wraps ``_get_request_param`` so non-numeric input produces a 400 instead of bubbling
    up a ``ValueError`` and surfacing as a 500.
    """
    return _coerce_int_param(param, _get_request_param(param))


def _coerce_int_param(param: str, raw: object) -> int:
    """
    Convert an already-extracted parameter value to ``int`` or raise
    ``INVALID_PARAMETER_VALUE`` on non-numeric input. Used by call sites that pick
    the parameter themselves (e.g. branching on which of several optional keys is
    present) instead of going through ``_get_request_param``.
    """
    try:
        return int(raw)
    except (TypeError, ValueError):
        raise MlflowException.invalid_parameter_value(
            f"Parameter '{param}' must be an integer. Got: {raw!r}"
        )


def _user_inherits_default_workspace_grant(workspace_name: str) -> bool:
    """
    True if the request workspace is the configured default workspace *and* the
    auth server is opted into auto-granting ``default_permission`` there
    (``auth_config.grant_default_workspace_access``). Used as a fallback for the
    resource-permission resolver and create-gate so deployments that relied on
    the pre-simplification implicit "default workspace is open" behavior keep
    working when configured.
    """
    if not auth_config.grant_default_workspace_access:
        return False
    default_workspace, _ = get_default_workspace_optional(_get_workspace_store())
    return default_workspace is not None and workspace_name == default_workspace.name


def _get_role_permission_or_default(
    role_permission_func: Callable[[], Permission | None],
) -> Permission:
    """Fold the role-derived permission against ``default_permission`` as a floor.

    The floor applies only to a POSITIVE grant. ``DENY`` and ``NO_PERMISSIONS`` are returned
    as they are, via the same ``floor_positive_permission`` the requirement model uses, so one
    rule governs both paths:

    * ``DENY`` is an explicit veto. ``max_permission`` would discard it outright --
      ``PERMISSION_PRIORITY[DENY]`` is -1, so ``max(DENY, READ)`` is ``READ`` and the veto
      silently became the default.
    * ``NO_PERMISSIONS`` is the resolver's "user has no presence in this workspace" signal
      (no role matched in the resource's workspace, and it isn't an autogranted default
      workspace). That is the only place the workspace boundary lives in this chain; lifting
      it via the floor would leak ``default_permission`` into every workspace the user has no
      role in.

    ``None`` (workspaces disabled, no grant matched) still falls through to
    ``default_permission`` as the safety net.
    """
    perm = role_permission_func()
    if perm is None:
        return get_permission(auth_config.default_permission)
    return floor_positive_permission(perm, auth_config.default_permission)


def _can_create_in_workspace(username: str) -> bool:
    """
    True if *username* can create new resources in the request's workspace.

    Always allows when workspaces are disabled. Otherwise requires a
    workspace-wide grant whose level has ``can_use`` (i.e. USE or MANAGE under
    the simplified two-tier workspace model). Resource-specific grants don't
    confer create rights — only workspace-wide grants do.

    Querying with ``resource_type='workspace'`` restricts the resolver to the
    unified workspace-wide grant slot (``rp.resource_type='workspace'`` with
    ``rp.resource_pattern='*'``); resource-specific grants on concrete types
    don't satisfy this lookup.

    Also honors ``auth_config.grant_default_workspace_access``: when enabled and
    the request workspace is the default workspace, an ungranted user inherits
    ``default_permission`` and can create iff that permission carries ``can_use``.
    """
    if not MLFLOW_ENABLE_WORKSPACES.get():
        return True

    workspace_name = workspace_context.get_request_workspace()
    if workspace_name is None:
        return False

    user = store.get_user(username)
    perm = _role_grant_for_resource(user.id, "workspace", "*", workspace_name)
    if perm is not None and perm.can_use:
        return True
    if perm is None and _user_inherits_default_workspace_grant(workspace_name):
        return get_permission(auth_config.default_permission).can_use
    return False


def _user_can_create_in_workspace() -> bool:
    return _can_create_in_workspace(authenticate_request().username)


def _get_resource_workspace(
    resource_id: str,
    fetcher: Callable[[str], Any],
    resource_label: str,
    silent: bool = False,
) -> str | None:
    """
    Get the workspace name for a resource, using a cache to avoid repeated successful lookups.

    The resource->workspace relationship is immutable after creation, so successful
    lookups are safe to cache. Missing resources are not cached because the same
    resource id can become valid after a create operation.

    Args:
        silent: When True, suppress the lookup-failure warning. Set by
            non-authorization callers (e.g. listing endpoints) where a
            ``None`` return is an expected outcome for deleted resources
            rather than a security-relevant error.
    """
    # Use a cache key that includes the resource_label to avoid collisions between
    # experiments and registered models that might have the same ID/name.
    workspace_scope = (
        workspace_context.get_request_workspace() if MLFLOW_ENABLE_WORKSPACES.get() else None
    )
    cache_key = (
        f"{resource_label}:{workspace_scope}:{resource_id}" if workspace_scope is not None else None
    )

    if cache_key is not None and cache_key in _RESOURCE_WORKSPACE_CACHE:
        return _RESOURCE_WORKSPACE_CACHE[cache_key]

    try:
        resource = fetcher(resource_id)
        workspace_name = getattr(resource, "workspace", None)
    except MlflowException as e:
        if not silent:
            _logger.warning(
                "Failed to determine workspace for %s '%s': %s. Denying access for security.",
                resource_label,
                resource_id,
                e,
            )
        workspace_name = None

    if workspace_name is None:
        return None

    if cache_key is None:
        cache_key = f"{resource_label}:{workspace_name}:{resource_id}"

    _RESOURCE_WORKSPACE_CACHE[cache_key] = workspace_name
    return workspace_name


_WORKSPACE_FETCHER: "dict[str, tuple[str, Callable[[], Callable[[str], Any]]]]" = {
    RESOURCE_TYPE_EXPERIMENT: ("experiment", lambda: _get_tracking_store().get_experiment),
    # A prompt IS a registered model (distinguished by a tag), so both read the same store
    # and share its cache label.
    RESOURCE_TYPE_REGISTERED_MODEL: (
        "registered_model",
        lambda: _get_model_registry_store().get_registered_model,
    ),
    RESOURCE_TYPE_PROMPT: (
        "registered_model",
        lambda: _get_model_registry_store().get_registered_model,
    ),
    RESOURCE_TYPE_MCP_SERVER: ("mcp server", lambda: _get_tracking_store().get_mcp_server),
}


def get_anchor_workspace(resource_type: str, resource_id: str) -> str | None:
    """The workspace an operation's grants are resolved in, read from its anchor resource."""
    if not MLFLOW_ENABLE_WORKSPACES.get():
        # Every resource lives in the default workspace, which is where grants are stored.
        # Skipping the tracking-store lookup keeps an artifacts-only server working.
        return DEFAULT_WORKSPACE_NAME
    if resource_type == RESOURCE_TYPE_WORKSPACE:
        # The anchor IS the workspace, for a create whose parent does not exist yet.
        return workspace_context.get_request_workspace()
    entry = _WORKSPACE_FETCHER.get(resource_type)
    if entry is None:
        return None
    label, fetcher_factory = entry
    return _get_resource_workspace(resource_id, fetcher_factory(), label)


def _absent_permission(workspace_name: str) -> Permission:
    # With workspaces enabled an absent grant is a denial unless the operator opted into
    # grant_default_workspace_access, so a resource-not-found never becomes a default grant.
    default_applies = not MLFLOW_ENABLE_WORKSPACES.get() or _user_inherits_default_workspace_grant(
        workspace_name
    )
    return get_permission(auth_config.default_permission) if default_applies else NO_PERMISSIONS


def resolve_permissions(
    username: str, workspace_name: str, keys: "Sequence[GrantLoadKey]"
) -> "list[Permission | None]":
    """The permission at each key, from ONE store query. ``None`` means no grant there."""
    grants = store.list_grants(
        store.get_user(username).id, workspace_name, {key.resource_type for key in keys}
    )
    if any(is_workspace_admin_grant(grant) for grant in grants):
        # Admins are not restrictable, so this precedes every other rule including DENY.
        return [MANAGE] * len(keys)
    return [fold_grants_for_key(grants, key) for key in keys]


def _resolve_requirement_decisions(
    username: str, anchor: "tuple[str, str]", requirements: "Sequence[Requirement]"
) -> "list[tuple[Permission, str]] | None":
    """
    The governing permission AND the action it must satisfy, per requirement, from one grants
    query in the anchor's workspace. ``None`` when the anchor workspace cannot be resolved.

    The action travels with the permission because a fallback rung may carry a different action
    from the requirement's own key, so the permission alone no longer says what to check.
    """
    workspace_name = get_anchor_workspace(*anchor)
    if workspace_name is None:
        return None
    keys = requirements_to_grant_load_keys(requirements)
    permissions = dict(zip(keys, resolve_permissions(username, workspace_name, keys)))
    absent = _absent_permission(workspace_name)
    return [
        governing_permission_and_action(
            requirement, permissions, auth_config.default_permission, absent
        )
        for requirement in requirements
    ]


def resolve_requirements(
    username: str, anchor: "tuple[str, str]", requirements: "Sequence[Requirement]"
) -> "list[Permission] | None":
    """
    The permission that governs each requirement, from one grants query in the anchor's
    workspace. ``None`` when the anchor workspace cannot be resolved (callers deny).
    """
    decisions = _resolve_requirement_decisions(username, anchor, requirements)
    if decisions is None:
        return None
    return [permission for permission, _action in decisions]


def authorize(
    username: str, anchor: "tuple[str, str]", requirements: "Sequence[Requirement]"
) -> bool:
    """Allow only if EVERY requirement is met by the permission that governs it."""
    decisions = _resolve_requirement_decisions(username, anchor, requirements)
    if decisions is None:
        return False
    return all(action_met(action, permission) for permission, action in decisions)


class RetentionGate:
    """Which resources a response may retain, decided on demand from ONE grants load.

    Built from requirement TEMPLATES, one per resource type. ``retains(type)`` uses the
    template's own id, which is the whole answer for a wildcard-only tier; ``retains(type, id)``
    substitutes a per-row id. Decisions and folds memoize, so a listing that repeats a resource
    resolves it once.

    Asking about a type no template covered raises: its grants were never loaded, so any answer
    would be a guess, and a mistyped type silently redacting a response is worse than a loud
    failure.
    """

    def __init__(
        self,
        templates: "dict[str, Requirement]",
        grants: "Sequence[Any]",
        default_permission: str,
        absent: Permission,
        always: "bool | None" = None,
    ) -> None:
        self._templates = templates
        grants_by_key = {}
        for grant in grants:
            key = GrantLoadKey(grant.resource_type, grant.resource_pattern)
            grants_by_key.setdefault(key, []).append(grant)
        # Fold each pattern once; candidate lookups combine only its exact and wildcard grants.
        self._grants = {key: fold_grants_for_key(rows, key) for key, rows in grants_by_key.items()}
        self._default_permission = default_permission
        self._absent = absent
        self._always = always
        self._decided: dict[tuple[str, str], bool] = {}
        self._folded: dict[GrantLoadKey, Permission | None] = {}

    def retains(self, resource_type: str, resource_id: "str | None" = None) -> bool:
        template = self._templates.get(resource_type)
        if template is None:
            raise KeyError(
                f"No requirement template for {resource_type!r}. Pass one to retention_gate. "
                f"Declared: {sorted(self._templates)}"
            )
        if self._always is not None:
            return self._always
        requirement = (
            template if resource_id is None else template._replace(resource_id=resource_id)
        )
        cache_key = (requirement.resource_type, requirement.resource_id)
        decided = self._decided.get(cache_key)
        if decided is None:
            permissions = {
                key: self._fold(key) for key in requirement_to_grant_load_keys(requirement)
            }
            decided = requirement_satisfied(
                requirement, permissions, self._default_permission, self._absent
            )
            self._decided[cache_key] = decided
        return decided

    def named_ids(self, resource_type: str) -> set[str]:
        if resource_type not in self._templates:
            raise KeyError(f"No requirement template for {resource_type!r}")
        return {
            key.resource_id
            for key in self._grants
            if key.resource_type == resource_type and key.resource_id != "*"
        }

    def _fold(self, key: GrantLoadKey) -> "Permission | None":
        key = GrantLoadKey(
            key.resource_type, canonical_resource_id(key.resource_type, key.resource_id)
        )
        if key not in self._folded:
            wildcard = self._grants.get(GrantLoadKey(key.resource_type, "*"))
            named = self._grants.get(key)
            if wildcard is None:
                permission = named
            elif named is None:
                permission = wildcard
            elif wildcard.denied or named.denied:
                permission = DENY
            else:
                permission = get_permission(max_permission(wildcard.name, named.name))
            self._folded[key] = permission
        return self._folded[key]


def retention_gate(
    username: str, anchor: "tuple[str, str]", templates: "Sequence[Requirement]"
) -> RetentionGate:
    """A ``RetentionGate`` over ``templates``, from one grants query in the anchor's workspace."""
    by_type: dict[str, Requirement] = {}
    for template in templates:
        if template.resource_type in by_type:
            raise ValueError(
                f"Two requirement templates for {template.resource_type!r}; retains() could not "
                f"tell them apart"
            )
        by_type[template.resource_type] = template

    workspace_name = get_anchor_workspace(*anchor)
    if workspace_name is None:
        return RetentionGate(by_type, (), auth_config.default_permission, NO_PERMISSIONS, False)
    grants = store.list_grants(
        store.get_user(username).id,
        workspace_name,
        {key.resource_type for key in requirements_to_grant_load_keys(templates)},
    )
    if any(is_workspace_admin_grant(grant) for grant in grants):
        return RetentionGate(by_type, grants, auth_config.default_permission, NO_PERMISSIONS, True)
    return RetentionGate(
        by_type, grants, auth_config.default_permission, _absent_permission(workspace_name)
    )


def _get_permission_from_experiment_id() -> Permission:
    experiment_id = _get_request_param("experiment_id")
    username = authenticate_request().username
    return _get_experiment_permission(experiment_id, username)


def _role_grant_for_resource(
    user_id: int, resource_type: str, resource_key: str, workspace_name: str
) -> Permission | None:
    grants = store.list_grants(user_id, workspace_name, {resource_type})
    if any(is_workspace_admin_grant(grant) for grant in grants):
        return MANAGE
    return fold_grants_for_key(grants, GrantLoadKey(resource_type, resource_key))


def _role_permission_for(
    username: str,
    resource_type: str,
    resource_key: str,
    workspace_lookup_id: str,
    workspace_fetcher: Callable[[str], Any],
    workspace_label: str,
) -> Callable[[], Permission | None]:
    """
    Build a callable that resolves a user's role-based permission on a specific resource,
    for use as ``role_permission_func`` in ``_get_role_permission_or_default``.

    ``resource_key`` is the lookup key for ``role_permissions`` (may differ from the
    workspace-resolution id for composite resources, e.g. scorers use
    ``SqlAlchemyStore._scorer_pattern(experiment_id, scorer_name)`` as the role key
    but resolve the workspace via the parent experiment).
    """

    def _role_perm() -> Permission | None:
        user = store.get_user(username)
        if MLFLOW_ENABLE_WORKSPACES.get():
            workspace_name = _get_resource_workspace(
                workspace_lookup_id, workspace_fetcher, workspace_label
            )
            if workspace_name is None:
                # Workspace lookup failed with workspaces enabled — deny by returning
                # NO_PERMISSIONS (security: don't let resource_not_found silently become a
                # default-permission grant).
                return NO_PERMISSIONS
        else:
            # Workspaces disabled: every resource lives in the default workspace, which is
            # where grants are stored. Skip the tracking-store workspace lookup so resolution
            # honors the grant even when the tracking store has no data for the resource — e.g.
            # an --artifacts-only server that shares the auth DB but has no experiment data.
            workspace_name = DEFAULT_WORKSPACE_NAME
        perm = _role_grant_for_resource(user.id, resource_type, resource_key, workspace_name)
        if perm is not None:
            return perm
        # No grant in the resolved workspace. With workspaces disabled, fall through
        # to the configured default. With workspaces enabled, deny — *unless* the
        # operator opted into ``grant_default_workspace_access`` and this is the
        # default workspace, in which case the user inherits ``default_permission``
        # so deployments that relied on the implicit auto-grant pre-simplification
        # don't lose resource-level access.
        if not MLFLOW_ENABLE_WORKSPACES.get():
            return None
        # Only reachable with workspaces enabled — the guard above returns first when
        # disabled, so ``_user_inherits_default_workspace_grant`` (which touches the
        # workspace store) never runs on an artifacts-only / workspaces-disabled server.
        if _user_inherits_default_workspace_grant(workspace_name):
            return get_permission(auth_config.default_permission)
        return NO_PERMISSIONS

    return _role_perm


def _role_permission_for_known_workspace(
    username: str,
    resource_type: str,
    resource_key: str,
    workspace_name: str | None,
) -> Callable[[], Permission | None]:
    """Like ``_role_permission_for`` but with workspace already resolved.

    Avoids the ``workspace_fetcher`` DB round-trip when the caller already
    holds the resource object (e.g. ``_get_permission_from_registered_model_or_prompt_name``).
    """

    def _role_perm() -> Permission | None:
        resolved_workspace = workspace_name
        if resolved_workspace is None:
            # Workspaces enabled + unknown workspace (e.g. resource not found) → deny.
            # Workspaces disabled → every resource lives in the default workspace, which is
            # where grants are stored, so resolve the grant there instead of ignoring it.
            # Mirrors _role_permission_for so both resolvers behave identically.
            if MLFLOW_ENABLE_WORKSPACES.get():
                return NO_PERMISSIONS
            resolved_workspace = DEFAULT_WORKSPACE_NAME
        user = store.get_user(username)
        perm = _role_grant_for_resource(user.id, resource_type, resource_key, resolved_workspace)
        if perm is not None:
            return perm
        if not MLFLOW_ENABLE_WORKSPACES.get():
            return None
        # Only reachable with workspaces enabled (see _role_permission_for): the guard
        # above returns first when disabled, so the workspace-store lookup here never runs
        # on a workspaces-disabled server.
        if _user_inherits_default_workspace_grant(resolved_workspace):
            return get_permission(auth_config.default_permission)
        return NO_PERMISSIONS

    return _role_perm


def _get_experiment_permission(experiment_id: str, username: str) -> Permission:
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="experiment",
            resource_key=experiment_id,
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


# Proxied artifact paths are ``<experiment_id>/<run_id>/artifacts/...``. When
# workspaces are enabled, non-default workspaces prefix the path with
# ``workspaces/<workspace>/``. Accept the optional prefix so the experiment id is
# resolved in both layouts; otherwise the prefixed form fails to match and the
# artifact-proxy validator falls back to the coarser workspace-tier grant. Case-insensitive
# like the artifact handler's reserved-prefix check.
_EXPERIMENT_ID_PATTERN = re.compile(r"^(?:workspaces/[^/]+/)?(\d+)/", re.IGNORECASE)


def _experiment_id_from_canonical_proxy_path(canonical: str) -> "str | None":
    match = _EXPERIMENT_ID_PATTERN.match(f"{canonical.strip('/')}/")
    return match.group(1) if match else None


_ARTIFACT_PROXY_CHILD_FOLDERS = {
    "models": RESOURCE_TYPE_LOGGED_MODEL,
    "traces": RESOURCE_TYPE_TRACE,
}


_ARTIFACT_PROXY_EXPERIMENT_ROOT_TIERS = (
    RESOURCE_TYPE_RUN,
    RESOURCE_TYPE_TRACE,
    RESOURCE_TYPE_LOGGED_MODEL,
)


# A run id is ``uuid.uuid4().hex`` (``SqlAlchemyStore._create_run``), so a segment of this shape
# directly under an experiment's artifact root names a run. Every writer under that root is
# tier-prefixed -- ``<run_id>/artifacts``, ``models/<model_id>/artifacts`` and
# ``traces/<trace_id>/artifacts`` -- and no API writes an experiment-level artifact, so matching
# here cannot shadow one. A file uploaded through the proxy to a 32-hex name is judged as a run,
# which fails closed: the uploader hides their own file and no other caller is affected.
_RUN_ID_SEGMENT_PATTERN = re.compile(r"[0-9a-f]{32}")


def _artifact_proxy_child_types(artifact_path: str, *, recursive: bool) -> "tuple[str, ...]":
    """The child tiers the path is judged against.

    A point operation names one tier, or none for an experiment-level artifact. A ``recursive``
    operation -- only delete, which removes a whole subtree -- is judged against every tier it
    can reach, so stripping a path segment cannot turn a denied delete into a permitted one.
    """
    remainder = _EXPERIMENT_ID_PATTERN.sub("", f"{artifact_path.lstrip('/')}/", count=1)
    # Lowercased because a case-insensitive local store serves ``MODELS`` as ``models``.
    segments = [segment.lower() for segment in remainder.split("/") if segment]
    if not segments:
        # The experiment artifact root contains every child tier's subtree.
        return _ARTIFACT_PROXY_EXPERIMENT_ROOT_TIERS if recursive else ()
    if child_type := _ARTIFACT_PROXY_CHILD_FOLDERS.get(segments[0]):
        return (child_type,)
    if len(segments) > 1 and segments[1] == "artifacts":
        return (RESOURCE_TYPE_RUN,)
    if _RUN_ID_SEGMENT_PATTERN.fullmatch(segments[0]):
        # A bare ``<run_id>``, which is what listing an experiment's artifact root returns. Judged
        # as a run so an explicit run ``DENY`` is honoured here too; the experiment fallback still
        # judges a caller holding no run grant on the experiment, exactly as before.
        return (RESOURCE_TYPE_RUN,)
    # An experiment-level artifact. A point read or write of it is the experiment's business, but a
    # recursive delete removes whatever subtree the name covers, so deleting is judged as a run.
    return (RESOURCE_TYPE_RUN,) if recursive else ()


def _canonical_artifact_proxy_path(artifact_path: str) -> "str | None":
    try:
        canonical = validate_path_is_safe(
            artifact_path,
            validate_windows_aliases=get_uri_scheme(
                os.environ.get(ARTIFACTS_DESTINATION_ENV_VAR, "")
            )
            in {"", "file"},
        )
    except MlflowException:
        return None
    return canonical


def _without_dot_segments(path: str) -> str:
    # The artifact store resolves `.` segments, so `./workspaces/<ws>/...` and `./<exp_id>/...`
    # serve the same files as the paths without them. Drop them so auth judges those files.
    return "/".join(segment for segment in path.split("/") if segment != ".")


@dataclass(frozen=True)
class _ArtifactAuthTarget:
    relative_path: str | None = None
    workspace: str | None = None
    skill: SkillArtifactIdentity | None = None
    skill_namespace: bool = False
    experiment_id: str | None = None
    invalid: bool = False


def _parse_artifact_auth_target(artifact_path: str | None) -> _ArtifactAuthTarget:
    """Interpret the path the artifact handler will serve for either auth middleware."""
    if artifact_path is None:
        return _ArtifactAuthTarget()
    canonical = _canonical_artifact_proxy_path(artifact_path)
    if canonical is None:
        return _ArtifactAuthTarget(invalid=True)
    target = _parse_canonical_artifact_auth_target(canonical)
    if "\\" not in canonical or target.invalid:
        return target
    # Auth splits the path on `/` only, but some artifact stores (and Windows filesystems) treat
    # `\` as a separator too. Judge the path both ways and refuse it unless both readings name the
    # same workspace, experiment, Skill and child tiers, so the store's reading of `\` cannot
    # change the decision. A `\` inside a run's or logged model's `artifacts/` subtree, such as
    # the `inputs\mydir` that `log_artifacts` builds with `os.path.join` on Windows, still passes.
    separator_canonical = _canonical_artifact_proxy_path(canonical.replace("\\", "/"))
    if separator_canonical is None:
        return _ArtifactAuthTarget(invalid=True)
    separator_target = _parse_canonical_artifact_auth_target(separator_canonical)
    if separator_target.invalid or _artifact_auth_decision_key(
        target
    ) != _artifact_auth_decision_key(separator_target):
        return _ArtifactAuthTarget(invalid=True)
    return target


def _artifact_auth_decision_key(target: _ArtifactAuthTarget):
    return (
        target.workspace,
        target.experiment_id,
        target.skill,
        target.skill_namespace,
        *(_artifact_proxy_child_for_target(target, action) for action in _ARTIFACT_PROXY_CAN),
    )


def _parse_canonical_artifact_auth_target(canonical: str) -> _ArtifactAuthTarget:
    resolved = _without_dot_segments(canonical)
    segments = resolved.strip("/").split("/")
    workspace = None
    relative_path = resolved
    # Matches the artifact handler, which treats any case of ``workspaces`` as the reserved prefix.
    if segments[0].lower() == "workspaces":
        if len(segments) < 3 or segments[1] in ("", ".", ".."):
            return _ArtifactAuthTarget(invalid=True)
        workspace = segments[1]
        relative_path = "/".join(segments[2:])
    # The Skill checks get the path as requested: they reject `.` segments under the Skill root
    # rather than resolving them, so they must still see them.
    skill = _parse_skill_upload_path_for_auth(canonical)
    return _ArtifactAuthTarget(
        relative_path=relative_path,
        workspace=workspace,
        skill=skill,
        skill_namespace=is_skill_upload_namespace(canonical),
        experiment_id=_experiment_id_from_canonical_proxy_path(relative_path),
    )


_ARTIFACT_PROXY_UNPARSABLE = object()

_ARTIFACT_PROXY_CAN = {"read": "can_read", "update": "can_update", "manage": "can_manage"}

# The DELETE routes map to ``manage``, and only they remove a subtree rather than one object.
_ARTIFACT_PROXY_RECURSIVE_ACTIONS = frozenset({"manage"})


def _artifact_proxy_child(artifact_path: "str | None", action: str):
    """Resolve an artifact proxy path to the sub-resources the request is judged against.

    Returns ``(child_types, experiment_key)``, ``None`` when no child tier applies -- either the
    path names no experiment, or it is an experiment-level artifact, and the caller falls through
    to the experiment -- or ``_ARTIFACT_PROXY_UNPARSABLE`` when the path cannot be canonicalized,
    which must deny rather than fall through.

    ``action`` is needed because a recursive delete reaches tiers a point read does not.
    """
    if not artifact_path:
        return None
    target = _parse_artifact_auth_target(artifact_path)
    if target.invalid:
        return _ARTIFACT_PROXY_UNPARSABLE
    return _artifact_proxy_child_for_target(target, action)


def _artifact_proxy_child_for_target(target: _ArtifactAuthTarget, action: str):
    if target.experiment_id is None or target.relative_path is None:
        return None
    child_types = _artifact_proxy_child_types(
        target.relative_path, recursive=action in _ARTIFACT_PROXY_RECURSIVE_ACTIONS
    )
    if not child_types:
        return None
    return child_types, (RESOURCE_TYPE_EXPERIMENT, target.experiment_id)


def _authorize_artifact_proxy_resolved(
    child, username: str, action: str, experiment_permission
) -> bool:
    """Authorize an artifact proxy request against the tier the path names.

    An artifact under ``<experiment>/<run_id>/artifacts/`` is the run's payload, so it is
    gated like any other run mutation: the experiment carries the READ baseline and the run
    tier carries the action, which lets a positive run grant decide exactly as it does on
    ``UpdateRun``. A recursive delete of an ancestor directory carries the action on every tier
    it reaches, so the broad path is never the softer one. A path naming no child tier keeps the
    experiment at the action level, since there is no tier to carry it.
    """
    if child is _ARTIFACT_PROXY_UNPARSABLE:
        return False
    if child is None:
        return getattr(experiment_permission(), _ARTIFACT_PROXY_CAN[action])
    child_types, experiment = child
    return authorize(
        username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment[1], "read"),
            *(
                Requirement(child_type, "*", action, fallback_if_no_grant=(experiment,))
                for child_type in child_types
            ),
        ],
    )


def _authorize_flask_artifact_proxy(action: str) -> bool:
    username = getattr(g, "mlflow_authenticated_user", None) or authenticate_request().username
    return _authorize_artifact_proxy_resolved(
        _artifact_proxy_child(_artifact_proxy_path(), action),
        username,
        action,
        _get_permission_from_experiment_id_artifact_proxy,
    )


def _artifact_proxy_path() -> "str | None":
    # ``view_args`` is None when no route matched, so guard it rather than assuming a match.
    if artifact_path := (request.view_args or {}).get("artifact_path"):
        return artifact_path
    # The listing handler reads ``path`` from the query string, or from the JSON body when the
    # query string is empty. Parse it the same way so auth judges the directory that is listed.
    message = _get_request_message(ListArtifactsMlflowArtifacts())
    return message.path if message.HasField("path") else None


def _parse_skill_upload_path_for_auth(artifact_path: str) -> SkillArtifactIdentity | None:
    if identity := parse_skill_upload_path(artifact_path):
        return identity

    # The artifact handler accepts an explicit repository path scoped as
    # workspaces/<workspace>/..., but Skill Registry sources record the workspace-relative
    # path. Recognize both forms before falling back to workspace-level artifact auth.
    segments = artifact_path.strip("/").split("/", 2)
    if len(segments) == 3 and segments[0] == "workspaces" and segments[1]:
        if identity := parse_skill_upload_path(segments[2]):
            return identity

    # An invalid spelling beneath the Skill upload root must not acquire the broader
    # workspace/default artifact permission. The artifact handler can resolve repeated
    # separators and encoded dot segments to the same private file.
    try:
        decoded = _decode(artifact_path).strip("/")
    except ValueError as e:
        raise MlflowException.invalid_parameter_value("Invalid artifact path encoding.") from e
    # Local artifact storage resolves leading dot and empty segments before opening
    # a file. Recognize the resulting Skill namespace even when the supplied path
    # did not start with "skills" (or with its workspace prefix).
    segments = [segment for segment in decoded.split("/") if segment not in ("", ".")]
    relative_path = decoded
    if len(segments) >= 3 and segments[0] == "workspaces":
        relative_path = decoded.split("/", 2)[2] if decoded.startswith("workspaces/") else ""
        segments = segments[2:]
    if segments and segments[0] == "skills" and len(segments) > 1:
        if not (
            len(segments) == 2
            and segments[1].startswith("@")
            and relative_path == f"skills/{segments[1]}"
        ):
            raise MlflowException.invalid_parameter_value(
                f"Invalid Skill artifact path {artifact_path!r}."
            )
    return None


def _permission_for_artifact_target(target: _ArtifactAuthTarget, username: str) -> Permission:
    if target.invalid:
        return NO_PERMISSIONS
    if (
        target.workspace is not None
        and MLFLOW_ENABLE_WORKSPACES.get()
        and target.workspace != workspace_context.get_request_workspace()
    ):
        return NO_PERMISSIONS
    if target.skill is not None:
        return _get_skill_permission(target.skill.organization, target.skill.name, username)
    # The root and organization directories name no single Skill ACL. Their
    # listing could reveal names, so only admins bypass this permission check.
    if target.skill_namespace:
        return NO_PERMISSIONS

    if target.experiment_id is not None:
        return _get_role_permission_or_default(
            _role_permission_for(
                username=username,
                resource_type="experiment",
                resource_key=target.experiment_id,
                workspace_lookup_id=target.experiment_id,
                workspace_fetcher=_get_tracking_store().get_experiment,
                workspace_label="experiment",
            ),
        )

    if MLFLOW_ENABLE_WORKSPACES.get():
        if workspace_name := workspace_context.get_request_workspace():
            user = store.get_user(username)
            perm = _role_grant_for_resource(user.id, "workspace", "*", workspace_name)
            if perm is not None:
                return perm
            # Honor the default-workspace auto-grant when configured.
            if _user_inherits_default_workspace_grant(workspace_name):
                return get_permission(auth_config.default_permission)
        return NO_PERMISSIONS

    return get_permission(auth_config.default_permission)


def _get_permission_from_experiment_id_artifact_proxy() -> Permission:
    # Flask has already authenticated; avoid invoking custom auth twice.
    username = getattr(g, "mlflow_authenticated_user", None) or authenticate_request().username
    return _permission_for_artifact_target(
        _parse_artifact_auth_target(_artifact_proxy_path()), username
    )


def _get_permission_from_experiment_name() -> Permission:
    experiment_name = _get_request_param("experiment_name")
    store_exp = _get_tracking_store().get_experiment_by_name(experiment_name)
    if store_exp is None:
        raise MlflowException(
            f"Could not find experiment with name {experiment_name}",
            error_code=RESOURCE_DOES_NOT_EXIST,
        )
    username = authenticate_request().username

    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="experiment",
            resource_key=store_exp.experiment_id,
            workspace_lookup_id=store_exp.experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _authorize_logged_model(action: str) -> bool:
    return _authorize_logged_model_id(_get_request_param("model_id"), action)


def _authorize_logged_model_id(model_id: str, action: str) -> bool:
    model = _fetch_or_none(_get_tracking_store().get_logged_model, model_id)
    if model is None:
        return False
    experiment = (RESOURCE_TYPE_EXPERIMENT, model.experiment_id)
    # Experiment READ baseline -- see _run_requirement.
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, model.experiment_id, "read"),
            Requirement(
                RESOURCE_TYPE_LOGGED_MODEL, "*", action, fallback_if_no_grant=(experiment,)
            ),
        ],
    )


def _prompt_optimization_job_experiment_id() -> str | None:
    job_entity = get_job(_get_request_param("job_id"))
    experiment_id = json.loads(job_entity.params).get("experiment_id")
    return experiment_id or None


def _get_permission_from_prompt_optimization_job_id() -> Permission:
    # prompt optimization job permissions inherit from parent resource (experiment)
    job_id = _get_request_param("job_id")
    job_entity = get_job(job_id)
    params = json.loads(job_entity.params)
    experiment_id = params.get("experiment_id")
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="experiment",
            resource_key=experiment_id,
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _registry_name_permission(username: str, resource_type: str, name: str) -> Permission:
    # Under a case-insensitive collation (MySQL's default), a case variant of a name fetches the
    # stored row, while grants are keyed on the stored spelling. One fetch gives both that
    # spelling and the workspace.
    rm = _fetch_or_none(_get_model_registry_store().get_registered_model, name) if name else None
    return _get_role_permission_or_default(
        _role_permission_for_known_workspace(
            username,
            resource_type,
            rm.name if rm is not None else name,
            getattr(rm, "workspace", None),
        )
    )


def _get_registered_model_permission(name: str) -> Permission:
    return _registry_name_permission(authenticate_request().username, "registered_model", name)


def _get_permission_from_registered_model_name() -> Permission:
    return _get_registered_model_permission(_get_request_param("name"))


def _get_permission_from_prompt_name() -> Permission:
    # Grant lookup is namespaced under ``"prompt"`` so a registered_model grant
    # on the same name does not satisfy a prompt request, and vice versa.
    # Workspace resolution reuses the registry's ``get_registered_model``
    # (returns both shapes).
    return _registry_name_permission(
        authenticate_request().username, "prompt", _get_request_param("name")
    )


def _get_registered_model_or_prompt_permission(name: str) -> Permission:
    """Resolve a persisted registry entity's permission in its actual namespace."""
    username = authenticate_request().username
    rm = _get_model_registry_store().get_registered_model(name)
    resource_type = "prompt" if rm._is_prompt() else "registered_model"
    workspace_name = getattr(rm, "workspace", None)
    return _get_role_permission_or_default(
        _role_permission_for_known_workspace(username, resource_type, rm.name, workspace_name)
    )


def _get_permission_from_registered_model_or_prompt_name() -> Permission:
    """Resolve permission for a shared model-registry route in a single DB round-trip."""
    name = _get_request_param("name")
    try:
        return _get_registered_model_or_prompt_permission(name)
    except MlflowException as e:
        if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            raise
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for_known_workspace(username, "registered_model", name, None)
    )


def validate_can_register_scorer():
    """Registering adds a version, creating the scorer if it does not yet exist."""
    experiment_id = _get_request_param("experiment_id")
    scorer = store._scorer_pattern(experiment_id, _get_request_param("name"))
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
            Requirement(RESOURCE_TYPE_SCORER, scorer, ACTION_NOT_DENIED),
            Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED),
        ],
    )


def _optimizer_gateway_endpoint(optimizer_config_json: str) -> str | None:
    if not optimizer_config_json:
        return None
    try:
        config = json.loads(optimizer_config_json)
    except (TypeError, ValueError):
        return None
    model = config.get("reflection_model") if isinstance(config, dict) else None
    if not isinstance(model, str):
        return None
    provider, _, name = model.partition(":/")
    return (name.lstrip("/") or None) if provider == "gateway" else None


_OPTIMIZER_ENDPOINT_UNRESOLVED = object()


def _optimizer_gateway_endpoint_requirement(optimizer_config_json: str):
    """The gateway-endpoint requirement for the reflection model, keyed by its stored id.

    ``gateway_endpoint`` grants are keyed by generated id (``e-...``), so requiring the NAME the
    config carries matched no grant and a denied endpoint was not blocked. Resolve the name the
    way every other gateway route addresses an endpoint. Returns ``None`` when the config names
    no gateway endpoint, or ``_OPTIMIZER_ENDPOINT_UNRESOLVED`` when it names one that cannot be
    resolved, which must refuse rather than drop the requirement.
    """
    endpoint_name = _optimizer_gateway_endpoint(optimizer_config_json)
    if endpoint_name is None:
        return None
    try:
        endpoint = _get_tracking_store().get_gateway_endpoint(name=endpoint_name)
    except MlflowException:
        return _OPTIMIZER_ENDPOINT_UNRESOLVED
    return Requirement(RESOURCE_TYPE_GATEWAY_ENDPOINT, endpoint.endpoint_id, ACTION_NOT_DENIED)


def _registered_scorer_names(names: "Sequence[str]") -> list[str]:
    # A built-in that instantiates is code, not a stored resource. Any other name makes the
    # worker load the REGISTERED scorer of that name (optimize.job._load_scorers).
    from mlflow.genai.scorers.builtin_scorers import _get_builtin_scorer_class

    registered = set()
    for name in names:
        builtin = _get_builtin_scorer_class(name)
        if builtin is not None:
            try:
                builtin()
                continue
            except Exception:
                pass
        registered.add(name)
    return sorted(registered)


def _source_prompt_names(prompt_uri: str) -> "list[str]":
    """Every prompt name the submitted URI could resolve to, or ``[]`` if none could be read.

    A ``prompts:/`` URI is resolved by ``_parse_model_uri``, the parser ``load_prompt`` itself
    uses, which takes the name as everything before the LAST ``@``. Splitting at the first one
    disagreed for any name containing ``@``, so the grant was checked on a prompt the worker never
    loads and a ``DENY`` on the real one did not stop the job.

    A bare name is normalized by ``parse_prompt_name_or_uri`` into ``prompts:/<value>@latest``, so
    the whole value is the name even when it embeds an ``@``: ``other@latest`` loads a prompt
    literally named ``other@latest``, not alias ``latest`` of prompt ``other``. That is surprising
    enough that a caller writing it plausibly meant the latter, so both readings are required and a
    ``DENY`` on either stops the job.
    """
    if prompt_uri.startswith("prompts:/"):
        try:
            name = _parse_model_uri(prompt_uri, scheme="prompts").name
        except MlflowException:
            # Includes `prompts:/` with no name, and `prompts:/name` with no version or alias,
            # which prompts have no form for.
            return []
        return [name] if name else []
    names = [prompt_uri]
    if "@" in prompt_uri:
        before_alias = prompt_uri.rpartition("@")[0]
        if not before_alias:
            # `@prod`: no name precedes the alias, so nothing could be identified.
            return []
        names.append(before_alias)
    return names


def _source_prompt_requirements(prompt_uri: str) -> "list[Requirement] | None":
    if not prompt_uri:
        return []
    names = _source_prompt_names(prompt_uri)
    if not names:
        # Non-empty but no name could be read. The worker still resolves it somehow, so refuse
        # rather than authorize a prompt the auth layer could not identify.
        return None
    return [
        *(
            Requirement(
                RESOURCE_TYPE_PROMPT, _stored_registered_model_name(name), ACTION_NOT_DENIED
            )
            for name in names
        ),
        Requirement(RESOURCE_TYPE_PROMPT_VERSION, "*", ACTION_NOT_DENIED),
    ]


def validate_can_create_prompt_optimization_job():
    """Submitting hands work to a worker running with NO caller identity.

    This is the only validator that must parse protected resource identities out of free-form
    payload fields -- ``source_prompt_uri`` and ``optimizer_config_json`` -- rather than reading
    request params the handler uses verbatim. Everywhere else the gate and the handler cannot
    disagree because they read the same field; here each identity has to be resolved the same way
    the worker resolves it, or the grant is checked against the wrong resource.
    """
    message = _get_request_message(CreatePromptOptimizationJob())
    experiment_id = message.experiment_id
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    source_prompt_requirements = _source_prompt_requirements(message.source_prompt_uri)
    if source_prompt_requirements is None:
        return False
    endpoint_requirement = _optimizer_gateway_endpoint_requirement(
        message.config.optimizer_config_json
    )
    if endpoint_requirement is _OPTIMIZER_ENDPOINT_UNRESOLVED:
        return False
    requirements = [
        Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
        # The handler creates a run in the experiment to track the optimization.
        Requirement(RESOURCE_TYPE_RUN, "*", ACTION_NOT_DENIED),
        # The worker loads and executes stored scorer versions.
        Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED),
        *source_prompt_requirements,
        *(
            Requirement(
                RESOURCE_TYPE_SCORER,
                store._scorer_pattern(experiment_id, name),
                ACTION_NOT_DENIED,
            )
            for name in _registered_scorer_names(message.config.scorers)
        ),
    ]
    if endpoint_requirement is not None:
        requirements.append(endpoint_requirement)
    username = authenticate_request().username
    if not authorize(username, experiment, requirements):
        return False
    # The handler logs the dataset as an input of the new run and the worker reads its records,
    # so require what `GetDataset` requires: read on every experiment the dataset is linked to.
    if dataset_id := message.config.dataset_id:
        return _can_read_dataset(dataset_id, username)
    return True


def validate_can_invoke_scorer():
    """Applying a scorer to EXISTING traces. It creates no run."""
    experiment_id = _get_request_param("experiment_id")
    body = request.get_json(silent=True)
    body = body if isinstance(body, dict) else {}
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    requirements = [
        Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
        Requirement(RESOURCE_TYPE_TRACE, "*", ACTION_NOT_DENIED),
    ]
    if body.get("log_assessments"):
        requirements.append(Requirement(RESOURCE_TYPE_ASSESSMENT, "*", ACTION_NOT_DENIED))
    scorer_name = body.get("scorer_name")
    if isinstance(scorer_name, str) and scorer_name:
        scorer = (RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, scorer_name))
        requirements.append(Requirement(*scorer, ACTION_NOT_DENIED))
        requirements.append(
            Requirement(
                RESOURCE_TYPE_SCORER_VERSION,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(scorer,),
            )
        )
    else:
        # An inline serialized_scorer names no stored scorer, but the version tier can still
        # be denied wholesale.
        requirements.append(Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED))
    return authorize(authenticate_request().username, experiment, requirements)


def _get_permission_from_scorer_name() -> Permission:
    experiment_id = _get_request_param("experiment_id")
    name = _get_request_param("name")
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="scorer",
            resource_key=store._scorer_pattern(experiment_id, name),
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _get_permission_from_scorer_permission_request() -> Permission:
    experiment_id = _get_request_param("experiment_id")
    scorer_name = _get_request_param("scorer_name")
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="scorer",
            resource_key=store._scorer_pattern(experiment_id, scorer_name),
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _get_gateway_secret_permission(secret_id: str) -> Permission:
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="gateway_secret",
            resource_key=secret_id,
            workspace_lookup_id=secret_id,
            workspace_fetcher=lambda sid: _get_tracking_store().get_secret_info(secret_id=sid),
            workspace_label="gateway secret",
        ),
    )


def _get_permission_from_gateway_secret_id() -> Permission:
    return _get_gateway_secret_permission(_get_request_param("secret_id"))


def _get_gateway_endpoint_permission(endpoint_id: str) -> Permission:
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="gateway_endpoint",
            resource_key=endpoint_id,
            workspace_lookup_id=endpoint_id,
            workspace_fetcher=lambda eid: _get_tracking_store().get_gateway_endpoint(
                endpoint_id=eid
            ),
            workspace_label="gateway endpoint",
        ),
    )


def _get_permission_from_gateway_endpoint_id() -> Permission:
    return _get_gateway_endpoint_permission(_get_request_param("endpoint_id"))


def _get_gateway_model_definition_permission(model_definition_id: str) -> Permission:
    username = authenticate_request().username
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="gateway_model_definition",
            resource_key=model_definition_id,
            workspace_lookup_id=model_definition_id,
            workspace_fetcher=lambda mdid: _get_tracking_store().get_gateway_model_definition(
                model_definition_id=mdid
            ),
            workspace_label="gateway model definition",
        ),
    )


def _get_permission_from_gateway_model_definition_id() -> Permission:
    return _get_gateway_model_definition_permission(_get_request_param("model_definition_id"))


def _authorize_create_mcp_server_version(username: str, name: str) -> bool:
    server = (RESOURCE_TYPE_MCP_SERVER, name)
    return authorize(
        username,
        server,
        [
            Requirement(RESOURCE_TYPE_MCP_SERVER, name, "update"),
            Requirement(RESOURCE_TYPE_MCP_SERVER_VERSION, "*", ACTION_NOT_DENIED),
        ],
    )


def _mcp_server_version_action_allowed(username: str, name: str, action: str) -> bool:
    server = (RESOURCE_TYPE_MCP_SERVER, name)
    return authorize(
        username,
        server,
        [
            # The parent READ baseline is a SEPARATE requirement, not another link in the chain:
            # folding it in would let a version grant short-circuit past a server DENY.
            Requirement(RESOURCE_TYPE_MCP_SERVER, name, "read"),
            Requirement(
                RESOURCE_TYPE_MCP_SERVER_VERSION,
                "*",
                action,
                fallback_if_no_grant=(server,),
            ),
        ],
    )


def _mcp_version_action(parts: list[str], method: str) -> str:
    if parts[2] == "aliases":
        return "read"
    if method == "DELETE":
        return "delete"
    if method in ("POST", "PATCH"):
        return "update"
    return "read"


def _mcp_server_version_not_denied(username: str, name: str) -> bool:
    # For a route where the version is a PASSENGER: the server is the subject and its own gate
    # has already run, so the tier can only refuse.
    return _mcp_server_version_action_allowed(username, name, ACTION_NOT_DENIED)


def _mcp_auto_create_not_denied(username: str, name: str) -> bool:
    workspace = (RESOURCE_TYPE_WORKSPACE, "*")
    return authorize(
        username,
        workspace,
        [
            Requirement(RESOURCE_TYPE_MCP_SERVER, name, ACTION_NOT_DENIED),
            Requirement(RESOURCE_TYPE_MCP_SERVER_VERSION, "*", ACTION_NOT_DENIED),
        ],
    )


def _mcp_version_tier_not_denied_in_workspace(username: str) -> bool:
    # The cross-server endpoint search names no server, so the workspace is the anchor. The version
    # tier is wildcard grain only, so a constant veto is exact -- there is no per-id grant to miss.
    workspace = (RESOURCE_TYPE_WORKSPACE, "*")
    return authorize(
        username,
        workspace,
        [Requirement(RESOURCE_TYPE_MCP_SERVER_VERSION, "*", ACTION_NOT_DENIED)],
    )


def _get_mcp_server_permission(name: str, username: str) -> Permission:
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="mcp_server",
            resource_key=name,
            workspace_lookup_id=name,
            workspace_fetcher=_get_tracking_store().get_mcp_server,
            workspace_label="mcp server",
        ),
    )


def _get_skill_permission(organization: str | None, name: str, username: str) -> Permission:
    resource_key = _format_skill_registry_resource_key(organization, name)
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type=RESOURCE_TYPE_SKILL,
            resource_key=resource_key,
            workspace_lookup_id=resource_key,
            workspace_fetcher=_get_skill_for_auth,
            workspace_label="skill",
        ),
    )


def _permission_to_allowed_actions(perm: Permission) -> list[str]:
    actions = []
    if perm.can_use:
        actions.append("USE")
    if perm.can_update:
        actions.append("UPDATE")
    if perm.can_delete:
        actions.append("DELETE")
    if perm.can_manage:
        actions.append("MANAGE")
    return actions


def validate_can_read_experiment():
    return _get_permission_from_experiment_id().can_read


def validate_can_read_scorer_list():
    # Preserve the singular parent permission gate. All selections then receive
    # a complete private scope through _scope_list_scorers_query, enforced by the
    # tracking store before version/payload retrieval (not response filtering).
    message = _get_list_scorers_request()
    if not message.experiment_id:
        return True
    return _get_experiment_permission(
        message.experiment_id, authenticate_request().username
    ).can_read


def validate_can_read_experiment_by_name():
    return _get_permission_from_experiment_name().can_read


def validate_can_update_experiment():
    return _get_permission_from_experiment_id().can_update


def _user_can_use_gateway_endpoint(username: str, endpoint_name: str) -> bool:
    """Whether the gateway would let ``username`` call ``endpoint_name`` as things stand.

    The gateway skips its USE check for an admin, so this does too. A user who no longer exists
    is refused, where the permission lookup alone would hand them the server's default.
    """
    if not store.has_user(username):
        return False
    if store.get_user(username).is_admin:
        return True
    return _validate_gateway_use_permission(endpoint_name, username)


# What the server records about a schedule for itself, which no client may write or delete. The
# owner names the user whose access a scheduled run calls its endpoint with, and the state says
# when the next run fires. Whoever could write either could start runs on a model they have no
# access to: as somebody who does, or sooner and more often than the schedule they could not have
# saved themselves allows.
_SERVER_WRITTEN_SCHEDULE_TAGS = frozenset({
    MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER,
    MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE,
})


def _can_write_issue_detection_tag(key: str, value: str, experiment_id: str | None = None) -> bool:
    """What writing an experiment tag takes beyond EDIT, when issue detection acts on the tag.

    A schedule needs USE on the gateway secret and the gateway endpoint it names. The dispatcher
    decrypts that secret and calls that endpoint later with no request to authorize, so the tag
    write is where the caller is checked. Pausing a schedule is the exception: a paused schedule
    starts no runs, so stopping one takes no access to the model it names.

    What the server records about a schedule is refused outright: see
    ``_SERVER_WRITTEN_SCHEDULE_TAGS``.

    ``experiment_id`` is the experiment whose stored schedule the write replaces, or ``None``
    when the tag arrives with a new experiment.
    """
    if key in _SERVER_WRITTEN_SCHEDULE_TAGS:
        return False
    if key != MLFLOW_ISSUE_DETECTION_SCHEDULE:
        return True
    if experiment_id:
        stored = _get_tracking_store().get_experiment(experiment_id).tags
        if only_pauses_detection_schedule(stored.get(MLFLOW_ISSUE_DETECTION_SCHEDULE), value):
            return True
    if (secret_id := scheduled_detection_secret_id(value)) and not (
        _get_gateway_secret_permission(secret_id).can_use
    ):
        return False
    if endpoint_name := scheduled_detection_endpoint_name(value):
        return _validate_gateway_use_permission(endpoint_name, authenticate_request().username)
    return True


def validate_can_set_experiment_tag():
    if not _get_permission_from_experiment_id().can_update:
        return False
    msg = _get_request_message(SetExperimentTag())
    return _can_write_issue_detection_tag(msg.key, msg.value, msg.experiment_id)


def validate_can_delete_experiment_tag():
    if not _get_permission_from_experiment_id().can_update:
        return False
    # Deleting either would only delay or stop a schedule's runs, but they are the server's
    # records, and a client has no more reason to remove one than to write it.
    return _get_request_param("key") not in _SERVER_WRITTEN_SCHEDULE_TAGS


# Every experiment-scoped tier. A soft delete marks only the experiment and its runs, but the rest
# become unreachable with their experiment, so the delete reaches them all the same -- and
# ``_hard_delete_experiment`` (``mlflow gc``) destroys them outright through the scorers and
# scorer_versions foreign keys, both declared ON DELETE CASCADE.
_EXPERIMENT_CASCADE_TIERS = (
    RESOURCE_TYPE_RUN,
    RESOURCE_TYPE_TRACE,
    RESOURCE_TYPE_LOGGED_MODEL,
    RESOURCE_TYPE_ASSESSMENT,
    RESOURCE_TYPE_REVIEW_QUEUE,
    RESOURCE_TYPE_SCORER,
    RESOURCE_TYPE_SCORER_VERSION,
)


def validate_can_delete_experiment():
    """DeleteExperiment and RestoreExperiment: delete on the experiment AND on what it contains.

    Each child tier carries ``delete`` with the experiment as fallback, so a caller holding no child
    grant is judged exactly as master judges them. A caller who does hold one is judged by it: tier
    override means the narrower grant decides, so ``(run, EDIT)`` -- which cannot delete runs --
    withholds the cascade even from an experiment MANAGE holder. That is the intended reading of a
    child grant taking priority, not an accident of it.

    Master pairs Restore with Delete under ``can_delete`` (both map to this validator), so restore
    keeps the same requirement rather than being split off.
    """
    experiment_id = _get_request_param("experiment_id")
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "delete"),
            *(
                Requirement(tier, "*", "delete", fallback_if_no_grant=(experiment,))
                for tier in _EXPERIMENT_CASCADE_TIERS
            ),
        ],
    )


def validate_can_manage_experiment():
    return _get_permission_from_experiment_id().can_manage


def validate_can_read_experiment_artifact_proxy():
    return _authorize_flask_artifact_proxy("read")


def validate_can_update_experiment_artifact_proxy():
    return _authorize_flask_artifact_proxy("update")


def validate_can_delete_experiment_artifact_proxy():
    return _authorize_flask_artifact_proxy("manage")


# Runs
def validate_can_read_run():
    return _authorize_run("read")


def _require_stored_name_spelling(requested_name: str, stored_name: str) -> None:
    # Renames and deletes sweep grants by the requested name after the handler runs, when the row
    # can no longer be fetched. A case variant would miss the grants on the stored spelling and
    # leave them for whatever is created under that name next.
    if requested_name != stored_name:
        raise MlflowException.invalid_parameter_value(
            f"Use the exact name {stored_name!r} to rename or delete it, not {requested_name!r}."
        )


def _stored_registered_model_name(name: str) -> str:
    # See ``_registry_name_permission``: grants are keyed on the stored spelling of the name.
    if not name:
        return name
    rm = _fetch_or_none(_get_model_registry_store().get_registered_model, name)
    return rm.name if rm is not None else name


def _fetch_or_none(fetch: "Callable[[str], Any]", resource_id: str) -> Any | None:
    # None when the resource does not exist; any other store failure is re-raised, because
    # reporting an outage as "permission denied" sends operators after the wrong fault.
    try:
        return fetch(resource_id)
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return None
        raise


def _run_requirement(
    run_id: str, action: str
) -> "tuple[tuple[str, str], list[Requirement]] | None":
    # A missing run denies rather than 404ing, so the response is not an oracle for which
    # run ids exist -- master applies the same reasoning to logged models.
    run = _fetch_or_none(_get_tracking_store().get_run, run_id)
    if run is None:
        return None
    experiment = (RESOURCE_TYPE_EXPERIMENT, run.info.experiment_id)
    return experiment, [
        Requirement(RESOURCE_TYPE_EXPERIMENT, run.info.experiment_id, "read"),
        Requirement(RESOURCE_TYPE_RUN, "*", action, fallback_if_no_grant=(experiment,)),
    ]


def _authorize_run_id_as(username: str, run_id: str, action: str) -> bool:
    resolved = _run_requirement(run_id, action)
    if resolved is None:
        return False
    anchor, requirements = resolved
    return authorize(username, anchor, requirements)


def _authorize_run_id(run_id: str, action: str) -> bool:
    return _authorize_run_id_as(authenticate_request().username, run_id, action)


def _authorize_run(action: str) -> bool:
    return _authorize_run_id(_get_request_param("run_id"), action)


def validate_can_update_run():
    return _authorize_run("update")


def _authorize_create_in_experiment_as(
    username: str,
    experiment_id: str,
    created_type: str,
    extra: "Sequence[Requirement]" = (),
) -> bool:
    # Takes the username explicitly for the FastAPI validators, which are handed one rather
    # than running inside a Flask request context.
    #
    # ``extra`` carries a veto for a type the request writes ALONGSIDE the created one, which a
    # create otherwise never mentions. Kept here rather than inlined at the call site so this
    # stays the single definition of what a create in an experiment requires.
    return authorize(
        username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
            Requirement(created_type, "*", ACTION_NOT_DENIED),
            *extra,
        ],
    )


def _authorize_create_in_experiment(
    experiment_id: str, created_type: str, extra: "Sequence[Requirement]" = ()
) -> bool:
    return _authorize_create_in_experiment_as(
        authenticate_request().username, experiment_id, created_type, extra
    )


def validate_can_create_run():
    return _authorize_create_in_experiment(_get_request_param("experiment_id"), RESOURCE_TYPE_RUN)


def _validate_can_update_run_and_models(model_ids: set[str]) -> bool:
    """UPDATE on the run AND on every logged model the metrics target.

    Without the second half, a caller with UPDATE on their own run could inject metrics
    onto another user's logged models. A logged model resolves to its OWN experiment, since
    a metric may target a model in a different one, so each contributes its own requirement
    and its own fallback -- all resolved from one grants query.

    A nonexistent model_id denies uniformly, so the response cannot be used as an oracle
    for which model ids exist.
    """
    resolved = _run_requirement(_get_request_param("run_id"), "update")
    if resolved is None:
        return False
    anchor, requirements = resolved
    for model_id in sorted(model_ids):
        model = _fetch_or_none(_get_tracking_store().get_logged_model, model_id)
        if model is None:
            return False
        model_experiment = (RESOURCE_TYPE_EXPERIMENT, model.experiment_id)
        requirements.append(Requirement(RESOURCE_TYPE_EXPERIMENT, model.experiment_id, "read"))
        requirements.append(
            Requirement(
                RESOURCE_TYPE_LOGGED_MODEL,
                "*",
                "update",
                fallback_if_no_grant=(model_experiment,),
            )
        )
    return authorize(authenticate_request().username, anchor, requirements)


def validate_can_log_metric():
    # LogMetric can optionally write the metric to a logged model via model_id. Parse
    # through the proto so the camelCase `modelId` alias is covered. Only the LogMetric
    # shape is parsed so fields the endpoint ignores never affect authorization.
    msg = _get_request_message(LogMetric())
    model_ids = {msg.model_id} if msg.model_id else set()
    return _validate_can_update_run_and_models(model_ids)


def validate_can_log_batch():
    # LogBatch can optionally write metrics to logged models via per-metric model_id.
    # Parse through the proto (covers the camelCase `modelId` alias on nested metrics).
    msg = _get_request_message(LogBatch())
    model_ids = {m.model_id for m in msg.metrics if m.model_id}
    return _validate_can_update_run_and_models(model_ids)


def validate_can_log_inputs():
    msg = _get_request_message(LogInputs())
    return _validate_can_update_run_and_models({m.model_id for m in msg.models if m.model_id})


def validate_can_log_outputs():
    msg = _get_request_message(LogOutputs())
    return _validate_can_update_run_and_models({m.model_id for m in msg.models if m.model_id})


def validate_can_delete_run():
    return _authorize_run("delete")


def validate_can_manage_run():
    return _authorize_run("manage")


# Prompt optimization jobs
def validate_can_read_prompt_optimization_job():
    return _get_permission_from_prompt_optimization_job_id().can_read


def _authorize_prompt_optimization_job(action: str) -> bool:
    experiment_id = _prompt_optimization_job_experiment_id()
    if experiment_id is None:
        return False
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, action),
            Requirement(RESOURCE_TYPE_RUN, "*", ACTION_NOT_DENIED),
        ],
    )


def validate_can_update_prompt_optimization_job():
    return _authorize_prompt_optimization_job("update")


def validate_can_delete_prompt_optimization_job():
    return _authorize_prompt_optimization_job("delete")


# Logged models
def validate_can_read_logged_model():
    return _authorize_logged_model("read")


def validate_can_update_logged_model():
    return _authorize_logged_model("update")


def validate_can_delete_logged_model():
    return _authorize_logged_model("delete")


def validate_can_manage_logged_model():
    return _authorize_logged_model("manage")


def validate_can_update_run_or_logged_model():
    # The presigned upload endpoint accepts exactly one of run_id / model_id. The
    # handler enforces this with a 400, but this validator runs first — without the
    # same check here, a malformed request carrying both IDs would resolve the
    # model's permission and could surface 403/404 instead of the documented 400.
    # Mirror the check before looking up either resource. Parse through the proto,
    # exactly as the handler does, so the camelCase `runId` / `modelId` aliases the
    # handler accepts are authorized against the same IDs it will act on.
    msg = _get_request_message(CreatePresignedUploadUrl())
    if bool(msg.run_id) == bool(msg.model_id):
        raise MlflowException(
            "Exactly one of run_id and model_id must be provided.",
            error_code=INVALID_PARAMETER_VALUE,
        )
    if msg.model_id:
        return _authorize_logged_model_id(msg.model_id, "update")
    return _authorize_run_id(msg.run_id, "update")


# Registered models
def validate_can_read_registered_model():
    return _get_permission_from_registered_model_name().can_read


def validate_can_update_registered_model():
    return _get_permission_from_registered_model_name().can_update


def validate_can_delete_registered_model():
    return _get_permission_from_registered_model_name().can_delete


def validate_can_manage_registered_model():
    return _get_permission_from_registered_model_name().can_manage


# Prompts
def validate_can_read_prompt():
    return _get_permission_from_prompt_name().can_read


def validate_can_update_prompt():
    return _get_permission_from_prompt_name().can_update


def validate_can_delete_prompt():
    return _get_permission_from_prompt_name().can_delete


def validate_can_manage_prompt():
    return _get_permission_from_prompt_name().can_manage


def _request_targets_prompt() -> bool:
    """Classify a shared registered-model request as targeting a prompt.

    Reads the ``mlflow.prompt.is_prompt`` tag from the **persisted** entity, not
    the request body — trusting the body would let a caller with
    ``(prompt, foo, MANAGE)`` spoof the tag on a non-CREATE registered-model
    route and escalate. Missing names and ``RESOURCE_DOES_NOT_EXIST`` fall
    through to the registered-model path; other errors propagate so a broken
    registry doesn't silently flip the auth namespace.
    """
    name = _request_params().get("name")
    if not name:
        return False
    try:
        rm = _get_model_registry_store().get_registered_model(name)
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise
    return rm._is_prompt()


def _validate_can_read_registered_model_or_prompt():
    return _get_permission_from_registered_model_or_prompt_name().can_read


def _validate_can_update_registered_model_or_prompt():
    return _get_permission_from_registered_model_or_prompt_name().can_update


def _reject_wildcard_model_name(name: str) -> None:
    # Model and prompt grants are keyed by name, so "*" would become a wildcard grant.
    if name == "*":
        raise MlflowException.invalid_parameter_value(
            "'*' is reserved for wildcard permission grants and cannot be used as a "
            "registered model or prompt name."
        )


def validate_can_rename_registered_model() -> bool:
    if not _validate_can_update_registered_model_or_prompt():
        return False
    _enforce_rename_name_rules()
    return True


def _enforce_rename_name_rules() -> None:
    if target := _registered_model_or_prompt_target():
        _require_stored_name_spelling(_get_request_param("name"), target[1])
    request_message = _get_request_message(RenameRegisteredModel())
    _reject_wildcard_model_name(request_message.new_name)
    _reject_rename_with_named_role_grants(request_message.name, request_message.new_name)
    _reject_rename_onto_per_user_grants(request_message.name, request_message.new_name)


def _caller_can_manage_roles() -> bool:
    if sender_is_admin():
        return True
    workspace = _request_auth_workspace()
    return workspace is not None and _is_workspace_admin(
        store.get_user(authenticate_request().username).id, workspace
    )


def _list_named_role_grants_on_names(names: tuple[str, ...]) -> list[NamedRoleGrant]:
    # Model and prompt grants are keyed by name, and renames and deletes only rewrite or sweep
    # per-user grants, so an admin-created role's exact-name grant would be left pointing at
    # whatever model or prompt holds the name next. A case-insensitive auth database also returns
    # grants on other spellings, but grants match by exact spelling (``permissions.matches``).
    return [
        g
        for g in store.list_named_role_grants_for_resource(
            (RESOURCE_TYPE_REGISTERED_MODEL, RESOURCE_TYPE_PROMPT), names
        )
        if g.resource_pattern in names
    ]


def _named_role_grants_error_details(grants: list[NamedRoleGrant]) -> str:
    # Only callers who can manage roles can act on these grants, so only they get the details.
    if not _caller_can_manage_roles():
        return ""
    listed = ", ".join(
        f"role '{g.role_name}' has {g.permission} on {g.resource_type} '{g.resource_pattern}'"
        for g in grants
    )
    return f" ({listed})"


def _reject_rename_with_named_role_grants(name: str, new_name: str) -> None:
    # A grant on the old name would stop applying (lifting a DENY), and one on the new name
    # would start applying to the renamed model.
    if grants := _list_named_role_grants_on_names((name, new_name)):
        raise MlflowException.invalid_parameter_value(
            f"Cannot rename '{name}' to '{new_name}' because role grants reference these names "
            f"by exact name{_named_role_grants_error_details(grants)}. Renaming would change "
            "which model or prompt those grants apply to. An admin must update or remove these "
            "role grants before the rename."
        )


def _reject_delete_with_named_role_grants(name: str) -> None:
    # A grant that allows access would outlive the deleted model and apply to the next one
    # created with the name. Unlike rename, delete moves no model out from under a grant, so a
    # leftover DENY only fails closed and does not block.
    grants = [
        g
        for g in _list_named_role_grants_on_names((name,))
        if not get_permission(g.permission).denied
    ]
    if grants:
        # Removing the grants also removes any delete permission the caller got from them.
        hint = (
            ""
            if _caller_can_manage_roles()
            else " If these role grants are what let you delete it, ask an admin to delete it."
        )
        raise MlflowException.invalid_parameter_value(
            f"Cannot delete '{name}' because role grants reference it by exact name"
            f"{_named_role_grants_error_details(grants)}. Those grants would apply to the next "
            "model or prompt created with this name. An admin must update or remove these role "
            f"grants before the delete.{hint}"
        )


def _reject_rename_onto_per_user_grants(name: str, new_name: str) -> None:
    # A rename moves per-user grants from the old name to the new one. Grants already on the new
    # name would start applying to the renamed model, and a user holding grants on both names
    # would hit the unique constraint after the registry rename has committed. If another model
    # or prompt already has the new name, the registry rejects the rename, so skip the check. A
    # case-only rename on a case-insensitive registry finds the model itself, so it is checked.
    if not new_name.strip() or new_name == name:
        return
    existing = _fetch_or_none(_get_model_registry_store().get_registered_model, new_name)
    if existing is not None and existing.name != name:
        return
    # A case-insensitive auth database also returns grants on other spellings. Grants match by
    # exact spelling (``permissions.matches``), so only the old name's own grants move with it.
    grants = [
        g
        for g in store.list_per_user_grants_for_resource(
            (RESOURCE_TYPE_REGISTERED_MODEL, RESOURCE_TYPE_PROMPT), (new_name,)
        )
        if g.resource_pattern != name
    ]
    if not grants:
        return
    details = ""
    if _caller_can_manage_roles():
        listed = ", ".join(
            f"user '{g.username}' has {g.permission} on {g.resource_type} '{g.resource_pattern}'"
            for g in grants
        )
        details = f" ({listed})"
    raise MlflowException.invalid_parameter_value(
        f"Cannot rename '{name}' to '{new_name}' because users already have permissions on "
        f"'{new_name}'{details}. They would start applying to the renamed model or prompt. An "
        "admin must remove these permissions before the rename."
    )


def _validate_can_delete_registered_model_or_prompt():
    return _get_permission_from_registered_model_or_prompt_name().can_delete


def _alias_version_requirement_met() -> bool:
    target = _registered_model_or_prompt_target()
    if target is None:
        return False
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    container = (container_type, name)
    return authorize(
        authenticate_request().username,
        container,
        [Requirement(version_type, "*", "read", fallback_if_no_grant=(container,))],
    )


def validate_can_set_model_or_prompt_version_alias() -> bool:
    return _validate_can_update_registered_model_or_prompt() and _alias_version_requirement_met()


def validate_can_delete_model_or_prompt_version_alias() -> bool:
    return _validate_can_delete_registered_model_or_prompt() and _alias_version_requirement_met()


def _authorize_version_action(action: str) -> bool:
    target = _registered_model_or_prompt_target()
    if target is None:
        return False
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    container = (container_type, name)
    return authorize(
        authenticate_request().username,
        container,
        [
            Requirement(container_type, name, "read"),
            Requirement(version_type, "*", action, fallback_if_no_grant=(container,)),
        ],
    )


def validate_can_delete_registered_model_or_prompt_cascade():
    """DeleteRegisteredModel destroys every version of the model (an ORM delete), so the version
    tier carries ``delete`` with the parent as fallback. Not shared with the alias routes, which
    mutate the parent's alias map and destroy no version.
    """
    target = _registered_model_or_prompt_target()
    if target is None:
        return False
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    container = (container_type, name)
    if not authorize(
        authenticate_request().username,
        container,
        [
            Requirement(container_type, name, "delete"),
            Requirement(version_type, "*", "delete", fallback_if_no_grant=(container,)),
        ],
    ):
        return False
    # Checked after authorization so the error cannot reveal the stored name to a denied caller.
    _require_stored_name_spelling(_get_request_param("name"), name)
    _reject_delete_with_named_role_grants(name)
    return True


def _filter_selects_attribute(
    filter_string: str, parser: "Callable[[str], Any]", attribute: str
) -> bool:
    if not filter_string:
        return False
    try:
        parsed = parser(filter_string)
    except Exception:
        return True
    return any(c.get("type") == "attribute" and c.get("key") == attribute for c in parsed)


def _run_tier_not_denied_in_workspace(username: str) -> bool:
    # The run tier is wildcard grain only, so one key decides the request -- there is no per-run
    # grant to resolve, and a cross-parent search has no parent to read a workspace from.
    return authorize(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [Requirement(RESOURCE_TYPE_RUN, "*", ACTION_NOT_DENIED)],
    )


def _model_version_filter_selects_run(filter_string: str) -> bool:
    from mlflow.utils.search_utils import SearchModelVersionUtils

    return _filter_selects_attribute(
        filter_string, SearchModelVersionUtils.parse_search_filter, "run_id"
    )


def _logged_model_filter_selects_run(filter_string: str) -> bool:
    from mlflow.utils.search_utils import SearchLoggedModelsUtils

    return _filter_selects_attribute(
        filter_string, SearchLoggedModelsUtils.parse_search_filter, "source_run_id"
    )


def _issue_filter_selects_run(filter_string: str) -> bool:
    from mlflow.utils.search_utils import SearchIssuesUtils

    return _filter_selects_attribute(
        filter_string, SearchIssuesUtils.parse_search_filter, "source_run_id"
    )


def validate_can_search_logged_models():
    """The rows are filtered after the fact, so this gates only what redaction cannot hide."""
    filter_string = _get_request_message(SearchLoggedModels()).filter
    if not _logged_model_filter_selects_run(filter_string):
        return True
    return _run_tier_not_denied_in_workspace(authenticate_request().username)


def validate_can_search_model_versions():
    """The rows are filtered after the fact, so this gates only what redaction cannot hide."""
    # Read it the way the handler does: this route accepts both GET query args and a POST body.
    filter_string = _get_request_message(SearchModelVersions()).filter
    if not _model_version_filter_selects_run(filter_string):
        return True
    return _run_tier_not_denied_in_workspace(authenticate_request().username)


# The handler drops this `secret_id`, so gating it would refuse an unfiltered listing; the coverage
# test fails if it is ever wired.
_GATEWAY_SECRET_SELECTOR_INERT_ROUTES = ("_list_gateway_endpoints",)


def _gateway_secret_selector_not_denied(message) -> bool:
    secret_id = message.secret_id
    if not secret_id:
        return True
    return authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [Requirement(RESOURCE_TYPE_GATEWAY_SECRET, secret_id, ACTION_NOT_DENIED)],
    )


def validate_can_list_gateway_model_definitions():
    return _gateway_secret_selector_not_denied(_get_request_message(ListGatewayModelDefinitions()))


def validate_can_read_model_or_prompt_version():
    target = _registered_model_or_prompt_target()
    if target is None:
        return False
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    return authorize(
        authenticate_request().username,
        (container_type, name),
        [
            Requirement(container_type, name, "read"),
            Requirement(version_type, "*", ACTION_NOT_DENIED),
        ],
    )


def validate_can_update_model_or_prompt_version():
    return _authorize_version_action("update")


def validate_can_delete_model_or_prompt_version():
    return _authorize_version_action("delete")


def _validate_can_manage_registered_model_or_prompt():
    return _get_permission_from_registered_model_or_prompt_name().can_manage


def _registered_model_or_prompt_target() -> "tuple[str, str] | None":
    name = _get_request_param("name")
    rm = _fetch_or_none(_get_model_registry_store().get_registered_model, name)
    if rm is None:
        return None
    return (RESOURCE_TYPE_PROMPT if rm._is_prompt() else RESOURCE_TYPE_REGISTERED_MODEL), rm.name


def _authorize_create_version(target: "tuple[str, str]") -> bool:
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    return authorize(
        authenticate_request().username,
        (container_type, name),
        [
            Requirement(container_type, name, "update"),
            Requirement(version_type, "*", ACTION_NOT_DENIED),
        ],
    )


def _model_id_from_source_uri(source: str) -> str | None:
    if not source or urllib.parse.urlparse(source).scheme != "models":
        return None
    try:
        return _parse_model_uri(source).model_id
    except Exception:
        return None


def _can_read_model_version_source(
    get_permission: Callable[[str], Permission], source_id: str
) -> bool:
    # Deny a nonexistent source id uniformly (403 rather than 404) so the response cannot
    # be used as an oracle for which run/model ids exist.
    try:
        return get_permission(source_id).can_read
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise


def _version_type_asserted_against_parent(msg, container_type: str) -> "str | None":
    asserted = _prompt_marker_in_tags(msg.tags)
    if asserted is None:
        return None
    asserted_type = (
        RESOURCE_TYPE_PROMPT_VERSION if asserted else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    parent_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    return None if asserted_type == parent_type else asserted_type


def validate_can_create_model_version():
    target = _registered_model_or_prompt_target()
    if target is None or not _authorize_create_version(target):
        return False
    msg = _get_request_message(CreateModelVersion())
    # Before the source branches: a marker disagreeing with the parent means the OTHER version tier
    # governs the row that gets created, so it vetoes too.
    asserted_type = _version_type_asserted_against_parent(msg, target[0])
    if asserted_type is not None and not authorize(
        authenticate_request().username,
        target,
        [Requirement(asserted_type, "*", ACTION_NOT_DENIED)],
    ):
        return False
    if is_models_uri(msg.source):
        parsed_source = _parse_model_uri(msg.source)
        if parsed_source.name is not None:
            # A registered model is itself the artifact access boundary. The copied version's
            # lineage IDs are metadata and do not require separate run/logged-model access.
            return _can_read_model_version_source(
                _get_registered_model_or_prompt_permission, parsed_source.name
            )
    # Presence of run_id/model_id means the version is anchored to that source, so require
    # READ on it. Guard on presence (not truthiness): an explicitly-supplied empty id is
    # denied here rather than being allowed to slip past the guard as if it were absent.
    if msg.HasField("run_id") and not (msg.run_id and _authorize_run_id(msg.run_id, "read")):
        return False
    if msg.HasField("model_id") and not (
        msg.model_id and _authorize_logged_model_id(msg.model_id, "read")
    ):
        return False
    source_model_id = _model_id_from_source_uri(msg.source)
    if source_model_id and not _authorize_logged_model_id(source_model_id, "read"):
        return False
    # With only a model_id, the store records that model's source run on the version. Require READ
    # on that run if it, and not the model, is what would make the source downloadable.
    if msg.model_id and not msg.run_id and not is_models_uri(msg.source):
        store = _get_tracking_store()
        model = store.get_logged_model(msg.model_id)
        run = _fetch_or_none(store.get_run, model.source_run_id) if model.source_run_id else None
        if (
            model.source_run_id
            and not _is_uri_within_artifact_root(msg.source, model.artifact_location)
            and _locate_in_run(model.source_run_id, run, msg.source)
        ):
            return _authorize_run_id(model.source_run_id, "read")
    return True


def _is_uri_within_artifact_root(uri: str, root: str) -> bool:
    if is_local_uri(uri) != is_local_uri(root):
        return False
    if is_local_uri(uri):
        path = pathlib.Path(local_file_uri_to_path(uri)).resolve()
        return path.is_relative_to(pathlib.Path(local_file_uri_to_path(root)).resolve())
    parsed = urllib.parse.urlsplit(uri)
    parsed_root = urllib.parse.urlsplit(root)
    host = parsed.netloc
    root_host = parsed_root.netloc
    if _is_mlflow_artifact_source(uri):
        # A bucket name is literal, but the host of an artifact server ignores case.
        host = host.lower()
        root_host = root_host.lower()
    # Object keys are literal, also behind an artifact server: `%31` and `1` name different
    # objects, so compare undecoded paths.
    root_path = parsed_root.path.rstrip("/")
    return (
        bool(root_path)
        and (parsed.scheme, host) == (parsed_root.scheme, root_host)
        and f"{parsed.path}/".startswith(f"{root_path}/")
        and ".." not in _iteratively_unquote(parsed.path).split("/")
    )


def _locate_in_run(run_id: str, run, uri: str, presigned: bool = False):
    """
    The location `uri` names and the logged model holding it, if any. None when that is outside both
    `run`'s artifact root and the logged models the run produced in its own experiment. `run` is
    None if it was permanently deleted, and then any logged model naming it as its source counts.
    """
    store = _get_tracking_store()
    if run and RunsArtifactRepository.is_runs_uri(uri):
        source_run_id, path = RunsArtifactRepository.parse_runs_uri(uri)
        if source_run_id != run_id or urllib.parse.urlsplit(uri).netloc:
            return None
        # Signing decodes this path, while the byte stream reads it as written.
        path = validate_path_is_safe(path or "") if presigned else path or ""
        uri = append_to_uri_path(run.info.artifact_uri, path)
    if run and _is_uri_within_artifact_root(uri, run.info.artifact_uri):
        return uri, None
    # The server puts the model ID in every logged model's artifact location.
    get_model = functools.partial(store.get_logged_model, allow_deleted=True)
    for model_id in re.findall(r"m-[0-9a-f]{32}", _iteratively_unquote(uri)):
        model = _fetch_or_none(get_model, model_id)
        if (
            model
            and model.source_run_id == run_id
            and (run is None or model.experiment_id == run.info.experiment_id)
            and _is_uri_within_artifact_root(uri, model.artifact_location)
        ):
            return uri, model
    return None


def _authorized_model_version_uri(name: str, version: str, presigned: bool) -> str | None:
    """
    The location to serve for a model version, or None unless it is inside the artifact root of the
    run or logged model recorded on the version. Everything comes from one read of the version, so a
    concurrent rename cannot swap in another version's location.
    """
    store = _get_tracking_store()
    mv, source = _get_model_registry_store()._get_model_version_and_location(name, version)
    if not source:
        return None

    source_model_id = _model_id_from_source_uri(mv.source)
    if model_id := source_model_id or mv.model_id:
        get_model = functools.partial(store.get_logged_model, allow_deleted=True)
        if model := _fetch_or_none(get_model, model_id):
            uri = model.artifact_location if source_model_id else source
            if _is_uri_within_artifact_root(uri, model.artifact_location):
                # Registering a version with this source and model requires READ on the model.
                return uri
    if source_model_id or not mv.run_id:
        return None

    run = _fetch_or_none(store.get_run, mv.run_id)
    if (located := _locate_in_run(mv.run_id, run, source, presigned)) is None:
        return None
    uri, model = located
    if RunsArtifactRepository.is_runs_uri(source):
        # The handler checks the host of a `runs:/` source only when it resolves the source itself.
        validate_artifact_uri_host(uri)
    if model is None and (presigned or not RunsArtifactRepository.is_runs_uri(source)):
        return uri

    # READ on a run doesn't cover its logged models, so a denial of logged models still applies.
    experiment_id = model.experiment_id if model else run.info.experiment_id
    not_denied = authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [Requirement(RESOURCE_TYPE_LOGGED_MODEL, "*", ACTION_NOT_DENIED)],
    )
    if model:
        return uri if not_denied else None
    # The byte stream of a `runs:/` source reads the run's folder, checked above, and the logged
    # models that run produced in its experiment. Without those, only the folder is left.
    return source if not_denied else uri


def _create_not_denied(username: str, created_type: str, resource_id: str = "*") -> bool:
    return authorize(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [Requirement(created_type, resource_id or "*", ACTION_NOT_DENIED)],
    )


def _workspace_create_not_denied(created_type: str, resource_id: str = "*") -> bool:
    return _create_not_denied(authenticate_request().username, created_type, resource_id)


def validate_can_create_experiment() -> bool:
    if not (
        _user_can_create_in_workspace() and _workspace_create_not_denied(RESOURCE_TYPE_EXPERIMENT)
    ):
        return False
    if not has_request_context():
        return True
    # An experiment can be created already carrying a schedule tag.
    msg = _get_request_message(CreateExperiment())
    return all(_can_write_issue_detection_tag(tag.key, tag.value) for tag in msg.tags)


# Resource types the demo generators create in the request workspace besides the experiment
# and the named prompts.
_DEMO_GENERATED_SUB_RESOURCE_TYPES = (
    RESOURCE_TYPE_PROMPT_VERSION,
    RESOURCE_TYPE_RUN,
    RESOURCE_TYPE_TRACE,
    RESOURCE_TYPE_ASSESSMENT,
    RESOURCE_TYPE_SCORER,
    RESOURCE_TYPE_SCORER_VERSION,
    RESOURCE_TYPE_REVIEW_QUEUE,
)


def _can_modify_existing_demo(username: str) -> bool:
    # Lazy: importing `mlflow.demo` loads every demo generator.
    from mlflow.demo.base import DEMO_EXPERIMENT_NAME
    from mlflow.demo.data import DEMO_PROMPTS

    # A refresh deletes and rewrites the data in an existing demo experiment, and deletes and
    # re-registers any existing demo prompt (even when the experiment is gone), so it needs
    # the same rights as doing that directly. Restoring a deleted experiment takes `can_delete`.
    if experiment := _get_tracking_store().get_experiment_by_name(DEMO_EXPERIMENT_NAME):
        permission = _get_experiment_permission(experiment.experiment_id, username)
        if experiment.lifecycle_stage == LifecycleStage.DELETED:
            if not permission.can_delete:
                return False
        elif not permission.can_update:
            return False
    registry_store = _get_model_registry_store()
    for prompt_def in DEMO_PROMPTS:
        prompt = _fetch_or_none(registry_store.get_registered_model, prompt_def.name)
        if prompt is None:
            continue
        permission = _get_role_permission_or_default(
            _role_permission_for_known_workspace(
                username, "prompt", prompt.name, getattr(prompt, "workspace", None)
            )
        )
        if not permission.can_delete:
            return False
    return True


def _can_generate_demo_skills(username: str) -> bool:
    from mlflow.demo.generators.skills import DEMO_SKILLS

    for demo in DEMO_SKILLS:
        if not validate_can_create_skill(username, demo.organization, demo.name):
            return False
        key = _format_skill_registry_resource_key(demo.organization, demo.name)
        skill = _fetch_or_none(_get_skill_for_auth, key)
        if skill is not None and skill.description == demo.description:
            permission = _get_role_permission_or_default(
                _role_permission_for_known_workspace(
                    username, RESOURCE_TYPE_SKILL, key, skill.workspace
                )
            )
            if not permission.can_manage:
                return False
    return True


def _can_generate_demo_mcp_servers(username: str) -> bool:
    from mlflow.demo.generators.mcp_servers import DEMO_MCP_SERVERS

    tracking_store = _get_tracking_store()
    for demo in DEMO_MCP_SERVERS:
        if not _mcp_auto_create_not_denied(username, demo.name):
            return False
        # Publishing a deprecated sample includes an update after creating its version.
        if any(
            version.status == MCPStatus.DEPRECATED for version in demo.versions
        ) and not authorize(
            username,
            (RESOURCE_TYPE_WORKSPACE, "*"),
            [
                Requirement(
                    RESOURCE_TYPE_MCP_SERVER_VERSION,
                    "*",
                    "update",
                    fallback_if_no_grant=(
                        Requirement(RESOURCE_TYPE_WORKSPACE, "*", ACTION_NOT_DENIED),
                    ),
                )
            ],
        ):
            return False

        server = _fetch_or_none(tracking_store.get_mcp_server, demo.name)
        if server is not None and server.description == demo.description:
            permission = _get_role_permission_or_default(
                _role_permission_for_known_workspace(
                    username, RESOURCE_TYPE_MCP_SERVER, server.name, server.workspace
                )
            )
            # Refresh may demote active versions before deleting the server. Delete also
            # implies update on both tiers.
            if not permission.can_delete or not _mcp_server_version_action_allowed(
                username, server.name, "delete"
            ):
                return False
    return True


def validate_can_generate_demo() -> bool:
    # Lazy: importing `mlflow.demo` loads every demo generator.
    from mlflow.demo.base import DemoFeature
    from mlflow.demo.data import DEMO_PROMPTS

    features = (
        (request.get_json(silent=True) or {}).get("features") if has_request_context() else None
    )
    username = authenticate_request().username

    # Demo generation creates an experiment, prompts and their data in the request workspace
    # with server privileges, so it takes the same create checks as creating each one directly.
    return (
        _user_can_create_in_workspace()
        and _workspace_create_not_denied(RESOURCE_TYPE_EXPERIMENT)
        and all(
            _workspace_create_not_denied(RESOURCE_TYPE_PROMPT, prompt_def.name)
            for prompt_def in DEMO_PROMPTS
        )
        and all(
            _workspace_create_not_denied(resource_type)
            for resource_type in _DEMO_GENERATED_SUB_RESOURCE_TYPES
        )
        and _can_modify_existing_demo(username)
        and (
            (features is not None and DemoFeature.SKILLS not in features)
            or _can_generate_demo_skills(username)
        )
        and (
            (features is not None and DemoFeature.MCP_SERVERS not in features)
            or _can_generate_demo_mcp_servers(username)
        )
    )


def validate_can_create_registered_model() -> bool:
    """The created type's veto, on whichever family the request is creating.

    The route is shared: a prompt IS a registered model carrying `mlflow.prompt.is_prompt`. Unlike
    every other shared route -- where `_request_targets_prompt` reads the tag from the PERSISTED
    entity because a body could contradict it -- CREATE has no persisted entity to contradict, and
    the request's `tags` are the very tags the handler will store. So here the body is the truth
    about what will exist, and the veto applies to that family alone rather than to both.

    Note this authorizes the create only. `mlflow.prompt.is_prompt` stays an ordinary tag that
    set-tag and delete-tag can change afterwards, moving an object between families; guarding that
    belongs to the registry store and is out of scope here.
    """
    # The container check first: it needs no request body, and keeping it ahead of the parse
    # preserves the short-circuit callers rely on.
    if not _user_can_create_in_workspace():
        return False
    if not has_request_context():
        # No body to classify from (a non-HTTP caller), so fall back to demanding both families --
        # strictly narrower than either alone, never wider.
        return _workspace_create_not_denied(
            RESOURCE_TYPE_REGISTERED_MODEL
        ) and _workspace_create_not_denied(RESOURCE_TYPE_PROMPT)
    msg = _get_request_message(CreateRegisteredModel())
    _reject_wildcard_model_name(msg.name)
    created_type = (
        RESOURCE_TYPE_PROMPT if _entity_is_prompt(msg) else RESOURCE_TYPE_REGISTERED_MODEL
    )
    return _workspace_create_not_denied(created_type, msg.name)


def validate_can_create_mcp_server(username: str, name: str = "*") -> bool:
    return _can_create_in_workspace(username) and _create_not_denied(
        username, RESOURCE_TYPE_MCP_SERVER, name
    )


def validate_can_create_skill(username: str, organization: str = "", name: str = "*") -> bool:
    return _can_create_in_workspace(username) and _create_not_denied(
        username, RESOURCE_TYPE_SKILL, _format_skill_registry_resource_key(organization, name)
    )


def _can_view_workspace(username: str | None, workspace_name: str | None) -> bool:
    if username is None or workspace_name is None:
        return False
    if _user_inherits_default_workspace_grant(workspace_name):
        return True
    return workspace_name in store.list_accessible_workspace_names(username)


def validate_can_view_workspace() -> bool:
    if not MLFLOW_ENABLE_WORKSPACES.get():
        return True

    username = authenticate_request().username
    workspace_name = request.view_args.get("workspace_name") if request.view_args else None
    return _can_view_workspace(username, workspace_name)


def validate_can_view_request_workspace() -> bool:
    """
    Like ``validate_can_view_workspace``, but for routes whose data is scoped by the
    request workspace (the ``X-MLFLOW-WORKSPACE`` header) instead of a path parameter,
    such as gateway budget policies and spend windows.
    """
    if not MLFLOW_ENABLE_WORKSPACES.get():
        # Without workspaces, budget policies are server-global, so reads stay open.
        return True

    username = authenticate_request().username
    # Resolved from the X-MLFLOW-WORKSPACE header before Flask validators run.
    workspace_name = workspace_context.get_request_workspace()
    return _can_view_workspace(username, workspace_name)


# Scorers
def _scorer_experiment_not_denied(experiment_id: str, name: str) -> Requirement:
    # The scorer tier decides the level, but a DENY on its experiment still vetoes, as it does
    # for the scorer listing and the experiment's runs and traces. With no experiment grant, the
    # scorer grant answers, so a DENY default_permission does not override it.
    return Requirement(
        RESOURCE_TYPE_EXPERIMENT,
        experiment_id,
        ACTION_NOT_DENIED,
        fallback_if_no_grant=((RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, name)),),
    )


def _scorer_version_not_denied() -> bool:
    experiment_id = _get_request_param("experiment_id")
    name = _get_request_param("name")
    scorer = (RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, name))
    return authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [
            _scorer_experiment_not_denied(experiment_id, name),
            Requirement(
                RESOURCE_TYPE_SCORER_VERSION,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(scorer,),
            ),
        ],
    )


def validate_can_read_scorer():
    return _get_permission_from_scorer_name().can_read and _scorer_version_not_denied()


def validate_can_update_scorer():
    experiment_id = _get_request_param("experiment_id")
    name = _get_request_param("name")
    return _get_permission_from_scorer_name().can_update and authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [_scorer_experiment_not_denied(experiment_id, name)],
    )


def validate_can_update_scorer_tags():
    _get_scorer_tag_update()
    return validate_can_update_scorer()


def _scorer_version_delete_allowed() -> bool:
    experiment_id = _get_request_param("experiment_id")
    name = _get_request_param("name")
    scorer = (RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, name))
    return authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [
            _scorer_experiment_not_denied(experiment_id, name),
            Requirement(
                RESOURCE_TYPE_SCORER_VERSION,
                "*",
                "delete",
                fallback_if_no_grant=(scorer,),
            ),
        ],
    )


def validate_can_delete_scorer():
    """One route deletes either a single scorer version or the whole scorer.

    Without a ``version`` the handler removes the scorer and every version it holds, which stays
    the parent's ``delete``. With a ``version`` it removes just that one, so the parent carries
    only the read that addresses it and the ``scorer_version`` tier carries the delete -- the
    shape every other sub-resource route uses. Requiring the parent's ``delete`` in both cases
    meant a ``scorer_version`` grant could only ever subtract, never confer, so holding
    ``MANAGE`` on the versions of a scorer read-only to you could not delete one.

    The version tier is consulted either way: deleting the scorer destroys every version, so a
    ``DENY`` there still vetoes. ``version`` is read the way the handler reads it, so the gate
    cannot judge a different operation than the one performed.
    """
    permission = _get_permission_from_scorer_name()
    names_a_version = _get_request_message(DeleteScorer()).HasField("version")
    addressed = permission.can_read if names_a_version else permission.can_delete
    return addressed and _scorer_version_delete_allowed()


def validate_can_manage_scorer():
    return _get_permission_from_scorer_name().can_manage


def validate_can_manage_scorer_permission():
    return _get_permission_from_scorer_permission_request().can_manage


def _scorer_not_denied_requirements(experiment_id: str, name: str) -> "list[Requirement]":
    # Not-denied, as for registering or invoking a scorer: these checks add a veto on the
    # scorer and its versions to the experiment check, so a scorer READ grant does not stop an
    # experiment editor, but a DENY does.
    return [
        Requirement(
            RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, name), ACTION_NOT_DENIED
        ),
        Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED),
    ]


def validate_can_update_online_scoring_config():
    """Turning automatic evaluation on or off decides whether a stored scorer runs, so a DENY on
    the scorer or its versions also applies, as for registering a version.
    """
    # Parse the body as the handler does, so a double-encoded body is read the same way.
    body = _get_normalized_request_json(request)
    if not isinstance(body, dict):
        return False
    experiment_id = body.get("experiment_id")
    name = body.get("name")
    if not experiment_id or not isinstance(name, str):
        return False
    return authorize(
        authenticate_request().username,
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
            *_scorer_not_denied_requirements(experiment_id, name),
        ],
    )


def validate_can_read_online_scoring_configs():
    # Parse scorer_ids the same way the handler does (query params OR JSON body)
    # so this gate can't be bypassed by moving scorer_ids into a GET request body.
    # Omit _assert_required: an absent scorer_ids falls through to allow here and
    # is handled by the handler's own validation, rather than raising in the gate.
    request_json = _get_validated_flask_request_json(
        request, schema={"scorer_ids": [_assert_array, _assert_item_type_string]}
    )
    scorer_ids = request_json.get("scorer_ids") or []
    if not scorer_ids:
        return True
    username = authenticate_request().username
    tracking_store = _get_tracking_store()
    configs = tracking_store.get_online_scoring_configs(scorer_ids)
    # The experiment check comes first, so a caller who cannot read the experiments gets no
    # further lookups.
    if not all(
        _get_experiment_permission(config.experiment_id, username).can_read for config in configs
    ):
        return False
    # Resolve raw grant names without loading payloads or filtering soft-deleted experiments.
    # Only a scorer with no versions left may omit the scorer-tier decision.
    scorer_names = tracking_store._get_scorer_names_by_ids([c.scorer_id for c in configs])
    if scorer_names is None:
        # Preserve the old lookup for backends without the private metadata hook.
        scorer_names = {
            scorer_version.scorer_id: scorer_version.scorer_name
            for scorer_version in tracking_store.list_scorers_across_experiments(
                sorted({config.experiment_id for config in configs})
            )
        }
    return all(
        authorize(
            username,
            (RESOURCE_TYPE_EXPERIMENT, config.experiment_id),
            _scorer_not_denied_requirements(config.experiment_id, scorer_names[config.scorer_id]),
        )
        for config in configs
        if config.scorer_id in scorer_names
    )


def sender_is_admin():
    """Validate if the sender is admin"""
    username = authenticate_request().username
    return store.get_user(username).is_admin


def _allow_authenticated():
    # For routes open to any logged-in user (no tenant-scoped data), such as discovery.
    return True


def validate_is_job_owner():
    # Jobs have no experiment scope, so ownership is the boundary: the recorded
    # creator must match the caller. Missing creator or missing job -> denied.
    from mlflow.server.jobs import get_job  # clint: disable=redundant-lazy-import

    job_id = _get_request_param("job_id")
    try:
        creator = get_job(job_id).creator
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise
    return creator is not None and creator == authenticate_request().username


def _is_workspace_admin(user_id: int, workspace: str) -> bool:
    return store.is_workspace_admin(user_id, workspace)


def _request_params() -> dict[str, object]:
    """Return the request's params dict (body for POST/PATCH/DELETE, args for GET)."""
    if request.method == "GET":
        return dict(request.args)
    if request.method in ("POST", "PATCH"):
        return dict(request.get_json(silent=True) or {})
    if request.method == "DELETE":
        return dict(_get_delete_request_args())
    return {}


def _get_role_workspace_from_request() -> str | None:
    return _resolve_role_request()[0]


def _resolve_role_request() -> tuple[str | None, Role | None]:
    """
    Resolve the workspace the request is targeting for role-authorization purposes,
    along with the role identified by ``role_id`` or ``role_permission_id`` (``None``
    for a ``workspace``-only request or when the workspace resolves to ``None``).

    Requests identify a role either directly (``role_id``), indirectly via a role
    permission (``role_permission_id``), or by supplying ``workspace`` on create.
    Returns ``None`` if the referenced role/role_permission does not exist — callers
    (validators) should treat that as unauthorized rather than leaking existence via
    a 404.

    Every identifier present must agree. Handlers read whichever identifier they act
    on, so if the validator picked one by fixed priority, a request carrying e.g. a
    ``role_id`` from a workspace the caller administers plus a ``role_permission_id``
    from another workspace would be authorized against the first and mutate the
    second. Conflicts resolve to ``None`` (denied) rather than a 400 so a non-admin
    cannot probe which role or workspace a given id belongs to.

    All parameter-format checks run before any store lookup. Otherwise a malformed
    redundant parameter (e.g. a non-integer ``role_id`` next to a valid
    ``role_permission_id``) would raise a 400 only when the looked-up row exists and
    deny with ``None`` when it does not, turning the error code into an existence
    oracle.
    """
    params = _request_params()
    role_permission_id = (
        _coerce_int_param("role_permission_id", params["role_permission_id"])
        if "role_permission_id" in params
        else None
    )
    role_ids: set[int] = set()
    if "role_id" in params:
        role_ids.add(_coerce_int_param("role_id", params["role_id"]))
    workspace = params.get("workspace")
    if "workspace" in params and (not isinstance(workspace, str) or not workspace.strip()):
        raise MlflowException.invalid_parameter_value(
            "Parameter 'workspace' must be a non-empty string."
        )
    if role_permission_id is None and not role_ids and workspace is None:
        raise MlflowException.invalid_parameter_value(
            "Request must include one of: role_id, role_permission_id, workspace."
        )

    try:
        if role_permission_id is not None:
            role_ids.add(store.get_role_permission(role_permission_id).role_id)
        if len(role_ids) > 1:
            return None, None
        role = store.get_role(role_ids.pop()) if role_ids else None
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            # Fail closed as soon as any supplied identifier cannot be resolved, even
            # if another identifier (e.g. ``workspace``) could have resolved on its
            # own: the handler may act on the unresolved one, and falling back would
            # let the caller choose which identifier gets authorized.
            return None, None
        raise
    if role is None:
        return workspace, None
    if workspace is not None and workspace != role.workspace:
        return None, None
    return role.workspace, role


def validate_can_manage_roles():
    username = authenticate_request().username
    user = store.get_user(username)
    if user.is_admin:
        return True
    workspace = _get_role_workspace_from_request()
    if workspace is None:
        return False
    return _is_workspace_admin(user.id, workspace)


def _is_other_users_synthetic_role(role_name: str, user_id: int) -> bool:
    # A synthetic ``__user_<id>__`` role holds one user's direct grants, which only super
    # admins, workspace admins and that user may read, as in ``list_user_permissions``.
    return SqlAlchemyStore._is_synthetic_role_name(
        role_name
    ) and role_name != SqlAlchemyStore._synthetic_user_role_name(user_id)


def validate_can_view_roles():
    username = authenticate_request().username
    user = store.get_user(username)
    if user.is_admin:
        return True
    workspace, role = _resolve_role_request()
    if workspace is None:
        return False
    if not store.user_has_any_role_in_workspace(user.id, workspace):
        return False
    if role is None:
        return True
    return not _is_other_users_synthetic_role(role.name, user.id) or _is_workspace_admin(
        user.id, workspace
    )


def validate_can_list_roles():
    """
    Authorization for the ``/mlflow/roles/list`` endpoint. The endpoint accepts a
    repeated ``workspace`` query param: zero workspaces lists across the system
    (admin-only), one or more scopes the listing to those workspaces. Non-admins
    must hold a role in *every* workspace they request; only super admins can list
    unscoped.
    """
    username = authenticate_request().username
    user = store.get_user(username)
    if user.is_admin:
        return True
    # Check the exact values list_roles queries; stripping here let "foo " pass as "foo".
    requested = {w for w in request.args.getlist("workspace") if isinstance(w, str) and w.strip()}
    if not requested:
        return False
    # Single batch query — avoids N round-trips when multiple workspaces are
    # requested and dedups duplicates implicitly via the set.
    return requested <= store.list_user_present_workspaces(user.id)


def validate_can_view_user_roles():
    username = authenticate_request().username
    user = store.get_user(username)
    if user.is_admin:
        return True
    target_username = _get_request_param("username")
    if username == target_username:
        return True
    # WP admins can view user roles for users in their workspaces.
    # If the target user does not exist, the handler will raise RESOURCE_DOES_NOT_EXIST;
    # treat this as "not authorized" here rather than letting the validator raise.
    if not store.has_user(target_username):
        return False
    target_user = store.get_user(target_username)
    return store.is_workspace_admin_of_any_of_users_workspaces(user.id, target_user.id)


# Unified per-user permission convenience APIs. Replace the deprecated
# per-resource endpoints with a uniform ``(resource_type, resource_id)`` shape;
# preserve per-resource MANAGE delegation (gated on resource-level MANAGE).


def _scorer_lookup_keys(resource_id: str) -> tuple[str, str]:
    """Split ``<experiment_id>/<url_quote(scorer_name)>`` into (experiment_id, full_pattern)."""
    experiment_id, sep, _ = resource_id.partition("/")
    if not sep:
        raise MlflowException(
            "Invalid scorer resource_id. Expected '<experiment_id>/<scorer_name>'.",
            INVALID_PARAMETER_VALUE,
        )
    return experiment_id, resource_id


def _reject_workspace_resource_type(resource_type: str) -> None:
    # Workspace-tier grants have their own surface (set_workspace_permission /
    # delete_workspace_permission); rejecting here gives every code path the
    # same 400 message regardless of which gate fires first.
    if resource_type == RESOURCE_TYPE_WORKSPACE:
        raise MlflowException(
            "resource_type 'workspace' is not supported by the per-user permission "
            "convenience APIs. Use set_workspace_permission / "
            "delete_workspace_permission for workspace-wide grants.",
            INVALID_PARAMETER_VALUE,
        )


def _get_skill_for_auth(resource_id: str) -> Skill:
    organization, name = _parse_skill_registry_resource_key(resource_id)
    tracking_store = _get_tracking_store()
    workspace_name = _request_auth_workspace()
    if workspace_name is None:
        raise MlflowException(
            f"Cannot resolve workspace for skill '{resource_id}' without an active workspace.",
            RESOURCE_DOES_NOT_EXIST,
        )
    getter = getattr(tracking_store, "get_skill", None)
    if getter is None:
        raise MlflowException(
            f"Cannot load skill '{resource_id}' from the tracking store.",
            RESOURCE_DOES_NOT_EXIST,
        )
    parent = getter(name=name, organization=organization)
    if parent.workspace != workspace_name:
        raise MlflowException(
            f"skill '{resource_id}' does not exist.",
            RESOURCE_DOES_NOT_EXIST,
        )
    return parent


# Maps each resource_type to ``(workspace_label, workspace_fetcher_factory)``.
# Factory is invoked lazily so tests can patch the underlying store.
_RESOURCE_WORKSPACE_FETCHER: dict[str, tuple[str, Callable[[], Callable[[str], Any]]]] = {
    RESOURCE_TYPE_EXPERIMENT: ("experiment", lambda: _get_tracking_store().get_experiment),
    RESOURCE_TYPE_REGISTERED_MODEL: (
        "registered model",
        lambda: _get_model_registry_store().get_registered_model,
    ),
    RESOURCE_TYPE_GATEWAY_SECRET: (
        "gateway secret",
        lambda: lambda sid: _get_tracking_store().get_secret_info(secret_id=sid),
    ),
    RESOURCE_TYPE_GATEWAY_ENDPOINT: (
        "gateway endpoint",
        lambda: lambda eid: _get_tracking_store().get_gateway_endpoint(endpoint_id=eid),
    ),
    RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION: (
        "gateway model definition",
        lambda: (
            lambda mdid: _get_tracking_store().get_gateway_model_definition(
                model_definition_id=mdid
            )
        ),
    ),
    RESOURCE_TYPE_MCP_SERVER: (
        "mcp server",
        lambda: _get_tracking_store().get_mcp_server,
    ),
    RESOURCE_TYPE_SKILL: (
        "skill",
        lambda: _get_skill_for_auth,
    ),
}


@dataclass(frozen=True)
class _ResourceDispatch:
    """Lookup keys for resolving ``(resource_type, resource_id)`` against the
    role-permission store + the workspace fetcher.

    Scorers are the only resource_type whose role-lookup key differs from the
    workspace-lookup id (key = ``<exp_id>/<scorer_name>``, lookup = ``exp_id``).
    """

    resource_key: str
    workspace_lookup_id: str
    workspace_fetcher: Callable[[str], Any]
    workspace_label: str


def _resource_dispatch_keys(resource_type: str, resource_id: str) -> _ResourceDispatch | None:
    """Return the dispatch keys for ``(resource_type, resource_id)``, or ``None``
    if the type isn't supported by the per-user convenience APIs.
    """
    if resource_type == RESOURCE_TYPE_SCORER:
        experiment_id, scorer_pattern = _scorer_lookup_keys(resource_id)
        return _ResourceDispatch(
            resource_key=scorer_pattern,
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        )
    spec = _RESOURCE_WORKSPACE_FETCHER.get(resource_type)
    if spec is None:
        return None
    label, fetcher_factory = spec
    if resource_type == RESOURCE_TYPE_SKILL:
        # Validate the composite id and format it into the canonical grant key.
        organization, name = _parse_skill_registry_resource_key(resource_id)
        resource_id = _format_skill_registry_resource_key(organization, name)
    return _ResourceDispatch(
        resource_key=resource_id,
        workspace_lookup_id=resource_id,
        workspace_fetcher=fetcher_factory(),
        workspace_label=label,
    )


def _request_auth_workspace() -> "str | None":
    """The workspace used for authorization in the active request.

    A ``"*"`` pattern names no resource, so there is nothing to fetch a workspace from. The
    store's write path already resolves this from the request rather than the resource
    (``grant_user_resource_permission`` -> ``_get_active_workspace_name``), so authorization has
    to agree with it or the two halves disagree about which workspace the grant is in.

    ``None`` when workspaces are enabled and the request names none, which callers deny on.
    """
    if not MLFLOW_ENABLE_WORKSPACES.get():
        return DEFAULT_WORKSPACE_NAME
    return workspace_context.get_request_workspace()


def _resolve_user_permission_for_resource(
    username: str, resource_type: str, resource_id: str
) -> Permission:
    """Resolve effective permission via the same code path as the runtime check
    (``_get_permission_from_*`` family) so ``get_user_permission`` can't drift
    from real authorization decisions.
    """
    _reject_workspace_resource_type(resource_type)
    _validate_resource_type(resource_type)
    if resource_id == "*":
        # No resource to fetch, so the workspace comes from the request. This is the only
        # grain the sub-resource tiers have, and it is also how ``experiment``/``*`` is reached.
        return _get_role_permission_or_default(
            _role_permission_for_known_workspace(
                username, resource_type, "*", _request_auth_workspace()
            )
        )
    dispatch = _resource_dispatch_keys(resource_type, resource_id)
    if dispatch is None:
        raise MlflowException(
            f"resource_type '{resource_type}' is not supported by the per-user "
            "permission convenience APIs.",
            INVALID_PARAMETER_VALUE,
        )
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type=resource_type,
            resource_key=dispatch.resource_key,
            workspace_lookup_id=dispatch.workspace_lookup_id,
            workspace_fetcher=dispatch.workspace_fetcher,
            workspace_label=dispatch.workspace_label,
        ),
    )


def validate_can_manage_resource() -> bool:
    """Dispatcher validator for ``grant_user_permission`` / ``revoke_user_permission``.
    Gates on the same per-resource MANAGE check the legacy ``validate_can_manage_*``
    validators used.
    """
    resource_type = _get_request_param("resource_type")
    resource_id = _get_request_param("resource_id")
    requester = authenticate_request().username
    if resource_id == "*":
        # A wildcard grant is not attached to any resource, so there is no resource-level
        # MANAGE to check. It is gated like the role API instead -- admin or workspace admin --
        # because both write the same rows, and the per-user route must not be the softer one.
        #
        # The type checks below are what ``_resolve_user_permission_for_resource`` would have
        # run; this branch bypasses it, so they have to be repeated or ``workspace`` slips past
        # its own rejection.
        _reject_workspace_resource_type(resource_type)
        _validate_resource_type(resource_type)
        user = store.get_user(requester)
        if user.is_admin:
            return True
        workspace = _request_auth_workspace()
        return workspace is not None and _is_workspace_admin(user.id, workspace)
    return _resolve_user_permission_for_resource(requester, resource_type, resource_id).can_manage


def _workspace_for_resource(resource_type: str, resource_id: str) -> str | None:
    """Resolve the workspace name owning ``(resource_type, resource_id)``, or None
    if the resource can't be located. Fail-closed: any lookup failure returns
    None so authorization gates deny rather than leak across workspaces.
    """
    if resource_id == "*":
        return _request_auth_workspace()
    try:
        dispatch = _resource_dispatch_keys(resource_type, resource_id)
    except MlflowException:
        # Malformed scorer id — deny rather than 500.
        return None
    if dispatch is None:
        return None
    return _get_resource_workspace(
        dispatch.workspace_lookup_id,
        dispatch.workspace_fetcher,
        dispatch.workspace_label,
        silent=True,
    )


def validate_can_get_user_permission() -> bool:
    """Gate ``get_user_permission``: admin / self / workspace MANAGE in the
    resource's workspace. Scoping to the resource workspace closes the
    cross-workspace probe (workspace-A admin asking about a workspace-B resource).
    """
    # Reject workspace upfront so admin and non-admin paths produce the same
    # 400 message rather than a 400 for admin and a 403 for non-admin.
    resource_type = _get_request_param("resource_type")
    _reject_workspace_resource_type(resource_type)
    requester = authenticate_request().username
    requester_user = store.get_user(requester)
    if requester_user.is_admin:
        return True
    target_username = _get_request_param("username")
    if requester == target_username:
        return True
    if not store.has_user(target_username):
        return False
    resource_id = _get_request_param("resource_id")
    workspace_name = _workspace_for_resource(resource_type, resource_id)
    if workspace_name is None:
        return False
    return store.is_workspace_admin(requester_user.id, workspace_name)


def _prompt_marker_in_tags(tags) -> "bool | None":
    value = None
    for tag in tags:
        if tag.key == IS_PROMPT_TAG_KEY:
            value = tag.value
    return None if value is None else value.lower() == "true"


def _entity_is_prompt(entity) -> bool:
    """True if a ``RegisteredModel`` / ``ModelVersion`` entity is prompt-flagged.

    Unifies the two response-filtering paths in ``filter_search_*`` — initial
    response rows arrive as protos (via ``parse_dict``), refetched rows arrive
    as ORM entities (``PagedList[RegisteredModel]`` / ``[ModelVersion]``).
    Both ORM entities expose ``_is_prompt()``; protos don't, so we fall back
    to scanning the repeated ``.tags`` field for the prompt marker.
    """
    if hasattr(entity, "_is_prompt"):
        return entity._is_prompt()
    return _prompt_marker_in_tags(entity.tags) is True


def _rm_or_prompt_read_predicate(username: str) -> Callable[[Any], bool]:
    """Build a ``p(entity) -> bool`` for filtering shared registered-model /
    model-version search responses. Classifies each row by its
    ``mlflow.prompt.is_prompt`` tag and consults the matching grant namespace.
    """
    can_read_rm = _role_based_read_predicate(username, "registered_model")
    can_read_prompt = _role_based_read_predicate(username, "prompt")

    def can_read(entity) -> bool:
        return (can_read_prompt if _entity_is_prompt(entity) else can_read_rm)(entity.name)

    return can_read


def _rm_or_prompt_version_read_predicate(username: str) -> Callable[[Any], bool]:
    can_read_rm = _role_based_read_predicate(
        username,
        "registered_model",
        also_require=[Requirement(RESOURCE_TYPE_REGISTERED_MODEL_VERSION, "*", ACTION_NOT_DENIED)],
    )
    can_read_prompt = _role_based_read_predicate(
        username,
        "prompt",
        also_require=[Requirement(RESOURCE_TYPE_PROMPT_VERSION, "*", ACTION_NOT_DENIED)],
    )

    def can_read(entity) -> bool:
        return (can_read_prompt if _entity_is_prompt(entity) else can_read_rm)(entity.name)

    return can_read


def _role_based_read_predicate(
    username: str,
    resource_type: str,
    also_require: "Sequence[Requirement]" = (),
) -> Callable[[str], bool]:
    """
    Build a ``p(resource_id) -> bool`` predicate from ``username``'s role grants in the active
    workspace.

    Every row is decided by ``governing_permission_and_action`` and ``action_met`` -- the same
    functions behind ``authorize`` -- against ``Requirement(resource_type, row_id, "read")``. That
    shared path is the point: a row cannot be visible in a listing but unreadable at its own point
    route, or the reverse.

    ``also_require`` carries any further requirements that do NOT vary by row, so they are
    evaluated once and, when unmet, short-circuit to a constant ``False``. A listing whose rows
    lead to a sub-resource states that here, as an ordinary requirement:

        also_require=[Requirement(RESOURCE_TYPE_LOGGED_MODEL, "*", ACTION_NOT_DENIED)]

    The relationship stays at the call site and in the same vocabulary every route uses, rather
    than being named by this signature -- nothing here knows or asserts which types are parents of
    which. A veto is spelled out as ``ACTION_NOT_DENIED`` because that is what the route means;
    a positive action would be honoured too, and reads honestly if a caller ever needs one.

    The row requirement has no workspace fallback, matching the point routes: a workspace grant
    reaches a row only at ``MANAGE`` (``is_workspace_admin_grant``, applied by
    ``retention_gate``), so ``(workspace, "*", USE)`` does not list rows it cannot then read.
    """
    row_template = Requirement(resource_type, "*", "read")
    gate = retention_gate(username, (RESOURCE_TYPE_WORKSPACE, "*"), [row_template, *also_require])
    for requirement in also_require:
        if not gate.retains(requirement.resource_type, requirement.resource_id):
            return lambda _resource_id: False
    return lambda resource_id: gate.retains(resource_type, resource_id)


def _get_readable_resource_ids(username: str, resource_type: str) -> set[str] | None:
    """Return readable IDs, or ``None`` when no ID filter is needed."""
    workspace_name = (
        workspace_context.get_request_workspace()
        if MLFLOW_ENABLE_WORKSPACES.get()
        else DEFAULT_WORKSPACE_NAME
    )
    if workspace_name is None:
        return set()

    user = store.get_user(username)
    readable: set[str] = set()
    for resource_pattern, permission in store.list_role_grants_for_user_in_workspace(
        user.id, workspace_name, resource_type
    ):
        if not get_permission(permission).can_read:
            continue
        if resource_pattern == "*":
            return None
        else:
            readable.add(resource_pattern)

    default_can_read = get_permission(auth_config.default_permission).can_read
    if default_can_read and (
        not MLFLOW_ENABLE_WORKSPACES.get() or _user_inherits_default_workspace_grant(workspace_name)
    ):
        return None
    can_read = _role_based_read_predicate(username, resource_type)
    return {resource_id for resource_id in readable if can_read(resource_id)}


@dataclass(frozen=True)
class _ResourceReadScope:
    resource_ids: set[str]
    comparator: Literal["IN", "NOT IN"] | None


def _get_resource_read_scope(username: str, resource_type: str) -> _ResourceReadScope:
    """Build a store-side scope that preserves named DENY grants under wildcard access."""
    workspace_name = (
        workspace_context.get_request_workspace()
        if MLFLOW_ENABLE_WORKSPACES.get()
        else DEFAULT_WORKSPACE_NAME
    )
    if workspace_name is None:
        return _ResourceReadScope({""}, "IN")

    user = store.get_user(username)
    named_ids = {
        resource_id
        for resource_id, _permission in store.list_role_grants_for_user_in_workspace(
            user.id, workspace_name, resource_type
        )
        if resource_id != "*"
    }
    can_read = _role_based_read_predicate(username, resource_type)
    if can_read("*"):
        denied_ids = {resource_id for resource_id in named_ids if not can_read(resource_id)}
        return _ResourceReadScope(denied_ids, "NOT IN" if denied_ids else None)

    readable_ids = {resource_id for resource_id in named_ids if can_read(resource_id)}
    return _ResourceReadScope(readable_ids or {""}, "IN")


def _get_resource_read_scope_for_user(username: str, resource_type: str) -> _ResourceReadScope:
    readable_ids = get_readable_resource_ids_for_user(username, resource_type)
    if readable_ids is not None:
        return _ResourceReadScope(readable_ids or {""}, "IN")
    if not is_auth_enabled():
        return _ResourceReadScope(set(), None)
    if store.get_user(username).is_admin:
        return _ResourceReadScope(set(), None)
    try:
        return _get_resource_read_scope(username, resource_type)
    except (RuntimeError, AttributeError, MlflowException):
        _logger.exception("Failed to resolve request authorization scope; denying access")
        return _ResourceReadScope({""}, "IN")


def get_readable_resource_ids(resource_type: str) -> set[str] | None:
    """Return readable IDs for the current request's authenticated user."""
    if not is_auth_enabled():
        return None
    try:
        username = authenticate_request().username
        if store.get_user(username).is_admin:
            return None
        return _get_readable_resource_ids(username, resource_type)
    except (RuntimeError, AttributeError):
        _logger.exception("Failed to resolve request authorization scope; denying access")
        return set()


def get_readable_resource_ids_for_user(username: str, resource_type: str) -> set[str] | None:
    """Return a user's readable IDs for request-side scoping."""
    if not is_auth_enabled():
        return None
    try:
        if store.get_user(username).is_admin:
            return None
        return _get_readable_resource_ids(username, resource_type)
    except (RuntimeError, MlflowException):
        _logger.exception("Failed to resolve request authorization scope; denying access")
        return set()


def _get_mcp_server_wildcard_search_scope(
    username: str,
) -> tuple[set[str], Literal["IN", "NOT IN"]]:
    scope = _get_resource_read_scope_for_user(username, "mcp_server")
    return scope.resource_ids, scope.comparator or "NOT IN"


def _scope_mcp_server_search_query(
    request: StarletteRequest,
    username: str,
    scope_key: str = "name",
    state_key: str = SCOPED_MCP_SERVER_FILTER,
) -> None:
    readable_names = get_readable_resource_ids_for_user(username, "mcp_server")
    if readable_names is None:
        scope_values, scope_comparator = _get_mcp_server_wildcard_search_scope(username)
        if scope_comparator == "NOT IN" and not scope_values:
            return
    else:
        scope_values = readable_names or {""}
        scope_comparator = "IN"
    filter_string = request.query_params.get("filter_string")
    parser = SearchMCPServerUtils if scope_key == "name" else SearchMCPAccessEndpointUtils
    # Validate the caller's text before appending scope so comments cannot swallow the scope.
    parser.parse_search_filter(filter_string)
    values = ", ".join(repr(value) for value in sorted(scope_values))
    scope_filter = f"{scope_key} {scope_comparator} ({values})"
    setattr(
        request.state,
        state_key,
        f"{filter_string} AND {scope_filter}" if filter_string else scope_filter,
    )


def _is_supported_experiment_grant_id(value: str) -> bool:
    # Stored grants match exact strings; built-in experiment IDs are signed 64-bit integers.
    return (
        value.isascii()
        and value.isdecimal()
        and (value == "0" or not value.startswith("0"))
        and len(value) <= 19
        and int(value) <= 2**63 - 1
    )


def _scope_experiment_search_query() -> None:
    message = _get_request_message(SearchExperiments(), schema={"filter": [_assert_string]})
    # Validate before composing so caller comments cannot swallow the authorization clause.
    SearchExperimentsUtils.parse_search_filter(message.filter)
    scope = _get_resource_read_scope_for_user(
        authenticate_request().username, RESOURCE_TYPE_EXPERIMENT
    )
    if scope.comparator is None:
        return
    ids = sorted(value for value in scope.resource_ids if _is_supported_experiment_grant_id(value))
    if not ids:
        if scope.comparator == "NOT IN":
            return
        scope_filter = "experiment_id = '0' AND experiment_id != '0'"
    else:
        values = ", ".join(repr(value) for value in ids)
        scope_filter = f"experiment_id {scope.comparator} ({values})"
    scoped_filter = f"{message.filter} AND {scope_filter}" if message.filter else scope_filter
    setattr(g, SCOPED_EXPERIMENT_FILTER, scoped_filter)
    _set_request_field(message, "filter", scoped_filter)


@dataclass(frozen=True)
class _SearchLandmark:
    """
    A readable registry search row, ``index`` rows into the page of up to ``size`` rows that
    ``store_token`` leads to.
    """

    store_token: str
    index: int
    size: int
    name: str
    version: str


@dataclass(frozen=True)
class _SearchContinuation:
    """
    Where a registry search resumes for a caller the store's own pagination cannot serve.

    ``offset`` is the number of readable rows the caller already has. ``landmark`` is the first
    row of the page they are asking for and where the store last returned it, when a page token
    key is configured and their token carried one it opens.
    """

    offset: int
    landmark: _SearchLandmark | None = None


@functools.lru_cache(maxsize=8)
def _decode_page_token_encryption_key(encoded: str) -> bytes:
    try:
        key = base64.b64decode(encoded, validate=True)
    except ValueError:
        key = b""
    if len(key) != AES_256_KEY_LENGTH:
        raise MlflowException(
            f"`{MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.name}` must be {AES_256_KEY_LENGTH} random "
            "bytes, base64-encoded. Generate one with `openssl rand -base64 32` and set the same "
            "value on every server."
        )
    return key


def get_page_token_encryption_key() -> bytes | None:
    """
    Return the key that seals store positions into registry search page tokens, if one is set.

    The key is its own setting rather than one derived from the Flask secret, which only has to
    be non-empty and so cannot be relied on to keep a store position from the caller. Like
    ``get_flask_server_secret_key``, this runs before any worker exists and in every worker, so a
    malformed key fails the server at startup.
    """
    encoded = (MLFLOW_AUTH_PAGE_TOKEN_ENCRYPTION_KEY.get() or "").strip()
    return _decode_page_token_encryption_key(encoded) if encoded else None


def _encode_search_continuation(offset: int, landmark: _SearchLandmark, username: str) -> str:
    """
    A page token for the registry search page that starts at ``landmark``.

    The offset counts readable rows, which the caller knows. The landmark's store position depends
    on rows they cannot read, so it is added only when there is a key to encrypt it with, and
    padded so that the token's length does not vary with it either.
    """
    payload = {"offset": offset}
    if key := get_page_token_encryption_key():
        position = json.dumps([landmark.store_token, landmark.index, landmark.size])
        sealed = _encrypt_with_aes_gcm(
            json.dumps([
                position.ljust(-(-len(position) // 64) * 64),
                landmark.name,
                landmark.version,
            ]).encode(),
            key,
            aad=username.encode(),
        )
        payload["resume"] = base64.b64encode(sealed.nonce + sealed.ciphertext).decode()
    return base64.b64encode(json.dumps(payload).encode()).decode()


def _decode_search_continuation(page_token: str, username: str) -> _SearchContinuation:
    if not page_token:
        return _SearchContinuation(0)
    try:
        payload = json.loads(base64.b64decode(page_token))
    except ValueError:
        raise MlflowException.invalid_parameter_value("Invalid page token")
    match payload:
        case {"offset": int() as offset} if offset >= 0 and not isinstance(offset, bool):
            pass
        case _:
            raise MlflowException.invalid_parameter_value("Invalid page token")
    key = get_page_token_encryption_key()
    if key is None:
        return _SearchContinuation(offset)
    try:
        opened = decrypt_with_aes_gcm(base64.b64decode(payload["resume"]), key, username.encode())
        position, name, version = json.loads(opened)
        store_token, index, size = json.loads(position)
    except (KeyError, TypeError, ValueError, MlflowException):
        # No resume point sealed with this key for this caller: the offset alone still resumes.
        return _SearchContinuation(offset)
    return _SearchContinuation(offset, _SearchLandmark(store_token, index, size, name, version))


def _registry_search_hides_rows(
    username: str, versions: bool, store_scope: _ResourceReadScope | None = None
) -> bool:
    """
    Whether a registry search can return a row that ``username`` may not read.

    ``store_scope`` is the name scope the request filter carries, if any. Stores do not all
    keep to one of models or prompts for a given filter (FileStore drops its prompt exclusion
    whenever the filter text mentions the prompt tag), so a name the scope admits counts as
    readable only if it is readable as both.
    """
    for resource_type, version_type in (
        (RESOURCE_TYPE_REGISTERED_MODEL, RESOURCE_TYPE_REGISTERED_MODEL_VERSION),
        (RESOURCE_TYPE_PROMPT, RESOURCE_TYPE_PROMPT_VERSION),
    ):
        can_read = _role_based_read_predicate(
            username,
            resource_type,
            also_require=([Requirement(version_type, "*", ACTION_NOT_DENIED)] if versions else ()),
        )
        if store_scope is not None and store_scope.comparator == "IN":
            if not all(can_read(name) for name in store_scope.resource_ids):
                return True
            continue
        if not can_read("*"):
            return True
        excluded = store_scope.resource_ids if store_scope is not None else set()
        if not _get_resource_read_scope(username, resource_type).resource_ids <= excluded:
            return True
    return False


def _registry_store_pages_by_offset() -> bool:
    """
    Whether the registry store's page tokens are row offsets, which a search of any page size
    can follow. Another store's tokens are opaque, and may only be valid for the page size of
    the search that issued them.
    """
    return isinstance(
        _get_model_registry_store(), (SqlAlchemyModelRegistryStore, FileModelRegistryStore)
    )


def _registry_search_continuation(
    message, versions: bool, store_scope: _ResourceReadScope | None = None
) -> _SearchContinuation | None:
    """
    The caller's place in a registry search, or ``None`` when the store returns only rows they
    may read and its own pagination applies.

    A store token counts every matching row, so it would tell a caller about rows they cannot
    see. Such a caller pages by ``_SearchContinuation`` instead, and never holds a store token.
    """
    if "_registry_search_continuation" not in g:
        username = authenticate_request().username
        continuation = (
            _decode_search_continuation(message.page_token, username)
            if _registry_search_hides_rows(username, versions, store_scope)
            else None
        )
        if (
            continuation
            and continuation.landmark
            and continuation.landmark.size != message.max_results
            and not _registry_store_pages_by_offset()
        ):
            # The landmark's store token was issued for pages of the landmark's size, and this
            # request asks for another. The offset resumes it in pages of one size throughout.
            continuation = _SearchContinuation(continuation.offset)
        g._registry_search_continuation = continuation
        # The page size the caller asked for, which the request may stop carrying below.
        g._registry_search_max_results = message.max_results
    return g._registry_search_continuation


def _hold_registry_search_continuation(
    message, versions: bool, store_scope: _ResourceReadScope | None = None
) -> None:
    """Swap the caller's continuation for the store page it resumes in, if it has one."""
    continuation = _registry_search_continuation(message, versions, store_scope)
    if continuation is None:
        return
    landmark = continuation.landmark
    store_token = landmark.store_token if landmark else ""
    if message.page_token != store_token:
        _set_request_field(message, "page_token", store_token)
    # The landmark's index counts rows of the page it was found in, which a skip may have read
    # in larger pages than the caller asks for. The response filter returns the caller's size.
    if landmark and 0 < message.max_results < landmark.size:
        _set_request_field(message, "max_results", str(landmark.size))


def _scope_model_version_search_query() -> None:
    _hold_registry_search_continuation(_get_request_message(SearchModelVersions()), versions=True)


# Larger scopes can exceed old SQLite's 999 variables; the per-row filter handles them.
_MAX_SCOPED_SEARCH_NAMES = 900


def _scope_registered_model_search_filter(message) -> _ResourceReadScope | None:
    """Narrow the request filter to names the caller may read, and return the scope applied."""
    # Validate before composing so caller comments cannot swallow the authorization clause.
    parsed_filters = SearchModelUtils.parse_search_filter(message.filter)
    # FileStore returns prompts for a LIKE on the prompt tag, so leave those to the per-row filter.
    if any(
        f["type"] == "tag"
        and f["key"] == IS_PROMPT_TAG_KEY
        and f["comparator"] in ("LIKE", "ILIKE")
        for f in parsed_filters
    ):
        return None
    # Match the store, which returns either prompts or models for a given filter, never both.
    resource_type = (
        RESOURCE_TYPE_PROMPT
        if SearchModelUtils.is_querying_prompt(parsed_filters)
        else RESOURCE_TYPE_REGISTERED_MODEL
    )
    scope = _get_resource_read_scope_for_user(authenticate_request().username, resource_type)
    if scope.comparator is None:
        return None
    names = sorted(value for value in scope.resource_ids if value)
    if len(names) > _MAX_SCOPED_SEARCH_NAMES:
        return None
    if not names:
        if scope.comparator == "NOT IN":
            return None
        scope_filter = "name = '' AND name != ''"
    else:
        values = ", ".join(repr(value) for value in names)
        scope_filter = f"name {scope.comparator} ({values})"
    scoped_filter = f"{message.filter} AND {scope_filter}" if message.filter else scope_filter
    setattr(g, SCOPED_REGISTERED_MODEL_FILTER, scoped_filter)
    _set_request_field(message, "filter", scoped_filter)
    return _ResourceReadScope(set(names), scope.comparator)


def _scope_registered_model_search_query() -> None:
    message = _get_request_message(SearchRegisteredModels(), schema={"filter": [_assert_string]})
    _hold_registry_search_continuation(
        message, versions=False, store_scope=_scope_registered_model_search_filter(message)
    )


def _scope_experiment_ids(message, allow_missing: bool) -> list[str] | None:
    field = message.DESCRIPTOR.fields_by_name["experiment_ids"]
    has_experiment_ids = _raw_request_has_field(field)
    if not has_experiment_ids and not allow_missing:
        return
    requested_ids = list(
        dict.fromkeys(str(_parse_experiment_id(value)) for value in message.experiment_ids)
    )
    username = authenticate_request().username
    readable_ids = _get_readable_resource_ids(username, RESOURCE_TYPE_EXPERIMENT)
    if readable_ids is not None:
        readable_ids = {value for value in readable_ids if _is_supported_experiment_grant_id(value)}
        return (
            [value for value in requested_ids if value in readable_ids]
            if has_experiment_ids
            else sorted(readable_ids)
        )
    elif has_experiment_ids:
        # A broad grant still permits named DENY; a finite caller scope can express that veto.
        can_read = _role_based_read_predicate(username, RESOURCE_TYPE_EXPERIMENT)
        return [value for value in requested_ids if can_read(value)]
    return None


def _set_request_field(message, field_name: str, value: str | list[str]) -> None:
    field = message.DESCRIPTOR.fields_by_name[field_name]
    if request.method == "GET" and request.args:
        args = request.args.copy()
        # setlist retains the key for [], so the handler can distinguish deny-all from no scope.
        args.setlist(field.name, value if isinstance(value, list) else [value])
        request.args = args
    else:
        body = _get_normalized_request_json()
        key = field.json_name if field.json_name in body else field.name
        body[key] = value
        # Cache the normalized body as well for legacy clients sending double-encoded JSON.
        request._cached_json = (body, body)


def _supports_batch_trace_experiment_scope(store, method_name: str) -> bool:
    # Databricks rejects non-None scopes; older plugins may not accept the keyword at all.
    # For these stores, leave an omitted request field alone and enforce scope on the response.
    if isinstance(store, DatabricksTracingRestStore):
        return False
    parameters = inspect.signature(getattr(store, method_name)).parameters
    return "experiment_ids" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )


def _scope_batch_trace_query() -> None:
    message = BatchGetTraces() if request.method == "GET" else BatchGetTraceInfos()
    message = _get_request_message(
        message,
        schema={"experiment_ids": [_assert_array, _assert_item_type_string]},
    )
    scoped_ids = _scope_experiment_ids(message, allow_missing=True)
    if scoped_ids is None:
        return
    setattr(g, SCOPED_EXPERIMENT_IDS, scoped_ids)
    method_name = "batch_get_traces" if request.method == "GET" else "batch_get_trace_infos"
    if _raw_request_has_field(
        message.DESCRIPTOR.fields_by_name["experiment_ids"]
    ) or _supports_batch_trace_experiment_scope(_get_tracking_store(), method_name):
        _set_request_field(message, "experiment_ids", scoped_ids)


def _scope_logged_model_query() -> None:
    message = _get_request_message(
        SearchLoggedModels(),
        schema={"experiment_ids": [_assert_array, _assert_item_type_string, _assert_required]},
    )
    experiment_ids = _scope_experiment_ids(message, allow_missing=False)
    if experiment_ids is None:
        experiment_ids = list(
            dict.fromkeys(str(_parse_experiment_id(value)) for value in message.experiment_ids)
        )
    can_read = _role_based_read_predicate(
        authenticate_request().username,
        RESOURCE_TYPE_EXPERIMENT,
        also_require=[Requirement(RESOURCE_TYPE_LOGGED_MODEL, "*", ACTION_NOT_DENIED)],
    )
    scoped_ids = [value for value in experiment_ids if can_read(value)]
    setattr(g, SCOPED_EXPERIMENT_IDS, scoped_ids)
    _set_request_field(message, "experiment_ids", scoped_ids)


def _scope_list_scorers_query():
    gate = _scorer_listing_gate(authenticate_request().username)
    setattr(request, SCOPED_SCORER_LIST, _compile_scorer_list_scope(gate))


REQUEST_SCOPE_FUNCTIONS = {
    ListScorers: _scope_list_scorers_query,
    SearchExperiments: _scope_experiment_search_query,
    SearchRegisteredModels: _scope_registered_model_search_query,
    SearchModelVersions: _scope_model_version_search_query,
    BatchGetTraces: _scope_batch_trace_query,
    BatchGetTraceInfos: _scope_batch_trace_query,
    SearchLoggedModels: _scope_logged_model_query,
}

REQUEST_SCOPE_HANDLERS = {
    (path, method): scoper
    for path, scoper, methods in get_endpoints(REQUEST_SCOPE_FUNCTIONS.get)
    for method in methods
    if scoper in REQUEST_SCOPE_FUNCTIONS.values()
}


def filter_experiment_ids(experiment_ids: list[str]) -> list[str]:
    """
    Filter experiment IDs to only include those the user has read access to.

    Called from ``search_runs_impl`` before the tracking store query. When workspaces
    are enabled, the tracking store subsequently filters to the active workspace, so we
    only consult role grants in that workspace here — experiments outside it would be
    rejected anyway.

    Args:
        experiment_ids: List of experiment IDs to filter

    Returns:
        Filtered list of experiment IDs the user can read
    """
    # The auth module is importable on servers that run without the basic-auth app, and
    # ``search_runs_impl`` calls this filter there as well.
    if not auth_config or not is_auth_enabled():
        return experiment_ids

    try:
        if sender_is_admin():
            return experiment_ids
        predicate = _role_based_read_predicate(
            authenticate_request().username,
            "experiment",
            also_require=[Requirement(RESOURCE_TYPE_RUN, "*", ACTION_NOT_DENIED)],
        )
        return [exp_id for exp_id in experiment_ids if predicate(exp_id)]
    except (RuntimeError, AttributeError):
        _logger.exception("Failed to resolve readable experiments for run search; denying access")
        return []


def username_is_sender():
    """Validate if the request username is the sender"""
    username = _get_request_param("username")
    sender = authenticate_request().username
    return username == sender


def validate_can_read_user():
    return username_is_sender()


def validate_can_list_users():
    # Any workspace member may list users (the reviewer-assignment UI needs the
    # roster); listing grants no access on its own. Workspace-scoped so the roster
    # isn't leaked across workspaces.
    return _user_can_create_in_workspace()


def validate_can_create_user():
    # Workspace admins may need to seed an account before assigning it a role
    # in a workspace they manage; creating a user grants no access on its own.
    # Deletion stays super-admin-only (see ``validate_can_delete_user``).
    # (Super admins short-circuit in ``_before_request`` and never reach this validator.)
    user = store.get_user(authenticate_request().username)
    return bool(store.list_workspace_admin_workspaces(user.id))


def validate_can_update_user_password():
    return username_is_sender()


def validate_can_update_user_admin():
    # only admins can update, but admins won't reach this validator
    return False


def validate_can_delete_user():
    # only admins can delete, but admins won't reach this validator
    return False


def validate_can_read_gateway_secret():
    msg = _get_request_message(GetGatewaySecretInfo())
    return _get_gateway_secret_permission(msg.secret_id).can_read


def validate_can_update_gateway_secret():
    msg = _get_request_message(UpdateGatewaySecret())
    return _get_gateway_secret_permission(msg.secret_id).can_update


def validate_can_delete_gateway_secret():
    msg = _get_request_message(DeleteGatewaySecret())
    return _get_gateway_secret_permission(msg.secret_id).can_delete


def validate_can_manage_gateway_secret():
    return _get_permission_from_gateway_secret_id().can_manage


def validate_can_create_gateway_secret():
    # Persisting a provider credential is a workspace-scoped create, like experiments and
    # registered models. The after-request MANAGE grant only records ownership.
    return _user_can_create_in_workspace() and _workspace_create_not_denied(
        RESOURCE_TYPE_GATEWAY_SECRET
    )


def validate_can_read_gateway_endpoint():
    msg = _get_request_message(GetGatewayEndpoint())
    endpoint_id = msg.endpoint_id
    if not endpoint_id and msg.name:
        endpoint_id = _get_tracking_store().get_gateway_endpoint(name=msg.name).endpoint_id
    return _get_gateway_endpoint_permission(endpoint_id).can_read


def validate_can_delete_gateway_endpoint():
    msg = _get_request_message(DeleteGatewayEndpoint())
    return _get_gateway_endpoint_permission(msg.endpoint_id).can_delete


def _validate_can_update_gateway_endpoint_from_request(request_message) -> bool:
    msg = _get_request_message(request_message)
    return _get_gateway_endpoint_permission(msg.endpoint_id).can_update


def validate_can_add_guardrail_to_gateway_endpoint():
    # A Guardrail carries a full ScorerVersion, so attaching one exposes that scorer's definition
    # through the endpoint. The endpoint tier stays the positive gate; the scorer tier vetoes.
    msg = _get_request_message(AddGuardrailToEndpoint())
    if not _get_gateway_endpoint_permission(msg.endpoint_id).can_update:
        return False
    return _guardrail_scorer_not_denied(msg.guardrail_id)


def validate_can_remove_guardrail_from_gateway_endpoint():
    return _validate_can_update_gateway_endpoint_from_request(RemoveGuardrailFromEndpoint())


def validate_can_update_gateway_endpoint_guardrail_config():
    # Same exposure as attaching: the config names the guardrail whose scorer is served.
    msg = _get_request_message(UpdateEndpointGuardrailConfig())
    if not _get_gateway_endpoint_permission(msg.endpoint_id).can_update:
        return False
    return _guardrail_scorer_not_denied(msg.guardrail_id)


def validate_can_read_gateway_endpoint_guardrail_configs():
    msg = _get_request_message(ListEndpointGuardrailConfigs())
    return _get_gateway_endpoint_permission(msg.endpoint_id).can_read


def validate_can_manage_gateway_endpoint():
    return _get_permission_from_gateway_endpoint_id().can_manage


def validate_can_read_gateway_model_definition():
    msg = _get_request_message(GetGatewayModelDefinition())
    return _get_gateway_model_definition_permission(msg.model_definition_id).can_read


def validate_can_delete_gateway_model_definition():
    msg = _get_request_message(DeleteGatewayModelDefinition())
    return _get_gateway_model_definition_permission(msg.model_definition_id).can_delete


def validate_can_manage_gateway_model_definition():
    return _get_permission_from_gateway_model_definition_id().can_manage


def validate_can_create_gateway_model_definition():
    """
    Validate that the user can create a gateway model definition.
    This requires USE permission on the referenced secret.
    """
    if not _workspace_create_not_denied(RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION):
        return False
    msg = _get_request_message(CreateGatewayModelDefinition())
    secret_id = msg.secret_id
    if not secret_id:
        # If no secret is provided, allow creation (will fail in handler)
        return True

    return _get_gateway_secret_permission(secret_id).can_use


def validate_can_update_gateway_model_definition():
    """
    Validate that the user can update a gateway model definition.
    This requires UPDATE permission on the model definition AND
    USE permission on any new secret being referenced.
    """
    msg = _get_request_message(UpdateGatewayModelDefinition())
    # First check update permission on the model definition
    if not _get_gateway_model_definition_permission(msg.model_definition_id).can_update:
        return False

    # If updating the secret, check USE permission on the new secret
    secret_id = msg.secret_id
    if not secret_id:
        # No secret being changed, just return True
        return True

    return _get_gateway_secret_permission(secret_id).can_use


def _registered_scorer_names_in_evaluate_request(body: dict[str, Any]) -> list[str] | None:
    """The scorer names a GenAI evaluate request loads from the store, read as the handler does.

    An entry whose ``scorer_versions`` value is not null is a registered scorer, looked up by the
    ``name`` in its ``serialized_scorers`` entry. Returns None when such an entry has no readable
    name, so the request is denied rather than authorized without that scorer's checks.
    """
    serialized_scorers = body.get("serialized_scorers")
    scorer_versions = body.get("scorer_versions")
    if not isinstance(serialized_scorers, list) or not isinstance(scorer_versions, list):
        return []
    if len(serialized_scorers) != len(scorer_versions):
        # Unpaired entries would skip their checks. The handler rejects this with the same error,
        # but only after the request is authorized.
        raise MlflowException.invalid_parameter_value(
            "scorer_versions must have the same length as serialized_scorers"
        )
    names = []
    for serialized_scorer, scorer_version in zip(serialized_scorers, scorer_versions):
        if scorer_version is None:
            continue
        try:
            name = json.loads(serialized_scorer)["name"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None
        if not isinstance(name, str) or not name:
            return None
        names.append(name)
    return names


def validate_can_invoke_genai_evaluate():
    experiment_id = _get_request_param("experiment_id")
    body = request.get_json(silent=True)
    names = _registered_scorer_names_in_evaluate_request(body if isinstance(body, dict) else {})
    if names is None:
        return False
    # The job runs every registered scorer the request names, so a DENY on one vetoes the
    # request, as for invoking a registered scorer. Unlike invoke, inline scorers get no
    # scorer-version check here: the UI sends only inline scorers, and adding that veto would
    # newly deny those requests. The job reads the requested traces straight from the store, so a
    # trace DENY vetoes the request too. It also logs every scorer result to those traces as an
    # assessment, so an assessment DENY vetoes it, as it does `CreateAssessment`.
    extra = [
        Requirement(RESOURCE_TYPE_TRACE, "*", ACTION_NOT_DENIED),
        Requirement(RESOURCE_TYPE_ASSESSMENT, "*", ACTION_NOT_DENIED),
    ]
    for name in dict.fromkeys(names):
        scorer = (RESOURCE_TYPE_SCORER, store._scorer_pattern(experiment_id, name))
        extra.append(Requirement(*scorer, ACTION_NOT_DENIED))
        extra.append(
            Requirement(
                RESOURCE_TYPE_SCORER_VERSION,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(scorer,),
            )
        )
    return _authorize_create_in_experiment(experiment_id, RESOURCE_TYPE_RUN, extra)


def _validate_can_use_model_definitions(
    model_configs: Sequence[GatewayEndpointModelConfig],
) -> bool:
    """
    Helper to validate USE permission on all model definitions in model_configs.
    Returns True if all model definitions have USE permission, False otherwise.
    """
    if not model_configs:
        return True

    model_def_ids = [
        config.model_definition_id for config in model_configs if config.model_definition_id
    ]

    if not model_def_ids:
        return True

    for model_def_id in model_def_ids:
        if not _get_gateway_model_definition_permission(model_def_id).can_use:
            return False

    return True


def _validate_can_use_model_definitions_for_create(
    model_configs: Sequence[GatewayEndpointModelConfig],
) -> bool:
    """
    Create-only helper that enforces workspace USE permission when no model definitions
    are provided, otherwise validates USE permission on referenced model definitions.
    """
    if not model_configs or not any(config.model_definition_id for config in model_configs):
        if not MLFLOW_ENABLE_WORKSPACES.get():
            return True
        workspace_name = workspace_context.get_request_workspace()
        if workspace_name is None:
            return False
        username = authenticate_request().username
        user = store.get_user(username)
        workspace_perm = _role_grant_for_resource(user.id, "workspace", "*", workspace_name)
        if workspace_perm is not None and workspace_perm.can_use:
            return True
        # Honor ``grant_default_workspace_access``: an ungranted user in the
        # default workspace inherits ``default_permission`` and can create iff
        # that permission carries ``can_use``.
        if workspace_perm is None and _user_inherits_default_workspace_grant(workspace_name):
            return get_permission(auth_config.default_permission).can_use
        return False

    return _validate_can_use_model_definitions(model_configs)


def _gateway_endpoint_experiment_not_denied(experiment_id: str) -> bool:
    return _gateway_resources_not_denied([
        Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id or "*", ACTION_NOT_DENIED)
    ])


def validate_can_create_gateway_endpoint():
    """
    Validate that the user can create a gateway endpoint.
    This requires USE permission on all referenced model definitions.
    """
    msg = _get_request_message(CreateGatewayEndpoint())
    if not _validate_can_use_model_definitions_for_create(msg.model_configs):
        return False
    if not _workspace_create_not_denied(RESOURCE_TYPE_GATEWAY_ENDPOINT):
        return False
    # Usage tracking defaults ON, so an omitted field still reaches the auto-create.
    tracking_on = msg.usage_tracking if msg.HasField("usage_tracking") else True
    if not msg.experiment_id and not tracking_on:
        return True
    return _gateway_endpoint_experiment_not_denied(msg.experiment_id)


def validate_can_update_gateway_endpoint():
    """
    Validate that the user can update a gateway endpoint.
    This requires UPDATE permission on the endpoint AND
    USE permission on any new model definitions being referenced.
    """
    msg = _get_request_message(UpdateGatewayEndpoint())
    if not _get_gateway_endpoint_permission(msg.endpoint_id).can_update:
        return False

    if not _validate_can_use_model_definitions(msg.model_configs):
        return False
    # The body can also re-point the endpoint at an experiment, which master does not gate, so the
    # experiment vetoes rather than carrying a positive level.
    if msg.experiment_id:
        return _gateway_endpoint_experiment_not_denied(msg.experiment_id)
    # Turning tracking on without naming one auto-creates an experiment, but only while the endpoint
    # has none attached -- so the fetch is confined to exactly that case.
    if not (msg.HasField("usage_tracking") and msg.usage_tracking):
        return True
    endpoint = _fetch_or_none(_get_tracking_store().get_gateway_endpoint, msg.endpoint_id)
    if endpoint is not None and endpoint.experiment_id:
        return True
    return _gateway_endpoint_experiment_not_denied("")


def _guardrail_scorer_not_denied(guardrail_id: str) -> bool:
    guardrail = _fetch_or_none(_get_tracking_store().get_gateway_guardrail, guardrail_id)
    if guardrail is None:
        return False
    experiment_id, scorer_pattern = _scorer_row_keys(guardrail.scorer)
    scorer = (RESOURCE_TYPE_SCORER, scorer_pattern)
    return authorize(
        authenticate_request().username,
        # Anchored on the scorer's experiment, as ``_scorer_version_not_denied`` is: the anchor only
        # names the workspace whose grants apply, and cross-workspace requests are unreachable.
        (RESOURCE_TYPE_EXPERIMENT, experiment_id),
        [
            Requirement(*scorer, ACTION_NOT_DENIED),
            Requirement(
                RESOURCE_TYPE_SCORER_VERSION,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(scorer,),
            ),
        ],
    )


def validate_can_attach_model_to_gateway_endpoint():
    msg = _get_request_message(AttachModelToGatewayEndpoint())
    if not _get_gateway_endpoint_permission(msg.endpoint_id).can_update:
        return False

    if not msg.HasField("model_config"):
        return True
    model_definition_id = msg.model_config.model_definition_id
    if not model_definition_id:
        return True
    return _get_gateway_model_definition_permission(model_definition_id).can_use


def _gateway_resources_not_denied(requirements) -> bool:
    if not requirements:
        return True
    return authorize(
        authenticate_request().username, (RESOURCE_TYPE_WORKSPACE, "*"), list(requirements)
    )


def validate_can_detach_model_from_gateway_endpoint():
    msg = _get_request_message(DetachModelFromGatewayEndpoint())
    if not _get_gateway_endpoint_permission(msg.endpoint_id).can_update:
        return False
    if not msg.model_definition_id:
        return True
    return _gateway_resources_not_denied([
        Requirement(
            RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION,
            msg.model_definition_id,
            ACTION_NOT_DENIED,
        )
    ])


def validate_can_create_gateway_endpoint_binding():
    return _validate_can_update_gateway_endpoint_from_request(CreateGatewayEndpointBinding())


def validate_can_delete_gateway_endpoint_binding():
    return _validate_can_update_gateway_endpoint_from_request(DeleteGatewayEndpointBinding())


def validate_can_list_gateway_endpoint_bindings():
    msg = _get_request_message(ListGatewayEndpointBindings())
    if not msg.endpoint_id:
        return sender_is_admin()
    return _get_gateway_endpoint_permission(msg.endpoint_id).can_read


def validate_can_set_gateway_endpoint_tag():
    return _validate_can_update_gateway_endpoint_from_request(SetGatewayEndpointTag())


def validate_can_delete_gateway_endpoint_tag():
    return _validate_can_update_gateway_endpoint_from_request(DeleteGatewayEndpointTag())


def _run_id_or_uuid_param() -> str:
    run_id = request.args.get("run_id") or request.args.get("run_uuid")
    if not run_id:
        raise MlflowException(
            "Request must specify run_id or run_uuid parameter",
            INVALID_PARAMETER_VALUE,
        )
    return run_id


def validate_can_read_run_artifact():
    """Checks READ permission on run artifacts."""
    return _authorize_run_id(_run_id_or_uuid_param(), "read")


def validate_can_update_run_artifact():
    """Checks UPDATE permission on run artifacts."""
    return _authorize_run_id(_run_id_or_uuid_param(), "update")


def _get_permission_from_model_version() -> Permission:
    """
    Get permission for model version artifacts.
    Model versions inherit permissions from their registered model.
    """
    name = request.args.get("name")
    if not name:
        raise MlflowException(
            "Request must specify name parameter",
            INVALID_PARAMETER_VALUE,
        )
    return _get_registered_model_permission(name)


def validate_can_read_model_version_artifact():
    """Checks READ permission on model version artifacts.

    The artifact IS the version's content -- the handler resolves
    ``get_model_version_download_uri(name, version)`` and streams it -- so the version tier is
    consulted here for the same reason it is on the scorer point routes. Resolving the registered
    model alone left ``(registered_model_version, *, DENY)`` unable to withhold anything, on the
    route whose entire subject is a version. A response filter cannot help: the body is a byte
    stream, not a proto.

    Veto only, falling back to the named container, so the parent tier stays the positive gate and
    an absent version grant changes nothing.

    The container is CLASSIFIED rather than assumed: a prompt is a registered model carrying a tag
    and `_get_sql_model_version` has no prompt guard, so a prompt version reaches this route and its
    artifact must be vetoed by `prompt_version`, not `registered_model_version`. Same classification
    `validate_can_read_model_or_prompt_version` makes for the point read of the same object.

    The positive gate is left as master's, which resolves the `registered_model` tier for a prompt's
    name too; correcting THAT would change which grant admits a prompt artifact at all, which is
    parent-tier work and is left alone here.
    """
    if not _get_permission_from_model_version().can_read:
        return False
    target = _registered_model_or_prompt_target()
    if target is None:
        return False
    container_type, name = target
    version_type = (
        RESOURCE_TYPE_PROMPT_VERSION
        if container_type == RESOURCE_TYPE_PROMPT
        else RESOURCE_TYPE_REGISTERED_MODEL_VERSION
    )
    container = (container_type, name)
    if not authorize(
        authenticate_request().username,
        container,
        [
            Requirement(
                version_type,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(container,),
            )
        ],
    ):
        return False
    g.authorized_model_version_uri = _authorized_model_version_uri(
        request.args["name"],
        request.args.get("version"),
        presigned=request.args.get("presigned") == "true",
    )
    return g.authorized_model_version_uri is not None


def validate_can_read_trace_artifact():
    """Checks READ permission on trace artifacts.

    The artifact IS the trace payload -- spans, inputs and outputs -- so this resolves the
    trace tier like every other trace read. Resolving the experiment alone left
    ``(trace, *, DENY)`` blocking GetTrace, batch, search and tags while still serving the
    same content through this alternate interface. A response filter cannot help here: the
    body is an artifact stream, not a proto.
    """
    request_id = request.args.get("request_id")
    if not request_id:
        raise MlflowException(
            "Request must specify request_id parameter",
            INVALID_PARAMETER_VALUE,
        )
    return _authorize_trace(request_id, "read")


def validate_can_read_trace_by_request_id():
    return _authorize_trace(_get_request_param("request_id"), "read")


def validate_can_read_trace_by_trace_id():
    return _authorize_trace(_get_request_param("trace_id"), "read")


def _trace_search_selects_on_tiers(
    filter_strings: "Sequence[str]" = (), order_by: "Sequence[str]" = ()
) -> "frozenset[str]":
    """Which sub-resource tiers a trace search reaches, through its filter or through its sort.

    A sort key is the same oracle as a filter, one comparison at a time, and ``order_by`` normalizes
    exactly as a filter does -- ``run_id DESC`` parses to ``request_metadata.`mlflow.sourceRun``` --
    so the row order tells the caller how the denied metadata ranks across rows even when the field
    itself is withheld from every row.
    """
    from mlflow.tracing.constant import TraceMetadataKey
    from mlflow.utils.search_utils import SearchTraceUtils

    metadata_tiers = {
        TraceMetadataKey.SOURCE_RUN: RESOURCE_TYPE_RUN,
        TraceMetadataKey.MODEL_ID: RESOURCE_TYPE_LOGGED_MODEL,
    }
    every_tier = frozenset({RESOURCE_TYPE_ASSESSMENT, *metadata_tiers.values()})
    tiers = set()
    for filter_string in filter_strings:
        if not filter_string:
            continue
        try:
            parsed = SearchTraceUtils.parse_search_filter_for_search_traces(filter_string)
        except Exception:
            return every_tier
        for comparison in parsed:
            key_type = comparison.get("type")
            key_name = comparison.get("key")
            if SearchTraceUtils.is_assessment(key_type, key_name, comparison.get("comparator")):
                tiers.add(RESOURCE_TYPE_ASSESSMENT)
            elif key_type == "request_metadata" and key_name in metadata_tiers:
                tiers.add(metadata_tiers[key_name])
    for clause in order_by:
        if not clause:
            continue
        try:
            key_type, key_name, _ = SearchTraceUtils.parse_order_by_for_search_traces(clause)
        except Exception:
            return every_tier
        if key_type == "request_metadata" and key_name in metadata_tiers:
            tiers.add(metadata_tiers[key_name])
    return frozenset(tiers)


def _authorize_trace_search(
    experiment_ids, *filter_strings: str, order_by: "Sequence[str]" = ()
) -> bool:
    """Trace search requires read on each named experiment, unlike its sibling listings.

    Every listing built on ``_role_based_read_predicate`` -- experiments, runs, logged models,
    registered models, model versions -- falls back to the workspace tier at the row action, so
    ``(workspace, "*", USE)`` alone lists them all while their point routes still return 403.
    Trace search resolves experiment read directly instead, so it denies that caller; the
    divergence is deliberate, since closing it on the others would deny callers master allows.
    """
    resolved = _bulk_requirements_in_experiments(experiment_ids, RESOURCE_TYPE_TRACE, "read")
    if resolved is None:
        return False
    anchor, requirements = resolved
    tiers = _trace_search_selects_on_tiers(filter_strings, order_by)
    return authorize(
        authenticate_request().username,
        anchor,
        [
            *requirements,
            *(
                Requirement(
                    tier,
                    "*",
                    "read",
                    fallback_if_no_grant=((RESOURCE_TYPE_EXPERIMENT, experiment_id),),
                )
                for experiment_id in experiment_ids
                for tier in tiers
            ),
        ],
    )


def validate_can_search_traces():
    args = request.args.to_dict(flat=False)
    experiment_ids = args.get("experiment_ids", [])
    return _authorize_trace_search(
        experiment_ids, request.args.get("filter", ""), order_by=args.get("order_by", [])
    )


def validate_can_search_traces_v3():
    """Only ``mlflow_experiment`` locations carry an experiment_id we can permission-check.

    ``inference_table`` and future location types map to no local experiment, so they are excluded
    and a request carrying only those is denied through
    ``_bulk_requirements_in_experiments`` returning ``None``.

    Read from the parsed proto rather than raw JSON. The handler parses with ``ParseDict``, which
    accepts lowerCamelCase aliases per list element, so a body mixing one snake_case location with
    one ``mlflowExperiment``/``experimentId`` location would hide the second experiment from
    authorization while the handler searched both.
    """
    message = _get_request_message(SearchTracesV3())
    experiment_ids = [
        location.mlflow_experiment.experiment_id
        for location in message.locations
        if location.HasField("mlflow_experiment")
        if location.mlflow_experiment.experiment_id
    ]
    return _authorize_trace_search(experiment_ids, message.filter, order_by=message.order_by)


def validate_can_batch_get_traces():
    # The after-request handler (redact_batch_trace_assessments) filters results
    # to only the traces in experiments the caller can read. This validator only
    # checks that the caller has at least one readable experiment (workspace-level
    # gate); per-trace RBAC is enforced in the response filter.
    username = authenticate_request().username
    can_read_trace = _role_based_read_predicate(
        username,
        RESOURCE_TYPE_EXPERIMENT,
        also_require=[Requirement(RESOURCE_TYPE_TRACE, "*", ACTION_NOT_DENIED)],
    )
    readable = _get_readable_resource_ids(username, RESOURCE_TYPE_EXPERIMENT)
    return can_read_trace("*") if readable is None else any(map(can_read_trace, readable))


def validate_can_delete_traces():
    """DeleteTraces: ``delete`` on the trace tier, falling back to the experiment.

    Destroys the traces and, through the assessments FK (ondelete=CASCADE), their assessments, so
    both tiers carry ``delete``. The experiment baseline is ``read``, as on every other
    sub-resource route, rather than ``delete``: a ``delete`` baseline leaves a grant on the trace
    tier able only to SUBTRACT, never to confer the one right it exists to confer, which is not
    what ``MANAGE`` means anywhere else in the model. ``DeleteRun`` already lets
    ``(run, *, MANAGE)`` delete a run with experiment ``read``; the trace tier now matches.

    Nothing that previously required experiment ``MANAGE`` is loosened. A caller holding no trace
    grant falls back to experiment ``delete``, and the assessment rung still demands authority
    over the assessments the cascade destroys, inheriting experiment ``update`` exactly as
    ``validate_can_delete_assessment`` does. The route is therefore deliberately NOT gated
    identically to ``DeleteExperiment`` any more: destroying an experiment's traces is a narrower
    act than destroying the experiment, so a tier grant may authorize it.
    """
    experiment_id = _get_request_param("experiment_id")
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
            Requirement(
                RESOURCE_TYPE_TRACE,
                "*",
                "delete",
                fallback_if_no_grant=(
                    Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "delete"),
                ),
            ),
            Requirement(
                RESOURCE_TYPE_ASSESSMENT,
                "*",
                "delete",
                fallback_if_no_grant=(
                    Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
                ),
            ),
        ],
    )


def _authorize_trace(trace_id: str, action: str) -> bool:
    trace = _fetch_or_none(_get_tracking_store().get_trace_info, trace_id)
    if trace is None:
        return False
    experiment = (RESOURCE_TYPE_EXPERIMENT, trace.experiment_id)
    # Experiment READ baseline -- see _run_requirement.
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, trace.experiment_id, "read"),
            Requirement(RESOURCE_TYPE_TRACE, "*", action, fallback_if_no_grant=(experiment,)),
        ],
    )


def validate_can_update_trace_by_trace_id():
    return _authorize_trace(_get_request_param("trace_id"), "update")


def validate_can_update_trace_by_request_id():
    return _authorize_trace(_get_request_param("request_id"), "update")


def _bulk_requirements_in_experiments(
    experiment_ids: "Sequence[str]", child_type: str, action: str
) -> "tuple[tuple[str, str], list[Requirement]] | None":
    distinct = list(dict.fromkeys(str(experiment_id) for experiment_id in experiment_ids))
    if not distinct:
        # An unscoped bulk request denies, as each of these routes already did.
        return None
    requirements: list[Requirement] = []
    for experiment_id in distinct:
        experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
        requirements.append(Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"))
        requirements.append(
            Requirement(child_type, "*", action, fallback_if_no_grant=(experiment,))
        )
    return (RESOURCE_TYPE_WORKSPACE, "*"), requirements


def _authorize_bulk_in_experiments(
    experiment_ids: "Sequence[str]", child_type: str, action: str
) -> bool:
    resolved = _bulk_requirements_in_experiments(experiment_ids, child_type, action)
    if resolved is None:
        return False
    anchor, requirements = resolved
    return authorize(authenticate_request().username, anchor, requirements)


def validate_can_create_logged_model():
    msg = _get_request_message(CreateLoggedModel())
    if not _authorize_create_in_experiment(msg.experiment_id, RESOURCE_TYPE_LOGGED_MODEL):
        return False
    # Naming a run as the model's source records the model as that run's output, which
    # `LogOutputs` only allows a user who can update the run.
    return not msg.source_run_id or _authorize_run_id(msg.source_run_id, "update")


def _assessment_trace_context(trace_id: str) -> "tuple[tuple[str, str], str] | None":
    trace = _fetch_or_none(_get_tracking_store().get_trace_info, trace_id)
    if trace is None:
        return None
    return (RESOURCE_TYPE_EXPERIMENT, trace.experiment_id), trace.experiment_id


def validate_can_get_assessment():
    """
    Reading one assessment directly. The assessment IS the subject, so a denied assessment
    tier refuses the route rather than redacting -- redaction would leave nothing to return.
    """
    resolved = _assessment_trace_context(_get_request_param("trace_id"))
    if resolved is None:
        return False
    experiment, experiment_id = resolved
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
            Requirement(RESOURCE_TYPE_TRACE, "*", "read", fallback_if_no_grant=(experiment,)),
            Requirement(RESOURCE_TYPE_ASSESSMENT, "*", "read", fallback_if_no_grant=(experiment,)),
        ],
    )


def validate_can_query_trace_metrics():
    message = _get_request_message(QueryTraceMetrics())
    experiment_ids = list(message.experiment_ids)
    resolved = _bulk_requirements_in_experiments(experiment_ids, RESOURCE_TYPE_TRACE, "read")
    if resolved is None:
        return False
    anchor, requirements = resolved
    return authorize(
        authenticate_request().username,
        anchor,
        [
            *requirements,
            *(
                Requirement(
                    RESOURCE_TYPE_ASSESSMENT,
                    "*",
                    "read",
                    fallback_if_no_grant=((RESOURCE_TYPE_EXPERIMENT, experiment_id),),
                )
                for experiment_id in experiment_ids
                if message.view_type == MetricViewType.Value("ASSESSMENTS")
            ),
        ],
    )


def validate_can_create_assessment():
    """CreateAssessment: the experiment confers the write, or a trace-tier grant does.

    Two paths, which is why this is not a plain requirement list: experiment ``update`` with
    neither tier denied, OR experiment ``read`` plus trace ``update``. ``authorize`` is a
    conjunction, so the disjunction is evaluated here -- over ONE grants load, since the duplicated
    keys deduplicate.

    Stated as a conjunction it is ``exp read`` and ``trace readable`` and ``assessment not denied``
    and (``exp update`` or ``trace update``), which is the same thing: ``exp update`` implies
    ``exp read``, and ``trace update`` implies the trace is not denied.

    The point of the disjunction is that a positive-but-insufficient trace grant must not DOWNGRADE
    an experiment EDIT holder. Carrying one requirement with the trace first would let
    ``(trace, *, READ)`` govern and refuse a caller the experiment already authorizes, because the
    first key holding any grant decides. The tier may confer the write or veto it, never weaken it.
    """
    resolved = _assessment_trace_context(_get_request_param("trace_id"))
    if resolved is None:
        return False
    experiment, experiment_id = resolved
    requirements = [
        # Addressing: the route resolves the experiment FROM the trace id, so the caller has to be
        # able to read both. ``read`` and ``not_denied`` admit the same grants (every grantable
        # positive carries ``can_read``); ``read`` states the requirement the route actually has.
        Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
        Requirement(RESOURCE_TYPE_TRACE, "*", "read", fallback_if_no_grant=(experiment,)),
        # A create is never authorized by a grant on the type being created; the tier only vetoes.
        Requirement(RESOURCE_TYPE_ASSESSMENT, "*", ACTION_NOT_DENIED),
        # Either of these confers the write. No fallback on the trace rung: an absent trace grant
        # must leave the experiment rung to speak, not inherit and answer twice.
        Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
        Requirement(RESOURCE_TYPE_TRACE, "*", "update"),
    ]
    permissions = resolve_requirements(authenticate_request().username, experiment, requirements)
    if permissions is None:
        return False
    met = [requirement_met(r, p) for r, p in zip(requirements, permissions)]
    *addressing, experiment_write, trace_write = met
    return all(addressing) and (experiment_write or trace_write)


def validate_can_update_assessment():
    """UpdateAssessment: ``update`` on the assessment tier, inheriting the experiment.

    The experiment is the assessment's parent resource, so it is the only rung of the assessment
    chain. The trace is how the route ADDRESSES the assessment -- the experiment is resolved FROM
    the trace id -- so it carries a ``read`` requirement for the resolution itself rather than a
    judgment on the assessment, matching ``validate_can_get_assessment`` and
    ``validate_can_delete_assessment``.
    """
    resolved = _assessment_trace_context(_get_request_param("trace_id"))
    if resolved is None:
        return False
    experiment, experiment_id = resolved
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
            Requirement(RESOURCE_TYPE_TRACE, "*", "read", fallback_if_no_grant=(experiment,)),
            Requirement(
                RESOURCE_TYPE_ASSESSMENT, "*", "update", fallback_if_no_grant=(experiment,)
            ),
        ],
    )


def validate_can_delete_assessment():
    """DeleteAssessment: ``delete`` on the assessment tier, inheriting experiment ``update``.

    An explicit ``(assessment, *, EDIT)`` must not delete -- ``EDIT.can_delete`` is false and a
    grant on the tier is the narrower judgment. A caller holding no assessment grant inherits
    master's level for this route, which is ``update``: master mapped it to
    ``validate_can_update_trace_by_trace_id``, not to anything requiring ``delete``. The two
    cases differ by WHICH rung governs rather than by the permission it yields, which is why the
    experiment rung names its own action.

    The trace is only how the route ADDRESSES the assessment -- the experiment is resolved FROM
    the trace id -- so it carries a ``read`` requirement for that resolution, not a rung of the
    assessment chain.
    """
    resolved = _assessment_trace_context(_get_request_param("trace_id"))
    if resolved is None:
        return False
    experiment, experiment_id = resolved
    return authorize(
        authenticate_request().username,
        experiment,
        [
            Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
            Requirement(RESOURCE_TYPE_TRACE, "*", "read", fallback_if_no_grant=(experiment,)),
            Requirement(
                RESOURCE_TYPE_ASSESSMENT,
                "*",
                "delete",
                fallback_if_no_grant=(
                    Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "update"),
                ),
            ),
        ],
    )


def validate_can_start_trace():
    return _authorize_create_in_experiment(_get_request_param("experiment_id"), RESOURCE_TYPE_TRACE)


def validate_can_read_traces_by_experiment_ids():
    """CalculateTraceFilterCorrelation: npmi and the four counts are computed over whatever the
    two filters select, so an assessment-backed filter makes those numbers assessment-derived.

    Parsed as a proto rather than read off the raw JSON because the handler parses it with
    ``ParseDict``, which accepts the lowerCamelCase aliases as well: a request spelling
    ``filterString1`` would execute a filter this gate never saw. Reading the same message the
    handler reads makes the two agree on every accepted spelling by construction.
    """
    message = _get_request_message(CalculateTraceFilterCorrelation())
    return _authorize_trace_search(
        list(message.experiment_ids),
        message.filter_string1,
        message.filter_string2,
        message.base_filter,
    )


def validate_can_start_trace_v3():
    # Read from the parsed proto, as the handler does: a structural match on raw JSON rejected the
    # lowerCamelCase spelling the handler accepts, refusing valid requests.
    message = _get_request_message(StartTraceV3())
    experiment_id = message.trace.trace_info.trace_location.mlflow_experiment.experiment_id
    if not experiment_id:
        return False
    # ``store.start_trace`` persists ``trace_info.assessments``, and the SDK routes
    # ``log_assessment`` on an active trace through here instead of ``CreateAssessment``, so
    # without this veto a denied assessment tier is bypassed by the ordinary logging path.
    extra = (
        (Requirement(RESOURCE_TYPE_ASSESSMENT, "*", ACTION_NOT_DENIED),)
        if message.trace.trace_info.assessments
        else ()
    )
    return _authorize_create_in_experiment(experiment_id, RESOURCE_TYPE_TRACE, extra)


def validate_can_link_traces_to_run():
    tracking_store = _get_tracking_store()
    run_id = _get_request_param("run_id")
    if not _authorize_run_id(run_id, "update"):
        return False
    trace_ids = (request.json or {}).get("trace_ids", [])
    try:
        trace_experiment_ids = [
            tracking_store.get_trace_info(tid).experiment_id for tid in trace_ids
        ]
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise
    return _authorize_bulk_in_experiments(trace_experiment_ids, RESOURCE_TYPE_TRACE, "read")


def validate_can_read_metric_history_bulk(run_ids=None):
    """Checks READ permission on all requested runs.

    Args:
        run_ids: Optional list of run IDs to validate. If not provided,
            extracts 'run_id' from request args (for GetMetricHistoryBulk endpoint).
    """
    if run_ids is None:
        run_ids = request.args.to_dict(flat=False).get("run_id", [])
    if not run_ids:
        raise MlflowException(
            "GetMetricHistoryBulk request must specify at least one run_id.",
            INVALID_PARAMETER_VALUE,
        )

    tracking_store = _get_tracking_store()
    # A missing run RAISES here rather than denying, as it always has on this route.
    experiment_ids = [tracking_store.get_run(run_id).info.experiment_id for run_id in run_ids]
    return _authorize_bulk_in_experiments(experiment_ids, RESOURCE_TYPE_RUN, "read")


def validate_can_read_metric_history_bulk_interval():
    """Checks READ permission on all requested runs for the bulk interval endpoint."""
    run_ids = request.args.to_dict(flat=False).get("run_ids", [])
    if not run_ids:
        raise MlflowException(
            "GetMetricHistoryBulkInterval request must specify at least one run_id.",
            INVALID_PARAMETER_VALUE,
        )
    return validate_can_read_metric_history_bulk(run_ids)


def validate_can_search_datasets():
    """Checks READ permission on all requested experiments."""
    if request.method == "POST":
        data = request.json
        experiment_ids = data.get("experiment_ids", [])
    else:
        experiment_ids = request.args.getlist("experiment_ids")

    if not experiment_ids:
        raise MlflowException(
            "SearchDatasets request must specify at least one experiment_id.",
            INVALID_PARAMETER_VALUE,
        )

    username = authenticate_request().username

    # Check permission for each experiment
    for experiment_id in experiment_ids:
        permission = _get_role_permission_or_default(
            _role_permission_for(
                username=username,
                resource_type="experiment",
                resource_key=experiment_id,
                workspace_lookup_id=experiment_id,
                workspace_fetcher=_get_tracking_store().get_experiment,
                workspace_label="experiment",
            ),
        )
        if not permission.can_read:
            return False

    return True


def validate_can_create_promptlab_run():
    """UPDATE on the experiment, vetoed by the run tier.

    The route name does not say so, but the handler creates a run, so this is a run create and
    takes the same shape as ``validate_can_create_run``.
    """
    data = request.json
    experiment_id = data.get("experiment_id")
    if not experiment_id:
        raise MlflowException(
            "CreatePromptlabRun request must specify experiment_id.",
            INVALID_PARAMETER_VALUE,
        )

    return _authorize_create_in_experiment(experiment_id, RESOURCE_TYPE_RUN)


def validate_gateway_proxy():
    """
    Allows gateway proxy requests without permission checks.
    This endpoint proxies to external services that handle their own authorization.
    """
    return True


# Review queues & label schemas
#
# Permissions inherit from the parent experiment (like runs / logged models).
# Creating a queue requires EDIT (the creator owns it); updating or deleting one
# requires MANAGE or EDIT-with-ownership (reassigning a queue's owner is
# MANAGE-only); managing label schemas (create / update / delete) requires
# MANAGE; routing work into a queue requires EDIT; reviewing through a queue
# (set / reopen status) requires EDIT plus membership in the queue's assigned-user
# pool; reads require experiment READ, with per-queue visibility narrowed by
# ``filter_list_review_queues``.
def _review_queue_permission_in_experiment(experiment_id: str, username: str) -> Permission:
    experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
    baseline = Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read")
    permissions = resolve_requirements(
        username,
        experiment,
        [
            Requirement(
                RESOURCE_TYPE_REVIEW_QUEUE,
                "*",
                ACTION_NOT_DENIED,
                fallback_if_no_grant=(experiment,),
            ),
            baseline,
        ],
    )
    # An unresolvable workspace denies, like every other anchor failure.
    if permissions is None:
        return NO_PERMISSIONS
    queue_permission, experiment_permission = permissions
    if not requirement_met(baseline, experiment_permission):
        return NO_PERMISSIONS
    return queue_permission


def _review_queue_permission(queue, username: str) -> Permission:
    return _review_queue_permission_in_experiment(queue.experiment_id, username)


def _get_permission_from_review_queue_id() -> Permission:
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    return _review_queue_permission(queue, authenticate_request().username)


def _get_permission_from_label_schema_id() -> Permission:
    schema = _get_tracking_store().get_label_schema(_get_request_param("schema_id"))
    username = authenticate_request().username
    return _get_experiment_permission(schema.experiment_id, username)


def _review_queue_has_member(queue, username: str) -> bool:
    # Assigned users are normalized at write time, so normalize only the incoming name.
    target = (username or "").strip().lower()
    return target in queue.users


def _is_review_queue_owner(queue, username: str) -> bool:
    # ``created_by`` is stored case-preserved; compare case-insensitively.
    owner = (queue.created_by or "").strip().lower()
    return bool(owner) and owner == (username or "").strip().lower()


def _can_own_or_manage_review_queue(queue, username: str) -> bool:
    """Owner-level access to a queue: experiment MANAGE, or experiment EDIT and
    you own the queue (``created_by``). Ownership amplifies EDIT — it is never a
    substitute for it.
    """
    perm = _review_queue_permission(queue, username)
    if perm.can_manage:
        return True
    return perm.can_update and _is_review_queue_owner(queue, username)


def _can_delete_or_prune_review_queue(queue, username: str) -> bool:
    """Whether the user may delete the queue or remove its items (un-assign work).

    A manager may act on any queue; an EDIT owner only on their own CUSTOM queue (a
    USER queue's lifecycle is a manager's responsibility, never its assignee's).
    """
    from mlflow.genai.review_queues import ReviewQueueType

    perm = _review_queue_permission(queue, username)
    if perm.can_manage:
        return True
    return (
        perm.can_update
        and _is_review_queue_owner(queue, username)
        and queue.queue_type == ReviewQueueType.CUSTOM
    )


def _parse_update_review_queue_request() -> UpdateReviewQueue:
    """Parse the ``UpdateReviewQueue`` request body once for the gate to inspect.

    Field presence is read from the parsed proto, not raw JSON keys, so protobuf
    JSON's camelCase aliases (e.g. ``newOwner``) are detected the same way the
    handler reads them; a raw-key scan would miss the camelCase form.
    """
    body = request.get_json(silent=True)
    message = UpdateReviewQueue()
    parse_dict(body if isinstance(body, dict) else {}, message)
    return message


def _registered_username_match(name: object) -> str | None:
    """The registered user whose name equals ``name`` (case-insensitive), or None.

    User queues are named after their user (lowercased by ``normalize_user``), so a
    custom queue or a rename that takes a username shadows that user's personal
    queue. The match is intentionally case-insensitive — broader than the store's
    case-sensitive name uniqueness — so a look-alike like ``"Alice"`` is rejected
    too, not just the exact ``"alice"`` that would hard-collide and lock the user out.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    target = name.strip().lower()
    return next(
        (u.username for u in store.list_users() if u.username.strip().lower() == target), None
    )


def _reject_create_review_queue_shadowing_user():
    """Reject creating a CUSTOM queue whose name is a registered username."""
    from mlflow.genai.review_queues import ReviewQueueType

    body = request.get_json(silent=True)
    message = CreateReviewQueue()
    parse_dict(body if isinstance(body, dict) else {}, message)
    # Only CUSTOM queues choose an arbitrary name; a USER queue *is* its username.
    # Compare the raw proto enum (an unset queue_type is 0/UNSPECIFIED, which
    # `from_proto` would reject) so a non-CUSTOM request just skips the check.
    if message.queue_type != ReviewQueueType.CUSTOM.to_proto():
        return
    if (matched := _registered_username_match(message.name)) is not None:
        raise MlflowException.invalid_parameter_value(
            f"'{matched}' is a registered user. A custom review queue cannot use a "
            "username as its name; assign that user to a queue instead.",
        )


def _reject_rename_review_queue_shadowing_user(queue, message):
    """Reject renaming a CUSTOM queue onto a registered username.

    User queues can't be renamed at all (the store rejects that), so this only
    concerns a CUSTOM queue being renamed onto a username.
    """
    from mlflow.genai.review_queues import ReviewQueueType

    if queue.queue_type != ReviewQueueType.CUSTOM or not message.HasField("name"):
        return
    if (matched := _registered_username_match(message.name)) is not None:
        raise MlflowException.invalid_parameter_value(
            f"'{matched}' is a registered user. A custom review queue cannot be "
            "renamed to a username; assign that user to a queue instead.",
        )


def validate_can_create_review_queue():
    # Creating (and thereby owning) a queue requires experiment EDIT, and is vetoable on the
    # review_queue type -- the queue being created cannot itself authorize it.
    permission = _authorize_create_in_experiment(
        _get_request_param("experiment_id"), RESOURCE_TYPE_REVIEW_QUEUE
    )
    # A custom queue may not take a registered username, which would shadow that
    # user's personal queue. Only enforced once the caller is authorized.
    if permission:
        _reject_create_review_queue_shadowing_user()
    return permission


def validate_can_update_review_queue():
    # Editing a queue's shape (name / users / schemas) is allowed to a manager or
    # the owning EDIT user. Reassigning the owner (``new_owner``) is MANAGE-only —
    # an owner cannot transfer their own queue.
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    message = _parse_update_review_queue_request()
    if message.HasField("new_owner"):
        permission = _review_queue_permission(queue, username).can_manage
    else:
        permission = _can_own_or_manage_review_queue(queue, username)
    # A rename can't take a registered username either (same shadowing concern).
    if permission:
        _reject_rename_review_queue_shadowing_user(queue, message)
    return permission


def enforce_review_queue_name_not_username():
    """Reject a review-queue create/rename that shadows a username, for admins.

    A custom queue (or a rename) named after a registered user shadows that user's
    personal queue, so this is a data-integrity rule that applies to *every* caller,
    not a permission. Non-admins hit it inside the validators above, after the
    permission gate. Admins bypass validators entirely, so ``_before_request`` calls
    this for them. A no-op for every endpoint other than create/update review queue.
    """
    # Resolve via the dispatcher (not a raw path lookup) so this stays correct if
    # these routes ever gain a path parameter, matching how non-admins are routed.
    validator = _find_validator(request)
    if validator is validate_can_create_review_queue:
        _reject_create_review_queue_shadowing_user()
    elif validator is validate_can_update_review_queue:
        queue = _get_tracking_store().get_review_queue(
            _get_request_param("queue_id"), with_item_counts=False
        )
        _reject_rename_review_queue_shadowing_user(queue, _parse_update_review_queue_request())


def enforce_model_name_rules():
    """Apply the validators' model-name checks to admins, who skip the validators."""
    validator = _find_validator(request)
    if validator is validate_can_create_registered_model:
        _reject_wildcard_model_name(_get_request_message(CreateRegisteredModel()).name)
    elif validator is validate_can_rename_registered_model:
        _enforce_rename_name_rules()
    elif validator is validate_can_delete_registered_model_or_prompt_cascade:
        if target := _registered_model_or_prompt_target():
            _require_stored_name_spelling(_get_request_param("name"), target[1])
            _reject_delete_with_named_role_grants(target[1])


def validate_can_remove_items_from_review_queue():
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    return _can_delete_or_prune_review_queue(queue, username)


def validate_can_delete_review_queue():
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    return _can_delete_or_prune_review_queue(queue, username)


def validate_can_add_items_to_review_queue():
    # Adding items (flag-for-review) is open to any EDITor, unlike removing them.
    return _get_permission_from_review_queue_id().can_update


def validate_can_get_or_create_user_queue():
    return _authorize_create_in_experiment(
        _get_request_param("experiment_id"), RESOURCE_TYPE_REVIEW_QUEUE
    )


def validate_can_view_review_queue():
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    perm = _review_queue_permission(queue, username)
    if not perm.can_read:
        return False
    if perm.can_manage or _review_queue_has_member(queue, username):
        return True
    return perm.can_update and _is_review_queue_owner(queue, username)


def validate_can_view_review_queue_by_name():
    experiment_id = _get_request_param("experiment_id")
    username = authenticate_request().username
    perm = _review_queue_permission_in_experiment(experiment_id, username)
    if not perm.can_read:
        return False
    if perm.can_manage:
        return True
    queue = _get_tracking_store().get_review_queue_by_name(
        experiment_id, name=_get_request_param("name"), with_item_counts=False
    )
    return _review_queue_has_member(queue, username) or (
        perm.can_update and _is_review_queue_owner(queue, username)
    )


def validate_can_set_review_queue_item_assignees():
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    return _can_own_or_manage_review_queue(queue, username)


def validate_can_review_queue_item():
    # Submitting / reopening review work: EDIT on the queue plus membership in its
    # assigned-user pool (even a manager must assign themselves first).
    username = authenticate_request().username
    queue = _get_tracking_store().get_review_queue(
        _get_request_param("queue_id"), with_item_counts=False
    )
    perm = _review_queue_permission(queue, username)
    return perm.can_update and _review_queue_has_member(queue, username)


def validate_can_create_label_schema():
    return _get_permission_from_experiment_id().can_manage


def validate_can_read_label_schema():
    return _get_permission_from_label_schema_id().can_read


def validate_can_manage_label_schema():
    return _get_permission_from_label_schema_id().can_manage


def filter_list_review_queues(resp: Response) -> None:
    """Narrow a ``ListReviewQueues`` response to queues the caller may see.

    A server admin, or any caller whose governing permission carries EDIT (or MANAGE), sees every
    queue. The list tier is deliberately BROADER than the detail tier -- a row exposes only a
    queue's name, type, owner, timestamps, assigned users, schema ids and item counts, while
    opening one is separately gated by ``validate_can_view_review_queue``. A READ-only caller sees
    only queues they are assigned to.

    That deliberate breadth means the two are NOT mirrors: an experiment EDITor is listed queues
    they can neither manage, own, nor belong to, and opening those 403s. Upstream behaves the same
    way, so it is left alone here.

    What this DOES share with the detail gate is the tier: both resolve
    ``_review_queue_permission_in_experiment``, so a queue-tier grant reaches both. Otherwise
    ``(review_queue, "*", DENY)`` would 403 every open while still listing every row, and a queue
    MANAGE grant would open queues the list had hidden.
    """
    if sender_is_admin():
        return

    response_message = ListReviewQueues.Response()
    parse_dict(resp.json, response_message)

    username = authenticate_request().username
    # Every row shares the request's experiment and review_queue grain is wildcard-only, so one
    # resolution governs the whole response.
    experiment_id = _get_request_param("experiment_id")
    perm = _review_queue_permission_in_experiment(experiment_id, username)
    if perm.can_read and perm.can_update:
        return

    visible = (
        [q for q in response_message.review_queues if _review_queue_has_member(q, username)]
        if perm.can_read
        else []
    )
    response_message.ClearField("review_queues")
    response_message.review_queues.extend(visible)
    resp.data = message_to_json(response_message)


BEFORE_REQUEST_HANDLERS = {
    # Routes for experiments
    CreateExperiment: validate_can_create_experiment,
    SearchExperiments: _allow_authenticated,
    GetExperiment: validate_can_read_experiment,
    GetExperimentByName: validate_can_read_experiment_by_name,
    DeleteExperiment: validate_can_delete_experiment,
    RestoreExperiment: validate_can_delete_experiment,
    UpdateExperiment: validate_can_update_experiment,
    SetExperimentTag: validate_can_set_experiment_tag,
    DeleteExperimentTag: validate_can_delete_experiment_tag,
    # Routes for runs
    CreateRun: validate_can_create_run,
    GetRun: validate_can_read_run,
    DeleteRun: validate_can_delete_run,
    RestoreRun: validate_can_delete_run,
    UpdateRun: validate_can_update_run,
    LogMetric: validate_can_log_metric,
    LogBatch: validate_can_log_batch,
    LogInputs: validate_can_log_inputs,
    LogModel: validate_can_update_run,
    LogOutputs: validate_can_log_outputs,
    SetTag: validate_can_update_run,
    DeleteTag: validate_can_update_run,
    LogParam: validate_can_update_run,
    GetMetricHistory: validate_can_read_run,
    ListArtifacts: validate_can_read_run,
    # Minting a presigned download URL grants direct read access to a run's
    # artifacts, so it requires the same per-run READ permission as the
    # proxied artifact download paths.
    CreatePresignedDownloadUrl: validate_can_read_run,
    # Minting a presigned upload URL grants direct WRITE access to the owning
    # resource's artifacts (a run's or a logged model's), so it requires the
    # corresponding UPDATE permission.
    CreatePresignedUploadUrl: validate_can_update_run_or_logged_model,
    # Routes for model registry (shared with prompts — dispatch via
    # `_get_permission_from_registered_model_or_prompt_name`).
    CreateRegisteredModel: validate_can_create_registered_model,
    GetRegisteredModel: _validate_can_read_registered_model_or_prompt,
    DeleteRegisteredModel: validate_can_delete_registered_model_or_prompt_cascade,
    UpdateRegisteredModel: _validate_can_update_registered_model_or_prompt,
    RenameRegisteredModel: validate_can_rename_registered_model,
    GetLatestVersions: validate_can_read_model_or_prompt_version,
    CreateModelVersion: validate_can_create_model_version,
    GetModelVersion: validate_can_read_model_or_prompt_version,
    SearchModelVersions: validate_can_search_model_versions,
    ListGatewayModelDefinitions: validate_can_list_gateway_model_definitions,
    DeleteModelVersion: validate_can_delete_model_or_prompt_version,
    UpdateModelVersion: validate_can_update_model_or_prompt_version,
    TransitionModelVersionStage: validate_can_update_model_or_prompt_version,
    GetModelVersionDownloadUri: validate_can_read_model_or_prompt_version,
    SetRegisteredModelTag: _validate_can_update_registered_model_or_prompt,
    DeleteRegisteredModelTag: _validate_can_update_registered_model_or_prompt,
    SetModelVersionTag: validate_can_update_model_or_prompt_version,
    DeleteModelVersionTag: validate_can_delete_model_or_prompt_version,
    SetRegisteredModelAlias: validate_can_set_model_or_prompt_version_alias,
    DeleteRegisteredModelAlias: validate_can_delete_model_or_prompt_version_alias,
    GetModelVersionByAlias: validate_can_read_model_or_prompt_version,
    # Routes for scorers
    RegisterScorer: validate_can_register_scorer,
    ListScorers: validate_can_read_scorer_list,
    GetScorer: validate_can_read_scorer,
    DeleteScorer: validate_can_delete_scorer,
    ListScorerVersions: validate_can_read_scorer,
    # Routes for gateway secrets
    CreateGatewaySecret: validate_can_create_gateway_secret,
    GetGatewaySecretInfo: validate_can_read_gateway_secret,
    UpdateGatewaySecret: validate_can_update_gateway_secret,
    DeleteGatewaySecret: validate_can_delete_gateway_secret,
    # Routes for gateway endpoints
    CreateGatewayEndpoint: validate_can_create_gateway_endpoint,
    GetGatewayEndpoint: validate_can_read_gateway_endpoint,
    UpdateGatewayEndpoint: validate_can_update_gateway_endpoint,
    DeleteGatewayEndpoint: validate_can_delete_gateway_endpoint,
    # Routes for gateway model definitions
    CreateGatewayModelDefinition: validate_can_create_gateway_model_definition,
    GetGatewayModelDefinition: validate_can_read_gateway_model_definition,
    UpdateGatewayModelDefinition: validate_can_update_gateway_model_definition,
    DeleteGatewayModelDefinition: validate_can_delete_gateway_model_definition,
    # Budget-policy writes are admin-only; reads (get/list/windows) require visibility
    # of the request workspace.
    CreateGatewayBudgetPolicy: sender_is_admin,
    UpdateGatewayBudgetPolicy: sender_is_admin,
    DeleteGatewayBudgetPolicy: sender_is_admin,
    GetGatewayBudgetPolicy: validate_can_view_request_workspace,
    ListGatewayBudgetPolicies: validate_can_view_request_workspace,
    ListGatewayBudgetWindows: validate_can_view_request_workspace,
    # Standalone guardrail CRUD is admin-only; endpoint-attached routes gate on the endpoint.
    CreateGatewayGuardrail: sender_is_admin,
    GetGatewayGuardrail: sender_is_admin,
    ListGatewayGuardrails: sender_is_admin,
    DeleteGatewayGuardrail: sender_is_admin,
    AddGuardrailToEndpoint: validate_can_add_guardrail_to_gateway_endpoint,
    RemoveGuardrailFromEndpoint: validate_can_remove_guardrail_from_gateway_endpoint,
    UpdateEndpointGuardrailConfig: validate_can_update_gateway_endpoint_guardrail_config,
    ListEndpointGuardrailConfigs: validate_can_read_gateway_endpoint_guardrail_configs,
    # Routes for gateway endpoint-model mappings
    AttachModelToGatewayEndpoint: validate_can_attach_model_to_gateway_endpoint,
    DetachModelFromGatewayEndpoint: validate_can_detach_model_from_gateway_endpoint,
    # Routes for gateway endpoint bindings
    CreateGatewayEndpointBinding: validate_can_create_gateway_endpoint_binding,
    DeleteGatewayEndpointBinding: validate_can_delete_gateway_endpoint_binding,
    ListGatewayEndpointBindings: validate_can_list_gateway_endpoint_bindings,
    # Routes for gateway endpoint tags
    SetGatewayEndpointTag: validate_can_set_gateway_endpoint_tag,
    DeleteGatewayEndpointTag: validate_can_delete_gateway_endpoint_tag,
    # Routes for prompt optimization jobs
    CreatePromptOptimizationJob: validate_can_create_prompt_optimization_job,
    GetPromptOptimizationJob: validate_can_read_prompt_optimization_job,
    SearchPromptOptimizationJobs: validate_can_read_experiment,
    CancelPromptOptimizationJob: validate_can_update_prompt_optimization_job,
    DeletePromptOptimizationJob: validate_can_delete_prompt_optimization_job,
    # Routes for traces
    StartTrace: validate_can_start_trace,
    StartTraceV3: validate_can_start_trace_v3,
    EndTrace: validate_can_update_trace_by_request_id,
    GetTraceInfo: validate_can_read_trace_by_request_id,
    GetTraceInfoV3: validate_can_read_trace_by_trace_id,
    GetTrace: validate_can_read_trace_by_trace_id,
    SearchTraces: validate_can_search_traces,
    SearchTracesV3: validate_can_search_traces_v3,
    BatchGetTraces: validate_can_batch_get_traces,
    BatchGetTraceInfos: validate_can_batch_get_traces,
    DeleteTraces: validate_can_delete_traces,
    DeleteTracesV3: validate_can_delete_traces,
    SetTraceTag: validate_can_update_trace_by_request_id,
    SetTraceTagV3: validate_can_update_trace_by_trace_id,
    DeleteTraceTag: validate_can_update_trace_by_request_id,
    DeleteTraceTagV3: validate_can_update_trace_by_trace_id,
    LinkTracesToRun: validate_can_link_traces_to_run,
    LinkPromptsToTrace: validate_can_update_trace_by_trace_id,
    CalculateTraceFilterCorrelation: validate_can_read_traces_by_experiment_ids,
    QueryTraceMetrics: validate_can_query_trace_metrics,
    CreateAssessment: validate_can_create_assessment,
    GetAssessmentRequest: validate_can_get_assessment,
    UpdateAssessment: validate_can_update_assessment,
    DeleteAssessment: validate_can_delete_assessment,
    # Routes for review queues
    CreateReviewQueue: validate_can_create_review_queue,
    GetReviewQueue: validate_can_view_review_queue,
    GetReviewQueueByName: validate_can_view_review_queue_by_name,
    GetOrCreateUserQueue: validate_can_get_or_create_user_queue,
    ListReviewQueues: validate_can_read_experiment,
    UpdateReviewQueue: validate_can_update_review_queue,
    DeleteReviewQueue: validate_can_delete_review_queue,
    AddItemsToReviewQueue: validate_can_add_items_to_review_queue,
    RemoveItemsFromReviewQueue: validate_can_remove_items_from_review_queue,
    ListReviewQueueItems: validate_can_view_review_queue,
    SetReviewQueueItemStatus: validate_can_review_queue_item,
    # Routes for label schemas (review questions)
    CreateLabelSchema: validate_can_create_label_schema,
    GetLabelSchema: validate_can_read_label_schema,
    GetLabelSchemaByName: validate_can_read_experiment,
    ListLabelSchemas: validate_can_read_experiment,
    UpdateLabelSchema: validate_can_manage_label_schema,
    DeleteLabelSchema: validate_can_manage_label_schema,
    # Workspace routes
    ListWorkspaces: None,
    CreateWorkspace: sender_is_admin,
    GetWorkspace: validate_can_view_workspace,
    UpdateWorkspace: sender_is_admin,
    DeleteWorkspace: sender_is_admin,
}


def _scope_mcp_server_list(request: StarletteRequest, username: str) -> None:
    _scope_mcp_server_search_query(
        request, username, scope_key="name", state_key=SCOPED_MCP_SERVER_FILTER
    )


def _scope_mcp_access_endpoint_list(request: StarletteRequest, username: str) -> None:
    _scope_mcp_server_search_query(
        request, username, scope_key="server_name", state_key=SCOPED_MCP_ACCESS_ENDPOINT_FILTER
    )


# FastAPI analogue of REQUEST_SCOPE_HANDLERS: each entry is a (path_matcher, scoper) pair.
# The middleware loops over this table for GET requests instead of encoding per-route checks.
FASTAPI_REQUEST_SCOPE_HANDLERS: list[
    tuple[
        Callable[[str], bool],
        Callable[[StarletteRequest, str], None],
    ]
] = [
    (
        lambda path: path in get_mcp_server_api_route_prefixes(),
        _scope_mcp_server_list,
    ),
    (
        lambda path: any(
            path == f"{prefix}/endpoints" for prefix in get_mcp_server_api_route_prefixes()
        ),
        _scope_mcp_access_endpoint_list,
    ),
]


def get_before_request_handler(request_class):
    return BEFORE_REQUEST_HANDLERS.get(request_class)


@functools.lru_cache(maxsize=None)
def _re_compile_path(path: str) -> re.Pattern:
    """
    Convert a path with angle brackets to a regex pattern. For example,
    "/api/2.0/experiments/<experiment_id>" becomes "/api/2.0/experiments/([^/]+)".
    """
    return re.compile(re.sub(r"<([^>]+)>", r"([^/]+)", path))


BEFORE_REQUEST_VALIDATORS = {
    (http_path, method): handler
    for http_path, handler, methods in get_endpoints(get_before_request_handler)
    for method in methods
    # Online scoring config endpoints are registered with view functions in the
    # handler slot, so they cannot flow through this comprehension. Explicit
    # validators for them are added in the update block below.
    if "/scorers/online-config" not in http_path
    # ``get_endpoints`` hardcodes the view function as the handler for explicitly
    # defined endpoints (e.g. ``/mlflow/genai/evaluate/invoke``), ignoring the selector we
    # pass. Keep only genuine auth validators so a view function like
    # ``_invoke_genai_evaluate_handler`` isn't mistakenly invoked as a before-request
    # validator (which would run the endpoint's side effects — creating runs and
    # submitting jobs — a second time, before the real handler runs).
    and handler in BEFORE_REQUEST_HANDLERS.values()
}

# Auth-related routes
BEFORE_REQUEST_VALIDATORS.update({
    (SIGNUP, "GET"): validate_can_create_user,
    # The /signup form submits here, so it takes the same check as CREATE_USER.
    (CREATE_USER_UI, "POST"): validate_can_create_user,
    (GET_USER, "GET"): validate_can_read_user,
    (AJAX_GET_USER, "GET"): validate_can_read_user,
    # /current returns only the authenticated user's own identity — any
    # authenticated user may read it.
    (GET_CURRENT_USER, "GET"): lambda: True,
    (AJAX_GET_CURRENT_USER, "GET"): lambda: True,
    # Same goes for /current/permissions.
    (LIST_CURRENT_USER_PERMISSIONS, "GET"): lambda: True,
    (AJAX_LIST_CURRENT_USER_PERMISSIONS, "GET"): lambda: True,
    (LIST_USERS, "GET"): validate_can_list_users,
    (AJAX_LIST_USERS, "GET"): validate_can_list_users,
    (CREATE_USER, "POST"): validate_can_create_user,
    (AJAX_CREATE_USER, "POST"): validate_can_create_user,
    (UPDATE_USER_PASSWORD, "PATCH"): validate_can_update_user_password,
    (AJAX_UPDATE_USER_PASSWORD, "PATCH"): validate_can_update_user_password,
    (UPDATE_USER_ADMIN, "PATCH"): validate_can_update_user_admin,
    (AJAX_UPDATE_USER_ADMIN, "PATCH"): validate_can_update_user_admin,
    (DELETE_USER, "DELETE"): validate_can_delete_user,
    (AJAX_DELETE_USER, "DELETE"): validate_can_delete_user,
})

# Role management routes (RBAC)
BEFORE_REQUEST_VALIDATORS.update({
    (CREATE_ROLE, "POST"): validate_can_manage_roles,
    (AJAX_CREATE_ROLE, "POST"): validate_can_manage_roles,
    (GET_ROLE, "GET"): validate_can_view_roles,
    (AJAX_GET_ROLE, "GET"): validate_can_view_roles,
    (LIST_ROLES, "GET"): validate_can_list_roles,
    (AJAX_LIST_ROLES, "GET"): validate_can_list_roles,
    (UPDATE_ROLE, "PATCH"): validate_can_manage_roles,
    (AJAX_UPDATE_ROLE, "PATCH"): validate_can_manage_roles,
    (DELETE_ROLE, "DELETE"): validate_can_manage_roles,
    (AJAX_DELETE_ROLE, "DELETE"): validate_can_manage_roles,
    (ADD_ROLE_PERMISSION, "POST"): validate_can_manage_roles,
    (AJAX_ADD_ROLE_PERMISSION, "POST"): validate_can_manage_roles,
    (REMOVE_ROLE_PERMISSION, "DELETE"): validate_can_manage_roles,
    (AJAX_REMOVE_ROLE_PERMISSION, "DELETE"): validate_can_manage_roles,
    (LIST_ROLE_PERMISSIONS, "GET"): validate_can_view_roles,
    (AJAX_LIST_ROLE_PERMISSIONS, "GET"): validate_can_view_roles,
    (UPDATE_ROLE_PERMISSION, "PATCH"): validate_can_manage_roles,
    (AJAX_UPDATE_ROLE_PERMISSION, "PATCH"): validate_can_manage_roles,
    (ASSIGN_ROLE, "POST"): validate_can_manage_roles,
    (AJAX_ASSIGN_ROLE, "POST"): validate_can_manage_roles,
    (UNASSIGN_ROLE, "DELETE"): validate_can_manage_roles,
    (AJAX_UNASSIGN_ROLE, "DELETE"): validate_can_manage_roles,
    (LIST_USER_ROLES, "GET"): validate_can_view_user_roles,
    (AJAX_LIST_USER_ROLES, "GET"): validate_can_view_user_roles,
    # Same authorization shape as ``LIST_USER_ROLES``: super admins
    # bypass; self can view their own grants; workspace admins can
    # view grants for users in workspaces they administer.
    (LIST_USER_PERMISSIONS, "GET"): validate_can_view_user_roles,
    (AJAX_LIST_USER_PERMISSIONS, "GET"): validate_can_view_user_roles,
    (LIST_ROLE_USERS, "GET"): validate_can_manage_roles,
    (AJAX_LIST_ROLE_USERS, "GET"): validate_can_manage_roles,
    # Unified per-user grant convenience APIs. ``grant`` / ``revoke`` gate on
    # per-resource MANAGE on the target resource (preserving the per-resource
    # MANAGE delegation the legacy endpoints offered, permanently). ``check``
    # uses the same self/admin/workspace-admin shape as ``LIST_USER_ROLES``.
    (GRANT_USER_PERMISSION, "POST"): validate_can_manage_resource,
    (AJAX_GRANT_USER_PERMISSION, "POST"): validate_can_manage_resource,
    (REVOKE_USER_PERMISSION, "POST"): validate_can_manage_resource,
    (AJAX_REVOKE_USER_PERMISSION, "POST"): validate_can_manage_resource,
    (GET_USER_PERMISSION, "GET"): validate_can_get_user_permission,
    (AJAX_GET_USER_PERMISSION, "GET"): validate_can_get_user_permission,
})

# Flask routes (no proto mapping)
BEFORE_REQUEST_VALIDATORS.update({
    (GET_ARTIFACT, "GET"): validate_can_read_run_artifact,
    (UPLOAD_ARTIFACT, "POST"): validate_can_update_run_artifact,
    (GET_MODEL_VERSION_ARTIFACT, "GET"): validate_can_read_model_version_artifact,
    (GET_TRACE_ARTIFACT, "GET"): validate_can_read_trace_artifact,
    (GET_TRACE_ARTIFACT_V3, "GET"): validate_can_read_trace_artifact,
    (GET_METRIC_HISTORY_BULK, "GET"): validate_can_read_metric_history_bulk,
    (GET_METRIC_HISTORY_BULK_INTERVAL, "GET"): validate_can_read_metric_history_bulk_interval,
    (GET_METRIC_HISTORY_BULK_INTERVAL_REST, "GET"): validate_can_read_metric_history_bulk_interval,
    (SEARCH_DATASETS, "POST"): validate_can_search_datasets,
    (CREATE_PROMPTLAB_RUN, "POST"): validate_can_create_promptlab_run,
    (GATEWAY_PROXY, "GET"): validate_gateway_proxy,
    (GATEWAY_PROXY, "POST"): validate_gateway_proxy,
    # INVOKE_SCORER applies a scorer to EXISTING traces and creates no run, despite what
    # the grouping below suggests; it reads traces and may write assessments.
    (INVOKE_SCORER, "POST"): validate_can_invoke_scorer,
    (UPDATE_SCORER_TAGS, "POST"): validate_can_update_scorer_tags,
    (AJAX_UPDATE_SCORER_TAGS, "POST"): validate_can_update_scorer_tags,
    (AUTO_ASSIGN_REVIEW_QUEUE_ITEMS, "POST"): validate_can_set_review_queue_item_assignees,
    (AJAX_AUTO_ASSIGN_REVIEW_QUEUE_ITEMS, "POST"): validate_can_set_review_queue_item_assignees,
    (SET_REVIEW_QUEUE_ITEM_ASSIGNEES, "POST"): validate_can_set_review_queue_item_assignees,
    (AJAX_SET_REVIEW_QUEUE_ITEM_ASSIGNEES, "POST"): validate_can_set_review_queue_item_assignees,
    # The schedule dialog calls this right after writing the schedule as experiment tags, and
    # it writes the schedule state back as tags, so it takes the same check as SetExperimentTag.
    (SYNC_ISSUE_DETECTION_SCHEDULE_STATE, "POST"): validate_can_update_experiment,
    (INVOKE_GENAI_EVALUATE, "POST"): validate_can_invoke_genai_evaluate,
    # Demo: generate needs create rights in the request workspace; delete is admin-only.
    (DEMO_GENERATE, "POST"): validate_can_generate_demo,
    (DEMO_DELETE, "POST"): sender_is_admin,
    # Discovery + config back the gateway UI for any signed-in user: static capability
    # lists and provider/secret setup shapes, with no tenant-scoped secret material.
    (GATEWAY_SUPPORTED_PROVIDERS, "GET"): _allow_authenticated,
    (GATEWAY_SUPPORTED_MODELS, "GET"): _allow_authenticated,
    (GATEWAY_PROVIDER_CONFIG, "GET"): _allow_authenticated,
    (GATEWAY_SECRETS_CONFIG, "GET"): _allow_authenticated,
    # The web UI itself, for any signed-in user: the SPA shell, the server version
    # string the bundle reads, and the UI's own telemetry config. None carries
    # tenant-scoped data, and none has a permission that could sensibly be checked.
    # Without an entry here the fail-closed net denies them, and a non-admin's browser
    # gets "Permission denied" instead of MLflow. ``/static-files/<path>`` already serves
    # that same shell unauthenticated via ``_UNPROTECTED_PATH_PREFIXES``.
    #
    # HOME and SERVER_VERSION are bare paths and take the static prefix here;
    # UI_TELEMETRY comes from ``_get_ajax_path``, which has already applied it.
    (_add_static_prefix(HOME), "GET"): _allow_authenticated,
    (_add_static_prefix(SERVER_VERSION), "GET"): _allow_authenticated,
    (UI_TELEMETRY, "GET"): _allow_authenticated,
    (UI_TELEMETRY, "POST"): _allow_authenticated,
    # Online scoring configuration (excluded from the auto generated map above).
    (ONLINE_SCORING_CONFIGS, "GET"): validate_can_read_online_scoring_configs,
    (AJAX_ONLINE_SCORING_CONFIGS, "GET"): validate_can_read_online_scoring_configs,
    (ONLINE_SCORING_CONFIG, "PUT"): validate_can_update_online_scoring_config,
    (AJAX_ONLINE_SCORING_CONFIG, "PUT"): validate_can_update_online_scoring_config,
})

# Trace endpoints with path parameters (e.g. /mlflow/traces/<request_id>/tags) require
# regex matching — the BEFORE_REQUEST_VALIDATORS exact-match lookup won't find them when
# the real request path contains an actual trace/request ID instead of the template name.
TRACE_PARAMETERIZED_BEFORE_REQUEST_VALIDATORS = {
    (_re_compile_path(path), method): handler
    for (path, method), handler in BEFORE_REQUEST_VALIDATORS.items()
    if "<" in path and "/mlflow/traces/" in path
}

# Workspace endpoints with a path parameter (e.g. /mlflow/workspaces/<workspace_name>) need
# regex matching for the same reason as the trace endpoints above.
WORKSPACE_PARAMETERIZED_BEFORE_REQUEST_VALIDATORS = {
    (_re_compile_path(path), method): handler
    for (path, method), handler in BEFORE_REQUEST_VALIDATORS.items()
    if "<" in path and "/mlflow/workspaces/" in path
}

LOGGED_MODEL_BEFORE_REQUEST_HANDLERS = {
    CreateLoggedModel: validate_can_create_logged_model,
    # Request scoping authorizes experiment IDs; this gates only the
    # `source_run_id` selector, which redaction cannot cover.
    SearchLoggedModels: validate_can_search_logged_models,
    GetLoggedModel: validate_can_read_logged_model,
    DeleteLoggedModel: validate_can_delete_logged_model,
    FinalizeLoggedModel: validate_can_update_logged_model,
    DeleteLoggedModelTag: validate_can_delete_logged_model,
    SetLoggedModelTags: validate_can_update_logged_model,
    ListLoggedModelArtifacts: validate_can_read_logged_model,
    LogLoggedModelParamsRequest: validate_can_update_logged_model,
}


def get_logged_model_before_request_handler(request_class):
    return LOGGED_MODEL_BEFORE_REQUEST_HANDLERS.get(request_class)


LOGGED_MODEL_BEFORE_REQUEST_VALIDATORS = {
    # Paths for logged models contains path parameters (e.g. /mlflow/logged-models/<model_id>)
    (_re_compile_path(http_path), method): handler
    for http_path, handler, methods in get_endpoints(get_logged_model_before_request_handler)
    for method in methods
}
# The AJAX artifact download endpoint is a plain Flask route with a path parameter, so it
# can't go in routes.py/BEFORE_REQUEST_VALIDATORS (exact match) and must be added here.
LOGGED_MODEL_BEFORE_REQUEST_VALIDATORS[
    (
        _re_compile_path(_get_ajax_path("/mlflow/logged-models/<model_id>/artifacts/files")),
        "GET",
    )
] = validate_can_read_logged_model


WEBHOOK_BEFORE_REQUEST_HANDLERS = {
    CreateWebhook: sender_is_admin,
    GetWebhook: sender_is_admin,
    ListWebhooks: sender_is_admin,
    UpdateWebhook: sender_is_admin,
    DeleteWebhook: sender_is_admin,
    TestWebhook: sender_is_admin,
}


def get_webhook_before_request_handler(request_class):
    return WEBHOOK_BEFORE_REQUEST_HANDLERS.get(request_class)


WEBHOOK_BEFORE_REQUEST_VALIDATORS = {
    # Paths for webhooks contain path parameters (e.g. /mlflow/webhooks/<webhook_id>)
    (_re_compile_path(http_path), method): handler
    for http_path, handler, methods in get_service_endpoints(
        WebhookService, get_webhook_before_request_handler
    )
    for method in methods
}


# Evaluation datasets are experiment-scoped: derive permissions from the associated
# experiment(s), like runs and traces.
def _dataset_experiment_permissions():
    return _experiment_permissions_for_dataset(
        _get_request_param("dataset_id"), authenticate_request().username
    )


def _experiment_permissions_for_dataset(
    dataset_id: str, username: str
) -> tuple[list[str], Iterator[Permission]]:
    try:
        experiment_ids = _get_tracking_store().get_dataset_experiment_ids(dataset_id)
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return [], iter(())
        raise
    # A generator, so `all(...)` stops looking up grants at the first experiment that denies.
    return experiment_ids, (_get_experiment_permission(eid, username) for eid in experiment_ids)


def _can_read_dataset(dataset_id: str, username: str) -> bool:
    # Read on every linked experiment is required; a missing or unlinked dataset is denied.
    experiment_ids, permissions = _experiment_permissions_for_dataset(dataset_id, username)
    return bool(experiment_ids) and all(p.can_read for p in permissions)


def validate_can_read_dataset():
    return _can_read_dataset(_get_request_param("dataset_id"), authenticate_request().username)


def validate_can_update_dataset():
    experiment_ids, permissions = _dataset_experiment_permissions()
    return bool(experiment_ids) and all(p.can_update for p in permissions)


def validate_can_delete_dataset():
    experiment_ids, permissions = _dataset_experiment_permissions()
    return bool(experiment_ids) and all(p.can_delete for p in permissions)


def _experiment_ids_from_request(request_message) -> list[str]:
    # Use the handler's request-source normalization.
    message = _get_request_message(
        request_message,
        schema={"experiment_ids": [_assert_array, _assert_item_type_string]},
    )
    return list(message.experiment_ids)


def validate_can_create_dataset():
    experiment_ids = _experiment_ids_from_request(CreateDataset())
    username = authenticate_request().username
    return bool(experiment_ids) and all(
        _get_experiment_permission(eid, username).can_update for eid in experiment_ids
    )


def validate_can_search_evaluation_datasets():
    # Require the caller to scope the search to experiment(s) they can read, so an
    # empty request cannot enumerate every dataset on the server.
    experiment_ids = _experiment_ids_from_request(SearchEvaluationDatasets())
    username = authenticate_request().username
    return bool(experiment_ids) and all(
        _get_experiment_permission(eid, username).can_read for eid in experiment_ids
    )


def _search_readable_evaluation_datasets(
    tracking_store: SqlAlchemyTrackingStore, request_message, username: str
) -> PagedList[EvaluationDataset]:
    experiment_ids = list(request_message.experiment_ids)
    if not experiment_ids:
        # validate_can_search_evaluation_datasets requires a scope. An unscoped search would
        # also match datasets with no experiment, which only admins may read.
        raise MlflowException("Permission denied", PERMISSION_DENIED)
    filter_string = request_message.filter_string or None
    # One grants query decides READ for every experiment the matching datasets are linked to.
    can_read_experiment = _role_based_read_predicate(username, RESOURCE_TYPE_EXPERIMENT)
    linked_experiment_ids = tracking_store.search_dataset_experiment_ids(
        experiment_ids=experiment_ids, filter_string=filter_string
    )
    # The search itself requires every link of a dataset to be in the allowed list, so a
    # link added after the lookup above hides the dataset instead of going unchecked.
    return tracking_store.search_datasets(
        experiment_ids=experiment_ids,
        filter_string=filter_string,
        max_results=request_message.max_results,
        order_by=list(request_message.order_by) or None,
        page_token=request_message.page_token or None,
        allowed_experiment_ids=[
            experiment_id
            for experiment_id in linked_experiment_ids
            if can_read_experiment(experiment_id)
        ],
    )


def filter_search_evaluation_datasets(resp: Response) -> None:
    # The store returns a dataset when any of its experiments is in the search scope, but
    # reading one requires READ on all of them.
    if sender_is_admin():
        return

    request_message = _get_request_message(
        SearchEvaluationDatasets(),
        schema={
            "experiment_ids": [_assert_array],
            "filter_string": [_assert_string],
            "max_results": [_assert_intlike],
            "order_by": [_assert_array],
            "page_token": [_assert_string],
        },
    )
    username = authenticate_request().username
    tracking_store = _get_tracking_store()
    response_message = SearchEvaluationDatasets.Response()

    if isinstance(tracking_store, SqlAlchemyTrackingStore):
        # Search again with the unreadable datasets left out of the query, so the page size
        # and the page token are the same as if those datasets did not exist.
        datasets = _search_readable_evaluation_datasets(tracking_store, request_message, username)
        response_message.datasets.extend(d.to_proto() for d in datasets)
        if datasets.token:
            response_message.next_page_token = datasets.token
        resp.data = message_to_json(response_message)
        return

    # Other stores cannot filter in the query: drop the unreadable datasets from the page.
    parse_dict(resp.json, response_message)

    # Datasets in one search usually share experiments, so look up each grant once.
    @functools.cache
    def can_read_experiment(experiment_id):
        return _get_experiment_permission(experiment_id, username).can_read

    def can_read_dataset(dataset_id):
        # Same rule as _can_read_dataset: a missing or unlinked dataset is denied.
        experiment_ids, _ = _experiment_permissions_for_dataset(dataset_id, username)
        return bool(experiment_ids) and all(can_read_experiment(eid) for eid in experiment_ids)

    def readable(datasets):
        return [d for d in datasets if can_read_dataset(d.dataset_id)]

    kept = readable(response_message.datasets)
    if len(kept) == len(response_message.datasets):
        return

    # Refetch to fill the page, like the other search filters.
    page_token = response_message.next_page_token
    visited_tokens = set()
    while len(kept) < request_message.max_results and page_token:
        if page_token in visited_tokens:
            raise MlflowException("Search backend repeated a pagination token.", INTERNAL_ERROR)
        visited_tokens.add(page_token)
        refetched = tracking_store.search_datasets(
            experiment_ids=list(request_message.experiment_ids),
            filter_string=request_message.filter_string or None,
            max_results=request_message.max_results - len(kept),
            order_by=list(request_message.order_by) or None,
            page_token=page_token,
        )
        kept.extend(readable(d.to_proto() for d in refetched))
        page_token = refetched.token or ""

    del response_message.datasets[:]
    response_message.datasets.extend(kept)
    if page_token:
        response_message.next_page_token = page_token
    else:
        response_message.ClearField("next_page_token")
    resp.data = message_to_json(response_message)


def validate_can_add_dataset_to_experiments():
    # Also require UPDATE on the experiment(s) being attached, not just the dataset's
    # current ones, so a caller can't link an experiment they don't control.
    if not validate_can_update_dataset():
        return False
    username = authenticate_request().username
    added = _experiment_ids_from_request(AddDatasetToExperiments())
    return bool(added) and all(
        _get_experiment_permission(eid, username).can_update for eid in added
    )


# {dataset_id}-based routes; regex-matched (path parameters).
DATASET_BEFORE_REQUEST_HANDLERS = {
    GetDataset: validate_can_read_dataset,
    DeleteDataset: validate_can_delete_dataset,
    SetDatasetTags: validate_can_update_dataset,
    DeleteDatasetTag: validate_can_update_dataset,
    UpsertDatasetRecords: validate_can_update_dataset,
    GetDatasetRecords: validate_can_read_dataset,
    DeleteDatasetRecords: validate_can_update_dataset,
    GetDatasetExperimentIds: validate_can_read_dataset,
    AddDatasetToExperiments: validate_can_add_dataset_to_experiments,
    RemoveDatasetFromExperiments: validate_can_update_dataset,
}


def get_dataset_before_request_handler(request_class):
    return DATASET_BEFORE_REQUEST_HANDLERS.get(request_class)


DATASET_BEFORE_REQUEST_VALIDATORS = {
    (_re_compile_path(http_path), method): handler
    for http_path, handler, methods in get_endpoints(get_dataset_before_request_handler)
    for method in methods
    if handler in DATASET_BEFORE_REQUEST_HANDLERS.values()
}


# create/search have no path parameters; register them in the exact-match table so the
# {dataset_id} regex can't shadow /datasets/search or /datasets/create.
DATASET_EXACT_BEFORE_REQUEST_HANDLERS = {
    CreateDataset: validate_can_create_dataset,
    SearchEvaluationDatasets: validate_can_search_evaluation_datasets,
}


def get_dataset_exact_before_request_handler(request_class):
    return DATASET_EXACT_BEFORE_REQUEST_HANDLERS.get(request_class)


BEFORE_REQUEST_VALIDATORS.update({
    (http_path, method): handler
    for http_path, handler, methods in get_endpoints(get_dataset_exact_before_request_handler)
    for method in methods
    if handler in DATASET_EXACT_BEFORE_REQUEST_HANDLERS.values()
})


# Issues are experiment-scoped: authorize from the associated experiment.
def _issue_experiment_permission():
    issue_id = _get_request_param("issue_id")
    username = authenticate_request().username
    experiment_id = _get_tracking_store().get_issue(issue_id).experiment_id
    return _get_experiment_permission(experiment_id, username)


def validate_can_read_issue():
    try:
        return _issue_experiment_permission().can_read
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise


def validate_can_update_issue():
    try:
        return _issue_experiment_permission().can_update
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise


def validate_can_create_issue():
    # Use the same normalizer as the handler so a legacy double-encoded body is decoded
    # rather than crashing the auth check with a 500 (a str has no .get).
    experiment_id = _get_normalized_request_json().get("experiment_id")
    if not experiment_id:
        return False
    username = authenticate_request().username
    return _get_experiment_permission(experiment_id, username).can_update


def validate_can_search_issues():
    """Read the parsed proto rather than the raw JSON.

    The field is ``filter_string``, not ``filter``, and the handler parses with ``ParseDict``, which
    also accepts the ``filterString`` alias. Reading ``filter`` off the body therefore saw nothing
    for either real spelling, so a normal ``source_run_id`` selector ran without the veto. Reading
    the same message the handler reads makes the two agree on every accepted spelling.
    """
    message = _get_request_message(SearchIssues())
    if not message.experiment_id:
        return False
    username = authenticate_request().username
    if not _get_experiment_permission(message.experiment_id, username).can_read:
        return False
    # `source_run_id` names a run, so filtering on it is a run-membership oracle regardless of
    # whether `issue` is itself a grantable type.
    if not _issue_filter_selects_run(message.filter_string):
        return True
    return _run_tier_not_denied_in_workspace(username)


def validate_can_detect_issues():
    """
    Detection creates a run in the request's experiment, so this requires what creating a run
    does. Its job then searches and reads the experiment's traces with ``filter_string`` straight
    from the store, so it also requires what searching them with that filter does. That covers
    ``trace_ids`` too, since the handler rejects a trace outside the experiment. The run decrypts
    a stored gateway secret only when the request names one in ``secret_id``, and then the caller
    also needs USE on it. A run never uses the secret saved in the experiment's detection schedule,
    so that one isn't checked here.

    The job also reads the traces' assessments and logs its own straight through the store, so an
    explicit DENY on assessments refuses the request. Absent an assessment grant the experiment
    governs, as it does for the assessments a trace read returns.
    """
    message = _get_request_message(DetectIssues())
    if not message.experiment_id:
        return False
    experiment_resource = (RESOURCE_TYPE_EXPERIMENT, message.experiment_id)
    # `read` also vetoes the job's assessment writes: every positive grant carries `can_read`, so
    # only a DENY fails it, which is what a create checks.
    assessments = Requirement(
        RESOURCE_TYPE_ASSESSMENT, "*", "read", fallback_if_no_grant=(experiment_resource,)
    )
    if not _authorize_create_in_experiment(message.experiment_id, RESOURCE_TYPE_RUN, [assessments]):
        return False
    if not _authorize_trace_search([message.experiment_id], message.filter_string):
        return False
    if message.secret_id:
        # The handler decrypts a secret named in the request, so it needs USE.
        return _get_gateway_secret_permission(message.secret_id).can_use
    return True


def validate_can_cancel_issue_detection_run():
    """
    Canceling ends the run and stops its detection job, so this requires UPDATE on the run, which
    is EDIT on its experiment, whoever started it, as on Databricks. Unlike
    ``PATCH /mlflow/jobs/cancel/<job_id>`` it doesn't also require having created the job: the
    handler only cancels a detection job of the run's own experiment, which UPDATE there covers.
    """
    return _authorize_run("update")


ISSUE_BEFORE_REQUEST_HANDLERS = {
    GetIssue: validate_can_read_issue,
    UpdateIssue: validate_can_update_issue,
    GetIssueDetectionRun: validate_can_read_run,
    CancelIssueDetectionRun: validate_can_cancel_issue_detection_run,
}


def get_issue_before_request_handler(request_class):
    return ISSUE_BEFORE_REQUEST_HANDLERS.get(request_class)


# Regex-matched (path parameter).
ISSUE_BEFORE_REQUEST_VALIDATORS = {
    (_re_compile_path(http_path), method): handler
    for http_path, handler, methods in get_endpoints(get_issue_before_request_handler)
    for method in methods
    if handler in ISSUE_BEFORE_REQUEST_HANDLERS.values()
}


ISSUE_EXACT_BEFORE_REQUEST_HANDLERS = {
    CreateIssue: validate_can_create_issue,
    SearchIssues: validate_can_search_issues,
    DetectIssues: validate_can_detect_issues,
}


def get_issue_exact_before_request_handler(request_class):
    return ISSUE_EXACT_BEFORE_REQUEST_HANDLERS.get(request_class)


# Create/search have no path parameters -> exact-match table.
BEFORE_REQUEST_VALIDATORS.update({
    (http_path, method): handler
    for http_path, handler, methods in get_endpoints(get_issue_exact_before_request_handler)
    for method in methods
    if handler in ISSUE_EXACT_BEFORE_REQUEST_HANDLERS.values()
})


_AJAX_API_PATH_PREFIX = "/ajax-api/2.0"


def _is_native_fastapi_proxy_artifact_path(path: str, method: str) -> bool:
    # Only artifact download/upload routes are served natively by FastAPI. List,
    # delete, presigned, and MPU routes still fall through to Flask and must
    # rely on Flask's existing auth flow to avoid double-invoking custom auth
    # functions.
    if method not in {"GET", "PUT"}:
        return False

    prefixes = [
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/artifacts/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/artifacts/",
    ]
    return any(path.startswith(prefix) for prefix in prefixes)


def _is_proxy_artifact_path(path: str) -> bool:
    # MlflowArtifactsService endpoints are registered at both /api/2.0/... and /ajax-api/2.0/...
    # paths (see handlers._get_paths), so we need to check both prefixes for auth validation.
    prefixes = [
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/artifacts",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/artifacts",
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/mpu/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/mpu/",
        # GetPresignedDownloadUrl mints a direct cloud-storage download URL and must
        # require the same experiment artifact READ permission as the proxied
        # /mlflow-artifacts/artifacts download path.
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/presigned/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/presigned/",
    ]
    prefixes += [_add_static_prefix(prefix) for prefix in prefixes]
    return any(path.startswith(prefix) for prefix in prefixes)


def _get_proxy_artifact_validator(
    method: str, view_args: dict[str, Any] | None
) -> Callable[[], bool] | None:
    if view_args is None:
        return validate_can_read_experiment_artifact_proxy  # List

    return {
        "GET": validate_can_read_experiment_artifact_proxy,  # Download
        "PUT": validate_can_update_experiment_artifact_proxy,  # Upload
        "DELETE": validate_can_delete_experiment_artifact_proxy,  # Delete
        "POST": validate_can_update_experiment_artifact_proxy,  # Multipart upload
    }.get(method)


def _authenticate_flask_delegation_token() -> Authorization | None:
    """Authenticate a Flask request by a signed, user-scoped Assistant delegation credential.

    The Flask counterpart of ``_authenticate_internal_delegation_token``: the classic MLflow REST
    API (experiments, runs, models, ...) is served by Flask, so an Assistant tool's ``mlflow`` calls
    reach these routes and must authenticate as the session owner here too. Returns an
    ``Authorization`` naming the delegated user so every downstream ``authenticate_request()`` call
    (in ``_before_request`` and in the per-route validators) sees the same identity, or ``None``
    when the header is absent or invalid, so the request falls through to configured authentication.
    """
    # Imported lazily so core auth does not depend on the optional Assistant feature modules at
    # import time; both are cached after the first request.
    from mlflow.server.assistant.delegation import verify_delegation_credential
    from mlflow.tracking.request_auth.assistant_delegation_request_auth_provider import (
        ASSISTANT_DELEGATION_HEADER,
    )

    username = verify_delegation_credential(request.headers.get(ASSISTANT_DELEGATION_HEADER))
    if username is None:
        return None
    # A valid signature for a user that no longer exists must not authenticate.
    try:
        store.get_user(username)
    except Exception:
        return None
    return Authorization("basic", data={"username": username, "password": ""})


def authenticate_request() -> Authorization | Response:
    """Use configured authorization function to get request authorization."""
    # An Assistant tool subprocess carries a delegation credential instead of Basic credentials, and
    # it is honored ahead of (and independent of) the configured authorization function, mirroring
    # the FastAPI path (see ``_authenticate_internal_delegation_token``).
    if delegated := _authenticate_flask_delegation_token():
        return delegated
    auth_func = get_auth_func(auth_config.authorization_function)
    return auth_func()


@functools.lru_cache(maxsize=None)
def get_auth_func(authorization_function: str) -> Callable[[], Authorization | Response]:
    """
    Import and return the specified authorization function.

    Args:
        authorization_function: A string of the form "module.submodule:auth_func"
    """
    mod_name, fn_name = authorization_function.split(":", 1)
    module = importlib.import_module(mod_name)
    return getattr(module, fn_name)


def authenticate_request_basic_auth() -> Authorization | Response:
    """Authenticate the request using basic auth."""
    if request.authorization is None:
        return make_basic_auth_response()

    username = request.authorization.username
    password = request.authorization.password
    # When the cache is disabled, don't pay the extra get_user round-trip that
    # _authenticate_cached does for the sake of cache-population — the Flask
    # path only cares about the yes/no auth decision.
    if _USER_AUTH_CACHE is None:
        if store.authenticate_user(username, password) and not _is_disabled_legacy_admin_login(
            username, password
        ):
            return request.authorization
    elif _authenticate_cached(username, password):
        return request.authorization
    # let user attempt login again
    return make_basic_auth_response()


# Job routes carry a <job_id> path parameter, so they need regex matching. Both the
# per-id fetch and cancel routes are gated on job ownership.
JOB_BEFORE_REQUEST_VALIDATORS = {
    (_re_compile_path(JOB_GET), "GET"): validate_is_job_owner,
    (_re_compile_path(JOB_CANCEL), "PATCH"): validate_is_job_owner,
}


def _deny_unmatched_route() -> bool:
    # One named object, so the coverage guard can tell a route that only hit a family's
    # fail-closed fallback from a route with a real validator.
    return False


def _find_validator(req: Request) -> Callable[[], bool] | None:
    """
    Finds the validator matching the request path and method.
    """
    if "/mlflow/logged-models" in req.path:
        # logged model routes are not registered in the app
        # so we need to check them manually
        return next(
            (
                v
                for (pat, method), v in LOGGED_MODEL_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )

    if "/mlflow/webhooks" in req.path:
        # Webhook routes contain path parameters (e.g., /mlflow/webhooks/<webhook_id>)
        # so we need regex matching
        return next(
            (
                v
                for (pat, method), v in WEBHOOK_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )

    if validator := BEFORE_REQUEST_VALIDATORS.get((req.path, req.method)):
        return validator

    # Unlike the families below, a miss here returns None rather than denying: mlflow-artifacts
    # paths can contain "/mlflow/workspaces/" and must fall through to the artifact validators.
    if "/mlflow/workspaces/" in req.path:
        return next(
            (
                v
                for (pat, method), v in WORKSPACE_PARAMETERIZED_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )

    # Whole /mlflow/datasets/ family; unknown paths under the prefix fail closed.
    if "/mlflow/datasets/" in req.path:
        validator = next(
            (
                v
                for (pat, method), v in DATASET_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )
        return validator if validator is not None else _deny_unmatched_route

    # Job routes (/mlflow/jobs/<job_id>, cancel), ownership-gated. The /mlflow/jobs/ substring
    # is a coarse gate: any path under it that isn't a real job route (including a crafted
    # /prefix/mlflow/jobs/... path) fails closed here rather than falling through, which is the
    # safe direction. Matches the sibling dataset/issue branches.
    if "/mlflow/jobs/" in req.path:
        route_validator = next(
            (
                handler
                for (pat, method), handler in JOB_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )
        return route_validator if route_validator is not None else _deny_unmatched_route

    # Whole /mlflow/issues/ family; unknown paths fail closed, except the not-yet-gated
    # routes tracked in _KNOWN_UNGATED_ROUTE_MARKERS, which fall through.
    if "/mlflow/issues/" in req.path:
        validator = next(
            (
                v
                for (pat, method), v in ISSUE_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )
        if validator is not None:
            return validator
        if not _is_known_ungated_route(req.path):
            return _deny_unmatched_route

    # Trace routes with path parameters (e.g. /mlflow/traces/<request_id>/tags).
    # Unknown paths under this prefix are denied (fail-closed) rather than skipped.
    if "/mlflow/traces/" in req.path:
        validator = next(
            (
                v
                for (pat, method), v in TRACE_PARAMETERIZED_BEFORE_REQUEST_VALIDATORS.items()
                if pat.fullmatch(req.path) and method == req.method
            ),
            None,
        )
        return validator if validator is not None else _deny_unmatched_route

    return None


# Fail-closed net: on by default; MLFLOW_BASIC_AUTH_FAIL_CLOSED=false restores fail-open.
_PUBLIC_ROUTE_SUFFIXES = (
    # Public capability discovery. No login. Do not add tenant data here.
    "/mlflow/server-info",
)

# Routes that self-authorize (e.g. filter results by the caller) rather than via a
# before-request validator.
_HANDLER_INTERNAL_AUTHZ_SUFFIXES = (
    "/mlflow/runs/search",
    "/graphql",
)

# Empty: every route family is gated. Add an entry only as a temporary, tracked
# exception for a route awaiting a validator.
_KNOWN_UNGATED_ROUTE_MARKERS = ()

# Exact native FastAPI POST routes whose handlers authenticate requests themselves.
_KNOWN_UNGATED_FASTAPI_ROUTE_MARKERS = (
    ISSUE_MERGE_WEBHOOK_PATH,  # The handler verifies the provider signature or webhook token.
)


def _is_known_ungated_fastapi_route(path: str, method: str) -> bool:
    return method == "POST" and any(
        path == _add_static_prefix(marker) for marker in _KNOWN_UNGATED_FASTAPI_ROUTE_MARKERS
    )


def _is_known_ungated_route(path: str) -> bool:
    # Anchor markers to a segment boundary: "/mlflow/issues" matches "/mlflow/issues"
    # and "/mlflow/issues/..." but not "/mlflow/issues-other".
    for marker in _KNOWN_UNGATED_ROUTE_MARKERS:
        if marker.endswith("/"):
            if marker in path:
                return True
            continue
        start = 0
        while (idx := path.find(marker, start)) != -1:
            end = idx + len(marker)
            if end == len(path) or path[end] == "/":
                return True
            start = idx + 1
    return False


_API_VERSION_PREFIX_RE = re.compile(r"/(?:ajax-)?api/\d+\.\d+")


def _matches_route_suffix(path: str, suffixes: tuple[str, ...]) -> bool:
    # Match a suffix only as a whole path (e.g. /graphql) or directly under an API
    # version prefix — never as an incidental tail of an unrelated route.
    for suffix in suffixes:
        if path == suffix:
            return True
        if path.endswith(suffix) and _API_VERSION_PREFIX_RE.fullmatch(path[: -len(suffix)]):
            return True
    return False


def _strip_static_prefix(path: str) -> str:
    static_prefix = os.environ.get(STATIC_PREFIX_ENV_VAR, "").rstrip("/")
    if static_prefix and path.startswith(static_prefix):
        return path[len(static_prefix) :]
    return path


def _authorized_outside_before_request(req) -> bool:
    # Authorized outside a before-request validator: public allowlist, a
    # self-authorizing handler, or an after-request filter.
    path = req.path
    method = req.method
    # Suffix matching anchors on the API version prefix, so strip any configured
    # static prefix first (mirroring _find_fastapi_validator); otherwise public/internal
    # routes would wrongly fail closed under --static-prefix.
    unprefixed = _strip_static_prefix(path)
    if _matches_route_suffix(unprefixed, _PUBLIC_ROUTE_SUFFIXES):
        return True
    if _matches_route_suffix(unprefixed, _HANDLER_INTERNAL_AUTHZ_SUFFIXES):
        return True
    # Only response filters authorize a route on their own. Ownership grants and
    # permission cleanups run after an already-authorized write, so their presence must
    # not exempt a route that lacks a before-request validator from the fail-closed net.
    if AFTER_REQUEST_HANDLERS.get((path, method)) in _SELF_AUTHORIZING_AFTER_REQUEST_HANDLERS:
        return True
    return any(
        pat.fullmatch(path) and m == method and handler in _SELF_AUTHORIZING_AFTER_REQUEST_HANDLERS
        for (pat, m), handler in PARAMETERIZED_AFTER_REQUEST_HANDLERS.items()
    )


@catch_mlflow_exception
def _before_request():
    if is_unprotected_route(request.path):
        return

    authorization = authenticate_request()
    if isinstance(authorization, Response):
        return authorization
    elif not isinstance(authorization, Authorization):
        raise MlflowException(
            f"Unsupported result type from {auth_config.authorization_function}: "
            f"'{type(authorization).__name__}'",
            INTERNAL_ERROR,
        )

    # Expose the authenticated user to handlers (e.g. to stamp a review-queue owner).
    g.mlflow_authenticated_user = authorization.username

    # admins don't need to be authorized, but data-integrity rules still apply to
    # them. A custom review queue (or rename) may not shadow a username; admins skip
    # the validators, so the guard runs here for them (non-admins hit it post-gate
    # inside the validators).
    scope_key = (request.path, request.method)
    scorer_head = (
        request.method == "HEAD"
        and REQUEST_SCOPE_HANDLERS.get((request.path, "GET")) is _scope_list_scorers_query
    )
    if scorer_head:
        scope_key = (request.path, "GET")
    if sender_is_admin():
        if REQUEST_SCOPE_HANDLERS.get(scope_key) is _scope_list_scorers_query:
            setattr(request, SCOPED_SCORER_LIST, None)
        enforce_review_queue_name_not_username()
        enforce_model_name_rules()
        return

    # authorization
    if validator := _find_validator(request):
        if not validator():
            return make_forbidden_response()
    elif _is_proxy_artifact_path(request.path):
        proxy_validator = _get_proxy_artifact_validator(request.method, request.view_args)
        if proxy_validator is None:
            # Unrecognized method on a proxy-artifact URL: fail closed when the flag is on.
            if MLFLOW_BASIC_AUTH_FAIL_CLOSED.get():
                return make_forbidden_response()
        elif not proxy_validator():
            return make_forbidden_response()
    elif (
        MLFLOW_BASIC_AUTH_FAIL_CLOSED.get()
        and not _authorized_outside_before_request(request)
        and not _is_known_ungated_route(request.path)
    ):
        # No authorization decision resolved for this route: deny (fail-closed).
        return make_forbidden_response()

    # Keep HEAD's existing fail-closed routing above, but accepted ListScorers
    # dispatches must retain GET's singular parent gate as well as its scope.
    if scorer_head and not validate_can_read_scorer_list():
        return make_forbidden_response()

    if scoper := REQUEST_SCOPE_HANDLERS.get(scope_key):
        scoper()


def set_can_manage_experiment_permission(resp: Response):
    response_message = CreateExperiment.Response()
    parse_dict(resp.json, response_message)
    experiment_id = response_message.experiment_id
    username = authenticate_request().username
    store.grant_user_permission(username, "experiment", experiment_id, MANAGE.name)


def _record_schedule_owner(experiment_id: str, schedule_value: str) -> None:
    """Bring an experiment's schedule owner in line with the schedule that was just saved.

    A scheduled run calls its AI Gateway endpoint as the owner, since no request is being made
    when it fires. The owner is whoever chose the endpoint, and stays the owner through later
    edits for as long as the gateway would still let them call it. Once it would not -- or there
    is no owner yet, or the schedule now names a different endpoint -- whoever is saving takes
    over, provided they can call it themselves. Every save but a pause has already required that.
    """
    tracking_store = _get_tracking_store()
    experiment = tracking_store.get_experiment(experiment_id)
    endpoint_name = scheduled_detection_endpoint_name(schedule_value)
    if not endpoint_name:
        _forget_schedule_owner(experiment)
        return
    owner = read_detection_schedule_owner(experiment)
    if (
        owner is not None
        and owner.endpoint_name == endpoint_name
        and _user_can_use_gateway_endpoint(owner.username, endpoint_name)
    ):
        return
    username = authenticate_request().username
    if _user_can_use_gateway_endpoint(username, endpoint_name):
        write_detection_schedule_owner(
            tracking_store,
            experiment_id,
            DetectionScheduleOwner(username=username, endpoint_name=endpoint_name),
        )


def _forget_schedule_owner(experiment: Experiment) -> None:
    if MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER in experiment.tags:
        _get_tracking_store().delete_experiment_tag(
            experiment.experiment_id, MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER
        )


def record_schedule_owner(resp: Response):
    msg = _get_request_message(SetExperimentTag())
    if msg.key == MLFLOW_ISSUE_DETECTION_SCHEDULE:
        _record_schedule_owner(msg.experiment_id, msg.value)


def forget_schedule_owner(resp: Response):
    # The owner was recorded for the schedule that has just been deleted. Left behind, it would
    # speak for the next schedule saved on the same endpoint, whoever saved it.
    if _get_request_param("key") == MLFLOW_ISSUE_DETECTION_SCHEDULE:
        experiment = _get_tracking_store().get_experiment(_get_request_param("experiment_id"))
        _forget_schedule_owner(experiment)


def set_up_created_experiment(resp: Response):
    set_can_manage_experiment_permission(resp)
    # An experiment can be created already carrying a schedule tag.
    response_message = CreateExperiment.Response()
    parse_dict(resp.json, response_message)
    for tag in _get_request_message(CreateExperiment()).tags:
        if tag.key == MLFLOW_ISSUE_DETECTION_SCHEDULE:
            _record_schedule_owner(response_message.experiment_id, tag.value)


def set_can_manage_registered_model_permission(resp: Response):
    # ``CreateRegisteredModel`` is shared with prompt creation; the response
    # carries the persisted ``mlflow.prompt.is_prompt`` tag, so we can classify
    # the entity authoritatively here and grant MANAGE in the matching
    # namespace. Granting unconditionally on ``registered_model`` would leave
    # the prompt creator without ``(prompt, name, MANAGE)`` and lock them out
    # of the entity they just created via the prompt-side validators.
    response_message = CreateRegisteredModel.Response()
    parse_dict(resp.json, response_message)
    name = response_message.registered_model.name
    resource_type = (
        "prompt" if _entity_is_prompt(response_message.registered_model) else "registered_model"
    )
    # The create succeeded, so no entity held this name in the workspace. Grants left on it,
    # e.g. by a resource moved to another workspace, would otherwise apply to the new entity.
    store.delete_grants_for_resource("registered_model", name, workspace_scoped=True)
    store.delete_grants_for_resource("prompt", name, workspace_scoped=True)
    username = authenticate_request().username
    store.grant_user_permission(username, resource_type, name, MANAGE.name)


def delete_can_manage_registered_model_permission(resp: Response):
    """
    Sweep registered-model and prompt grants when the entity is deleted.

    The model registry's primary key is the entity name (unlike experiments
    which use a UUID), so a future entity with the same name would otherwise
    inherit stale grants. ``DeleteRegisteredModel`` is shared between
    registered models and prompts on the REST surface; the entity is already
    gone by the time this after-request hook runs, so we cannot classify it
    now. Names are unique within the registry, so exactly one of the two
    sweeps applies and the other is a no-op.
    """
    data = _get_delete_request_args()
    name = data.get("name")
    if not name:
        raise MlflowException(
            "Missing value for required parameter 'name'.",
            INVALID_PARAMETER_VALUE,
        )
    store.delete_grants_for_resource("registered_model", name, workspace_scoped=True)
    store.delete_grants_for_resource("prompt", name, workspace_scoped=True)


def grant_manage_for_created_skills(
    username: str, organization: str | None, names: list[str]
) -> None:
    if not names:
        return
    grants = [
        (RESOURCE_TYPE_SKILL, _format_skill_registry_resource_key(organization, name), MANAGE.name)
        for name in names
    ]
    store.grant_user_permissions(username, grants)


def delete_skill_permissions(organization: str | None, name: str) -> None:
    store.delete_grants_for_resource(
        RESOURCE_TYPE_SKILL,
        _format_skill_registry_resource_key(organization, name),
        workspace_scoped=True,
    )


# ---- Role management handlers (RBAC) ----


@catch_mlflow_exception
def create_role():
    name = _get_request_param("name")
    workspace = _get_request_param("workspace")
    if not isinstance(name, str) or not name.strip():
        raise MlflowException.invalid_parameter_value("Role name cannot be empty.")
    if not isinstance(workspace, str) or not workspace.strip():
        raise MlflowException.invalid_parameter_value("Workspace cannot be empty.")
    body = request.get_json(silent=True) or {}
    description = body.get("description")
    if description is not None and not isinstance(description, str):
        raise MlflowException.invalid_parameter_value("Role description must be a string or null.")
    # A role in a workspace that does not exist yet would pre-empt its default roles on creation.
    if MLFLOW_ENABLE_WORKSPACES.get():
        try:
            _get_workspace_store().get_workspace(workspace)
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                raise
            raise MlflowException.invalid_parameter_value(
                f"Workspace '{workspace}' does not exist."
            ) from e
    role = store.create_role(name, workspace, description)
    return jsonify({"role": role.to_json()})


@catch_mlflow_exception
def get_role():
    role_id = _get_int_request_param("role_id")
    role = store.get_role(role_id)
    return jsonify({"role": role.to_json()})


@catch_mlflow_exception
def list_roles():
    # Repeated ``workspace`` scopes the listing. When omitted, fall back to cross-
    # workspace listing (admin-only — enforced by validate_can_list_roles).
    workspaces = request.args.getlist("workspace")
    for w in workspaces:
        if not isinstance(w, str) or not w.strip():
            raise MlflowException.invalid_parameter_value(
                "Parameter 'workspace' must be a non-empty string when provided."
            )
    roles = store.list_roles(workspaces) if workspaces else store.list_roles()
    username = getattr(g, "mlflow_authenticated_user", None) or authenticate_request().username
    user = store.get_user(username)
    if not user.is_admin:
        admin_workspaces = store.list_workspace_admin_workspaces(user.id)
        roles = [
            r
            for r in roles
            if r.workspace in admin_workspaces
            or not _is_other_users_synthetic_role(r.name, user.id)
        ]
    return jsonify({"roles": [r.to_json() for r in roles]})


@catch_mlflow_exception
def update_role():
    role_id = _get_int_request_param("role_id")
    body = request.get_json(silent=True) or {}
    name = body.get("name")
    description = body.get("description")
    if name is None and description is None:
        raise MlflowException.invalid_parameter_value(
            "At least one of 'name' or 'description' must be provided to update a role."
        )
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise MlflowException.invalid_parameter_value("Role name cannot be empty.")
    if description is not None and not isinstance(description, str):
        raise MlflowException.invalid_parameter_value("Role description must be a string.")
    role = store.update_role(role_id, name=name, description=description)
    return jsonify({"role": role.to_json()})


@catch_mlflow_exception
def delete_role():
    role_id = _get_int_request_param("role_id")
    store.delete_role(role_id)
    return make_response({})


@catch_mlflow_exception
def add_role_permission():
    role_id = _get_int_request_param("role_id")
    resource_type = _get_request_param("resource_type")
    resource_pattern = _get_request_param("resource_pattern")
    permission = _get_request_param("permission")
    rp = store.add_role_permission(role_id, resource_type, resource_pattern, permission)
    return jsonify({"role_permission": rp.to_json()})


@catch_mlflow_exception
def remove_role_permission():
    role_permission_id = _get_int_request_param("role_permission_id")
    store.remove_role_permission(role_permission_id)
    return make_response({})


@catch_mlflow_exception
def list_role_permissions():
    role_id = _get_int_request_param("role_id")
    perms = store.list_role_permissions(role_id)
    return jsonify({"role_permissions": [p.to_json() for p in perms]})


@catch_mlflow_exception
def update_role_permission():
    role_permission_id = _get_int_request_param("role_permission_id")
    permission = _get_request_param("permission")
    rp = store.update_role_permission(role_permission_id, permission)
    return jsonify({"role_permission": rp.to_json()})


@catch_mlflow_exception
def assign_role():
    username = _get_request_param("username")
    role_id = _get_int_request_param("role_id")
    user = store.get_user(username)
    assignment = store.assign_role_to_user(user.id, role_id)
    return jsonify({"assignment": assignment.to_json()})


@catch_mlflow_exception
def unassign_role():
    username = _get_request_param("username")
    role_id = _get_int_request_param("role_id")
    user = store.get_user(username)
    store.unassign_role_from_user(user.id, role_id)
    return make_response({})


@catch_mlflow_exception
def list_user_roles():
    username = _get_request_param("username")
    user = store.get_user(username)
    roles = store.list_user_roles(user.id)

    # Filter the response to match the caller's authorization scope so we don't leak
    # role/workspace membership outside what the caller can see:
    # - Self or super admin: see all of the target's roles.
    # - Workspace admin: see only roles in workspaces where the caller is a WP admin.
    # Fetch the requester's admin workspaces once rather than querying per role.
    requester = authenticate_request().username
    requester_user = store.get_user(requester)
    if not (requester_user.is_admin or requester == username):
        admin_workspaces = store.list_workspace_admin_workspaces(requester_user.id)
        roles = [r for r in roles if r.workspace in admin_workspaces]

    return jsonify({"roles": [r.to_json() for r in roles]})


@catch_mlflow_exception
def list_role_users():
    role_id = _get_int_request_param("role_id")
    assignments = store.list_role_users(role_id)
    return jsonify({"assignments": [a.to_json() for a in assignments]})


def filter_list_workspaces(resp: Response) -> None:
    if sender_is_admin():
        return

    username = authenticate_request().username
    response_message = ListWorkspaces.Response()
    parse_dict(resp.json, response_message)

    allowed: set[str] = set()
    if username is not None:
        allowed = set(store.list_accessible_workspace_names(username))
        if auth_config.grant_default_workspace_access:
            default_workspace, _ = get_default_workspace_optional(_get_workspace_store())
            if default_workspace:
                allowed.add(default_workspace.name)

    filtered = [ws for ws in response_message.workspaces if ws.name in allowed]
    response_message.ClearField("workspaces")
    response_message.workspaces.extend(filtered)

    resp.data = message_to_json(response_message)


# Default roles seeded into every new workspace when
# ``MLFLOW_RBAC_SEED_DEFAULT_ROLES`` is on. ``CreateWorkspace`` is gated to
# ``sender_is_admin``, so the creator is always a super-admin whose ``is_admin``
# flag already bypasses RBAC checks — we therefore don't assign the creator to
# any of these roles. The two roles exist as ready-made scaffolding for the
# admin to hand out to other users.
#
# Workspace permissions in the simplified model collapse to two tiers, both
# stored in the unified ``resource_type='workspace'`` slot:
# - ``admin`` (MANAGE on ``('workspace', '*')``): full authority, including
#   role/user management within the workspace.
# - ``user`` (USE on ``('workspace', '*')``): read every resource in the workspace
#   plus the ability to create new experiments / registered models. The
#   creator-as-owner mechanism then grants the creator MANAGE on what they
#   create — so users manage their own resources without gaining write or
#   delete on resources owned by others.
_WORKSPACE_GRANT = ("workspace", "*")
_DEFAULT_WORKSPACE_ROLES = (
    (
        "admin",
        _WORKSPACE_GRANT,
        MANAGE.name,
        "Full MANAGE authority over the workspace.",
    ),
    (
        "user",
        _WORKSPACE_GRANT,
        USE.name,
        (
            "Read every resource in the workspace and create new experiments "
            "and registered models; the creator-as-owner mechanism grants "
            "MANAGE on what you create, with no write or delete access to "
            "resources owned by other users."
        ),
    ),
)


def _seed_default_workspace_roles(resp: Response) -> None:
    """After a successful ``CreateWorkspace``, seed default RBAC roles into the new
    workspace. Partial failures are logged rather than raised — the workspace
    creation has already succeeded at this point.

    No creator-assignment logic: the ``before_request`` handler gates
    ``CreateWorkspace`` to super-admins (via ``sender_is_admin``), and super-admins
    already bypass RBAC checks via their ``is_admin`` flag. The seeded roles are
    therefore a convenience for the admin to hand out to other users, not
    something the creator needs assigned to themselves.
    """
    if not MLFLOW_RBAC_SEED_DEFAULT_ROLES.get():
        return

    response_message = CreateWorkspace.Response()
    parse_dict(resp.json, response_message)
    workspace_name = response_message.workspace.name

    for role_name, (
        resource_type,
        resource_pattern,
    ), permission, description in _DEFAULT_WORKSPACE_ROLES:
        try:
            role = store.create_role(
                name=role_name, workspace=workspace_name, description=description
            )
        except MlflowException as e:
            _logger.error(
                "Failed to create default role '%s' for workspace '%s': %s",
                role_name,
                workspace_name,
                e,
            )
            continue
        try:
            store.add_role_permission(role.id, resource_type, resource_pattern, permission)
        except MlflowException as e:
            _logger.error(
                "Failed to add permission to default role '%s' for workspace '%s': %s. "
                "Rolling back the orphan role.",
                role_name,
                workspace_name,
                e,
            )
            # Remove the orphan role so the workspace doesn't end up with a named
            # role that grants nothing. Best-effort: log on failure.
            try:
                store.delete_role(role.id)
            except MlflowException as delete_err:
                _logger.error(
                    "Failed to roll back orphan role '%s' (id=%s) for workspace '%s': %s",
                    role_name,
                    role.id,
                    workspace_name,
                    delete_err,
                )


def _cleanup_workspace_permissions(resp: Response) -> None:
    # This handler runs only on successful DELETE responses. Cleanup failures are logged
    # instead of raised because the workspace deletion has already succeeded at this point.
    workspace_name = request.view_args.get("workspace_name") if request.view_args else None
    if not workspace_name:
        return

    try:
        store.delete_workspace_permissions_for_workspace(workspace_name)
    except MlflowException as e:
        _logger.error(
            "Failed to delete workspace permissions for workspace '%s': %s",
            workspace_name,
            e,
        )

    try:
        store.delete_roles_for_workspace(workspace_name)
    except MlflowException as e:
        _logger.error(
            "Failed to delete roles for workspace '%s': %s",
            workspace_name,
            e,
        )


def _withhold_denied_latest_versions(registered_models, username: str) -> bool:
    can_read = _rm_or_prompt_version_read_predicate(username)
    withheld = False
    for registered_model in registered_models:
        # Each alias names the version it resolves to, which `registered-models/alias` gates on the
        # version tier, so the alias map is withheld together with the embedded versions.
        if (registered_model.latest_versions or registered_model.aliases) and not can_read(
            registered_model
        ):
            withheld = True
            del registered_model.latest_versions[:]
            del registered_model.aliases[:]
    return withheld


def _redact_registered_model_response(resp: Response, response_message) -> None:
    if sender_is_admin():
        return
    # Rename's handler also sweeps grants and is called on responses that carry no JSON body,
    # so a missing or non-object body is nothing to redact rather than a parse error.
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    models = [response_message.registered_model]
    withheld = _withhold_denied_latest_versions(models, username)
    # A version row that survives can still carry a denied run's or logged model's content.
    withheld |= _withhold_denied_version_siblings(
        [version for model in models for version in model.latest_versions], username
    )
    if withheld:
        resp.data = message_to_json(response_message)


def redact_get_registered_model_versions(resp: Response) -> None:
    _redact_registered_model_response(resp, GetRegisteredModel.Response())


def redact_update_registered_model_versions(resp: Response) -> None:
    _redact_registered_model_response(resp, UpdateRegisteredModel.Response())


def _search_row_key(row) -> tuple[str, str]:
    return row.name, str(getattr(row, "version", ""))


def _store_token_text(token: str | bytes | None) -> str:
    # Stores return their offset tokens as bytes; requests and responses carry text.
    return token.decode() if isinstance(token, bytes) else token or ""


# The most rows a skip reads from the store in one search. Both registry searches allow it.
_SEARCH_SKIP_PAGE_ROWS = SEARCH_REGISTERED_MODEL_MAX_RESULTS_THRESHOLD


def _located_readable_rows(
    first_page, first_token: str, first_size: int, next_token: str, fetch, can_read, next_size
):
    """
    Yield each readable row of a registry search, in store order, with its ``_SearchLandmark``.

    ``first_page`` is the store page of up to ``first_size`` rows that ``first_token`` leads to,
    and ``next_token`` the one after it. ``fetch`` returns the page of a given size that a token
    leads to, and ``next_size`` gives the size to ask for after a number of rows were yielded.
    """
    page = first_page
    token = first_token
    size = first_size
    yielded = 0
    visited_tokens = set()
    while True:
        for index, row in enumerate(page):
            if can_read(row):
                yielded += 1
                yield row, _SearchLandmark(token, index, size, *_search_row_key(row))
        if not next_token:
            return
        if next_token in visited_tokens:
            raise MlflowException("Search backend repeated a pagination token.", INTERNAL_ERROR)
        visited_tokens.add(next_token)
        size = next_size(yielded)
        page = fetch(next_token, size)
        token = next_token
        next_token = _store_token_text(page.token)


def _rows_from_continuation(
    located, continuation: _SearchContinuation, limit: int
) -> list[tuple[Any, _SearchLandmark]]:
    """
    Up to ``limit`` of ``located``, the readable rows from the store's first page on, starting at
    the continuation's landmark row, or at its offset when no row is the landmark.
    """
    landmark = continuation.landmark
    landmark_key = landmark and (landmark.name, landmark.version)
    from_offset = []
    for position, item in enumerate(located):
        if _search_row_key(item[0]) == landmark_key:
            return [item, *itertools.islice(located, limit - 1)]
        if position >= continuation.offset and len(from_offset) < limit:
            from_offset.append(item)
            # With no landmark to look for, the rows at the offset are the answer.
            if landmark is None and len(from_offset) == limit:
                break
    return from_offset


def _landmark_is_readable(landmark: _SearchLandmark, get_row, can_read) -> bool:
    """Whether the landmark's row still exists and the caller may still read it."""
    try:
        row = get_row(landmark)
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise
    return can_read(row)


def _keep_readable_page(
    response_message,
    rows,
    fetch,
    get_row,
    can_read,
    max_results: int,
    store_max_results: int,
    continuation: _SearchContinuation | None,
    store_token: str,
    username: str,
) -> None:
    """
    Reduce a registry search response to the caller's page of readable rows.

    ``continuation`` is ``_registry_search_continuation``, and ``store_token`` and
    ``store_max_results`` the token and page size the handler searched with; ``max_results`` is
    the page size the caller asked for. With a continuation, the page starts at its landmark, or
    at its offset among the readable rows if the landmark is gone, and a token is returned only
    when another readable row follows. The page, and whether a token follows it, depend only on
    the rows the caller may read.

    The landmark's store position saves reading the pages before it, and is used only while the
    landmark row is still there. Rows moving in the store therefore cost a rescan, never a
    different answer. ``get_row`` returns a landmark's row from the store, or raises
    ``RESOURCE_DOES_NOT_EXIST``.

    Rows before the offset are only counted. Where the store's tokens are row offsets, they are
    read in pages of up to ``_SEARCH_SKIP_PAGE_ROWS``, whatever the caller's page size, so that
    an offset costs a store search per that many rows and not one per row. Any other store is
    searched in the caller's page size throughout, since its tokens may not outlive a change of
    page size.
    """
    if continuation is None:
        # The store returned only rows the caller may read, so its page and token are theirs.
        readable = [row for row in rows if can_read(row)]
        del rows[:]
        rows.extend(readable)
        return

    page = list(rows)
    landmark = continuation.landmark
    if (
        landmark is not None
        and store_token == landmark.store_token
        and landmark.index < len(page)
        and _search_row_key(page[landmark.index]) == (landmark.name, landmark.version)
        and can_read(page[landmark.index])
    ):
        located = _located_readable_rows(
            page,
            store_token,
            store_max_results,
            response_message.next_page_token,
            fetch,
            can_read,
            lambda _yielded: max_results,
        )
        # One row past the page shows whether a readable row follows it.
        window = list(
            itertools.islice(
                itertools.dropwhile(lambda item: item[1].index < landmark.index, located),
                max_results + 1,
            )
        )
    else:
        skip_in_large_pages = continuation.offset > 0 and _registry_store_pages_by_offset()

        def next_size(yielded: int) -> int:
            if not skip_in_large_pages:
                return max_results
            # Past the offset's page, what is left to read is the way to a landmark that moved.
            wanted = continuation.offset + max_results + 1 - yielded
            return max(
                max_results,
                min(_SEARCH_SKIP_PAGE_ROWS, wanted) if wanted > 0 else _SEARCH_SKIP_PAGE_ROWS,
            )

        next_token = response_message.next_page_token
        if store_token:
            # The handler resumed at a position that no longer holds the landmark.
            store_max_results = next_size(0)
            first = fetch(None, store_max_results)
            page = list(first)
            next_token = _store_token_text(first.token)
        if landmark is not None and not _landmark_is_readable(landmark, get_row, can_read):
            # No search returns a row that is gone or unreadable. The offset answers, and looking
            # for the row anyway would read the listing to its end.
            continuation = _SearchContinuation(continuation.offset)
        window = _rows_from_continuation(
            _located_readable_rows(
                page, "", store_max_results, next_token, fetch, can_read, next_size
            ),
            continuation,
            max_results + 1,
        )

    del rows[:]
    rows.extend(
        row.to_proto() if hasattr(row, "to_proto") else row for row, _ in window[:max_results]
    )
    if len(window) > max_results:
        response_message.next_page_token = _encode_search_continuation(
            continuation.offset + max_results, window[max_results][1], username
        )
    else:
        response_message.ClearField("next_page_token")


def filter_search_registered_models(resp: Response):
    if sender_is_admin():
        return

    response_message = SearchRegisteredModels.Response()
    parse_dict(resp.json, response_message)
    request_message = _get_request_message(SearchRegisteredModels())
    username = authenticate_request().username
    continuation = _registry_search_continuation(request_message, versions=False)
    _keep_readable_page(
        response_message,
        response_message.registered_models,
        lambda token, max_results: _get_model_registry_store().search_registered_models(
            filter_string=request_message.filter,
            max_results=max_results,
            order_by=request_message.order_by,
            page_token=token,
        ),
        lambda landmark: _get_model_registry_store().get_registered_model(landmark.name),
        _rm_or_prompt_read_predicate(username),
        g._registry_search_max_results,
        request_message.max_results,
        continuation,
        request_message.page_token,
        username,
    )

    # A row the caller may read can still embed versions the version tier withholds.
    _withhold_denied_latest_versions(response_message.registered_models, username)
    # And a version row that survives can still carry a denied run's or logged model's content --
    # the same second pass the point routes make in _redact_registered_model_response.
    _withhold_denied_version_siblings(
        [
            version
            for model in response_message.registered_models
            for version in model.latest_versions
        ],
        username,
    )
    resp.data = message_to_json(response_message)


def filter_search_model_versions(resp: Response):
    if sender_is_admin():
        return

    response_message = SearchModelVersions.Response()
    parse_dict(resp.json, response_message)
    request_message = _get_request_message(SearchModelVersions())
    username = authenticate_request().username
    continuation = _registry_search_continuation(request_message, versions=True)
    _keep_readable_page(
        response_message,
        response_message.model_versions,
        lambda token, max_results: _get_model_registry_store().search_model_versions(
            filter_string=request_message.filter,
            max_results=max_results,
            order_by=request_message.order_by,
            page_token=token,
        ),
        lambda landmark: _get_model_registry_store().get_model_version(
            landmark.name, landmark.version
        ),
        _rm_or_prompt_version_read_predicate(username),
        g._registry_search_max_results,
        request_message.max_results,
        continuation,
        request_message.page_token,
        username,
    )

    # A version the caller may read can still carry a denied run's or model's content.
    _withhold_denied_version_siblings(response_message.model_versions, username)
    resp.data = message_to_json(response_message)


def rename_registered_model_permission(resp: Response):
    """
    Propagate a registered-model rename to RBAC grants.

    ``RenameRegisteredModel`` is shared between registered models and prompts;
    sweep both namespaces so a prompt rename doesn't orphan its
    ``(prompt, old_name, ...)`` grants. Names are unique within the registry,
    so exactly one of the two renames applies and the other is a no-op.
    """
    data = request.get_json(force=True, silent=True) or {}
    old_name = data.get("name")
    new_name = data.get("new_name")
    if not old_name or not new_name:
        raise MlflowException(
            "Missing value for required parameter 'name' or 'new_name'.",
            INVALID_PARAMETER_VALUE,
        )
    store.rename_grants_for_resource("registered_model", old_name, new_name, workspace_scoped=True)
    store.rename_grants_for_resource("prompt", old_name, new_name, workspace_scoped=True)
    # The renamed model comes back through ``to_mlflow_entity()``, so it carries the same embedded
    # versions Get and Update do.
    _redact_registered_model_response(resp, RenameRegisteredModel.Response())


def set_can_manage_scorer_permission(resp: Response):
    response_message = RegisterScorer.Response()
    parse_dict(resp.json, response_message)
    experiment_id = response_message.experiment_id
    name = response_message.name
    username = authenticate_request().username
    # ``grant_user_permission`` is upsert, so re-registration is a no-op
    # rather than an error — no try/except needed.
    pattern = store._scorer_pattern(experiment_id, name)
    store.grant_user_permission(username, "scorer", pattern, MANAGE.name)


def delete_scorer_permissions_cascade(resp: Response):
    data = _get_delete_request_args()
    experiment_id = data.get("experiment_id")
    name = data.get("name")
    if experiment_id and name:
        pattern = store._scorer_pattern(experiment_id, name)
        store.delete_grants_for_resource("scorer", pattern)


def set_can_manage_gateway_secret_permission(resp: Response):
    response_message = CreateGatewaySecret.Response()
    parse_dict(resp.json, response_message)
    secret_id = response_message.secret.secret_id
    username = authenticate_request().username
    store.grant_user_permission(username, "gateway_secret", secret_id, MANAGE.name)


def delete_gateway_secret_permissions_cascade(resp: Response):
    msg = _get_request_message(DeleteGatewaySecret())
    if secret_id := msg.secret_id:
        store.delete_grants_for_resource("gateway_secret", secret_id)


def set_can_manage_gateway_endpoint_permission(resp: Response):
    response_message = CreateGatewayEndpoint.Response()
    parse_dict(resp.json, response_message)
    endpoint_id = response_message.endpoint.endpoint_id
    username = authenticate_request().username
    store.grant_user_permission(username, "gateway_endpoint", endpoint_id, MANAGE.name)
    # A proto maps to one after-request handler, so the create response's redaction composes here.
    # The endpoint is the caller's own, but the model definitions it embeds are not.
    if sender_is_admin():
        return
    if _withhold_denied_model_mappings(response_message.endpoint.model_mappings, username):
        resp.data = message_to_json(response_message)


def delete_gateway_endpoint_permissions_cascade(resp: Response):
    msg = _get_request_message(DeleteGatewayEndpoint())
    if endpoint_id := msg.endpoint_id:
        store.delete_grants_for_resource("gateway_endpoint", endpoint_id)


def set_can_manage_gateway_model_definition_permission(resp: Response):
    response_message = CreateGatewayModelDefinition.Response()
    parse_dict(resp.json, response_message)
    model_definition_id = response_message.model_definition.model_definition_id
    username = authenticate_request().username
    store.grant_user_permission(
        username, "gateway_model_definition", model_definition_id, MANAGE.name
    )


def delete_gateway_model_definition_permissions_cascade(resp: Response):
    msg = _get_request_message(DeleteGatewayModelDefinition())
    if model_definition_id := msg.model_definition_id:
        store.delete_grants_for_resource("gateway_model_definition", model_definition_id)


def _scorer_row_keys(scorer) -> "tuple[str, str]":
    experiment_id = str(scorer.experiment_id)
    return experiment_id, store._scorer_pattern(experiment_id, scorer.scorer_name)


def _withhold_denied_guardrail_scorers(configs) -> bool:
    workspace_fallback = ((RESOURCE_TYPE_WORKSPACE, "*"),)
    gate = retention_gate(
        authenticate_request().username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [
            Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED),
            Requirement(
                RESOURCE_TYPE_EXPERIMENT, "*", "read", fallback_if_no_grant=workspace_fallback
            ),
            Requirement(RESOURCE_TYPE_SCORER, "*", "read", fallback_if_no_grant=workspace_fallback),
        ],
    )
    withheld = False
    for config in configs:
        if not config.guardrail.HasField("scorer"):
            continue
        experiment_id, scorer_pattern = _scorer_row_keys(config.guardrail.scorer)
        if (
            gate.retains(RESOURCE_TYPE_SCORER_VERSION)
            and gate.retains(RESOURCE_TYPE_EXPERIMENT, experiment_id)
            and gate.retains(RESOURCE_TYPE_SCORER, scorer_pattern)
        ):
            continue
        config.guardrail.ClearField("scorer")
        withheld = True
    return withheld


def redact_list_guardrail_config_scorers(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = ListEndpointGuardrailConfigs.Response()
    parse_dict(resp.json, response_message)
    if _withhold_denied_guardrail_scorers(response_message.configs):
        resp.data = message_to_json(response_message)


def redact_guardrail_config_scorer(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = AddGuardrailToEndpoint.Response()
    parse_dict(resp.json, response_message)
    if _withhold_denied_guardrail_scorers([response_message.config]):
        resp.data = message_to_json(response_message)


def _scorer_listing_gate(username: str) -> RetentionGate:
    # No workspace fallback, matching the point routes: a workspace grant reaches a row only at
    # MANAGE (applied by retention_gate), so (workspace, "*", USE) lists no scorer it cannot read.
    return retention_gate(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [
            Requirement(RESOURCE_TYPE_SCORER_VERSION, "*", ACTION_NOT_DENIED),
            Requirement(RESOURCE_TYPE_EXPERIMENT, "*", "read"),
            Requirement(RESOURCE_TYPE_SCORER, "*", "read"),
        ],
    )


def _compile_scorer_list_scope(gate: RetentionGate) -> ScorerListScope | None:
    if not gate.retains(RESOURCE_TYPE_SCORER_VERSION):
        return ScorerListScope()
    pairs = {
        pair
        for pattern in gate.named_ids(RESOURCE_TYPE_SCORER)
        if (pair := parse_scorer_row_key(pattern)) is not None
    }
    if not gate.retains(RESOURCE_TYPE_SCORER):
        return ScorerListScope(
            scorer_pairs=frozenset(
                (e, n)
                for e, n in pairs
                if gate.retains(RESOURCE_TYPE_EXPERIMENT, e)
                and gate.retains(RESOURCE_TYPE_SCORER, scorer_row_key(e, n))
            )
        )
    experiments = {
        e for e in gate.named_ids(RESOURCE_TYPE_EXPERIMENT) if is_canonical_scorer_experiment_id(e)
    }
    broad = gate.retains(RESOURCE_TYPE_EXPERIMENT)
    allowed = frozenset(e for e in experiments if gate.retains(RESOURCE_TYPE_EXPERIMENT, e))
    denied = frozenset(experiments - allowed) if broad else frozenset()
    denied_pairs = frozenset(
        (e, n) for e, n in pairs if not gate.retains(RESOURCE_TYPE_SCORER, scorer_row_key(e, n))
    )
    if broad and not denied and not denied_pairs:
        return None
    return ScorerListScope(
        experiment_ids=None if broad else allowed,
        excluded_experiment_ids=denied,
        excluded_scorer_pairs=denied_pairs,
    )


def _withhold_denied_model_mappings(mappings, username: str) -> bool:
    mappings = list(mappings)
    if not mappings:
        # Nothing embedded, so no grants need loading -- an endpoint listing that carries no
        # mappings costs no extra query.
        return False
    gate = retention_gate(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [
            Requirement(RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION, "*", ACTION_NOT_DENIED),
            Requirement(RESOURCE_TYPE_GATEWAY_SECRET, "*", ACTION_NOT_DENIED),
        ],
    )
    withheld = False
    for mapping in mappings:
        definition_id = mapping.model_definition_id or mapping.model_definition.model_definition_id
        if definition_id and not gate.retains(
            RESOURCE_TYPE_GATEWAY_MODEL_DEFINITION, definition_id
        ):
            mapping.ClearField("model_definition")
            mapping.ClearField("model_definition_id")
            withheld = True
            continue
        secret_id = mapping.model_definition.secret_id
        if secret_id and not gate.retains(RESOURCE_TYPE_GATEWAY_SECRET, secret_id):
            mapping.model_definition.ClearField("secret_id")
            mapping.model_definition.ClearField("secret_name")
            withheld = True
    return withheld


def _redact_gateway_endpoint_response(resp: Response, response_message) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    if _withhold_denied_model_mappings(response_message.endpoint.model_mappings, username):
        resp.data = message_to_json(response_message)


def redact_attached_model_mapping(resp: Response) -> None:
    """`AttachModelToGatewayEndpoint` echoes the mapping it created, and the mapping embeds the
    definition's `secret_id`/`secret_name`. The caller needed `can_use` on the DEFINITION to get
    here, which says nothing about the secret it references.
    """
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    response_message = AttachModelToGatewayEndpoint.Response()
    parse_dict(resp.json, response_message)
    if _withhold_denied_model_mappings([response_message.mapping], authenticate_request().username):
        resp.data = message_to_json(response_message)


def redact_get_gateway_endpoint_model_definitions(resp: Response) -> None:
    _redact_gateway_endpoint_response(resp, GetGatewayEndpoint.Response())


def redact_update_gateway_endpoint_model_definitions(resp: Response) -> None:
    _redact_gateway_endpoint_response(resp, UpdateGatewayEndpoint.Response())


def filter_list_gateway_endpoints(resp: Response) -> None:
    """Filter ``ListGatewayEndpoints`` responses to endpoints the caller can read."""
    if sender_is_admin():
        return
    response_message = ListGatewayEndpoints.Response()
    parse_dict(resp.json, response_message)
    can_read = _role_based_read_predicate(authenticate_request().username, "gateway_endpoint")
    kept = [row for row in response_message.endpoints if can_read(row.endpoint_id)]
    response_message.ClearField("endpoints")
    response_message.endpoints.extend(kept)
    # A row the caller may read can still embed a denied model definition or secret.
    _withhold_denied_model_mappings(
        [m for endpoint in response_message.endpoints for m in endpoint.model_mappings],
        authenticate_request().username,
    )
    resp.data = message_to_json(response_message)


def _withhold_denied_definition_secrets(definitions, username: str) -> bool:
    named = [definition for definition in definitions if definition.secret_id]
    if not named:
        # No secret named, so no grants need loading.
        return False
    gate = retention_gate(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [Requirement(RESOURCE_TYPE_GATEWAY_SECRET, "*", ACTION_NOT_DENIED)],
    )
    withheld = False
    for definition in named:
        secret_id = definition.secret_id
        if not gate.retains(RESOURCE_TYPE_GATEWAY_SECRET, secret_id):
            definition.ClearField("secret_id")
            definition.ClearField("secret_name")
            withheld = True
    return withheld


def _redact_model_definition_response(resp: Response, response_message) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    if _withhold_denied_definition_secrets(
        [response_message.model_definition], authenticate_request().username
    ):
        resp.data = message_to_json(response_message)


def redact_get_gateway_model_definition_secrets(resp: Response) -> None:
    _redact_model_definition_response(resp, GetGatewayModelDefinition.Response())


def redact_update_gateway_model_definition_secrets(resp: Response) -> None:
    _redact_model_definition_response(resp, UpdateGatewayModelDefinition.Response())


def filter_list_gateway_model_definitions(resp: Response) -> None:
    """Filter ``ListGatewayModelDefinitions`` responses to rows the caller can read."""
    if sender_is_admin():
        return
    response_message = ListGatewayModelDefinitions.Response()
    parse_dict(resp.json, response_message)
    can_read = _role_based_read_predicate(
        authenticate_request().username, "gateway_model_definition"
    )
    kept = [row for row in response_message.model_definitions if can_read(row.model_definition_id)]
    response_message.ClearField("model_definitions")
    response_message.model_definitions.extend(kept)
    # A row the caller may read can still name a secret it may not.
    _withhold_denied_definition_secrets(
        response_message.model_definitions, authenticate_request().username
    )
    resp.data = message_to_json(response_message)


_TRACE_METADATA_SIBLING_TIERS = {
    "mlflow.sourceRun": RESOURCE_TYPE_RUN,
    "mlflow.modelId": RESOURCE_TYPE_LOGGED_MODEL,
}


def _denied_sibling_tiers(username: str, resource_types) -> "set[str]":
    # Memoized per request. A REST redactor runs once per response, but the GraphQL
    # ``run.modelVersions`` field resolves once per run, so an uncached gate would cost a grants
    # query per row. Grants cannot change mid-request, so the cached set stays correct.
    key = (username, tuple(resource_types))
    cache = g.setdefault("_denied_sibling_tier_cache", {}) if has_request_context() else None
    if cache is not None and key in cache:
        return cache[key]
    gate = retention_gate(
        username,
        (RESOURCE_TYPE_WORKSPACE, "*"),
        [Requirement(resource_type, "*", ACTION_NOT_DENIED) for resource_type in resource_types],
    )
    denied = {resource_type for resource_type in resource_types if not gate.retains(resource_type)}
    if cache is not None:
        cache[key] = denied
    return denied


_MODEL_VERSION_SIBLING_FIELDS = {
    RESOURCE_TYPE_RUN: ("run_id", "run_link"),
    RESOURCE_TYPE_LOGGED_MODEL: ("model_id", "model_params", "model_metrics"),
}


def _withhold_denied_version_siblings(versions, username: str) -> bool:
    watched = [
        version
        for version in versions
        if any(
            getattr(version, field)
            for fields in _MODEL_VERSION_SIBLING_FIELDS.values()
            for field in fields
        )
    ]
    if not watched:
        return False
    denied = _denied_sibling_tiers(username, tuple(_MODEL_VERSION_SIBLING_FIELDS))
    if not denied:
        return False
    withheld = False
    for version in watched:
        for tier in denied:
            for field in _MODEL_VERSION_SIBLING_FIELDS[tier]:
                if getattr(version, field):
                    version.ClearField(field)
                    withheld = True
    return withheld


_METRIC_SIBLING_FIELD = {
    RESOURCE_TYPE_LOGGED_MODEL: "model_id",
    RESOURCE_TYPE_RUN: "run_id",
}


def _withhold_denied_metric_references(metrics, username: str, tier: str) -> bool:
    field = _METRIC_SIBLING_FIELD[tier]
    named = [metric for metric in metrics if getattr(metric, field)]
    if not named:
        return False
    if tier not in _denied_sibling_tiers(username, (tier,)):
        return False
    for metric in named:
        metric.ClearField(field)
    return True


def _withhold_denied_run_model_links(runs, username: str) -> bool:
    linked = [run for run in runs if run.inputs.model_inputs or run.outputs.model_outputs]
    metrics = [metric for run in runs for metric in run.data.metrics if metric.model_id]
    if not linked and not metrics:
        return False
    if RESOURCE_TYPE_LOGGED_MODEL not in _denied_sibling_tiers(
        username, (RESOURCE_TYPE_LOGGED_MODEL,)
    ):
        return False
    for run in linked:
        run.inputs.ClearField("model_inputs")
        run.outputs.ClearField("model_outputs")
    for metric in metrics:
        metric.ClearField("model_id")
    return True


def _withhold_denied_trace_metadata_siblings(metadata_fields, username: str) -> bool:
    present = [field for field in metadata_fields if len(field)]
    if not present:
        return False
    denied = _denied_sibling_tiers(username, tuple(set(_TRACE_METADATA_SIBLING_TIERS.values())))
    strip = {key for key, tier in _TRACE_METADATA_SIBLING_TIERS.items() if tier in denied}
    if not strip:
        return False
    withheld = False
    for field in present:
        if hasattr(field, "keys"):
            for key in strip & set(field.keys()):
                del field[key]
                withheld = True
            continue
        for index in range(len(field) - 1, -1, -1):
            if field[index].key in strip:
                del field[index]
                withheld = True
    return withheld


def _redact_run_response(resp: Response, response_message, runs_of) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    if _withhold_denied_run_model_links(runs_of(response_message), authenticate_request().username):
        resp.data = message_to_json(response_message)


def _withhold_denied_issue_source_runs(issues, username: str) -> bool:
    named = [issue for issue in issues if issue.source_run_id]
    if not named:
        return False
    if RESOURCE_TYPE_RUN not in _denied_sibling_tiers(username, (RESOURCE_TYPE_RUN,)):
        return False
    for issue in named:
        issue.ClearField("source_run_id")
    return True


def _redact_issue_response(resp: Response, response_message, issues_of) -> None:
    """An issue names the run it came from, so it leaks a denied run id even with no selector.

    ``issue`` is not itself a grantable type, but ``source_run_id`` is a run reference like a model
    version's ``run_id``, so it follows the run tier.
    """
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    if _withhold_denied_issue_source_runs(
        issues_of(response_message), authenticate_request().username
    ):
        resp.data = message_to_json(response_message)


def redact_get_issue_source_run(resp: Response) -> None:
    _redact_issue_response(resp, GetIssue.Response(), lambda m: [m.issue])


def redact_created_issue_source_run(resp: Response) -> None:
    # The caller supplied this id, so it is not news to them; registered for uniformity across the
    # Issue-bearing responses rather than to close a leak.
    _redact_issue_response(resp, CreateIssue.Response(), lambda m: [m.issue])


def redact_updated_issue_source_run(resp: Response) -> None:
    _redact_issue_response(resp, UpdateIssue.Response(), lambda m: [m.issue])


def redact_search_issues_source_runs(resp: Response) -> None:
    _redact_issue_response(resp, SearchIssues.Response(), lambda m: m.issues)


def redact_metric_history_model_ids(resp: Response) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    response_message = GetMetricHistory.Response()
    parse_dict(resp.json, response_message)
    if _withhold_denied_metric_references(
        response_message.metrics, authenticate_request().username, RESOURCE_TYPE_LOGGED_MODEL
    ):
        resp.data = message_to_json(response_message)


def _withhold_denied_model_source_runs(models, username: str) -> bool:
    """A logged model names the run that created it, so it leaks a denied run id with no selector.

    The sibling metric redaction clears ``metric.run_id`` on the same responses, which would be
    pointless if the id were readable one field over.
    """
    named = [model for model in models if model.info.source_run_id]
    if not named:
        return False
    if RESOURCE_TYPE_RUN not in _denied_sibling_tiers(username, (RESOURCE_TYPE_RUN,)):
        return False
    for model in named:
        model.info.ClearField("source_run_id")
    return True


def _redact_logged_model_response(resp: Response, response_message, models_of) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    models = list(models_of(response_message))
    metrics = [metric for model in models for metric in model.data.metrics]
    # Both run, so a response carrying only one of the two references is still cleaned.
    cleared_metrics = _withhold_denied_metric_references(metrics, username, RESOURCE_TYPE_RUN)
    cleared_sources = _withhold_denied_model_source_runs(models, username)
    if cleared_metrics or cleared_sources:
        resp.data = message_to_json(response_message)


def redact_search_logged_model_run_ids(resp: Response) -> None:
    _redact_logged_model_response(resp, SearchLoggedModels.Response(), lambda m: m.models)


def redact_get_logged_model_run_ids(resp: Response) -> None:
    _redact_logged_model_response(resp, GetLoggedModel.Response(), lambda m: [m.model])


def redact_created_logged_model_run_ids(resp: Response) -> None:
    # The caller supplied this source run, and validate_can_create_logged_model already requires
    # read on it, so this closes no leak; registered so every logged-model response path is covered.
    _redact_logged_model_response(resp, CreateLoggedModel.Response(), lambda m: [m.model])


def redact_finalize_logged_model_run_ids(resp: Response) -> None:
    _redact_logged_model_response(resp, FinalizeLoggedModel.Response(), lambda m: [m.model])


def redact_set_logged_model_tags_run_ids(resp: Response) -> None:
    _redact_logged_model_response(resp, SetLoggedModelTags.Response(), lambda m: [m.model])


def _redact_version_response(resp: Response, response_message, versions_of) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    if _withhold_denied_version_siblings(
        versions_of(response_message), authenticate_request().username
    ):
        resp.data = message_to_json(response_message)


def redact_model_version_siblings(resp: Response) -> None:
    _redact_version_response(resp, GetModelVersion.Response(), lambda m: [m.model_version])


def redact_created_model_version_siblings(resp: Response) -> None:
    _redact_version_response(resp, CreateModelVersion.Response(), lambda m: [m.model_version])


def redact_updated_model_version_siblings(resp: Response) -> None:
    _redact_version_response(resp, UpdateModelVersion.Response(), lambda m: [m.model_version])


def redact_transitioned_model_version_siblings(resp: Response) -> None:
    _redact_version_response(
        resp, TransitionModelVersionStage.Response(), lambda m: [m.model_version]
    )


def redact_model_version_by_alias_siblings(resp: Response) -> None:
    _redact_version_response(resp, GetModelVersionByAlias.Response(), lambda m: [m.model_version])


def redact_latest_versions_siblings(resp: Response) -> None:
    _redact_version_response(resp, GetLatestVersions.Response(), lambda m: m.model_versions)


def redact_get_run_model_links(resp: Response) -> None:
    _redact_run_response(resp, GetRun.Response(), lambda message: [message.run])


def redact_search_runs_model_links(resp: Response) -> None:
    _redact_run_response(resp, SearchRuns.Response(), lambda message: message.runs)


def _redact_trace_metadata_response(resp: Response, response_message, metadata_of) -> None:
    if sender_is_admin():
        return
    if not isinstance(resp.json, dict):
        return
    parse_dict(resp.json, response_message)
    if _withhold_denied_trace_metadata_siblings(
        metadata_of(response_message), authenticate_request().username
    ):
        resp.data = message_to_json(response_message)


def redact_start_trace_v3_metadata(resp: Response) -> None:
    _redact_trace_metadata_response(
        resp, StartTraceV3.Response(), lambda m: [m.trace.trace_info.trace_metadata]
    )


def redact_trace_info_metadata(resp: Response) -> None:
    _redact_trace_metadata_response(
        resp, GetTraceInfo.Response(), lambda m: [m.trace_info.request_metadata]
    )


def redact_start_trace_metadata(resp: Response) -> None:
    _redact_trace_metadata_response(
        resp, StartTrace.Response(), lambda m: [m.trace_info.request_metadata]
    )


def redact_end_trace_metadata(resp: Response) -> None:
    _redact_trace_metadata_response(
        resp, EndTrace.Response(), lambda m: [m.trace_info.request_metadata]
    )


def redact_search_traces_metadata(resp: Response) -> None:
    _redact_trace_metadata_response(
        resp, SearchTraces.Response(), lambda m: [t.request_metadata for t in m.traces]
    )


def _withhold_denied_assessments(trace_infos) -> bool:
    username = authenticate_request().username
    gates: dict[str, RetentionGate] = {}
    withheld = False
    for trace_info in trace_infos:
        if not trace_info.assessments:
            continue
        experiment_id = trace_info.trace_location.mlflow_experiment.experiment_id
        gate = gates.get(experiment_id)
        if gate is None:
            experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
            # The fallback is the compatibility guarantee: absent an assessment grant the
            # experiment governs, so only an explicit grant -- including DENY -- narrows anything.
            gate = retention_gate(
                username,
                experiment,
                [
                    Requirement(
                        RESOURCE_TYPE_ASSESSMENT,
                        "*",
                        "read",
                        fallback_if_no_grant=(experiment,),
                    )
                ],
            )
            gates[experiment_id] = gate
        if not gate.retains(RESOURCE_TYPE_ASSESSMENT):
            trace_info.ClearField("assessments")
            withheld = True
    return withheld


def redact_trace_assessments(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = GetTrace.Response()
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    trace_infos = [response_message.trace.trace_info]
    withheld = _withhold_denied_assessments(trace_infos)
    withheld |= _withhold_denied_trace_metadata_siblings(
        [info.trace_metadata for info in trace_infos], username
    )
    if withheld:
        resp.data = message_to_json(response_message)


def redact_trace_info_v3_assessments(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = GetTraceInfoV3.Response()
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    trace_infos = [response_message.trace.trace_info]
    withheld = _withhold_denied_assessments(trace_infos)
    withheld |= _withhold_denied_trace_metadata_siblings(
        [info.trace_metadata for info in trace_infos], username
    )
    if withheld:
        resp.data = message_to_json(response_message)


def _batch_trace_read_predicate(message) -> Callable[[str], bool]:
    username = authenticate_request().username
    scoped_ids = _get_scoped_experiment_ids()
    if scoped_ids is None and _raw_request_has_field(
        message.DESCRIPTOR.fields_by_name["experiment_ids"]
    ):
        scoped_ids = list(message.experiment_ids)
    allowed_ids = (
        {str(_parse_experiment_id(value)) for value in scoped_ids}
        if scoped_ids is not None
        else None
    )
    decisions: dict[str, bool] = {}

    def can_read(experiment_id: str) -> bool:
        # A backend/plugin may ignore experiment_ids, so the response must enforce even an
        # empty effective scope. Without a finite scope, use the same checks as point reads.
        if allowed_ids is not None and experiment_id not in allowed_ids:
            return False
        if experiment_id not in decisions:
            experiment = (RESOURCE_TYPE_EXPERIMENT, experiment_id)
            decisions[experiment_id] = authorize(
                username,
                experiment,
                [
                    Requirement(RESOURCE_TYPE_EXPERIMENT, experiment_id, "read"),
                    Requirement(
                        RESOURCE_TYPE_TRACE, "*", "read", fallback_if_no_grant=(experiment,)
                    ),
                ],
            )
        return decisions[experiment_id]

    return can_read


def redact_batch_trace_assessments(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = BatchGetTraces.Response()
    parse_dict(resp.json, response_message)
    can_read_experiment = _batch_trace_read_predicate(_get_request_message(BatchGetTraces()))
    withheld = False
    for trace in list(response_message.traces):
        if not can_read_experiment(trace.trace_info.trace_location.mlflow_experiment.experiment_id):
            response_message.traces.remove(trace)
            withheld = True
    trace_infos = [t.trace_info for t in response_message.traces]
    withheld |= _withhold_denied_assessments(trace_infos)
    withheld |= _withhold_denied_trace_metadata_siblings(
        [info.trace_metadata for info in trace_infos], authenticate_request().username
    )
    if withheld:
        resp.data = message_to_json(response_message)


def redact_batch_trace_info_assessments(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = BatchGetTraceInfos.Response()
    parse_dict(resp.json, response_message)
    can_read_experiment = _batch_trace_read_predicate(_get_request_message(BatchGetTraceInfos()))
    withheld = False
    for trace_info in list(response_message.trace_infos):
        if not can_read_experiment(trace_info.trace_location.mlflow_experiment.experiment_id):
            response_message.trace_infos.remove(trace_info)
            withheld = True
    withheld |= _withhold_denied_assessments(response_message.trace_infos)
    withheld |= _withhold_denied_trace_metadata_siblings(
        [info.trace_metadata for info in response_message.trace_infos],
        authenticate_request().username,
    )
    if withheld:
        resp.data = message_to_json(response_message)


def redact_search_traces_v3_assessments(resp: Response) -> None:
    if sender_is_admin():
        return
    response_message = SearchTracesV3.Response()
    parse_dict(resp.json, response_message)
    username = authenticate_request().username
    withheld = _withhold_denied_assessments(response_message.traces)
    withheld |= _withhold_denied_trace_metadata_siblings(
        [info.trace_metadata for info in response_message.traces], username
    )
    if withheld:
        resp.data = message_to_json(response_message)


def filter_list_gateway_secrets(resp: Response) -> None:
    """Filter ``ListGatewaySecretInfos`` responses to secrets the caller can read."""
    if sender_is_admin():
        return
    response_message = ListGatewaySecretInfos.Response()
    parse_dict(resp.json, response_message)
    can_read = _role_based_read_predicate(authenticate_request().username, "gateway_secret")
    kept = [row for row in response_message.secrets if can_read(row.secret_id)]
    response_message.ClearField("secrets")
    response_message.secrets.extend(kept)
    resp.data = message_to_json(response_message)


def redact_secrets_config_for_non_admins(resp: Response) -> None:
    """Strip ``using_default_passphrase`` from the gateway secrets config for non-admins.

    The endpoint is authenticated-open so the gateway UI can read ``secrets_available``, but
    ``using_default_passphrase`` reveals whether gateway secrets use the default encryption
    passphrase — a server security-posture signal that should stay admin-only.
    """
    if sender_is_admin():
        return
    body = resp.json
    if isinstance(body, dict) and "using_default_passphrase" in body:
        resp.data = json.dumps({k: v for k, v in body.items() if k != "using_default_passphrase"})


def filter_list_artifacts_proxy(resp: Response) -> None:
    """Withhold run directories from an experiment-root listing whose run tier denies reads.

    Listing ``<experiment_id>`` returns one entry per run -- the bare ``<run_id>`` directory --
    beside the ``models`` and ``traces`` folders. The request is authorized against the
    experiment, so a caller holding ``(run, *, DENY)`` was still handed every run id: an
    enumeration of runs whose contents are correctly denied. Run grants are wildcard-only, so a
    single tier decision covers every entry, and an entry is withheld exactly when a point read
    of it would be denied. The ``models`` and ``traces`` folder names stay: they are tier
    folders, not resource ids, and listing either is judged against that tier.
    """
    if sender_is_admin():
        return
    artifact_path = _artifact_proxy_path()
    if not artifact_path:
        # The destination root lists experiment directories, which name no run.
        return
    canonical = _canonical_artifact_proxy_path(artifact_path)
    if canonical is None:
        return
    canonical = _without_dot_segments(canonical)
    experiment_id = _experiment_id_from_canonical_proxy_path(canonical)
    if experiment_id is None:
        return
    remainder = _EXPERIMENT_ID_PATTERN.sub("", f"{canonical.lstrip('/')}/", count=1)
    if [segment for segment in remainder.split("/") if segment]:
        # Not the experiment root: the listed directory already names a tier, and the
        # request-time check judged the request against it.
        return
    username = getattr(g, "mlflow_authenticated_user", None) or authenticate_request().username
    if _authorize_artifact_proxy_resolved(
        ((RESOURCE_TYPE_RUN,), (RESOURCE_TYPE_EXPERIMENT, experiment_id)),
        username,
        "read",
        _get_permission_from_experiment_id_artifact_proxy,
    ):
        return
    response_message = ListArtifacts.Response()
    parse_dict(resp.json, response_message)
    for file_info in list(response_message.files):
        if _RUN_ID_SEGMENT_PATTERN.fullmatch(file_info.path):
            response_message.files.remove(file_info)
    resp.data = message_to_json(response_message)


AFTER_REQUEST_PATH_HANDLERS = {
    CreateExperiment: set_up_created_experiment,
    SetExperimentTag: record_schedule_owner,
    DeleteExperimentTag: forget_schedule_owner,
    CreateRegisteredModel: set_can_manage_registered_model_permission,
    SearchLoggedModels: redact_search_logged_model_run_ids,
    DeleteRegisteredModel: delete_can_manage_registered_model_permission,
    GetModelVersion: redact_model_version_siblings,
    GetModelVersionByAlias: redact_model_version_by_alias_siblings,
    GetLatestVersions: redact_latest_versions_siblings,
    CreateModelVersion: redact_created_model_version_siblings,
    UpdateModelVersion: redact_updated_model_version_siblings,
    TransitionModelVersionStage: redact_transitioned_model_version_siblings,
    CreateLoggedModel: redact_created_logged_model_run_ids,
    FinalizeLoggedModel: redact_finalize_logged_model_run_ids,
    GetLoggedModel: redact_get_logged_model_run_ids,
    GetMetricHistory: redact_metric_history_model_ids,
    SetLoggedModelTags: redact_set_logged_model_tags_run_ids,
    GetRun: redact_get_run_model_links,
    SearchRuns: redact_search_runs_model_links,
    # An Issue names the run it came from, so every Issue-bearing response withholds it.
    GetIssue: redact_get_issue_source_run,
    CreateIssue: redact_created_issue_source_run,
    UpdateIssue: redact_updated_issue_source_run,
    SearchIssues: redact_search_issues_source_runs,
    StartTrace: redact_start_trace_metadata,
    StartTraceV3: redact_start_trace_v3_metadata,
    EndTrace: redact_end_trace_metadata,
    GetTraceInfo: redact_trace_info_metadata,
    SearchTraces: redact_search_traces_metadata,
    GetTrace: redact_trace_assessments,
    GetTraceInfoV3: redact_trace_info_v3_assessments,
    BatchGetTraces: redact_batch_trace_assessments,
    BatchGetTraceInfos: redact_batch_trace_info_assessments,
    SearchTracesV3: redact_search_traces_v3_assessments,
    SearchModelVersions: filter_search_model_versions,
    SearchEvaluationDatasets: filter_search_evaluation_datasets,
    GetRegisteredModel: redact_get_registered_model_versions,
    SearchRegisteredModels: filter_search_registered_models,
    UpdateRegisteredModel: redact_update_registered_model_versions,
    RenameRegisteredModel: rename_registered_model_permission,
    RegisterScorer: set_can_manage_scorer_permission,
    ListEndpointGuardrailConfigs: redact_list_guardrail_config_scorers,
    AddGuardrailToEndpoint: redact_guardrail_config_scorer,
    UpdateEndpointGuardrailConfig: redact_guardrail_config_scorer,
    DeleteScorer: delete_scorer_permissions_cascade,
    ListReviewQueues: filter_list_review_queues,
    CreateGatewaySecret: set_can_manage_gateway_secret_permission,
    DeleteGatewaySecret: delete_gateway_secret_permissions_cascade,
    CreateGatewayEndpoint: set_can_manage_gateway_endpoint_permission,
    DeleteGatewayEndpoint: delete_gateway_endpoint_permissions_cascade,
    CreateGatewayModelDefinition: set_can_manage_gateway_model_definition_permission,
    DeleteGatewayModelDefinition: delete_gateway_model_definition_permissions_cascade,
    # Cross-resource gateway list endpoints: filter rows to what the caller can read.
    AttachModelToGatewayEndpoint: redact_attached_model_mapping,
    GetGatewayEndpoint: redact_get_gateway_endpoint_model_definitions,
    UpdateGatewayEndpoint: redact_update_gateway_endpoint_model_definitions,
    ListGatewayEndpoints: filter_list_gateway_endpoints,
    GetGatewayModelDefinition: redact_get_gateway_model_definition_secrets,
    UpdateGatewayModelDefinition: redact_update_gateway_model_definition_secrets,
    ListGatewayModelDefinitions: filter_list_gateway_model_definitions,
    ListGatewaySecretInfos: filter_list_gateway_secrets,
    ListWorkspaces: filter_list_workspaces,
    CreateWorkspace: _seed_default_workspace_roles,
    DeleteWorkspace: _cleanup_workspace_permissions,
}

# After-request handlers that make the authorization decision for their route by
# filtering or redacting the response. Every other after-request handler is a side
# effect of a write that a before-request validator must have already authorized.
_SELF_AUTHORIZING_AFTER_REQUEST_HANDLERS = frozenset({
    filter_search_model_versions,
    filter_search_registered_models,
    filter_list_review_queues,
    filter_list_gateway_endpoints,
    filter_list_gateway_model_definitions,
    filter_list_gateway_secrets,
    filter_list_workspaces,
    redact_secrets_config_for_non_admins,
})


def get_after_request_handler(request_class):
    return AFTER_REQUEST_PATH_HANDLERS.get(request_class)


_AJAX_GATEWAY_PATHS = frozenset([
    GATEWAY_SUPPORTED_PROVIDERS,
    GATEWAY_SUPPORTED_MODELS,
    GATEWAY_PROVIDER_CONFIG,
    GATEWAY_SECRETS_CONFIG,
    INVOKE_SCORER,
])

AFTER_REQUEST_HANDLERS = {
    (http_path, method): handler
    for http_path, handler, methods in get_endpoints(get_after_request_handler)
    for method in methods
    if handler is not None
    and "/graphql" not in http_path
    and "/scorers/online-config" not in http_path
    and "/mlflow/server-info" not in http_path
    and http_path not in _AJAX_GATEWAY_PATHS
    and handler in AFTER_REQUEST_PATH_HANDLERS.values()
}

# Precompile every parameterized path for after-request handlers. AFTER_REQUEST_HANDLERS is keyed
# by the Flask rule, so a key like ".../traces/<trace_id>" can never equal a concrete request path
# and its handler is unreachable by exact match. This table is the regex fallback _after_request
# needs in order to dispatch them. Scoping it to "/workspaces/" left the response filters on every
# other parameterized route registered but never run -- authorization still passed, so the route
# answered 200 with the fields the filter exists to remove.
PARAMETERIZED_AFTER_REQUEST_HANDLERS = {
    (_re_compile_path(path), method): handler
    for (path, method), handler in AFTER_REQUEST_HANDLERS.items()
    if "<" in path
}

# GATEWAY_SECRETS_CONFIG is excluded from the auto-built handlers above (it is an ajax gateway
# path); register its non-admin redaction filter explicitly.
AFTER_REQUEST_HANDLERS[(GATEWAY_SECRETS_CONFIG, "GET")] = redact_secrets_config_for_non_admins

# The proxied artifact listing is dispatched by path prefix rather than by proto (see
# `_get_proxy_artifact_validator`), so it is absent from the auto-built table above. Its path is
# the prefix exactly -- the download route carries a further `/<artifact_path>` segment -- so an
# exact-match key reaches the listing alone.
for _artifact_list_path in (
    f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/artifacts",
    f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/artifacts",
):
    AFTER_REQUEST_HANDLERS[(_artifact_list_path, "GET")] = filter_list_artifacts_proxy
    AFTER_REQUEST_HANDLERS[(_add_static_prefix(_artifact_list_path), "GET")] = (
        filter_list_artifacts_proxy
    )


@catch_mlflow_exception
def _after_request(resp: Response):
    if 400 <= resp.status_code < 600:
        return resp

    handler = AFTER_REQUEST_HANDLERS.get((request.path, request.method))
    if handler is None:
        # Fall back to regex matching: a parameterized rule never matches by exact path.
        for (path, method), candidate in PARAMETERIZED_AFTER_REQUEST_HANDLERS.items():
            if method != request.method:
                continue
            if path.fullmatch(request.path):
                handler = candidate
                break

    if handler is not None:
        handler(resp)
    return resp


# The admin credentials that earlier MLflow versions shipped in basic_auth.ini
# (https://github.com/advisories/GHSA-gq3w-7jj3-x7gr). The password is never accepted for
# bootstrapping a new admin user or for logging in as an admin, and deployments where an admin
# still has it are warned at startup.
_LEGACY_DEFAULT_ADMIN_USERNAME = "admin"
_LEGACY_DEFAULT_ADMIN_PASSWORD = "password1234"


def _is_disabled_legacy_admin_login(username: str, password: str, user: User | None = None) -> bool:
    """Whether a credential that passed ``store.authenticate_user`` is the legacy default password
    on an admin account, which the server no longer accepts.

    Upgraded deployments keep starting so nobody is locked out of the server, but the publicly
    known admin credential must not stay usable. Rotation needs no working admin login: set
    ``MLFLOW_AUTH_ADMIN_PASSWORD`` (or ``admin_password``) and restart, see ``create_admin_user``.
    """
    if password != _LEGACY_DEFAULT_ADMIN_PASSWORD:
        return False
    if user is None:
        try:
            user = store.get_user(username)
        except MlflowException:
            return False
    if not user.is_admin:
        return False
    _logger.warning(
        f"Rejected a login by admin user '{username}' with the insecure default password that "
        "older MLflow versions shipped in basic_auth.ini "
        "(https://github.com/advisories/GHSA-gq3w-7jj3-x7gr). To rotate it, set "
        f"{MLFLOW_AUTH_ADMIN_PASSWORD.name} (or `admin_password` in the configuration file "
        f"referenced by {MLFLOW_AUTH_CONFIG_PATH.name}) to a new password and restart the server."
    )
    return True


def _validate_bootstrap_admin_username(username: str | None) -> None:
    if not username:
        raise MlflowException(
            "MLflow Authentication needs a username for the admin user, but none is configured "
            f"(or it is empty). Set the {MLFLOW_AUTH_ADMIN_USERNAME.name} environment variable, "
            "or set `admin_username` in the configuration file referenced by "
            f"{MLFLOW_AUTH_CONFIG_PATH.name}, and restart the server."
        )


def _validate_bootstrap_admin_password(username: str, password: str | None) -> None:
    if not password:
        raise MlflowException(
            f"MLflow Authentication needs a password to create the admin user '{username}', "
            "but none is configured (or it is empty). MLflow ships no default admin password. "
            "Set the "
            f"{MLFLOW_AUTH_ADMIN_PASSWORD.name} environment variable, or set `admin_password` "
            f"in the configuration file referenced by {MLFLOW_AUTH_CONFIG_PATH.name}, and "
            "restart the server."
        )
    if password == _LEGACY_DEFAULT_ADMIN_PASSWORD:
        raise MlflowException(
            "Refusing to use the insecure default password that older MLflow versions shipped "
            f"in basic_auth.ini for the admin user '{username}' "
            "(https://github.com/advisories/GHSA-gq3w-7jj3-x7gr). Set "
            f"{MLFLOW_AUTH_ADMIN_PASSWORD.name} or `admin_password` in the configuration file "
            f"referenced by {MLFLOW_AUTH_CONFIG_PATH.name} to a different password."
        )
    # Apply the store's password policy here so a too-short bootstrap password names the
    # setting to fix, like the other misconfigurations, instead of failing inside create_user.
    try:
        _validate_password(password)
    except MlflowException as e:
        raise MlflowException(
            f"The configured password for the admin user '{username}' is invalid: {e.message} "
            f"Set {MLFLOW_AUTH_ADMIN_PASSWORD.name} or `admin_password` in the configuration "
            f"file referenced by {MLFLOW_AUTH_CONFIG_PATH.name} to a valid password."
        ) from e


def bootstrap_admin_user() -> None:
    """Initialize the auth store and create the admin user if it does not exist yet.

    Runs in every worker via ``create_app`` and, before any worker exists, in the
    ``mlflow server`` process. The uvicorn supervisor restarts workers that die while loading
    the app, so a bootstrap failure inside a worker would otherwise turn into an endless
    restart loop instead of one clear error that exits the command.
    """
    store.init_db(auth_config.database_uri, read_db_uri=auth_config.read_database_uri)
    create_admin_user(auth_config.admin_username, auth_config.admin_password)


def _warn_if_legacy_default_password_in_use(username: str) -> None:
    # The configured password only matters for bootstrapping, so inspect the stored credentials
    # instead. Besides the configured admin, always check the historical `admin` account: an
    # operator who overrides the bootstrap username on an upgraded deployment must still hear
    # that the publicly known credential is usable.
    for candidate in dict.fromkeys((username, _LEGACY_DEFAULT_ADMIN_USERNAME)):
        if store.authenticate_user(candidate, _LEGACY_DEFAULT_ADMIN_PASSWORD, use_primary=True):
            _logger.warning(
                f"The MLflow basic auth user '{candidate}' still uses the insecure default "
                "password that older MLflow versions shipped in basic_auth.ini "
                "(https://github.com/advisories/GHSA-gq3w-7jj3-x7gr); admin logins with it are "
                f"rejected. Rotate it by setting {MLFLOW_AUTH_ADMIN_PASSWORD.name} (or "
                "`admin_password` in the configuration file) to a new password and restarting "
                f"the server, or have another admin update it via {UPDATE_USER_PASSWORD} or "
                "delete the user."
            )


def _init_store_for_app() -> None:
    if _MLFLOW_AUTH_ADMIN_BOOTSTRAPPED.get():
        # The `mlflow server` CLI already bootstrapped the admin user and ran the legacy-password
        # check before spawning this worker, so only the store engine needs initializing here.
        # This trusts that the CLI resolved the same `database_uri` as this worker. The variable
        # is private and only the CLI sets it; importing `create_app` directly with it set skips
        # both checks.
        store.init_db(auth_config.database_uri, read_db_uri=auth_config.read_database_uri)
    else:
        bootstrap_admin_user()


def create_admin_user(username: str | None, password: str | None) -> None:
    _validate_bootstrap_admin_username(username)
    # Read from the primary database: with a read replica configured, replication lag during a
    # restart could make an existing admin look absent and fail bootstrap for a missing password.
    if not store.has_user(username, use_primary=True):
        _validate_bootstrap_admin_password(username, password)
        try:
            store.create_user(username, password, is_admin=True)
            _logger.info(f"Created admin user '{username}'.")
        except MlflowException as e:
            # When multiple workers are starting up at the same time, it's possible
            # that they try to create the admin user at the same time and one of them
            # will succeed while the others will fail with an IntegrityError.
            if not isinstance(e.__cause__, sqlalchemy.exc.IntegrityError):
                raise
    elif (
        password is not None
        and password != _LEGACY_DEFAULT_ADMIN_PASSWORD
        and store.authenticate_user(username, _LEGACY_DEFAULT_ADMIN_PASSWORD, use_primary=True)
    ):
        # Upgrade path for deployments bootstrapped with the shipped default: logins with it are
        # rejected, so the configured bootstrap password doubles as the rotation mechanism that
        # needs no working admin credential. A configured legacy value is a stale copy of the old
        # ini rather than a rotation request, so it must not fail startup: the deployment keeps
        # running with the login block and the warning below.
        _validate_bootstrap_admin_password(username, password)
        store.update_user(username, password=password)
        _logger.warning(
            f"Replaced the insecure default password of admin user '{username}' with the "
            f"configured one. Unset {MLFLOW_AUTH_ADMIN_PASSWORD.name} (or remove "
            "`admin_password` from the configuration file) now that the rotation is done."
        )
    _warn_if_legacy_default_password_in_use(username)


def alert(href: str):
    return render_template_string(
        r"""
<script type = "text/javascript">
{% with messages = get_flashed_messages() %}
  {% if messages %}
    {% for message in messages %}
      alert("{{ message }}");
    {% endfor %}
  {% endif %}
{% endwith %}
      window.location.href = "{{ href }}";
</script>
""",
        href=href,
    )


def signup():
    return render_template_string(
        r"""
<style>
  form {
    background-color: #F5F5F5;
    border: 1px solid #CCCCCC;
    border-radius: 4px;
    padding: 20px;
    max-width: 400px;
    margin: 0 auto;
    font-family: Arial, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }

  input[type=text], input[type=password] {
    width: 100%;
    padding: 10px;
    margin-bottom: 10px;
    border: 1px solid #CCCCCC;
    border-radius: 4px;
    box-sizing: border-box;
  }
  input[type=submit] {
    background-color: rgb(34, 114, 180);
    color: #FFFFFF;
    border: none;
    border-radius: 4px;
    padding: 10px 20px;
    cursor: pointer;
    font-size: 16px;
    font-weight: bold;
  }

  input[type=submit]:hover {
    background-color: rgb(14, 83, 139);
  }

  .logo-container {
    display: flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 10px;
  }

  .logo {
    max-width: 150px;
    margin-right: 10px;
  }
</style>

<form action="{{ users_route }}" method="post">
  <input type="hidden" name="csrf_token" value="{{ csrf_token() }}"/>
  <div class="logo-container">
    {% autoescape false %}
    {{ mlflow_logo }}
    {% endautoescape %}
  </div>
  <label for="username">Username:</label>
  <br>
  <input type="text" id="username" name="username" minlength="4">
  <br>
  <label for="password">Password:</label>
  <br>
  <input type="password" id="password" name="password" minlength="12">
  <br>
  <br>
  <input type="submit" value="Sign up">
</form>
""",
        mlflow_logo=MLFLOW_LOGO,
        users_route=CREATE_USER_UI,
    )


@catch_mlflow_exception
def create_user_ui(csrf):
    csrf.protect()
    content_type = request.headers.get("Content-Type")
    if content_type == "application/x-www-form-urlencoded":
        username = request.form["username"]
        password = request.form["password"]

        if not username or not password:
            message = "Username and password cannot be empty."
            return make_response(message, 400)

        if store.has_user(username):
            flash(f"Username has already been taken: {username}")
            return alert(href=SIGNUP)

        store.create_user(username, password)
        flash(f"Successfully signed up user: {username}")
        return alert(href=HOME)
    else:
        message = "Invalid content type. Must be application/x-www-form-urlencoded"
        return make_response(message, 400)


@catch_mlflow_exception
def create_user():
    if not request.is_json:
        return make_response("Invalid content type. Must be application/json", 400)

    username = _get_request_param("username")
    password = _get_request_param("password")

    if not username or not password:
        return make_response("Username and password cannot be empty.", 400)

    user = store.create_user(username, password)
    return jsonify({"user": user.to_json()})


@catch_mlflow_exception
def get_user():
    username = _get_request_param("username")
    user = store.get_user(username)
    return jsonify({"user": user.to_json()})


@catch_mlflow_exception
def list_users():
    # Eager-load each user's roles in one batch so the admin Users tab doesn't
    # have to fan out per-user requests. Per-user roles are scoped to what the
    # caller is allowed to see, mirroring ``list_user_roles``:
    # - super admin / self → every role
    # - workspace admin → roles in workspaces they administer
    requester = authenticate_request().username
    requester_user = store.get_user(requester)
    admin_workspaces: set[str] | None = (
        None
        if requester_user.is_admin
        else store.list_workspace_admin_workspaces(requester_user.id)
    )
    # Non-admins only see users who have a role in the requested workspace.
    scope_to_workspace = MLFLOW_ENABLE_WORKSPACES.get() and not requester_user.is_admin
    workspace = workspace_context.get_request_workspace() if scope_to_workspace else None
    # Everyone is a member of the default workspace when it's opened to all users.
    if (
        workspace
        and _user_inherits_default_workspace_grant(workspace)
        and get_permission(auth_config.default_permission).can_use
    ):
        scope_to_workspace = False
    # Workspace managers need the full roster to onboard users into their workspace.
    if workspace and workspace in admin_workspaces:
        scope_to_workspace = False
    # Super admins can use every workspace; a missing workspace ("") matches no one else.
    users_with_roles = store.list_users_with_roles(
        workspace=(workspace or "") if scope_to_workspace else None, requester=requester
    )
    response_users = []
    for u, roles in users_with_roles:
        if admin_workspaces is None or u.username == requester:
            visible_roles = roles
        else:
            visible_roles = [r for r in roles if r.workspace in admin_workspaces]
        response_users.append({
            "id": u.id,
            "username": u.username,
            "is_admin": u.is_admin,
            "roles": [r.to_json() for r in visible_roles],
        })
    return jsonify({"users": response_users})


@catch_mlflow_exception
def get_current_user():
    # HTTP Basic Auth doesn't set any identifying cookie, so the frontend has
    # no way to know *which* user the browser authenticated as. This endpoint
    # returns minimal identity info (no password hash, no permission arrays)
    # for the currently authenticated user.
    #
    # ``is_basic_auth`` lets the frontend gate Basic-Auth-only affordances
    # (the logout XHR trick and the change-password modal) on deployments
    # that swap in a custom ``authorization_function``.
    username = authenticate_request().username
    user = store.get_user(username)
    is_basic_auth = auth_config.authorization_function == DEFAULT_AUTHORIZATION_FUNCTION
    return jsonify({
        "user": {"id": user.id, "username": user.username, "is_admin": user.is_admin},
        "is_basic_auth": is_basic_auth,
    })


@dataclass
class _UserRolePermissionRow:
    """One row of ``GET /users/permissions/list``: a single grant on one of the
    user's roles, enriched with role identity so the frontend can split the
    "Direct permissions" view (rows whose ``role_name`` matches the synthetic
    ``__user_<id>__`` pattern) from the "Role permissions" view.
    """

    role_id: int
    role_name: str
    workspace: str
    resource_type: str
    resource_pattern: str
    permission: str


def _list_user_role_permissions(username: str) -> tuple[bool, list[_UserRolePermissionRow]]:
    """Flatten every role-derived permission grant the user holds.

    Returns ``(is_admin, rows)`` where ``rows`` covers all roles the user is
    assigned to (including the synthetic ``__user_<id>__`` role used by the
    ``grant`` / ``revoke`` convenience APIs). The ``workspace`` of each row is
    the role's workspace; because resource-level grants are written into roles
    scoped to the resource's workspace, that's equivalent to the resource's
    workspace.
    """
    user = store.get_user(username)
    rows = [
        _UserRolePermissionRow(
            role_id=role.id,
            role_name=role.name,
            workspace=role.workspace,
            resource_type=rp.resource_type,
            resource_pattern=rp.resource_pattern,
            permission=rp.permission,
        )
        for role in store.list_user_roles(user.id)
        for rp in role.permissions
    ]
    return user.is_admin, rows


@catch_mlflow_exception
def list_current_user_permissions():
    # Sender == target. Returns every permission grant across every role the
    # user holds, plus ``is_admin`` at the top level so the frontend can show
    # admin status without a second call to ``/users/get``.
    # ADVISORY ONLY: the UI gates controls on this and silently no-ops a denied action without
    # issuing the request, so a UI that appears to accept an edit may never have attempted it.
    username = authenticate_request().username
    is_admin, rows = _list_user_role_permissions(username)
    return jsonify({"is_admin": is_admin, "permissions": [asdict(r) for r in rows]})


@catch_mlflow_exception
def list_user_permissions():
    # Admin / self / workspace-admin-of-target view of one user's permissions
    # across every role they hold. Workspace admins see only rows in workspaces
    # they administer; super admins and self see everything. Mirrors
    # ``list_user_roles``'s response-scoping.
    username = _get_request_param("username")
    is_admin, rows = _list_user_role_permissions(username)

    requester = authenticate_request().username
    requester_user = store.get_user(requester)
    if not (requester_user.is_admin or requester == username):
        admin_workspaces = store.list_workspace_admin_workspaces(requester_user.id)
        rows = [r for r in rows if r.workspace in admin_workspaces]

    return jsonify({"is_admin": is_admin, "permissions": [asdict(r) for r in rows]})


@catch_mlflow_exception
def update_user_password():
    username = _get_request_param("username")
    password = _get_request_param("password")
    # Self-service flows re-assert current_password so a hijacked browser
    # session can't silently rotate it. Admin paths skip this check.
    sender = authenticate_request()
    sender_username = getattr(sender, "username", None)
    if sender_username == username:
        body = request.get_json(silent=True) or {}
        current_password = body.get("current_password")
        if not current_password:
            raise MlflowException(
                "Current password is required when changing your own password.",
                INVALID_PARAMETER_VALUE,
            )
        if not store.authenticate_user(username, current_password):
            raise MlflowException(
                "Current password does not match.",
                INVALID_PARAMETER_VALUE,
            )
        # Self-service only: equality avoids re-running bcrypt, and admin
        # paths skip it so they don't leak a same-vs-different oracle.
        if password == current_password:
            raise MlflowException(
                "New password must differ from the current password.",
                INVALID_PARAMETER_VALUE,
            )
    store.update_user(username, password=password)
    _invalidate_user_auth_cache(username)
    return make_response({})


@catch_mlflow_exception
def update_user_admin():
    username = _get_request_param("username")
    is_admin = _get_request_param("is_admin")
    store.update_user(username, is_admin=is_admin)
    _invalidate_user_auth_cache(username)
    return make_response({})


@catch_mlflow_exception
def delete_user():
    username = _get_request_param("username")
    # Admins cannot delete their own account — like blocking ``root`` from
    # ``userdel root`` on Unix. Without this guard the request still succeeds
    # but leaves the caller in a broken state (browser still has Basic Auth
    # creds for a now-missing user, so every subsequent request 401s).
    #
    # ``authenticate_request()`` can return a ``Response`` (401 challenge)
    # rather than an ``Authorization`` object, so guard the ``.username``
    # access with ``getattr`` — same pattern ``update_user_password`` uses.
    sender = authenticate_request()
    sender_username = getattr(sender, "username", None)
    if username == sender_username:
        raise MlflowException(
            "Users cannot delete their own account. Ask another admin to delete this user instead.",
            BAD_REQUEST,
        )
    store.delete_user(username)
    _invalidate_user_auth_cache(username)
    return make_response({})


# =============================================================================
# Unified per-user permission convenience handlers
# =============================================================================


# Workspace rejection + resource_type / permission validation live on the store
# layer (sqlalchemy_store.grant/revoke_user_resource_permission); the handlers
# defer so both paths share one source of truth.


@catch_mlflow_exception
def grant_user_permission():
    username = _get_request_param("username")
    resource_type = _get_request_param("resource_type")
    resource_id = _get_request_param("resource_id")
    permission = _get_request_param("permission")
    store.get_user(username)
    store.grant_user_resource_permission(username, resource_type, resource_id, permission)
    return make_response({})


@catch_mlflow_exception
def revoke_user_permission():
    username = _get_request_param("username")
    resource_type = _get_request_param("resource_type")
    resource_id = _get_request_param("resource_id")
    store.get_user(username)
    store.revoke_user_resource_permission(username, resource_type, resource_id)
    return make_response({})


@catch_mlflow_exception
def get_user_permission():
    username = _get_request_param("username")
    resource_type = _get_request_param("resource_type")
    resource_id = _get_request_param("resource_id")
    # Unknown *users* and unsupported resource_types raise 4xx; unknown *resources*
    # (e.g. nonexistent experiment_id) intentionally return ``allowed=False`` —
    # matches the deny-by-default semantics of the runtime authorization check.
    store.get_user(username)
    permission = _resolve_user_permission_for_resource(username, resource_type, resource_id)
    # ``allowed`` mirrors ``can_use`` (regular access tier). READ alone is not
    # sufficient — callers needing a different cut inspect ``permission`` directly.
    return make_response(
        GetUserPermissionResult(allowed=permission.can_use, permission=permission.name).to_json()
    )


# =============================================================================
# GraphQL Authorization
# =============================================================================

_auth_initialized = False


def is_auth_enabled() -> bool:
    return _auth_initialized


def _graphql_get_permission_for_experiment(experiment_id: str, username: str) -> Permission:
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="experiment",
            resource_key=experiment_id,
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _graphql_get_permission_for_run(run_id: str, username: str) -> Permission:
    run = _get_tracking_store().get_run(run_id)
    experiment_id = run.info.experiment_id
    return _get_role_permission_or_default(
        _role_permission_for(
            username=username,
            resource_type="experiment",
            resource_key=experiment_id,
            workspace_lookup_id=experiment_id,
            workspace_fetcher=_get_tracking_store().get_experiment,
            workspace_label="experiment",
        ),
    )


def _graphql_get_permission_for_model(model_name: str, username: str) -> Permission:
    return _registry_name_permission(username, "registered_model", model_name)


def _graphql_can_read_experiment(experiment_id: str, username: str) -> bool:
    return _graphql_get_permission_for_experiment(experiment_id, username).can_read


def _graphql_can_read_run(run_id: str, username: str) -> bool:
    resolved = _run_requirement(run_id, "read")
    if resolved is None:
        return False
    anchor, requirements = resolved
    return authorize(username, anchor, requirements)


def _graphql_can_read_model(model_name: str, username: str) -> bool:
    return _graphql_get_permission_for_model(model_name, username).can_read


class GraphQLAuthorizationMiddleware:
    """
    Graphene middleware that enforces per-object authorization for GraphQL queries.

    This middleware checks user permissions before resolving protected fields.
    It integrates with MLflow's basic-auth permission system.
    """

    PROTECTED_FIELDS = {
        "mlflowGetExperiment",
        "mlflowGetRun",
        "mlflowListArtifacts",
        "mlflowGetMetricHistoryBulkInterval",
        "mlflowSearchRuns",
        "mlflowSearchDatasets",
        "mlflowSearchModelVersions",
    }
    # Nested fields, keyed by (parent GraphQL type, field name). ``run.modelVersions``
    # (reachable via mlflowGetRun / mlflowSearchRuns) resolves through the unfiltered search
    # implementation, so it needs the same per-model filter as the top-level search. Keying
    # on the parent type keeps the same-named, already-filtered sub-field of
    # ``MlflowSearchModelVersionsResponse`` out of the middleware.
    PROTECTED_NESTED_FIELDS = {("MlflowRunExtension", "modelVersions")}

    def resolve(self, next, root, info, **args):
        """
        Middleware resolve function called for every field resolution.

        Args:
            next: The next resolver in the chain
            root: The root value object
            info: GraphQL resolve info containing field name and context
            args: Field arguments as keyword arguments

        Returns:
            The resolved value or an error response
        """
        field_name = info.field_name

        if (
            field_name not in self.PROTECTED_FIELDS
            and (info.parent_type.name, field_name) not in self.PROTECTED_NESTED_FIELDS
        ):
            return next(root, info, **args)

        try:
            authorization = authenticate_request()
            if isinstance(authorization, Response):
                return None
            username = authorization.username

            # Resolved once per request; this runs for every protected field.
            if "_graphql_sender_is_admin" not in g:
                g._graphql_sender_is_admin = sender_is_admin()
            if g._graphql_sender_is_admin:
                return next(root, info, **args)
        except Exception:
            _logger.warning("GraphQL authorization failed: auth system error", exc_info=True)
            return None

        try:
            if not self._check_authorization(field_name, args, username):
                _logger.debug(f"GraphQL authorization denied for {field_name} by user {username}")
                return None
        except MlflowException:
            return None
        except Exception:
            _logger.warning(f"GraphQL authorization error for {field_name}", exc_info=True)
            return None

        result = next(root, info, **args)
        return self._post_resolve(field_name, result, username) if result is not None else None

    def _check_authorization(self, field_name: str, args: dict[str, Any], username: str) -> bool:
        """
        Check if the user is authorized to access the requested field.

        Args:
            field_name: The GraphQL field being resolved
            args: The field arguments
            username: The authenticated username

        Returns:
            True if authorized, False otherwise
        """
        input_obj = args.get("input")
        if input_obj is None:
            # No input means no specific resource to check
            return True

        if field_name == "mlflowGetExperiment":
            if experiment_id := getattr(input_obj, "experiment_id", None):
                return _graphql_can_read_experiment(experiment_id, username)

        elif field_name in ("mlflowGetRun", "mlflowListArtifacts"):
            if run_id := (
                getattr(input_obj, "run_id", None) or getattr(input_obj, "run_uuid", None)
            ):
                return _graphql_can_read_run(run_id, username)

        elif field_name == "mlflowGetMetricHistoryBulkInterval":
            run_ids = getattr(input_obj, "run_ids", None) or []
            for run_id in run_ids:
                if not _graphql_can_read_run(run_id, username):
                    return False

        elif field_name in ("mlflowSearchRuns", "mlflowSearchDatasets"):
            if experiment_ids := (getattr(input_obj, "experiment_ids", None) or []):
                can_read = _role_based_read_predicate(
                    username,
                    "experiment",
                    also_require=(
                        [Requirement(RESOURCE_TYPE_RUN, "*", ACTION_NOT_DENIED)]
                        if field_name == "mlflowSearchRuns"
                        else []
                    ),
                )
                readable_ids = [exp_id for exp_id in experiment_ids if can_read(exp_id)]
                if not readable_ids:
                    return False
                input_obj.experiment_ids = readable_ids

        elif field_name == "mlflowSearchModelVersions":
            # Row filtering in ``_post_resolve`` cannot cover a ``run_id`` selector: the caller
            # learns the run a returned version belongs to from the query matching at all, not from
            # a field. So this refuses the request exactly as REST's
            # ``validate_can_search_model_versions`` does.
            if _model_version_filter_selects_run(getattr(input_obj, "filter", None) or ""):
                return _run_tier_not_denied_in_workspace(username)

        return True

    def _post_resolve(self, field_name: str, result, username: str):
        """Apply post-resolution filtering on GraphQL results."""
        if field_name == "mlflowSearchModelVersions":
            return self._filter_model_versions_result(result, username)
        # A bare field-name match is enough here: ``resolve`` only lets ``modelVersions``
        # through when its parent type is listed in ``PROTECTED_NESTED_FIELDS``.
        if field_name == "modelVersions":
            can_read = self._model_version_read_predicate(username)
            retained = [mv for mv in result if can_read(mv)]
            _withhold_denied_version_siblings(retained, username)
            return retained
        # The resolvers hand back the same protobuf ``Response`` messages the REST handlers
        # build, so the REST redaction cores apply unchanged. ``/graphql`` is excluded from
        # ``AFTER_REQUEST_HANDLERS``, so this is the only place they run for a GraphQL request.
        if field_name == "mlflowGetRun":
            _withhold_denied_run_model_links([result.run], username)
        elif field_name == "mlflowSearchRuns":
            _withhold_denied_run_model_links(result.runs, username)
        return result

    def _model_version_read_predicate(self, username: str) -> Callable[[Any], bool]:
        # mlflowSearchRuns resolves ``modelVersions`` once per run, and building the predicate
        # costs a user lookup plus a grants query, so memoize it for the current request.
        # Prompt-aware like the REST ``filter_search_model_versions`` so a prompt version is
        # judged by prompt grants rather than registered-model grants.
        predicates = g.setdefault("_graphql_model_version_read_predicates", {})
        if username not in predicates:
            predicates[username] = _rm_or_prompt_version_read_predicate(username)
        return predicates[username]

    def _filter_model_versions_result(self, result, username: str):
        """Filter model versions the user doesn't have read access to."""
        can_read = self._model_version_read_predicate(username)
        if hasattr(result, "model_versions") and result.model_versions is not None:
            filtered = [mv for mv in result.model_versions if can_read(mv)]
            del result.model_versions[:]
            result.model_versions.extend(filtered)
            # A retained version can still carry a denied run's or model's content, exactly as
            # in REST's ``filter_search_model_versions``.
            _withhold_denied_version_siblings(result.model_versions, username)
        return result


def get_graphql_authorization_middleware():
    """
    Get the GraphQL authorization middleware instance if auth is enabled.

    Returns:
        A list containing the middleware instance if auth is enabled,
        empty list otherwise. Suitable for passing to schema.execute(middleware=...).
    """
    if not is_auth_enabled():
        return []
    if not MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH.get():
        return []
    return [GraphQLAuthorizationMiddleware()]


# Routes that need request body to extract endpoint name for validation
_ROUTES_NEEDING_BODY = frozenset((
    "/gateway/mlflow/v1/chat/completions",
    "/gateway/openai/v1/chat/completions",
    "/gateway/openai/v1/embeddings",
    "/gateway/openai/v1/responses",
    "/gateway/anthropic/v1/messages",
    "/gateway/typesafe/v1/systemone",
))


def _basic_auth_credentials(request: StarletteRequest, request_path: str) -> tuple[str, str] | None:
    """The username and password of the request's Basic auth, or None.

    On ``/gateway/`` routes, a coding agent's own provider key occupies the standard Authorization
    header (forwarded upstream), so MLflow credentials ride in a dedicated header. It is preferred
    there, with a fallback to Authorization for backward compatibility. A missing or empty header
    counts as absent, so an empty dedicated header does not shadow a valid Authorization header.
    """
    auth = None
    if request_path.startswith("/gateway/"):
        auth = request.headers.get(MLFLOW_GATEWAY_AUTH_HEADER)
    if not auth:
        auth = request.headers.get("Authorization")
    credentials = Authorization.from_header(auth)
    if credentials and credentials.type == "basic":
        return credentials.username, credentials.password
    return None


def _authenticate_internal_gateway_token(request: StarletteRequest) -> User | None:
    """Trust a server-internal caller on a ``/gateway/`` route by the internal gateway token.

    The server generates a random token at startup and shares it with all worker processes and job
    subprocesses via ``_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN``. A caller that presents it as the
    Basic password (in the dedicated ``X-MLflow-Authorization`` header) on a ``/gateway/`` route is
    trusted as the named user without ``store.authenticate_user()``. This is independent of the
    configured ``authorization_function``, so server-internal callers (job subprocesses such as
    online scoring, and the MLflow Assistant's gateway provider) work on custom-auth deployments
    too. Restricted to ``/gateway/`` so the token is never a master password on other endpoints;
    returns ``None`` otherwise, so the caller falls through to the configured authentication.
    """
    internal_token = _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.get()
    if not internal_token:
        return None
    request_path = _strip_static_prefix(get_routed_asgi_path(request))
    if not request_path.startswith("/gateway/"):
        return None
    if not (credentials := _basic_auth_credentials(request, request_path)):
        return None
    username, password = credentials
    try:
        if secrets.compare_digest(password, internal_token):
            return store.get_user(username)
    except Exception:
        return None
    return None


def _authenticate_internal_delegation_token(request: StarletteRequest) -> User | None:
    """Trust a server-internal caller by a signed, user-scoped Assistant delegation credential.

    The MLflow Assistant injects this credential into a tool subprocess so the tool's MLflow API
    calls run as the session owner (see ``mlflow/server/assistant/delegation.py``). Unlike the
    gateway token it is bound to one username by an HMAC signature and expires, so it is honored on
    any route: a leaked value impersonates only that user, briefly, and the signing key never
    leaves the server. Returns None when absent or invalid, so the caller falls through to the
    configured authentication.
    """
    # Imported lazily so core auth does not depend on the optional Assistant feature modules at
    # import time; both are cached after the first request.
    from mlflow.server.assistant.delegation import verify_delegation_credential
    from mlflow.tracking.request_auth.assistant_delegation_request_auth_provider import (
        ASSISTANT_DELEGATION_HEADER,
    )

    username = verify_delegation_credential(request.headers.get(ASSISTANT_DELEGATION_HEADER))
    if username is None:
        return None
    try:
        return store.get_user(username)
    except Exception:
        return None


def _authenticate_fastapi_request(request: StarletteRequest) -> User | None:
    """
    Authenticate request using Basic Auth.

    External clients send real username/password credentials. Server-spawned job
    subprocesses (e.g., online scoring) send the internal gateway token as the
    password; when it matches, the user is trusted without calling
    ``store.authenticate_user()`` (see ``_authenticate_internal_gateway_token``).

    Args:
        request: The Starlette/FastAPI Request object.

    Returns:
        User object if authentication succeeds, None otherwise.
    """
    if user := _authenticate_internal_gateway_token(request):
        return user
    if user := _authenticate_internal_delegation_token(request):
        return user

    request_path = _strip_static_prefix(get_routed_asgi_path(request))
    if not (credentials := _basic_auth_credentials(request, request_path)):
        return None
    username, password = credentials
    try:
        return _authenticate_cached(username, password)
    except Exception:
        return None


def _authenticate_custom_for_fastapi(
    request: StarletteRequest,
) -> User | StarletteResponse | None:
    """Bridge custom authorization_function into the FastAPI middleware path.

    Custom auth functions (configured via ``authorization_function`` in auth config)
    are written against Flask's request context (``flask.request``). This function
    creates a synthetic Flask request context from the Starlette request, invokes the
    custom function within it, and translates the result back.

    Returns:
        - A ``User`` if authentication succeeds.
        - A Starlette ``Response`` if the custom auth function returned a Flask Response
          (converted to preserve status code, headers, and body).
        - ``None`` if authentication fails (no username / unknown user).

    Raises:
        MlflowException: If the custom auth function returns an unsupported type,
            matching Flask ``_before_request`` failure semantics.
    """
    headers = dict(request.headers)
    # Flask resolves the workspace before calling the auth function, but this bridge runs
    # before the FastAPI middleware does, so bind it here for plugins that read it.
    workspace = resolve_workspace_for_request_if_enabled(
        get_routed_asgi_path(request), request.headers.get(WORKSPACE_HEADER_NAME)
    )
    with (
        workspace_context.ServerWorkspaceContext(workspace.name if workspace else None),
        app.test_request_context(
            path=request.url.path,
            method=request.method,
            headers=headers,
            query_string=request.url.query or "",
            environ_overrides={
                "wsgi.url_scheme": request.url.scheme,
                **({"REMOTE_ADDR": request.client.host} if request.client else {}),
            },
        ),
    ):
        authorization = authenticate_request()
        if isinstance(authorization, Response):
            return _flask_response_to_starlette(authorization)
        if not isinstance(authorization, Authorization):
            # Match Flask `_before_request`: unsupported plugin return types are an
            # internal misconfiguration, not an authentication failure (401).
            raise MlflowException(
                f"Unsupported result type from {auth_config.authorization_function}: "
                f"'{type(authorization).__name__}'",
                INTERNAL_ERROR,
            )
        username = authorization.username
        if not username:
            return None
        try:
            return store.get_user(username)
        except Exception:
            return None


def _flask_response_to_starlette(flask_resp: Response) -> StarletteResponse:
    """Convert a Flask/Werkzeug Response to a Starlette Response.

    Preserves status code, headers (including multi-value headers like Set-Cookie),
    and body so custom auth functions can return meaningful error responses
    (e.g., 403 with a custom message, or a redirect) that get forwarded to the
    client unchanged.
    """
    _hop_by_hop_headers = {"content-length", "transfer-encoding"}
    response = StarletteResponse(
        content=flask_resp.get_data(),
        status_code=flask_resp.status_code,
    )
    for key, value in flask_resp.headers:
        if key.lower() in _hop_by_hop_headers:
            continue
        response.headers.append(key, value)
    return response


def _extract_gateway_endpoint_name(path: str, body: dict[str, Any] | None) -> str | None:
    """Extract endpoint name from gateway routes."""
    # Pattern 1: /gateway/{endpoint_name}/mlflow/invocations
    if match := re.match(r"^/gateway/([^/]+)/mlflow/invocations$", path):
        return match.group(1)

    # Pattern 2-6: Passthrough routes (endpoint in request body as "model")
    if path in _ROUTES_NEEDING_BODY:
        if body:
            return body.get("model")
        return None

    # Pattern 7-8: Gemini routes (endpoint in URL path)
    if match := re.match(r"^/gateway/gemini/v1beta/models/([^/:]+):generateContent$", path):
        return match.group(1)
    if match := re.match(r"^/gateway/gemini/v1beta/models/([^/:]+):streamGenerateContent$", path):
        return match.group(1)

    # Pattern 9: Raw proxy route (/gateway/proxy/{endpoint_name}/{path:path})
    if match := re.match(r"^/gateway/proxy/([^/]+)/", path):
        return match.group(1)

    return None


def _validate_gateway_use_permission(endpoint_name: str, username: str) -> bool:
    """Check if the user has USE permission on the gateway endpoint."""
    # TODO: we need to query endpoint ID by name from the database.
    # Revisit the mutability of the endpoint name if it causes latency issues.
    try:
        tracking_store = _get_tracking_store()
        endpoint = tracking_store.get_gateway_endpoint(name=endpoint_name)
        endpoint_id = endpoint.endpoint_id

        permission = _get_role_permission_or_default(
            _role_permission_for(
                username=username,
                resource_type="gateway_endpoint",
                resource_key=endpoint_id,
                workspace_lookup_id=endpoint_id,
                workspace_fetcher=lambda eid: _get_tracking_store().get_gateway_endpoint(
                    endpoint_id=eid
                ),
                workspace_label="gateway endpoint",
            ),
        )
        return permission.can_use
    except MlflowException:
        return False


def _get_gateway_validator(path: str) -> Callable[[str, StarletteRequest], Awaitable[bool]] | None:
    """
    Get a validator function for gateway routes.

    Args:
        path: The request path.

    Returns:
        An async validator function that takes (username, request) and returns
        True if authorized, or None if no validation is needed for this route.
    """

    if path == "/gateway/mlflow/v1/models":
        return _get_require_authentication_validator()

    async def validator(username: str, request: StarletteRequest) -> bool:
        body = None
        if path in _ROUTES_NEEDING_BODY:
            try:
                body = await request.json()
                # Cache parsed body in request.state so route handlers can reuse it
                # (request body can only be read once in Starlette/FastAPI)
                request.state.cached_body = body
            except Exception as e:
                raise MlflowException(f"Invalid JSON payload: {e}", error_code=BAD_REQUEST)

        endpoint_name = _extract_gateway_endpoint_name(path, body)
        if endpoint_name is None:
            raise MlflowException("No endpoint name found", error_code=BAD_REQUEST)

        return _validate_gateway_use_permission(endpoint_name, username)

    return validator


def _mcp_server_suffix(path: str) -> str:
    for prefix in get_mcp_server_api_route_prefixes():
        if path.startswith(prefix):
            return path[len(prefix) :].strip("/")
    raise MlflowException(f"Not an MCP server path: {path}", error_code=BAD_REQUEST)


def _skill_exists_for_auth(organization: str, name: str) -> bool:
    try:
        _get_tracking_store().get_skill(name=name, organization=organization)
        return True
    except MlflowException as e:
        if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
            return False
        raise


_SKILL_ROUTE_OPERATIONS = {
    _skill_registry_api.search_skills: "search",
    _skill_registry_api.create_skill: "create",
    _skill_registry_api.bulk_register_skills: "register",
    _skill_registry_api.create_skill_version: "register",
    _skill_registry_api.create_organization_skill_version: "register",
    _skill_registry_api.get_skill: "read",
    _skill_registry_api.get_organization_skill: "read",
    _skill_registry_api.search_skill_versions: "read",
    _skill_registry_api.search_organization_skill_versions: "read",
    _skill_registry_api.get_skill_version: "read",
    _skill_registry_api.get_organization_skill_version: "read",
    _skill_registry_api.get_skill_version_by_alias: "read",
    _skill_registry_api.get_organization_skill_version_by_alias: "read",
    _skill_registry_api.update_skill: "update",
    _skill_registry_api.update_organization_skill: "update",
    _skill_registry_api.update_skill_version: "update",
    _skill_registry_api.update_organization_skill_version: "update",
    _skill_registry_api.set_skill_tag: "update",
    _skill_registry_api.set_organization_skill_tag: "update",
    _skill_registry_api.delete_skill_tag: "update",
    _skill_registry_api.delete_organization_skill_tag: "update",
    _skill_registry_api.set_skill_version_tag: "update",
    _skill_registry_api.set_organization_skill_version_tag: "update",
    _skill_registry_api.set_skill_alias: "update",
    _skill_registry_api.set_organization_skill_alias: "update",
    _skill_registry_api.delete_skill: "manage",
    _skill_registry_api.delete_organization_skill: "manage",
    _skill_registry_api.delete_skill_version: "manage",
    _skill_registry_api.delete_organization_skill_version: "manage",
    _skill_registry_api.delete_skill_version_tag: "manage",
    _skill_registry_api.delete_organization_skill_version_tag: "manage",
    _skill_registry_api.delete_skill_alias: "manage",
    _skill_registry_api.delete_organization_skill_alias: "manage",
}


def _match_skill_route(path: str, request: StarletteRequest):
    prefix = next(
        prefix
        for prefix in _skill_registry_api.get_skill_registry_api_route_prefixes()
        if path == prefix or path.startswith(f"{prefix}/")
    )
    relative_scope = {
        "type": "http",
        "path": path[len(prefix) :],
        "method": request.method,
        "root_path": "",
    }
    for route in _skill_registry_api.skill_registry_router.routes:
        match, route_scope = route.matches(relative_scope)
        if match == Match.FULL:
            return route, route_scope.get("path_params", {})
    return None, {}


def _skill_identity_for_auth(name, organization="") -> tuple[str, str]:
    if not isinstance(name, str):
        raise MlflowException.invalid_parameter_value("Skill name must be a string.")
    _validate_skill_name(name)
    _validate_organization_name(organization)
    return organization, name


async def _skill_auth_body(request: StarletteRequest) -> dict[str, Any] | None:
    try:
        body = await request.json()
    except ValueError:
        return None
    # FastAPI rejects invalid JSON and non-object bodies before invoking these handlers.
    return body if isinstance(body, dict) else None


async def _skill_registration_targets(
    request: StarletteRequest, endpoint, path_params: dict[str, str]
) -> list[tuple[str, str]] | None:
    if endpoint in (
        _skill_registry_api.create_skill_version,
        _skill_registry_api.create_organization_skill_version,
    ):
        return [_skill_identity_for_auth(path_params["name"], path_params.get("organization", ""))]

    body = await _skill_auth_body(request)
    if body is None:
        return None
    skills = body.get("skills")
    if not isinstance(skills, list) or not skills:
        raise MlflowException.invalid_parameter_value("'skills' must be a nonempty list.")
    if len(skills) > _MAX_BULK_REGISTER_SKILLS:
        # Let the request model reject the batch before doing any per-Skill auth work.
        return None
    organization = body.get("organization", "")
    targets = []
    for skill in skills:
        if not isinstance(skill, dict):
            raise MlflowException.invalid_parameter_value("Each Skill must be a JSON object.")
        targets.append(_skill_identity_for_auth(skill.get("name"), organization))
    return targets


def _get_skill_registry_validator(
    path: str,
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    async def validator(username: str, request: StarletteRequest) -> bool:
        route, path_params = _match_skill_route(path, request)
        if route is None:
            return False
        operation = _SKILL_ROUTE_OPERATIONS.get(route.endpoint)
        if operation == "search":
            request.state.skill_identity_scope = skill_search_permission_scope(username, request)
            return True
        if operation == "create":
            body = await _skill_auth_body(request)
            if body is None:
                return True  # Defer invalid bodies to FastAPI validation; no handler can run.
            organization, name = _skill_identity_for_auth(
                body.get("name"), body.get("organization", "")
            )
            return validate_can_create_skill(username, organization, name)
        if operation == "register":
            targets = await _skill_registration_targets(request, route.endpoint, path_params)
            if targets is None:
                return True  # Invalid bodies and oversized batches cannot reach the handler.
            expected = {}
            for organization, name in targets:
                parent_exists = _skill_exists_for_auth(organization, name)
                if not validate_can_register_skill(
                    username, organization, name, parent_exists=parent_exists
                ):
                    return False
                expected[name] = parent_exists
            request.state.skill_expected_parent_exists = (
                expected
                if route.endpoint == _skill_registry_api.bulk_register_skills
                else next(iter(expected.values()))
            )
            return True
        if operation not in ("read", "update", "manage"):
            return False
        permission = _get_skill_permission(
            path_params.get("organization", ""), path_params["name"], username
        )
        if (
            operation == "update"
            and route.endpoint
            in (
                _skill_registry_api.update_skill_version,
                _skill_registry_api.update_organization_skill_version,
            )
            and request.method == "PATCH"
        ):
            try:
                body = await request.json()
            except ValueError:
                body = None
            if isinstance(body, dict) and body.get("status") == "deleted":
                operation = "manage"
        return getattr(permission, f"can_{operation}")

    return validator


def validate_can_register_skill(
    username: str, organization: str, name: str, *, parent_exists: bool
) -> bool:
    """Check the parent before registration can write artifacts or rows."""
    if parent_exists:
        return _get_skill_permission(organization, name, username).can_update
    return validate_can_create_skill(username, organization, name)


def skill_search_permission_scope(
    username: str,
    request: StarletteRequest | None = None,
) -> tuple[list[tuple[str, str]] | None, list[tuple[str, str]]]:
    """Build pre-pagination allow and deny identity filters for Skill search."""
    user = store.get_user(username)
    if user.is_admin:
        return None, []
    workspace_name = _request_auth_workspace()
    if workspace_name is None:
        return [], []

    grants = store.list_grants(user.id, workspace_name, {RESOURCE_TYPE_SKILL})
    if any(is_workspace_admin_grant(grant) for grant in grants):
        if request is not None:
            request.state.skill_permission_resolver = lambda resource_id: MANAGE
        return None, []

    absent = _absent_permission(workspace_name)
    default_permission = auth_config.default_permission

    def permission_for(resource_id: str) -> Permission:
        permission = fold_grants_for_key(grants, GrantLoadKey(RESOURCE_TYPE_SKILL, resource_id))
        if permission is None:
            permission = absent
        elif not permission.denied:
            permission = floor_positive_permission(permission, default_permission)
        return permission

    if request is not None:
        # Use the same grant snapshot for search visibility and response actions.
        request.state.skill_permission_resolver = permission_for

    baseline_read = permission_for("*").can_read
    identities = {
        _parse_skill_registry_resource_key(grant.resource_pattern)
        for grant in grants
        if grant.resource_type == RESOURCE_TYPE_SKILL and grant.resource_pattern != "*"
    }
    exceptions = sorted(
        identity
        for identity in identities
        if permission_for(_format_skill_registry_resource_key(*identity)).can_read != baseline_read
    )
    return (None, exceptions) if baseline_read else (exceptions, [])


def _is_mcp_server_version_create_path(parts: list[str]) -> bool:
    return len(parts) == 3 and parts[2] == "versions"


def _mcp_path_targets_an_access_endpoint(parts: list[str]) -> bool:
    return len(parts) > 2 and parts[2] == "endpoints"


def _mcp_endpoint_filter_selects_version_status(filter_string: str) -> bool:
    if not filter_string:
        return False

    try:
        parsed = SearchMCPAccessEndpointUtils.parse_search_filter(filter_string)
    except Exception:
        return True
    return any(c.get("type") == "attribute" and c.get("key") == "status" for c in parsed)


def _mcp_server_filter_selects_version_status(filter_string: str) -> bool:
    try:
        parsed = SearchMCPServerUtils.parse_search_filter(filter_string) if filter_string else []
    except MlflowException:
        # Unparsable: the scope step and the store parse it with the same parser and return 400
        # before any row is read, so there is no status oracle to close here.
        return False
    return any(c.get("type") == "attribute" and c.get("key") == "status" for c in parsed)


async def _mcp_request_selects_a_version(request: StarletteRequest) -> bool:
    params = request.query_params
    if params.get("server_version") or params.get("server_alias"):
        return True
    # The store resolves this `status` against `SqlMCPServerVersion`, not the endpoint.
    if _mcp_endpoint_filter_selects_version_status(params.get("filter_string") or ""):
        return True
    if request.method not in ("POST", "PATCH"):
        return False
    try:
        body = await request.json()
    except Exception:
        # A malformed or absent body selects nothing; the handler will reject it on its own terms.
        return False
    # Starlette caches the read, so the route handler still parses its own body.
    request.state.cached_body = body
    return isinstance(body, dict) and bool(body.get("server_version") or body.get("server_alias"))


async def _mcp_create_body_name(request: StarletteRequest) -> str:
    # `"*"` when the body carries no usable name: the veto then covers wildcard grants only, which
    # is all a create with no name to deny can be held to. The handler rejects the body itself.
    try:
        body = await request.json()
    except Exception:
        return "*"
    # Starlette caches the read, so the route handler still parses its own body.
    request.state.cached_body = body
    name = body.get("name") if isinstance(body, dict) else None
    return name if isinstance(name, str) and name else "*"


def _mcp_path_targets_a_version(parts: list[str]) -> bool:
    # parts[0:2] is the server name; parts[2:] is the nested path. `aliases/<alias>` resolves to a
    # version and returns it, so it discloses version content just as `versions/...` does.
    return len(parts) > 2 and parts[2] in ("versions", "aliases")


def _mcp_path_targets_a_version_as_subject(parts: list[str]) -> bool:
    # Only `versions/...` makes the version the SUBJECT, so only there does the method name the
    # action taken ON it. An `aliases/<alias>` write mutates the server's alias map and merely
    # DISCLOSES a version, so its action is pinned to "read" and the server keeps the write gate.
    return len(parts) > 2 and parts[2] == "versions"


def _mcp_path_targets_a_server_tag(parts: list[str]) -> bool:
    # `tags/<key>` on the server itself; version tags live under `versions/<v>/tags/<key>`.
    return len(parts) > 3 and parts[2] == "tags"


def _get_mcp_server_validator(
    path: str,
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    suffix = _mcp_server_suffix(path)
    parts = suffix.split("/") if suffix else []

    if len(parts) < 2:

        async def root_validator(username: str, request: StarletteRequest) -> bool:
            if request.method == "POST":
                # The nested auto-create path already vetoes on the exact server name; the root
                # create carries it in the body, so name it here too rather than only the wildcard.
                return validate_can_create_mcp_server(
                    username, await _mcp_create_body_name(request)
                )
            # The cross-server endpoint search accepts the same version selectors as the per-server
            # one, so it vetoes on the same tier; it just has no server to anchor on.
            if parts[:1] == ["endpoints"] and await _mcp_request_selects_a_version(request):
                return _mcp_version_tier_not_denied_in_workspace(username)
            # The server search resolves `status` against the latest version, so filtering on it
            # discloses version status that the response redaction withholds.
            if not parts and _mcp_server_filter_selects_version_status(
                request.query_params.get("filter_string") or ""
            ):
                return _mcp_version_tier_not_denied_in_workspace(username)
            return True

        return root_validator

    # Server name is namespace/slug (first two path segments).
    requested_name = f"{parts[0]}/{parts[1]}"

    async def validator(username: str, request: StarletteRequest) -> bool:
        # Under a case-insensitive collation, a case variant of the name fetches the stored
        # server, while grants are keyed on the stored spelling. Judge the request against that.
        server = _fetch_or_none(_get_tracking_store().get_mcp_server, requested_name)
        name = server.name if server is not None else requested_name
        if request.method == "POST" and _is_mcp_server_version_create_path(parts):
            request.state.mcp_server_can_update_existing_recheck = lambda: (
                _get_mcp_server_permission(name, username).can_update
            )
            parent_missing = server is None
            request.state.mcp_server_parent_auto_created = parent_missing
            if parent_missing:
                return validate_can_create_mcp_server(username) and _mcp_auto_create_not_denied(
                    username, name
                )
            return _authorize_create_mcp_server_version(username, name)
        if request.method not in ("GET", "POST", "PATCH", "DELETE"):
            return False
        if _mcp_path_targets_a_version_as_subject(parts):
            # The version is the SUBJECT of these routes, so the server contributes only the READ
            # baseline and the version tier carries the action. Gating the server at the action
            # level here as well would let a version grant narrow but never widen, which is not
            # the tier override the rest of the model implements.
            if request.method == "PATCH":
                # `deleted` is a terminal status, so setting it is a delete, not an update. The
                # handler makes this check on the body it parsed: parsing it here as well could
                # disagree with the handler (e.g. on deep nesting) and let the delete through.
                request.state.mcp_server_version_can_delete_recheck = lambda: (
                    _mcp_server_version_action_allowed(username, name, "delete")
                )
            return _mcp_server_version_action_allowed(
                username, name, _mcp_version_action(parts, request.method)
            )
        is_server_tag_delete = request.method == "DELETE" and _mcp_path_targets_a_server_tag(parts)
        if server is None:
            perm = _get_mcp_server_permission(name, username)
        else:
            perm = _get_role_permission_or_default(
                _role_permission_for_known_workspace(
                    username, "mcp_server", server.name, server.workspace
                )
            )
        match request.method:
            case "GET":
                allowed = perm.can_read
            case "POST" | "PATCH":
                allowed = perm.can_update
            case "DELETE":
                allowed = perm.can_update if is_server_tag_delete else perm.can_delete
            case _:
                return False
        if not allowed:
            return False
        if _mcp_path_targets_a_version(parts):
            # Reached only for `aliases/...`, where the server is the subject and has just been
            # gated at the action level. The tier still applies because the route discloses the
            # version the alias resolves to, but at the "read" that disclosure amounts to.
            return _mcp_server_version_action_allowed(
                username, name, _mcp_version_action(parts, request.method)
            )
        if _mcp_path_targets_an_access_endpoint(parts) and await _mcp_request_selects_a_version(
            request
        ):
            return _mcp_server_version_not_denied(username, name)
        if request.method == "DELETE":
            if is_server_tag_delete:
                # Server tags don't touch versions, so as with `POST /tags`, skip the version tier.
                return True
            if len(parts) == 2:
                _require_stored_name_spelling(requested_name, name)
            return _mcp_server_version_action_allowed(username, name, "delete")
        return True

    return validator


def _mcp_server_after_create(username: str, request: StarletteRequest) -> None:
    is_admin = store.get_user(username).is_admin
    suffix = _mcp_server_suffix(get_routed_asgi_path(request))
    parts = suffix.split("/") if suffix else []

    if _is_mcp_server_version_create_path(parts):
        if not (
            getattr(request.state, "mcp_server_parent_auto_created", False)
            or getattr(request.state, "mcp_server_parent_missing", False)
        ):
            return
        name = f"{parts[0]}/{parts[1]}"
        try:
            server = _get_tracking_store().get_mcp_server(name)
        except MlflowException:
            return
        if server.created_by != username:
            return
        # Grants are keyed by name, so ones left on it, e.g. by a server moved to another
        # workspace, would otherwise apply to the server this request created.
        store.delete_grants_for_resource("mcp_server", name, workspace_scoped=True)
        if is_admin:
            return
        try:
            store.grant_user_resource_permission(username, "mcp_server", name, MANAGE.name)
        except MlflowException as e:
            if e.error_code != ErrorCode.Name(RESOURCE_ALREADY_EXISTS):
                raise
        return

    # Only auto-grant MANAGE for create-server (``POST /mcp-servers`` with an
    # empty suffix). Nested POSTs (``/tags``, ``/aliases``, ``/endpoints``, …)
    # also reach this after-handler; granting from an arbitrary body ``name``
    # would let an UPDATE-capable user escalate to MANAGE on another server.
    if suffix:
        return

    body = getattr(request.state, "raw_body", None)
    if not body:
        return
    try:
        name = json.loads(body).get("name")
    except (json.JSONDecodeError, AttributeError):
        return
    if name:
        store.delete_grants_for_resource("mcp_server", name, workspace_scoped=True)
        if not is_admin:
            store.grant_user_permission(username, "mcp_server", name, MANAGE.name)


def _note_mcp_server_parent_missing(path: str, request: StarletteRequest) -> None:
    # Admins skip the validator that records this for ``_mcp_server_after_create``. Use a
    # separate marker: ``mcp_server_parent_auto_created`` makes the handler commit the parent
    # before validating the version, which admins must not do.
    parts = _mcp_server_suffix(path).split("/")
    if _is_mcp_server_version_create_path(parts):
        name = f"{parts[0]}/{parts[1]}"
        server = _fetch_or_none(_get_tracking_store().get_mcp_server, name)
        request.state.mcp_server_parent_missing = server is None


def _require_mcp_server_delete_spelling(path: str) -> None:
    # Admins skip validators, but ``_mcp_server_after_delete`` still sweeps grants by the
    # requested name, so hold an admin delete to the stored spelling as the validator does.
    parts = _mcp_server_suffix(path).split("/")
    if len(parts) != 2:
        return
    requested_name = f"{parts[0]}/{parts[1]}"
    if server := _fetch_or_none(_get_tracking_store().get_mcp_server, requested_name):
        _require_stored_name_spelling(requested_name, server.name)


def _mcp_server_after_delete(username: str, request: StarletteRequest) -> None:
    suffix = _mcp_server_suffix(get_routed_asgi_path(request))
    parts = suffix.split("/") if suffix else []
    if len(parts) == 2:
        store.delete_grants_for_resource(
            "mcp_server", f"{parts[0]}/{parts[1]}", workspace_scoped=True
        )


def _skill_after_create(username: str, request: StarletteRequest) -> None:
    candidates = getattr(request.state, "skill_created_parents", ()) or getattr(
        request.state, "skill_missing_parents", ()
    )
    if not candidates:
        return
    is_admin = store.get_user(username).is_admin
    names_by_organization: dict[str, set[str]] = {}
    for organization, name in candidates:
        names_by_organization.setdefault(organization, set()).add(name)
    for organization, names in names_by_organization.items():
        # A competing creator must never receive this requester's MANAGE grant.
        parents = _get_tracking_store().search_skills(
            max_results=len(names),
            include_skill_identities=[(organization, name) for name in sorted(names)],
        )
        owned_names = [parent.name for parent in parents if parent.created_by == username]
        # Grants are keyed by name, so ones left on it, e.g. by a Skill moved to another
        # workspace, would otherwise apply to the Skill this request created.
        store.delete_grants_for_resources(
            RESOURCE_TYPE_SKILL,
            [_format_skill_registry_resource_key(organization, name) for name in owned_names],
            workspace_scoped=True,
        )
        if not is_admin:
            grant_manage_for_created_skills(username, organization, owned_names)


async def _note_skill_parents_missing(path: str, request: StarletteRequest) -> None:
    # Admins skip the validator that records which parents a registration creates, so record
    # them here for ``_skill_after_create`` without passing them on to the store as a guard.
    route, path_params = _match_skill_route(path, request)
    if route is None or _SKILL_ROUTE_OPERATIONS.get(route.endpoint) != "register":
        return
    targets = await _skill_registration_targets(request, route.endpoint, path_params)
    if not targets:
        return
    targets = sorted(set(targets))
    parents = _get_tracking_store().search_skills(
        max_results=len(targets), include_skill_identities=targets
    )
    existing = {(parent.organization, parent.name) for parent in parents}
    request.state.skill_missing_parents = [
        identity for identity in targets if identity not in existing
    ]


def _skill_after_delete(username: str, request: StarletteRequest) -> None:
    # Cleanup follows the committed tracking deletion. Failure is logged by the middleware;
    # stale grants may remain and apply if this identity is recreated. This accepted gap
    # avoids coupling the tracking-store interface to auth database transactions.
    route, path_params = _match_skill_route(get_routed_asgi_path(request), request)
    if route is not None and route.endpoint in (
        _skill_registry_api.delete_skill,
        _skill_registry_api.delete_organization_skill,
    ):
        delete_skill_permissions(path_params.get("organization", ""), path_params["name"])


_MCP_VERSION_PASSENGER_FIELDS = ("resolved_version", "tools", "server_version", "server_alias")


def _clear_mcp_version_passengers(endpoint: "dict[str, Any]") -> None:
    for field in _MCP_VERSION_PASSENGER_FIELDS:
        # Only clear what the payload already carries: the nested summary has no `tools`, and
        # adding the key would change the response shape rather than redact it.
        if field in endpoint:
            endpoint[field] = None


def _withhold_denied_mcp_version_passengers(
    endpoints: "list[dict[str, Any]]", username: str
) -> None:
    denied: dict[str, bool] = {}
    for endpoint in endpoints:
        server_name = endpoint.get("server_name")
        if server_name not in denied:
            denied[server_name] = not _mcp_server_version_not_denied(username, server_name)
        if denied[server_name]:
            _clear_mcp_version_passengers(endpoint)


def _withhold_mcp_server_version_fields(
    server: "dict[str, Any]", description_sources: "dict[str, str | None]"
) -> None:
    # The server resolves `description`, `icons`, `status` and `latest_version` from its latest
    # version and embeds the alias map, so all of them are version data for a denied caller.
    # Keep the description only when the handler reports it as the server's own: comparing it with
    # the version's would answer a caller's guesses about the withheld value.
    if description_sources.get(server.get("name")) != "server":
        server["description"] = None
    if icons := server.get("icons"):
        server["icons"] = [icon for icon in icons if icon.get("source") != "version"] or None
    server["latest_version"] = None
    server["status"] = None
    server["aliases"] = []
    for endpoint in server.get("access_endpoints", []):
        _clear_mcp_version_passengers(endpoint)


def _mcp_server_carries_version_fields(
    server: "dict[str, Any]", description_sources: "dict[str, str | None]"
) -> bool:
    if server.get("description") and description_sources.get(server.get("name")) != "server":
        return True
    if any(icon.get("source") == "version" for icon in server.get("icons") or []):
        return True
    if server.get("latest_version") or server.get("status") or server.get("aliases"):
        return True
    return any(
        endpoint.get(field) is not None
        for endpoint in server.get("access_endpoints") or []
        for field in _MCP_VERSION_PASSENGER_FIELDS
    )


def _withhold_denied_mcp_version_fields_on_servers(
    servers: "list[dict[str, Any]]", username: str, request: StarletteRequest
) -> None:
    description_sources = getattr(request.state, MCP_SERVER_DESCRIPTION_SOURCES, None) or {}
    # Only resolve the tier when a response carries something to withhold. Every server here
    # already passed its own gate and the version tier is wildcard grain only, so one workspace
    # veto decides all of them and their nested endpoints.
    if not any(
        _mcp_server_carries_version_fields(server, description_sources) for server in servers
    ) or _mcp_version_tier_not_denied_in_workspace(username):
        return
    for server in servers:
        _withhold_mcp_server_version_fields(server, description_sources)


def _enrich_search_mcp_servers(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    servers = data.get("mcp_servers", [])
    for server in servers:
        server["allowed_actions"] = _permission_to_allowed_actions(
            _get_mcp_server_permission(server["name"], username)
        )
    _withhold_denied_mcp_version_fields_on_servers(servers, username, request)
    return json.dumps(data).encode()


def _redact_search_mcp_endpoints(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    _withhold_denied_mcp_version_passengers(data.get("mcp_access_endpoints", []), username)
    return json.dumps(data).encode()


def _get_require_authentication_validator() -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    """
    Get a validator that requires authentication but grants access to any authenticated user.

    Returns:
        An async validator function that always returns True.
    """

    async def validator(username: str, request: StarletteRequest) -> bool:
        return True

    return validator


def _get_assistant_validator(
    unprefixed_path: str, method: str
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    if method != "POST" or unprefixed_path != "/ajax-api/3.0/mlflow/assistant/message":
        return _get_require_authentication_validator()

    async def validator(username: str, request: StarletteRequest) -> bool:
        # The handler attaches the project directory configured for ``experiment_id`` as the
        # session's working directory, which the Assistant's file and shell tools run in, so the
        # caller must be able to read that experiment.
        try:
            body = await request.json()
        except ValueError:
            # FastAPI rejects the malformed body before the handler runs.
            return True
        experiment_id = body.get("experiment_id") if isinstance(body, dict) else None
        if not experiment_id:
            return True
        permission = await asyncio.to_thread(
            _get_experiment_permission, str(experiment_id), username
        )
        return permission.can_read

    return validator


def _job_route_tail(unprefixed_path: str) -> str:
    return unprefixed_path.split("/ajax-api/3.0/jobs", 1)[-1].strip("/")


def _job_id_from_path(unprefixed_path: str) -> str | None:
    # get (/jobs/<id>) and cancel (/jobs/cancel/<id>) carry a job id; submit and search do not.
    tail = _job_route_tail(unprefixed_path)
    if not tail or tail == "search":
        return None
    if tail.startswith("cancel/"):
        return tail[len("cancel/") :] or None
    return tail


def _get_job_route_validator(
    path: str,
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    # get/cancel by id are ownership-gated (admins bypass upstream). /jobs/search needs only auth
    # here and is narrowed to the caller's own jobs by ``_filter_search_jobs``. Submit is
    # admin-only: job params name experiments and traces that only the dedicated invoke routes
    # authorize, and those routes submit jobs in-process rather than through this endpoint.
    job_id = _job_id_from_path(path)
    is_search = _job_route_tail(path) == "search"

    async def validator(username: str, request: StarletteRequest) -> bool:
        if job_id is None:
            return is_search
        from mlflow.server.jobs import get_job  # clint: disable=redundant-lazy-import

        try:
            creator = get_job(job_id).creator
        except MlflowException as e:
            if e.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST):
                return False
            raise
        return creator is not None and creator == username

    return validator


def _get_otel_validator(
    path: str,
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    """
    Get a validator for OpenTelemetry trace ingestion routes.
    """

    async def validator(username: str, request: StarletteRequest) -> bool:
        experiment_id = request.headers.get("x-mlflow-experiment-id")
        if not experiment_id:
            raise MlflowException(
                "Missing required header: X-Mlflow-Experiment-Id", error_code=BAD_REQUEST
            )
        # The handler persists the submitted spans, so this is a trace create and carries the
        # same veto as StartTrace / StartTraceV3.
        if not _authorize_create_in_experiment_as(username, experiment_id, RESOURCE_TYPE_TRACE):
            return False
        # The handler also links the ingested traces to this run, which LinkTracesToRun gates on
        # UPDATE on the run.
        run_id = request.headers.get("x-mlflow-run-id")
        return not run_id or _authorize_run_id_as(username, run_id, "update")

    return validator


def _artifact_proxy_path_suffix(path: str) -> str | None:
    prefixes = (
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/artifacts/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/artifacts/",
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/mpu/create/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/mpu/create/",
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/mpu/complete/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/mpu/complete/",
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/mpu/abort/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/mpu/abort/",
        f"{_REST_API_PATH_PREFIX}/mlflow-artifacts/presigned/",
        f"{_AJAX_API_PATH_PREFIX}/mlflow-artifacts/presigned/",
    )
    for prefix in prefixes:
        if path.startswith(prefix):
            return path[len(prefix) :]
    return None


def _effective_artifact_proxy_path(path: str, query_path: str | None = None) -> str | None:
    # Concrete artifact operations use the URL path. Only the list endpoint reads ?path=.
    if (artifact_path := _artifact_proxy_path_suffix(path)) is not None:
        return artifact_path
    for api_prefix in (_REST_API_PATH_PREFIX, _AJAX_API_PATH_PREFIX):
        if path.rstrip("/") == f"{api_prefix}/mlflow-artifacts/artifacts":
            return query_path
    return None


def _get_proxy_artifact_permission(
    path: str, username: str, query_path: str | None = None
) -> Permission:
    return _permission_for_artifact_target(
        _parse_artifact_auth_target(_effective_artifact_proxy_path(path, query_path)), username
    )


def _authorize_fastapi_artifact_proxy(
    path: str, username: str, query_path: "str | None", action: str
) -> bool:
    return _authorize_artifact_proxy_resolved(
        _artifact_proxy_child(_effective_artifact_proxy_path(path, query_path), action),
        username,
        action,
        lambda: _get_proxy_artifact_permission(path, username, query_path),
    )


def _get_fastapi_proxy_artifact_validator(
    path: str, method: str
) -> Callable[[str, StarletteRequest], Awaitable[bool]]:
    async def validator(username: str, request: StarletteRequest) -> bool:
        action = {"GET": "read", "PUT": "update", "DELETE": "manage", "POST": "update"}.get(method)
        if action is None:
            return False
        query_path = request.query_params.get("path")
        # Same gate as the Flask validators, so neither dispatch path is the softer one.
        return await asyncio.to_thread(
            _authorize_fastapi_artifact_proxy, path, username, query_path, action
        )

    return validator


def _find_fastapi_validator(
    path: str, method: str
) -> Callable[[str, StarletteRequest], Awaitable[bool]] | None:
    """
    Find the validator for a FastAPI route that bypasses Flask.

    This mirrors the _find_validator pattern used in Flask's _before_request,
    returning a validator function for routes that need permission checks.

    Args:
        path: The request path.

    Returns:
        An async validator function that takes (username, request) and returns
        True if authorized, or None if the route is handled by Flask (WSGI).
    """
    static_prefix = os.environ.get(STATIC_PREFIX_ENV_VAR, "").rstrip("/")
    unprefixed = (
        path[len(static_prefix) :] if static_prefix and path.startswith(static_prefix) else path
    )

    if unprefixed.startswith("/gateway/"):
        return _get_gateway_validator(unprefixed)

    if unprefixed.startswith("/v1/traces"):
        return _get_otel_validator(unprefixed)

    if unprefixed.startswith("/ajax-api/3.0/jobs"):
        return _get_job_route_validator(unprefixed)

    if unprefixed.startswith("/ajax-api/3.0/mlflow/assistant"):
        return _get_assistant_validator(unprefixed, method)

    if unprefixed == "/mcp" and method != "OPTIONS" and MLFLOW_SERVER_ENABLE_MCP.get():
        # Each tool's tracking operations then run their normal Flask auth hooks.
        return _get_require_authentication_validator()

    # `artifact_router` serves both the prefixed and the unprefixed paths under
    # `--static-prefix`. Match the raw path first so an unprefixed request still
    # resolves when the prefix overlaps the API path (e.g. `--static-prefix /api`).
    if _is_native_fastapi_proxy_artifact_path(path, method):
        return _get_fastapi_proxy_artifact_validator(path, method)
    if _is_native_fastapi_proxy_artifact_path(unprefixed, method):
        return _get_fastapi_proxy_artifact_validator(unprefixed, method)

    if is_mcp_server_api_path(path):
        return _get_mcp_server_validator(path)

    if is_skill_registry_api_path(path):
        return _get_skill_registry_validator(path)

    return None


FASTAPI_AFTER_REQUEST_HANDLERS: dict[
    tuple[str, str],
    Callable[[str, StarletteRequest], None],
] = {
    (prefix, method): handler
    for prefix in get_mcp_server_api_route_prefixes()
    for method, handler in (
        ("POST", _mcp_server_after_create),
        ("DELETE", _mcp_server_after_delete),
    )
}


def _find_fastapi_after_request_handler(
    path: str, method: str
) -> Callable[[str, StarletteRequest], None] | None:
    if is_skill_registry_api_path(path):
        return {"POST": _skill_after_create, "DELETE": _skill_after_delete}.get(method)
    return next(
        (
            handler
            for (prefix, m), handler in FASTAPI_AFTER_REQUEST_HANDLERS.items()
            if m == method and path.startswith(prefix)
        ),
        None,
    )


def _add_skill_allowed_actions(skill: dict[str, Any], username: str) -> None:
    permission = _get_skill_permission(skill.get("organization", ""), skill["name"], username)
    skill["allowed_actions"] = _permission_to_allowed_actions(permission)


def _filter_get_skill(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    _add_skill_allowed_actions(data, username)
    return json.dumps(data).encode()


def _filter_search_skills(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    for skill in data["skills"]:
        identity = _format_skill_registry_resource_key(skill.get("organization", ""), skill["name"])
        permission = request.state.skill_permission_resolver(identity)
        skill["allowed_actions"] = _permission_to_allowed_actions(permission)
    return json.dumps(data).encode()


def _filter_get_mcp_server(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    if name := data.get("name"):
        perm = _get_mcp_server_permission(name, username)
        data["allowed_actions"] = _permission_to_allowed_actions(perm)
    _withhold_denied_mcp_version_fields_on_servers([data], username, request)
    return json.dumps(data).encode()


def _filter_mcp_access_endpoint(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    _withhold_denied_mcp_version_passengers([data], username)
    return json.dumps(data).encode()


def _filter_search_server_access_endpoints(
    username: str, body: bytes, request: StarletteRequest
) -> bytes:
    # Every row belongs to the one server the path validator already gated on read, so unlike the
    # cross-server search there is no row filtering to do -- only the version passenger to withhold.
    data = json.loads(body)
    _withhold_denied_mcp_version_passengers(data.get("mcp_access_endpoints", []), username)
    return json.dumps(data).encode()


def _filter_search_jobs(username: str, body: bytes, request: StarletteRequest) -> bytes:
    # Jobs have no experiment scope, so ownership is the boundary (as on the per-id routes):
    # non-admins only see jobs they created, and jobs with no recorded creator stay hidden.
    data = json.loads(body)
    data["jobs"] = [job for job in data.get("jobs", []) if job.get("creator") == username]
    return json.dumps(data).encode()


def _filter_list_gateway_models(username: str, body: bytes, request: StarletteRequest) -> bytes:
    data = json.loads(body)
    # Model discovery is expected to be infrequent. Accept per-endpoint queries
    # to keep authorization consistent with gateway invocation.
    data["data"] = [
        model for model in data["data"] if _validate_gateway_use_permission(model["id"], username)
    ]
    return json.dumps(data).encode()


FASTAPI_ENDPOINT_RESPONSE_FILTERS: dict[
    Callable[..., Any],
    Callable[[str, bytes, StarletteRequest], bytes],
] = {
    _skill_registry_api.create_skill: _filter_get_skill,
    _skill_registry_api.get_skill: _filter_get_skill,
    _skill_registry_api.get_organization_skill: _filter_get_skill,
    _skill_registry_api.update_skill: _filter_get_skill,
    _skill_registry_api.update_organization_skill: _filter_get_skill,
    _skill_registry_api.search_skills: _filter_search_skills,
    _search_mcp_servers_endpoint: _enrich_search_mcp_servers,
    _search_all_access_endpoints_endpoint: _redact_search_mcp_endpoints,
    # The creator's grant is installed by the after-handler, after the route builds its response.
    _create_mcp_server_endpoint: _filter_get_mcp_server,
    _get_mcp_server_endpoint: _filter_get_mcp_server,
    _update_mcp_server_endpoint: _filter_get_mcp_server,
    _get_mcp_access_endpoint_endpoint: _filter_mcp_access_endpoint,
    _create_mcp_access_endpoint_endpoint: _filter_mcp_access_endpoint,
    _update_mcp_access_endpoint_endpoint: _filter_mcp_access_endpoint,
    _search_server_access_endpoints_endpoint: _filter_search_server_access_endpoints,
    _search_jobs_endpoint: _filter_search_jobs,
    _list_gateway_models_endpoint: _filter_list_gateway_models,
}


def _find_fastapi_response_filter(
    request: StarletteRequest,
) -> Callable[[str, bytes, StarletteRequest], bytes] | None:
    # Keyed on the resolved endpoint function, so only the registered collection routes
    # (GET or POST) are filtered.
    endpoint = request.scope.get("endpoint")
    if endpoint is None:
        return None
    return FASTAPI_ENDPOINT_RESPONSE_FILTERS.get(endpoint)


def _apply_fastapi_response_filter(
    response_filter: Callable[[str, bytes, StarletteRequest], bytes],
    username: str,
    body: bytes,
    request: StarletteRequest,
    response,
    path: str,
):
    headers = {k: v for k, v in response.headers.items() if k.lower() != "content-length"}
    try:
        filtered_content = response_filter(username, body, request)
    except MlflowException as e:
        _logger.exception("response filter failed for %s %s", request.method, path)
        e = scoped_mcp_search_limit_error(request, e)
        return JSONResponse(
            status_code=e.get_http_status_code(),
            content=json.loads(e.serialize_as_json()),
        )
    except Exception:
        _logger.exception("response filter failed for %s %s", request.method, path)
        error = MlflowException(
            "Failed to filter response for protected collection route",
            error_code=INTERNAL_ERROR,
        )
        return JSONResponse(
            status_code=error.get_http_status_code(),
            content=json.loads(error.serialize_as_json()),
        )

    return FilteredResponse(
        content=filtered_content,
        status_code=response.status_code,
        headers=headers,
        media_type=response.media_type,
    )


def _native_fastapi_routes(app: FastAPI) -> list[BaseRoute]:
    # Routes served directly by FastAPI, excluding the mounted Flask app (authorized via Flask).
    return [route for route in app.routes if not isinstance(route, Mount)]


def _scope_matches_native_route(native_routes: list[BaseRoute], scope) -> bool:
    # True if the request matches a native FastAPI route (vs a path delegated to Flask).
    return any(route.matches(scope)[0] == Match.FULL for route in native_routes)


def authenticate_fastapi_request_user(
    request: StarletteRequest,
) -> User | StarletteResponse | None:
    """Resolve the authenticated user for a native FastAPI request.

    Public entry point that mirrors the authentication step of the FastAPI permission middleware,
    so callers outside this module (e.g. the MLflow Assistant, whose routes are native FastAPI
    routes the middleware's validators do not cover) resolve identity the same way instead of
    reaching into the private auth paths. Uses the configured ``authorization_function`` when it
    has been customized, otherwise native basic auth.

    Returns:
        - A ``User`` when authentication succeeds.
        - A Starlette ``Response`` when a custom auth function returned one (an error response).
        - ``None`` when the request carries no valid credentials.

    Raises:
        MlflowException: If a custom auth function returns an unsupported type.
    """
    if auth_config.authorization_function != DEFAULT_AUTHORIZATION_FUNCTION:
        # A custom authorization_function does not consult the internal gateway token, so check it
        # here first: a server-internal caller (a job subprocess, the Assistant's gateway provider)
        # presenting the token on a /gateway/ route is trusted regardless of the configured auth.
        if user := _authenticate_internal_gateway_token(request):
            return user
        if user := _authenticate_internal_delegation_token(request):
            return user
        return _authenticate_custom_for_fastapi(request)
    return _authenticate_fastapi_request(request)


def add_fastapi_permission_middleware(app: FastAPI) -> None:
    """
    Add permission middleware to FastAPI app for routes not handled by Flask.

    This middleware mirrors the high-level logic of ``_before_request`` for routes that are
    served directly by FastAPI (e.g., ``/gateway/`` and native artifact routes) and thus
    bypass Flask's ``before_request`` hooks. It follows the same authorization flow:

    1. Skip unprotected routes
    2. Find the appropriate validator for the route
    3. Authenticate the request (via custom authorization_function bridge or Basic Auth)
    4. Resolve workspace context before validator execution
    5. Allow admins to skip validators while still running after-request handlers
    6. Run the validator for non-admins
    7. Run after-request handlers on successful responses
    8. Apply response filters for non-admins

    When a custom ``authorization_function`` is configured, requests are authenticated by
    constructing a Flask request context and invoking the custom function within it.
    This bridges Flask-based auth functions into the ASGI middleware path without requiring
    users to rewrite their auth plugins.

    Args:
        app: The FastAPI application instance.
    """
    # Snapshot native routes so the fail-closed check can tell them from Flask-delegated paths.
    native_routes = _native_fastapi_routes(app)

    @app.middleware("http")
    async def fastapi_permission_middleware(request, call_next):
        path = get_routed_asgi_path(request)

        # Skip routes that do not require login, including server-info.
        if is_unprotected_route(path):
            return await call_next(request)

        # Find validator for this route
        validator = _find_fastapi_validator(path, request.method)
        if validator is None:
            # Fail-closed (MLFLOW_BASIC_AUTH_FAIL_CLOSED, on by default): deny a native FastAPI
            # route with no validator. Flask-delegated paths pass through (authorized by Flask).
            if (
                MLFLOW_BASIC_AUTH_FAIL_CLOSED.get()
                and _scope_matches_native_route(native_routes, request.scope)
                and not _is_known_ungated_fastapi_route(path, request.method)
            ):
                return PlainTextResponse("Permission denied", status_code=HTTPStatus.FORBIDDEN)
            return await call_next(request)

        # Authenticate using either the custom authorization_function (via Flask
        # request context bridge) or the native FastAPI Basic Auth path.
        try:
            # Off the event loop: password verification is CPU-bound and would otherwise
            # stall every request on this worker.
            auth_result = await asyncio.to_thread(authenticate_fastapi_request_user, request)
            if isinstance(auth_result, StarletteResponse):
                return auth_result
            user = auth_result
        except MlflowException as e:
            # Preserve Flask semantics for misconfigured custom auth plugins
            # (e.g. unsupported return types) instead of collapsing to 401.
            # Match Flask `catch_mlflow_exception` wire format (JSON body).
            return JSONResponse(
                status_code=e.get_http_status_code(),
                content=json.loads(e.serialize_as_json()),
            )
        if user is None:
            return PlainTextResponse(
                "You are not authenticated. Please see "
                "https://www.mlflow.org/docs/latest/auth/index.html#authenticating-to-mlflow "
                "on how to authenticate.",
                status_code=HTTPStatus.UNAUTHORIZED,
                headers={"WWW-Authenticate": 'Basic realm="mlflow"'},
            )

        # Store user info in request state for downstream handlers (e.g., gateway tracing)
        request.state.username = user.username
        request.state.user_id = user.id

        # The workspace-context middleware registered in ``create_fastapi_app`` runs
        # *inside* this middleware (Starlette runs the most recently added middleware
        # first), so the request workspace is not resolved yet when validators execute.
        # Workspace-scoped lookups inside validators (e.g. resolving a gateway endpoint
        # by name for the USE check) would fail and deny every non-admin request when
        # workspaces are enabled. Resolve and set the workspace for the validator run,
        # mirroring ``workspace_context_middleware``. Admins skip validators but still
        # need this resolution so workspace-scoped after-handlers (e.g. MCP grant
        # cleanup on delete) see the correct active workspace.
        try:
            workspace = resolve_workspace_for_request_if_enabled(
                path, request.headers.get(WORKSPACE_HEADER_NAME)
            )
        except MlflowException as e:
            return JSONResponse(
                status_code=e.get_http_status_code(),
                content=json.loads(e.serialize_as_json()),
            )
        workspace_context.set_server_request_workspace(workspace.name if workspace else None)

        # List responses add actions after the backend applies the authorization scope.
        if not user.is_admin and not (
            request.method == "GET" and path in get_mcp_server_api_route_prefixes()
        ):
            setattr(
                request.state,
                MCP_SERVER_ALLOWED_ACTIONS,
                lambda name: _permission_to_allowed_actions(
                    _get_mcp_server_permission(name, user.username)
                ),
            )
        if not user.is_admin:
            # The MCP server handlers record each response description's provenance here.
            setattr(request.state, MCP_SERVER_DESCRIPTION_SOURCES, {})

        # Pre-read request body for after-request handlers that need it (the
        # body is cached by Starlette so the route handler can still read it).
        after_handler = _find_fastapi_after_request_handler(path, request.method)
        if after_handler is not None and not is_skill_registry_api_path(path):
            request.state.raw_body = await request.body()

        # Admins have full access: skip validators only. Flask's ``_before_request``
        # similarly returns early for admins while ``_after_request`` still runs;
        # mirror that here so delete cleanup (``_mcp_server_after_delete``) cannot
        # be bypassed — otherwise recreating the same server name would restore
        # previously authorized users' grants (CWE-862).
        if not user.is_admin:
            try:
                if not await validator(user.username, request):
                    return PlainTextResponse(
                        "Permission denied",
                        status_code=HTTPStatus.FORBIDDEN,
                    )
                if request.method == "GET":
                    for matcher, scoper in FASTAPI_REQUEST_SCOPE_HANDLERS:
                        if matcher(path):
                            try:
                                scoper(request, user.username)
                            except MlflowException as e:
                                return JSONResponse(
                                    status_code=e.get_http_status_code(),
                                    content=json.loads(e.serialize_as_json()),
                                )
                            break
            except MlflowException as e:
                return PlainTextResponse(
                    e.message,
                    status_code=e.get_http_status_code(),
                )
            except FastAPIHTTPException as e:
                return PlainTextResponse(str(e.detail), status_code=e.status_code)
            finally:
                workspace_context.clear_server_request_workspace()
        else:
            # Registered model and prompt deletes are Flask routes, checked for admins in
            # ``enforce_model_name_rules``; MCP server deletes only come through here.
            try:
                if after_handler is _mcp_server_after_delete:
                    _require_mcp_server_delete_spelling(path)
                elif after_handler is _mcp_server_after_create:
                    _note_mcp_server_parent_missing(path, request)
                elif after_handler is _skill_after_create:
                    await _note_skill_parents_missing(path, request)
            except MlflowException as e:
                return PlainTextResponse(e.message, status_code=e.get_http_status_code())
            finally:
                workspace_context.clear_server_request_workspace()

        response = await call_next(request)

        # A version create commits an auto-created parent before validating the version, so
        # the parent can exist even when the request fails. Its grants must still be reset.
        parent_committed = after_handler is _mcp_server_after_create and getattr(
            request.state, "mcp_server_parent_auto_created", False
        )
        if after_handler is not None and (response.status_code < 400 or parent_committed):
            # After-handlers such as ``_mcp_server_after_delete`` use
            # workspace-scoped grant sweeps; re-bind the workspace that was
            # cleared before ``call_next`` (inner middleware uses a copied
            # ContextVar context that does not propagate back).
            workspace_context.set_server_request_workspace(workspace.name if workspace else None)
            try:
                after_handler(user.username, request)
            except Exception:
                _logger.exception("after-request handler failed for %s %s", request.method, path)
            finally:
                workspace_context.clear_server_request_workspace()

        # Response filters are RBAC-based; admins retain unfiltered full access.
        if not user.is_admin:
            response_filter = _find_fastapi_response_filter(request)
            if response_filter is not None and response.status_code < 400:
                body = bytearray()
                async for chunk in response.body_iterator:
                    body.extend(chunk)
                # Same ContextVar copy issue as after-handlers: re-bind workspace
                # so RBAC predicates / backfill use the active workspace.
                workspace_context.set_server_request_workspace(
                    workspace.name if workspace else None
                )
                try:
                    return _apply_fastapi_response_filter(
                        response_filter=response_filter,
                        username=user.username,
                        body=bytes(body),
                        request=request,
                        response=response,
                        path=path,
                    )
                finally:
                    workspace_context.clear_server_request_workspace()

        return response


# Role management routes (RBAC). Each route is exposed at both the REST path (Python
# client) and the AJAX path (MLflow frontend). Registration loop lives inside create_app.
_RBAC_ROUTES: list[tuple[Callable[[], Any], str, str, str]] = [
    (create_role, "POST", CREATE_ROLE, AJAX_CREATE_ROLE),
    (get_role, "GET", GET_ROLE, AJAX_GET_ROLE),
    (list_roles, "GET", LIST_ROLES, AJAX_LIST_ROLES),
    (update_role, "PATCH", UPDATE_ROLE, AJAX_UPDATE_ROLE),
    (delete_role, "DELETE", DELETE_ROLE, AJAX_DELETE_ROLE),
    (add_role_permission, "POST", ADD_ROLE_PERMISSION, AJAX_ADD_ROLE_PERMISSION),
    (remove_role_permission, "DELETE", REMOVE_ROLE_PERMISSION, AJAX_REMOVE_ROLE_PERMISSION),
    (list_role_permissions, "GET", LIST_ROLE_PERMISSIONS, AJAX_LIST_ROLE_PERMISSIONS),
    (update_role_permission, "PATCH", UPDATE_ROLE_PERMISSION, AJAX_UPDATE_ROLE_PERMISSION),
    (assign_role, "POST", ASSIGN_ROLE, AJAX_ASSIGN_ROLE),
    (unassign_role, "DELETE", UNASSIGN_ROLE, AJAX_UNASSIGN_ROLE),
    (list_user_roles, "GET", LIST_USER_ROLES, AJAX_LIST_USER_ROLES),
    (list_role_users, "GET", LIST_ROLE_USERS, AJAX_LIST_ROLE_USERS),
    # Unified per-user permission convenience APIs under /mlflow/users/permissions/*.
    # ``grant`` / ``revoke`` mutate state (POST); ``check`` resolves the user's
    # effective permission without touching the DB (GET).
    (grant_user_permission, "POST", GRANT_USER_PERMISSION, AJAX_GRANT_USER_PERMISSION),
    (revoke_user_permission, "POST", REVOKE_USER_PERMISSION, AJAX_REVOKE_USER_PERMISSION),
    (get_user_permission, "GET", GET_USER_PERMISSION, AJAX_GET_USER_PERMISSION),
]


def get_flask_server_secret_key() -> str:
    """Return the static secret key the basic-auth app needs for CSRF protection.

    Like ``bootstrap_admin_user``, this runs in every worker via ``create_app`` and, before
    any worker exists, in the ``mlflow server`` process so a missing key fails the command
    with one clear error instead of an endless worker restart loop.
    """
    secret_key = MLFLOW_FLASK_SERVER_SECRET_KEY.get()
    if not secret_key:
        raise MlflowException(
            "A static secret key needs to be set for CSRF protection. Please set the "
            "`MLFLOW_FLASK_SERVER_SECRET_KEY` environment variable before starting the "
            "server. For example:\n\n"
            "export MLFLOW_FLASK_SERVER_SECRET_KEY='my-secret-key'\n\n"
            "If you are using multiple servers, please ensure this key is consistent between "
            "them, in order to prevent validation issues."
        )
    return secret_key


def create_app(app: Flask = app):
    """
    A factory to enable authentication and authorization for the MLflow server.

    Args:
        app: The Flask app to enable authentication and authorization for.

    Returns:
        The app with authentication and authorization enabled.
    """
    global _auth_initialized

    _logger.warning(
        "This feature is still experimental and may change in a future release without warning"
    )

    # a secret key is required for flashing, and also for
    # CSRF protection. it's important that this is a static key,
    # otherwise CSRF validation won't work across workers.
    app.secret_key = get_flask_server_secret_key()
    get_page_token_encryption_key()

    # we only need to protect the CREATE_USER_UI route, since that's
    # the only browser-accessible route. the rest are client / REST
    # APIs that do not have access to the CSRF token for validation
    app.config["WTF_CSRF_CHECK_DEFAULT"] = False
    app.config[SCORER_LIST_SCOPE_REQUIRED] = True
    csrf = CSRFProtect()
    csrf.init_app(app)

    _init_store_for_app()

    _auth_initialized = True

    app.add_url_rule(
        rule=SIGNUP,
        view_func=signup,
        methods=["GET"],
    )
    app.add_url_rule(
        rule=CREATE_USER_UI,
        view_func=lambda: create_user_ui(csrf),
        methods=["POST"],
    )
    for rule in [CREATE_USER, AJAX_CREATE_USER]:
        app.add_url_rule(
            rule=rule,
            view_func=create_user,
            methods=["POST"],
        )
    for rule in [GET_USER, AJAX_GET_USER]:
        app.add_url_rule(
            rule=rule,
            view_func=get_user,
            methods=["GET"],
        )
    for rule in [LIST_USERS, AJAX_LIST_USERS]:
        app.add_url_rule(
            rule=rule,
            view_func=list_users,
            methods=["GET"],
        )
    for rule in [GET_CURRENT_USER, AJAX_GET_CURRENT_USER]:
        app.add_url_rule(
            rule=rule,
            view_func=get_current_user,
            methods=["GET"],
        )
    for rule in [LIST_CURRENT_USER_PERMISSIONS, AJAX_LIST_CURRENT_USER_PERMISSIONS]:
        app.add_url_rule(
            rule=rule,
            view_func=list_current_user_permissions,
            methods=["GET"],
        )
    for rule in [LIST_USER_PERMISSIONS, AJAX_LIST_USER_PERMISSIONS]:
        app.add_url_rule(
            rule=rule,
            view_func=list_user_permissions,
            methods=["GET"],
        )
    for rule in [UPDATE_USER_PASSWORD, AJAX_UPDATE_USER_PASSWORD]:
        app.add_url_rule(
            rule=rule,
            view_func=update_user_password,
            methods=["PATCH"],
        )
    for rule in [UPDATE_USER_ADMIN, AJAX_UPDATE_USER_ADMIN]:
        app.add_url_rule(
            rule=rule,
            view_func=update_user_admin,
            methods=["PATCH"],
        )
    for rule in [DELETE_USER, AJAX_DELETE_USER]:
        app.add_url_rule(
            rule=rule,
            view_func=delete_user,
            methods=["DELETE"],
        )
    # Role management routes (RBAC) — see _RBAC_ROUTES at module scope.
    for view_func, method, rest_path, ajax_path in _RBAC_ROUTES:
        for path in (rest_path, ajax_path):
            app.add_url_rule(rule=path, view_func=view_func, methods=[method])

    app.before_request(_before_request)
    app.after_request(_after_request)

    if _MLFLOW_SGI_NAME.get() == "uvicorn":
        fastapi_app = create_fastapi_app(app)
        add_fastapi_permission_middleware(fastapi_app)
        return fastapi_app
    else:
        return app
