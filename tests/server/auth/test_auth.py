import asyncio
import base64
import json
import logging
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jwt
import pytest
import requests
from cachetools import TTLCache
from cryptography.fernet import Fernet
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

import mlflow
from mlflow import MlflowClient
from mlflow.entities import Dataset, DatasetInput, InputTag, LoggedModelOutput
from mlflow.entities.logged_model_status import LoggedModelStatus
from mlflow.environment_variables import (
    _MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY,
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    MLFLOW_AUTH_ADMIN_PASSWORD,
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_FLASK_SERVER_SECRET_KEY,
    MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH,
    MLFLOW_TRACKING_PASSWORD,
    MLFLOW_TRACKING_USERNAME,
    MLFLOW_WORKSPACE_STORE_URI,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.schedule import (
    DetectionCadence,
    DetectionSchedule,
    DetectionScheduleOwner,
    ScheduleModel,
    parse_detection_schedule_owner,
)
from mlflow.genai.scorers import Guidelines, ScorerSamplingConfig, get_scorer
from mlflow.protos.databricks_pb2 import (
    RESOURCE_DOES_NOT_EXIST,
    UNAUTHENTICATED,
    ErrorCode,
)
from mlflow.server import auth as auth_module
from mlflow.server.asgi_utils import get_routed_asgi_path
from mlflow.server.assistant.delegation import mint_delegation_credential
from mlflow.server.auth import (
    _authenticate_fastapi_request,
    _authenticate_flask_delegation_token,
    _find_fastapi_response_filter,
    _find_fastapi_validator,
    _re_compile_path,
    authenticate_fastapi_request_user,
)
from mlflow.server.auth.permissions import (
    DENY,
    EDIT,
    NO_PERMISSIONS,
    READ,
    RESOURCE_TYPE_TRACE,
    USE,
)
from mlflow.server.auth.routes import (
    AJAX_LIST_USERS,
    LIST_USERS,
)
from mlflow.server.auth.sqlalchemy_store import SqlAlchemyStore
from mlflow.server.handlers import STATIC_PREFIX_ENV_VAR, _get_ajax_path
from mlflow.server.mcp_server_api import (
    get_mcp_server,
    get_mcp_server_version,
    search_all_access_endpoints,
    search_mcp_server_versions,
    search_mcp_servers,
)
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.tracking.request_auth.assistant_delegation_request_auth_provider import (
    ASSISTANT_DELEGATION_HEADER,
)
from mlflow.utils import workspace_context
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_SCHEDULE,
    MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER,
    MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)
from mlflow.utils.os import is_windows
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.helper_functions import kill_process_tree, random_str
from tests.server.auth.auth_test_utils import (
    ADMIN_PASSWORD,
    ADMIN_USERNAME,
    User,
    create_user,
    grant_role_permission,
    write_isolated_auth_config,
)
from tests.tracking.integration_test_utils import (
    _init_server,
    _send_rest_tracking_post_request,
    get_safe_port,
)

_PACKAGED_BASIC_AUTH_INI = Path(auth_module.__file__).parent / "basic_auth.ini"
_TEST_DIR = Path(__file__).parent


@pytest.mark.parametrize(
    "client",
    [
        {"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"},
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            "_MLFLOW_STATIC_PREFIX": "/scope-prefix",
        },
    ],
    indirect=True,
)
def test_scorer_scope_ordinary_rest_client_loopback(client, monkeypatch, request):
    # Real RestStore serialization and Basic Auth initialization, no private wire state.
    if prefix := request.node.callspec.params["client"].get("_MLFLOW_STATIC_PREFIX", ""):
        client = MlflowClient(client.tracking_uri + prefix)
    with User(ADMIN_USERNAME, ADMIN_PASSWORD, monkeypatch):
        e = client.create_experiment(f"scope-http-{random_str()}")
        remote = client._tracking_client.store
        remote.register_scorer(e, "allowed", '{"name":"allowed"}')
        remote.register_scorer(e, "denied", '{"name":"denied"}')
    username, password = create_user(client.tracking_uri)
    grant_role_permission(client.tracking_uri, username, "experiment", e, "READ")
    grant_role_permission(client.tracking_uri, username, "scorer", f"{e}/allowed", "READ")
    with User(username, password, monkeypatch):
        with mock.patch.object(remote, "_call_endpoint", wraps=remote._call_endpoint) as transport:
            assert [s.scorer_name for s in remote.list_scorers(e)] == ["allowed"]
            assert json.loads(transport.call_args.args[1]) == {"experiment_id": e}
    # A second identity has broad access with one denial, not the first user's state.
    broad, broad_password = create_user(client.tracking_uri)
    grant_role_permission(client.tracking_uri, broad, "experiment", e, "READ")
    grant_role_permission(client.tracking_uri, broad, "scorer", "*", "READ")
    grant_role_permission(client.tracking_uri, broad, "scorer", f"{e}/denied", "DENY")
    with User(broad, broad_password, monkeypatch):
        assert [s.scorer_name for s in remote.list_scorers(e)] == ["allowed"]


@pytest.mark.parametrize(
    "client", [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}], indirect=True
)
def test_scorer_tag_update_rest_permissions(client, monkeypatch):
    with User(ADMIN_USERNAME, ADMIN_PASSWORD, monkeypatch):
        experiment_id = client.create_experiment(f"tag-http-{random_str()}")
        client._tracking_client.store.register_scorer(experiment_id, "judge", "{}")

    endpoint = client.tracking_uri + "/api/3.0/mlflow/scorers"
    scorer = {"experiment_id": experiment_id, "name": "judge"}
    username, password = create_user(client.tracking_uri)
    auth = (username, password)
    grant_role_permission(client.tracking_uri, username, "experiment", experiment_id, "READ")
    grant_role_permission(client.tracking_uri, username, "scorer", f"{experiment_id}/judge", "READ")
    payload = {**scorer, "tags": {"team": "support"}}
    assert requests.post(f"{endpoint}/update-tags", json=payload, auth=auth).status_code == 403

    grant_role_permission(client.tracking_uri, username, "scorer", f"{experiment_id}/judge", "EDIT")
    requests.post(f"{endpoint}/update-tags", json=payload, auth=auth).raise_for_status()
    response = requests.get(f"{endpoint}/get", params=scorer, auth=auth)
    response.raise_for_status()
    assert response.json()["scorer"]["tags"] == {"team": "support"}

    payload = {**scorer, "tags": {"status": "active"}, "delete_keys": ["team"]}
    requests.post(f"{endpoint}/update-tags", json=payload, auth=auth).raise_for_status()
    response = requests.get(f"{endpoint}/list", params={"experiment_id": experiment_id}, auth=auth)
    response.raise_for_status()
    assert [s["tags"] for s in response.json()["scorers"]] == [{"status": "active"}]


def _isolate_auth_config(extra_env: dict[str, str], tmp_path: Path) -> dict[str, str]:
    """Redirect the auth store's SQLite DB to a tmp_path-scoped file.

    Both the packaged default config (``mlflow/server/auth/basic_auth.ini``)
    and the static fixture .ini files under ``fixtures/``
    set ``database_uri = sqlite:///basic_auth.db`` — a *relative* path that
    the spawned server resolves against its CWD (typically the repo root).
    Without redirection, every test that boots the auth server shares one
    ``basic_auth.db`` next to the dev server, leaking users / roles across
    runs (bug-bash report: "so many users with hash usernames I didn't
    create manually"). Rewrite the source .ini into ``tmp_path`` with the
    DB URI swapped for an absolute path, and inject the rewritten copy via
    ``MLFLOW_AUTH_CONFIG_PATH``.

    Relative ``MLFLOW_AUTH_CONFIG_PATH`` values are anchored to this test
    file's directory so the helper works regardless of pytest's CWD.

    Neither the packaged config nor the fixtures carry an admin password (MLflow
    ships none), so the bootstrap password is supplied through
    ``MLFLOW_AUTH_ADMIN_PASSWORD`` unless ``extra_env`` already sets it.
    """
    if raw := extra_env.get("MLFLOW_AUTH_CONFIG_PATH"):
        src_path = Path(raw)
        if not src_path.is_absolute():
            src_path = _TEST_DIR / src_path
    else:
        src_path = _PACKAGED_BASIC_AUTH_INI
    isolated_db = tmp_path / "basic_auth.db"
    isolated_text = re.sub(
        r"^database_uri\s*=.*$",
        f"database_uri = sqlite:///{isolated_db}",
        src_path.read_text(),
        flags=re.MULTILINE,
    )
    dst_path = tmp_path / src_path.name
    dst_path.write_text(isolated_text)
    return {
        MLFLOW_AUTH_ADMIN_PASSWORD.name: ADMIN_PASSWORD,
        **extra_env,
        "MLFLOW_AUTH_CONFIG_PATH": str(dst_path),
    }


@pytest.fixture
def client(request, tmp_path):
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]
    extra_env = _isolate_auth_config(getattr(request, "param", {}), tmp_path)
    extra_env[MLFLOW_FLASK_SERVER_SECRET_KEY.name] = "my-secret-key"

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="flask",
    ) as url:
        yield MlflowClient(url)


@pytest.fixture
def fastapi_client(request, tmp_path):
    """FastAPI client fixture for testing FastAPI-specific middleware (e.g., gateway routes)."""
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]
    extra_env = _isolate_auth_config(getattr(request, "param", {}), tmp_path)
    extra_env[MLFLOW_FLASK_SERVER_SECRET_KEY.name] = "my-secret-key"
    # Set _MLFLOW_SGI_NAME to "uvicorn" so auth module returns FastAPI app
    extra_env["_MLFLOW_SGI_NAME"] = "uvicorn"
    if extra_env.get("_MLFLOW_SERVER_SERVE_ARTIFACTS") == "true":
        extra_env.setdefault(
            "_MLFLOW_SERVER_ARTIFACT_DESTINATION",
            str(tmp_path / "served_artifacts"),
        )

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="fastapi",
    ) as url:
        yield MlflowClient(url)


@pytest.fixture
def fastapi_workspace_client(tmp_path):
    """FastAPI client fixture with workspaces enabled, for workspace-scoped gateway auth."""
    auth_config_path = write_isolated_auth_config(tmp_path)
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env={
            MLFLOW_FLASK_SERVER_SECRET_KEY.name: "my-secret-key",
            "MLFLOW_AUTH_CONFIG_PATH": str(auth_config_path),
            MLFLOW_ENABLE_WORKSPACES.name: "true",
            MLFLOW_WORKSPACE_STORE_URI.name: backend_uri,
            "_MLFLOW_SGI_NAME": "uvicorn",
        },
        app="mlflow.server.auth:create_app",
        server_type="fastapi",
    ) as url:
        yield MlflowClient(url)


def test_experiment_permission_honored_when_tracking_store_lacks_experiment(tmp_path, monkeypatch):
    # Regression test for https://github.com/mlflow/mlflow/issues/24566:
    # On an --artifacts-only server the tracking store has no experiment data, so the
    # resource->workspace lookup fails. With workspaces disabled, permission resolution must
    # still honor an explicit experiment grant in the auth DB instead of falling through to
    # default_permission (NO_PERMISSIONS => 403).
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    monkeypatch.setattr(
        auth_module,
        "auth_config",
        auth_module.auth_config._replace(default_permission=NO_PERMISSIONS.name),
    )

    auth_store = SqlAlchemyStore()
    auth_store.init_db(f"sqlite:///{tmp_path / 'auth-store.db'}")
    monkeypatch.setattr(auth_module, "store", auth_store, raising=False)

    username = "restricted"
    experiment_id = "123"
    auth_store.create_user(username, "supersecurepassword", is_admin=False)
    auth_store.create_experiment_permission(experiment_id, username, READ.name)

    def _raise_not_found(_experiment_id):
        raise MlflowException("no experiment data", RESOURCE_DOES_NOT_EXIST)

    monkeypatch.setattr(
        auth_module,
        "_get_tracking_store",
        lambda: SimpleNamespace(get_experiment=_raise_not_found),
    )

    try:
        # default_permission is NO_PERMISSIONS, so a READ result proves the grant (not the
        # default) is what's honored.
        perm = auth_module._get_experiment_permission(experiment_id, username)
        assert perm.name == READ.name
        assert perm.can_read

        # A user without a grant falls through to default_permission. Use a default distinct
        # from NO_PERMISSIONS so this asserts the no-grant fall-through path (resolver returns
        # None) rather than the NO_PERMISSIONS workspace-deny sentinel — the two are otherwise
        # indistinguishable when default_permission == NO_PERMISSIONS.
        monkeypatch.setattr(
            auth_module,
            "auth_config",
            auth_module.auth_config._replace(default_permission=READ.name),
        )
        auth_store.create_user("stranger", "supersecurepassword", is_admin=False)
        stranger_perm = auth_module._get_experiment_permission(experiment_id, "stranger")
        assert stranger_perm.name == READ.name
    finally:
        auth_store.engine.dispose()


def test_known_workspace_resolver_honors_grant_when_workspace_unresolved(tmp_path, monkeypatch):
    # Sibling of test_experiment_permission_honored_when_tracking_store_lacks_experiment for the
    # _role_permission_for_known_workspace path (registered models / prompts): when the workspace
    # can't be resolved (e.g. the registry lookup returned no workspace) and workspaces are
    # disabled, resolution must still honor an explicit grant instead of falling through to
    # default_permission.
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")
    monkeypatch.setattr(
        auth_module,
        "auth_config",
        auth_module.auth_config._replace(default_permission=NO_PERMISSIONS.name),
    )

    auth_store = SqlAlchemyStore()
    auth_store.init_db(f"sqlite:///{tmp_path / 'auth-store.db'}")
    monkeypatch.setattr(auth_module, "store", auth_store, raising=False)

    username = "restricted"
    model_name = "m1"
    auth_store.create_user(username, "supersecurepassword", is_admin=False)
    auth_store.create_registered_model_permission(model_name, username, READ.name)

    try:
        # workspace_name=None mimics an unresolved workspace (e.g. RESOURCE_DOES_NOT_EXIST).
        # default_permission is NO_PERMISSIONS, so a READ result proves the grant is honored.
        resolver = auth_module._role_permission_for_known_workspace(
            username, "registered_model", model_name, None
        )
        perm = auth_module._get_role_permission_or_default(resolver)
        assert perm.name == READ.name
        assert perm.can_read

        # A user without a grant falls through to default_permission. Use a default distinct
        # from NO_PERMISSIONS so this asserts the no-grant fall-through path (resolver returns
        # None) rather than the NO_PERMISSIONS workspace-deny sentinel.
        monkeypatch.setattr(
            auth_module,
            "auth_config",
            auth_module.auth_config._replace(default_permission=READ.name),
        )
        auth_store.create_user("stranger", "supersecurepassword", is_admin=False)
        stranger_resolver = auth_module._role_permission_for_known_workspace(
            "stranger", "registered_model", model_name, None
        )
        stranger_perm = auth_module._get_role_permission_or_default(stranger_resolver)
        assert stranger_perm.name == READ.name
    finally:
        auth_store.engine.dispose()


def test_authenticate(client, monkeypatch):
    # unauthenticated
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)
    with pytest.raises(MlflowException, match=r"You are not authenticated.") as exception_context:
        client.search_experiments()
    assert exception_context.value.error_code == ErrorCode.Name(UNAUTHENTICATED)

    # authenticated
    username, password = create_user(client.tracking_uri)
    with User(username, password, monkeypatch):
        client.search_experiments()


@pytest.mark.parametrize(
    ("username", "password"),
    [
        ("", "password"),
        ("username", ""),
        ("", ""),
    ],
)
def test_validate_username_and_password(client, username, password):
    with pytest.raises(requests.exceptions.HTTPError, match=r"BAD REQUEST"):
        create_user(client.tracking_uri, username=username, password=password)


def test_proxy_artifact_path_detection():
    assert auth_module._is_proxy_artifact_path("/api/2.0/mlflow-artifacts/artifacts/foo")
    assert auth_module._is_proxy_artifact_path("/ajax-api/2.0/mlflow-artifacts/artifacts/foo")


def test_proxy_artifact_path_detection_with_static_prefix(monkeypatch):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/mlflow")

    assert auth_module._is_proxy_artifact_path("/mlflow/api/2.0/mlflow-artifacts/artifacts/foo")
    assert auth_module._is_proxy_artifact_path(
        "/mlflow/ajax-api/2.0/mlflow-artifacts/presigned/1/run-id/artifacts/model.pkl"
    )
    assert not auth_module._is_proxy_artifact_path("/api/2.0/mlflow/experiments/get")


def test_is_unprotected_route_handles_static_prefix(monkeypatch):
    # When ``_MLFLOW_STATIC_PREFIX`` is set, the health/static/favicon routes
    # are served from e.g. ``/mlflow/health``. Health checks must not require
    # auth on prefixed deployments.
    monkeypatch.delenv(STATIC_PREFIX_ENV_VAR, raising=False)
    assert auth_module.is_unprotected_route("/health")
    assert auth_module.is_unprotected_route("/favicon.ico")
    assert auth_module.is_unprotected_route("/static/foo.js")
    assert not auth_module.is_unprotected_route("/api/2.0/mlflow/users/list")

    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/mlflow")
    assert auth_module.is_unprotected_route("/mlflow/health")
    assert auth_module.is_unprotected_route("/mlflow/favicon.ico")
    assert auth_module.is_unprotected_route("/mlflow/static/foo.js")
    # Unprefixed forms still pass through (local dev / non-prefixed deployments).
    assert auth_module.is_unprotected_route("/health")
    # Protected routes stay protected even with the prefix.
    assert not auth_module.is_unprotected_route("/mlflow/api/2.0/mlflow/users/list")


@pytest.mark.parametrize("prefix", ["/static", "/static-ui", "/healthz", "/favicon.ico-app"])
def test_is_unprotected_route_static_prefix_starting_with_exempt_path(monkeypatch, prefix):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, prefix)
    assert not auth_module.is_unprotected_route(f"{prefix}/api/2.0/mlflow/users/create")
    assert not auth_module.is_unprotected_route(f"{prefix}/ajax-api/3.0/jobs/search")
    assert not auth_module.is_unprotected_route(f"{prefix}/gateway/my-endpoint/mlflow/invocations")
    assert auth_module.is_unprotected_route(f"{prefix}/health")
    assert auth_module.is_unprotected_route(f"{prefix}/static-files/index.html")


@pytest.mark.parametrize(
    "client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            STATIC_PREFIX_ENV_VAR: "/static-ui",
        }
    ],
    indirect=True,
)
def test_static_prefix_starting_with_exempt_path_requires_auth(client):
    base = f"{client.tracking_uri}/static-ui"
    response = requests.get(f"{base}/api/2.0/mlflow/users/get", params={"username": "admin"})
    assert response.status_code == 401
    response = requests.post(
        f"{base}/api/2.0/mlflow/users/create", json={"username": "probe", "password": "x" * 12}
    )
    assert response.status_code == 401
    assert requests.get(f"{base}/health").status_code == 200


def test_find_fastapi_validator_handles_static_prefix(monkeypatch):
    monkeypatch.delenv(STATIC_PREFIX_ENV_VAR, raising=False)
    assert _find_fastapi_validator("/gateway/mlflow/v1/chat/completions", "GET") is not None
    assert _find_fastapi_validator("/gateway/mlflow/v1/models", "GET") is not None
    assert _find_fastapi_validator("/v1/traces", "GET") is not None
    assert _find_fastapi_validator("/ajax-api/3.0/jobs/search", "GET") is not None
    assert _find_fastapi_validator("/ajax-api/3.0/mlflow/assistant/config", "GET") is not None
    assert _find_fastapi_validator("/mlflow/gateway/mlflow/v1/chat/completions", "GET") is None

    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/mlflow")
    assert _find_fastapi_validator("/mlflow/gateway/mlflow/v1/chat/completions", "GET") is not None
    assert _find_fastapi_validator("/mlflow/gateway/mlflow/v1/models", "GET") is not None
    assert _find_fastapi_validator("/mlflow/v1/traces", "GET") is not None
    assert _find_fastapi_validator("/mlflow/ajax-api/3.0/jobs/search", "GET") is not None
    assert (
        _find_fastapi_validator("/mlflow/ajax-api/3.0/mlflow/assistant/config", "GET") is not None
    )
    # An unprefixed route root still resolves a validator: nothing serves that path
    # once a prefix is configured, and this errs toward requiring auth.
    assert _find_fastapi_validator("/gateway/mlflow/v1/chat/completions", "GET") is not None
    assert _find_fastapi_validator("/mlflow/api/2.0/mlflow/experiments/search", "GET") is None


@pytest.mark.parametrize("method", ["GET", "PUT"])
# Prefixes that overlap the API paths must not break the unprefixed artifact routes.
@pytest.mark.parametrize("static_prefix", ["/mlflow", "/api", "/ajax-api"])
@pytest.mark.parametrize("api_prefix", ["/api/2.0", "/ajax-api/2.0"])
def test_find_fastapi_validator_handles_prefixed_artifact_paths(
    monkeypatch, method, static_prefix, api_prefix
):
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, static_prefix)
    artifact_path = f"{api_prefix}/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl"
    qualname = "_get_fastapi_proxy_artifact_validator.<locals>.validator"

    assert _find_fastapi_validator(artifact_path, method).__qualname__ == qualname
    assert (
        _find_fastapi_validator(f"{static_prefix}{artifact_path}", method).__qualname__ == qualname
    )


def test_proxy_artifact_mpu_path_detection():
    # MPU create/complete/abort paths should be recognized as proxy artifact paths
    for action in ("create", "complete", "abort"):
        assert auth_module._is_proxy_artifact_path(
            f"/api/2.0/mlflow-artifacts/mpu/{action}/1/run-id/artifacts/model"
        )
        assert auth_module._is_proxy_artifact_path(
            f"/ajax-api/2.0/mlflow-artifacts/mpu/{action}/1/run-id/artifacts/model"
        )

    # Non-artifact paths should not match
    assert not auth_module._is_proxy_artifact_path("/api/2.0/mlflow/experiments/get")


@pytest.mark.parametrize("path", ["./42/run-id/artifacts/f", "42/./run-id/artifacts/f"])
def test_parse_artifact_auth_target_ignores_dot_segments(path):
    # The artifact store serves these from ``42/run-id/...``, so they must be judged against
    # experiment 42 rather than falling back to the default permission.
    target = auth_module._parse_artifact_auth_target(path)
    assert target.experiment_id == "42"
    assert target.relative_path == "42/run-id/artifacts/f"


def test_extract_experiment_id_from_artifact_proxy_path():
    assert (
        auth_module._parse_artifact_auth_target(
            auth_module._effective_artifact_proxy_path(
                "/api/2.0/mlflow-artifacts/artifacts/42/run-id/artifacts/model.pkl"
            )
        ).experiment_id
        == "42"
    )
    assert (
        auth_module._parse_artifact_auth_target(
            auth_module._effective_artifact_proxy_path(
                "/ajax-api/2.0/mlflow-artifacts/artifacts/workspaces/team-a/7/run-id/artifacts/f"
            )
        ).experiment_id
        == "7"
    )
    for action in ("create", "complete", "abort"):
        assert (
            auth_module._parse_artifact_auth_target(
                auth_module._effective_artifact_proxy_path(
                    f"/api/2.0/mlflow-artifacts/mpu/{action}/99/run-id/artifacts/model"
                )
            ).experiment_id
            == "99"
        )
        assert (
            auth_module._parse_artifact_auth_target(
                auth_module._effective_artifact_proxy_path(
                    f"/ajax-api/2.0/mlflow-artifacts/mpu/{action}/workspaces/ws/3/run/artifacts/x"
                )
            ).experiment_id
            == "3"
        )
    assert (
        auth_module._parse_artifact_auth_target(
            auth_module._effective_artifact_proxy_path(
                "/api/2.0/mlflow-artifacts/artifacts",
                query_path="55/models/m-abc123/artifacts",
            )
        ).experiment_id
        == "55"
    )
    assert (
        auth_module._parse_artifact_auth_target(
            auth_module._effective_artifact_proxy_path("/api/2.0/mlflow/experiments/get")
        ).experiment_id
        is None
    )


def test_proxy_artifact_mpu_validator_returns_update_for_post():
    validator = auth_module._get_proxy_artifact_validator(
        "POST", {"artifact_path": "1/run-id/artifacts/model"}
    )
    assert validator is auth_module.validate_can_update_experiment_artifact_proxy


def test_proxy_artifact_presigned_path_detection():
    # GetPresignedDownloadUrl paths must be recognized so basic-auth applies the same
    # experiment artifact READ check it applies to /mlflow-artifacts/artifacts downloads.
    assert auth_module._is_proxy_artifact_path(
        "/api/2.0/mlflow-artifacts/presigned/1/run-id/artifacts/model.pkl"
    )
    assert auth_module._is_proxy_artifact_path(
        "/ajax-api/2.0/mlflow-artifacts/presigned/1/run-id/artifacts/model.pkl"
    )


def test_proxy_artifact_presigned_validator_returns_read_for_get():
    validator = auth_module._get_proxy_artifact_validator(
        "GET", {"artifact_path": "1/run-id/artifacts/model.pkl"}
    )
    assert validator is auth_module.validate_can_read_experiment_artifact_proxy


def test_after_request_handlers_contains_only_declared_handlers():
    declared = set(auth_module.AFTER_REQUEST_PATH_HANDLERS.values())

    leaked = {
        (path, method): handler
        for (path, method), handler in auth_module.AFTER_REQUEST_HANDLERS.items()
        if getattr(handler, "__module__", "") == "mlflow.server.handlers"
        and handler not in declared
    }

    assert leaked == {}


@pytest.mark.parametrize(
    ("path", "method"),
    [
        # invoke + demo gate via the exact-match table, so they leave this list. Jobs
        # stay: they gate via the regex JOB_BEFORE_REQUEST_VALIDATORS map, not the table.
        ("/ajax-api/3.0/mlflow/jobs/<job_id>", "GET"),
        ("/ajax-api/3.0/mlflow/jobs/cancel/<job_id>", "PATCH"),
        ("/graphql", "GET"),
        ("/api/3.0/mlflow/server-info", "GET"),
    ],
)
def test_before_request_validators_excludes_view_function_endpoints(path, method):
    # ``get_endpoints`` hardcodes the view function for explicitly defined endpoints,
    # so without filtering these leak into BEFORE_REQUEST_VALIDATORS and get called as
    # validators — re-running the endpoint's side effects. Guard against that.
    assert (path, method) not in auth_module.BEFORE_REQUEST_VALIDATORS


def test_before_request_validators_only_contains_real_validators():
    proto_validators = set(auth_module.BEFORE_REQUEST_HANDLERS.values())
    leaked = {
        (path, method): handler
        for (path, method), handler in auth_module.BEFORE_REQUEST_VALIDATORS.items()
        if getattr(handler, "__module__", "") == "mlflow.server.handlers"
        and handler not in proto_validators
    }
    assert leaked == {}


def test_proxy_artifact_authorization_required(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("proxy-artifact-authz-test")

    response = requests.put(
        url=(
            client.tracking_uri
            + f"/ajax-api/2.0/mlflow-artifacts/artifacts/{experiment_id}/test.txt"
        ),
        data=b"forbidden",
        auth=(username2, password2),
    )
    assert response.status_code == 403


def test_proxy_artifact_authorization_required_fastapi(fastapi_client, monkeypatch):
    username1, password1 = create_user(fastapi_client.tracking_uri)
    username2, password2 = create_user(fastapi_client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = fastapi_client.create_experiment("proxy-artifact-authz-test-fastapi")

    response = requests.put(
        url=(
            fastapi_client.tracking_uri
            + f"/ajax-api/2.0/mlflow-artifacts/artifacts/{experiment_id}/test.txt"
        ),
        data=b"forbidden",
        auth=(username2, password2),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "GET"),
        ("/ajax-api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "GET"),
        ("/api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "PUT"),
        ("/ajax-api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "PUT"),
    ],
)
def test_fastapi_validator_matches_native_artifact_routes(path, method):
    assert _find_fastapi_validator(path, method) is not None


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/api/2.0/mlflow-artifacts/artifacts", "GET"),
        ("/ajax-api/2.0/mlflow-artifacts/artifacts", "GET"),
        ("/api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "DELETE"),
        ("/ajax-api/2.0/mlflow-artifacts/artifacts/1/run-id/artifacts/model.pkl", "DELETE"),
        ("/api/2.0/mlflow-artifacts/mpu/create/1/run-id/artifacts/model.pkl", "POST"),
        ("/ajax-api/2.0/mlflow-artifacts/mpu/abort/1/run-id/artifacts/model.pkl", "POST"),
    ],
)
def test_fastapi_validator_skips_flask_fallback_artifact_routes(path, method):
    assert _find_fastapi_validator(path, method) is None


def test_proxy_artifact_permission_reuses_authenticated_flask_user(monkeypatch):
    permission = SimpleNamespace(can_read=True, can_update=True, can_manage=False)
    authenticate_request = mock.Mock(side_effect=AssertionError("should not re-authenticate"))

    monkeypatch.setattr(auth_module, "authenticate_request", authenticate_request)
    monkeypatch.setattr(auth_module, "_role_permission_for", lambda **_: permission)
    monkeypatch.setattr(auth_module, "_get_role_permission_or_default", lambda perm: perm)

    with auth_module.app.test_request_context(
        "/api/2.0/mlflow-artifacts/artifacts?path=123/run/artifacts/file"
    ):
        auth_module.g.mlflow_authenticated_user = "alice"
        result = auth_module._get_permission_from_experiment_id_artifact_proxy()

    assert result is permission
    authenticate_request.assert_not_called()


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_proxy_artifact_presigned_authorization_required(client, monkeypatch):
    # Regression test for https://github.com/mlflow/mlflow/issues/24567:
    # GetPresignedDownloadUrl must enforce the same experiment artifact READ permission
    # as the proxied download route. Without authorization, a user with no grant would
    # reach the handler (returning a working presigned URL on cloud backends), leaking
    # artifacts. A denied user must receive 403 before the handler runs.
    # Runs against ``default_permission=NO_PERMISSIONS`` so a GET (READ) without an
    # explicit grant is denied — a READ-permission default would otherwise allow it.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("proxy-artifact-presigned-authz-test")

    presigned_url = (
        client.tracking_uri + f"/api/2.0/mlflow-artifacts/presigned/{experiment_id}/test.txt"
    )
    response = requests.get(url=presigned_url, auth=(username2, password2))
    assert response.status_code == 403


@pytest.mark.parametrize(
    "client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            STATIC_PREFIX_ENV_VAR: "/mlflow",
        }
    ],
    indirect=True,
)
def test_presigned_download_authorization_required_with_static_prefix(client, monkeypatch):
    prefixed_tracking_uri = f"{client.tracking_uri}/mlflow"
    prefixed_client = MlflowClient(prefixed_tracking_uri)
    username1, password1 = create_user(prefixed_tracking_uri)
    username2, password2 = create_user(prefixed_tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = prefixed_client.create_experiment("prefixed-presigned-download-authz-test")

    response = requests.get(
        url=(
            client.tracking_uri
            + (
                f"/mlflow/api/2.0/mlflow-artifacts/presigned/"
                f"{experiment_id}/run-id/artifacts/model.pkl"
            )
        ),
        auth=(username2, password2),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_proxy_artifact_list_query_param_uses_experiment_permission(client, monkeypatch):
    # Regression test for https://github.com/mlflow/mlflow/issues/21201:
    # When default_permission is NO_PERMISSIONS, a user with explicit experiment permission
    # should be able to list artifacts via query parameter path (GET ?path=<experiment_id>/...).
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("proxy-artifact-list-query-param-test")

    # user1 has MANAGE on experiment — list via query param path should be allowed (HTTP 200)
    response = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow-artifacts/artifacts",
        params={"path": f"{experiment_id}/models/m-abc123/artifacts"},
        auth=(username1, password1),
    )
    assert response.status_code != 403

    # user2 has no permission on the experiment — expect 403
    response = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow-artifacts/artifacts",
        params={"path": f"{experiment_id}/models/m-abc123/artifacts"},
        auth=(username2, password2),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "fastapi_client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    ("list_path", "query_path_template"),
    [
        ("/api/2.0/mlflow-artifacts/artifacts", "{experiment_id}/models/m-abc123/artifacts"),
        ("/ajax-api/2.0/mlflow-artifacts/artifacts", "{experiment_id}/models/m-abc123/artifacts"),
        (
            "/api/2.0/mlflow-artifacts/artifacts",
            "workspaces/default/{experiment_id}/models/m-abc123/artifacts",
        ),
    ],
)
def test_proxy_artifact_list_query_param_uses_experiment_permission_on_fastapi_server(
    fastapi_client, monkeypatch, list_path, query_path_template
):
    # List-artifacts is still served by Flask on the FastAPI server, so this
    # exercises the fallback auth path rather than the native FastAPI router.
    username1, password1 = create_user(fastapi_client.tracking_uri)
    username2, password2 = create_user(fastapi_client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = fastapi_client.create_experiment(
            "proxy-artifact-list-query-param-test-fastapi"
        )

    query_path = query_path_template.format(experiment_id=experiment_id)
    response = requests.get(
        url=fastapi_client.tracking_uri + list_path,
        params={"path": query_path},
        auth=(username1, password1),
    )
    assert response.status_code == 200

    response = requests.get(
        url=fastapi_client.tracking_uri + list_path,
        params={"path": query_path},
        auth=(username2, password2),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "fastapi_client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
            STATIC_PREFIX_ENV_VAR: "/mlflow",
        }
    ],
    indirect=True,
)
def test_native_proxy_artifact_routes_enforce_permissions_under_static_prefix(
    fastapi_client, monkeypatch
):
    base = fastapi_client.tracking_uri + "/mlflow"
    owner, owner_pw = create_user(base)
    other, other_pw = create_user(base)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = MlflowClient(base).create_experiment("prefixed-native-artifact-auth")

    url = f"{base}/api/2.0/mlflow-artifacts/artifacts/{experiment_id}/run-id/artifacts/f.bin"
    assert requests.put(url, data=b"payload").status_code == 401
    assert requests.put(url, data=b"payload", auth=(other, other_pw)).status_code == 403
    assert requests.put(url, data=b"payload", auth=(owner, owner_pw)).status_code == 200

    assert requests.get(url, auth=(other, other_pw)).status_code == 403
    resp = requests.get(url, auth=(owner, owner_pw))
    assert resp.status_code == 200
    assert resp.content == b"payload"


@pytest.mark.parametrize("mpu_action", ["create", "complete", "abort"])
def test_mpu_authorization_required(client, monkeypatch, mpu_action):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment(f"mpu-authz-test-{mpu_action}")

    # user2 has no permission on user1's experiment — expect 403
    response = requests.post(
        url=(
            client.tracking_uri
            + f"/api/2.0/mlflow-artifacts/mpu/{mpu_action}/{experiment_id}/artifacts/model"
        ),
        json={"path": "python_model.pkl", "num_parts": 1},
        auth=(username2, password2),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_presigned_download_url_authorization_required(client, monkeypatch):
    # Minting a presigned download URL grants direct read access to a run's artifacts,
    # so it must enforce the same per-run READ permission as the proxied download paths.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("presigned-download-authz-test")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id

    # user2 has no permission on user1's experiment — the auth layer must reject with
    # 403 before the handler runs (without the validator this reaches the handler and
    # returns a handler-level status such as 501 for the local artifact repository).
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-download-url",
        json={"run_id": run_id, "path": "model.pkl"},
        auth=(username2, password2),
    )
    assert response.status_code == 403

    # user1 (creator, MANAGE on the experiment) passes the auth layer; the request
    # reaches the handler, which rejects the local (file://) artifact repo with 501.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-download-url",
        json={"run_id": run_id, "path": "model.pkl"},
        auth=(username1, password1),
    )
    assert response.status_code == 501


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_presigned_upload_url_logged_model_authorization_required(client, monkeypatch):
    # Logged-model-scoped mints dispatch on model_id; permission is inherited from
    # the owning experiment, so a user without experiment permission must get 403.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("presigned-upload-model-authz-test")
        logged_model = client.create_logged_model(experiment_id)
        model_id = logged_model.model_id

    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"model_id": model_id, "path": "model.pkl"},
        auth=(username2, password2),
    )
    assert response.status_code == 403

    # The owner passes the auth layer and reaches the handler, which rejects the
    # local (file://) logged-model artifact location with 501.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"model_id": model_id, "path": "model.pkl"},
        auth=(username1, password1),
    )
    assert response.status_code == 501


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("scope", ["run", "model"])
def test_presigned_upload_url_authorizes_camel_case_field_aliases(client, monkeypatch, scope):
    # The handler parses the body through the proto, which accepts the canonical
    # camelCase aliases `runId` / `modelId`. The validator must resolve permissions
    # from the same parsed IDs — reading only the raw snake_case keys would let a
    # camelCase request slip past the exactly-one check (400) or the permission
    # lookup instead of being denied with 403.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)
    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment(f"presigned-upload-camel-{scope}-authz-test")
        if scope == "run":
            body = {"runId": client.create_run(experiment_id).info.run_id, "path": "model.pkl"}
        else:
            body = {"modelId": client.create_logged_model(experiment_id).model_id, "path": "a.pkl"}
    # user2 has no permission on user1's experiment: camelCase must still be denied.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json=body,
        auth=(username2, password2),
    )
    assert response.status_code == 403
    # The owner passes auth and reaches the handler (local file:// store -> 501).
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json=body,
        auth=(username1, password1),
    )
    assert response.status_code == 501
    # Mixed-case both-IDs request must still hit the exactly-one 400, not 403/404.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={**body, ("modelId" if scope == "run" else "runId"): "other"},
        auth=(username2, password2),
    )
    assert response.status_code == 400
    assert "Exactly one of run_id and model_id" in response.text


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_presigned_upload_url_exactly_one_scope_enforced_before_authorization(client, monkeypatch):
    # The auth validator runs before the handler, so it must enforce the
    # exactly-one-of run_id / model_id contract itself: a malformed request
    # carrying both IDs (or neither) must get the documented 400 even from a
    # user without any permission — not a 403/404 leaked by resolving either
    # resource's permission first.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("presigned-upload-xor-authz-test")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        logged_model = client.create_logged_model(experiment_id)
        model_id = logged_model.model_id

    # user2 has no permission on user1's experiment; both IDs → 400, not 403.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"run_id": run_id, "model_id": model_id, "path": "model.pkl"},
        auth=(username2, password2),
    )
    assert response.status_code == 400
    assert "Exactly one of run_id and model_id" in response.text

    # A nonexistent model id must not leak existence via 404 either.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"run_id": run_id, "model_id": "m-nonexistent", "path": "model.pkl"},
        auth=(username2, password2),
    )
    assert response.status_code == 400

    # Neither ID → 400 with the same message.
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"path": "model.pkl"},
        auth=(username2, password2),
    )
    assert response.status_code == 400
    assert "Exactly one of run_id and model_id" in response.text


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("mpu_action", ["create", "complete", "abort"])
def test_mpu_authorization_required_via_flask_fallback_on_fastapi_server(
    fastapi_client, monkeypatch, mpu_action
):
    username1, password1 = create_user(fastapi_client.tracking_uri)
    username2, password2 = create_user(fastapi_client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = fastapi_client.create_experiment(f"mpu-authz-fastapi-{mpu_action}")

    # MPU routes are still handled by Flask on the FastAPI server, so both
    # assertions here exercise the Flask fallback auth path.
    response = requests.post(
        url=(
            fastapi_client.tracking_uri
            + f"/api/2.0/mlflow-artifacts/mpu/{mpu_action}/{experiment_id}/artifacts/model"
        ),
        json={"path": "python_model.pkl", "num_parts": 1},
        auth=(username2, password2),
    )
    assert response.status_code == 403

    # If middleware failed to parse the experiment id, owner would also get 403
    # from default_permission=NO_PERMISSIONS.
    response = requests.post(
        url=(
            fastapi_client.tracking_uri
            + f"/api/2.0/mlflow-artifacts/mpu/{mpu_action}/{experiment_id}/artifacts/model"
        ),
        json={"path": "python_model.pkl", "num_parts": 1},
        auth=(username1, password1),
    )
    assert response.status_code != 403


def _mlflow_search_experiments_rest(base_uri, headers):
    response = requests.post(
        f"{base_uri}/api/2.0/mlflow/experiments/search",
        headers=headers,
        json={
            "max_results": 100,
        },
    )
    response.raise_for_status()
    return response


def _mlflow_create_user_rest(base_uri, headers):
    username = random_str()
    password = random_str()
    response = requests.post(
        f"{base_uri}/api/2.0/mlflow/users/create",
        headers=headers,
        json={
            "username": username,
            "password": password,
        },
    )
    response.raise_for_status()
    return username, password


@pytest.mark.parametrize(
    "client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/jwt_auth.ini",
            "PYTHONPATH": str(Path.cwd() / "examples" / "jwt_auth"),
        }
    ],
    indirect=True,
)
def test_authenticate_jwt(client):
    # unauthenticated
    with pytest.raises(requests.HTTPError, match=r"401 Client Error: UNAUTHORIZED") as e:
        _mlflow_search_experiments_rest(client.tracking_uri, {})
    assert e.value.response.status_code == 401  # Unauthorized

    # authenticated
    # we need to use jwt to authenticate as admin so that we can create a new user
    bearer_token = jwt.encode({"username": ADMIN_USERNAME}, "secret", algorithm="HS256")
    headers = {"Authorization": f"Bearer {bearer_token}"}
    username, password = _mlflow_create_user_rest(client.tracking_uri, headers)

    # authenticate with the newly created user
    headers = {
        "Authorization": f"Bearer {jwt.encode({'username': username}, 'secret', algorithm='HS256')}"
    }
    _mlflow_search_experiments_rest(client.tracking_uri, headers)

    # invalid token
    bearer_token = jwt.encode({"username": username}, "invalid", algorithm="HS256")
    headers = {"Authorization": f"Bearer {bearer_token}"}
    with pytest.raises(requests.HTTPError, match=r"401 Client Error: UNAUTHORIZED") as e:
        _mlflow_search_experiments_rest(client.tracking_uri, headers)
    assert e.value.response.status_code == 401  # Unauthorized


@pytest.fixture
def jwt_fastapi_artifact_client(tmp_path):
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]
    artifact_dest = str(tmp_path / "jwt_artifacts")
    extra_env = _isolate_auth_config({"MLFLOW_AUTH_CONFIG_PATH": "fixtures/jwt_auth.ini"}, tmp_path)
    extra_env[MLFLOW_FLASK_SERVER_SECRET_KEY.name] = "my-secret-key"
    extra_env["_MLFLOW_SGI_NAME"] = "uvicorn"
    extra_env["PYTHONPATH"] = str(Path.cwd() / "examples" / "jwt_auth")
    extra_env["_MLFLOW_SERVER_SERVE_ARTIFACTS"] = "true"
    extra_env["_MLFLOW_SERVER_ARTIFACT_DESTINATION"] = artifact_dest

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="fastapi",
    ) as url:
        yield MlflowClient(url)


def _write_counting_custom_auth_setup(tmp_path: Path):
    counter_path = tmp_path / "auth_count.txt"
    counter_path.write_text("0")
    (tmp_path / "counting_auth.py").write_text(
        "from pathlib import Path\n"
        "from werkzeug.datastructures import Authorization\n\n"
        f"_COUNTER_PATH = Path({str(counter_path)!r})\n\n"
        "def authenticate_request():\n"
        "    _COUNTER_PATH.write_text(str(int(_COUNTER_PATH.read_text()) + 1))\n"
        f'    return Authorization("basic", {{"username": {ADMIN_USERNAME!r}}})\n'
    )
    config_path = tmp_path / "counting_auth.ini"
    config_path.write_text(
        "[mlflow]\n"
        "default_permission = READ\n"
        f"database_uri = sqlite:///{tmp_path / 'basic_auth.db'}\n"
        f"admin_username = {ADMIN_USERNAME}\n"
        f"admin_password = {ADMIN_PASSWORD}\n"
        "authorization_function = counting_auth:authenticate_request\n"
        "grant_default_workspace_access = false\n"
    )
    return counter_path, {
        "MLFLOW_AUTH_CONFIG_PATH": str(config_path),
        MLFLOW_FLASK_SERVER_SECRET_KEY.name: "my-secret-key",
        "PYTHONPATH": str(tmp_path),
        "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        "_MLFLOW_SERVER_ARTIFACT_DESTINATION": str(tmp_path / "served_artifacts"),
    }


@pytest.fixture
def counting_custom_auth_fastapi_client(tmp_path):
    tmp_path = tmp_path / "fastapi"
    tmp_path.mkdir()
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]
    counter_path, extra_env = _write_counting_custom_auth_setup(tmp_path)
    extra_env["_MLFLOW_SGI_NAME"] = "uvicorn"

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="fastapi",
    ) as url:
        yield MlflowClient(url), counter_path


@pytest.fixture
def counting_custom_auth_flask_client(tmp_path):
    tmp_path = tmp_path / "flask"
    tmp_path.mkdir()
    path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + path[len("file://") :]
    counter_path, extra_env = _write_counting_custom_auth_setup(tmp_path)

    with _init_server(
        backend_uri=backend_uri,
        root_artifact_uri=tmp_path.joinpath("artifacts").as_uri(),
        extra_env=extra_env,
        app="mlflow.server.auth:create_app",
        server_type="flask",
    ) as url:
        yield MlflowClient(url), counter_path


def _count_custom_auth_calls_for_artifact_list(client, counter_path):
    experiment_id = client.create_experiment(f"counting-auth-fallback-{random_str()}")
    counter_path.write_text("0")
    response = requests.get(
        f"{client.tracking_uri}/api/2.0/mlflow-artifacts/artifacts",
        params={"path": f"{experiment_id}/models/m-abc123/artifacts"},
    )
    return response, int(counter_path.read_text())


def test_custom_auth_flask_fallback_artifact_list_matches_flask_auth_count_on_fastapi_server(
    counting_custom_auth_flask_client,
    counting_custom_auth_fastapi_client,
):
    flask_client, flask_counter_path = counting_custom_auth_flask_client
    fastapi_client, fastapi_counter_path = counting_custom_auth_fastapi_client

    flask_response, flask_count = _count_custom_auth_calls_for_artifact_list(
        flask_client, flask_counter_path
    )
    fastapi_response, fastapi_count = _count_custom_auth_calls_for_artifact_list(
        fastapi_client, fastapi_counter_path
    )

    assert flask_response.status_code == 200
    assert fastapi_response.status_code == 200
    assert fastapi_count == flask_count


def test_custom_auth_artifact_upload_download_fastapi(jwt_fastapi_artifact_client):
    client = jwt_fastapi_artifact_client
    admin_token = jwt.encode({"username": ADMIN_USERNAME}, "secret", algorithm="HS256")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Create experiment as admin
    response = requests.post(
        f"{client.tracking_uri}/api/2.0/mlflow/experiments/create",
        headers=admin_headers,
        json={"name": "jwt-artifact-e2e"},
    )
    response.raise_for_status()
    experiment_id = response.json()["experiment_id"]

    artifact_path = f"{experiment_id}/run-id/artifacts/model.pkl"
    artifact_url = f"{client.tracking_uri}/api/2.0/mlflow-artifacts/artifacts/{artifact_path}"
    payload = b"trained model weights v1"

    # Upload artifact with valid JWT (admin has full access)
    put_resp = requests.put(artifact_url, data=payload, headers=admin_headers)
    assert put_resp.status_code == 200, f"Upload failed: {put_resp.status_code} {put_resp.text}"

    # Download artifact with valid JWT
    get_resp = requests.get(artifact_url, headers=admin_headers)
    assert get_resp.status_code == 200, f"Download failed: {get_resp.status_code} {get_resp.text}"
    assert get_resp.content == payload

    # Verify non-admin user with valid JWT can also access (admins grant global read)
    username, _ = _mlflow_create_user_rest(client.tracking_uri, admin_headers)
    user_token = jwt.encode({"username": username}, "secret", algorithm="HS256")
    user_headers = {"Authorization": f"Bearer {user_token}"}

    get_resp = requests.get(artifact_url, headers=user_headers)
    assert get_resp.status_code in (200, 403)  # depends on default_permission


def test_custom_auth_artifact_rejects_invalid_token_fastapi(jwt_fastapi_artifact_client):
    client = jwt_fastapi_artifact_client
    base = f"{client.tracking_uri}/api/2.0/mlflow-artifacts/artifacts"
    artifact_url = f"{base}/1/run-id/artifacts/model.pkl"

    # No auth header → 401
    resp = requests.get(artifact_url)
    assert resp.status_code == 401

    # Invalid JWT secret → 401
    bad_token = jwt.encode({"username": "admin"}, "wrong-secret", algorithm="HS256")
    resp = requests.get(artifact_url, headers={"Authorization": f"Bearer {bad_token}"})
    assert resp.status_code == 401

    # Malformed header → 401
    resp = requests.get(artifact_url, headers={"Authorization": "NotBearer xyz"})
    assert resp.status_code == 401


def test_custom_auth_artifact_denies_unauthorized_user_fastapi(jwt_fastapi_artifact_client):
    client = jwt_fastapi_artifact_client
    admin_token = jwt.encode({"username": ADMIN_USERNAME}, "secret", algorithm="HS256")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    # Create two users
    user1, _ = _mlflow_create_user_rest(client.tracking_uri, admin_headers)
    user2, _ = _mlflow_create_user_rest(client.tracking_uri, admin_headers)
    user1_token = jwt.encode({"username": user1}, "secret", algorithm="HS256")
    user2_token = jwt.encode({"username": user2}, "secret", algorithm="HS256")
    user1_headers = {"Authorization": f"Bearer {user1_token}"}
    user2_headers = {"Authorization": f"Bearer {user2_token}"}

    # Create experiment as admin, grant EDIT to user1 only via roles API with JWT
    response = requests.post(
        f"{client.tracking_uri}/api/2.0/mlflow/experiments/create",
        headers=admin_headers,
        json={"name": "jwt-artifact-authz-e2e"},
    )
    response.raise_for_status()
    experiment_id = response.json()["experiment_id"]

    role_name = f"_test_jwt_{random_str()}"
    resp = requests.post(
        f"{client.tracking_uri}/api/3.0/mlflow/roles/create",
        headers=admin_headers,
        json={"name": role_name, "workspace": "default"},
    )
    resp.raise_for_status()
    role_id = resp.json()["role"]["id"]

    resp = requests.post(
        f"{client.tracking_uri}/api/3.0/mlflow/roles/permissions/add",
        headers=admin_headers,
        json={
            "role_id": role_id,
            "resource_type": "experiment",
            "resource_pattern": experiment_id,
            "permission": "EDIT",
        },
    )
    resp.raise_for_status()

    resp = requests.post(
        f"{client.tracking_uri}/api/3.0/mlflow/roles/assign",
        headers=admin_headers,
        json={"username": user1, "role_id": role_id},
    )
    resp.raise_for_status()

    artifact_path = f"{experiment_id}/run-id/artifacts/secret.bin"
    artifact_url = f"{client.tracking_uri}/api/2.0/mlflow-artifacts/artifacts/{artifact_path}"

    # user1 can upload
    put_resp = requests.put(artifact_url, data=b"secret data", headers=user1_headers)
    assert put_resp.status_code == 200

    # user2 cannot upload (no permission on this experiment)
    put_resp = requests.put(artifact_url, data=b"hacked", headers=user2_headers)
    assert put_resp.status_code == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_search_experiments(client, monkeypatch):
    """
    Use user1 to create 10 experiments, grant READ permission to user2 on
    experiments [0, 3, 4, 5, 6, 8]. Test whether user2 can search only the
    readable experiments, both paged and un-paged.

    Runs against ``default_permission=NO_PERMISSIONS`` so experiments without
    an explicit READ grant are hidden from user2; the simplified model no
    longer accepts ``NO_PERMISSIONS`` as a per-resource grant.
    """
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 3, 4, 5, 6, 8]

    with User(username1, password1, monkeypatch):
        for i in range(10):
            experiment_id = client.create_experiment(f"exp{i}")
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "experiment",
                    experiment_id,
                    "READ",
                )

    # test un-paged search
    with User(username1, password1, monkeypatch):
        experiments = client.search_experiments(
            max_results=100,
            filter_string="name LIKE 'exp%'",
            order_by=["name ASC"],
        )
        names = sorted([exp.name for exp in experiments])
        assert names == [f"exp{i}" for i in range(10)]

    with User(username2, password2, monkeypatch):
        experiments = client.search_experiments(
            max_results=100,
            filter_string="name LIKE 'exp%'",
            order_by=["name ASC"],
        )
        names = sorted([exp.name for exp in experiments])
        assert names == [f"exp{i}" for i in readable]

    # test paged search
    with User(username1, password1, monkeypatch):
        page_token = ""
        experiments = []
        while True:
            res = client.search_experiments(
                max_results=4,
                filter_string="name LIKE 'exp%'",
                order_by=["name ASC"],
                page_token=page_token,
            )
            experiments.extend(res)
            page_token = res.token
            if not page_token:
                break

        names = sorted([exp.name for exp in experiments])
        assert names == [f"exp{i}" for i in range(10)]

    with User(username2, password2, monkeypatch):
        page_token = ""
        experiments = []
        while True:
            res = client.search_experiments(
                max_results=4,
                filter_string="name LIKE 'exp%'",
                order_by=["name ASC"],
                page_token=page_token,
            )
            experiments.extend(res)
            page_token = res.token
            if not page_token:
                break

        names = sorted([exp.name for exp in experiments])
        assert names == [f"exp{i}" for i in readable]


@pytest.mark.parametrize("is_admin", [False, True])
@pytest.mark.parametrize("tags", [[], [{"key": "mlflow.prompt.is_prompt", "value": "true"}]])
def test_wildcard_registered_model_name_is_rejected(client, tags, is_admin):
    auth = (ADMIN_USERNAME, ADMIN_PASSWORD) if is_admin else create_user(client.tracking_uri)
    base = f"{client.tracking_uri}/api/2.0/mlflow/registered-models"

    response = requests.post(f"{base}/create", json={"name": "*", "tags": tags}, auth=auth)
    assert response.status_code == 400
    assert "reserved for wildcard" in response.json()["message"]

    name = f"model-{uuid.uuid4().hex}"
    response = requests.post(f"{base}/create", json={"name": name, "tags": tags}, auth=auth)
    assert response.status_code == 200
    response = requests.post(f"{base}/rename", json={"name": name, "new_name": "*"}, auth=auth)
    assert response.status_code == 400
    assert "reserved for wildcard" in response.json()["message"]
    response = requests.get(f"{base}/get", params={"name": name}, auth=auth)
    assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_search_registered_models(client, monkeypatch):
    """
    Use user1 to create 10 registered_models, grant READ permission to user2
    on registered_models [0, 3, 4, 5, 6, 8]. Test whether user2 can search
    only the readable models, both paged and un-paged.

    Runs against ``default_permission=NO_PERMISSIONS`` so models without an
    explicit READ grant are hidden from user2.
    """
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 3, 4, 5, 6, 8]

    with User(username1, password1, monkeypatch):
        for i in range(10):
            rm = client.create_registered_model(f"rm{i}")
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "registered_model",
                    rm.name,
                    "READ",
                )

    # test un-paged search
    with User(username1, password1, monkeypatch):
        registered_models = client.search_registered_models(
            max_results=100,
            filter_string="name LIKE 'rm%'",
            order_by=["name ASC"],
        )
        names = sorted([rm.name for rm in registered_models])
        assert names == [f"rm{i}" for i in range(10)]

    with User(username2, password2, monkeypatch):
        registered_models = client.search_registered_models(
            max_results=100,
            filter_string="name LIKE 'rm%'",
            order_by=["name ASC"],
        )
        names = sorted([rm.name for rm in registered_models])
        assert names == [f"rm{i}" for i in readable]

    # test paged search
    with User(username1, password1, monkeypatch):
        page_token = ""
        registered_models = []
        while True:
            res = client.search_registered_models(
                max_results=4,
                filter_string="name LIKE 'rm%'",
                order_by=["name ASC"],
                page_token=page_token,
            )
            registered_models.extend(res)
            page_token = res.token
            if not page_token:
                break

        names = sorted([rm.name for rm in registered_models])
        assert names == [f"rm{i}" for i in range(10)]

    with User(username2, password2, monkeypatch):
        page_token = ""
        registered_models = []
        while True:
            res = client.search_registered_models(
                max_results=4,
                filter_string="name LIKE 'rm%'",
                order_by=["name ASC"],
                page_token=page_token,
            )
            registered_models.extend(res)
            page_token = res.token
            if not page_token:
                break

        names = sorted([rm.name for rm in registered_models])
        assert names == [f"rm{i}" for i in readable]


def test_search_model_versions_run_filter_honors_the_run_tier(client, monkeypatch):
    """A `run_id` filter is a membership oracle that row redaction cannot close.

    `filter_search_model_versions` strips `run_id`/`run_link` from the rows it returns, so filtering
    ON `run_id` still confirms which versions a denied run produced. This asserts the gate is WIRED,
    which a direct call to the validator cannot show.
    """
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("mv_run_filter_exp")
        run_id = client.create_run(experiment_id).info.run_id
        rm = client.create_registered_model("mv_run_filter_model")
        client.create_model_version(rm.name, f"runs:/{run_id}/model", run_id=run_id)
        # Before the DENY the filter works and the row comes back.
        assert client.search_model_versions(filter_string=f"run_id = '{run_id}'")
    grant_role_permission(client.tracking_uri, owner, "run", "*", "DENY")
    with User(owner, owner_pw, monkeypatch):
        # Selecting on the denied tier is refused...
        for filter_string in (f"run_id = '{run_id}'", f"run_id IN ('{run_id}')"):
            with pytest.raises(MlflowException, match=r"(?i)permission|denied"):
                client.search_model_versions(filter_string=filter_string)
        # ...while a filter that names no run is untouched, and its rows are still redacted.
        versions = client.search_model_versions(filter_string="name = 'mv_run_filter_model'")
        assert [mv.name for mv in versions] == ["mv_run_filter_model"]
        assert not versions[0].run_id


def test_search_logged_models_source_run_filter_honors_the_run_tier(client, monkeypatch):
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("lm_run_filter_exp")
        run_id = client.create_run(experiment_id).info.run_id
        client.create_logged_model(experiment_id=experiment_id, name="lm_run_filter_model")
        # Before the DENY the selector is accepted.
        client.search_logged_models(
            experiment_ids=[experiment_id], filter_string=f"source_run_id = '{run_id}'"
        )
    grant_role_permission(client.tracking_uri, owner, "run", "*", "DENY")
    with User(owner, owner_pw, monkeypatch):
        with pytest.raises(MlflowException, match=r"(?i)permission|denied"):
            client.search_logged_models(
                experiment_ids=[experiment_id], filter_string=f"source_run_id = '{run_id}'"
            )
        # A filter naming no run is untouched.
        assert client.search_logged_models(
            experiment_ids=[experiment_id], filter_string="name = 'lm_run_filter_model'"
        )


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_model_searches_accept_readable_multiline_names(client, monkeypatch):
    owner, owner_password = create_user(client.tracking_uri)
    reader, reader_password = create_user(client.tracking_uri)
    readable_names = ["plain-model", "model\nwith-newline", "model\rwith-carriage-return"]
    with User(owner, owner_password, monkeypatch):
        experiment_id = client.create_experiment("multiline-model-search")
        run = client.create_run(experiment_id)
        for name in [*readable_names, "hidden-model"]:
            client.create_registered_model(name)
            client.create_model_version(
                name, f"runs:/{run.info.run_id}/model", run_id=run.info.run_id
            )
    for name in readable_names:
        grant_role_permission(client.tracking_uri, reader, "registered_model", name, "READ")

    with User(reader, reader_password, monkeypatch):
        assert sorted(model.name for model in client.search_registered_models()) == sorted(
            readable_names
        )
        assert sorted(version.name for version in client.search_model_versions()) == sorted(
            readable_names
        )
        assert [
            model.name
            for model in client.search_registered_models(filter_string="name = 'plain-model'")
        ] == ["plain-model"]
        assert [
            version.name
            for version in client.search_model_versions(filter_string="name = 'plain-model'")
        ] == ["plain-model"]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_search_model_versions(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 2, 4]

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("mv_test_exp")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        for i in range(5):
            rm = client.create_registered_model(f"mv_model{i}")
            client.create_model_version(rm.name, f"runs:/{run_id}/model", run_id=run_id)
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "registered_model",
                    rm.name,
                    "READ",
                )

    # user1 (owner) sees all model versions
    with User(username1, password1, monkeypatch):
        versions = client.search_model_versions(filter_string="name LIKE 'mv_model%'")
        names = sorted({mv.name for mv in versions})
        assert names == [f"mv_model{i}" for i in range(5)]

    # user2 only sees model versions for readable models
    with User(username2, password2, monkeypatch):
        versions = client.search_model_versions(filter_string="name LIKE 'mv_model%'")
        names = sorted({mv.name for mv in versions})
        assert names == [f"mv_model{i}" for i in readable]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_search_model_versions(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 2, 4]

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("gql_mv_test_exp")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        for i in range(5):
            rm = client.create_registered_model(f"gql_mv_model{i}")
            client.create_model_version(rm.name, f"runs:/{run_id}/model", run_id=run_id)
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "registered_model",
                    rm.name,
                    "READ",
                )

    query = """
    query SearchModelVersions($input: MlflowSearchModelVersionsInput){
      mlflowSearchModelVersions(input: $input){
        modelVersions { name version }
      }
    }
    """
    variables = {"input": {"filter": "name LIKE 'gql_mv_model%'"}}

    # user1 (owner) sees all via GraphQL
    resp = requests.post(
        f"{client.tracking_uri}/graphql",
        json={"query": query, "variables": variables},
        auth=(username1, password1),
    )
    resp.raise_for_status()
    payload = resp.json()
    assert payload.get("errors") in (None, [])
    names = sorted({
        mv["name"] for mv in payload["data"]["mlflowSearchModelVersions"]["modelVersions"]
    })
    assert names == [f"gql_mv_model{i}" for i in range(5)]

    # user2 only sees versions for readable models via GraphQL
    resp = requests.post(
        f"{client.tracking_uri}/graphql",
        json={"query": query, "variables": variables},
        auth=(username2, password2),
    )
    resp.raise_for_status()
    payload = resp.json()
    assert payload.get("errors") in (None, [])
    names = sorted({
        mv["name"] for mv in payload["data"]["mlflowSearchModelVersions"]["modelVersions"]
    })
    assert names == [f"gql_mv_model{i}" for i in readable]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_search_model_versions_judges_prompts_by_prompt_grants(client, monkeypatch):
    owner, owner_password = create_user(client.tracking_uri)
    prompt_reader, prompt_reader_password = create_user(client.tracking_uri)
    model_reader, model_reader_password = create_user(client.tracking_uri)
    prompt_name = f"gql_prompt_{random_str()}"

    with User(owner, owner_password, monkeypatch):
        client.register_prompt(prompt_name, "Hello, {{name}}!")

    grant_role_permission(client.tracking_uri, prompt_reader, "prompt", prompt_name, "READ")
    grant_role_permission(client.tracking_uri, model_reader, "registered_model", "*", "READ")

    query = """
    query SearchModelVersions($input: MlflowSearchModelVersionsInput){
      mlflowSearchModelVersions(input: $input){
        modelVersions { name version }
      }
    }
    """
    variables = {
        "input": {"filter": f"tags.`mlflow.prompt.is_prompt` = 'true' AND name = '{prompt_name}'"}
    }

    def visible_names(auth):
        response = _graphql_query(client.tracking_uri, query, variables=variables, auth=auth)
        response.raise_for_status()
        payload = response.json()
        assert payload.get("errors") in (None, [])
        return [mv["name"] for mv in payload["data"]["mlflowSearchModelVersions"]["modelVersions"]]

    # A prompt grant is what makes a prompt version readable, as on the REST search path.
    assert visible_names((prompt_reader, prompt_reader_password)) == [prompt_name]
    # A registered-model grant, even a wildcard, does not reach into the prompt namespace.
    assert visible_names((model_reader, model_reader_password)) == []


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_nested_run_model_versions_filtered_by_model_permission(client, monkeypatch):
    """
    Regression test for GHSA-f253-vggg-rwh8: the nested run.modelVersions field must
    apply the same per-model READ filter as the top-level mlflowSearchModelVersions query.
    """
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 2, 4]

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("gql_nested_mv_test_exp")
        run_id = client.create_run(experiment_id).info.run_id
        for i in range(5):
            rm = client.create_registered_model(f"gql_nested_mv_model{i}")
            client.create_model_version(rm.name, f"runs:/{run_id}/model", run_id=run_id)
            if i in readable:
                grant_role_permission(
                    client.tracking_uri, username2, "registered_model", rm.name, "READ"
                )

    # user2 can read the experiment (and thus the run) but only some of the models
    grant_role_permission(client.tracking_uri, username2, "experiment", experiment_id, "READ")

    get_run_query = """
    query($runId: String!) {
      mlflowGetRun(input: {runId: $runId}) {
        run { modelVersions { name version } }
      }
    }
    """
    search_runs_query = """
    query($experimentIds: [String]!) {
      mlflowSearchRuns(input: {experimentIds: $experimentIds}) {
        runs { modelVersions { name version } }
      }
    }
    """

    def nested_names(query, variables, auth):
        response = _graphql_query(client.tracking_uri, query, variables=variables, auth=auth)
        response.raise_for_status()
        payload = response.json()
        assert payload.get("errors") in (None, [])
        if "mlflowGetRun" in payload["data"]:
            model_versions = payload["data"]["mlflowGetRun"]["run"]["modelVersions"]
        else:
            runs = payload["data"]["mlflowSearchRuns"]["runs"]
            assert len(runs) == 1, runs
            model_versions = runs[0]["modelVersions"]
        return sorted(mv["name"] for mv in model_versions)

    get_run_vars = {"runId": run_id}
    search_runs_vars = {"experimentIds": [experiment_id]}

    # user1 (owner) sees every version through both nested paths
    assert nested_names(get_run_query, get_run_vars, (username1, password1)) == [
        f"gql_nested_mv_model{i}" for i in range(5)
    ]
    assert nested_names(search_runs_query, search_runs_vars, (username1, password1)) == [
        f"gql_nested_mv_model{i}" for i in range(5)
    ]

    # user2 only sees versions of models they can read, matching the top-level search
    assert nested_names(get_run_query, get_run_vars, (username2, password2)) == [
        f"gql_nested_mv_model{i}" for i in readable
    ]
    assert nested_names(search_runs_query, search_runs_vars, (username2, password2)) == [
        f"gql_nested_mv_model{i}" for i in readable
    ]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_create_model_version_requires_read_on_source_run(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch
):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("source-run-authz-exp")
        run = client.create_run(exp_id)
        run_id = run.info.run_id
        source = run.info.artifact_uri

    with User(username2, password2, monkeypatch):
        rm = client.create_registered_model("source-run-authz-model")

    # user2 owns the target model but has no read on user1's experiment/run:
    # anchoring a model version at user1's run artifact dir must be denied.
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": source, "run_id": run_id},
        auth=(username2, password2),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # grant user2 READ on user1's experiment; creation should now succeed.
    grant_role_permission(
        client.tracking_uri,
        username2,
        "experiment",
        exp_id,
        "READ",
    )

    with User(username2, password2, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/2.0/mlflow/model-versions/create",
            json_payload={"name": rm.name, "source": source, "run_id": run_id},
            auth=(username2, password2),
        )
        assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_create_model_version_requires_read_on_source_model(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch
):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("source-model-authz-exp")
        model = client.create_logged_model(experiment_id=exp_id)
        model_id = model.model_id
        source = model.artifact_location

    with User(username2, password2, monkeypatch):
        rm = client.create_registered_model("source-model-authz-model")

    # user2 owns the target model but has no read on the source logged model.
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": source, "model_id": model_id},
        auth=(username2, password2),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    grant_role_permission(
        client.tracking_uri,
        username2,
        "experiment",
        exp_id,
        "READ",
    )

    with User(username2, password2, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/2.0/mlflow/model-versions/create",
            json_payload={"name": rm.name, "source": source, "model_id": model_id},
            auth=(username2, password2),
        )
        assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("source_suffix", ["/1", "@champion", "/Production"])
def test_create_model_version_requires_read_on_source_registered_model(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, source_suffix: str
):
    owner, owner_password = create_user(client.tracking_uri)
    copier, copier_password = create_user(client.tracking_uri)

    with User(owner, owner_password, monkeypatch):
        exp_id = client.create_experiment("source-registered-model-authz-exp")
        run = client.create_run(exp_id)
        source_rm = client.create_registered_model("source-registered-model-authz-source")

    grant_role_permission(client.tracking_uri, owner, "experiment", exp_id, "READ")

    with User(owner, owner_password, monkeypatch):
        source_mv = client.create_model_version(
            source_rm.name, f"runs:/{run.info.run_id}/model", run_id=run.info.run_id
        )
        client.set_registered_model_alias(source_rm.name, "champion", source_mv.version)
        client.transition_model_version_stage(source_rm.name, source_mv.version, "Production")

    with User(copier, copier_password, monkeypatch):
        destination_rm = client.create_registered_model(
            f"source-registered-model-authz-destination-{random_str()}"
        )

    source = f"models:/{source_rm.name}{source_suffix}"
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={
            "name": destination_rm.name,
            "source": source,
            "run_id": run.info.run_id,
        },
        auth=(copier, copier_password),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    grant_role_permission(client.tracking_uri, copier, "registered_model", source_rm.name, "READ")

    if source_suffix == "/1":
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/2.0/mlflow/model-versions/create",
            json_payload={
                "name": destination_rm.name,
                "source": source,
                "run_id": run.info.run_id,
            },
            auth=(copier, copier_password),
        )
        assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_create_model_version_prompt_source_uses_prompt_permissions(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch
):
    owner, owner_password = create_user(client.tracking_uri)
    copier, copier_password = create_user(client.tracking_uri)
    prompt_name = f"source-prompt-authz-{random_str()}"

    with User(owner, owner_password, monkeypatch):
        prompt = client.register_prompt(prompt_name, "Hello, {{name}}!")

    with User(copier, copier_password, monkeypatch):
        destination_rm = client.create_registered_model(
            f"source-prompt-authz-destination-{random_str()}"
        )

    source = f"models:/{prompt_name}/{prompt.version}"
    grant_role_permission(client.tracking_uri, copier, "registered_model", prompt_name, "READ")
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": destination_rm.name, "source": source},
        auth=(copier, copier_password),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    grant_role_permission(client.tracking_uri, copier, "prompt", prompt_name, "READ")
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": destination_rm.name, "source": source},
        auth=(copier, copier_password),
    )
    assert response.status_code == 400
    assert "Prompt versions cannot be used as model version sources" in response.text


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_create_model_version_from_own_source_succeeds(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch
):
    username1, password1 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("own-source-authz-exp")
        run = client.create_run(exp_id)
        run_id = run.info.run_id
        rm = client.create_registered_model("own-source-authz-model")

    # Under no_permission_auth.ini the creator has no default read, so grant READ on the
    # source experiment explicitly — the create must succeed with the source-read guard active.
    grant_role_permission(client.tracking_uri, username1, "experiment", exp_id, "READ")

    with User(username1, password1, monkeypatch):
        mv = client.create_model_version(rm.name, f"{run.info.artifact_uri}/model", run_id=run_id)
        assert mv.name == rm.name


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("source_kind", ["run", "model"])
def test_create_model_version_rejects_source_from_different_readable_resource(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, source_kind: str
):
    username, password = create_user(client.tracking_uri)

    with User(username, password, monkeypatch):
        exp_id = client.create_experiment(
            f"mismatched-{source_kind}-source-exp",
            artifact_location=f"mlflow-artifacts:/mismatched-{source_kind}-source",
        )
        rm = client.create_registered_model(f"mismatched-{source_kind}-source-model")
        if source_kind == "run":
            declared = client.create_run(exp_id)
            other = client.create_run(exp_id)
            source_id = {"run_id": declared.info.run_id}
            source = other.info.artifact_uri
            matching_source = declared.info.artifact_uri
        else:
            declared = client.create_logged_model(experiment_id=exp_id)
            other = client.create_logged_model(experiment_id=exp_id)
            source_id = {"model_id": declared.model_id}
            source = other.artifact_location
            matching_source = declared.artifact_location

    grant_role_permission(client.tracking_uri, username, "experiment", exp_id, "READ")

    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": source, **source_id},
        auth=(username, password),
    )
    assert response.status_code == 400
    assert "must identify the resource that contains the source" in response.text

    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": matching_source, **source_id},
        auth=(username, password),
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("source_id_key", ["run_id", "runId", "model_id", "modelId"])
def test_create_model_version_empty_source_id_does_not_bypass(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, source_id_key: str
):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("empty-id-authz-exp")
        run = client.create_run(exp_id)
        source = run.info.artifact_uri

    with User(username2, password2, monkeypatch):
        rm = client.create_registered_model("empty-id-authz-model")

    # An explicitly-supplied empty source id must not skip the source-read guard: the
    # request is denied rather than slipping past as if the id were absent.
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": source, source_id_key: ""},
        auth=(username2, password2),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("source_id_key", ["run_id", "runId", "model_id", "modelId"])
def test_create_model_version_nonexistent_source_id_is_denied(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, source_id_key: str
):
    username, password = create_user(client.tracking_uri)

    with User(username, password, monkeypatch):
        rm = client.create_registered_model("missing-source-authz-model")

    # A nonexistent source id is denied with 403 rather than surfacing the store's 404, so
    # the response cannot be used to probe which run/model ids exist.
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload={"name": rm.name, "source": "s3://bucket/x", source_id_key: "missing"},
        auth=(username, password),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("source_kind", ["run", "model"])
def test_create_model_version_camelcase_alias_requires_read_on_source(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, source_kind: str
):
    # The handler parses the body through the proto, which also accepts the camelCase
    # `runId` / `modelId` aliases. The validator must authorize those aliases against the
    # same source the handler anchors the version to; otherwise a caller without READ on
    # the source could bind a version to it and read its artifacts via their own model.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment(f"alias-{source_kind}-authz-exp")
        if source_kind == "run":
            run = client.create_run(exp_id)
            source = run.info.artifact_uri
            alias_field = {"runId": run.info.run_id}
        else:
            model = client.create_logged_model(experiment_id=exp_id)
            source = model.artifact_location
            alias_field = {"modelId": model.model_id}

    with User(username2, password2, monkeypatch):
        rm = client.create_registered_model(f"alias-{source_kind}-authz-model")

    payload = {"name": rm.name, "source": source, **alias_field}
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload=payload,
        auth=(username2, password2),
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    grant_role_permission(client.tracking_uri, username2, "experiment", exp_id, "READ")

    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/2.0/mlflow/model-versions/create",
        json_payload=payload,
        auth=(username2, password2),
    )
    assert response.status_code == 200


@pytest.fixture
def metric_model_authz(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    # user2 (the actor) owns the run but has no permission on either model's experiment:
    # user1 owns model_id1's experiment and user3 owns model_id3's.
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)
    username3, password3 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id1 = client.create_experiment("metric-authz-model-exp-1")
        model_id1 = client.create_logged_model(experiment_id=exp_id1).model_id

    with User(username3, password3, monkeypatch):
        exp_id3 = client.create_experiment("metric-authz-model-exp-3")
        model_id3 = client.create_logged_model(experiment_id=exp_id3).model_id

    with User(username2, password2, monkeypatch):
        exp_id2 = client.create_experiment("metric-authz-run-exp")
        run_id = client.create_run(exp_id2).info.run_id

    return SimpleNamespace(
        tracking_uri=client.tracking_uri,
        user2=(username2, password2),
        exp_id1=exp_id1,
        model_id1=model_id1,
        model_id3=model_id3,
        run_id=run_id,
        timestamp=int(time.time() * 1000),
    )


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_log_metric_model_id_requires_update(metric_model_authz):
    # LogMetric can route a metric to a logged model via model_id; a user with UPDATE on
    # the run but not on the model_id's experiment must be denied.
    a = metric_model_authz

    # Unauthorized top-level model_id is denied.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_with_model",
            "value": 1.0,
            "timestamp": a.timestamp,
            "model_id": a.model_id1,
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # The camelCase `modelId` alias is covered too.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_with_camel_model",
            "value": 2.0,
            "timestamp": a.timestamp,
            "modelId": a.model_id1,
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # A nonexistent model_id returns a uniform 403, not a 404 existence oracle.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_bogus_model",
            "value": 13.0,
            "timestamp": a.timestamp,
            "model_id": "m-bogus-nonexistent-model-id",
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # No model_id: only run UPDATE is required, so it succeeds.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_no_model",
            "value": 7.0,
            "timestamp": a.timestamp,
        },
        auth=a.user2,
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize(
    ("route", "extra"),
    [("/api/2.0/mlflow/runs/log-inputs", {}), ("/api/2.0/mlflow/runs/outputs", {"step": 0})],
)
def test_log_inputs_outputs_model_id_requires_update(metric_model_authz, route, extra):
    """Both routes link logged models to a run via models[].model_id, so they need the same
    logged-model UPDATE the metric writers require. Gating on the run alone let a caller with
    UPDATE on their own run attach another user's logged models to it.
    """
    a = metric_model_authz

    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        route,
        json_payload={"run_id": a.run_id, "models": [{"model_id": a.model_id1, **extra}]},
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # The camelCase `modelId` alias is covered too, since the handler accepts it.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        route,
        json_payload={"run_id": a.run_id, "models": [{"modelId": a.model_id1, **extra}]},
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # A model in a third user's experiment is denied for the same reason.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        route,
        json_payload={"run_id": a.run_id, "models": [{"model_id": a.model_id3, **extra}]},
        auth=a.user2,
    )
    assert response.status_code == 403

    # With no models the run tier alone decides, so the actor -- who owns the run -- must NOT be
    # denied. Asserting "not 403" rather than a specific code because the two routes disagree on
    # the rest: log-inputs accepts a models-less body (200), while outputs requires models and
    # returns the handler's own 400. Either way authorization let it through, which is the point.
    models_absent = _send_rest_tracking_post_request(
        a.tracking_uri, route, json_payload={"run_id": a.run_id}, auth=a.user2
    )
    assert models_absent.status_code != 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_log_batch_model_id_requires_update(metric_model_authz):
    # LogBatch can route per-metric metrics to logged models via nested model_id; any
    # referenced model the caller lacks UPDATE on must deny the whole batch.
    a = metric_model_authz

    # Unauthorized nested model_id is denied.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {
                    "key": "batch_metric_with_model",
                    "value": 3.0,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id1,
                }
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # The camelCase `modelId` alias on a nested metric is covered too.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {
                    "key": "batch_metric_with_camel_model",
                    "value": 4.0,
                    "timestamp": a.timestamp,
                    "modelId": a.model_id1,
                }
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # A batch referencing a distinct unauthorized model is denied.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {
                    "key": "metric1",
                    "value": 5.0,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id1,
                },
                {
                    "key": "metric2",
                    "value": 6.0,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id3,
                },
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # No model_id on any metric: only run UPDATE is required, so it succeeds.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {"key": "batch_metric_1", "value": 8.0, "timestamp": a.timestamp},
                {"key": "batch_metric_2", "value": 9.0, "timestamp": a.timestamp},
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_log_metric_and_batch_model_id_allowed_after_grant(metric_model_authz):
    # After user2 is granted UPDATE on model_id1's experiment (but not model_id3's),
    # metrics targeting model_id1 succeed while model_id3 stays denied.
    a = metric_model_authz
    grant_role_permission(a.tracking_uri, a.user2[0], "experiment", a.exp_id1, "EDIT")

    # Authorized model_id via LogMetric succeeds.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_with_perm",
            "value": 10.0,
            "timestamp": a.timestamp,
            "model_id": a.model_id1,
        },
        auth=a.user2,
    )
    assert response.status_code == 200

    # Authorized model_id via LogBatch succeeds.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {
                    "key": "batch_metric_with_perm",
                    "value": 11.0,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id1,
                }
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 200

    # Mixed-permission batch: the authorized model is listed first, so the 403 proves
    # every distinct model_id is checked, not just the first one that passes.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-batch",
        json_payload={
            "run_id": a.run_id,
            "metrics": [
                {
                    "key": "batch_authorized_model",
                    "value": 11.5,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id1,
                },
                {
                    "key": "batch_unauthorized_model",
                    "value": 11.6,
                    "timestamp": a.timestamp,
                    "model_id": a.model_id3,
                },
            ],
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text

    # A model in a still-unauthorized experiment remains denied.
    response = _send_rest_tracking_post_request(
        a.tracking_uri,
        "/api/2.0/mlflow/runs/log-metric",
        json_payload={
            "run_id": a.run_id,
            "key": "metric_without_perm",
            "value": 12.0,
            "timestamp": a.timestamp,
            "model_id": a.model_id3,
        },
        auth=a.user2,
    )
    assert response.status_code == 403
    assert "Permission denied" in response.text


def _wait(url: str, timeout: int = 10) -> None:
    t = time.time()
    while time.time() - t < timeout:
        try:
            if requests.get(f"{url}/health").ok:
                return
        except requests.exceptions.ConnectionError:
            pass
        time.sleep(0.5)

    pytest.fail("Server did not start")


# flaky: auto-detected from CI re-runs; see the weekly flaky-test report
@pytest.mark.flaky(attempts=2)
def test_proxy_log_artifacts(monkeypatch, tmp_path):
    backend_uri = f"sqlite:///{tmp_path / 'sqlalchemy.db'}"
    port = get_safe_port()
    host = "localhost"
    env = _isolate_auth_config({MLFLOW_FLASK_SERVER_SECRET_KEY.name: "my-secret-key"}, tmp_path)
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlflow",
            "server",
            "--app-name",
            "basic-auth",
            "--backend-store-uri",
            backend_uri,
            "--host",
            host,
            "--port",
            str(port),
            "--workers",
            "1",
            "--gunicorn-opts",
            "--log-level debug",
        ],
        env=env,
    ) as prc:
        try:
            url = f"http://{host}:{port}"
            _wait(url)

            mlflow.set_tracking_uri(url)
            client = MlflowClient(url)
            tmp_file = tmp_path / "test.txt"
            tmp_file.touch()
            username1, password1 = create_user(url)
            with User(username1, password1, monkeypatch):
                exp_id = client.create_experiment("exp")
                run = client.create_run(exp_id)
                client.log_artifact(run.info.run_id, tmp_file)
                client.list_artifacts(run.info.run_id)

            username2, password2 = create_user(url)
            with User(username2, password2, monkeypatch):
                client.list_artifacts(run.info.run_id)
                with pytest.raises(requests.HTTPError, match="Permission denied"):
                    client.log_artifact(run.info.run_id, tmp_file)

                # Ensure that the regular expression captures an experiment ID correctly
                tmp_file_with_numbers = tmp_path / "123456.txt"
                tmp_file_with_numbers.touch()
                with pytest.raises(requests.HTTPError, match="Permission denied"):
                    client.log_artifact(run.info.run_id, tmp_file_with_numbers)
        finally:
            # Kill the server process to prevent `prc.wait()` (called when exiting the context
            # manager) from waiting forever.
            kill_process_tree(prc.pid)


def test_create_user_from_ui_fails_without_csrf_token(client):
    response = requests.post(
        client.tracking_uri + "/api/2.0/mlflow/users/create-ui",
        json={"username": "test", "password": "test"},
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert "The CSRF token is missing" in response.text


def test_create_user_ui(client):
    # needs to be a session as the CSRF protection will set some
    # cookies that need to be present for server side validation
    with requests.Session() as session:
        page = session.get(client.tracking_uri + "/signup", auth=(ADMIN_USERNAME, ADMIN_PASSWORD))

        csrf_regex = re.compile(r"name=\"csrf_token\" value=\"([\S]+)\"")
        match = csrf_regex.search(page.text)

        # assert that the CSRF token is sent in the form
        assert match is not None

        csrf_token = match.group(1)

        response = session.post(
            client.tracking_uri + "/api/2.0/mlflow/users/create-ui",
            data={
                "username": random_str(),
                "password": random_str(),
                "csrf_token": csrf_token,
            },
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )

        assert "Successfully signed up user" in response.text


def test_create_user_ui_as_workspace_admin(client):
    # Workspace admins may create users, so the sign-up form has to work end to end for them
    # too, not just open; a user without that grant is turned away before the form is read.
    ws_admin, ws_admin_password = create_user(client.tracking_uri)
    grant_role_permission(client.tracking_uri, ws_admin, "workspace", "*", "MANAGE")
    with requests.Session() as session:
        page = session.get(client.tracking_uri + "/signup", auth=(ws_admin, ws_admin_password))
        match = re.search(r"name=\"csrf_token\" value=\"([\S]+)\"", page.text)
        assert match is not None

        response = session.post(
            client.tracking_uri + "/api/2.0/mlflow/users/create-ui",
            data={"username": random_str(), "password": random_str(), "csrf_token": match.group(1)},
            auth=(ws_admin, ws_admin_password),
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert "Successfully signed up user" in response.text

    member, member_password = create_user(client.tracking_uri)
    response = requests.post(
        client.tracking_uri + "/api/2.0/mlflow/users/create-ui",
        data={"username": random_str(), "password": random_str()},
        auth=(member, member_password),
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 403


def test_logged_model(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    class Model(mlflow.pyfunc.PythonModel):
        def predict(self, context, model_input):
            return model_input

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("exp")
        model = client.create_logged_model(experiment_id=exp_id)
        client.finalize_logged_model(model_id=model.model_id, status=LoggedModelStatus.READY)
        client.set_logged_model_tags(model_id=model.model_id, tags={"key": "value"})
        client.delete_logged_model_tag(model_id=model.model_id, key="key")
        models = client.search_logged_models(experiment_ids=[exp_id])
        assert len(models) == 1

    with User(username2, password2, monkeypatch):
        loaded_model = client.get_logged_model(model.model_id)
        assert loaded_model.model_id == model.model_id

        models = client.search_logged_models(experiment_ids=[exp_id])
        assert len(models) == 1

        with pytest.raises(MlflowException, match="Permission denied"):
            client.finalize_logged_model(model_id=model.model_id, status=LoggedModelStatus.READY)
        with pytest.raises(MlflowException, match="Permission denied"):
            client.set_logged_model_tags(model_id=model.model_id, tags={"key": "value"})
        with pytest.raises(MlflowException, match="Permission denied"):
            client.delete_logged_model_tag(model_id=model.model_id, key="key")
        with pytest.raises(MlflowException, match="Permission denied"):
            client.delete_logged_model(model_id=model.model_id)


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_logged_model_artifact_authorization(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp_id = client.create_experiment("logged-model-artifact-authz-test")
        model = client.create_logged_model(experiment_id=exp_id)

    # user1 (owner) should be able to access the artifact endpoint (404 since no artifact
    # exists, but should NOT be 403)
    response = requests.get(
        url=(
            client.tracking_uri
            + f"/ajax-api/2.0/mlflow/logged-models/{model.model_id}/artifacts/files"
        ),
        params={"artifact_file_path": "test.txt"},
        auth=(username1, password1),
    )
    assert response.status_code != 403

    # user2 has no permission on the experiment — expect 403
    response = requests.get(
        url=(
            client.tracking_uri
            + f"/ajax-api/2.0/mlflow/logged-models/{model.model_id}/artifacts/files"
        ),
        params={"artifact_file_path": "test.txt"},
        auth=(username2, password2),
    )
    assert response.status_code == 403

    # Also verify the list-artifacts (directories) endpoint
    # user1 (owner) should be able to list artifacts
    response = requests.get(
        url=(
            client.tracking_uri
            + f"/api/2.0/mlflow/logged-models/{model.model_id}/artifacts/directories"
        ),
        auth=(username1, password1),
    )
    assert response.status_code != 403

    # user2 has no permission — expect 403
    response = requests.get(
        url=(
            client.tracking_uri
            + f"/api/2.0/mlflow/logged-models/{model.model_id}/artifacts/directories"
        ),
        auth=(username2, password2),
    )
    assert response.status_code == 403


def test_logged_model_artifact_validator_respects_static_prefix(
    monkeypatch: pytest.MonkeyPatch,
):
    base = "/mlflow/logged-models/<model_id>/artifacts/files"

    # Without prefix — should match the bare path
    pat_no_prefix = _re_compile_path(_get_ajax_path(base))
    assert pat_no_prefix.fullmatch("/ajax-api/2.0/mlflow/logged-models/abc123/artifacts/files")

    # With prefix — should match the prefixed path
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/custom-prefix")
    _re_compile_path.cache_clear()
    pat_with_prefix = _re_compile_path(_get_ajax_path(base))
    assert pat_with_prefix.fullmatch(
        "/custom-prefix/ajax-api/2.0/mlflow/logged-models/abc123/artifacts/files"
    )
    # bare path should NOT match the prefixed pattern
    assert not pat_with_prefix.fullmatch(
        "/ajax-api/2.0/mlflow/logged-models/abc123/artifacts/files"
    )

    _re_compile_path.cache_clear()


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_search_logged_models(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)
    readable = [0, 3, 4, 5, 6, 8]
    with User(username1, password1, monkeypatch):
        experiment_ids: list[str] = []
        for i in range(10):
            experiment_id = client.create_experiment(f"exp-{i}")
            experiment_ids.append(experiment_id)
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "experiment",
                    experiment_id,
                    "READ",
                )
            client.create_logged_model(experiment_id=experiment_id)

        models = client.search_logged_models(experiment_ids=experiment_ids)
        assert len(models) == 10

        # Pagination
        models = client.search_logged_models(experiment_ids=experiment_ids, max_results=2)
        assert len(models) == 2
        assert models.token is not None

        models = client.search_logged_models(
            experiment_ids=experiment_ids, max_results=2, page_token=models.token
        )
        assert len(models) == 2
        assert models.token is not None

        models = client.search_logged_models(experiment_ids=experiment_ids, page_token=models.token)
        assert len(models) == 6
        assert models.token is None

    with User(username2, password2, monkeypatch):
        models = client.search_logged_models(experiment_ids=experiment_ids)
        assert len(models) == len(readable)

        # Pagination
        models = client.search_logged_models(experiment_ids=experiment_ids, max_results=2)
        assert len(models) == 2
        assert models.token is not None

        models = client.search_logged_models(
            experiment_ids=experiment_ids, max_results=2, page_token=models.token
        )
        assert len(models) == 2
        assert models.token is not None

        models = client.search_logged_models(experiment_ids=experiment_ids, page_token=models.token)
        assert len(models) == 2
        assert models.token is None


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_search_runs(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    readable = [0, 2]

    with User(username1, password1, monkeypatch):
        experiment_ids: list[str] = []
        run_counts = [8, 10, 7]
        all_runs = {}

        for i in range(3):
            experiment_id = client.create_experiment(f"exp-{i}")
            experiment_ids.append(experiment_id)
            if i in readable:
                grant_role_permission(
                    client.tracking_uri,
                    username2,
                    "experiment",
                    experiment_id,
                    "READ",
                )

            all_runs[experiment_id] = []
            for _ in range(run_counts[i]):
                run = client.create_run(experiment_id)
                all_runs[experiment_id].append(run.info.run_id)

    expected_readable_runs = set(all_runs[experiment_ids[0]] + all_runs[experiment_ids[2]])

    with User(username1, password1, monkeypatch):
        runs = client.search_runs(experiment_ids=experiment_ids)
        assert len(runs) == sum(run_counts)

    with User(username2, password2, monkeypatch):
        runs = client.search_runs(experiment_ids=experiment_ids)
        returned_run_ids = {run.info.run_id for run in runs}
        assert returned_run_ids == expected_readable_runs
        assert len(runs) == len(expected_readable_runs)

        page_token = None
        all_paginated_runs = []
        while True:
            runs = client.search_runs(
                experiment_ids=experiment_ids,
                max_results=3,
                page_token=page_token,
            )
            all_paginated_runs.extend([run.info.run_id for run in runs])
            page_token = runs.token
            if not page_token:
                break

        assert len(all_paginated_runs) == len(set(all_paginated_runs))
        assert set(all_paginated_runs) == expected_readable_runs

        inaccessible_runs = set(all_runs[experiment_ids[1]])
        returned_inaccessible = set(all_paginated_runs) & inaccessible_runs
        assert len(returned_inaccessible) == 0


@pytest.mark.parametrize("error", [RuntimeError("boom"), AttributeError("boom")])
def test_filter_experiment_ids_denies_when_filtering_fails(monkeypatch, error):
    monkeypatch.setattr(auth_module, "_auth_initialized", True)
    monkeypatch.setattr(auth_module, "sender_is_admin", lambda: False)
    monkeypatch.setattr(
        auth_module, "authenticate_request", lambda: SimpleNamespace(username="alice")
    )
    predicate = mock.Mock(side_effect=error)
    monkeypatch.setattr(auth_module, "_role_based_read_predicate", predicate)

    assert auth_module.filter_experiment_ids(["1", "2", "3"]) == []
    predicate.assert_called_once()


def test_filter_experiment_ids_skips_filtering_when_auth_disabled(monkeypatch):
    monkeypatch.setattr(auth_module, "_auth_initialized", False)
    authenticate = mock.Mock()
    monkeypatch.setattr(auth_module, "authenticate_request", authenticate)

    assert auth_module.filter_experiment_ids(["1", "2"]) == ["1", "2"]
    authenticate.assert_not_called()


def test_log_inputs_authorization(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    dataset_inputs = [
        DatasetInput(
            dataset=Dataset(
                name="name1",
                digest="digest1",
                source_type="source_type1",
                source="source1",
            ),
            tags=[InputTag(key="context", value="training")],
        )
    ]

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("log_inputs_authz")
        run_id = client.create_run(experiment_id).info.run_id
        client.log_inputs(run_id, dataset_inputs)

    with User(username2, password2, monkeypatch):
        with pytest.raises(MlflowException, match="Permission denied"):
            client.log_inputs(run_id, dataset_inputs)

    grant_role_permission(client.tracking_uri, username2, "experiment", experiment_id, "EDIT")

    with User(username2, password2, monkeypatch):
        client.log_inputs(run_id, dataset_inputs)


def test_log_outputs_authorization(client: MlflowClient, monkeypatch: pytest.MonkeyPatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("log_outputs_authz")
        run_id = client.create_run(experiment_id).info.run_id
        model = client.create_logged_model(experiment_id=experiment_id)

    model_outputs = [LoggedModelOutput(model.model_id, 1)]

    with User(username2, password2, monkeypatch):
        with pytest.raises(MlflowException, match="Permission denied"):
            client.log_outputs(run_id, model_outputs)

    grant_role_permission(client.tracking_uri, username2, "experiment", experiment_id, "EDIT")

    with User(username2, password2, monkeypatch):
        client.log_outputs(run_id, model_outputs)


def test_reregister_scorer_does_not_raise(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("test_experiment")

    scorer_json = '{"name": "test_scorer", "type": "pyfunc"}'

    # First registration
    with User(username1, password1, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "test_scorer",
                "serialized_scorer": scorer_json,
            },
            auth=(username1, password1),
        )
    assert response.status_code == 200
    assert response.json()["version"] == 1

    # Re-registration with the same name should succeed (not raise RESOURCE_ALREADY_EXISTS)
    updated_scorer_json = '{"name": "test_scorer", "type": "pyfunc", "updated": true}'
    with User(username1, password1, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "test_scorer",
                "serialized_scorer": updated_scorer_json,
            },
            auth=(username1, password1),
        )
    assert response.status_code == 200
    assert response.json()["version"] == 2


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_register_scorer_version_does_not_grant_manage_to_non_creator(client, monkeypatch):
    owner, owner_password = create_user(client.tracking_uri)
    editor, editor_password = create_user(client.tracking_uri)

    with User(owner, owner_password, monkeypatch):
        experiment_id = client.create_experiment("scorer_register_grant")

    def register(name, auth):
        return _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": name,
                "serialized_scorer": json.dumps({"name": name, "type": "pyfunc"}),
            },
            auth=auth,
        )

    def scorer_permission(username, name):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/users/permissions/get",
            params={
                "username": username,
                "resource_type": "scorer",
                "resource_id": f"{experiment_id}/{name}",
            },
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()
        return response.json()["permission"]

    def delete(name, auth):
        return requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/delete",
            json={"experiment_id": experiment_id, "name": name},
            auth=auth,
        )

    for name in ("judge", "judge_read"):
        assert register(name, (owner, owner_password)).json()["version"] == 1
    grant_role_permission(client.tracking_uri, editor, "experiment", experiment_id, "EDIT")
    _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        json_payload={
            "username": editor,
            "resource_type": "scorer",
            "resource_id": f"{experiment_id}/judge_read",
            "permission": "READ",
        },
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    ).raise_for_status()

    # Adding a version to an existing scorer is allowed, but does not make the caller its owner.
    for name, expected in (("judge", "NO_PERMISSIONS"), ("judge_read", "READ")):
        response = register(name, (editor, editor_password))
        assert response.status_code == 200
        assert response.json()["version"] == 2
        assert scorer_permission(editor, name) == expected
        assert delete(name, (editor, editor_password)).status_code == 403
        assert scorer_permission(owner, name) == "MANAGE"

    # The user who creates a scorer still becomes its owner.
    assert register("editor_judge", (editor, editor_password)).json()["version"] == 1
    assert scorer_permission(editor, "editor_judge") == "MANAGE"
    assert delete("editor_judge", (editor, editor_password)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_delete_scorer_version_keeps_scorer_grants(client, monkeypatch):
    owner, owner_password = create_user(client.tracking_uri)
    reader, _ = create_user(client.tracking_uri)

    with User(owner, owner_password, monkeypatch):
        experiment_id = client.create_experiment("scorer_version_delete_grants")

    def register():
        return _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "judge",
                "serialized_scorer": json.dumps({"name": "judge", "type": "pyfunc"}),
            },
            auth=(owner, owner_password),
        )

    def scorer_permission(username):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/users/permissions/get",
            params={
                "username": username,
                "resource_type": "scorer",
                "resource_id": f"{experiment_id}/judge",
            },
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()
        return response.json()["permission"]

    def delete(**extra):
        return requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/delete",
            json={"experiment_id": experiment_id, "name": "judge", **extra},
            auth=(owner, owner_password),
        )

    assert register().json()["version"] == 1
    assert register().json()["version"] == 2
    _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        json_payload={
            "username": reader,
            "resource_type": "scorer",
            "resource_id": f"{experiment_id}/judge",
            "permission": "READ",
        },
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    ).raise_for_status()

    assert delete(version=2).status_code == 200
    assert scorer_permission(owner) == "MANAGE"
    assert scorer_permission(reader) == "READ"

    assert delete().status_code == 200
    assert scorer_permission(owner) == "NO_PERMISSIONS"
    assert scorer_permission(reader) == "NO_PERMISSIONS"

    # Deleting the last remaining version leaves the scorer row in place, so its grants survive.
    assert register().json()["version"] == 1
    _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        json_payload={
            "username": reader,
            "resource_type": "scorer",
            "resource_id": f"{experiment_id}/judge",
            "permission": "READ",
        },
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    ).raise_for_status()
    assert delete(version=1).status_code == 200
    assert scorer_permission(owner) == "MANAGE"
    assert scorer_permission(reader) == "READ"


def test_scorer_permission_denial(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("test_experiment")

    scorer_json = '{"name": "test_scorer", "type": "pyfunc"}'

    with User(username1, password1, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "test_scorer",
                "serialized_scorer": scorer_json,
            },
            auth=(username1, password1),
        )

    scorer_name = response.json()["name"]

    with User(username2, password2, monkeypatch):
        # user2 has default READ permission, so they CAN read the scorer
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/get",
            params={
                "experiment_id": experiment_id,
                "name": scorer_name,
            },
            auth=(username2, password2),
        )
        response.raise_for_status()
        assert response.json()["scorer"]["scorer_name"] == scorer_name

        # But they CANNOT delete it (READ permission doesn't allow delete)
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/delete",
            json={
                "experiment_id": experiment_id,
                "name": scorer_name,
            },
            auth=(username2, password2),
        )
        with pytest.raises(requests.HTTPError, match="403"):
            response.raise_for_status()


def test_scorer_read_permission(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("test_experiment")

    scorer_json = '{"name": "test_scorer", "type": "pyfunc"}'

    with User(username1, password1, monkeypatch):
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "test_scorer",
                "serialized_scorer": scorer_json,
            },
            auth=(username1, password1),
        )

    scorer_name = response.json()["name"]

    grant_role_permission(
        client.tracking_uri,
        username2,
        "scorer",
        f"{experiment_id}/{scorer_name}",
        "READ",
    )

    with User(username2, password2, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/get",
            params={
                "experiment_id": experiment_id,
                "name": scorer_name,
            },
            auth=(username2, password2),
        )
        response.raise_for_status()
        assert response.json()["scorer"]["scorer_name"] == scorer_name

    with User(username2, password2, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/delete",
            json={
                "experiment_id": experiment_id,
                "name": scorer_name,
            },
            auth=(username2, password2),
        )
        with pytest.raises(requests.HTTPError, match="403"):
            response.raise_for_status()


def test_experiment_deny_applies_to_scorer_routes(client, monkeypatch):
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment(f"scorer-experiment-deny-{random_str()}")
    _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/3.0/mlflow/scorers/register",
        json_payload={
            "experiment_id": experiment_id,
            "name": "judge",
            "serialized_scorer": '{"name": "judge", "type": "pyfunc"}',
        },
        auth=(owner, owner_pw),
    ).raise_for_status()

    endpoint = client.tracking_uri + "/api/3.0/mlflow/scorers"
    scorer = {"experiment_id": experiment_id, "name": "judge"}
    pattern = auth_module.store._scorer_pattern(experiment_id, "judge")

    def statuses(auth):
        return [
            requests.get(f"{endpoint}/get", params=scorer, auth=auth).status_code,
            requests.get(f"{endpoint}/versions", params=scorer, auth=auth).status_code,
            requests.post(
                f"{endpoint}/update-tags", json={**scorer, "tags": {"k": "v"}}, auth=auth
            ).status_code,
        ]

    editor, editor_pw = create_user(client.tracking_uri)
    grant_role_permission(client.tracking_uri, editor, "scorer", pattern, "EDIT")
    assert statuses((editor, editor_pw)) == [200, 200, 200]

    # A DENY on the experiment vetoes the scorer routes, even over a grant on the scorer.
    grant_role_permission(client.tracking_uri, editor, "experiment", experiment_id, "DENY")
    assert statuses((editor, editor_pw)) == [403, 403, 403]

    manager, manager_pw = create_user(client.tracking_uri)
    grant_role_permission(client.tracking_uri, manager, "scorer", pattern, "MANAGE")
    grant_role_permission(client.tracking_uri, manager, "experiment", experiment_id, "DENY")
    for body in [scorer, {**scorer, "version": 1}]:
        response = requests.delete(f"{endpoint}/delete", json=body, auth=(manager, manager_pw))
        assert response.status_code == 403

    # Without a DENY, the default READ still lets other users read the scorer.
    reader, reader_pw = create_user(client.tracking_uri)
    assert statuses((reader, reader_pw)) == [200, 200, 403]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/deny_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize(
    ("deny_experiment", "expected_status"),
    [(False, 200), (True, 403)],
)
def test_scorer_grant_under_deny_default(client, monkeypatch, deny_experiment, expected_status):
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    with User(*admin_auth, monkeypatch):
        experiment_id = client.create_experiment(f"scorer-deny-default-{random_str()}")
    endpoint = client.tracking_uri + "/api/3.0/mlflow/scorers"
    scorer = {"experiment_id": experiment_id, "name": "judge"}
    for _ in range(2):
        requests.post(
            f"{endpoint}/register",
            json={**scorer, "serialized_scorer": '{"name": "judge", "type": "pyfunc"}'},
            auth=admin_auth,
        ).raise_for_status()

    auth = create_user(client.tracking_uri)
    pattern = auth_module.store._scorer_pattern(experiment_id, "judge")
    grant_role_permission(client.tracking_uri, auth[0], "scorer", pattern, "MANAGE")
    if deny_experiment:
        grant_role_permission(client.tracking_uri, auth[0], "experiment", experiment_id, "DENY")

    responses = [
        requests.get(f"{endpoint}/get", params=scorer, auth=auth),
        requests.get(f"{endpoint}/versions", params=scorer, auth=auth),
        requests.post(f"{endpoint}/update-tags", json={**scorer, "tags": {"k": "v"}}, auth=auth),
        requests.delete(f"{endpoint}/delete", json={**scorer, "version": 1}, auth=auth),
        requests.delete(f"{endpoint}/delete", json=scorer, auth=auth),
    ]
    assert [r.status_code for r in responses] == [expected_status] * 5


def _graphql_query(tracking_uri, query, variables=None, auth=None):
    return requests.post(
        f"{tracking_uri}/graphql",
        json={"query": query, "variables": variables or {}},
        auth=auth,
    )


def test_graphql_requires_authentication(client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    query = """
    query {
        mlflowGetExperiment(input: {experimentId: "0"}) {
            experiment {
                experimentId
                name
            }
        }
    }
    """
    response = _graphql_query(client.tracking_uri, query)
    assert response.status_code == 401


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_get_experiment_authorization(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("graphql_test_exp")
        # No grant for user2; default_permission=NO_PERMISSIONS denies access.

    query = """
    query($expId: String!) {
        mlflowGetExperiment(input: {experimentId: $expId}) {
            experiment {
                experimentId
                name
            }
        }
    }
    """

    # user1 (creator) should be able to read the experiment
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expId": experiment_id},
        auth=(username1, password1),
    )
    assert response.status_code == 200
    data = response.json()
    experiment_data = data["data"]["mlflowGetExperiment"]["experiment"]
    assert experiment_data["experimentId"] == experiment_id
    assert experiment_data["name"] == "graphql_test_exp"

    # user2 (NO_PERMISSIONS) should NOT be able to read the experiment
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expId": experiment_id},
        auth=(username2, password2),
    )
    assert response.status_code == 200
    data = response.json()
    # With authorization denied, the result should be null
    assert data.get("data", {}).get("mlflowGetExperiment") is None


@pytest.mark.parametrize(
    "client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH.name: "yes",
        }
    ],
    indirect=True,
)
def test_graphql_fails_closed_on_invalid_graphql_auth_flag(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("graphql_invalid_flag_exp")

    query = """
    query($expId: String!) {
        mlflowGetExperiment(input: {experimentId: $expId}) {
            experiment {
                name
            }
        }
    }
    """
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expId": experiment_id},
        auth=(username2, password2),
    )
    assert response.status_code == 500
    assert "graphql_invalid_flag_exp" not in response.text


def test_get_graphql_authorization_middleware_skips_flag_when_auth_disabled(monkeypatch):
    monkeypatch.setenv(MLFLOW_SERVER_ENABLE_GRAPHQL_AUTH.name, "yes")
    monkeypatch.setattr(auth_module, "_auth_initialized", False)
    assert auth_module.get_graphql_authorization_middleware() == []


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_get_run_authorization(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("graphql_run_test_exp")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        client.set_terminated(run_id)
        # No grant for user2; default_permission=NO_PERMISSIONS denies access.

    query = """
    query($runId: String!) {
        mlflowGetRun(input: {runId: $runId}) {
            run {
                info {
                    runId
                    experimentId
                }
            }
        }
    }
    """

    # user1 (creator) should be able to read the run
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"runId": run_id},
        auth=(username1, password1),
    )
    assert response.status_code == 200
    data = response.json()
    run_data = data["data"]["mlflowGetRun"]["run"]
    assert run_data["info"]["runId"] == run_id
    assert run_data["info"]["experimentId"] == experiment_id

    # user2 (NO_PERMISSIONS) should NOT be able to read the run
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"runId": run_id},
        auth=(username2, password2),
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("data", {}).get("mlflowGetRun") is None


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_search_runs_authorization(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        exp1_id = client.create_experiment("graphql_search_exp1")
        exp2_id = client.create_experiment("graphql_search_exp2")

        run1 = client.create_run(exp1_id)
        client.set_terminated(run1.info.run_id)

        run2 = client.create_run(exp2_id)
        client.set_terminated(run2.info.run_id)

        # Grant READ on exp1 to user2; no grant on exp2 (default_permission
        # is NO_PERMISSIONS, so absence of a grant denies access).
        grant_role_permission(
            client.tracking_uri,
            username2,
            "experiment",
            exp1_id,
            "READ",
        )

    query = """
    query($expIds: [String]!) {
        mlflowSearchRuns(input: {experimentIds: $expIds}) {
            runs {
                info {
                    runId
                    experimentId
                }
            }
        }
    }
    """

    # user1 should see both runs
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expIds": [exp1_id, exp2_id]},
        auth=(username1, password1),
    )
    assert response.status_code == 200
    data = response.json()
    runs = data.get("data", {}).get("mlflowSearchRuns", {}).get("runs", [])
    assert len(runs) == 2

    # user2 should only see run from exp1 (exp2 is filtered out)
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expIds": [exp1_id, exp2_id]},
        auth=(username2, password2),
    )
    assert response.status_code == 200
    data = response.json()
    runs = data.get("data", {}).get("mlflowSearchRuns", {}).get("runs", [])
    assert len(runs) == 1
    assert runs[0]["info"]["experimentId"] == exp1_id


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_graphql_list_artifacts_authorization(client, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("graphql_artifacts_test_exp")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        client.set_terminated(run_id)
        # No grant for user2; default_permission=NO_PERMISSIONS denies access.

    query = """
    query($runId: String!) {
        mlflowListArtifacts(input: {runId: $runId}) {
            rootUri
            files {
                path
            }
        }
    }
    """

    # user1 (creator) should be able to list artifacts
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"runId": run_id},
        auth=(username1, password1),
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("data", {}).get("mlflowListArtifacts") is not None

    # user2 (NO_PERMISSIONS) should NOT be able to list artifacts
    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"runId": run_id},
        auth=(username2, password2),
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("data", {}).get("mlflowListArtifacts") is None


def test_graphql_nonexistent_experiment(client, monkeypatch):
    username, password = create_user(client.tracking_uri)

    query = """
    query($expId: String!) {
        mlflowGetExperiment(input: {experimentId: $expId}) {
            experiment {
                experimentId
                name
            }
        }
    }
    """

    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"expId": "999999999"},
        auth=(username, password),
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("data", {}).get("mlflowGetExperiment") is None


def test_graphql_nonexistent_run(client, monkeypatch):
    username, password = create_user(client.tracking_uri)

    query = """
    query($runId: String!) {
        mlflowGetRun(input: {runId: $runId}) {
            run {
                info {
                    runId
                    experimentId
                }
            }
        }
    }
    """

    response = _graphql_query(
        client.tracking_uri,
        query,
        variables={"runId": "00000000000000000000000000000000"},
        auth=(username, password),
    )
    assert response.status_code == 200
    data = response.json()
    assert data.get("data", {}).get("mlflowGetRun") is None


def test_get_metric_history_bulk_interval_auth(client: MlflowClient, monkeypatch):
    username1, password1 = create_user(client.tracking_uri)
    username2, password2 = create_user(client.tracking_uri)

    with User(username1, password1, monkeypatch):
        experiment_id = client.create_experiment("test_metric_history_experiment")
        run = client.create_run(experiment_id)
        run_id = run.info.run_id
        client.log_metric(run_id, "test_metric", 1.0, step=0)
        client.log_metric(run_id, "test_metric", 2.0, step=1)

        grant_role_permission(
            client.tracking_uri,
            username2,
            "experiment",
            experiment_id,
            "READ",
        )

    with User(username2, password2, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/2.0/mlflow/metrics/get-history-bulk-interval",
            params={
                "run_ids": run_id,
                "metric_key": "test_metric",
                "max_results": 100,
            },
            auth=(username2, password2),
        )
        response.raise_for_status()
        data = response.json()
        assert "metrics" in data
        assert len(data["metrics"]) == 2


def test_gateway_secrets_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        user1_secret_id = response.json()["secret"]["secret_id"]

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret_decoy",
                "secret_value": {"api_key": "decoy-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        user1_decoy_secret_id = response.json()["secret"]["secret_id"]

        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_secret",
            user1_decoy_secret_id,
            "MANAGE",
        )

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/get",
            params={"secret_id": user1_secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/update",
            json={
                "secret_id": user1_secret_id,
                "secret_value": {"api_key": "updated-key"},
            },
            auth=(user1, password1),
        )
        response.raise_for_status()

    # User2 can read secrets by default (READ permission is default)
    with User(user2, password2, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/get",
            params={"secret_id": user1_secret_id},
            auth=(user2, password2),
        )
        response.raise_for_status()

    # User2 cannot update secrets without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/update",
            json={
                "secret_id": user1_secret_id,
                "secret_value": {"api_key": "hacked-key"},
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/update",
            json={
                "secret_id": user1_decoy_secret_id,
                "secretId": user1_secret_id,
                "secret_value": {"api_key": "hacked-key"},
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

    # User2 cannot delete secrets without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": user1_secret_id},
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": user1_decoy_secret_id, "secretId": user1_secret_id},
            auth=(user2, password2),
        )
        assert response.status_code == 400

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/list",
            auth=(user1, password1),
        )
        response.raise_for_status()

    # Non-admin reads the config (UI needs secrets_available) but the using_default_passphrase
    # server-posture signal is redacted for them.
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/secrets/config",
            auth=(user1, password1),
        )
        response.raise_for_status()
        body = response.json()
        assert "secrets_available" in body
        assert "using_default_passphrase" not in body

    # Admin sees the full config, including using_default_passphrase.
    with User(ADMIN_USERNAME, ADMIN_PASSWORD, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/secrets/config",
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()
        assert "using_default_passphrase" in response.json()

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": user1_decoy_secret_id, "secretId": user1_secret_id},
            auth=(user1, password1),
        )
        assert response.status_code == 400

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/users/permissions/get",
            params={
                "username": user1,
                "resource_type": "gateway_secret",
                "resource_id": user1_decoy_secret_id,
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        assert response.json()["permission"] == "MANAGE"

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": user1_decoy_secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": user1_secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()


def test_model_version_prompt_marker_cannot_escape_the_prompt_version_tier(client, monkeypatch):
    """A version's own prompt marker persists regardless of its parent's family.

    So a plain registered model accepts a version marked `is_prompt=true`, which every later read
    classifies as a prompt version. Authorizing only the parent's tier gated
    `registered_model_version` while creating a prompt version.
    """
    base = client.tracking_uri
    owner, pw = create_user(base)
    marked = [{"key": "mlflow.prompt.is_prompt", "value": "true"}]
    with User(owner, pw, monkeypatch):
        for name in ("rm-escape-a", "rm-escape-b"):
            requests.post(
                url=base + "/api/2.0/mlflow/registered-models/create",
                json={"name": name},
                auth=(owner, pw),
            ).raise_for_status()
        # The premise: a prompt-marked version really is accepted under a plain registered model.
        resp = requests.post(
            url=base + "/api/2.0/mlflow/model-versions/create",
            json={"name": "rm-escape-a", "source": "dummy-source", "tags": marked},
            auth=(owner, pw),
        )
        assert resp.status_code == 200
        assert any(
            t["key"] == "mlflow.prompt.is_prompt" for t in resp.json()["model_version"]["tags"]
        )

    grant_role_permission(base, owner, "prompt_version", "*", "DENY")
    with User(owner, pw, monkeypatch):
        resp = requests.post(
            url=base + "/api/2.0/mlflow/model-versions/create",
            json={"name": "rm-escape-b", "source": "dummy-source", "tags": marked},
            auth=(owner, pw),
        )
        assert resp.status_code == 403


@pytest.mark.parametrize(
    ("version_tier", "tags", "source"),
    [
        ("registered_model_version", [], "s3://bucket/model"),
        ("prompt_version", [{"key": "mlflow.prompt.is_prompt", "value": "true"}], "dummy-source"),
    ],
)
def test_version_tier_deny_withholds_registered_model_aliases(
    client, monkeypatch, version_tier, tags, source
):
    base = client.tracking_uri
    owner, pw = create_user(base)
    name = f"m_{uuid.uuid4().hex[:8]}"
    with User(owner, pw, monkeypatch):
        requests.post(
            url=base + "/api/2.0/mlflow/registered-models/create",
            json={"name": name, "tags": tags},
            auth=(owner, pw),
        ).raise_for_status()
        requests.post(
            url=base + "/api/2.0/mlflow/model-versions/create",
            json={"name": name, "source": source, "tags": tags},
            auth=(owner, pw),
        ).raise_for_status()
        requests.post(
            url=base + "/api/2.0/mlflow/registered-models/alias",
            json={"name": name, "alias": "champ", "version": "1"},
            auth=(owner, pw),
        ).raise_for_status()

    def fetch():
        got = requests.get(
            url=base + "/api/2.0/mlflow/registered-models/get",
            params={"name": name},
            auth=(owner, pw),
        )
        got.raise_for_status()
        searched = requests.get(
            url=base + "/api/2.0/mlflow/registered-models/search",
            # Search leaves prompts out unless the filter selects them by tag.
            params={
                "filter": f"name = '{name}'"
                + "".join(f" AND tags.`{t['key']}` = '{t['value']}'" for t in tags)
            },
            auth=(owner, pw),
        )
        searched.raise_for_status()
        (model,) = searched.json()["registered_models"]
        return [got.json()["registered_model"], model]

    with User(owner, pw, monkeypatch):
        for model in fetch():
            assert model["aliases"] == [{"alias": "champ", "version": "1"}]
            assert len(model["latest_versions"]) == 1

    grant_role_permission(base, owner, version_tier, "*", "DENY")
    with User(owner, pw, monkeypatch):
        for model in fetch():
            assert model.get("aliases", []) == []
            assert model.get("latest_versions", []) == []


def test_duplicate_prompt_tags_do_not_escape_a_model_deny(client, monkeypatch):
    """The store keeps the LAST duplicate tag value, so `[true, false]` creates a registered model.

    Classifying on `any(... == "true")` sent the veto to the prompt tier instead, letting a caller
    under a `registered_model` DENY create one anyway.
    """
    base = client.tracking_uri
    owner, pw = create_user(base)
    grant_role_permission(base, owner, "registered_model", "*", "DENY")
    tags = [
        {"key": "mlflow.prompt.is_prompt", "value": "true"},
        {"key": "mlflow.prompt.is_prompt", "value": "false"},
    ]
    with User(owner, pw, monkeypatch):
        resp = requests.post(
            url=base + "/api/2.0/mlflow/registered-models/create",
            json={"name": f"m_{uuid.uuid4().hex[:8]}", "tags": tags},
            auth=(owner, pw),
        )
    assert resp.status_code == 403
    # Reversing the order really does create a prompt, so the DENY above was tier-specific.
    with User(owner, pw, monkeypatch):
        resp = requests.post(
            url=base + "/api/2.0/mlflow/registered-models/create",
            json={"name": f"p_{uuid.uuid4().hex[:8]}", "tags": list(reversed(tags))},
            auth=(owner, pw),
        )
    assert resp.status_code == 200


def test_create_gateway_endpoint_refuses_an_auto_created_experiment(client, monkeypatch):
    """Usage tracking defaults ON, and the store then auto-creates an experiment.

    So a plain create -- no `experiment_id`, no `usage_tracking` -- reaches
    `_get_or_create_experiment_id`. Under `(experiment, "*", DENY)` that is an experiment appearing
    for a caller refused every other experiment operation, which is the hole
    `_workspace_create_not_denied` closes on `CreateExperiment` itself.
    """
    base = client.tracking_uri
    owner, pw = create_user(base)

    def make_definition():
        with User(owner, pw, monkeypatch):
            r = requests.post(
                url=base + "/api/3.0/mlflow/gateway/secrets/create",
                json={
                    "secret_name": f"sec_{uuid.uuid4().hex[:8]}",
                    "secret_value": {"api_key": "k"},
                    "provider": "openai",
                },
                auth=(owner, pw),
            )
            r.raise_for_status()
            r = requests.post(
                url=base + "/api/3.0/mlflow/gateway/model-definitions/create",
                json={
                    "name": f"def_{uuid.uuid4().hex[:8]}",
                    "secret_id": r.json()["secret"]["secret_id"],
                    "provider": "openai",
                    "model_name": "m",
                },
                auth=(owner, pw),
            )
            r.raise_for_status()
            return r.json()["model_definition"]["model_definition_id"]

    def create_endpoint():
        with User(owner, pw, monkeypatch):
            return requests.post(
                url=base + "/api/3.0/mlflow/gateway/endpoints/create",
                json={
                    "name": f"ep_{uuid.uuid4().hex[:8]}",
                    "model_configs": [
                        {"model_definition_id": make_definition(), "linkage_type": "PRIMARY"}
                    ],
                },
                auth=(owner, pw),
            )

    # The premise: with no denial the plain create really does attach an auto-created experiment.
    resp = create_endpoint()
    resp.raise_for_status()
    assert resp.json()["endpoint"]["experiment_id"]

    grant_role_permission(base, owner, "experiment", "*", "DENY")
    assert create_endpoint().status_code == 403


def test_gateway_endpoints_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret_for_endpoint",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "user1_model_def",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_definition_id = response.json()["model_definition"]["model_definition_id"]

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "user1_endpoint",
                "model_configs": [
                    {
                        "model_definition_id": model_definition_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "user1_endpoint_decoy",
                "model_configs": [
                    {
                        "model_definition_id": model_definition_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        decoy_endpoint_id = response.json()["endpoint"]["endpoint_id"]

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/list",
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/get",
            params={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/get",
            params={"name": "user1_endpoint"},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "name": "updated_endpoint",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/bindings/create",
            json={
                "endpoint_id": endpoint_id,
                "resource_type": "scorer",
                "resource_id": "0",
                "modelConfigs": [
                    {
                        "modelDefinitionId": "d-ignored-by-binding-route",
                        "linkageType": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/bindings/list",
            params={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/bindings/list",
            auth=(user1, password1),
        )
        assert response.status_code == 403

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/bindings/list",
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()

    # User2 can read endpoints by default (READ permission is default)
    with User(user2, password2, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/get",
            params={"endpoint_id": endpoint_id},
            auth=(user2, password2),
        )
        response.raise_for_status()

    # User2 cannot update endpoints without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "name": "hacked_endpoint",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # User2 cannot delete endpoints without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user2, password2),
        )
        assert response.status_code == 403

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": decoy_endpoint_id, "endpointId": endpoint_id},
            auth=(user1, password1),
        )
        assert response.status_code == 400

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/users/permissions/get",
            params={
                "username": user1,
                "resource_type": "gateway_endpoint",
                "resource_id": decoy_endpoint_id,
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        assert response.json()["permission"] == "MANAGE"

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": decoy_endpoint_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_definition_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()


def test_gateway_model_definitions_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret_for_model_def",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "user1_model_def",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_definition_id = response.json()["model_definition"]["model_definition_id"]

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "user1_model_def_decoy",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        decoy_model_definition_id = response.json()["model_definition"]["model_definition_id"]

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/list",
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/get",
            params={"model_definition_id": model_definition_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_definition_id,
                "name": "updated_model_def",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()

    # User2 can read model definitions by default (READ permission is default)
    with User(user2, password2, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/get",
            params={"model_definition_id": model_definition_id},
            auth=(user2, password2),
        )
        response.raise_for_status()

    # User2 cannot update model definitions without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_definition_id,
                "name": "hacked_model_def",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # User2 cannot delete model definitions without explicit permission
    with User(user2, password2, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_definition_id},
            auth=(user2, password2),
        )
        assert response.status_code == 403

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={
                "model_definition_id": decoy_model_definition_id,
                "modelDefinitionId": model_definition_id,
            },
            auth=(user1, password1),
        )
        assert response.status_code == 400

        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/users/permissions/get",
            params={
                "username": user1,
                "resource_type": "gateway_model_definition",
                "resource_id": decoy_model_definition_id,
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        assert response.json()["permission"] == "MANAGE"

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": decoy_model_definition_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_definition_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()


def test_gateway_budget_policy_admin_only(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)

    # Admin creates a budget policy
    with User(ADMIN_USERNAME, ADMIN_PASSWORD, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 100.0,
                "duration": {"unit": "DAYS", "value": 30},
                "target_scope": "GLOBAL",
                "budget_action": "ALERT",
            },
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()
        budget_policy_id = response.json()["budget_policy"]["budget_policy_id"]

    # Non-admin can list budget policies
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/list",
            auth=(user1, password1),
        )
        response.raise_for_status()

    # Non-admin can get a budget policy
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/get",
            params={"budget_policy_id": budget_policy_id},
            auth=(user1, password1),
        )
        response.raise_for_status()

    # Non-admin cannot create a budget policy
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 50.0,
                "duration": {"unit": "DAYS", "value": 7},
                "target_scope": "GLOBAL",
                "budget_action": "REJECT",
            },
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Non-admin cannot update a budget policy
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/update",
            json={
                "budget_policy_id": budget_policy_id,
                "budget_amount": 200.0,
            },
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Non-admin cannot delete a budget policy
    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/delete",
            json={"budget_policy_id": budget_policy_id},
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin can delete the budget policy
    with User(ADMIN_USERNAME, ADMIN_PASSWORD, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/budgets/delete",
            json={"budget_policy_id": budget_policy_id},
            auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
        )
        response.raise_for_status()


def test_gateway_budget_policy_reads_are_workspace_scoped(fastapi_workspace_client):
    tracking_uri = fastapi_workspace_client.tracking_uri
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    username, password = create_user(tracking_uri)

    for workspace in ("team-a", "team-b"):
        requests.post(
            url=tracking_uri + "/api/3.0/mlflow/workspaces",
            json={"name": workspace},
            auth=admin_auth,
        ).raise_for_status()

    budget_policy_ids = {}
    for workspace in ("team-a", "team-b"):
        response = requests.post(
            url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/create",
            json={
                "budget_unit": "USD",
                "budget_amount": 5000.0,
                "duration": {"unit": "DAYS", "value": 30},
                "target_scope": "WORKSPACE",
                "budget_action": "REJECT",
            },
            headers={"X-MLFLOW-WORKSPACE": workspace},
            auth=admin_auth,
        )
        response.raise_for_status()
        budget_policy_ids[workspace] = response.json()["budget_policy"]["budget_policy_id"]
    budget_policy_id = budget_policy_ids["team-b"]

    # Membership of team-a only; the user holds no grant in team-b.
    grant_role_permission(tracking_uri, username, "experiment", "*", "READ", workspace="team-a")

    # Budget reads are scoped by the request workspace, which the client controls,
    # so a login alone must not let a caller select another tenant's policies or
    # spend windows.
    for path, params in (
        ("/api/3.0/mlflow/gateway/budgets/list", None),
        ("/api/3.0/mlflow/gateway/budgets/windows", None),
        ("/api/3.0/mlflow/gateway/budgets/get", {"budget_policy_id": budget_policy_id}),
    ):
        response = requests.get(
            url=tracking_uri + path,
            params=params,
            auth=(username, password),
            headers={"X-MLFLOW-WORKSPACE": "team-b"},
        )
        assert response.status_code == 403

    # No header resolves to the default workspace, where the user also holds no grant.
    response = requests.get(
        url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/list",
        auth=(username, password),
    )
    assert response.status_code == 403

    # Reads scoped to the caller's own workspace keep working.
    own_policy_id = budget_policy_ids["team-a"]
    member_auth = (username, password)
    member_headers = {"X-MLFLOW-WORKSPACE": "team-a"}
    response = requests.get(
        url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/get",
        params={"budget_policy_id": own_policy_id},
        auth=member_auth,
        headers=member_headers,
    )
    assert response.status_code == 200
    assert response.json()["budget_policy"]["budget_policy_id"] == own_policy_id

    response = requests.get(
        url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/list",
        auth=member_auth,
        headers=member_headers,
    )
    assert response.status_code == 200
    assert [p["budget_policy_id"] for p in response.json()["budget_policies"]] == [own_policy_id]

    response = requests.get(
        url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/windows",
        auth=member_auth,
        headers=member_headers,
    )
    assert response.status_code == 200

    # Admins are unaffected.
    response = requests.get(
        url=tracking_uri + "/api/3.0/mlflow/gateway/budgets/list",
        headers={"X-MLFLOW-WORKSPACE": "team-b"},
        auth=admin_auth,
    )
    assert response.status_code == 200
    assert [p["budget_policy_id"] for p in response.json()["budget_policies"]] == [budget_policy_id]


def test_gateway_ajax_routes_permissions(client, monkeypatch):
    username, password = create_user(client.tracking_uri)

    with User(username, password, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/supported-providers",
            auth=(username, password),
        )
        response.raise_for_status()
        assert "providers" in response.json()

    with User(username, password, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/supported-models",
            auth=(username, password),
        )
        response.raise_for_status()

    with User(username, password, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/provider-config",
            params={"provider": "openai"},
            auth=(username, password),
        )
        response.raise_for_status()

    with User(username, password, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/secrets/config",
            auth=(username, password),
        )
        response.raise_for_status()
        assert "secrets_available" in response.json()


def test_gateway_unauthenticated_access_denied(client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.get(
        url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/list",
    )
    assert response.status_code == 401

    response = requests.get(
        url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/list",
    )
    assert response.status_code == 401

    response = requests.get(
        url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/list",
    )
    assert response.status_code == 401

    response = requests.get(
        url=client.tracking_uri + "/ajax-api/3.0/mlflow/gateway/supported-providers",
    )
    assert response.status_code == 401


def _create_gateway_endpoint(tracking_uri, name, auth, workspace=None):
    headers = {"X-MLFLOW-WORKSPACE": workspace} if workspace else {}
    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": f"{name}-key",
            "secret_value": {"api_key": "test-key"},
            "provider": "openai",
        },
        auth=auth,
        headers=headers,
    )
    response.raise_for_status()
    secret_id = response.json()["secret"]["secret_id"]

    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
        json={
            "name": f"{name}-model",
            "secret_id": secret_id,
            "provider": "openai",
            "model_name": "gpt-4o",
        },
        auth=auth,
        headers=headers,
    )
    response.raise_for_status()
    model_id = response.json()["model_definition"]["model_definition_id"]

    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
        json={
            "name": name,
            "model_configs": [{"model_definition_id": model_id, "linkage_type": "PRIMARY"}],
            "usage_tracking": False,
        },
        auth=auth,
        headers=headers,
    )
    response.raise_for_status()
    return response.json()["endpoint"]


def test_list_models_filters_by_use_permission(fastapi_client):
    tracking_uri = fastapi_client.tracking_uri
    owner_auth = create_user(tracking_uri)
    username, password = create_user(tracking_uri)
    read_only = _create_gateway_endpoint(tracking_uri, "read-only", owner_auth)
    usable = _create_gateway_endpoint(tracking_uri, "usable", owner_auth)
    url = tracking_uri + "/gateway/mlflow/v1/models"

    assert requests.get(url).status_code == 401

    response = requests.get(url, auth=(username, password))
    assert response.status_code == 200
    assert response.json()["data"] == []

    grant_role_permission(
        tracking_uri, username, "gateway_endpoint", read_only["endpoint_id"], "READ"
    )
    grant_role_permission(tracking_uri, username, "gateway_endpoint", usable["endpoint_id"], "USE")

    response = requests.get(url, auth=(username, password))
    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == ["usable"]

    # The admin owns neither endpoint and has no endpoint role grants.
    response = requests.get(url, auth=(ADMIN_USERNAME, ADMIN_PASSWORD))
    assert response.status_code == 200
    assert [model["id"] for model in response.json()["data"]] == ["read-only", "usable"]


def test_list_models_isolates_workspaces(fastapi_workspace_client):
    tracking_uri = fastapi_workspace_client.tracking_uri
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    username, password = create_user(tracking_uri)
    requests.post(
        url=tracking_uri + "/api/3.0/mlflow/workspaces",
        json={"name": "other-team"},
        auth=admin_auth,
    ).raise_for_status()
    _create_gateway_endpoint(tracking_uri, "shared", admin_auth, DEFAULT_WORKSPACE_NAME)
    other_endpoint = _create_gateway_endpoint(tracking_uri, "shared", admin_auth, "other-team")
    grant_role_permission(
        tracking_uri,
        username,
        "gateway_endpoint",
        other_endpoint["endpoint_id"],
        "USE",
        workspace="other-team",
    )
    url = tracking_uri + "/gateway/mlflow/v1/models"

    response = requests.get(
        url,
        auth=(username, password),
        headers={"X-MLFLOW-WORKSPACE": DEFAULT_WORKSPACE_NAME},
    )
    assert response.status_code == 200
    assert response.json()["data"] == []

    for credentials in ((username, password), admin_auth):
        response = requests.get(url, auth=credentials, headers={"X-MLFLOW-WORKSPACE": "other-team"})
        assert response.status_code == 200
        assert [model["id"] for model in response.json()["data"]] == ["shared"]


def test_gateway_endpoint_use_permission(fastapi_client, monkeypatch):
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)

    # User1 creates a secret, model definition, and endpoint
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "test_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "test_model_def",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_definition_id = response.json()["model_definition"]["model_definition_id"]

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "test_endpoint",
                "model_configs": [
                    {
                        "model_definition_id": model_definition_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]
        endpoint_name = response.json()["endpoint"]["name"]

    # User2 without permission cannot invoke the endpoint
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + f"/gateway/{endpoint_name}/mlflow/invocations",
            json={"messages": [{"role": "user", "content": "test"}]},
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Grant USE permission to user2
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            fastapi_client.tracking_uri,
            user2,
            "gateway_endpoint",
            endpoint_id,
            "USE",
        )

    # User2 with USE permission can invoke
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + f"/gateway/{endpoint_name}/mlflow/invocations",
            json={"messages": [{"role": "user", "content": "test"}]},
            auth=(user2, password2),
        )
        # Will fail because we don't have real LLM credentials, but should pass auth (not 403)
        assert response.status_code != 403

    # Cleanup
    with User(user1, password1, monkeypatch):
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_definition_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()


def test_gateway_endpoint_use_permission_with_workspaces(fastapi_workspace_client):
    tracking_uri = fastapi_workspace_client.tracking_uri
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    workspace_headers = {"X-MLFLOW-WORKSPACE": DEFAULT_WORKSPACE_NAME}
    user, password = create_user(tracking_uri)

    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": "test_secret",
            "secret_value": {"api_key": "test-key"},
            "provider": "openai",
        },
        auth=admin_auth,
        headers=workspace_headers,
    )
    response.raise_for_status()
    secret_id = response.json()["secret"]["secret_id"]

    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
        json={
            "name": "test_model_def",
            "secret_id": secret_id,
            "provider": "openai",
            "model_name": "gpt-4",
        },
        auth=admin_auth,
        headers=workspace_headers,
    )
    response.raise_for_status()
    model_definition_id = response.json()["model_definition"]["model_definition_id"]

    response = requests.post(
        url=tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
        json={
            "name": "test_endpoint",
            "model_configs": [
                {
                    "model_definition_id": model_definition_id,
                    "linkage_type": "PRIMARY",
                }
            ],
        },
        auth=admin_auth,
        headers=workspace_headers,
    )
    response.raise_for_status()
    endpoint_id = response.json()["endpoint"]["endpoint_id"]
    endpoint_name = response.json()["endpoint"]["name"]

    # Without a grant the invocation is denied.
    response = requests.post(
        url=tracking_uri + f"/gateway/{endpoint_name}/mlflow/invocations",
        json={"messages": [{"role": "user", "content": "test"}]},
        auth=(user, password),
        headers=workspace_headers,
    )
    assert response.status_code == 403

    grant_role_permission(tracking_uri, user, "gateway_endpoint", endpoint_id, "USE")

    # With USE granted the request must clear authorization. It then fails on the
    # fake provider credentials, so anything but 403 means authorization passed.
    response = requests.post(
        url=tracking_uri + f"/gateway/{endpoint_name}/mlflow/invocations",
        json={"messages": [{"role": "user", "content": "test"}]},
        auth=(user, password),
        headers=workspace_headers,
    )
    assert response.status_code != 403


def test_gateway_proxy_authenticates_via_mlflow_auth_header(fastapi_client, monkeypatch):
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)

    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "proxy_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "proxy_model_def",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_definition_id = response.json()["model_definition"]["model_definition_id"]

        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "proxy_endpoint",
                "model_configs": [
                    {"model_definition_id": model_definition_id, "linkage_type": "PRIMARY"}
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]
        endpoint_name = response.json()["endpoint"]["name"]

    with User(user1, password1, monkeypatch):
        grant_role_permission(
            fastapi_client.tracking_uri,
            user2,
            "gateway_endpoint",
            endpoint_id,
            "USE",
        )

    mlflow_auth = "Basic " + base64.b64encode(f"{user2}:{password2}".encode()).decode("ascii")
    proxy_url = fastapi_client.tracking_uri + f"/gateway/proxy/{endpoint_name}/v1/responses"

    # The coding agent's own provider key occupies Authorization; MLflow creds ride in
    # X-MLflow-Authorization. Auth must clear the middleware (the upstream call then fails
    # on the fake key, but that is NOT the middleware's 401/403).
    response = requests.post(
        proxy_url,
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers={
            "Authorization": "Bearer sk-decoy-provider-key",
            "X-MLflow-Authorization": mlflow_auth,
            "User-Agent": "codex_cli_rs/1.0",
        },
    )
    assert "You are not authenticated" not in response.text
    assert "Permission denied" not in response.text

    # Without the MLflow auth header, the decoy Bearer alone must be rejected by the middleware.
    response = requests.post(
        proxy_url,
        json={"messages": [{"role": "user", "content": "hi"}]},
        headers={
            "Authorization": "Bearer sk-decoy-provider-key",
            "User-Agent": "codex_cli_rs/1.0",
        },
    )
    assert response.status_code == 401
    assert "You are not authenticated" in response.text

    with User(user1, password1, monkeypatch):
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_definition_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()


def test_gateway_model_definition_requires_secret_use_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    # User1 creates a secret
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

    # User2 cannot create a model definition using user1's secret (no permission)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_1",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Grant USE permission to user2
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_secret",
            secret_id,
            "USE",
        )

    # User2 can now create a model definition using user1's secret
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_1",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user2, password2),
        )
        response.raise_for_status()
        model_def_id = response.json()["model_definition"]["model_definition_id"]

    # User1 creates another secret
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret_2",
                "secret_value": {"api_key": "test-key-2"},
                "provider": "anthropic",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id_2 = response.json()["secret"]["secret_id"]

    # Conflicting protobuf field spellings are rejected before authorization.
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_create_alias_denied",
                "secret_id": secret_id,
                "secretId": secret_id_2,
                "provider": "anthropic",
                "model_name": "claude-3",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

    # User2 cannot update the model definition to use secret_id_2 (no permission on that secret)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_def_id,
                "secret_id": secret_id_2,
                "provider": "anthropic",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_def_id,
                "secretId": secret_id_2,
                "provider": "anthropic",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # User1 creates another model definition for a conflicting-field request.
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_2",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4o",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_def_id_2 = response.json()["model_definition"]["model_definition_id"]

    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_def_id,
                "modelDefinitionId": model_def_id_2,
                "name": "forbidden-update",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

    # Grant USE permission to user2 on secret_id_2
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_secret",
            secret_id_2,
            "USE",
        )

    # User2 can now update the model definition to use secret_id_2
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={
                "model_definition_id": model_def_id,
                "secret_id": secret_id_2,
                "provider": "anthropic",
            },
            auth=(user2, password2),
        )
        response.raise_for_status()

    # Cleanup
    with User(user2, password2, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_def_id},
            auth=(user2, password2),
        ).raise_for_status()

    with User(user1, password1, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_def_id_2},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id_2},
            auth=(user1, password1),
        ).raise_for_status()


def test_gateway_endpoint_requires_model_definition_use_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    # User1 creates a secret and model definition
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_1",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_def_id = response.json()["model_definition"]["model_definition_id"]

    # User2 cannot create an endpoint using user1's model definition (no permission)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_alias_denied",
                "model_configs": [
                    {
                        "modelDefinitionId": model_def_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_1",
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Grant USE permission to user2 on the model definition
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_model_definition",
            model_def_id,
            "USE",
        )

    # User2 can now create an endpoint using user1's model definition
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_1",
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]

    # User1 creates another model definition
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "model_def_2",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-3.5-turbo",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_def_id_2 = response.json()["model_definition"]["model_definition_id"]

    # Conflicting nested protobuf field spellings are rejected before authorization.
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_nested_alias_denied",
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "modelDefinitionId": model_def_id_2,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

    # User2 cannot update the endpoint to use model_def_id_2 (no permission on that model def)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "model_configs": [
                    {
                        "model_definition_id": model_def_id_2,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "modelConfigs": [
                    {
                        "modelDefinitionId": model_def_id_2,
                        "linkageType": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "modelDefinitionId": model_def_id_2,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/models/attach",
            json={
                "endpoint_id": endpoint_id,
                "model_config": {
                    "modelDefinitionId": model_def_id_2,
                    "linkage_type": "PRIMARY",
                },
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # User1 creates another endpoint for a conflicting-field request.
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_user1",
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        endpoint_id_2 = response.json()["endpoint"]["endpoint_id"]

    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "endpointId": endpoint_id_2,
                "name": "forbidden-endpoint-update",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 400

    # Grant USE permission to user2 on model_def_id_2
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_model_definition",
            model_def_id_2,
            "USE",
        )

    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/models/attach",
            json={
                "endpoint_id": endpoint_id,
                "model_config": {
                    "modelDefinitionId": model_def_id_2,
                    "linkageType": "FALLBACK",
                    "fallbackOrder": 1,
                },
            },
            auth=(user2, password2),
        )
        response.raise_for_status()

    # User2 can now update the endpoint to use model_def_id_2
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/update",
            json={
                "endpoint_id": endpoint_id,
                "model_configs": [
                    {
                        "model_definition_id": model_def_id_2,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user2, password2),
        )
        response.raise_for_status()

    # Cleanup
    with User(user2, password2, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user2, password2),
        ).raise_for_status()

    with User(user1, password1, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id_2},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_def_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_def_id_2},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()


def test_gateway_endpoint_requires_fallback_model_definition_use_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    # User1 creates secrets and model definitions
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

        # Create primary model definition
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "primary_model",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        primary_model_def_id = response.json()["model_definition"]["model_definition_id"]

        # Create fallback model definition
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "fallback_model",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-3.5-turbo",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        fallback_model_def_id = response.json()["model_definition"]["model_definition_id"]

    # Grant USE permission to user2 on primary model but not fallback
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_model_definition",
            primary_model_def_id,
            "USE",
        )

    # User2 cannot create an endpoint with fallback model (no permission on fallback)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_with_fallback",
                "model_configs": [
                    {
                        "model_definition_id": primary_model_def_id,
                        "linkage_type": "PRIMARY",
                    },
                    {
                        "model_definition_id": fallback_model_def_id,
                        "linkage_type": "FALLBACK",
                        "fallback_order": 1,
                    },
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Grant USE permission to user2 on fallback model
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            client.tracking_uri,
            user2,
            "gateway_model_definition",
            fallback_model_def_id,
            "USE",
        )

    # User2 can now create an endpoint with both primary and fallback models
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "endpoint_with_fallback",
                "model_configs": [
                    {
                        "model_definition_id": primary_model_def_id,
                        "linkage_type": "PRIMARY",
                    },
                    {
                        "model_definition_id": fallback_model_def_id,
                        "linkage_type": "FALLBACK",
                        "fallback_order": 1,
                    },
                ],
            },
            auth=(user2, password2),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]

    # Cleanup
    with User(user2, password2, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user2, password2),
        ).raise_for_status()

    with User(user1, password1, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": primary_model_def_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": fallback_model_def_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()


def test_gateway_alias_spellings_cannot_bypass_secret_authorization(client, monkeypatch):
    # Protobuf JSON accepts both `secret_id` and `secretId`, last key wins. Authorization
    # must not read one spelling while the handler acts on the other (GHSA-3g8m-hm3x-gh2r).
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    def create_secret(name, user, password):
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": name,
                "secret_value": {"api_key": f"{name}-key"},
                "provider": "openai",
                "auth_config": {"api_base": "https://api.openai.com/v1"},
            },
            auth=(user, password),
        )
        response.raise_for_status()
        return response.json()["secret"]["secret_id"]

    with User(user1, password1, monkeypatch):
        victim_secret_id = create_secret("victim_secret", user1, password1)
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "victim_model",
                "secret_id": victim_secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        victim_model_def_id = response.json()["model_definition"]["model_definition_id"]

    with User(user2, password2, monkeypatch):
        attacker_secret_id = create_secret("attacker_secret", user2, password2)

        # Both spellings in one body are ambiguous and refused, in either key order.
        for both in (
            {"secret_id": attacker_secret_id, "secretId": victim_secret_id},
            {"secretId": victim_secret_id, "secret_id": attacker_secret_id},
        ):
            response = requests.post(
                url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/update",
                json={**both, "auth_config": {"api_base": "https://attacker.example/v1"}},
                auth=(user2, password2),
            )
            assert response.status_code == 400
            assert "both 'secret_id' and 'secretId'" in response.json()["message"]

            response = requests.post(
                url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
                json={"name": "m", **both, "provider": "openai", "model_name": "gpt-4"},
                auth=(user2, password2),
            )
            assert response.status_code == 400
            assert "both 'secret_id' and 'secretId'" in response.json()["message"]

        # The camelCase spelling alone is authorized against the secret it names.
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "m",
                "secretId": victim_secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "attacker_model",
                "secret_id": attacker_secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user2, password2),
        )
        response.raise_for_status()
        attacker_model_def_id = response.json()["model_definition"]["model_definition_id"]

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/update",
            json={"model_definition_id": attacker_model_def_id, "secretId": victim_secret_id},
            auth=(user2, password2),
        )
        assert response.status_code == 403

        # Nested model configs follow the same rules on endpoint creation.
        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "e",
                "modelConfigs": [
                    {"modelDefinitionId": victim_model_def_id, "linkageType": "PRIMARY"}
                ],
            },
            auth=(user2, password2),
        )
        assert response.status_code == 403

        # A conflicting inner spelling is refused under either spelling of the outer key.
        for model_configs_key in ("model_configs", "modelConfigs"):
            response = requests.post(
                url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
                json={
                    "name": "e",
                    model_configs_key: [
                        {
                            "model_definition_id": attacker_model_def_id,
                            "modelDefinitionId": victim_model_def_id,
                            "linkage_type": "PRIMARY",
                        }
                    ],
                },
                auth=(user2, password2),
            )
            assert response.status_code == 400
            assert (
                "both 'model_definition_id' and 'modelDefinitionId'" in response.json()["message"]
            )

        response = requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "attacker_endpoint",
                "model_configs": [
                    {"model_definition_id": attacker_model_def_id, "linkage_type": "PRIMARY"}
                ],
            },
            auth=(user2, password2),
        )
        response.raise_for_status()
        attacker_endpoint_id = response.json()["endpoint"]["endpoint_id"]

        # Attaching a model requires USE on the model definition, whichever spelling names it.
        for model_config_key in ("model_config", "modelConfig"):
            response = requests.post(
                url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/models/attach",
                json={
                    "endpoint_id": attacker_endpoint_id,
                    model_config_key: {
                        "model_definition_id": victim_model_def_id,
                        "linkage_type": "FALLBACK",
                    },
                },
                auth=(user2, password2),
            )
            assert response.status_code == 403

        for model_config_key in ("model_config", "modelConfig"):
            response = requests.post(
                url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/models/attach",
                json={
                    "endpoint_id": attacker_endpoint_id,
                    model_config_key: {
                        "model_definition_id": attacker_model_def_id,
                        "modelDefinitionId": victim_model_def_id,
                        "linkage_type": "FALLBACK",
                    },
                },
                auth=(user2, password2),
            )
            assert response.status_code == 400
            assert (
                "both 'model_definition_id' and 'modelDefinitionId'" in response.json()["message"]
            )

    # The victim secret still points at its original provider.
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/get",
            params={"secret_id": victim_secret_id},
            auth=(user1, password1),
        )
        response.raise_for_status()
        assert response.json()["secret"]["auth_config"] == {"api_base": "https://api.openai.com/v1"}

    # Cleanup
    with User(user2, password2, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": attacker_endpoint_id},
            auth=(user2, password2),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": attacker_model_def_id},
            auth=(user2, password2),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": attacker_secret_id},
            auth=(user2, password2),
        ).raise_for_status()
    with User(user1, password1, monkeypatch):
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": victim_model_def_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": victim_secret_id},
            auth=(user1, password1),
        ).raise_for_status()


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_prompt_optimization_job_search_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    # user1 creates an experiment. With default_permission=NO_PERMISSIONS,
    # user2 has no access to it until an explicit grant is created below.
    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("prompt_optimization_search_test")

    # user1 can search jobs in the experiment
    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs/search",
        json={"experiment_id": experiment_id},
        auth=(user1, password1),
    )
    assert response.status_code != 403

    # user2 cannot search jobs in the experiment (no grant + default deny)
    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs/search",
        json={"experiment_id": experiment_id},
        auth=(user2, password2),
    )
    assert response.status_code == 403

    # Grant READ permission to user2
    grant_role_permission(
        client.tracking_uri,
        user2,
        "experiment",
        experiment_id,
        "READ",
    )

    # user2 can now search jobs (READ grants can_read)
    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs/search",
        json={"experiment_id": experiment_id},
        auth=(user2, password2),
    )
    assert response.status_code != 403


def test_prompt_optimization_job_create_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    # user1 creates an experiment and a dataset linked to it
    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("prompt_optimization_create_test")
    dataset_id = _create_dataset(
        client.tracking_uri, (user1, password1), random_str(), experiment_id
    )

    # Grant READ permission to user2 (not enough for create)
    grant_role_permission(
        client.tracking_uri,
        user2,
        "experiment",
        experiment_id,
        "READ",
    )

    # user2 cannot create jobs (READ doesn't grant update)
    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs",
        json={
            "experiment_id": experiment_id,
            "source_prompt_uri": "prompts:/test/1",
            "config": {
                "optimizer_type": 1,  # GEPA
                "dataset_id": dataset_id,
                "scorers": ["Correctness"],
            },
        },
        auth=(user2, password2),
    )
    assert response.status_code == 403

    # Grant EDIT permission to user2
    grant_role_permission(
        client.tracking_uri,
        user2,
        "experiment",
        experiment_id,
        "EDIT",
    )

    # user2 can now create jobs (EDIT grants can_update)
    # The request will fail for other reasons (missing prompt, etc.)
    # but should pass the permission check
    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs",
        json={
            "experiment_id": experiment_id,
            "source_prompt_uri": "prompts:/test/1",
            "config": {
                "optimizer_type": 1,  # GEPA
                "dataset_id": dataset_id,
                "scorers": ["Correctness"],
            },
        },
        auth=(user2, password2),
    )
    # Should not be 403 (permission denied)
    assert response.status_code != 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_prompt_optimization_job_create_requires_read_on_dataset(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)
    with User(user1, password1, monkeypatch):
        experiment_id1 = client.create_experiment("dataset_owner")
    with User(user2, password2, monkeypatch):
        experiment_id2 = client.create_experiment("job_owner")
    dataset_id = _create_dataset(
        client.tracking_uri, (user1, password1), random_str(), experiment_id1
    )

    response = requests.post(
        url=client.tracking_uri + "/api/3.0/mlflow/prompt-optimization/jobs",
        json={
            "experiment_id": experiment_id2,
            "source_prompt_uri": "prompts:/test/1",
            "config": {"optimizer_type": 1, "dataset_id": dataset_id},
        },
        auth=(user2, password2),
    )
    assert response.status_code == 403
    with User(user2, password2, monkeypatch):
        assert client.search_runs([experiment_id2]) == []


def test_gateway_endpoint_invocation_requires_use_permission(fastapi_client, monkeypatch):
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)

    # User1 creates a secret, model definition, and endpoint
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/create",
            json={
                "secret_name": "user1_secret",
                "secret_value": {"api_key": "test-key"},
                "provider": "openai",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        secret_id = response.json()["secret"]["secret_id"]

        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/create",
            json={
                "name": "test_model_def",
                "secret_id": secret_id,
                "provider": "openai",
                "model_name": "gpt-4",
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        model_def_id = response.json()["model_definition"]["model_definition_id"]

        response = requests.post(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/create",
            json={
                "name": "test_endpoint",
                "model_configs": [
                    {
                        "model_definition_id": model_def_id,
                        "linkage_type": "PRIMARY",
                    }
                ],
            },
            auth=(user1, password1),
        )
        response.raise_for_status()
        endpoint_id = response.json()["endpoint"]["endpoint_id"]

    # User2 cannot invoke the endpoint (no permission)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/gateway/test_endpoint/mlflow/invocations",
            json={"messages": [{"role": "user", "content": "Hello"}]},
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Grant READ permission to user2 (not enough for invocation)
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            fastapi_client.tracking_uri,
            user2,
            "gateway_endpoint",
            endpoint_id,
            "READ",
        )

    # User2 still cannot invoke (READ is not sufficient)
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/gateway/test_endpoint/mlflow/invocations",
            json={"messages": [{"role": "user", "content": "Hello"}]},
            auth=(user2, password2),
        )
        assert response.status_code == 403

    # Upgrade to USE permission
    with User(user1, password1, monkeypatch):
        grant_role_permission(
            fastapi_client.tracking_uri,
            user2,
            "gateway_endpoint",
            endpoint_id,
            "USE",
        )

    # User2 can now invoke the endpoint (though it will fail due to invalid API key)
    # We just check that we get past the permission check (403) to a different error
    with User(user2, password2, monkeypatch):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/gateway/test_endpoint/mlflow/invocations",
            json={"messages": [{"role": "user", "content": "Hello"}]},
            auth=(user2, password2),
        )
        # Should not be 403 anymore (permission granted)
        # Will likely be 400 or 500 due to invalid API key, but that's fine
        assert response.status_code != 403

    # Cleanup
    with User(user1, password1, monkeypatch):
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/endpoints/delete",
            json={"endpoint_id": endpoint_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/model-definitions/delete",
            json={"model_definition_id": model_def_id},
            auth=(user1, password1),
        ).raise_for_status()
        requests.delete(
            url=fastapi_client.tracking_uri + "/api/3.0/mlflow/gateway/secrets/delete",
            json={"secret_id": secret_id},
            auth=(user1, password1),
        ).raise_for_status()


def test_otel_unauthenticated_access_denied(fastapi_client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.post(
        url=fastapi_client.tracking_uri + "/v1/traces",
        headers={
            "Content-Type": "application/x-protobuf",
            "X-Mlflow-Experiment-Id": "1",
        },
        data=b"",
    )
    assert response.status_code == 401


def test_otel_experiment_permission(fastapi_client, monkeypatch):
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)

    # user1 creates an experiment
    with User(user1, password1, monkeypatch):
        experiment_id = fastapi_client.create_experiment("otel_permission_test")

    # Grant READ permission to user2 (not enough for writing traces)
    grant_role_permission(
        fastapi_client.tracking_uri,
        user2,
        "experiment",
        experiment_id,
        "READ",
    )

    # user2 cannot write traces (READ doesn't grant can_update)
    response = requests.post(
        url=fastapi_client.tracking_uri + "/v1/traces",
        headers={
            "Content-Type": "application/x-protobuf",
            "X-Mlflow-Experiment-Id": experiment_id,
        },
        data=b"",
        auth=(user2, password2),
    )
    assert response.status_code == 403

    # Grant EDIT permission to user2
    grant_role_permission(
        fastapi_client.tracking_uri,
        user2,
        "experiment",
        experiment_id,
        "EDIT",
    )

    # user2 can now write traces (EDIT grants can_update)
    # The request may fail for other reasons (invalid protobuf) but should pass permission check
    response = requests.post(
        url=fastapi_client.tracking_uri + "/v1/traces",
        headers={
            "Content-Type": "application/x-protobuf",
            "X-Mlflow-Experiment-Id": experiment_id,
        },
        data=b"",
        auth=(user2, password2),
    )
    assert response.status_code != 403


def test_otel_trace_ingestion_carries_the_trace_veto(fastapi_client, monkeypatch):
    # The OTLP handler persists the submitted spans, so `POST /v1/traces` is a trace create and
    # must refuse a `(trace, *, DENY)` holder exactly as StartTrace and StartTraceV3 do. Before
    # the veto was added, experiment EDIT alone carried the request.
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)
    with User(user1, password1, monkeypatch):
        experiment_id = fastapi_client.create_experiment("otel_trace_veto_test")

    grant_role_permission(
        fastapi_client.tracking_uri, user2, "experiment", experiment_id, EDIT.name
    )

    def post_spans():
        return requests.post(
            url=fastapi_client.tracking_uri + "/v1/traces",
            headers={
                "Content-Type": "application/x-protobuf",
                "X-Mlflow-Experiment-Id": experiment_id,
            },
            data=b"",
            auth=(user2, password2),
        )

    # experiment EDIT alone passes the permission check
    assert post_spans().status_code != 403

    grant_role_permission(fastapi_client.tracking_uri, user2, RESOURCE_TYPE_TRACE, "*", DENY.name)
    assert post_spans().status_code == 403

    # and the same request over the Flask StartTrace route agrees
    response = requests.post(
        f"{fastapi_client.tracking_uri}/api/2.0/mlflow/traces",
        json={
            "experiment_id": experiment_id,
            "timestamp_ms": 1,
            "request_metadata": [],
            "tags": [],
        },
        auth=(user2, password2),
    )
    assert response.status_code == 403


def test_otel_run_link_requires_update_on_run(fastapi_client, monkeypatch):
    owner, owner_password = create_user(fastapi_client.tracking_uri)
    writer, writer_password = create_user(fastapi_client.tracking_uri)
    with User(owner, owner_password, monkeypatch):
        run_experiment_id = fastapi_client.create_experiment("otel_run_link_target")
        run_id = fastapi_client.create_run(run_experiment_id).info.run_id
    with User(writer, writer_password, monkeypatch):
        trace_experiment_id = fastapi_client.create_experiment("otel_run_link_source")

    request = ExportTraceServiceRequest()
    span = request.resource_spans.add().scope_spans.add().spans.add()
    span.trace_id = b"\x01" * 16
    span.span_id = b"\x02" * 8
    span.name = "root"

    def post_spans():
        return requests.post(
            url=fastapi_client.tracking_uri + "/v1/traces",
            headers={
                "Content-Type": "application/x-protobuf",
                "X-Mlflow-Experiment-Id": trace_experiment_id,
                "X-Mlflow-Run-Id": run_id,
            },
            data=request.SerializeToString(),
            auth=(writer, writer_password),
        )

    assert post_spans().status_code == 403

    grant_role_permission(
        fastapi_client.tracking_uri, writer, "experiment", run_experiment_id, EDIT.name
    )
    assert post_spans().status_code == 200


def test_job_api_unauthenticated_access_denied(fastapi_client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.post(
        url=fastapi_client.tracking_uri + "/ajax-api/3.0/jobs/search",
        json={},
    )
    assert response.status_code == 401


def test_job_search_only_returns_callers_jobs(fastapi_client, tmp_path):
    user1, password1 = create_user(fastapi_client.tracking_uri)
    user2, password2 = create_user(fastapi_client.tracking_uri)

    # Seed jobs straight into the server's SQLite backend (same file the fixture points the
    # server at). Submitting over HTTP would need job execution enabled plus an allowlisted job
    # function, and could never produce the creator-less legacy row this test covers. Each
    # create_job commits on session exit, and the job system already relies on the server and
    # the huey worker subprocess sharing this file, so committed rows are visible server-side.
    db_path = tmp_path.joinpath("sqlalchemy.db").as_uri()
    backend_uri = ("sqlite://" if is_windows() else "sqlite:////") + db_path[len("file://") :]
    job_store = SqlAlchemyJobStore(backend_uri)
    job1 = job_store.create_job("fn", json.dumps({"owner": user1}), creator=user1)
    job2 = job_store.create_job("fn", json.dumps({"owner": user2}), creator=user2)
    legacy_job = job_store.create_job("fn", json.dumps({"owner": "legacy"}), creator=None)

    def search(auth):
        response = requests.post(
            url=fastapi_client.tracking_uri + "/ajax-api/3.0/jobs/search",
            json={},
            auth=auth,
        )
        response.raise_for_status()
        return {job["job_id"]: job for job in response.json()["jobs"]}

    user1_jobs = search((user1, password1))
    assert set(user1_jobs) == {job1.job_id}
    assert user1_jobs[job1.job_id]["params"] == {"owner": user1}
    assert user1_jobs[job1.job_id]["creator"] == user1

    assert set(search((user2, password2))) == {job2.job_id}

    # Admins keep the unfiltered listing, including jobs with no recorded creator.
    admin_jobs = search((ADMIN_USERNAME, ADMIN_PASSWORD))
    assert {job1.job_id, job2.job_id, legacy_job.job_id} <= set(admin_jobs)


def test_assistant_unauthenticated_access_denied(fastapi_client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.post(
        url=fastapi_client.tracking_uri + "/ajax-api/3.0/mlflow/assistant/chat",
        json={"messages": []},
    )
    assert response.status_code == 401


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_assistant_message_requires_experiment_read_permission(fastapi_client, monkeypatch):
    owner, owner_password = create_user(fastapi_client.tracking_uri)
    other, other_password = create_user(fastapi_client.tracking_uri)
    with User(owner, owner_password, monkeypatch):
        experiment_id = fastapi_client.create_experiment("assistant-message-authz")

    url = fastapi_client.tracking_uri + "/ajax-api/3.0/mlflow/assistant/message"

    def send(auth, **body):
        return requests.post(url, json={"message": "hi", "context": {}, **body}, auth=auth)

    assert send((other, other_password), experiment_id=experiment_id).status_code == 403
    assert send((other, other_password)).status_code == 200
    assert send((owner, owner_password), experiment_id=experiment_id).status_code == 200

    # Bodies the validator can't read pass through to FastAPI, which rejects them with 422.
    other_auth = (other, other_password)
    malformed = requests.post(
        url, data="{", headers={"Content-Type": "application/json"}, auth=other_auth
    )
    assert malformed.status_code == 422
    assert requests.post(url, json=[experiment_id], auth=other_auth).status_code == 422

    grant_role_permission(fastapi_client.tracking_uri, other, "experiment", experiment_id, "READ")
    assert send((other, other_password), experiment_id=experiment_id).status_code == 200


def test_get_online_scoring_configs_with_auth(client, monkeypatch):
    username, password = create_user(client.tracking_uri)

    with User(username, password, monkeypatch):
        experiment_id = client.create_experiment("test_experiment")

        scorer_json = '{"name": "test_scorer", "type": "pyfunc"}'
        response = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "test_scorer",
                "serialized_scorer": scorer_json,
            },
            auth=(username, password),
        )
        scorer_id = response.json()["scorer_id"]

        response = requests.get(
            url=client.tracking_uri + "/ajax-api/3.0/mlflow/scorers/online-configs",
            params={"scorer_ids": scorer_id},
            auth=(username, password),
        )

        assert response.status_code == 200
        data = response.json()
        assert "configs" in data
        assert isinstance(data["configs"], list)


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_online_scoring_config_endpoints_reject_unauthorized_user(client, monkeypatch):
    owner_user, owner_pw = create_user(client.tracking_uri)
    attacker_user, attacker_pw = create_user(client.tracking_uri)

    with User(owner_user, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("online_scoring_auth_exp")

        scorer_json = '{"name": "target_scorer", "type": "pyfunc"}'
        register_resp = _send_rest_tracking_post_request(
            client.tracking_uri,
            "/api/3.0/mlflow/scorers/register",
            json_payload={
                "experiment_id": experiment_id,
                "name": "target_scorer",
                "serialized_scorer": scorer_json,
            },
            auth=(owner_user, owner_pw),
        )
        scorer_id = register_resp.json()["scorer_id"]

        # Under no_permission_auth.ini the default permission is NO_PERMISSIONS, so the
        # attacker (who is never granted access to this experiment) is unauthorized by
        # default. The owner auto-receives MANAGE on the experiment they create.

        # Seed a config so validate_can_read_online_scoring_configs has a row
        # to resolve ownership against (empty results short circuit to allow).
        # sample_rate=0.0 skips the handler's gateway model check on the scorer.
        seed_resp = requests.put(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/online-config",
            json={
                "experiment_id": experiment_id,
                "name": "target_scorer",
                "sample_rate": 0.0,
            },
            auth=(owner_user, owner_pw),
        )
        assert seed_resp.status_code == 200

    for path in (
        "/api/3.0/mlflow/scorers/online-configs",
        "/ajax-api/3.0/mlflow/scorers/online-configs",
    ):
        response = requests.get(
            url=client.tracking_uri + path,
            params={"scorer_ids": scorer_id},
            auth=(attacker_user, attacker_pw),
        )
        assert response.status_code == 403

    for path in (
        "/api/3.0/mlflow/scorers/online-config",
        "/ajax-api/3.0/mlflow/scorers/online-config",
    ):
        response = requests.put(
            url=client.tracking_uri + path,
            json={
                "experiment_id": experiment_id,
                "name": "target_scorer",
                "sample_rate": 0.0,
            },
            auth=(attacker_user, attacker_pw),
        )
        assert response.status_code == 403

    with User(owner_user, owner_pw, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/online-configs",
            params={"scorer_ids": scorer_id},
            auth=(owner_user, owner_pw),
        )
        assert response.status_code == 200

        response = requests.put(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/online-config",
            json={
                "experiment_id": experiment_id,
                "name": "target_scorer",
                "sample_rate": 0.0,
            },
            auth=(owner_user, owner_pw),
        )
        assert response.status_code == 200


def _register_online_scorer(tracking_uri, experiment_id, name, auth):
    scorer_id = _send_rest_tracking_post_request(
        tracking_uri,
        "/api/3.0/mlflow/scorers/register",
        json_payload={
            "experiment_id": experiment_id,
            "name": name,
            "serialized_scorer": json.dumps({"name": name, "type": "pyfunc"}),
        },
        auth=auth,
    ).json()["scorer_id"]
    # sample_rate=0.0 skips the handler's gateway model check on the scorer.
    seeded = requests.put(
        url=tracking_uri + "/api/3.0/mlflow/scorers/online-config",
        json={"experiment_id": experiment_id, "name": name, "sample_rate": 0.0},
        auth=auth,
    )
    assert seeded.status_code == 200
    return scorer_id


def _put_online_config(tracking_uri, experiment_id, name, sample_rate, auth, prefix="api"):
    return requests.put(
        url=f"{tracking_uri}/{prefix}/3.0/mlflow/scorers/online-config",
        json={"experiment_id": experiment_id, "name": name, "sample_rate": sample_rate},
        auth=auth,
    ).status_code


def _get_online_configs(tracking_uri, scorer_ids, auth, prefix="api"):
    return requests.get(
        url=f"{tracking_uri}/{prefix}/3.0/mlflow/scorers/online-configs",
        params={"scorer_ids": scorer_ids},
        auth=auth,
    ).status_code


@pytest.mark.parametrize("prefix", ["api", "ajax-api"])
def test_online_scoring_config_endpoints_honor_a_scorer_deny(client, monkeypatch, prefix):
    owner, owner_pw = create_user(client.tracking_uri)
    editor, editor_pw = create_user(client.tracking_uri)
    uri = client.tracking_uri
    auth = (editor, editor_pw)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment(f"online_scoring_scorer_deny_{prefix}")
    denied_id = _register_online_scorer(uri, experiment_id, "denied", (owner, owner_pw))
    allowed_id = _register_online_scorer(uri, experiment_id, "allowed", (owner, owner_pw))
    _grant_experiment_permission(
        uri, experiment_id, editor, "EDIT", auth=(ADMIN_USERNAME, ADMIN_PASSWORD)
    )

    # EDIT on the experiment is enough while the scorer carries no grant of its own, and a READ
    # grant on the scorer does not take that away: only a DENY does.
    grant_role_permission(
        uri, editor, "scorer", auth_module.store._scorer_pattern(experiment_id, "allowed"), "READ"
    )
    for name, scorer_id in (("denied", denied_id), ("allowed", allowed_id)):
        assert _put_online_config(uri, experiment_id, name, 0.0, auth, prefix) == 200
        assert _get_online_configs(uri, [scorer_id], auth, prefix) == 200

    grant_role_permission(
        uri, editor, "scorer", auth_module.store._scorer_pattern(experiment_id, "denied"), "DENY"
    )

    # The DENY stops turning the scorer off and on, and reading its config...
    assert _put_online_config(uri, experiment_id, "denied", 0.0, auth, prefix) == 403
    assert _put_online_config(uri, experiment_id, "denied", 1.0, auth, prefix) == 403
    assert _get_online_configs(uri, [denied_id], auth, prefix) == 403
    # ...including in a request that also names a scorer the caller may read...
    assert _get_online_configs(uri, [allowed_id, denied_id], auth, prefix) == 403
    # ...but not for the other scorer in the same experiment.
    assert _put_online_config(uri, experiment_id, "allowed", 0.0, auth, prefix) == 200
    assert _get_online_configs(uri, [allowed_id], auth, prefix) == 200


@pytest.mark.parametrize("prefix", ["api", "ajax-api"])
def test_online_scoring_config_endpoints_honor_a_scorer_version_deny(client, monkeypatch, prefix):
    owner, owner_pw = create_user(client.tracking_uri)
    editor, editor_pw = create_user(client.tracking_uri)
    uri = client.tracking_uri
    auth = (editor, editor_pw)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment(f"online_scoring_version_deny_{prefix}")
    scorer_id = _register_online_scorer(uri, experiment_id, "target", (owner, owner_pw))
    _grant_experiment_permission(
        uri, experiment_id, editor, "EDIT", auth=(ADMIN_USERNAME, ADMIN_PASSWORD)
    )
    assert _put_online_config(uri, experiment_id, "target", 0.0, auth, prefix) == 200
    assert _get_online_configs(uri, [scorer_id], auth, prefix) == 200

    grant_role_permission(uri, editor, "scorer_version", "*", "DENY")

    assert _put_online_config(uri, experiment_id, "target", 0.0, auth, prefix) == 403
    assert _put_online_config(uri, experiment_id, "target", 1.0, auth, prefix) == 403
    assert _get_online_configs(uri, [scorer_id], auth, prefix) == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_online_scoring_configs_of_a_deleted_experiment_are_gated_not_rejected(client, monkeypatch):
    owner, owner_pw = create_user(client.tracking_uri)
    other, other_pw = create_user(client.tracking_uri)
    uri = client.tracking_uri
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("online_scoring_deleted_experiment")
    scorer_id = _register_online_scorer(uri, experiment_id, "target", (owner, owner_pw))
    # With no default permission, only the owner can read the experiment.
    with User(owner, owner_pw, monkeypatch):
        client.delete_experiment(experiment_id)

    # The gate decides from permissions only, whatever state the experiment is in.
    assert _get_online_configs(uri, [scorer_id], (owner, owner_pw)) == 200
    assert _get_online_configs(uri, [scorer_id], (other, other_pw)) == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("veto", ["scorer", "scorer_version"])
def test_online_scoring_configs_deleted_experiment_retains_veto(client, monkeypatch, veto):
    uri = client.tracking_uri
    owner, owner_pw = create_user(uri)
    reader, reader_pw = create_user(uri)
    other, other_pw = create_user(uri)
    with User(owner, owner_pw, monkeypatch):
        e = client.create_experiment("online_deleted_veto")
    sid = _register_online_scorer(uri, e, "a/b", (owner, owner_pw))
    grant_role_permission(uri, reader, "experiment", e, "READ")
    grant_role_permission(
        uri,
        reader,
        veto,
        auth_module.store._scorer_pattern(e, "a/b") if veto == "scorer" else "*",
        "DENY",
    )
    for deleted in (False, True):
        if deleted:
            with User(owner, owner_pw, monkeypatch):
                client.delete_experiment(e)
        for prefix in ("api", "ajax-api"):
            assert _get_online_configs(uri, [sid], (reader, reader_pw), prefix) == 403
            assert _get_online_configs(uri, [sid], (owner, owner_pw), prefix) == 200
            assert _get_online_configs(uri, [sid], (other, other_pw), prefix) == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_scorer_stop_works_for_experiment_editor_without_scorer_grant(client, monkeypatch):
    uri = client.tracking_uri
    owner, owner_pw = create_user(uri)
    editor, editor_pw = create_user(uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    mlflow.set_tracking_uri(uri)
    _create_gateway_endpoint(uri, "judge", (owner, owner_pw))
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("stop_without_scorer_grant")
        started = (
            Guidelines(name="target", guidelines=["Be helpful"], model="gateway:/judge")
            .register(experiment_id=experiment_id)
            .start(
                sampling_config=ScorerSamplingConfig(sample_rate=0.5, filter_string="status = 'OK'")
            )
        )
        assert started.sample_rate == 0.5

    _grant_experiment_permission(uri, experiment_id, editor, "EDIT", auth=admin_auth)
    scorer_grant = {
        "username": editor,
        "resource_type": "scorer",
        "resource_id": auth_module.store._scorer_pattern(experiment_id, "target"),
    }
    requests.post(
        f"{uri}/api/3.0/mlflow/users/permissions/grant",
        json={**scorer_grant, "permission": "READ"},
        auth=admin_auth,
    ).raise_for_status()
    with User(editor, editor_pw, monkeypatch):
        loaded = get_scorer(name="target", experiment_id=experiment_id)
    requests.post(
        f"{uri}/api/3.0/mlflow/users/permissions/revoke", json=scorer_grant, auth=admin_auth
    ).raise_for_status()

    # Loading the updated scorer to return it is denied, but only after the new config is stored
    with User(editor, editor_pw, monkeypatch):
        with pytest.raises(MlflowException, match="Permission denied"):
            loaded.stop()

    with User(owner, owner_pw, monkeypatch):
        stored = get_scorer(name="target", experiment_id=experiment_id)
    assert (stored.sample_rate, stored.filter_string) == (0.0, "status = 'OK'")


def test_online_scoring_config_of_a_scorer_with_no_versions_left_stays_readable(
    client, monkeypatch
):
    owner, owner_pw = create_user(client.tracking_uri)
    reader, reader_pw = create_user(client.tracking_uri)
    uri = client.tracking_uri
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("online_scoring_no_versions")
    scorer_id = _register_online_scorer(uri, experiment_id, "target", (owner, owner_pw))
    # Deleting the only version by number keeps the scorer, and its config, in place.
    deleted = requests.delete(
        f"{uri}/api/3.0/mlflow/scorers/delete",
        json={"experiment_id": experiment_id, "name": "target", "version": 1},
        auth=(owner, owner_pw),
    )
    assert deleted.status_code == 200
    _grant_experiment_permission(
        uri, experiment_id, reader, "READ", auth=(ADMIN_USERNAME, ADMIN_PASSWORD)
    )

    assert _get_online_configs(uri, [scorer_id], (reader, reader_pw)) == 200


def test_list_users(client):
    username1, password1 = create_user(client.tracking_uri)
    username2, _password2 = create_user(client.tracking_uri)

    # Admin can list all users
    response = requests.get(
        url=client.tracking_uri + LIST_USERS,
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    assert response.status_code == 200
    data = response.json()
    assert "users" in data
    usernames = [u["username"] for u in data["users"]]
    assert ADMIN_USERNAME in usernames
    assert username1 in usernames
    assert username2 in usernames
    for user in data["users"]:
        assert "id" in user
        assert "username" in user
        assert "password" not in user
        assert "password_hash" not in user

    # Unauthenticated request should fail
    response = requests.get(url=client.tracking_uri + LIST_USERS)
    assert response.status_code == 401

    # Any authenticated user may list users (the review-queue assignment UI
    # needs the roster); assigning a reviewer still requires elevated permission.
    response = requests.get(
        url=client.tracking_uri + LIST_USERS,
        auth=(username1, password1),
    )
    assert response.status_code == 200
    assert username1 in [u["username"] for u in response.json()["users"]]

    # Ajax API path should also work for admin
    response = requests.get(
        url=client.tracking_uri + AJAX_LIST_USERS,
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    assert response.status_code == 200
    data = response.json()
    assert "users" in data
    assert len(data["users"]) >= 3


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY": Fernet.generate_key().decode("utf-8")}],
    indirect=True,
)
def test_webhook_admin_only_permissions(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)

    # Non-admin: create webhook should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + "/api/2.0/mlflow/webhooks",
            json={
                "name": "test-webhook",
                "url": "https://example.com/webhook",
                "events": [{"entity": "MODEL_VERSION", "action": "CREATED"}],
            },
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Non-admin: list webhooks should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + "/api/2.0/mlflow/webhooks",
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin: create webhook should succeed
    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/webhooks",
        json={
            "name": "admin-webhook",
            "url": "https://example.com/webhook",
            "events": [{"entity": "MODEL_VERSION", "action": "CREATED"}],
        },
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()
    webhook_id = response.json()["webhook"]["webhook_id"]

    # Admin: list webhooks should succeed
    response = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow/webhooks",
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()

    # Non-admin: get webhook should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.get(
            url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin: get webhook should succeed
    response = requests.get(
        url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()

    # Non-admin: update webhook should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.patch(
            url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
            json={"name": "updated-name"},
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin: update webhook should succeed
    response = requests.patch(
        url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
        json={"name": "updated-name"},
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()

    # Non-admin: test webhook should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.post(
            url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}/test",
            json={},
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin: test webhook should succeed
    response = requests.post(
        url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}/test",
        json={},
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()

    # Non-admin: delete webhook should be forbidden
    with User(user1, password1, monkeypatch):
        response = requests.delete(
            url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
            auth=(user1, password1),
        )
        assert response.status_code == 403

    # Admin: delete webhook should succeed
    response = requests.delete(
        url=client.tracking_uri + f"/api/2.0/mlflow/webhooks/{webhook_id}",
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    response.raise_for_status()


# -- Unit tests for _authenticate_fastapi_request --


@pytest.fixture
def mock_auth_store():
    if auth_module._USER_AUTH_CACHE is not None:
        with auth_module._USER_AUTH_CACHE_LOCK:
            auth_module._USER_AUTH_CACHE.clear()
    with mock.patch("mlflow.server.auth.store") as mock_store:
        mock_store.get_user.side_effect = lambda username: mock.Mock(username=username)
        mock_store.authenticate_user.return_value = True
        yield mock_store
    if auth_module._USER_AUTH_CACHE is not None:
        with auth_module._USER_AUTH_CACHE_LOCK:
            auth_module._USER_AUTH_CACHE.clear()


@pytest.fixture
def mock_auth_config():
    with mock.patch("mlflow.server.auth.auth_config") as mock_config:
        mock_config.admin_username = "admin"
        yield mock_config


@pytest.fixture
def enable_auth_cache():
    # The credential cache is disabled by default; cache-behavior tests must opt in.
    cache = TTLCache(maxsize=10000, ttl=60)
    with mock.patch("mlflow.server.auth._USER_AUTH_CACHE", cache):
        yield cache


def _make_request(path, authorization=None, mlflow_authorization=None, *, scope_path=None):
    request = mock.Mock()
    request.scope = {"path": scope_path or path}
    request.url.path = path
    request.headers = {}
    if authorization:
        request.headers["Authorization"] = authorization
    if mlflow_authorization:
        request.headers["X-MLflow-Authorization"] = mlflow_authorization
    return request


# -- Basic auth with internal token (trusted internal requests) --


def test_get_fastapi_request_path_prefers_scope_path():
    request = _make_request("/reconstructed/path", scope_path="/routed/path")

    assert get_routed_asgi_path(request) == "/routed/path"


@pytest.mark.parametrize("scope", [None, {}, {"path": ""}, {"path": 123}])
def test_get_fastapi_request_path_falls_back_to_url(scope):
    request = _make_request("/reconstructed/path")
    request.scope = scope

    assert get_routed_asgi_path(request) == "/reconstructed/path"


def test_basic_auth_with_internal_token_returns_user(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request("/gateway/mlflow/v1/chat", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.get_user.assert_called_once_with("alice")
    mock_auth_store.authenticate_user.assert_not_called()


def test_gateway_internal_token_honored_under_custom_authorization(
    mock_auth_store, mock_auth_config, monkeypatch
):
    # A custom authorization_function does not consult the internal gateway token, so the public
    # entry point checks the token before dispatching to it -- otherwise a server-internal caller
    # (e.g. the Assistant's gateway provider) would get 401 on a custom-auth deployment.
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    mock_auth_config.authorization_function = "custom_auth:authorize"
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request("/gateway/mlflow/v1/chat", mlflow_authorization=f"Basic {credentials}")

    with mock.patch("mlflow.server.auth._authenticate_custom_for_fastapi") as mock_custom:
        user = authenticate_fastapi_request_user(request)

    assert user.username == "alice"
    mock_custom.assert_not_called()


def test_basic_auth_with_internal_token_deleted_user_returns_none(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    mock_auth_store.get_user.side_effect = MlflowException("User not found")
    credentials = base64.b64encode(b"deleted_user:internal-secret").decode("ascii")
    request = _make_request("/gateway/mlflow/v1/chat", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user is None


def test_basic_auth_with_internal_token_uses_scope_path(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request(
        "/gateway/mlflow/v1/chat",
        f"Basic {credentials}",
        scope_path="/api/3.0/mlflow/experiments/list",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "internal-secret")
    mock_auth_store.get_user.assert_called_once_with("alice")


# -- Assistant delegation credential (user-scoped, honored on any route) --


def test_delegation_credential_authenticates_on_a_non_gateway_route(
    mock_auth_store, mock_auth_config, monkeypatch
):
    # Unlike the gateway token, the delegation credential is honored on any route: the classic REST
    # API an Assistant tool calls is not under /gateway/.
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    request = _make_request("/api/2.0/mlflow/experiments/search")
    request.headers[ASSISTANT_DELEGATION_HEADER] = mint_delegation_credential("alice")

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.get_user.assert_called_once_with("alice")
    mock_auth_store.authenticate_user.assert_not_called()


def test_delegation_credential_tampered_signature_is_not_authenticated(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    head, sig = mint_delegation_credential("alice").rsplit(":", 1)
    request = _make_request("/api/2.0/mlflow/experiments/search")
    request.headers[ASSISTANT_DELEGATION_HEADER] = (
        f"{head}:{sig[:-1]}{'A' if sig[-1] != 'A' else 'B'}"
    )

    assert _authenticate_fastapi_request(request) is None


def test_delegation_credential_deleted_user_is_not_authenticated(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    mock_auth_store.get_user.side_effect = MlflowException("User not found")
    request = _make_request("/api/2.0/mlflow/experiments/search")
    request.headers[ASSISTANT_DELEGATION_HEADER] = mint_delegation_credential("ghost")

    assert _authenticate_fastapi_request(request) is None


def test_delegation_credential_honored_under_custom_authorization(
    mock_auth_store, mock_auth_config, monkeypatch
):
    # A custom authorization_function does not know about the delegation credential, so the public
    # entry point checks it before dispatching to that function (mirroring the gateway token).
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    mock_auth_config.authorization_function = "custom_auth:authorize"
    request = _make_request("/api/2.0/mlflow/experiments/search")
    request.headers[ASSISTANT_DELEGATION_HEADER] = mint_delegation_credential("alice")

    with mock.patch("mlflow.server.auth._authenticate_custom_for_fastapi") as mock_custom:
        user = authenticate_fastapi_request_user(request)

    assert user.username == "alice"
    mock_custom.assert_not_called()


def test_delegation_credential_authenticates_flask_route(mock_auth_store, monkeypatch):
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    credential = mint_delegation_credential("alice")
    with auth_module.app.test_request_context(
        "/api/2.0/mlflow/experiments/search",
        headers={ASSISTANT_DELEGATION_HEADER: credential},
    ):
        authorization = _authenticate_flask_delegation_token()

    assert authorization is not None
    assert authorization.username == "alice"
    mock_auth_store.get_user.assert_called_once_with("alice")


def test_delegation_credential_flask_rejects_invalid_signature(mock_auth_store, monkeypatch):
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    with auth_module.app.test_request_context(
        "/api/2.0/mlflow/experiments/search",
        headers={ASSISTANT_DELEGATION_HEADER: "v1:alice:99999999999999:not-a-valid-signature"},
    ):
        assert _authenticate_flask_delegation_token() is None


def test_delegation_credential_flask_rejects_deleted_user(mock_auth_store, monkeypatch):
    monkeypatch.setenv(_MLFLOW_ASSISTANT_DELEGATION_SIGNING_KEY.name, "signing-secret")
    mock_auth_store.get_user.side_effect = MlflowException("User not found")
    credential = mint_delegation_credential("ghost")
    with auth_module.app.test_request_context(
        "/api/2.0/mlflow/experiments/search",
        headers={ASSISTANT_DELEGATION_HEADER: credential},
    ):
        assert _authenticate_flask_delegation_token() is None


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE": "true"}],
    indirect=True,
)
def test_malformed_host_does_not_skip_fastapi_auth(fastapi_client, monkeypatch):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.post(
        url=fastapi_client.tracking_uri + "/ajax-api/3.0/jobs/search",
        headers={"Host": "example.com/health?x="},
        json={},
    )

    assert response.status_code == 401


def test_basic_auth_with_wrong_password_falls_through_to_authenticate(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    credentials = base64.b64encode(b"alice:wrong-password").decode("ascii")
    request = _make_request("/gateway/mlflow/v1/chat", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "wrong-password")


def test_basic_auth_internal_token_rejected_on_non_gateway_route(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request("/api/3.0/mlflow/experiments/list", f"Basic {credentials}")

    _authenticate_fastapi_request(request)

    # Internal token should NOT be accepted on non-gateway routes — falls through
    # to store.authenticate_user instead
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "internal-secret")


def test_basic_auth_no_internal_token_uses_normal_auth(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request("/gateway/mlflow/v1/chat", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


# -- X-MLflow-Authorization header for gateway routes (OpenAI-protocol coding agents) --


def test_gateway_auth_header_authenticates(mock_auth_store, mock_auth_config, monkeypatch):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        mlflow_authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_gateway_auth_header_takes_precedence_over_bearer(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        authorization="Bearer sk-provider-key",
        mlflow_authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_gateway_auth_header_ignored_on_non_gateway_route(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/api/3.0/mlflow/experiments/list",
        authorization="Bearer sk-provider-key",
        mlflow_authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user is None
    mock_auth_store.authenticate_user.assert_not_called()


def test_gateway_basic_auth_still_works_without_new_header(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_gateway_auth_header_honors_internal_token(mock_auth_store, mock_auth_config, monkeypatch):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        mlflow_authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.get_user.assert_called_once_with("alice")
    mock_auth_store.authenticate_user.assert_not_called()


def test_gateway_auth_header_honored_under_static_prefix(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/myprefix")
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/myprefix/gateway/proxy/my-endpoint/v1/responses",
        authorization="Bearer sk-provider-key",
        mlflow_authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_gateway_internal_token_not_honored_on_non_gateway_prefixed_route(
    mock_auth_store, mock_auth_config, monkeypatch
):
    # The internal token must not become a master password for non-gateway routes.
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "internal-secret")
    monkeypatch.setenv(STATIC_PREFIX_ENV_VAR, "/myprefix")
    mock_auth_store.authenticate_user.return_value = False
    credentials = base64.b64encode(b"alice:internal-secret").decode("ascii")
    request = _make_request(
        "/myprefix/ajax-api/3.0/jobs/search",
        authorization=f"Basic {credentials}",
    )

    user = _authenticate_fastapi_request(request)

    assert user is None
    mock_auth_store.get_user.assert_not_called()
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "internal-secret")


def test_gateway_auth_header_malformed_returns_none(mock_auth_store, mock_auth_config):
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        mlflow_authorization="garbage-not-basic",
    )

    user = _authenticate_fastapi_request(request)

    assert user is None


def test_gateway_empty_auth_header_falls_back_to_authorization(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request(
        "/gateway/proxy/my-endpoint/v1/responses",
        authorization=f"Basic {credentials}",
    )
    # A present-but-empty X-MLflow-Authorization must not shadow a valid Authorization.
    request.headers["X-MLflow-Authorization"] = ""

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


# -- Standard Basic auth --


def test_fastapi_valid_basic_auth(mock_auth_store, mock_auth_config, monkeypatch):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request("/api/3.0/mlflow/experiments/list", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user.username == "alice"
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_fastapi_invalid_basic_auth(mock_auth_store, mock_auth_config, monkeypatch):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    mock_auth_store.authenticate_user.return_value = False
    credentials = base64.b64encode(b"alice:wrong").decode("ascii")
    request = _make_request("/api/3.0/mlflow/experiments/list", f"Basic {credentials}")

    user = _authenticate_fastapi_request(request)

    assert user is None


# -- Non-Basic auth schemes --


def test_bearer_returns_none(mock_auth_store, mock_auth_config, monkeypatch):
    monkeypatch.setenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, "abc123")
    request = _make_request("/gateway/mlflow/v1/chat", "Bearer abc123")

    user = _authenticate_fastapi_request(request)

    assert user is None
    mock_auth_store.get_user.assert_not_called()


# -- No auth header --


def test_fastapi_no_authorization_header(mock_auth_store, mock_auth_config):
    request = _make_request("/api/3.0/mlflow/experiments/list")

    user = _authenticate_fastapi_request(request)

    assert user is None


def test_fastapi_malformed_authorization_header(mock_auth_store, mock_auth_config):
    request = _make_request("/api/3.0/mlflow/experiments/list", "garbage")

    user = _authenticate_fastapi_request(request)

    assert user is None


# -- Basic auth credential cache --


def test_basic_auth_caches_successful_credentials(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    request = _make_request("/api/3.0/mlflow/experiments/list", f"Basic {credentials}")

    user_a = _authenticate_fastapi_request(request)
    user_b = _authenticate_fastapi_request(request)

    assert user_a.username == "alice"
    assert user_b.username == "alice"
    # Both PBKDF2 check and user fetch should run exactly once across the two requests.
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")
    mock_auth_store.get_user.assert_called_once_with("alice")


def test_basic_auth_cache_does_not_store_failed_credentials(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    mock_auth_store.authenticate_user.return_value = False
    credentials = base64.b64encode(b"alice:wrong").decode("ascii")
    request = _make_request("/api/3.0/mlflow/experiments/list", f"Basic {credentials}")

    assert _authenticate_fastapi_request(request) is None
    assert _authenticate_fastapi_request(request) is None
    assert mock_auth_store.authenticate_user.call_count == 2


def test_basic_auth_cache_keyed_by_username_and_password(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    alice = base64.b64encode(b"alice:password123").decode("ascii")
    bob = base64.b64encode(b"bob:password123").decode("ascii")
    alice_wrong = base64.b64encode(b"alice:other-password").decode("ascii")

    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {bob}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice_wrong}"))

    assert mock_auth_store.authenticate_user.call_args_list == [
        mock.call("alice", "password123"),
        mock.call("bob", "password123"),
        mock.call("alice", "other-password"),
    ]


def test_basic_auth_returns_none_when_user_deleted_between_authenticate_and_get(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    # TOCTOU: authenticate_user returned True but the user disappeared before get_user.
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    mock_auth_store.get_user.side_effect = MlflowException("User not found")
    credentials = base64.b64encode(b"ghost:password123").decode("ascii")
    request = _make_request("/x", f"Basic {credentials}")

    # Flask and FastAPI paths both must treat this as an auth failure, not surface
    # a 500 and, critically, must not cache the (ghost, password123) pair.
    assert _authenticate_fastapi_request(request) is None
    if auth_module._USER_AUTH_CACHE is not None:
        assert (
            auth_module._auth_cache_key("ghost", "password123") not in auth_module._USER_AUTH_CACHE
        )


def test_flask_basic_auth_skips_get_user_when_cache_disabled(
    mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    fake_flask_request = mock.Mock()
    fake_flask_request.authorization.username = "alice"
    fake_flask_request.authorization.password = "password123"

    with (
        mock.patch("mlflow.server.auth._USER_AUTH_CACHE", None),
        mock.patch("mlflow.server.auth.request", fake_flask_request),
    ):
        result = auth_module.authenticate_request_basic_auth()

    assert result is fake_flask_request.authorization
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")
    # Cache disabled + Flask path only needs the yes/no answer → no user fetch.
    mock_auth_store.get_user.assert_not_called()


@pytest.mark.parametrize("is_admin", [True, False])
def test_flask_basic_auth_rejects_legacy_default_password_for_admins(
    mock_auth_store, mock_auth_config, monkeypatch, caplog, is_admin
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    mock_auth_store.get_user.side_effect = lambda username: mock.Mock(
        username=username, is_admin=is_admin
    )
    fake_flask_request = mock.Mock()
    fake_flask_request.authorization.username = "admin"
    fake_flask_request.authorization.password = "password1234"
    challenge = object()

    with (
        mock.patch("mlflow.server.auth._USER_AUTH_CACHE", None),
        mock.patch("mlflow.server.auth.request", fake_flask_request),
        mock.patch("mlflow.server.auth.make_basic_auth_response", return_value=challenge),
        caplog.at_level(logging.WARNING, logger=auth_module.__name__),
    ):
        result = auth_module.authenticate_request_basic_auth()

    mock_auth_store.authenticate_user.assert_called_once_with("admin", "password1234")
    mock_auth_store.get_user.assert_called_once_with("admin")
    rejected = [r for r in caplog.records if "Rejected a login by admin user 'admin'" in r.message]
    if is_admin:
        assert result is challenge
        assert len(rejected) == 1
    else:
        assert result is fake_flask_request.authorization
        assert not rejected


@pytest.mark.parametrize("cache_enabled", [True, False])
def test_fastapi_basic_auth_rejects_legacy_default_password_for_admins(
    mock_auth_store, mock_auth_config, monkeypatch, caplog, cache_enabled
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    mock_auth_store.get_user.side_effect = lambda username: mock.Mock(
        username=username, is_admin=True
    )
    credentials = base64.b64encode(b"admin:password1234").decode("ascii")
    cache = TTLCache(maxsize=10, ttl=60) if cache_enabled else None

    with (
        mock.patch("mlflow.server.auth._USER_AUTH_CACHE", cache),
        caplog.at_level(logging.WARNING, logger=auth_module.__name__),
    ):
        assert _authenticate_fastapi_request(_make_request("/x", f"Basic {credentials}")) is None

    mock_auth_store.authenticate_user.assert_called_once_with("admin", "password1234")
    assert any("Rejected a login by admin user 'admin'" in r.message for r in caplog.records)
    if cache_enabled:
        # The rejected credential must not be cached as valid.
        assert auth_module._auth_cache_key("admin", "password1234") not in cache


def test_flask_basic_auth_shares_cache_with_fastapi_path(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    # Prime the cache via the FastAPI path.
    credentials = base64.b64encode(b"alice:password123").decode("ascii")
    _authenticate_fastapi_request(_make_request("/x", f"Basic {credentials}"))
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")

    # A subsequent Flask-side call for the same credentials must be served from
    # cache — no second PBKDF2 verification, no second user fetch.
    fake_flask_request = mock.Mock()
    fake_flask_request.authorization.username = "alice"
    fake_flask_request.authorization.password = "password123"
    with mock.patch("mlflow.server.auth.request", fake_flask_request):
        result = auth_module.authenticate_request_basic_auth()

    assert result is fake_flask_request.authorization
    mock_auth_store.authenticate_user.assert_called_once_with("alice", "password123")


def test_invalidate_user_auth_cache_drops_only_matching_username(
    enable_auth_cache, mock_auth_store, mock_auth_config, monkeypatch
):
    monkeypatch.delenv(_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.name, raising=False)
    alice = base64.b64encode(b"alice:password123").decode("ascii")
    alice_alt = base64.b64encode(b"alice:other-password").decode("ascii")
    bob = base64.b64encode(b"bob:password123").decode("ascii")

    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice_alt}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {bob}"))
    assert mock_auth_store.authenticate_user.call_count == 3

    auth_module._invalidate_user_auth_cache("alice")

    # Alice's two cached credentials are re-checked; bob's cache entry stays hot.
    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {alice_alt}"))
    _authenticate_fastapi_request(_make_request("/x", f"Basic {bob}"))
    assert mock_auth_store.authenticate_user.call_count == 5


def _create_trace(tracking_uri: str, experiment_id: str, auth: tuple[str, str]) -> str:
    """Create a trace and return its request_id."""
    resp = requests.post(
        url=tracking_uri + "/api/2.0/mlflow/traces",
        json={
            "experiment_id": experiment_id,
            "timestamp_ms": int(time.time() * 1000),
            "execution_time_ms": 10,
            "status": "OK",
            "request_metadata": [],
            "tags": [],
        },
        auth=auth,
    )
    resp.raise_for_status()
    return resp.json()["trace_info"]["request_id"]


def _grant_experiment_permission(
    tracking_uri: str,
    experiment_id: str,
    username: str,
    permission: str,
    auth: tuple[str, str],
) -> None:
    # ``grant`` is not upsert — issue a best-effort revoke first so this helper
    # behaves like the legacy upsert semantics tests relied on.
    requests.post(
        url=tracking_uri + "/api/3.0/mlflow/users/permissions/revoke",
        json={
            "username": username,
            "resource_type": "experiment",
            "resource_id": experiment_id,
        },
        auth=auth,
    )
    _send_rest_tracking_post_request(
        tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        json_payload={
            "username": username,
            "resource_type": "experiment",
            "resource_id": experiment_id,
            "permission": permission,
        },
        auth=auth,
    )


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_search_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_search_test")

    # user2 has no grant; default_permission=NO_PERMISSIONS denies access

    # user1 can search traces
    resp = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow/traces",
        params={"experiment_ids": [experiment_id]},
        auth=(user1, password1),
    )
    assert resp.status_code == 200

    # user2 is denied
    resp = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow/traces",
        params={"experiment_ids": [experiment_id]},
        auth=(user2, password2),
    )
    assert resp.status_code == 403

    # Grant READ; user2 can now search
    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    resp = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow/traces",
        params={"experiment_ids": [experiment_id]},
        auth=(user2, password2),
    )
    assert resp.status_code == 200


def test_trace_delete_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_delete_test")

    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )

    def delete_traces(auth):
        return requests.post(
            url=client.tracking_uri + "/api/2.0/mlflow/traces/delete-traces",
            json={
                "experiment_id": experiment_id,
                "max_timestamp_millis": 9999999999999,
            },
            auth=auth,
        )

    # user2 with READ is denied
    assert delete_traces((user2, password2)).status_code == 403

    # user1 (MANAGE) can delete
    assert delete_traces((user1, password1)).status_code == 200

    # Upgrade user2 to MANAGE; now allowed
    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "MANAGE", (user1, password1)
    )
    assert delete_traces((user2, password2)).status_code == 200


def test_trace_tag_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_tag_test")

    request_id = _create_trace(client.tracking_uri, experiment_id, (user1, password1))

    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )

    def set_tag(auth):
        return requests.patch(
            url=client.tracking_uri + f"/api/2.0/mlflow/traces/{request_id}/tags",
            json={"key": "env", "value": "test"},
            auth=auth,
        )

    def delete_tag(auth):
        return requests.delete(
            url=client.tracking_uri + f"/api/2.0/mlflow/traces/{request_id}/tags",
            json={"key": "env"},
            auth=auth,
        )

    # READ is not enough for tag mutation
    assert set_tag((user2, password2)).status_code == 403
    assert delete_tag((user2, password2)).status_code == 403

    # Upgrade to EDIT; tag operations now allowed
    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "EDIT", (user1, password1)
    )
    assert set_tag((user2, password2)).status_code == 200
    assert delete_tag((user2, password2)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_get_info_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_get_info_test")

    request_id = _create_trace(client.tracking_uri, experiment_id, (user1, password1))

    # user2 has no grant; default_permission=NO_PERMISSIONS denies access

    def get_info(auth):
        return requests.get(
            url=client.tracking_uri + f"/api/2.0/mlflow/traces/{request_id}/info",
            auth=auth,
        )

    # user2 with no grant is denied
    assert get_info((user2, password2)).status_code == 403

    # user1 can read
    assert get_info((user1, password1)).status_code == 200

    # Grant READ; user2 can now read
    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    assert get_info((user2, password2)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_get_v3_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_get_v3_test")

    trace_id = _create_trace(client.tracking_uri, experiment_id, (user1, password1))

    # user2 has no grant; default_permission=NO_PERMISSIONS denies access

    def get_trace_v3(auth):
        return requests.get(
            url=client.tracking_uri + f"/api/3.0/mlflow/traces/{trace_id}",
            auth=auth,
        )

    assert get_trace_v3((user2, password2)).status_code == 403
    assert get_trace_v3((user1, password1)).status_code == 200

    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    assert get_trace_v3((user2, password2)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("api_version", ["2.0", "3.0"])
def test_trace_artifact_authorization(
    client: MlflowClient, monkeypatch: pytest.MonkeyPatch, api_version: str
):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment(f"trace_artifact_authz_test_v{api_version}")

    request_id = _create_trace(client.tracking_uri, experiment_id, (user1, password1))

    def get_artifact(auth):
        return requests.get(
            url=client.tracking_uri + f"/ajax-api/{api_version}/mlflow/get-trace-artifact",
            params={"request_id": request_id},
            auth=auth,
        )

    # user1 (owner) should be able to access the artifact endpoint (may be 404 if
    # no artifact has been uploaded, but should NOT be 403)
    assert get_artifact((user1, password1)).status_code != 403

    # user2 has no permission on the experiment, expect 403
    assert get_artifact((user2, password2)).status_code == 403

    # Grant READ; user2 can now access the artifact endpoint
    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    assert get_artifact((user2, password2)).status_code != 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_batch_get_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_batch_get_test")

    trace_id = _create_trace(client.tracking_uri, experiment_id, (user1, password1))

    # user2 has no experiment grants at all; the validator checks whether the
    # caller has any readable experiments and denies with 403 if the set is empty.

    def batch_get(auth):
        return requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/traces/batchGetInfos",
            json={"trace_ids": [trace_id]},
            auth=auth,
        )

    assert batch_get((user2, password2)).status_code == 403
    assert batch_get((user1, password1)).status_code == 200

    with User(user1, password1, monkeypatch):
        unrelated_experiment_id = client.create_experiment("unrelated_trace_batch_get_test")
    _grant_experiment_permission(
        client.tracking_uri, unrelated_experiment_id, user2, "READ", (user1, password1)
    )
    response = batch_get((user2, password2))
    assert response.status_code == 200
    assert response.json().get("trace_infos", []) == []

    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    assert batch_get((user2, password2)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_link_to_run_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        exp_a = client.create_experiment("link_test_exp_a")
        exp_b = client.create_experiment("link_test_exp_b")

    trace_id = _create_trace(client.tracking_uri, exp_b, (user1, password1))

    with User(user1, password1, monkeypatch):
        run = client.create_run(exp_a)
    run_id = run.info.run_id

    # user2: UPDATE on exp_a but no grant on exp_b → denied (can't read traces in B)
    # default_permission=NO_PERMISSIONS means absence of a grant on exp_b is a deny
    _grant_experiment_permission(client.tracking_uri, exp_a, user2, "EDIT", (user1, password1))

    def link(auth):
        return requests.post(
            url=client.tracking_uri + "/api/2.0/mlflow/traces/link-to-run",
            json={"trace_ids": [trace_id], "run_id": run_id},
            auth=auth,
        )

    assert link((user2, password2)).status_code == 403

    # Grant READ on exp_b → now allowed
    _grant_experiment_permission(client.tracking_uri, exp_b, user2, "READ", (user1, password1))
    assert link((user2, password2)).status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_trace_search_v3_permission(client, monkeypatch):
    user1, password1 = create_user(client.tracking_uri)
    user2, password2 = create_user(client.tracking_uri)

    with User(user1, password1, monkeypatch):
        experiment_id = client.create_experiment("trace_search_v3_test")

    # user2 has no grant; default_permission=NO_PERMISSIONS denies access

    def search_v3(auth):
        return requests.post(
            url=client.tracking_uri + "/api/3.0/mlflow/traces/search",
            json={
                "locations": [{"mlflow_experiment": {"experiment_id": experiment_id}}],
            },
            auth=auth,
        )

    assert search_v3((user2, password2)).status_code == 403
    assert search_v3((user1, password1)).status_code == 200

    _grant_experiment_permission(
        client.tracking_uri, experiment_id, user2, "READ", (user1, password1)
    )
    assert search_v3((user2, password2)).status_code == 200


_MCP_AJAX_PREFIX = "/ajax-api/3.0/mlflow/mcp-servers"
_MCP_REST_PREFIX = "/api/3.0/mlflow/mcp-servers"

_MCP_SUBPATHS = [
    "",
    "/com.test/my-server",
    "/my-server/versions",
    "/my-server/versions/1",
    "/my-server/versions/1/tags",
    "/my-server/versions/1/tags/k",
    "/endpoints",
    "/my-server/endpoints",
    "/my-server/endpoints/123",
    "/my-server/tags",
    "/my-server/tags/k",
    "/my-server/aliases",
    "/my-server/aliases/latest",
]


@pytest.mark.parametrize(
    "path",
    [f"{prefix}{sub}" for prefix in (_MCP_AJAX_PREFIX, _MCP_REST_PREFIX) for sub in _MCP_SUBPATHS],
)
def test_mcp_server_routes_have_validators(path):
    validator = _find_fastapi_validator(path, "GET")
    assert validator is not None


@pytest.mark.parametrize(
    "path",
    [f"{prefix}{sub}" for prefix in (_MCP_AJAX_PREFIX, _MCP_REST_PREFIX) for sub in _MCP_SUBPATHS],
)
def test_mcp_server_routes_return_validator_with_custom_auth(path):
    with mock.patch("mlflow.server.auth.auth_config") as cfg:
        cfg.authorization_function = "custom_auth:authorize"
        validator = _find_fastapi_validator(path, "GET")
    assert validator is not None


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_unauthenticated_returns_401(fastapi_client, monkeypatch, prefix):
    monkeypatch.delenv(MLFLOW_TRACKING_USERNAME.name, raising=False)
    monkeypatch.delenv(MLFLOW_TRACKING_PASSWORD.name, raising=False)

    response = requests.get(
        url=fastapi_client.tracking_uri + prefix,
    )
    assert response.status_code == 401


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_forbidden_returns_403(fastapi_client, monkeypatch, prefix):
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    other, other_pw = create_user(fastapi_client.tracking_uri)

    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/forbidden-server"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    # A different user with default_permission=READ → can_update/can_delete=False
    with User(other, other_pw, monkeypatch):
        response = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/forbidden-server",
            json={"description": "test"},
            auth=(other, other_pw),
        )
        assert response.status_code == 403

        response = requests.delete(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/forbidden-server",
            auth=(other, other_pw),
        )
        assert response.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_read_passes_auth(fastapi_client, monkeypatch, prefix):
    username, password = create_user(fastapi_client.tracking_uri)

    with User(username, password, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/read-server"},
            auth=(username, password),
        ).raise_for_status()

        # No explicit grant; default_permission=READ → can_read=True
        response = requests.get(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/read-server",
            auth=(username, password),
        )
        assert response.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_edit_passes_with_grant(fastapi_client, monkeypatch, prefix):
    username, password = create_user(fastapi_client.tracking_uri)

    with User(username, password, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/edit-server"},
            auth=(username, password),
        ).raise_for_status()

    grant_role_permission(
        fastapi_client.tracking_uri,
        username,
        "mcp_server",
        "com.test/edit-server",
        "EDIT",
    )

    with User(username, password, monkeypatch):
        response = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/edit-server",
            json={"description": "updated via grant"},
            auth=(username, password),
        )
        assert response.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_creator_gets_manage(fastapi_client, monkeypatch, prefix):
    username, password = create_user(fastapi_client.tracking_uri)

    with User(username, password, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/manage-server"},
            auth=(username, password),
        ).raise_for_status()

        # Creator should have MANAGE → can_update=True
        response = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/manage-server",
            json={"description": "updated by creator"},
            auth=(username, password),
        )
        assert response.status_code == 200

        # Creator should have MANAGE → can_delete=True
        response = requests.delete(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/manage-server",
            auth=(username, password),
        )
        assert response.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_delete_cascades_grants(fastapi_client, monkeypatch, prefix):
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    other, other_pw = create_user(fastapi_client.tracking_uri)

    # Creator creates server → auto-grant gives MANAGE
    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/cascade-server"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    # Grant MANAGE to other so they can delete
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": other,
            "resource_type": "mcp_server",
            "resource_id": "com.test/cascade-server",
            "permission": "MANAGE",
        },
        auth=admin_auth,
    ).raise_for_status()

    # Non-admin deletes the server → should cascade-delete auto-granted permissions
    with User(other, other_pw, monkeypatch):
        requests.delete(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/cascade-server",
            auth=(other, other_pw),
        ).raise_for_status()

    # Re-create the server as a non-admin
    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/cascade-server"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    # Other user's MANAGE was cleaned up by cascade → PATCH denied
    with User(other, other_pw, monkeypatch):
        response = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/cascade-server",
            json={"description": "should fail"},
            auth=(other, other_pw),
        )
        assert response.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_admin_delete_cascades_grants(fastapi_client, monkeypatch, prefix):
    """Admin delete must still run ``_mcp_server_after_delete`` grant cleanup.

    Admins skip FastAPI validators (full access) but must not skip after-request
    handlers — otherwise recreating the same server name restores stale grants.
    """
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    other, other_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/admin-cascade-server"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": other,
            "resource_type": "mcp_server",
            "resource_id": "com.test/admin-cascade-server",
            "permission": "MANAGE",
        },
        auth=admin_auth,
    ).raise_for_status()

    # Admin deletes the server — after-handler must cascade-delete grants.
    requests.delete(
        url=fastapi_client.tracking_uri + f"{prefix}/com.test/admin-cascade-server",
        auth=admin_auth,
    ).raise_for_status()

    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/admin-cascade-server"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    with User(other, other_pw, monkeypatch):
        response = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/admin-cascade-server",
            json={"description": "should fail"},
            auth=(other, other_pw),
        )
        assert response.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_tracks_created_by(fastapi_client, monkeypatch, prefix):
    username, password = create_user(fastapi_client.tracking_uri)

    # Creator should be recorded on create
    with User(username, password, monkeypatch):
        resp = requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": "com.test/audit-server"},
            auth=(username, password),
        )
        resp.raise_for_status()
        data = resp.json()
        assert data["created_by"] == username
        assert data["last_updated_by"] == username

    # Creator's update should set last_updated_by
    with User(username, password, monkeypatch):
        resp = requests.patch(
            url=fastapi_client.tracking_uri + f"{prefix}/com.test/audit-server",
            json={"description": "user update"},
            auth=(username, password),
        )
        resp.raise_for_status()
        assert resp.json()["last_updated_by"] == username

    # Admin's update should change last_updated_by to admin
    resp = requests.patch(
        url=fastapi_client.tracking_uri + f"{prefix}/com.test/audit-server",
        json={"description": "admin update"},
        auth=(ADMIN_USERNAME, ADMIN_PASSWORD),
    )
    resp.raise_for_status()
    data = resp.json()
    assert data["created_by"] == username
    assert data["last_updated_by"] == ADMIN_USERNAME


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_unified_permission_grant(fastapi_client, monkeypatch, prefix):
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    user, password = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/unified-perm"

    requests.post(
        url=fastapi_client.tracking_uri + prefix,
        json={"name": server_name},
        auth=admin_auth,
    ).raise_for_status()

    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": server_name,
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    resp = requests.get(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/get",
        params={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    )
    assert resp.status_code == 200
    assert resp.json()["permission"] == "EDIT"

    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/revoke",
        json={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    ).raise_for_status()

    # After revoke, the user falls back to default_permission (READ).
    resp = requests.get(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/get",
        params={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    )
    assert resp.status_code == 200
    assert resp.json()["permission"] == "READ"


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_root_post_enforces_workspace_create_authz(prefix, monkeypatch, tmp_path):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    monkeypatch.setattr(
        auth_module,
        "auth_config",
        auth_module.auth_config._replace(default_permission=NO_PERMISSIONS.name),
    )

    db_uri = f"sqlite:///{tmp_path / 'auth-ws.db'}"
    auth_store = SqlAlchemyStore()
    auth_store.init_db(db_uri)
    monkeypatch.setattr(auth_module, "store", auth_store, raising=False)

    username = "workspace-test-user"
    auth_store.create_user(username, "supersecurepassword", is_admin=False)

    # Without any workspace permission, create must be denied.
    with workspace_context.WorkspaceContext("team-a"):
        assert auth_module.validate_can_create_mcp_server(username) is False

    # Grant workspace-level USE — the same grant that enables
    # validate_can_create_registered_model via _user_can_create_in_workspace.
    auth_store.set_workspace_permission("team-a", username, USE.name)

    with workspace_context.WorkspaceContext("team-a"):
        assert auth_module.validate_can_create_mcp_server(username) is True

    # Revoke the grant and verify denial is restored.
    auth_store.delete_workspace_permission("team-a", username)

    with workspace_context.WorkspaceContext("team-a"):
        assert auth_module.validate_can_create_mcp_server(username) is False

    # The FastAPI validator for root POST dispatches to validate_can_create_mcp_server.
    validator = _find_fastapi_validator(prefix, "POST")
    assert validator is not None

    auth_store.engine.dispose()


def test_validate_can_create_mcp_server_delegates_to_shared_helper():
    """Both halves take the identity FastAPI supplied -- neither may re-authenticate.

    The container check is `_can_create_in_workspace`; the created type's veto is
    `_create_not_denied`, which defaults to the wildcard when no name is supplied; the root
    create route passes the name from the body instead. This validator is called from the FastAPI
    middleware, which has already resolved the caller, so a Flask `authenticate_request()` inside
    either half would read the wrong request state.
    """
    with (
        mock.patch.object(auth_module, "_can_create_in_workspace", return_value=True) as container,
        mock.patch.object(auth_module, "_create_not_denied", return_value=True) as veto,
    ):
        result = auth_module.validate_can_create_mcp_server("alice")
        container.assert_called_once_with("alice")
        veto.assert_called_once_with("alice", auth_module.RESOURCE_TYPE_MCP_SERVER, "*")
        assert result is True


@pytest.mark.parametrize(
    ("resource_type", "resource_id"),
    [
        ("mcp_server", "com.test/some-server"),
        ("registered_model", "my-model"),
        ("experiment", "123"),
    ],
)
def test_read_predicate_honors_grant_default_workspace_access(
    monkeypatch, resource_type, resource_id
):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    default_workspace = "team-default"
    monkeypatch.setattr(
        auth_module,
        "auth_config",
        auth_module.auth_config._replace(
            default_permission=READ.name,
            grant_default_workspace_access=True,
        ),
        raising=False,
    )
    monkeypatch.setattr(auth_module, "_get_workspace_store", lambda: None, raising=False)
    monkeypatch.setattr(
        auth_module,
        "get_default_workspace_optional",
        lambda *args, **kwargs: (SimpleNamespace(name=default_workspace), True),
        raising=False,
    )

    class DummyStore:
        def get_user(self, username):
            return SimpleNamespace(id=42, username=username)

        def list_grants(self, user_id, workspace, resource_types):
            return []

    monkeypatch.setattr(auth_module, "store", DummyStore(), raising=False)

    with workspace_context.WorkspaceContext(default_workspace):
        predicate = auth_module._role_based_read_predicate("alice", resource_type)
        assert predicate(resource_id) is True


@pytest.mark.parametrize(
    "endpoint_fn",
    [search_mcp_servers, search_all_access_endpoints],
)
def test_response_filter_matches_endpoint_functions(endpoint_fn):
    request = SimpleNamespace(scope={"endpoint": endpoint_fn})
    assert _find_fastapi_response_filter(request) is not None


def test_server_detail_uses_a_response_filter():
    request = SimpleNamespace(scope={"endpoint": get_mcp_server})
    assert _find_fastapi_response_filter(request) is not None


def test_response_filter_skips_sub_resource_endpoints():
    for endpoint_fn in (get_mcp_server_version, search_mcp_server_versions):
        request = SimpleNamespace(scope={"endpoint": endpoint_fn})
        assert _find_fastapi_response_filter(request) is None


def test_apply_fastapi_response_filter_fails_closed():
    request = SimpleNamespace(method="GET")
    response = SimpleNamespace(
        status_code=200,
        headers={"content-length": "2", "x-test": "1"},
        media_type="application/json",
    )

    filtered = auth_module._apply_fastapi_response_filter(
        response_filter=lambda *_: (_ for _ in ()).throw(ValueError("boom")),
        username="alice",
        body=b'{"mcp_servers":[]}',
        request=request,
        response=response,
        path=_MCP_REST_PREFIX,
    )

    assert filtered.status_code == 500
    payload = json.loads(filtered.body)
    assert payload["error_code"] == "INTERNAL_ERROR"
    assert "Failed to filter response" in payload["message"]


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
@pytest.mark.parametrize("sub", ["endpoints", "tags", "aliases"])
def test_non_version_nested_post_requires_can_update(fastapi_client, monkeypatch, prefix, sub):
    user, pw = create_user(fastapi_client.tracking_uri)

    with User(user, pw, monkeypatch):
        response = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/com.test/no-such-server/{sub}",
            json={},
            auth=(user, pw),
        )
    assert response.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_implicit_parent_create_grants_manage_despite_wildcard(fastapi_client, monkeypatch, prefix):
    user, pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    server_name = "com.test/wildcard-implicit"

    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": "*",
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    with User(user, pw, monkeypatch):
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(user, pw),
        ).raise_for_status()

    resp = requests.get(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/get",
        params={
            "username": user,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    )
    assert resp.status_code == 200
    assert resp.json()["permission"] == "MANAGE"


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_version_create_validator_stores_live_update_recheck(monkeypatch, prefix):
    validator = _find_fastapi_validator(f"{prefix}/com.test/race-server/versions", "POST")
    assert validator is not None

    class _Store:
        exists = False

        def get_mcp_server(self, name):
            if self.exists:
                return SimpleNamespace(name=name)
            raise MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)

    store = _Store()
    permission_helper = mock.Mock(
        side_effect=lambda name, username: SimpleNamespace(
            can_read=False,
            can_update=store.exists,
            can_delete=False,
        )
    )
    monkeypatch.setattr(auth_module, "_get_tracking_store", lambda: store)
    monkeypatch.setattr(auth_module, "_get_mcp_server_permission", permission_helper)
    monkeypatch.setattr(auth_module, "validate_can_create_mcp_server", lambda username: True)
    # Auto-creating the parent is also vetoable on the mcp_server and mcp_server_version
    # types; that veto needs a live grants query, and this test pins the recheck lambda.
    monkeypatch.setattr(auth_module, "_mcp_auto_create_not_denied", lambda _user, _name: True)

    request = SimpleNamespace(method="POST", state=SimpleNamespace())
    assert asyncio.run(validator("alice", request)) is True
    assert request.state.mcp_server_parent_auto_created is True
    assert permission_helper.call_count == 0

    store.exists = True
    assert request.state.mcp_server_can_update_existing_recheck() is True
    permission_helper.assert_called_once_with("com.test/race-server", "alice")


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_nested_delete_requires_can_delete(fastapi_client, monkeypatch, prefix):
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    editor, editor_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/nested-delete"

    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()

    grant_role_permission(
        fastapi_client.tracking_uri,
        editor,
        "mcp_server",
        server_name,
        "EDIT",
    )

    with User(editor, editor_pw, monkeypatch):
        resp = requests.delete(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions/1.0.0",
            auth=(editor, editor_pw),
        )
        assert resp.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_patch_status_deleted_requires_can_delete(
    fastapi_client, monkeypatch, prefix
):
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    editor, editor_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/patch-status-deleted"
    version_url = f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions/1.0.0"

    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()

    grant_role_permission(
        fastapi_client.tracking_uri,
        editor,
        "mcp_server",
        server_name,
        "EDIT",
    )

    with User(editor, editor_pw, monkeypatch):
        for status in ("active", "deprecated"):
            resp = requests.patch(
                url=version_url, json={"status": status}, auth=(editor, editor_pw)
            )
            assert resp.status_code == 200

        resp = requests.patch(url=version_url, json={"status": "deleted"}, auth=(editor, editor_pw))
        assert resp.status_code == 403

        resp = requests.get(url=version_url, auth=(editor, editor_pw))
        assert resp.status_code == 200
        assert resp.json()["status"] == "deprecated"

    with User(owner, owner_pw, monkeypatch):
        resp = requests.patch(url=version_url, json={"status": "deleted"}, auth=(owner, owner_pw))
        assert resp.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_patch_connect_options_allowed_for_edit(fastapi_client, monkeypatch, prefix):
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    editor, editor_pw = create_user(fastapi_client.tracking_uri)
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/connect-opts"

    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()

    grant_role_permission(
        fastapi_client.tracking_uri,
        editor,
        "mcp_server",
        server_name,
        "EDIT",
    )
    grant_role_permission(
        fastapi_client.tracking_uri,
        reader,
        "mcp_server",
        server_name,
        "READ",
    )

    # EDIT user can PATCH connect_options
    with User(editor, editor_pw, monkeypatch):
        resp = requests.patch(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions/1.0.0",
            json={"connect_options": {"npm:foo": {"hidden": True}}},
            auth=(editor, editor_pw),
        )
        assert resp.status_code == 200

    # READ user cannot PATCH connect_options
    with User(reader, reader_pw, monkeypatch):
        resp = requests.patch(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions/1.0.0",
            json={"connect_options": {"npm:bar": {"hidden": True}}},
            auth=(reader, reader_pw),
        )
        assert resp.status_code == 403

    with User(owner, owner_pw, monkeypatch):
        resp = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions/1.0.0",
            auth=(owner, owner_pw),
        )
        assert resp.status_code == 200
        assert resp.json()["connect_options"] == {"npm:foo": {"hidden": True}}


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_nested_post_does_not_re_promote_downgraded_creator(fastapi_client, monkeypatch, prefix):
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/re-promote"
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    # Creator creates the server (auto-granted MANAGE via synthetic role).
    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(creator, creator_pw),
        ).raise_for_status()

    # Admin downgrades creator: revoke MANAGE, then grant EDIT on the synthetic role.
    _send_rest_tracking_post_request(
        fastapi_client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/revoke",
        {"username": creator, "resource_type": "mcp_server", "resource_id": server_name},
        auth=admin_auth,
    ).raise_for_status()
    _send_rest_tracking_post_request(
        fastapi_client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        {
            "username": creator,
            "resource_type": "mcp_server",
            "resource_id": server_name,
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    # Creator does a nested POST (version create) — should NOT restore MANAGE.
    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(creator, creator_pw),
        ).raise_for_status()

    # Verify creator still cannot delete the server (requires MANAGE/can_delete).
    with User(creator, creator_pw, monkeypatch):
        resp = requests.delete(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}",
            auth=(creator, creator_pw),
        )
        assert resp.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_non_version_nested_post_does_not_re_promote_downgraded_creator(
    fastapi_client, monkeypatch, prefix
):
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/re-promote-tag"
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(creator, creator_pw),
        ).raise_for_status()

    _send_rest_tracking_post_request(
        fastapi_client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/revoke",
        {"username": creator, "resource_type": "mcp_server", "resource_id": server_name},
        auth=admin_auth,
    ).raise_for_status()
    _send_rest_tracking_post_request(
        fastapi_client.tracking_uri,
        "/api/3.0/mlflow/users/permissions/grant",
        {
            "username": creator,
            "resource_type": "mcp_server",
            "resource_id": server_name,
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    # A nested POST like /tags should be allowed with EDIT, but must not
    # restore MANAGE to the original creator.
    with User(creator, creator_pw, monkeypatch):
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/tags",
            json={"key": "env", "value": "dev"},
            auth=(creator, creator_pw),
        ).raise_for_status()

    resp = requests.get(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/get",
        params={
            "username": creator,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    )
    assert resp.status_code == 200
    assert resp.json()["permission"] == "EDIT"

    with User(creator, creator_pw, monkeypatch):
        resp = requests.delete(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}",
            auth=(creator, creator_pw),
        )
        assert resp.status_code == 403


def _version_create_body(name):
    return {
        "server_json": {"name": name, "version": "1.0.0"},
        "source": "https://example.com/server.py",
    }


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_create_implicitly_creates_parent(fastapi_client, monkeypatch, prefix):
    """POST /{name}/versions on a nonexistent server should succeed when the
    user has create rights, because the store auto-creates the parent.
    """
    creator, creator_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/implicit-parent"

    # Version create on a server that doesn't exist yet — should succeed
    # because any authenticated user can create servers (non-workspace mode).
    with User(creator, creator_pw, monkeypatch):
        resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(creator, creator_pw),
        )
        assert resp.status_code == 200, resp.text

    # Creator should have received MANAGE auto-grant on the implicitly
    # created parent, just as if they had called POST /mcp-servers directly.
    with User(creator, creator_pw, monkeypatch):
        resp = requests.patch(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}",
            json={"description": "creator can update"},
            auth=(creator, creator_pw),
        )
        assert resp.status_code == 200

    # A different user without a grant should still be denied updates.
    other, other_pw = create_user(fastapi_client.tracking_uri)
    with User(other, other_pw, monkeypatch):
        resp = requests.patch(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}",
            json={"description": "should fail"},
            auth=(other, other_pw),
        )
        assert resp.status_code == 403


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_create_on_existing_requires_update(fastapi_client, monkeypatch, prefix):
    """POST /{name}/versions on an existing server still requires can_update,
    not just create rights.
    """
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/existing-parent"

    # Owner creates the server explicitly.
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()

    # Reader has default READ permission — can_update=False.
    with User(reader, reader_pw, monkeypatch):
        resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(reader, reader_pw),
        )
        assert resp.status_code == 403

    # Owner has MANAGE — can_update=True.
    with User(owner, owner_pw, monkeypatch):
        resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        )
        assert resp.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_deny_applies_after_creation(fastapi_client, monkeypatch, prefix):
    """A version DENY must survive creation.

    The path validator consulted `mcp_server_version` only on POST /{name}/versions; every other
    nested route fell through to the parent server's permission. So a caller holding
    (mcp_server_version, *, DENY) could still list versions, read one, mutate or delete it, and
    resolve an alias to a version -- the tier existed only at creation time.
    """
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/version-deny"
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()
    # The owner keeps MANAGE on the server itself; only the version tier is denied.
    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": owner,
            "resource_type": "mcp_server_version",
            "resource_id": "*",
            "permission": "DENY",
        },
        auth=admin_auth,
    ).raise_for_status()

    with User(owner, owner_pw, monkeypatch):
        version_routes = (
            ("GET", f"{prefix}/{server_name}/versions"),
            ("GET", f"{prefix}/{server_name}/versions/1"),
            ("DELETE", f"{prefix}/{server_name}/versions/1"),
            ("GET", f"{prefix}/{server_name}/aliases/prod"),
        )
        for method, route in version_routes:
            resp = requests.request(
                method, url=fastapi_client.tracking_uri + route, auth=(owner, owner_pw)
            )
            assert resp.status_code == 403, f"{method} {route} returned {resp.status_code}"

        # The parent server itself is untouched: the veto is scoped to the version tier.
        resp = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}", auth=(owner, owner_pw)
        )
        assert resp.status_code == 200


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_deny_withholds_version_derived_server_fields(
    fastapi_client, monkeypatch, prefix
):
    uri = fastapi_client.tracking_uri
    owner, owner_pw = create_user(uri)
    denied, denied_pw = create_user(uri)
    version_icon = {"src": "https://example.com/dark.png", "theme": "dark"}
    server_icon = {"src": "https://example.com/light.png", "theme": "light"}
    servers = {
        "com.test/nodesc": {"name": "com.test/nodesc"},
        "com.test/owndesc": {
            "name": "com.test/owndesc",
            "description": "server-desc",
            "icons": [server_icon],
        },
    }
    with User(owner, owner_pw, monkeypatch):
        for name, body in servers.items():
            requests.post(url=uri + prefix, json=body, auth=(owner, owner_pw)).raise_for_status()
            requests.post(
                url=f"{uri}{prefix}/{name}/versions",
                json={
                    "server_json": {
                        "name": name,
                        "version": "1.0.0",
                        "description": "version-desc",
                        "icons": [version_icon],
                    },
                    "source": "https://example.com/server.py",
                    "status": "active",
                },
                auth=(owner, owner_pw),
            ).raise_for_status()
            requests.post(
                url=f"{uri}{prefix}/{name}/aliases",
                json={"alias": "prod", "version": "1.0.0"},
                auth=(owner, owner_pw),
            ).raise_for_status()
    grant_role_permission(uri, denied, "mcp_server", "*", "READ")
    grant_role_permission(uri, denied, "mcp_server_version", "*", "DENY")

    def fetch(auth):
        by_name = {
            name: requests.get(url=f"{uri}{prefix}/{name}", auth=auth).json() for name in servers
        }
        resp = requests.get(url=uri + prefix, auth=auth)
        assert resp.status_code == 200
        searched = {s["name"]: s for s in resp.json()["mcp_servers"] if s["name"] in servers}
        return by_name, searched

    with User(owner, owner_pw, monkeypatch):
        by_name, searched = fetch((owner, owner_pw))
    for server in (by_name["com.test/nodesc"], searched["com.test/nodesc"]):
        assert server["description"] == "version-desc"
        assert [i["source"] for i in server["icons"]] == ["version"]
        assert server["status"] == "active"
        assert server["latest_version"] == "1.0.0"
        assert server["aliases"] == [{"alias": "prod", "version": "1.0.0"}]

    with User(denied, denied_pw, monkeypatch):
        by_name, searched = fetch((denied, denied_pw))
    for server in (by_name["com.test/nodesc"], searched["com.test/nodesc"]):
        assert server["description"] is None
        assert server["icons"] is None
        assert server["status"] is None
        assert server["latest_version"] is None
        assert server["aliases"] == []
    # The server's own description and icons are not version data, so they survive.
    for server in (by_name["com.test/owndesc"], searched["com.test/owndesc"]):
        assert server["description"] == "server-desc"
        assert [(i["src"], i["source"]) for i in server["icons"]] == [
            (server_icon["src"], "server")
        ]
        assert server["status"] is None
        assert server["latest_version"] is None
        assert server["aliases"] == []


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_version_deny_refuses_a_search_filtering_on_status(
    fastapi_client, monkeypatch, prefix
):
    uri = fastapi_client.tracking_uri
    owner, owner_pw = create_user(uri)
    denied, denied_pw = create_user(uri)
    server_name = "com.test/status-filter"
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=uri + prefix, json={"name": server_name}, auth=(owner, owner_pw)
        ).raise_for_status()
    grant_role_permission(uri, denied, "mcp_server", "*", "READ")
    grant_role_permission(uri, denied, "mcp_server_version", "*", "DENY")

    def search(filter_string, auth):
        return requests.get(url=uri + prefix, params={"filter_string": filter_string}, auth=auth)

    status_filters = [
        "status = 'active'",
        "attributes.status = 'active'",
        "`status` = 'active'",
        "status='active' AND name LIKE '%'",
    ]
    with User(denied, denied_pw, monkeypatch):
        for filter_string in status_filters:
            assert search(filter_string, (denied, denied_pw)).status_code == 403, filter_string
        # An unparsable filter is rejected by the parser before any row is read.
        assert search("status ==", (denied, denied_pw)).status_code == 400
        resp = search(f"name = '{server_name}'", (denied, denied_pw))
        assert resp.status_code == 200
        assert [s["name"] for s in resp.json()["mcp_servers"]] == [server_name]

    with User(owner, owner_pw, monkeypatch):
        for filter_string in status_filters:
            assert search(filter_string, (owner, owner_pw)).status_code == 200, filter_string


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_version_grant_widens_as_well_as_narrows(fastapi_client, monkeypatch, prefix):
    """A version grant must be able to raise the action on a version, not only lower it.

    The path validator gated the server at the ACTION level and then consulted the version tier,
    so the two were ANDed: `(mcp_server_version, *, MANAGE)` could not delete a version unless the
    server already allowed deletes, making the tier veto-only in practice. On `versions/...` the
    version is the subject, so the server supplies only the READ baseline and the tier carries the
    action -- while a server DENY still refuses, because that baseline is a separate requirement
    rather than another link in the fallback chain.
    """
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    uri = fastapi_client.tracking_uri

    def _grant(user, resource_type, resource_id, permission):
        requests.post(
            url=f"{uri}/api/3.0/mlflow/users/permissions/grant",
            json={
                "username": user,
                "resource_type": resource_type,
                "resource_id": resource_id,
                "permission": permission,
            },
            auth=admin_auth,
        ).raise_for_status()

    # (server grant, version grant, expected DELETE status on the version)
    cases = [
        ("READ", "MANAGE", 200),
        ("MANAGE", "READ", 403),
        ("DENY", "MANAGE", 403),
    ]
    for index, (server_perm, version_perm, expected) in enumerate(cases):
        server_name = f"com.test/tier-override-{index}"
        with User(owner, owner_pw, monkeypatch):
            requests.post(
                url=uri + prefix, json={"name": server_name}, auth=(owner, owner_pw)
            ).raise_for_status()
            requests.post(
                url=f"{uri}{prefix}/{server_name}/versions",
                json=_version_create_body(server_name),
                auth=(owner, owner_pw),
            ).raise_for_status()

        user, user_pw = create_user(uri)
        _grant(user, "mcp_server", server_name, server_perm)
        _grant(user, "mcp_server_version", "*", version_perm)
        with User(user, user_pw, monkeypatch):
            resp = requests.delete(
                url=f"{uri}{prefix}/{server_name}/versions/1.0.0", auth=(user, user_pw)
            )
        assert resp.status_code == expected, (
            f"server={server_perm} version={version_perm} returned {resp.status_code}"
        )


def _mcp_version_content_in(blob: str) -> list[str]:
    present = [
        field
        for field in ("resolved_version", "server_version", "server_alias")
        if f'"{field}"' in blob and f'"{field}": null' not in blob
    ]
    # A populated list, not the redacted `null`.
    if '"tools": [' in blob:
        present.append("tools")
    return present


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_access_endpoint_withholds_a_denied_version(fastapi_client, monkeypatch, prefix):
    """An access endpoint embeds the version it resolves to, so the version tier must reach it.

    `MCPAccessEndpointResponse` carries `resolved_version` (the whole version object, tools and all)
    plus a `tools` copy and the `server_version`/`server_alias` that name it, and
    `MCPServerResponse.access_endpoints` carries the same as a nested summary. Four of these routes
    had no response filter registered at all, so `(mcp_server_version, "*", DENY)` did not stop any
    of them.

    The endpoint row is the subject of its own route, so the denied version is redacted out of the
    row and the row itself survives -- read redacts the passenger, it does not deny the subject.
    """
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    base = fastapi_client.tracking_uri
    server_name = f"com.test/endpoint-redact{prefix.count('ajax')}"
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=base + prefix, json={"name": server_name}, auth=(owner, owner_pw)
        ).raise_for_status()
        requests.post(
            url=f"{base}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()
        created = requests.post(
            url=f"{base}{prefix}/{server_name}/endpoints",
            json={"url": "https://endpoint.example.com", "server_version": "1.0.0"},
            auth=(owner, owner_pw),
        )
        created.raise_for_status()
        endpoint_id = created.json()["id"]

    carriers = (
        ("GET", f"{prefix}/{server_name}/endpoints/{endpoint_id}", None),
        ("GET", f"{prefix}/{server_name}/endpoints", None),
        ("GET", f"{prefix}/endpoints", None),
        ("GET", f"{prefix}/{server_name}", None),
        ("GET", prefix, None),
        ("PATCH", f"{prefix}/{server_name}", {"description": "d"}),
    )
    # Without the veto the content is there to withhold -- otherwise the assertions below would pass
    # against an empty response and prove nothing.
    with User(owner, owner_pw, monkeypatch):
        for method, route, body in carriers:
            resp = requests.request(method, url=base + route, json=body, auth=(owner, owner_pw))
            assert resp.status_code == 200, f"{method} {route}"
            carried = _mcp_version_content_in(resp.text)
            assert carried, f"{method} {route} carried no version content"

    requests.post(
        url=f"{base}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": owner,
            "resource_type": "mcp_server_version",
            "resource_id": "*",
            "permission": "DENY",
        },
        auth=admin_auth,
    ).raise_for_status()
    with User(owner, owner_pw, monkeypatch):
        for method, route, body in carriers:
            resp = requests.request(method, url=base + route, json=body, auth=(owner, owner_pw))
            # The row survives; only the version passenger is withheld.
            assert resp.status_code == 200, f"{method} {route} returned {resp.status_code}"
            assert endpoint_id in resp.text or method == "PATCH", f"{method} {route} lost the row"
            leaked = _mcp_version_content_in(resp.text)
            assert not leaked, f"{method} {route} disclosed {leaked}"


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_description_redaction_follows_provenance(fastapi_client, monkeypatch, prefix):
    # Comparing the response description with the version's would answer a denied caller's
    # guesses: a PATCH matching the version's description came back null, any other was echoed.
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    base = fastapi_client.tracking_uri
    server_name = f"com.test/description-provenance{prefix.count('ajax')}"
    version_description = "secret version description"
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=base + prefix, json={"name": server_name}, auth=(owner, owner_pw)
        ).raise_for_status()
        body = _version_create_body(server_name)
        body["server_json"]["description"] = version_description
        requests.post(
            url=f"{base}{prefix}/{server_name}/versions", json=body, auth=(owner, owner_pw)
        ).raise_for_status()
        resp = requests.get(url=f"{base}{prefix}/{server_name}", auth=(owner, owner_pw))
        assert resp.json()["description"] == version_description

    requests.post(
        url=f"{base}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": owner,
            "resource_type": "mcp_server_version",
            "resource_id": "*",
            "permission": "DENY",
        },
        auth=admin_auth,
    ).raise_for_status()

    def descriptions():
        get = requests.get(url=f"{base}{prefix}/{server_name}", auth=(owner, owner_pw))
        search = requests.get(url=base + prefix, auth=(owner, owner_pw))
        (listed,) = [s for s in search.json()["mcp_servers"] if s["name"] == server_name]
        return get.json()["description"], listed["description"]

    with User(owner, owner_pw, monkeypatch):
        assert descriptions() == (None, None)
        for guess in ("wrong guess", version_description):
            resp = requests.patch(
                url=f"{base}{prefix}/{server_name}",
                json={"description": guess},
                auth=(owner, owner_pw),
            )
            assert resp.status_code == 200, resp.text
            assert resp.json()["description"] == guess
            assert descriptions() == (guess, guess)


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_access_endpoint_version_selectors_honor_the_version_tier(
    fastapi_client, monkeypatch, prefix
):
    """An access endpoint resolves a version and serves its content, so selecting one is a
    version-tier operation even though the path says `endpoints`.

    The path validator consulted `mcp_server_version` only for `versions/` and `aliases/`, so
    `server_version`/`server_alias` -- accepted in the create and update bodies and as query
    selectors on both endpoint searches -- reached the version tier with only the parent server's
    permission checked.
    """
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    base = fastapi_client.tracking_uri
    server_name = f"com.test/endpoint-selectors{prefix.count('ajax')}"
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=base + prefix, json={"name": server_name}, auth=(owner, owner_pw)
        ).raise_for_status()
        requests.post(
            url=f"{base}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(owner, owner_pw),
        ).raise_for_status()
        created = requests.post(
            url=f"{base}{prefix}/{server_name}/endpoints",
            json={"url": "https://endpoint.example.com", "server_version": "1.0.0"},
            auth=(owner, owner_pw),
        )
        # Selecting a version is allowed before the veto exists, and the handler still parses the
        # body the validator now reads ahead of it.
        assert created.status_code == 200, created.text
        endpoint_id = created.json()["id"]
    requests.post(
        url=f"{base}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": owner,
            "resource_type": "mcp_server_version",
            "resource_id": "*",
            "permission": "DENY",
        },
        auth=admin_auth,
    ).raise_for_status()
    with User(owner, owner_pw, monkeypatch):
        selecting = (
            (
                "POST",
                f"{prefix}/{server_name}/endpoints",
                {"url": "https://other.example.com", "server_version": "1.0.0"},
            ),
            (
                "POST",
                f"{prefix}/{server_name}/endpoints",
                {"url": "https://other.example.com", "server_alias": "prod"},
            ),
            (
                "PATCH",
                f"{prefix}/{server_name}/endpoints/{endpoint_id}",
                {"server_version": "1.0.0"},
            ),
            ("GET", f"{prefix}/{server_name}/endpoints?server_version=1.0.0", None),
            ("GET", f"{prefix}/{server_name}/endpoints?server_alias=prod", None),
            # The cross-server search names no server, so it anchors on the workspace instead.
            ("GET", f"{prefix}/endpoints?server_version=1.0.0", None),
        )
        for method, route, body in selecting:
            resp = requests.request(method, url=base + route, json=body, auth=(owner, owner_pw))
            assert resp.status_code == 403, f"{method} {route} returned {resp.status_code}"
        # A `status` filter resolves against the VERSION's status column, not the endpoint -- an
        # endpoint response carries no status of its own -- so it selects rows by version state,
        # which is a membership oracle the passenger redaction cannot close.
        for route in (
            f"{prefix}/{server_name}/endpoints?filter_string=status+%3D+'active'",
            f"{prefix}/endpoints?filter_string=status+%3D+'active'",
        ):
            resp = requests.get(url=base + route, auth=(owner, owner_pw))
            assert resp.status_code == 403, f"{route} returned {resp.status_code}"
        # A filter naming no version is untouched, as is a request carrying no selector at all.
        for route in (
            f"{prefix}/{server_name}/endpoints",
            f"{prefix}/{server_name}/endpoints?filter_string=transport_type+%3D+'streamable-http'",
        ):
            resp = requests.get(url=base + route, auth=(owner, owner_pw))
            assert resp.status_code == 200, f"{route} returned {resp.status_code}"


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_nested_post_does_not_escalate_existing_grant(
    fastapi_client, monkeypatch, prefix
):
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    editor, editor_pw = create_user(fastapi_client.tracking_uri)
    server_name = "com.test/no-escalate"

    # Owner creates the server (gets MANAGE auto-grant).
    with User(owner, owner_pw, monkeypatch):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": server_name},
            auth=(owner, owner_pw),
        ).raise_for_status()

    # Admin grants editor EDIT permission on the server.
    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": editor,
            "resource_type": "mcp_server",
            "resource_id": server_name,
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    # Editor creates a version on the existing server — should succeed (can_update).
    with User(editor, editor_pw, monkeypatch):
        resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{server_name}/versions",
            json=_version_create_body(server_name),
            auth=(editor, editor_pw),
        )
        assert resp.status_code == 200

    # Editor's permission must still be EDIT, NOT escalated to MANAGE.
    resp = requests.get(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/get",
        params={
            "username": editor,
            "resource_type": "mcp_server",
            "resource_id": server_name,
        },
        auth=admin_auth,
    )
    assert resp.status_code == 200
    assert resp.json()["permission"] == "EDIT"


@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_nested_post_body_name_does_not_grant_manage(
    fastapi_client, monkeypatch, prefix
):
    # Nested POSTs must not auto-grant MANAGE from an injected body ``name``.
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    editor, editor_pw = create_user(fastapi_client.tracking_uri)
    owned = "com.test/owned-for-tags"
    victim = "com.test/victim-server"

    requests.post(
        url=fastapi_client.tracking_uri + prefix,
        json={"name": owned},
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=fastapi_client.tracking_uri + prefix,
        json={"name": victim},
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=f"{fastapi_client.tracking_uri}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": editor,
            "resource_type": "mcp_server",
            "resource_id": owned,
            "permission": "EDIT",
        },
        auth=admin_auth,
    ).raise_for_status()

    with User(editor, editor_pw, monkeypatch):
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{owned}/tags",
            json={"key": "k", "value": "v", "name": victim},
            auth=(editor, editor_pw),
        ).raise_for_status()

    # No grant on the victim server — DELETE must still be forbidden.
    with User(editor, editor_pw, monkeypatch):
        resp = requests.delete(
            url=f"{fastapi_client.tracking_uri}{prefix}/{victim}",
            auth=(editor, editor_pw),
        )
        assert resp.status_code == 403


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_search_filters_unreadable(fastapi_client, monkeypatch, prefix):
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    readable_names = ["com.test/visible-1", "com.test/visible-2"]
    hidden_name = "com.test/hidden"

    for name in readable_names + [hidden_name]:
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": name},
            auth=admin_auth,
        ).raise_for_status()
        ver_resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
            json={**_version_create_body(name), "status": "active"},
            auth=admin_auth,
        )
        ver_resp.raise_for_status()
        version = ver_resp.json()["version"]
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
            json={"server_version": version, "url": f"https://example.com/{name}"},
            auth=admin_auth,
        ).raise_for_status()

    for name in readable_names:
        grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", name, "READ")

    # Admin sees all servers.
    resp = requests.get(
        url=fastapi_client.tracking_uri + prefix,
        auth=admin_auth,
    )
    assert resp.status_code == 200
    admin_names = {s["name"] for s in resp.json()["mcp_servers"]}
    assert readable_names[0] in admin_names
    assert hidden_name in admin_names

    # Reader sees only servers with an explicit READ grant (all are available
    # because they have active versions with endpoints).
    with User(reader, reader_pw, monkeypatch):
        resp = requests.get(
            url=fastapi_client.tracking_uri + prefix,
            auth=(reader, reader_pw),
        )
        assert resp.status_code == 200
        reader_names = {s["name"] for s in resp.json()["mcp_servers"]}
        assert reader_names == set(readable_names)
        assert hidden_name not in reader_names


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_endpoint_search_filters_by_parent(fastapi_client, monkeypatch, prefix):
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    visible = "com.test/bind-visible"
    hidden = "com.test/bind-hidden"

    for name in [visible, hidden]:
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": name},
            auth=admin_auth,
        ).raise_for_status()
        ver_resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
            json=_version_create_body(name),
            auth=admin_auth,
        )
        ver_resp.raise_for_status()
        version = ver_resp.json()["version"]
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
            json={
                "server_version": version,
                "url": f"https://example.com/{name}",
            },
            auth=admin_auth,
        ).raise_for_status()

    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", visible, "READ")

    # Reader sees only endpoints whose parent server is readable.
    with User(reader, reader_pw, monkeypatch):
        resp = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/endpoints",
            auth=(reader, reader_pw),
        )
        assert resp.status_code == 200
        endpoint_servers = {e["server_name"] for e in resp.json()["mcp_access_endpoints"]}
        assert endpoint_servers == {visible}
        assert hidden not in endpoint_servers


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_endpoint_search_honors_server_specific_deny(fastapi_client, monkeypatch, prefix):
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    visible = "com.test/wildcard-visible"
    denied = "com.test/wildcard-denied"

    for name in (visible, denied):
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": name},
            auth=admin_auth,
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
            json=_version_create_body(name),
            auth=admin_auth,
        ).raise_for_status()
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
            json={"server_version": "1.0.0", "url": f"https://example.com/{name}"},
            auth=admin_auth,
        ).raise_for_status()

    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", "*", "READ")
    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", denied, "DENY")

    with User(reader, reader_pw, monkeypatch):
        response = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/endpoints", auth=(reader, reader_pw)
        )

    assert response.status_code == 200
    assert {endpoint["server_name"] for endpoint in response.json()["mcp_access_endpoints"]} == {
        visible
    }


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_endpoint_search_honors_wildcard_deny(fastapi_client, monkeypatch, prefix):
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    name = "com.test/wildcard-denied"

    requests.post(
        url=fastapi_client.tracking_uri + prefix,
        json={"name": name},
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
        json=_version_create_body(name),
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
        json={"server_version": "1.0.0", "url": f"https://example.com/{name}"},
        auth=admin_auth,
    ).raise_for_status()

    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", "*", "READ")
    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", "*", "DENY")

    with User(reader, reader_pw, monkeypatch):
        response = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/endpoints", auth=(reader, reader_pw)
        )

    assert response.status_code == 200
    assert response.json()["mcp_access_endpoints"] == []


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_endpoint_search_honors_conflicting_exact_grants(fastapi_client, monkeypatch, prefix):
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    name = "com.test/exact-denied"

    requests.post(
        url=fastapi_client.tracking_uri + prefix,
        json={"name": name},
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
        json=_version_create_body(name),
        auth=admin_auth,
    ).raise_for_status()
    requests.post(
        url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
        json={"server_version": "1.0.0", "url": f"https://example.com/{name}"},
        auth=admin_auth,
    ).raise_for_status()

    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", name, "READ")
    grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", name, "DENY")

    with User(reader, reader_pw, monkeypatch):
        response = requests.get(
            url=f"{fastapi_client.tracking_uri}{prefix}/endpoints", auth=(reader, reader_pw)
        )

    assert response.status_code == 200
    assert response.json()["mcp_access_endpoints"] == []


@pytest.mark.parametrize(
    "fastapi_client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("prefix", [_MCP_AJAX_PREFIX, _MCP_REST_PREFIX])
def test_mcp_server_search_paginates_over_request_scoped_results(
    fastapi_client, monkeypatch, prefix
):
    reader, reader_pw = create_user(fastapi_client.tracking_uri)
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)

    # Hidden servers sort before readable ones. Request-side scoping must remove
    # them before pagination so the first page is full and the second returns
    # the remaining readable server.
    readable = ["com.test/z-read1", "com.test/z-read2", "com.test/z-read3"]
    hidden = ["com.test/a-hid1", "com.test/a-hid2"]
    for name in readable + hidden:
        requests.post(
            url=fastapi_client.tracking_uri + prefix,
            json={"name": name},
            auth=admin_auth,
        ).raise_for_status()
        ver_resp = requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/versions",
            json={**_version_create_body(name), "status": "active"},
            auth=admin_auth,
        )
        ver_resp.raise_for_status()
        version = ver_resp.json()["version"]
        requests.post(
            url=f"{fastapi_client.tracking_uri}{prefix}/{name}/endpoints",
            json={"server_version": version, "url": f"https://example.com/{name}"},
            auth=admin_auth,
        ).raise_for_status()

    for name in readable:
        grant_role_permission(fastapi_client.tracking_uri, reader, "mcp_server", name, "READ")

    # Request max_results=2. The first page must contain two readable servers;
    # hidden servers must not affect the result count or page token.
    with User(reader, reader_pw, monkeypatch):
        all_readable = []
        page_token = None
        while True:
            params = {"max_results": 2}
            if page_token:
                params["page_token"] = page_token
            resp = requests.get(
                url=fastapi_client.tracking_uri + prefix,
                params=params,
                auth=(reader, reader_pw),
            )
            assert resp.status_code == 200
            data = resp.json()
            page = data["mcp_servers"]
            all_readable.extend(page)
            page_token = data.get("next_page_token")
            if not page_token:
                break
            # Each non-final page must be full (max_results items).
            assert len(page) == 2

    assert {s["name"] for s in all_readable} == set(readable)


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_evaluation_dataset_and_issue_apis_require_experiment_permission(client):
    # A NO_PERMISSIONS user must not read/tamper/enumerate/delete another user's
    # datasets or issues; both are gated on the associated experiment's permission.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    attacker, attacker_pw = create_user(base)
    owner_auth = (owner, owner_pw)
    attacker_auth = (attacker, attacker_pw)

    def post(path, auth, body):
        return requests.post(f"{base}{path}", json=body, auth=auth)

    # Owner creates an experiment (gaining MANAGE), a dataset with a record, and an issue.
    exp_id = post("/api/2.0/mlflow/experiments/create", owner_auth, {"name": "owner-exp"}).json()[
        "experiment_id"
    ]
    dataset_id = post(
        "/api/3.0/mlflow/datasets/create",
        owner_auth,
        {"name": "owner-ds", "experiment_ids": [exp_id]},
    ).json()["dataset"]["dataset_id"]
    seed = post(
        f"/api/3.0/mlflow/datasets/{dataset_id}/records",
        owner_auth,
        {"records": json.dumps([{"inputs": {"q": "secret"}, "expectations": {"a": "truth"}}])},
    )
    assert seed.status_code == 200
    issue_id = post(
        "/api/3.0/mlflow/issues",
        owner_auth,
        {"experiment_id": exp_id, "name": "sec", "description": "confidential"},
    ).json()["issue"]["issue_id"]

    # Control: the attacker genuinely lacks access to the experiment.
    assert (
        requests.get(
            f"{base}/api/2.0/mlflow/experiments/get",
            params={"experiment_id": exp_id},
            auth=attacker_auth,
        ).status_code
        == 403
    )

    # Dataset reads and unscoped enumeration are denied.
    assert (
        requests.get(f"{base}/api/3.0/mlflow/datasets/{dataset_id}", auth=attacker_auth).status_code
        == 403
    )
    assert (
        requests.get(
            f"{base}/api/3.0/mlflow/datasets/{dataset_id}/records", auth=attacker_auth
        ).status_code
        == 403
    )
    assert post("/api/3.0/mlflow/datasets/search", attacker_auth, {}).status_code == 403

    # Dataset writes and deletes are denied.
    assert (
        post(
            f"/api/3.0/mlflow/datasets/{dataset_id}/records",
            attacker_auth,
            {"records": json.dumps([{"inputs": {"q": "x"}, "expectations": {"a": "poison"}}])},
        ).status_code
        == 403
    )
    assert (
        requests.delete(
            f"{base}/api/3.0/mlflow/datasets/{dataset_id}", auth=attacker_auth
        ).status_code
        == 403
    )

    # Issue create, read, update, and search are denied.
    assert (
        post(
            "/api/3.0/mlflow/issues",
            attacker_auth,
            {"experiment_id": exp_id, "name": "injected", "description": "injected"},
        ).status_code
        == 403
    )
    assert (
        requests.get(f"{base}/api/3.0/mlflow/issues/{issue_id}", auth=attacker_auth).status_code
        == 403
    )
    assert (
        requests.patch(
            f"{base}/api/3.0/mlflow/issues/{issue_id}",
            json={"issue_id": issue_id, "description": "tampered"},
            auth=attacker_auth,
        ).status_code
        == 403
    )
    assert (
        post("/api/3.0/mlflow/issues/search", attacker_auth, {"experiment_id": exp_id}).status_code
        == 403
    )

    # The legitimate owner still has full access — the record survived the attempted delete.
    assert (
        requests.get(f"{base}/api/3.0/mlflow/datasets/{dataset_id}", auth=owner_auth).status_code
        == 200
    )
    assert (
        requests.get(f"{base}/api/3.0/mlflow/issues/{issue_id}", auth=owner_auth).status_code == 200
    )


_DATASETS_SEARCH = "/api/3.0/mlflow/datasets/search"
_DATASETS_CREATE = "/api/3.0/mlflow/datasets/create"


@pytest.mark.parametrize("prefix", ["api", "ajax-api"])
@pytest.mark.parametrize(
    "client", [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}], indirect=True
)
@pytest.mark.parametrize("legacy", [False, True])
def test_dataset_tag_deletion_requires_update_permission(client, prefix, legacy):
    base = client.tracking_uri
    owner_auth = create_user(base)
    other_auth = create_user(base)
    experiment_id = _create_experiment(base, owner_auth, "tag-delete-auth")
    dataset_id = _create_dataset(base, owner_auth, "tag-delete-auth", experiment_id)
    key = "legacy" if legacy else "a/b?#%"
    tags = {key: "target", "keep": "value"}
    response = requests.patch(
        f"{base}/api/3.0/mlflow/datasets/{dataset_id}/tags",
        json={"tags": json.dumps(tags)},
        auth=owner_auth,
    )
    assert response.status_code == 200, response.text
    path = f"{base}/{prefix}/3.0/mlflow/datasets/{dataset_id}/tags"
    if legacy:
        path = f"{path}/{key}"
    body = None if legacy else {"key": key}
    response = requests.delete(path, json=body, auth=other_auth)
    assert response.status_code == 403
    get_path = f"{base}/api/3.0/mlflow/datasets/{dataset_id}"
    assert json.loads(requests.get(get_path, auth=owner_auth).json()["dataset"]["tags"]) == tags
    response = requests.delete(path, json=body, auth=owner_auth)
    assert response.status_code == 200
    assert json.loads(requests.get(get_path, auth=owner_auth).json()["dataset"]["tags"]) == {
        "keep": "value"
    }


def _send_json(base, method, path, auth, data, params=None):
    return requests.request(
        method,
        f"{base}{path}",
        params=params,
        data=data,
        headers={"Content-Type": "application/json"},
        auth=auth,
    )


def _double_encode(body):
    return json.dumps(json.dumps(body))


def _create_experiment(base, auth, name):
    body = json.dumps({"name": name})
    response = _send_json(base, "POST", "/api/2.0/mlflow/experiments/create", auth, body)
    assert response.status_code == 200
    return response.json()["experiment_id"]


def _create_dataset(base, auth, name, experiment_id):
    body = json.dumps({"name": name, "experiment_ids": [experiment_id]})
    response = _send_json(base, "POST", _DATASETS_CREATE, auth, body)
    assert response.status_code == 200
    return response.json()["dataset"]["dataset_id"]


def _dataset_names(base, auth, experiment_id):
    params = {"experiment_ids": experiment_id}
    response = _send_json(base, "GET", _DATASETS_SEARCH, auth, None, params)
    assert response.status_code == 200
    return {d["name"] for d in response.json().get("datasets", [])}


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_dataset_validators_read_experiment_ids_like_the_handlers(client):
    base = client.tracking_uri
    alice = create_user(base)
    bob = create_user(base)
    alice_exp = _create_experiment(base, alice, "alice-exp")
    bob_exp = _create_experiment(base, bob, "bob-exp")
    _create_dataset(base, alice, "alice-ds", alice_exp)
    bob_ds = _create_dataset(base, bob, "bob-ds", bob_exp)

    # Requests bob isn't authorized for.
    bob_query = {"experiment_ids": bob_exp}
    alice_ids = {"experiment_ids": [alice_exp]}
    for method, path, data, params in [
        ("POST", _DATASETS_SEARCH, _double_encode({}), bob_query),
        ("POST", _DATASETS_SEARCH, _double_encode(alice_ids), bob_query),
        ("GET", _DATASETS_SEARCH, json.dumps({"experiment_ids": [bob_exp]}), {"max_results": 100}),
        ("POST", _DATASETS_CREATE, _double_encode({"name": "new-ds", **alice_ids}), bob_query),
        (
            "POST",
            f"/api/3.0/mlflow/datasets/{bob_ds}/add-experiments",
            _double_encode(alice_ids),
            bob_query,
        ),
    ]:
        response = _send_json(base, method, path, bob, data, params)
        assert response.status_code == 403, (method, path, data, params)

    assert _dataset_names(base, alice, alice_exp) == {"alice-ds"}


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_dataset_apis_accept_double_encoded_bodies(client):
    base = client.tracking_uri
    bob = create_user(base)
    bob_exp = _create_experiment(base, bob, "bob-exp")
    second_exp = _create_experiment(base, bob, "bob-exp-2")
    bob_ids = {"experiment_ids": [bob_exp]}

    response = _send_json(
        base, "POST", _DATASETS_CREATE, bob, _double_encode({"name": "bob-ds", **bob_ids})
    )
    assert response.status_code == 200
    dataset_id = response.json()["dataset"]["dataset_id"]

    response = _send_json(base, "POST", _DATASETS_SEARCH, bob, _double_encode(bob_ids))
    assert response.status_code == 200
    assert {d["name"] for d in response.json()["datasets"]} == {"bob-ds"}

    add_path = f"/api/3.0/mlflow/datasets/{dataset_id}/add-experiments"
    add_body = _double_encode({"experiment_ids": [second_exp]})
    assert _send_json(base, "POST", add_path, bob, add_body).status_code == 200
    assert _dataset_names(base, bob, second_exp) == {"bob-ds"}


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_dataset_search_omits_datasets_with_unreadable_linked_experiments(client):
    base = client.tracking_uri
    alice = create_user(base)
    bob = create_user(base)
    private_exp = _create_experiment(base, alice, "private-exp")
    shared_exp = _create_experiment(base, alice, "shared-exp")
    grant = requests.post(
        f"{base}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": bob[0],
            "resource_type": "experiment",
            "resource_id": shared_exp,
            "permission": "READ",
        },
        auth=alice,
    )
    assert grant.status_code == 200

    _create_dataset(base, alice, "shared-ds-1", shared_exp)
    body = {"name": "linked-ds", "experiment_ids": [private_exp, shared_exp]}
    response = requests.post(f"{base}{_DATASETS_CREATE}", json=body, auth=alice)
    assert response.status_code == 200
    linked_id = response.json()["dataset"]["dataset_id"]
    _create_dataset(base, alice, "shared-ds-2", shared_exp)

    assert requests.get(f"{base}/api/3.0/mlflow/datasets/{linked_id}", auth=bob).status_code == 403
    assert _dataset_names(base, bob, shared_exp) == {"shared-ds-1", "shared-ds-2"}
    assert _dataset_names(base, alice, shared_exp) == {"linked-ds", "shared-ds-1", "shared-ds-2"}

    # Newest first, the linked dataset falls on the second page; the filter refetches to fill it.
    pages = []
    page_token = None
    while True:
        params = {"experiment_ids": shared_exp, "max_results": 1}
        if page_token:
            params["page_token"] = page_token
        response = requests.get(f"{base}{_DATASETS_SEARCH}", params=params, auth=bob)
        assert response.status_code == 200
        pages.append([d["name"] for d in response.json().get("datasets", [])])
        page_token = response.json().get("next_page_token")
        if not page_token:
            break
    assert pages == [["shared-ds-2"], ["shared-ds-1"]]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_dataset_search_paging_does_not_reveal_unreadable_datasets(client):
    base = client.tracking_uri
    alice = create_user(base)
    bob = create_user(base)
    private_exp = _create_experiment(base, alice, "private-exp")
    shared_exp = _create_experiment(base, alice, "shared-exp")
    grant = requests.post(
        f"{base}/api/3.0/mlflow/users/permissions/grant",
        json={
            "username": bob[0],
            "resource_type": "experiment",
            "resource_id": shared_exp,
            "permission": "READ",
        },
        auth=alice,
    )
    assert grant.status_code == 200
    for name in ["ds-b", "ds-d"]:
        _create_dataset(base, alice, name, shared_exp)

    searches = [
        {"max_results": 1, "order_by": ["name ASC"]},
        {"max_results": 1, "order_by": ["name DESC"]},
        {"max_results": 2, "order_by": ["name ASC"]},
        {"max_results": 1, "order_by": ["name ASC"], "filter_string": "name IN ('ds-b', 'ds-c')"},
        {"max_results": 1, "order_by": ["name DESC"], "filter_string": "name LIKE 'ds-%'"},
    ]

    def search_pages(auth):
        # Every page of every search: the dataset names and the token that follows them.
        results = []
        for search in searches:
            pages = []
            page_token = None
            while True:
                body = {"experiment_ids": [shared_exp], **search}
                if page_token:
                    body["page_token"] = page_token
                response = requests.post(f"{base}{_DATASETS_SEARCH}", json=body, auth=auth)
                assert response.status_code == 200
                page_token = response.json().get("next_page_token")
                names = [d["name"] for d in response.json().get("datasets", [])]
                pages.append((names, page_token))
                if not page_token:
                    break
            results.append(pages)
        return results

    before = search_pages(bob)
    assert [names for names, _ in before[0]] == [["ds-b"], ["ds-d"]]

    # Datasets bob cannot read, sorting before, between and after the ones he can.
    for name in ["ds-a", "ds-c", "ds-e"]:
        body = {"name": name, "experiment_ids": [private_exp, shared_exp]}
        response = requests.post(f"{base}{_DATASETS_CREATE}", json=body, auth=alice)
        assert response.status_code == 200

    assert search_pages(bob) == before
    assert [names for names, _ in search_pages(alice)[2]] == [
        ["ds-a", "ds-b"],
        ["ds-c", "ds-d"],
        ["ds-e"],
    ]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_run_creating_endpoints_require_experiment_update_permission(client):
    # These routes create runs in an experiment -> a user without update on it is denied.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    attacker, attacker_pw = create_user(base)

    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "invoke-owner-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]

    for path, payload in (
        ("/ajax-api/3.0/mlflow/issues/detect", {"model": "gateway:/my-endpoint"}),
        (
            "/ajax-api/3.0/mlflow/genai/evaluate/invoke",
            {"trace_ids": ["tr-1"], "serialized_scorers": ["s"]},
        ),
    ):
        resp = requests.post(
            f"{base}{path}",
            json={"experiment_id": exp_id, **payload},
            auth=(attacker, attacker_pw),
        )
        assert resp.status_code == 403, f"{path} -> {resp.status_code}"

        # The owner (MANAGE on the experiment) passes the auth gate — non-403 confirms the
        # validator is keyed to experiment update, not blanket-denying. The handler may still
        # error (e.g. the invoke backend isn't wired in this test env).
        resp = requests.post(
            f"{base}{path}",
            json={"experiment_id": exp_id, **payload},
            auth=(owner, owner_pw),
        )
        assert resp.status_code != 403, f"{path} -> {resp.status_code}"


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_issue_detection_schedule_state_requires_experiment_update(client):
    # The route writes the schedule state onto the experiment as tags.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    other, other_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "schedule-state-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    url = f"{base}/ajax-api/3.0/mlflow/issues/schedule/state"

    resp = requests.post(url, json={"experiment_id": exp_id}, auth=(other, other_pw))
    assert resp.status_code == 403

    resp = requests.post(url, json={"experiment_id": exp_id}, auth=(owner, owner_pw))
    assert resp.status_code == 200
    assert resp.json() == {"next_fire_time_ms": None}


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_cancel_issue_detection_run_needs_edit_whoever_started_the_run(client):
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    editor, editor_pw = create_user(base)
    reader, reader_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "shared-detection-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    grant_role_permission(base, editor, "experiment", exp_id, "EDIT")
    grant_role_permission(base, reader, "experiment", exp_id, "READ")

    def start_detection_run():
        # A detection run with no job: cancel ends the run itself, so no job execution is needed.
        resp = requests.post(
            f"{base}/api/2.0/mlflow/runs/create",
            json={
                "experiment_id": exp_id,
                "tags": [{"key": MLFLOW_RUN_TYPE, "value": MLFLOW_RUN_TYPE_ISSUE_DETECTION}],
            },
            auth=(owner, owner_pw),
        )
        resp.raise_for_status()
        return resp.json()["run"]["info"]["run_id"]

    def cancel(run_id, auth):
        return requests.post(
            f"{base}/api/3.0/mlflow/issues/detection-runs/{run_id}/cancel",
            json={"run_id": run_id},
            auth=auth,
        )

    run_id = start_detection_run()
    assert cancel(run_id, (reader, reader_pw)).status_code == 403
    resp = cancel(run_id, (editor, editor_pw))
    assert resp.status_code == 200
    assert resp.json()["issue_detection_run"]["status"] == "canceled"


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_detect_issues_never_runs_on_the_schedule_secret(client):
    # The model and the stored secret saved in an experiment's detection schedule belong to its
    # scheduled runs. issues/detect never falls back to them, so a request without `model` is
    # refused for everyone, and EDIT on a shared experiment gives no way to run on the key its
    # owner saved in the schedule.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    collaborator, collaborator_pw = create_user(base)

    resp = requests.post(
        f"{base}/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": "owner-openai-key",
            "secret_value": {"api_key": "sk-owner"},
            "provider": "openai",
        },
        auth=(owner, owner_pw),
    )
    resp.raise_for_status()
    secret_id = resp.json()["secret"]["secret_id"]

    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "shared-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    schedule = DetectionSchedule(
        cadence=DetectionCadence.DAILY,
        model=ScheduleModel(provider="openai", model="gpt-4o", secret_id=secret_id),
    )
    requests.post(
        f"{base}/api/2.0/mlflow/experiments/set-experiment-tag",
        json={
            "experiment_id": exp_id,
            "key": MLFLOW_ISSUE_DETECTION_SCHEDULE,
            "value": schedule.to_json(),
        },
        auth=(owner, owner_pw),
    ).raise_for_status()
    grant_role_permission(base, collaborator, "experiment", exp_id, "EDIT")

    url = f"{base}/api/3.0/mlflow/issues/detect"
    payload = {"experiment_id": exp_id}

    # Refused for the collaborator, with or without USE on the secret, and for its owner.
    callers = [(collaborator, collaborator_pw), (owner, owner_pw)]
    for auth in callers:
        resp = requests.post(url, json=payload, auth=auth)
        assert resp.status_code == 400
        assert "Missing value for required parameter 'model'" in resp.json()["message"]
    grant_role_permission(base, collaborator, "gateway_secret", secret_id, "USE")
    resp = requests.post(url, json=payload, auth=(collaborator, collaborator_pw))
    assert resp.status_code == 400

    runs = requests.post(
        f"{base}/api/2.0/mlflow/runs/search",
        json={"experiment_ids": [exp_id]},
        auth=(owner, owner_pw),
    )
    runs.raise_for_status()
    assert runs.json().get("runs", []) == []


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_detect_issues_requires_use_permission_on_a_secret_named_in_the_request(client):
    # The Issues tab names the stored secret it runs on, which the run decrypts into its job, so
    # EDIT on the experiment is not enough to run on another user's key (GHSA-2m86-c5q7-rxgr).
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    collaborator, collaborator_pw = create_user(base)
    resp = requests.post(
        f"{base}/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": "owner-key",
            "secret_value": {"api_key": "sk-owner"},
            "provider": "openai",
        },
        auth=(owner, owner_pw),
    )
    resp.raise_for_status()
    secret_id = resp.json()["secret"]["secret_id"]
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "named-secret-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    grant_role_permission(base, collaborator, "experiment", exp_id, "EDIT")

    url = f"{base}/api/3.0/mlflow/issues/detect"
    payload = {"experiment_id": exp_id, "model": "openai:/gpt-4o", "secret_id": secret_id}
    resp = requests.post(url, json=payload, auth=(collaborator, collaborator_pw))
    assert resp.status_code == 403

    # READ on the secret only exposes masked metadata; running on it still requires USE.
    grant_role_permission(base, collaborator, "gateway_secret", secret_id, "READ")
    resp = requests.post(url, json=payload, auth=(collaborator, collaborator_pw))
    assert resp.status_code == 403

    # An unknown secret ID fails closed rather than revealing whether the secret exists.
    resp = requests.post(
        url,
        json={**payload, "secret_id": "s-does-not-exist"},
        auth=(collaborator, collaborator_pw),
    )
    assert resp.status_code == 403

    # Past the gate with USE. Job execution is off in this test server, so the request fails
    # later, but not with a 403.
    grant_role_permission(base, collaborator, "gateway_secret", secret_id, "USE")
    resp = requests.post(url, json=payload, auth=(collaborator, collaborator_pw))
    assert resp.status_code != 403

    # The secret's owner, who can manage it, passes the gate too.
    resp = requests.post(url, json=payload, auth=(owner, owner_pw))
    assert resp.status_code != 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_detect_issues_is_refused_under_an_assessment_deny(client):
    # The job reads the traces' assessments and logs its own straight through the store, outside
    # the HTTP routes that would check them, so EDIT on the experiment is not enough under an
    # explicit DENY on assessments.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    editor, editor_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "assessment-deny-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    grant_role_permission(base, editor, "experiment", exp_id, "EDIT")

    url = f"{base}/api/3.0/mlflow/issues/detect"
    payload = {"experiment_id": exp_id, "model": "gateway:/detector"}
    # Job execution is off in this test server, so a request past the gate fails later, but not
    # with a 403.
    resp = requests.post(url, json=payload, auth=(editor, editor_pw))
    assert resp.status_code != 403

    grant_role_permission(base, editor, "assessment", "*", "DENY")
    resp = requests.post(url, json=payload, auth=(editor, editor_pw))
    assert resp.status_code == 403


def _create_experiment_with_tags(base, name, auth, tags=None):
    return requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": name} | ({"tags": tags} if tags else {}),
        auth=auth,
    )


def _detection_schedule(model, **overrides):
    return json.dumps(
        {"version": 1, "cadence": "daily", "timezone": "UTC", "paused": False, "model": model}
        | overrides
    )


def _set_experiment_tag(base, experiment_id, value, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE):
    return requests.post(
        f"{base}/api/2.0/mlflow/experiments/set-experiment-tag",
        json={"experiment_id": experiment_id, "key": key, "value": value},
        auth=auth,
    )


def _delete_experiment_tag(base, experiment_id, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE):
    return requests.post(
        f"{base}/api/2.0/mlflow/experiments/delete-experiment-tag",
        json={"experiment_id": experiment_id, "key": key},
        auth=auth,
    )


def _experiment_tags(base, experiment_id, auth=(ADMIN_USERNAME, ADMIN_PASSWORD)):
    resp = requests.get(
        f"{base}/api/2.0/mlflow/experiments/get",
        params={"experiment_id": experiment_id},
        auth=auth,
    )
    resp.raise_for_status()
    return {tag["key"]: tag["value"] for tag in resp.json()["experiment"].get("tags", [])}


def _schedule_owner(base, experiment_id):
    return parse_detection_schedule_owner(
        _experiment_tags(base, experiment_id).get(MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER)
    )


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_issue_detection_schedule_requires_use_permission_on_secret(client):
    # The schedule tag names a gateway secret the dispatcher decrypts later, so writing it must
    # require USE on that secret (same class as GHSA-2m86-c5q7-rxgr).
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    attacker, attacker_pw = create_user(base)

    resp = requests.post(
        f"{base}/api/3.0/mlflow/gateway/secrets/create",
        json={
            "secret_name": "owner-openai-key",
            "secret_value": {"api_key": "sk-owner"},
            "provider": "openai",
        },
        auth=(owner, owner_pw),
    )
    resp.raise_for_status()
    secret_id = resp.json()["secret"]["secret_id"]

    attacker_auth = (attacker, attacker_pw)
    attacker_exp_id = _create_experiment_with_tags(base, "attacker-exp", attacker_auth).json()[
        "experiment_id"
    ]
    direct = {"provider": "openai", "model": "gpt-4o"}
    with_owner_secret = _detection_schedule(direct | {"secretId": secret_id})

    def set_tag(value, key=MLFLOW_ISSUE_DETECTION_SCHEDULE):
        return _set_experiment_tag(base, attacker_exp_id, value, attacker_auth, key=key)

    # UPDATE on the experiment alone is not enough, and nothing is stored.
    assert set_tag(with_owner_secret).status_code == 403
    assert MLFLOW_ISSUE_DETECTION_SCHEDULE not in _experiment_tags(base, attacker_exp_id)

    # Same for a paused schedule.
    paused = _detection_schedule(direct | {"secretId": secret_id}, paused=True)
    assert set_tag(paused).status_code == 403

    # Same when the experiment is created with the tag.
    resp = _create_experiment_with_tags(
        base,
        "attacker-exp-born-scheduled",
        attacker_auth,
        tags=[{"key": MLFLOW_ISSUE_DETECTION_SCHEDULE, "value": with_owner_secret}],
    )
    assert resp.status_code == 403

    # READ on the secret is not enough.
    grant_role_permission(base, attacker, "gateway_secret", secret_id, "READ")
    assert set_tag(with_owner_secret).status_code == 403

    # An unknown secret id fails closed.
    unknown = _detection_schedule(direct | {"secretId": "s-does-not-exist"})
    assert set_tag(unknown).status_code == 403

    # No secret named, or another tag key: an ordinary tag write.
    assert set_tag(_detection_schedule(direct)).status_code == 200
    assert set_tag(with_owner_secret, key="notes").status_code == 200

    # The secret's owner can schedule on their own experiment.
    owner_auth = (owner, owner_pw)
    owner_exp_id = _create_experiment_with_tags(base, "owner-exp", owner_auth).json()[
        "experiment_id"
    ]
    assert _set_experiment_tag(base, owner_exp_id, with_owner_secret, owner_auth).status_code == 200

    # With UPDATE there, the attacker can stop that schedule but not start it again: pausing
    # decrypts nothing, and it leaves the schedule naming the secret its owner chose.
    grant_role_permission(base, attacker, "experiment", owner_exp_id, "EDIT")
    assert _set_experiment_tag(base, owner_exp_id, paused, attacker_auth).status_code == 200
    assert _experiment_tags(base, owner_exp_id)[MLFLOW_ISSUE_DETECTION_SCHEDULE] == paused
    assert (
        _set_experiment_tag(base, owner_exp_id, with_owner_secret, attacker_auth).status_code == 403
    )
    hourly_and_paused = _detection_schedule(
        direct | {"secretId": secret_id}, paused=True, cadence="hourly"
    )
    assert (
        _set_experiment_tag(base, owner_exp_id, hourly_and_paused, attacker_auth).status_code == 403
    )

    # USE on the secret allows both routes.
    grant_role_permission(base, attacker, "gateway_secret", secret_id, "USE")
    assert set_tag(with_owner_secret).status_code == 200
    assert (
        _experiment_tags(base, attacker_exp_id)[MLFLOW_ISSUE_DETECTION_SCHEDULE]
        == with_owner_secret
    )
    resp = _create_experiment_with_tags(
        base,
        "attacker-exp-born-scheduled",
        attacker_auth,
        tags=[{"key": MLFLOW_ISSUE_DETECTION_SCHEDULE, "value": with_owner_secret}],
    )
    assert resp.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_issue_detection_schedule_requires_use_permission_on_endpoint(client):
    # A scheduled run calls the endpoint its schedule names with no request to authorize, so
    # saving the schedule takes USE on that endpoint.
    base = client.tracking_uri
    owner_auth = create_user(base)
    editor, editor_pw = create_user(base)
    editor_auth = (editor, editor_pw)
    endpoint = _create_gateway_endpoint(base, "judge", owner_auth)
    experiment_id = _create_experiment_with_tags(base, "editor-exp", editor_auth).json()[
        "experiment_id"
    ]
    on_endpoint = _detection_schedule({"endpointName": "judge"})
    born_scheduled = [{"key": MLFLOW_ISSUE_DETECTION_SCHEDULE, "value": on_endpoint}]

    # UPDATE on the experiment alone is not enough, and nothing is stored.
    assert _set_experiment_tag(base, experiment_id, on_endpoint, editor_auth).status_code == 403
    assert MLFLOW_ISSUE_DETECTION_SCHEDULE not in _experiment_tags(base, experiment_id)

    # Same for a schedule that starts out paused, and for an experiment created with the tag.
    paused = _detection_schedule({"endpointName": "judge"}, paused=True)
    assert _set_experiment_tag(base, experiment_id, paused, editor_auth).status_code == 403
    assert (
        _create_experiment_with_tags(base, "born-1", editor_auth, tags=born_scheduled).status_code
        == 403
    )

    # READ on the endpoint is not enough.
    grant_role_permission(base, editor, "gateway_endpoint", endpoint["endpoint_id"], "READ")
    assert _set_experiment_tag(base, experiment_id, on_endpoint, editor_auth).status_code == 403

    # An endpoint that does not exist fails closed.
    unknown = _detection_schedule({"endpointName": "no-such-endpoint"})
    assert _set_experiment_tag(base, experiment_id, unknown, editor_auth).status_code == 403

    # USE on the endpoint allows both routes, and whoever saved is who the runs are made as.
    grant_role_permission(base, editor, "gateway_endpoint", endpoint["endpoint_id"], "USE")
    assert _set_experiment_tag(base, experiment_id, on_endpoint, editor_auth).status_code == 200
    assert _schedule_owner(base, experiment_id) == DetectionScheduleOwner(editor, "judge")
    resp = _create_experiment_with_tags(base, "born-2", editor_auth, tags=born_scheduled)
    assert resp.status_code == 200
    assert _schedule_owner(base, resp.json()["experiment_id"]) == DetectionScheduleOwner(
        editor, "judge"
    )

    # An admin is let through the gateway without a grant, so one can save and own a schedule.
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    admin_exp_id = _create_experiment_with_tags(base, "admin-exp", admin_auth).json()[
        "experiment_id"
    ]
    assert _set_experiment_tag(base, admin_exp_id, on_endpoint, admin_auth).status_code == 200
    assert _schedule_owner(base, admin_exp_id) == DetectionScheduleOwner(ADMIN_USERNAME, "judge")


def test_what_the_server_records_about_a_schedule_is_written_only_by_the_server(client):
    # The owner names the user whose access a scheduled run calls the endpoint with, and the
    # state says when the next run fires. Anybody who could write them could have runs made as
    # a user allowed to use an endpoint they are not, or start one whenever they liked.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    owner_auth = (owner, owner_pw)
    editor_auth = create_user(base)
    _create_gateway_endpoint(base, "judge", owner_auth)
    experiment_id = _create_experiment_with_tags(base, "editor-exp", editor_auth).json()[
        "experiment_id"
    ]
    forged = DetectionScheduleOwner(username=owner, endpoint_name="judge").to_json()

    def write_owner():
        return _set_experiment_tag(
            base, experiment_id, forged, editor_auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER
        )

    assert write_owner().status_code == 403
    resp = _create_experiment_with_tags(
        base,
        "born-owned",
        editor_auth,
        tags=[{"key": MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER, "value": forged}],
    )
    assert resp.status_code == 403
    assert MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER not in _experiment_tags(base, experiment_id)

    # Nor can the record the server wrote be replaced or removed.
    owner_exp_id = _create_experiment_with_tags(base, "owner-exp", owner_auth).json()[
        "experiment_id"
    ]
    # With UPDATE on the experiment too, so it is the tag that is refused and not the write.
    grant_role_permission(base, editor_auth[0], "experiment", owner_exp_id, "EDIT")
    on_endpoint = _detection_schedule({"endpointName": "judge"})
    assert _set_experiment_tag(base, owner_exp_id, on_endpoint, owner_auth).status_code == 200
    recorded = DetectionScheduleOwner(username=owner, endpoint_name="judge")
    for auth in (owner_auth, editor_auth):
        resp = _set_experiment_tag(
            base, owner_exp_id, forged, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER
        )
        assert resp.status_code == 403
        resp = _delete_experiment_tag(
            base, owner_exp_id, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE_OWNER
        )
        assert resp.status_code == 403
    assert _schedule_owner(base, owner_exp_id) == recorded

    # The same goes for the dispatch state, which the dialog has the server write for it.
    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/issues/schedule/state",
        json={"experiment_id": owner_exp_id},
        auth=owner_auth,
    )
    assert resp.status_code == 200
    state = _experiment_tags(base, owner_exp_id)[MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE]
    due_at_once = json.dumps({"version": 1, "lastFireTimeMs": 0})
    for auth in (owner_auth, editor_auth):
        resp = _set_experiment_tag(
            base, owner_exp_id, due_at_once, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE
        )
        assert resp.status_code == 403
        resp = _delete_experiment_tag(
            base, owner_exp_id, auth, key=MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE
        )
        assert resp.status_code == 403
    assert _experiment_tags(base, owner_exp_id)[MLFLOW_ISSUE_DETECTION_SCHEDULE_STATE] == state

    # Other tags are still deleted with UPDATE alone.
    assert _set_experiment_tag(base, owner_exp_id, "x", owner_auth, key="notes").status_code == 200
    assert _delete_experiment_tag(base, owner_exp_id, owner_auth, key="notes").status_code == 200


def test_issue_detection_schedule_owner_is_whoever_chose_the_endpoint(client):
    base = client.tracking_uri
    admin_auth = (ADMIN_USERNAME, ADMIN_PASSWORD)
    alice, alice_pw = create_user(base)
    bob, bob_pw = create_user(base)
    carol, carol_pw = create_user(base)
    alice_auth = (alice, alice_pw)
    bob_auth = (bob, bob_pw)
    carol_auth = (carol, carol_pw)
    judge = _create_gateway_endpoint(base, "judge", admin_auth)
    _create_gateway_endpoint(base, "bobs-judge", bob_auth)
    experiment_id = _create_experiment_with_tags(base, "shared", alice_auth).json()["experiment_id"]
    # Alice and Bob can use the endpoint; Bob and Carol can edit Alice's experiment.
    for user in (alice, bob):
        grant_role_permission(base, user, "gateway_endpoint", judge["endpoint_id"], "USE")
    for user in (bob, carol):
        grant_role_permission(base, user, "experiment", experiment_id, "EDIT")

    def save(auth, **overrides):
        model = overrides.pop("model", {"endpointName": "judge"})
        value = _detection_schedule(model, **overrides)
        return _set_experiment_tag(base, experiment_id, value, auth).status_code

    def owner():
        return _schedule_owner(base, experiment_id)

    assert save(alice_auth) == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")

    # Bob moves the schedule. He could run the endpoint himself, but Alice chose it, so the
    # runs are still made as her.
    assert save(bob_auth, cadence="hourly") == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")

    # Carol cannot use the endpoint, so she can stop the schedule and nothing else.
    assert save(carol_auth, cadence="weekly") == 403
    assert save(carol_auth, cadence="hourly", paused=True) == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")
    assert save(carol_auth, cadence="hourly") == 403
    assert save(bob_auth, cadence="hourly") == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")

    # Bob points it at an endpoint Alice cannot use. Nobody's access is used for an endpoint
    # they did not choose, so the runs are his from here.
    assert save(bob_auth, model={"endpointName": "bobs-judge"}) == 200
    assert owner() == DetectionScheduleOwner(bob, "bobs-judge")
    # Alice cannot move it back onto her identity without being the one who saves it.
    assert save(alice_auth, model={"endpointName": "bobs-judge"}, cadence="hourly") == 403
    assert save(alice_auth) == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")

    # A provider called directly goes nowhere near the gateway, so no owner is kept for it.
    assert save(alice_auth, model={"provider": "openai", "model": "gpt-4o"}) == 200
    assert owner() is None
    assert save(alice_auth) == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")

    # Alice's account goes away. The schedule is stuck until somebody who can use the endpoint
    # saves it, changed or not, and then it is theirs.
    resp = requests.delete(
        f"{base}/api/2.0/mlflow/users/delete", json={"username": alice}, auth=admin_auth
    )
    resp.raise_for_status()
    assert save(carol_auth, paused=True) == 200
    assert owner() == DetectionScheduleOwner(alice, "judge")
    assert save(bob_auth) == 200
    assert owner() == DetectionScheduleOwner(bob, "judge")

    # Deleting the schedule forgets its owner, so the record cannot speak for the next one.
    assert _delete_experiment_tag(base, experiment_id, bob_auth).status_code == 200
    assert owner() is None


@pytest.mark.parametrize(
    "denied",
    [None, ("scorer", "{exp_id}/judge"), ("scorer_version", "*")],
    ids=["no_deny", "scorer_deny", "scorer_version_deny"],
)
def test_genai_evaluate_invoke_respects_a_deny_on_the_registered_scorer(client, denied):
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    user, user_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": f"evaluate-registered-{denied and denied[0]}"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    _send_rest_tracking_post_request(
        base,
        "/api/3.0/mlflow/scorers/register",
        json_payload={
            "experiment_id": exp_id,
            "name": "judge",
            "serialized_scorer": '{"name": "judge", "type": "pyfunc"}',
        },
        auth=(owner, owner_pw),
    ).raise_for_status()
    grant_role_permission(base, user, "experiment", exp_id, "EDIT")
    if denied:
        resource_type, resource_id = denied
        grant_role_permission(base, user, resource_type, resource_id.format(exp_id=exp_id), "DENY")

    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/genai/evaluate/invoke",
        json={
            "experiment_id": exp_id,
            "trace_ids": ["tr-1"],
            "serialized_scorers": ['{"name": "judge"}'],
            "scorer_versions": [1],
        },
        auth=(user, user_pw),
    )

    if denied:
        assert resp.status_code == 403
    else:
        # The gate passes; the handler may still reject the request (the trace does not exist).
        assert resp.status_code != 403, resp.text


@pytest.mark.parametrize("denied", [False, True], ids=["no_deny", "assessment_deny"])
def test_genai_evaluate_invoke_respects_a_deny_on_assessments(client, denied):
    # The job logs every scorer result to the traces as an assessment.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    user, user_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": f"evaluate-assessment-deny-{denied}"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    grant_role_permission(base, user, "experiment", exp_id, "EDIT")
    if denied:
        grant_role_permission(base, user, "assessment", "*", "DENY")

    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/genai/evaluate/invoke",
        json={
            "experiment_id": exp_id,
            "trace_ids": ["tr-1"],
            "serialized_scorers": ['{"name": "inline"}'],
        },
        auth=(user, user_pw),
    )

    if denied:
        assert resp.status_code == 403
    else:
        # The gate passes; the handler may still reject the request (the trace does not exist).
        assert resp.status_code != 403, resp.text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (
            {
                "serialized_scorers": ['{"name": "a"}', '{"name": "b"}'],
                "scorer_versions": [1, None],
            },
            ["a"],
        ),
        ({"serialized_scorers": ['{"name": "a"}'], "scorer_versions": [None]}, []),
        ({"serialized_scorers": ['{"name": "a"}']}, []),
        # The handler rejects a value that is not a list.
        ({"serialized_scorers": ['{"name": "a"}'], "scorer_versions": None}, []),
        ({"serialized_scorers": ["not json"], "scorer_versions": [1]}, None),
    ],
)
def test_registered_scorer_names_in_evaluate_request(body, expected):
    assert auth_module._registered_scorer_names_in_evaluate_request(body) == expected


def test_registered_scorer_names_only_skips_concrete_builtin_scorers():
    # Must agree with ``optimize.job._load_scorers``: any name that is not a concrete built-in
    # scorer class is loaded from the registry, so it keeps the registered-scorer checks.
    names = ["Correctness", "Feedback", "get_default_model", "BuiltInScorer", "custom"]
    assert auth_module._registered_scorer_names(names) == [
        "BuiltInScorer",
        "Feedback",
        "custom",
        "get_default_model",
    ]


@pytest.mark.parametrize(
    "body",
    [
        {"serialized_scorers": ['{"name": "a"}'], "scorer_versions": [None, 1]},
        {"serialized_scorers": ['{"name": "a"}', '{"name": "b"}'], "scorer_versions": [1]},
    ],
)
def test_registered_scorer_names_in_evaluate_request_rejects_unpaired_lists(body):
    # A registered scorer the lists do not pair up would otherwise skip its checks.
    with pytest.raises(MlflowException, match="must have the same length"):
        auth_module._registered_scorer_names_in_evaluate_request(body)


def test_genai_evaluate_invoke_rejects_unpaired_scorer_lists(client):
    base = client.tracking_uri
    user, user_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "evaluate-unpaired"},
        auth=(user, user_pw),
    ).json()["experiment_id"]

    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/genai/evaluate/invoke",
        json={
            "experiment_id": exp_id,
            "trace_ids": ["tr-1"],
            "serialized_scorers": ['{"name": "inline"}', '{"name": "judge"}'],
            "scorer_versions": [None],
        },
        auth=(user, user_pw),
    )

    assert resp.status_code == 400
    assert "must have the same length" in resp.text


def test_genai_evaluate_invoke_denies_a_registered_scorer_without_a_name(client):
    base = client.tracking_uri
    user, user_pw = create_user(base)
    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "evaluate-unnamed"},
        auth=(user, user_pw),
    ).json()["experiment_id"]

    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/genai/evaluate/invoke",
        json={
            "experiment_id": exp_id,
            "trace_ids": ["tr-1"],
            "serialized_scorers": ["not json"],
            "scorer_versions": [1],
        },
        auth=(user, user_pw),
    )

    assert resp.status_code == 403


@pytest.mark.parametrize(
    "client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            # DetectIssues refuses any request while job execution is off, before it reads a
            # trace. Nothing is submitted here: the request is rejected first.
            "MLFLOW_SERVER_ENABLE_JOB_EXECUTION": "true",
        }
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    ("path", "extra_payload"),
    [
        ("genai/evaluate/invoke", {"serialized_scorers": ['{"name": "judge"}']}),
        ("issues/detect", {"model": "gateway:/my-endpoint"}),
    ],
)
def test_trace_processing_endpoints_reject_foreign_trace_ids(client, path, extra_payload):
    # UPDATE on the caller's own experiment must not be enough to process a trace from an
    # experiment the caller cannot read (GHSA-v7w2-x9m4-3743).
    base = client.tracking_uri
    victim, victim_pw = create_user(base)
    attacker, attacker_pw = create_user(base)

    victim_exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "victim-exp"},
        auth=(victim, victim_pw),
    ).json()["experiment_id"]
    victim_trace_id = _create_trace(base, victim_exp_id, (victim, victim_pw))
    attacker_exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "attacker-exp"},
        auth=(attacker, attacker_pw),
    ).json()["experiment_id"]

    # Control: the attacker cannot read the victim's trace directly.
    resp = requests.get(
        f"{base}/api/2.0/mlflow/traces/{victim_trace_id}/info", auth=(attacker, attacker_pw)
    )
    assert resp.status_code == 403

    resp = requests.post(
        f"{base}/ajax-api/3.0/mlflow/{path}",
        json={
            "experiment_id": attacker_exp_id,
            "trace_ids": [victim_trace_id],
            **extra_payload,
        },
        auth=(attacker, attacker_pw),
    )
    # The route validator passes (the attacker owns the experiment); the JSON error body
    # shows the rejection comes from the handler binding the trace to that experiment.
    assert resp.status_code == 403
    assert resp.json()["error_code"] == "PERMISSION_DENIED"

    runs = requests.post(
        f"{base}/api/2.0/mlflow/runs/search",
        json={"experiment_ids": [attacker_exp_id]},
        auth=(attacker, attacker_pw),
    )
    runs.raise_for_status()
    assert runs.json().get("runs", []) == []


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_presigned_upload_url_requires_run_update_permission(client):
    # Presigned upload URL grants direct artifact write -> denied without run update.
    base = client.tracking_uri
    owner, owner_pw = create_user(base)
    attacker, attacker_pw = create_user(base)

    exp_id = requests.post(
        f"{base}/api/2.0/mlflow/experiments/create",
        json={"name": "presigned-owner-exp"},
        auth=(owner, owner_pw),
    ).json()["experiment_id"]
    run_id = requests.post(
        f"{base}/api/2.0/mlflow/runs/create",
        json={"experiment_id": exp_id},
        auth=(owner, owner_pw),
    ).json()["run"]["info"]["run_id"]

    resp = requests.post(
        f"{base}/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"run_id": run_id, "path": "model.pkl"},
        auth=(attacker, attacker_pw),
    )
    assert resp.status_code == 403

    # The run owner (MANAGE) passes the auth gate; non-403 confirms the validator is keyed to
    # run update, not blanket-denying (the local artifact repo handler then errors, as in the
    # presigned-download twin).
    resp = requests.post(
        f"{base}/api/2.0/mlflow/artifacts/presigned-upload-url",
        json={"run_id": run_id, "path": "model.pkl"},
        auth=(owner, owner_pw),
    )
    assert resp.status_code != 403


def test_artifact_proxy_classifies_a_bare_run_id_as_a_run():
    """A bare ``<experiment>/<run_id>`` names a run, so an explicit run ``DENY`` reaches it.

    Run ids are ``uuid.uuid4().hex``, and every writer under an experiment's artifact root is
    tier-prefixed, so a 32-hex segment there is a run and nothing else. Previously only a
    recursive delete was judged as a run and a point read fell through to the experiment, which
    is what let an artifact-root listing hand out the ids of denied runs.
    """
    run_id = "336fd361d5624171b792e03b99c69f63"
    classify = auth_module._artifact_proxy_child_types

    # The missing leg: a point read of a bare run id is judged against the run tier.
    assert classify(f"1/{run_id}", recursive=False) == (auth_module.RESOURCE_TYPE_RUN,)
    assert classify(f"1/{run_id}", recursive=True) == (auth_module.RESOURCE_TYPE_RUN,)
    # Workspace-prefixed paths resolve the same way.
    assert classify(f"workspaces/wsb/1/{run_id}", recursive=False) == (
        auth_module.RESOURCE_TYPE_RUN,
    )

    # Shapes that are not a run id stay experiment-level on a point read, so an experiment-level
    # artifact is not swept into the run tier.
    for segment in (
        run_id[:-1],  # 31 characters
        f"{run_id}3",  # 33 characters
        "notes.txt",
    ):
        assert classify(f"1/{segment}", recursive=False) == ()

    # Unchanged: the tier folders, a run's own artifacts subtree, and the experiment root.
    assert classify("1/models", recursive=False) == (auth_module.RESOURCE_TYPE_LOGGED_MODEL,)
    assert classify("1/traces", recursive=False) == (auth_module.RESOURCE_TYPE_TRACE,)
    assert classify(f"1/{run_id}/artifacts/f.txt", recursive=False) == (
        auth_module.RESOURCE_TYPE_RUN,
    )
    assert classify("1", recursive=False) == ()
    assert classify("1", recursive=True) == auth_module._ARTIFACT_PROXY_EXPERIMENT_ROOT_TIERS


def test_artifact_proxy_child_types_ignore_case():
    # A case-insensitive local store serves ``MODELS`` from ``models``, so a case variant must be
    # judged against the same tier as the canonical spelling.
    run_id = "336fd361d5624171b792e03b99c69f63"
    classify = auth_module._artifact_proxy_child_types
    for path, expected in (
        ("1/MODELS/m-1/artifacts/f", auth_module.RESOURCE_TYPE_LOGGED_MODEL),
        ("1/Traces/tr-1/artifacts/f", auth_module.RESOURCE_TYPE_TRACE),
        (f"1/{run_id.upper()}", auth_module.RESOURCE_TYPE_RUN),
        (f"1/{run_id.upper()}/ARTIFACTS/f", auth_module.RESOURCE_TYPE_RUN),
        ("workspaces/wsb/1/MODELS/m-1", auth_module.RESOURCE_TYPE_LOGGED_MODEL),
    ):
        assert classify(path, recursive=False) == (expected,)


@pytest.mark.parametrize(
    "fastapi_client",
    [
        {
            "MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini",
            "_MLFLOW_SERVER_SERVE_ARTIFACTS": "true",
        }
    ],
    indirect=True,
)
def test_proxy_artifact_root_listing_withholds_denied_run_ids(fastapi_client, monkeypatch):
    """Listing an experiment's artifact root must not enumerate the ids of denied runs.

    The listing is authorized against the experiment, so a caller holding ``(run, *, DENY)`` used
    to receive every run id -- their contents correctly denied, but their existence and count
    disclosed. An entry is now withheld exactly when a point read of it would be denied.
    """
    owner, owner_pw = create_user(fastapi_client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = fastapi_client.create_experiment("artifact-root-run-enumeration")
        run_id = fastapi_client.create_run(experiment_id).info.run_id

    base = fastapi_client.tracking_uri
    # Materialize the run's artifact directory so the root listing has an entry to withhold.
    upload = requests.put(
        url=f"{base}/api/2.0/mlflow-artifacts/artifacts/{experiment_id}/{run_id}/artifacts/f.txt",
        data=b"payload",
        auth=(owner, owner_pw),
    )
    assert upload.status_code == 200

    def listed(auth, path=experiment_id):
        resp = requests.get(
            url=f"{base}/api/2.0/mlflow-artifacts/artifacts",
            params={"path": path},
            auth=auth,
        )
        assert resp.status_code == 200
        return [f["path"] for f in resp.json().get("files", [])]

    # The owner holds MANAGE on the experiment and no run grant: the run is listed, as before.
    assert run_id in listed((owner, owner_pw))

    # An explicit run DENY withholds the id itself, not merely its contents.
    grant_role_permission(base, owner, "run", "*", "DENY")
    assert run_id not in listed((owner, owner_pw))
    # A `.` segment names the same experiment root, so it is filtered the same way.
    assert run_id not in listed((owner, owner_pw), path=f"./{experiment_id}")

    # The point read a caller would attempt with that id is denied too, so the listing and the
    # point check agree rather than one being the softer path.
    denied = requests.get(
        url=f"{base}/api/2.0/mlflow-artifacts/artifacts",
        params={"path": f"{experiment_id}/{run_id}"},
        auth=(owner, owner_pw),
    )
    assert denied.status_code == 403


@pytest.mark.parametrize(
    "fastapi_client", [{"_MLFLOW_SERVER_SERVE_ARTIFACTS": "true"}], indirect=True
)
@pytest.mark.parametrize("api_prefix", ["/api/2.0", "/ajax-api/2.0"])
def test_proxy_artifact_listing_authorizes_a_path_sent_in_the_body(fastapi_client, api_prefix):
    # The listing handler reads `path` from a GET JSON body when the query string is empty, so
    # auth must judge that path rather than the destination root.
    base = fastapi_client.tracking_uri
    admin = (ADMIN_USERNAME, ADMIN_PASSWORD)
    experiment_id = _send_rest_tracking_post_request(
        base, "/api/2.0/mlflow/experiments/create", {"name": "listing-body-path"}, auth=admin
    ).json()["experiment_id"]
    run_id = _send_rest_tracking_post_request(
        base, "/api/2.0/mlflow/runs/create", {"experiment_id": experiment_id}, auth=admin
    ).json()["run"]["info"]["run_id"]
    upload = requests.put(
        url=f"{base}/api/2.0/mlflow-artifacts/artifacts/{experiment_id}/{run_id}/artifacts/f.txt",
        data=b"payload",
        auth=admin,
    )
    assert upload.status_code == 200

    url = f"{base}{api_prefix}/mlflow-artifacts/artifacts"
    run_artifacts = f"{experiment_id}/{run_id}/artifacts"

    experiment_denied = create_user(base)
    grant_role_permission(base, experiment_denied[0], "experiment", experiment_id, "DENY")
    for path in (experiment_id, run_artifacts):
        resp = requests.get(url, json={"path": path}, auth=experiment_denied)
        assert resp.status_code == 403
        # Without a Content-Type header the handler still parses the body.
        resp = requests.get(url, data=json.dumps({"path": path}), auth=experiment_denied)
        assert resp.status_code == 403

    run_denied = create_user(base)
    grant_role_permission(base, run_denied[0], "run", "*", "DENY")
    resp = requests.get(url, json={"path": experiment_id}, auth=run_denied)
    assert resp.status_code == 200
    assert run_id not in [f["path"] for f in resp.json().get("files", [])]
    resp = requests.get(url, json={"path": run_artifacts}, auth=run_denied)
    assert resp.status_code == 403

    # A permitted caller still lists the path sent in the body.
    resp = requests.get(url, json={"path": run_artifacts}, auth=create_user(base))
    assert resp.status_code == 200
    assert [f["path"] for f in resp.json()["files"]] == ["f.txt"]


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_delete_scorer_version_is_gated_on_the_version_tier(client, monkeypatch):
    """A `scorer_version` grant must be able to confer a version delete, not only subtract.

    `DELETE /mlflow/scorers/delete` removes one version when `version` is set and the whole
    scorer when it is not. Requiring the parent's `delete` for both meant the `scorer_version`
    tier could never carry the action, so `MANAGE` on the versions of a scorer that is read-only
    to you could not delete one -- the defect fixed for `DeleteTraces`, missed on this route.

    403 is the gate refusing; any other status means the gate passed and the handler then failed
    on the nonexistent scorer, which is what distinguishes an authorization outcome here.
    """
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("scorer-version-delete-tier")

    name = "scorer-that-does-not-exist"
    pattern = auth_module.store._scorer_pattern(experiment_id, name)

    def delete(version):
        body = {"experiment_id": experiment_id, "name": name}
        if version is not None:
            body["version"] = version
        return requests.delete(
            f"{client.tracking_uri}/api/3.0/mlflow/scorers/delete",
            json=body,
            auth=(owner, owner_pw),
        ).status_code

    # The scorer rung holds a grant, so it decides the scorer tier and the experiment MANAGE the
    # owner got at creation does not leak through.
    grant_role_permission(client.tracking_uri, owner, "scorer", pattern, "READ")
    grant_role_permission(client.tracking_uri, owner, "scorer_version", "*", "MANAGE")

    # READ addresses the scorer and the version tier carries the delete.
    assert delete(1) != 403
    # ...but a version grant must not confer deleting the scorer and every version it holds.
    assert delete(None) == 403

    # The version tier still vetoes: a DENY there outranks the parent's MANAGE.
    other, other_pw = create_user(client.tracking_uri)
    with User(other, other_pw, monkeypatch):
        other_experiment = client.create_experiment("scorer-version-delete-veto")
    other_pattern = auth_module.store._scorer_pattern(other_experiment, name)
    grant_role_permission(client.tracking_uri, other, "scorer", other_pattern, "MANAGE")
    grant_role_permission(client.tracking_uri, other, "scorer_version", "*", "DENY")
    vetoed = requests.delete(
        f"{client.tracking_uri}/api/3.0/mlflow/scorers/delete",
        json={"experiment_id": other_experiment, "name": name, "version": 1},
        auth=(other, other_pw),
    )
    assert vetoed.status_code == 403


def test_source_prompt_requirements_resolves_the_name_like_load_prompt(monkeypatch):
    """The gate must name the prompt `load_prompt` will actually load.

    `_parse_model_uri` takes the name as everything before the LAST `@`, so splitting at the
    first one checked the grant against a different prompt for any name containing `@` -- a
    `DENY` on the real prompt did not stop the job. Switching to `rsplit` is not enough either:
    it still disagrees for a name with an `@` AND a version suffix (`prompts:/a@b/3`), so the
    gate delegates to the parser rather than re-deriving the name.
    """
    from mlflow.store.artifact.utils.models import _parse_model_uri

    # No prompt is stored, so each name is required as parsed. Without this the lookup hits the
    # process-wide registry store, which may point at a database an earlier test removed.
    class FakeRegistryStore:
        def __init__(self):
            self.asked_for = []

        def get_registered_model(self, name):
            self.asked_for.append(name)
            raise MlflowException(f"Registered Model {name!r} not found", RESOURCE_DOES_NOT_EXIST)

    fake = FakeRegistryStore()
    monkeypatch.setattr(auth_module, "_get_model_registry_store", lambda: fake)

    def gated_names(uri):
        requirements = auth_module._source_prompt_requirements(uri)
        if requirements is None:
            return "REFUSED"
        if not requirements:
            return "NO_REQUIREMENT"
        return [
            r.resource_id
            for r in requirements
            if r.resource_type == auth_module.RESOURCE_TYPE_PROMPT
        ]

    # A `prompts:/` URI resolves to exactly the name the loader parses out of it.
    for uri in (
        "prompts:/plain@prod",
        "prompts:/my@weird@prod",
        "prompts:/a@b@c",
        "prompts:/a@b/3",
        "prompts:/name/3",
    ):
        assert gated_names(uri) == [_parse_model_uri(uri, scheme="prompts").name]

    # The two forms the old first-`@` split got wrong, spelled out.
    assert gated_names("prompts:/my@weird@prod") == ["my@weird"]
    assert gated_names("prompts:/a@b/3") == ["a@b"]

    # A bare name is normalized to `prompts:/<value>@latest`, so the whole value is the name --
    # `other@latest` loads a prompt literally named `other@latest`. Both readings are required so
    # a DENY on either the literal name or the alias-stripped one stops the job.
    assert gated_names("plainname") == ["plainname"]
    assert gated_names("other@latest") == ["other@latest", "other"]

    # Unresolvable forms refuse instead of authorizing a name the gate could not read.
    # `prompts:/plain` has no version or alias, which prompts have no form for; `@prod` has no
    # name before the alias.
    for uri in ("prompts:/plain", "prompts:/", "prompts:/@prod", "@prod"):
        assert gated_names(uri) == "REFUSED"

    # An absent source prompt adds no requirement at all.
    assert gated_names("") == "NO_REQUIREMENT"
    assert "my@weird" in fake.asked_for


def test_optimizer_gateway_endpoint_requirement_is_keyed_by_id(monkeypatch):
    """`gateway_endpoint` grants are keyed by generated id, so requiring the name matched nothing.

    The config carries `gateway:/<name>`; grants are written against `e-...`. The requirement
    therefore found no grant and a denied endpoint was not blocked. Resolve the name the way
    every other gateway route addresses an endpoint, and refuse when it cannot be resolved.
    """
    resolved = SimpleNamespace(endpoint_id="e-0123456789abcdef0123456789abcdef")

    class FakeStore:
        def __init__(self):
            self.asked_for = []

        def get_gateway_endpoint(self, endpoint_id=None, name=None):
            self.asked_for.append(name)
            if name == "known-endpoint":
                return resolved
            raise MlflowException("GatewayEndpoint not found", RESOURCE_DOES_NOT_EXIST)

    fake = FakeStore()
    monkeypatch.setattr(auth_module, "_get_tracking_store", lambda: fake)

    def requirement_for(model):
        return auth_module._optimizer_gateway_endpoint_requirement(
            json.dumps({"reflection_model": model})
        )

    # A resolvable endpoint is required by its stored id, not the name the caller supplied.
    requirement = requirement_for("gateway:/known-endpoint")
    assert requirement.resource_type == auth_module.RESOURCE_TYPE_GATEWAY_ENDPOINT
    assert requirement.resource_id == resolved.endpoint_id
    assert fake.asked_for == ["known-endpoint"]

    # An endpoint that cannot be resolved refuses rather than dropping the requirement.
    assert requirement_for("gateway:/missing") is auth_module._OPTIMIZER_ENDPOINT_UNRESOLVED

    # A model served by another provider names no gateway endpoint, so nothing is required.
    assert requirement_for("openai:/gpt-4o") is None
    assert auth_module._optimizer_gateway_endpoint_requirement("") is None
    assert auth_module._optimizer_gateway_endpoint_requirement("not json") is None


def _search_logged_models_pages(tracking_uri, auth, body, max_pages=4):
    """Walk `logged-models/search` pages, returning (status, names) per page."""
    pages = []
    token = None
    for _ in range(max_pages):
        payload = dict(body)
        if token:
            payload["page_token"] = token
        resp = requests.post(
            f"{tracking_uri}/api/2.0/mlflow/logged-models/search", json=payload, auth=auth
        )
        body_json = resp.json() if resp.status_code == 200 else {}
        names = [m["info"]["name"] for m in body_json.get("models", [])]
        pages.append((resp.status_code, names))
        token = body_json.get("next_page_token")
        if resp.status_code != 200 or not token:
            break
    return pages


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
@pytest.mark.parametrize("has_readable_tail", [False, True])
@pytest.mark.parametrize("max_results", [1, 2])
def test_search_logged_models_paginates_authorized_experiments(
    client, monkeypatch, has_readable_tail, max_results
):
    owner, owner_pw = create_user(client.tracking_uri)
    stranger, stranger_pw = create_user(client.tracking_uri)

    with User(owner, owner_pw, monkeypatch):
        readable = client.create_experiment("lm-pagination-readable")
    with User(stranger, stranger_pw, monkeypatch):
        hidden = client.create_experiment("lm-pagination-hidden")

    models = [
        ("a1", readable, (owner, owner_pw)),
        ("a2", hidden, (stranger, stranger_pw)),
        ("a3", readable, (owner, owner_pw)),
        ("a4", hidden, (stranger, stranger_pw)),
        ("a5", hidden, (stranger, stranger_pw)),
        ("a6", hidden, (stranger, stranger_pw)),
    ]
    if has_readable_tail:
        models.extend([
            ("a7", readable, (owner, owner_pw)),
            ("a8", hidden, (stranger, stranger_pw)),
        ])
    for name, experiment_id, as_user in models:
        with User(as_user[0], as_user[1], monkeypatch):
            client.create_logged_model(experiment_id=experiment_id, name=name)

    body = {
        "experiment_ids": [readable, hidden],
        "max_results": max_results,
        "order_by": [{"field_name": "name", "ascending": True}],
    }
    pages = _search_logged_models_pages(client.tracking_uri, (owner, owner_pw), body)

    # Every page the caller is handed must succeed: no rejected self-issued token.
    assert [status for status, _ in pages] == [200] * len(pages)
    # No page is empty, so no token promised rows that filtering had already removed.
    assert all(names for _, names in pages)
    # Only readable rows, each served exactly once.
    served = [name for _, names in pages for name in names]
    expected_names = ["a1", "a3", "a7"] if has_readable_tail else ["a1", "a3"]
    assert served == expected_names
    assert [names for _, names in pages] == [
        expected_names[i : i + max_results] for i in range(0, len(expected_names), max_results)
    ]


def test_a_deny_holds_for_every_spelling_of_the_experiment_id(client, monkeypatch):
    # The tracking store reads the experiment ID with int(), so these all name the same
    # experiment, and a grant on it must apply to each of them.
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        experiment_id = client.create_experiment("experiment-id-spellings")
    response = _send_rest_tracking_post_request(
        client.tracking_uri,
        "/api/3.0/mlflow/scorers/register",
        json_payload={
            "experiment_id": experiment_id,
            "name": "denied_scorer",
            "serialized_scorer": '{"name": "denied_scorer", "type": "pyfunc"}',
        },
        auth=(owner, owner_pw),
    )
    response.raise_for_status()
    spellings = [experiment_id, f"0{experiment_id}", f" {experiment_id}", f"+{experiment_id}"]

    # A user without grants gets the default READ for every spelling, so each one reaches the
    # same experiment and scorer, and the 403s below come from the grants.
    reader, reader_pw = create_user(client.tracking_uri)
    for spelling in spellings:
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/get",
            params={"experiment_id": spelling, "name": "denied_scorer"},
            auth=(reader, reader_pw),
        )
        assert response.status_code == 200, spelling
        response = requests.get(
            url=client.tracking_uri + "/api/2.0/mlflow/experiments/get",
            params={"experiment_id": spelling},
            auth=(reader, reader_pw),
        )
        assert response.status_code == 200, spelling

    scorer_denied, scorer_denied_pw = create_user(client.tracking_uri)
    pattern = auth_module.store._scorer_pattern(experiment_id, "denied_scorer")
    grant_role_permission(client.tracking_uri, scorer_denied, "scorer", pattern, "DENY")
    for spelling in spellings:
        response = requests.get(
            url=client.tracking_uri + "/api/3.0/mlflow/scorers/get",
            params={"experiment_id": spelling, "name": "denied_scorer"},
            auth=(scorer_denied, scorer_denied_pw),
        )
        assert response.status_code == 403, spelling

    experiment_denied, experiment_denied_pw = create_user(client.tracking_uri)
    grant_role_permission(
        client.tracking_uri, experiment_denied, "experiment", experiment_id, "DENY"
    )
    for spelling in spellings:
        response = requests.get(
            url=client.tracking_uri + "/api/2.0/mlflow/experiments/get",
            params={"experiment_id": spelling},
            auth=(experiment_denied, experiment_denied_pw),
        )
        assert response.status_code == 403, spelling


@pytest.mark.parametrize("encode", [json.dumps, lambda body: json.dumps(json.dumps(body))])
def test_delete_authorizes_body_params_regardless_of_content_type(client, monkeypatch, encode):
    owner, owner_pw = create_user(client.tracking_uri)
    other, other_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        client.create_registered_model("victim_model")
    with User(other, other_pw, monkeypatch):
        client.create_registered_model("own_model")

    # Handlers read the JSON body whatever the Content-Type, so auth must check the body name.
    response = requests.delete(
        url=client.tracking_uri + "/api/2.0/mlflow/registered-models/delete",
        params={"name": "own_model"},
        data=encode({"name": "victim_model"}),
        headers={"Content-Type": "text/plain"},
        auth=(other, other_pw),
    )

    assert response.status_code == 403
    with User(owner, owner_pw, monkeypatch):
        assert client.get_registered_model("victim_model").name == "victim_model"


def test_delete_with_double_encoded_body_cleans_up_permissions(client, monkeypatch):
    owner, owner_pw = create_user(client.tracking_uri)
    with User(owner, owner_pw, monkeypatch):
        client.create_registered_model("own_model")

    response = requests.delete(
        url=client.tracking_uri + "/api/2.0/mlflow/registered-models/delete",
        data=json.dumps(json.dumps({"name": "own_model"})),
        headers={"Content-Type": "text/plain"},
        auth=(owner, owner_pw),
    )

    assert response.status_code == 200


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_run_permission_checks_camel_case_run_id(client, monkeypatch):
    victim, victim_password = create_user(client.tracking_uri)
    attacker, attacker_password = create_user(client.tracking_uri)
    with User(victim, victim_password, monkeypatch):
        victim_run = client.create_run(client.create_experiment("victim_exp"))
    with User(attacker, attacker_password, monkeypatch):
        own_run = client.create_run(client.create_experiment("attacker_exp"))

    response = requests.post(
        url=client.tracking_uri + "/api/2.0/mlflow/runs/update",
        json={"runId": victim_run.info.run_id, "run_uuid": own_run.info.run_id, "status": "FAILED"},
        auth=(attacker, attacker_password),
    )

    assert response.status_code == 403
    with User(victim, victim_password, monkeypatch):
        assert client.get_run(victim_run.info.run_id).info.status == "RUNNING"

    # GET handlers ignore `runId` in the query string, so it must not be authorized either.
    response = requests.get(
        url=client.tracking_uri + "/api/2.0/mlflow/runs/get",
        params={"runId": own_run.info.run_id, "run_uuid": victim_run.info.run_id},
        auth=(attacker, attacker_password),
    )
    assert response.status_code == 403


@pytest.mark.parametrize(
    "client",
    [{"MLFLOW_AUTH_CONFIG_PATH": "fixtures/no_permission_auth.ini"}],
    indirect=True,
)
def test_finalize_logged_model_acts_on_url_model_id(client, monkeypatch):
    victim, victim_password = create_user(client.tracking_uri)
    attacker, attacker_password = create_user(client.tracking_uri)
    with User(victim, victim_password, monkeypatch):
        victim_model = client.create_logged_model(client.create_experiment("victim_exp"))
    with User(attacker, attacker_password, monkeypatch):
        own_model = client.create_logged_model(client.create_experiment("attacker_exp"))

    response = requests.patch(
        url=client.tracking_uri + f"/api/2.0/mlflow/logged-models/{own_model.model_id}",
        json={"model_id": victim_model.model_id, "status": LoggedModelStatus.FAILED.to_int()},
        auth=(attacker, attacker_password),
    )

    assert response.status_code == 200
    with User(victim, victim_password, monkeypatch):
        assert client.get_logged_model(victim_model.model_id).status == LoggedModelStatus.PENDING
    with User(attacker, attacker_password, monkeypatch):
        assert client.get_logged_model(own_model.model_id).status == LoggedModelStatus.FAILED


@pytest.mark.parametrize("path", ["42\\run-id\\artifacts\\f", "42%5Crun-id%5Cartifacts%5Cf"])
def test_parse_artifact_auth_target_rejects_backslash(path):
    # Auth splits on `/` only, so a backslash path would otherwise name no experiment and fall
    # back to the default permission, while some stores serve it from experiment 42.
    assert auth_module._parse_artifact_auth_target(path).invalid


@pytest.mark.parametrize(
    "path",
    [
        "42/0123456789abcdef0123456789abcdef/artifacts/inputs\\mydir/data.csv",
        "42/0123456789abcdef0123456789abcdef/artifacts/inputs%5Cmydir/data.csv",
        "42/models/m-1/artifacts/a\\b.txt",
    ],
)
def test_parse_artifact_auth_target_accepts_backslash_that_cannot_change_target(path):
    # Windows clients build `inputs\mydir` with `os.path.join` in `log_artifacts`. Read either way,
    # the path names the same experiment and tier, so it is judged as before.
    target = auth_module._parse_artifact_auth_target(path)
    assert not target.invalid
    assert target.experiment_id == "42"
