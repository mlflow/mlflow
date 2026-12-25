import base64
import shutil
from unittest import mock

import pytest
from flask import Flask

from mlflow.server import auth, handlers
from mlflow.server.auth.permissions import DENY, NO_PERMISSIONS, READ
from mlflow.server.auth.sqlalchemy_store import SqlAlchemyStore as AuthSqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.utils.workspace_context import WorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

pytestmark = pytest.mark.notrackingurimock

_SECRET_LOOKUP_PATHS = [
    "/api/3.0/mlflow/secrets/get",
    "/ajax-api/3.0/mlflow/secrets/get",
    "/api/3.0/mlflow/gateway/secrets/get",
    "/ajax-api/3.0/mlflow/gateway/secrets/get",
]


@pytest.fixture(scope="session")
def cached_lookup_auth_db(tmp_path_factory):
    auth_db = tmp_path_factory.mktemp("secret-lookup-auth") / "auth.db"
    auth_store = AuthSqlAlchemyStore()
    auth_store.init_db(f"sqlite:///{auth_db}")
    auth_store.engine.dispose()
    return auth_db


@pytest.fixture(params=[False, True], ids=["workspace-disabled", "workspace-enabled"])
def lookup_setup(request, tmp_path, db_uri, monkeypatch, cached_lookup_auth_db):
    workspaces_enabled = request.param
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "secret-lookup-test-passphrase")
    monkeypatch.setattr(
        auth,
        "auth_config",
        auth.auth_config._replace(
            default_permission=NO_PERMISSIONS.name,
            grant_default_workspace_access=False,
            authorization_function="mlflow.server.auth:authenticate_request_basic_auth",
        ),
    )
    auth_db = tmp_path / "auth.db"
    shutil.copy2(cached_lookup_auth_db, auth_db)
    auth_store = AuthSqlAlchemyStore()
    auth_store.init_db(f"sqlite:///{auth_db}")
    monkeypatch.setattr(auth, "store", auth_store)
    user = auth_store.create_user("lookup-reader", "synthetic-test-password")
    workspace = "lookup-workspace" if workspaces_enabled else DEFAULT_WORKSPACE_NAME
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    tracking_store = store_cls(db_uri, (tmp_path / "artifacts").as_uri())
    request.addfinalizer(tracking_store._dispose_engine)
    request.addfinalizer(auth_store.engine.dispose)
    monkeypatch.setattr(auth, "_get_tracking_store", lambda: tracking_store)
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: tracking_store)
    with WorkspaceContext(workspace):
        secret = tracking_store.create_secret("readable", {"api_key": "synthetic-test-key"})
        tracking_store.create_secret("unreadable", {"api_key": "synthetic-unreadable-key"})
        role = auth_store.create_role("secret-reader", workspace)
        auth_store.add_role_permission(role.id, "gateway_secret", secret.secret_id, READ.name)
        auth_store.assign_role_to_user(user.id, role.id)
        yield tracking_store, auth_store, secret


@pytest.fixture(params=[False, True], ids=["gateway-disabled", "gateway-enabled"])
def lookup_client(lookup_setup, request, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", str(request.param).lower())
    app = Flask(__name__)
    app.before_request(auth._before_request)
    for path in _SECRET_LOOKUP_PATHS:
        app.add_url_rule(path, view_func=handlers._get_gateway_secret_info)
    client = app.test_client()
    credentials = base64.b64encode(b"lookup-reader:synthetic-test-password").decode("ascii")
    client.environ_base["HTTP_AUTHORIZATION"] = f"Basic {credentials}"
    return client


@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
@pytest.mark.parametrize("by_name", [False, True])
def test_authorized_secret_lookup_fetches_canonical_id(lookup_setup, lookup_client, path, by_name):
    tracking_store, _, secret = lookup_setup
    params = {"secret_name": secret.secret_name} if by_name else {"secret_id": secret.secret_id}
    with mock.patch.object(
        tracking_store, "get_secret_info", wraps=tracking_store.get_secret_info
    ) as lookup:
        response = lookup_client.get(path, query_string=params)

    assert response.status_code == 200, response.get_data(as_text=True)
    assert response.json["secret"]["secret_id"] == secret.secret_id
    assert response.json["secret"]["secret_name"] == secret.secret_name
    assert "synthetic-test-key" not in response.get_data(as_text=True)
    lookup.assert_called_with(secret_id=secret.secret_id)


@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
@pytest.mark.parametrize("secret_name", ["unreadable", "missing"])
def test_unreadable_or_missing_secret_name_is_forbidden(lookup_client, path, secret_name):
    response = lookup_client.get(path, query_string={"secret_name": secret_name})

    assert response.status_code == 403
    assert response.get_data(as_text=True) == "Permission denied"


@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
@pytest.mark.parametrize("selector", ["missing", "empty", "both"])
def test_secret_lookup_rejects_invalid_selectors(lookup_setup, lookup_client, path, selector):
    _, _, secret = lookup_setup
    params = {
        "missing": {},
        "empty": {"secret_id": "", "secret_name": ""},
        "both": {"secret_id": secret.secret_id, "secret_name": secret.secret_name},
    }[selector]

    response = lookup_client.get(path, query_string=params)

    assert response.status_code == 400
    assert response.json["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "Exactly one of" in response.json["message"]


@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
def test_secret_lookup_grant_uses_resource_workspace(lookup_setup, lookup_client, path):
    _, auth_store, secret = lookup_setup
    user = auth_store.create_user("other-reader", "synthetic-other-password")
    role = auth_store.create_role("other-reader", "other-workspace")
    auth_store.add_role_permission(role.id, "gateway_secret", secret.secret_id, READ.name)
    auth_store.assign_role_to_user(user.id, role.id)
    credentials = base64.b64encode(b"other-reader:synthetic-other-password").decode("ascii")

    response = lookup_client.get(
        path,
        query_string={"secret_name": secret.secret_name},
        headers={"Authorization": f"Basic {credentials}"},
    )

    assert response.status_code == 403


@pytest.mark.parametrize("lookup_setup", [True], indirect=True)
@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize("allowed_workspace", ["team-a", "team-b"])
def test_same_named_secrets_use_workspace_grants(
    lookup_setup, lookup_client, path, by_name, allowed_workspace
):
    tracking_store, auth_store, _ = lookup_setup
    secrets = {}
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            secret = tracking_store.create_secret(
                "shared-name", {"api_key": f"synthetic-key-{workspace}"}
            )
            secrets[workspace] = secret
            auth_store.grant_user_permission(
                "lookup-reader",
                "gateway_secret",
                secret.secret_id,
                READ.name if workspace == allowed_workspace else DENY.name,
            )

    for workspace, secret in secrets.items():
        params = {"secret_name": secret.secret_name} if by_name else {"secret_id": secret.secret_id}
        with WorkspaceContext(workspace):
            response = lookup_client.get(path, query_string=params)

        if workspace == allowed_workspace:
            assert response.status_code == 200, response.get_data(as_text=True)
            assert response.json["secret"]["secret_id"] == secret.secret_id
            assert f"synthetic-key-{workspace}" not in response.get_data(as_text=True)
        else:
            assert response.status_code == 403


@pytest.mark.parametrize("path", _SECRET_LOOKUP_PATHS)
def test_secret_lookup_artifacts_only_does_not_query_store(
    lookup_setup, lookup_client, monkeypatch, path
):
    tracking_store, _, _ = lookup_setup
    monkeypatch.setenv("_MLFLOW_SERVER_ARTIFACTS_ONLY", "true")
    with mock.patch.object(
        tracking_store, "get_secret_info", wraps=tracking_store.get_secret_info
    ) as lookup:
        response = lookup_client.get(path, query_string={"secret_name": "missing"})

    assert response.status_code == 503
    assert "--artifacts-only" in response.get_data(as_text=True)
    lookup.assert_not_called()
