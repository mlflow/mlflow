import json
from unittest import mock

import pytest
from flask import Flask
from werkzeug.datastructures import Authorization

from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import GATEWAY_DISABLED_MESSAGE
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, INVALID_PARAMETER_VALUE
from mlflow.server import auth, handlers
from mlflow.server.auth.permissions import DENY, NO_PERMISSIONS, READ
from mlflow.server.auth.sqlalchemy_store import SqlAlchemyStore as AuthSqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.utils.proto_json_utils import message_to_json
from mlflow.utils.workspace_context import WorkspaceContext


@pytest.fixture
def secret_store(tmp_path, monkeypatch, db_uri):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "gateway-lookup-test-passphrase")
    store = SqlAlchemyStore(db_uri, str(tmp_path / "artifacts"))
    secret = store.create_gateway_secret(
        secret_name="lookup-test", secret_value={"api_key": "synthetic-test-key"}, provider="openai"
    )
    return store, secret


@pytest.fixture
def lookup_client(secret_store, monkeypatch):
    store, _ = secret_store
    return create_lookup_test_client(store, monkeypatch)


def create_lookup_test_client(store, monkeypatch):
    app = Flask(__name__)
    app.before_request(auth._before_request)
    app.add_url_rule(
        "/api/3.0/mlflow/gateway/secrets/get", view_func=handlers._get_gateway_secret_info
    )
    monkeypatch.setattr(auth, "_get_tracking_store", lambda: store)
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    monkeypatch.setattr(
        auth, "authenticate_request", lambda: Authorization("basic", {"username": "reader"})
    )
    monkeypatch.setattr(auth, "sender_is_admin", lambda: False)
    return app.test_client()


@pytest.fixture
def workspace_lookup_client(tmp_path, monkeypatch, db_uri):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "gateway-lookup-test-passphrase")
    tracking_store = WorkspaceAwareSqlAlchemyStore(db_uri, str(tmp_path / "artifacts"))
    auth_store = AuthSqlAlchemyStore()
    auth_store.init_db(f"sqlite:///{tmp_path / 'auth.db'}")
    auth_store.create_user("reader", "synthetic-password", is_admin=False)
    monkeypatch.setattr(auth, "store", auth_store)
    monkeypatch.setattr(
        auth,
        "auth_config",
        auth.auth_config._replace(
            default_permission=NO_PERMISSIONS.name, grant_default_workspace_access=False
        ),
    )
    secrets = {}
    for workspace in ["team-a", "team-b"]:
        with WorkspaceContext(workspace):
            secrets[workspace] = tracking_store.create_gateway_secret(
                secret_name="shared-name",
                secret_value={"api_key": f"synthetic-key-{workspace}"},
                provider="openai",
            )

    yield create_lookup_test_client(tracking_store, monkeypatch), auth_store, secrets

    tracking_store.engine.dispose()
    auth_store.engine.dispose()


@pytest.mark.parametrize(
    "query",
    ["id", "name", "empty_id", "empty_name"],
)
def test_get_gateway_secret_info_by_id_or_name(secret_store, query):
    store, secret = secret_store
    params = {
        "id": {"secret_id": secret.secret_id},
        "name": {"secret_name": secret.secret_name},
        "empty_id": {"secret_id": "", "secret_name": secret.secret_name},
        "empty_name": {"secret_id": secret.secret_id, "secret_name": ""},
    }[query]
    with (
        Flask(__name__).test_request_context(query_string=params),
        mock.patch.object(handlers, "_get_tracking_store", return_value=store),
    ):
        response = handlers._get_gateway_secret_info()

    assert response.status_code == 200
    assert response.json == {"secret": json.loads(message_to_json(secret.to_proto()))}
    assert "synthetic-test-key" not in response.get_data(as_text=True)


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({}, "Exactly one of"),
        ({"secret_id": "", "secret_name": ""}, "Exactly one of"),
        ({"secret_id": "id", "secret_name": "name"}, "Exactly one of"),
        ({"secret_name": "missing"}, "not found"),
        ({"secret_id": "missing"}, "not found"),
    ],
)
def test_get_gateway_secret_info_invalid_lookup(secret_store, params, message):
    store, _ = secret_store
    with (
        Flask(__name__).test_request_context(query_string=params),
        mock.patch.object(handlers, "_get_tracking_store", return_value=store),
    ):
        response = handlers._get_gateway_secret_info()

    assert response.status_code == (404 if message == "not found" else 400)
    assert message in response.json["message"]


@pytest.mark.parametrize("by_name", [False, True])
@pytest.mark.parametrize(("permission", "allowed"), [(READ, True), (NO_PERMISSIONS, False)])
def test_gateway_secret_lookup_checks_resolved_id(secret_store, by_name, permission, allowed):
    store, secret = secret_store
    params = {"secret_name": secret.secret_name} if by_name else {"secret_id": secret.secret_id}
    with (
        Flask(__name__).test_request_context(query_string=params),
        mock.patch.object(auth, "_get_tracking_store", return_value=store),
        mock.patch.object(auth, "_get_gateway_secret_permission", return_value=permission) as check,
    ):
        assert auth.validate_can_read_gateway_secret() is allowed
    check.assert_called_once_with(secret.secret_id)


@pytest.mark.parametrize(
    "params",
    [{}, {"secret_id": "", "secret_name": ""}, {"secret_id": "id", "secret_name": "name"}],
)
def test_gateway_secret_lookup_authorization_rejects_invalid_alternatives(secret_store, params):
    store, _ = secret_store
    with (
        Flask(__name__).test_request_context(query_string=params),
        mock.patch.object(auth, "_get_tracking_store", return_value=store),
        mock.patch.object(auth, "_get_gateway_secret_permission") as check,
        pytest.raises(MlflowException, match="Exactly one of"),
    ):
        auth.validate_can_read_gateway_secret()
    check.assert_not_called()


@pytest.mark.parametrize("by_name", [False, True])
def test_authorized_lookup_fetches_by_canonical_id(lookup_client, secret_store, by_name):
    store, secret = secret_store
    params = {"secret_name": secret.secret_name} if by_name else {"secret_id": secret.secret_id}
    with (
        mock.patch.object(auth, "_get_gateway_secret_permission", return_value=READ) as permission,
        mock.patch.object(store, "get_secret_info", wraps=store.get_secret_info) as lookup,
    ):
        response = lookup_client.get("/api/3.0/mlflow/gateway/secrets/get", query_string=params)

    assert response.status_code == 200
    assert response.json == {"secret": json.loads(message_to_json(secret.to_proto()))}
    permission.assert_called_once_with(secret.secret_id)
    assert lookup.call_args == mock.call(secret_id=secret.secret_id)


@pytest.mark.parametrize("secret_name", ["lookup-test", "missing"])
def test_unauthorized_name_lookup_returns_forbidden(lookup_client, secret_store, secret_name):
    _, secret = secret_store
    with mock.patch.object(
        auth, "_get_gateway_secret_permission", return_value=NO_PERMISSIONS
    ) as permission:
        response = lookup_client.get(
            "/api/3.0/mlflow/gateway/secrets/get", query_string={"secret_name": secret_name}
        )

    assert response.status_code == 403
    if secret_name == secret.secret_name:
        permission.assert_called_once_with(secret.secret_id)
    else:
        permission.assert_not_called()


@pytest.mark.parametrize("allowed_workspace", ["team-a", "team-b"])
@pytest.mark.parametrize("by_name", [False, True])
def test_workspace_lookup_honors_real_secret_grants(
    workspace_lookup_client, allowed_workspace, by_name
):
    client, auth_store, secrets = workspace_lookup_client
    for workspace, secret in secrets.items():
        with WorkspaceContext(workspace):
            auth_store.grant_user_permission(
                "reader",
                "gateway_secret",
                secret.secret_id,
                READ.name if workspace == allowed_workspace else DENY.name,
            )

    for workspace, secret in secrets.items():
        params = {"secret_name": secret.secret_name} if by_name else {"secret_id": secret.secret_id}
        with WorkspaceContext(workspace):
            response = client.get("/api/3.0/mlflow/gateway/secrets/get", query_string=params)

        if workspace == allowed_workspace:
            assert response.status_code == 200
            assert response.json == {"secret": json.loads(message_to_json(secret.to_proto()))}
            assert f"synthetic-key-{workspace}" not in response.get_data(as_text=True)
        else:
            assert response.status_code == 403


@pytest.mark.parametrize(
    ("env_var", "value", "status", "message"),
    [
        ("MLFLOW_ENABLE_AI_GATEWAY", "false", 501, GATEWAY_DISABLED_MESSAGE),
        ("_MLFLOW_SERVER_ARTIFACTS_ONLY", "true", 503, "--artifacts-only"),
    ],
)
def test_authenticated_lookup_respects_disabled_modes(
    lookup_client, monkeypatch, env_var, value, status, message
):
    monkeypatch.setenv(env_var, value)
    with (
        mock.patch.object(auth, "_get_tracking_store") as lookup,
        mock.patch.object(auth, "_get_gateway_secret_permission") as permission,
    ):
        response = lookup_client.get(
            "/api/3.0/mlflow/gateway/secrets/get", query_string={"secret_name": "missing"}
        )

    assert response.status_code == status
    assert message in response.get_data(as_text=True)
    lookup.assert_not_called()
    permission.assert_not_called()


@pytest.mark.parametrize("error_code", [INVALID_PARAMETER_VALUE, INTERNAL_ERROR])
def test_name_lookup_authorization_preserves_other_errors(secret_store, error_code):
    store, _ = secret_store
    with (
        Flask(__name__).test_request_context(query_string={"secret_name": "lookup-test"}),
        mock.patch.object(auth, "_get_tracking_store", return_value=store),
        mock.patch.object(
            store, "get_secret_info", side_effect=MlflowException("lookup failed", error_code)
        ),
        pytest.raises(MlflowException, match="lookup failed") as exc,
    ):
        auth.validate_can_read_gateway_secret()
    assert exc.value.error_code == MlflowException("", error_code).error_code
