import json
from unittest import mock

import pytest
from flask import Flask

from mlflow.exceptions import MlflowException
from mlflow.server import auth, handlers
from mlflow.server.auth.permissions import NO_PERMISSIONS, READ
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.proto_json_utils import message_to_json


@pytest.fixture
def secret_store(tmp_path, monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "gateway-lookup-test-passphrase")
    store = SqlAlchemyStore(f"sqlite:///{tmp_path / 'tracking.db'}", str(tmp_path / "artifacts"))
    secret = store.create_gateway_secret(
        secret_name="lookup-test", secret_value={"api_key": "synthetic-test-key"}, provider="openai"
    )
    return store, secret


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
