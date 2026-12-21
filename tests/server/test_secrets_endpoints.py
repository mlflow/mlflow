import json
from pathlib import Path

import pytest
from flask import Flask

from mlflow.server.handlers import get_endpoints
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore

pytestmark = pytest.mark.notrackingurimock

_API_KEY = "sk-live-0123456789abcdef"


@pytest.fixture(autouse=True)
def set_kek_passphrase(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-for-secret-endpoints")


@pytest.fixture(params=[True, False], ids=["gateway-enabled", "gateway-disabled"])
def gateway_enabled(request, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", "true" if request.param else "false")
    return request.param


@pytest.fixture
def store(tmp_path: Path, db_uri: str, monkeypatch):
    store = SqlAlchemyStore(db_uri, (tmp_path / "artifacts").as_uri())
    monkeypatch.setattr("mlflow.server.handlers._get_tracking_store", lambda *_, **__: store)
    return store


@pytest.fixture
def client(store, gateway_enabled):
    app = Flask(__name__)
    for rule, view_func, methods in get_endpoints():
        app.add_url_rule(rule, view_func=view_func, methods=methods)
    with app.test_client() as client:
        yield client


@pytest.mark.parametrize("prefix", ["/api/3.0/mlflow/secrets", "/ajax-api/3.0/mlflow/secrets"])
def test_secret_crud_through_secrets_routes(client, store, prefix):
    created = client.post(
        f"{prefix}/create",
        json={
            "secret_name": "openai-prod",
            "secret_value": {"api_key": _API_KEY},
            "provider": "openai",
            "auth_config": {"auth_mode": "api_key"},
        },
    )
    assert created.status_code == 200, created.get_data(as_text=True)
    assert _API_KEY not in created.get_data(as_text=True)
    secret = created.get_json()["secret"]
    secret_id = secret["secret_id"]
    assert secret["secret_name"] == "openai-prod"
    assert secret["provider"] == "openai"
    assert store._get_decrypted_secret(secret_id) == {"api_key": _API_KEY}

    fetched = client.get(f"{prefix}/get", query_string={"secret_id": secret_id})
    assert fetched.status_code == 200
    assert fetched.get_json()["secret"] == secret

    listed = client.get(f"{prefix}/list", query_string={"provider": "openai"})
    assert listed.status_code == 200
    assert [s["secret_id"] for s in listed.get_json()["secrets"]] == [secret_id]
    assert client.get(f"{prefix}/list", query_string={"provider": "anthropic"}).get_json() == {}

    updated = client.post(
        f"{prefix}/update",
        json={"secret_id": secret_id, "secret_value": {"api_key": "sk-rotated-9876543210"}},
    )
    assert updated.status_code == 200
    assert updated.get_json()["secret"]["masked_values"] != secret["masked_values"]
    assert store._get_decrypted_secret(secret_id) == {"api_key": "sk-rotated-9876543210"}

    deleted = client.delete(f"{prefix}/delete", json={"secret_id": secret_id})
    assert deleted.status_code == 200
    missing = client.get(f"{prefix}/get", query_string={"secret_id": secret_id})
    assert missing.status_code == 404
    assert missing.get_json()["error_code"] == "RESOURCE_DOES_NOT_EXIST"


def test_gateway_secrets_routes_share_storage_with_secrets_routes(client):
    legacy = client.post(
        "/api/3.0/mlflow/gateway/secrets/create",
        json={"secret_name": "legacy", "secret_value": {"api_key": _API_KEY}},
    )
    assert legacy.status_code == 200
    legacy_id = legacy.get_json()["secret"]["secret_id"]

    generic = client.post(
        "/api/3.0/mlflow/secrets/create",
        json={"secret_name": "generic", "secret_value": {"api_key": _API_KEY}},
    )
    assert generic.status_code == 200
    generic_id = generic.get_json()["secret"]["secret_id"]

    for list_path in ["/api/3.0/mlflow/secrets/list", "/api/3.0/mlflow/gateway/secrets/list"]:
        listed = client.get(list_path).get_json()["secrets"]
        assert {s["secret_id"] for s in listed} == {legacy_id, generic_id}

    assert (
        client.delete(
            "/api/3.0/mlflow/gateway/secrets/delete", json={"secret_id": generic_id}
        ).status_code
        == 200
    )
    assert (
        client.delete("/api/3.0/mlflow/secrets/delete", json={"secret_id": legacy_id}).status_code
        == 200
    )
    assert client.get("/api/3.0/mlflow/secrets/list").get_json() == {}


@pytest.mark.parametrize(
    "prefix",
    [
        "/api/3.0/mlflow/secrets",
        "/ajax-api/3.0/mlflow/secrets",
        "/api/3.0/mlflow/gateway/secrets",
        "/ajax-api/3.0/mlflow/gateway/secrets",
    ],
)
def test_secret_info_lookup_by_name(client, store, prefix):
    secret = store.create_secret("named-secret", {"api_key": _API_KEY})

    response = client.get(f"{prefix}/get", query_string={"secret_name": secret.secret_name})

    assert response.status_code == 200, response.get_data(as_text=True)
    assert response.get_json()["secret"]["secret_id"] == secret.secret_id
    assert response.get_json()["secret"]["secret_name"] == secret.secret_name
    assert _API_KEY not in response.get_data(as_text=True)


@pytest.mark.parametrize(
    "path",
    ["/ajax-api/3.0/mlflow/secrets/config", "/ajax-api/3.0/mlflow/gateway/secrets/config"],
)
def test_secrets_config_route(client, path):
    response = client.get(path)
    assert response.status_code == 200
    assert response.get_json() == {"secrets_available": True, "using_default_passphrase": False}


def test_provider_metadata_routes_used_by_llm_connections(client):
    providers = client.get("/ajax-api/3.0/mlflow/gateway/supported-providers")
    assert providers.status_code == 200
    assert "openai" in providers.get_json()["providers"]

    config = client.get(
        "/ajax-api/3.0/mlflow/gateway/provider-config", query_string={"provider": "openai"}
    )
    assert config.status_code == 200
    assert config.get_json()["auth_modes"]

    models = client.get(
        "/ajax-api/3.0/mlflow/gateway/supported-models", query_string={"provider": "openai"}
    )
    assert models.status_code == 200


def test_gateway_endpoints_still_follow_ai_gateway_flag(client, store, gateway_enabled):
    secret = store.create_secret(
        secret_name="k", secret_value={"api_key": _API_KEY}, provider="openai"
    )

    response = client.post(
        "/api/3.0/mlflow/gateway/model-definitions/create",
        json={
            "name": "gpt",
            "secret_id": secret.secret_id,
            "provider": "openai",
            "model_name": "gpt-4o",
        },
    )

    if gateway_enabled:
        assert response.status_code == 200, response.get_data(as_text=True)
    else:
        assert response.status_code == 501
        assert response.get_json()["error_code"] == "NOT_IMPLEMENTED"


def test_create_secret_validates_request(client, store):
    response = client.post(
        "/api/3.0/mlflow/secrets/create", json={"secret_value": {"api_key": _API_KEY}}
    )

    assert response.status_code == 400
    body = json.loads(response.get_data())
    assert body["error_code"] == "INVALID_PARAMETER_VALUE"
    assert "secret_name" in body["message"]
    assert store.list_secret_infos() == []
