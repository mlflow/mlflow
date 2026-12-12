import uuid
from pathlib import Path

import pytest

from mlflow.entities import GatewaySecretInfo, SecretInfo
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES, MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.store.tracking.dbmodels.models import (
    SqlGatewayModelDefinition,
    SqlGatewaySecret,
    SqlSecret,
)
from mlflow.store.tracking.secrets import SecretsStoreMixin
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.utils.workspace_context import WorkspaceContext

pytestmark = pytest.mark.notrackingurimock


@pytest.fixture(autouse=True)
def set_kek_passphrase(monkeypatch):
    monkeypatch.setenv("MLFLOW_CRYPTO_KEK_PASSPHRASE", "test-passphrase-for-secret-tests")


@pytest.fixture(autouse=True, params=[False, True], ids=["workspace-disabled", "workspace-enabled"])
def workspaces_enabled(request, monkeypatch):
    enabled = request.param
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true" if enabled else "false")
    if enabled:
        with WorkspaceContext(f"secrets-test-{uuid.uuid4().hex}"):
            yield enabled
    else:
        yield enabled


@pytest.fixture
def store(tmp_path: Path, db_uri: str, workspaces_enabled):
    artifact_uri = tmp_path / "artifacts"
    artifact_uri.mkdir(exist_ok=True)
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    s = store_cls(MLFLOW_TRACKING_URI.get() or db_uri, artifact_uri.as_uri())
    yield s
    with s.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlGatewayModelDefinition).delete()
        session.query(SqlSecret).delete()


def test_gateway_era_names_alias_generic_secret_types():
    assert SqlGatewaySecret is SqlSecret
    assert GatewaySecretInfo is SecretInfo


def test_sqlalchemy_store_provides_secrets_api(store: SqlAlchemyStore):
    assert isinstance(store, SecretsStoreMixin)


def test_secret_lifecycle(store: SqlAlchemyStore):
    created = store.create_secret(
        secret_name="openai-prod",
        secret_value={"api_key": "sk-original-123456"},
        provider="openai",
        auth_config={"api_base": "https://api.openai.com/v1"},
        created_by="alice",
    )

    assert isinstance(created, SecretInfo)
    assert created.secret_id.startswith("s-")
    assert created.created_by == "alice"
    assert "sk-original-123456" not in created.masked_values["api_key"]
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "sk-original-123456"}

    assert store.get_secret_info(secret_id=created.secret_id) == created
    assert store.get_secret_info(secret_name="openai-prod") == created
    assert [s.secret_id for s in store.list_secret_infos(provider="openai")] == [created.secret_id]
    assert store.list_secret_infos(provider="anthropic") == []

    updated = store.update_secret(
        secret_id=created.secret_id,
        secret_value={"api_key": "sk-rotated-654321"},
        auth_config={},
        updated_by="bob",
    )

    assert updated.secret_id == created.secret_id
    assert updated.secret_name == created.secret_name
    assert updated.auth_config is None
    assert updated.last_updated_by == "bob"
    assert updated.masked_values != created.masked_values
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "sk-rotated-654321"}

    store.delete_secret(created.secret_id)

    with pytest.raises(MlflowException, match="not found") as exc:
        store.get_secret_info(secret_id=created.secret_id)
    assert exc.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
    assert store.list_secret_infos() == []


def test_update_secret_without_value_keeps_ciphertext(store: SqlAlchemyStore):
    created = store.create_secret(
        secret_name="anthropic-dev",
        secret_value={"api_key": "sk-ant-abcdef"},
        provider="anthropic",
    )

    updated = store.update_secret(
        secret_id=created.secret_id, auth_config={"api_base": "https://api.anthropic.com"}
    )

    assert updated.masked_values == created.masked_values
    assert updated.auth_config == {"api_base": "https://api.anthropic.com"}
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "sk-ant-abcdef"}


def test_create_secret_duplicate_name_raises(store: SqlAlchemyStore):
    store.create_secret(secret_name="dup", secret_value={"api_key": "v1"})

    with pytest.raises(MlflowException, match="already exists") as exc:
        store.create_secret(secret_name="dup", secret_value={"api_key": "v2"})
    assert exc.value.error_code == ErrorCode.Name(RESOURCE_ALREADY_EXISTS)


@pytest.mark.parametrize("missing", ["update", "delete", "decrypt"])
def test_secret_mutations_on_missing_secret_raise_not_found(store: SqlAlchemyStore, missing):
    operation = {
        "update": lambda: store.update_secret(secret_id="s-missing", auth_config={}),
        "delete": lambda: store.delete_secret("s-missing"),
        "decrypt": lambda: store._get_decrypted_secret("s-missing"),
    }[missing]

    with pytest.raises(MlflowException, match="not found") as exc:
        operation()
    assert exc.value.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)


def test_gateway_era_method_names_share_storage_with_generic_names(store: SqlAlchemyStore):
    legacy = store.create_gateway_secret(
        secret_name="legacy", secret_value={"api_key": "sk-legacy-111111"}, provider="openai"
    )
    generic = store.create_secret(
        secret_name="generic", secret_value={"api_key": "sk-generic-222222"}, provider="openai"
    )

    assert {s.secret_id for s in store.list_secret_infos()} == {
        legacy.secret_id,
        generic.secret_id,
    }

    store.update_gateway_secret(generic.secret_id, secret_value={"api_key": "sk-rotated-333333"})
    store.update_secret(legacy.secret_id, secret_value={"api_key": "sk-rotated-444444"})
    assert store._get_decrypted_secret(generic.secret_id) == {"api_key": "sk-rotated-333333"}
    assert store._get_decrypted_secret(legacy.secret_id) == {"api_key": "sk-rotated-444444"}

    store.delete_gateway_secret(generic.secret_id)
    store.delete_secret(legacy.secret_id)
    assert store.list_secret_infos() == []


def test_delete_secret_orphans_gateway_model_definitions(store: SqlAlchemyStore):
    secret = store.create_secret(
        secret_name="shared-key", secret_value={"api_key": "sk-shared-555555"}, provider="openai"
    )
    model_definition = store.create_gateway_model_definition(
        name="gpt", secret_id=secret.secret_id, provider="openai", model_name="gpt-4o"
    )
    assert model_definition.secret_name == "shared-key"

    store.delete_secret(secret.secret_id)

    orphaned = store.get_gateway_model_definition(model_definition.model_definition_id)
    assert orphaned.secret_id is None


def test_secrets_are_scoped_to_the_active_workspace(store: SqlAlchemyStore, workspaces_enabled):
    if not workspaces_enabled:
        pytest.skip("Workspace isolation only applies when workspaces are enabled")

    workspace_a = f"secrets-a-{uuid.uuid4().hex}"
    workspace_b = f"secrets-b-{uuid.uuid4().hex}"

    with WorkspaceContext(workspace_a):
        secret_a = store.create_secret(secret_name="team-key", secret_value={"api_key": "sk-a"})
        assert secret_a.workspace == workspace_a

    with WorkspaceContext(workspace_b):
        assert store.list_secret_infos() == []
        with pytest.raises(MlflowException, match="not found"):
            store.get_secret_info(secret_id=secret_a.secret_id)
        with pytest.raises(MlflowException, match="not found"):
            store.update_secret(secret_a.secret_id, secret_value={"api_key": "sk-hijack"})
        with pytest.raises(MlflowException, match="not found"):
            store.delete_secret(secret_a.secret_id)
        secret_b = store.create_secret(secret_name="team-key", secret_value={"api_key": "sk-b"})

    with WorkspaceContext(workspace_a):
        assert [s.secret_id for s in store.list_secret_infos()] == [secret_a.secret_id]
        assert store._get_decrypted_secret(secret_a.secret_id) == {"api_key": "sk-a"}

    with WorkspaceContext(workspace_b):
        assert [s.secret_id for s in store.list_secret_infos()] == [secret_b.secret_id]
