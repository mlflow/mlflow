import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import wraps
from pathlib import Path
from threading import Event
from unittest.mock import ANY, create_autospec, patch

import pytest

from mlflow.assistant import gateway_connection
from mlflow.entities import GatewaySecretInfo, SecretInfo
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES, MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS, RESOURCE_DOES_NOT_EXIST, ErrorCode
from mlflow.protos.service_pb2 import UpdateGatewaySecret
from mlflow.server import app, handlers
from mlflow.store.tracking.dbmodels.models import (
    SqlGatewaySecret,
    SqlSecret,
)
from mlflow.store.tracking.secrets import SecretsStoreMixin
from mlflow.store.tracking.secrets.rest_mixin import RestSecretsStoreMixin
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.store.tracking.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyStore
from mlflow.utils.proto_json_utils import parse_dict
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
    return store_cls(db_uri, artifact_uri.as_uri())


def test_store_fixture_uses_isolated_database(
    request, db_uri, cached_db, tmp_path, monkeypatch, workspaces_enabled
):
    shared_db = tmp_path / "shared.db"
    shared_db.write_bytes(cached_db.read_bytes())
    shared_uri = f"sqlite:///{shared_db}"
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    shared_store = store_cls(shared_uri, (tmp_path / "shared-artifacts").as_uri())
    with WorkspaceContext("unrelated-workspace"):
        shared_secret = shared_store.create_secret("unrelated-secret", {"api_key": "synthetic"})
        shared_model = shared_store.create_gateway_model_definition(
            name="unrelated-model",
            secret_id=shared_secret.secret_id,
            provider="openai",
            model_name="synthetic-model",
        )
    monkeypatch.setenv(MLFLOW_TRACKING_URI.name, shared_uri)

    def check_shared_resources():
        with WorkspaceContext("unrelated-workspace"):
            assert shared_store.get_secret_info(secret_id=shared_secret.secret_id).secret_name == (
                "unrelated-secret"
            )
            assert (
                shared_store.get_gateway_model_definition(
                    shared_model.model_definition_id
                ).secret_id
                == shared_secret.secret_id
            )

    request.addfinalizer(check_shared_resources)
    isolated_store = request.getfixturevalue("store")
    assert isolated_store.db_uri == db_uri
    isolated_secret = isolated_store.create_secret("isolated-secret", {"api_key": "synthetic"})
    assert [secret.secret_id for secret in isolated_store.list_secret_infos()] == [
        isolated_secret.secret_id
    ]


@pytest.fixture
def instance_secret_calls(store, monkeypatch):
    calls = []

    def track(method_name):
        original = getattr(store, method_name)

        def tracked(*args, **kwargs):
            calls.append(method_name)
            return original(*args, **kwargs)

        return tracked

    for operation in ("create", "update", "delete"):
        method_name = f"{operation}_gateway_secret"
        monkeypatch.setattr(store, method_name, track(method_name))
    return calls


def test_secret_handlers_preserve_instance_overrides(store, instance_secret_calls, monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", "true")
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    with app.test_request_context(
        method="POST",
        json={"secret_name": "instance-hook", "secret_value": {"api_key": "synthetic-original"}},
    ):
        created = handlers._create_gateway_secret()
    assert created.status_code == 200
    secret_id = created.get_json()["secret"]["secret_id"]

    with app.test_request_context(
        method="POST",
        json={"secret_id": secret_id, "secret_value": {"api_key": "synthetic-rotated"}},
    ):
        assert handlers._update_gateway_secret().status_code == 200
    assert store._get_decrypted_secret(secret_id) == {"api_key": "synthetic-rotated"}

    with app.test_request_context(method="DELETE", json={"secret_id": secret_id}):
        assert handlers._delete_gateway_secret().status_code == 200
    assert store.list_secret_infos() == []
    assert instance_secret_calls == [
        "create_gateway_secret",
        "update_gateway_secret",
        "delete_gateway_secret",
    ]


def test_assistant_secrets_preserve_instance_overrides(store, instance_secret_calls, monkeypatch):
    monkeypatch.setattr(gateway_connection, "_get_store", lambda: store)
    monkeypatch.setattr(
        gateway_connection, "ASSISTANT_GATEWAY_ENDPOINT_PREFIX", f"secrets-test-{uuid.uuid4().hex}-"
    )
    name = gateway_connection.ensure_gateway_connection("openai", "synthetic-original")
    endpoint = store.get_gateway_endpoint(name=name)
    try:
        secret = store.get_secret_info(secret_name=name)
        assert gateway_connection.ensure_gateway_connection("openai", "synthetic-rotated") == name
        assert store.get_secret_info(secret_name=name).secret_id == secret.secret_id
        assert store._get_decrypted_secret(secret.secret_id) == {"api_key": "synthetic-rotated"}
        assert instance_secret_calls == ["create_gateway_secret", "update_gateway_secret"]
    finally:
        store.delete_gateway_endpoint(endpoint.endpoint_id)
        store.delete_experiment(endpoint.experiment_id)
        store._hard_delete_experiment(endpoint.experiment_id)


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


@pytest.mark.parametrize("method_name", ["update_secret", "update_gateway_secret"])
@pytest.mark.parametrize("auth_config", [None, {}, {"auth_mode": "api_key"}])
def test_rest_secret_auth_config_updates_persist(store, monkeypatch, method_name, auth_config):
    monkeypatch.setenv("MLFLOW_ENABLE_AI_GATEWAY", "true")
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    initial_config = {"auth_mode": "access_keys", "aws_region_name": "us-east-1"}
    created = store.create_secret(
        "rest-auth-config", {"api_key": "synthetic"}, auth_config=initial_config
    )

    class LocalRestStore(RestSecretsStoreMixin):
        def _call_endpoint(self, api, json_body):
            assert api is UpdateGatewaySecret
            with app.test_request_context(method="POST", json=json.loads(json_body)):
                response = handlers._update_gateway_secret()
            assert response.status_code == 200
            response_proto = api.Response()
            parse_dict(response.get_json(), response_proto)
            return response_proto

    updated = getattr(LocalRestStore(), method_name)(created.secret_id, auth_config=auth_config)

    expected_config = initial_config if auth_config is None else auth_config or None
    assert updated.auth_config == expected_config
    assert store.get_secret_info(secret_id=created.secret_id).auth_config == expected_config
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic"}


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


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("super_name", ["generic", "gateway"])
@pytest.mark.parametrize("override_names", [("gateway",), ("generic",), ("gateway", "generic")])
def test_secret_aliases_preserve_store_overrides(
    tmp_path, db_uri, workspaces_enabled, entry_name, override_names, super_name
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    def override(method_name, operation):
        super_method = f"{operation}_{'gateway_' if super_name == 'gateway' else ''}secret"

        def method(self, *args, **kwargs):
            calls.append(method_name)
            return getattr(super(CustomStore, self), super_method)(*args, **kwargs)

        return method

    methods = {}
    for operation in ("create", "update", "delete"):
        for name in override_names:
            method_name = f"{operation}_{'gateway_' if name == 'gateway' else ''}secret"
            methods[method_name] = override(method_name, operation)
    CustomStore = type("CustomStore", (store_cls,), methods)

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    secret = getattr(store, f"create_{suffix}")("custom-key", {"api_key": "synthetic-original"})
    updated = getattr(store, f"update_{suffix}")(
        secret.secret_id, secret_value={"api_key": "synthetic-rotated"}
    )
    assert updated.secret_id == secret.secret_id
    assert store._get_decrypted_secret(secret.secret_id) == {"api_key": "synthetic-rotated"}
    getattr(store, f"delete_{suffix}")(secret.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=secret.secret_id)
    chosen_name = entry_name if len(override_names) == 2 else override_names[0]
    assert calls == [
        f"{operation}_{'gateway_' if chosen_name == 'gateway' else ''}secret"
        for operation in ("create", "update", "delete")
    ]


@pytest.mark.parametrize("entry_name", ["create_secret", "create_gateway_secret"])
def test_secret_override_failure_does_not_change_later_dispatch(
    tmp_path, db_uri, workspaces_enabled, entry_name
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    class CustomStore(store_cls):
        def create_gateway_secret(self, *args, **kwargs):
            calls.append(args[0])
            if len(calls) == 1:
                raise RuntimeError("synthetic backend failure")
            return super().create_gateway_secret(*args, **kwargs)

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    with pytest.raises(RuntimeError, match="synthetic backend failure"):
        getattr(store, entry_name)("custom-key", {"api_key": "synthetic"})
    created = getattr(store, entry_name)("custom-key", {"api_key": "synthetic"})
    assert calls == ["custom-key", "custom-key"]
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic"}
    store.delete_secret(created.secret_id)


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("override_name", ["generic", "gateway"])
@pytest.mark.parametrize("inherited", [False, True])
def test_secret_aliases_preserve_distinct_parent_implementations(
    operation, entry_name, override_name, inherited
):
    calls = []
    names = {
        "generic": f"{operation}_secret",
        "gateway": f"{operation}_gateway_secret",
    }

    def parent_method(name):
        def method(self, secret_id):
            calls.append(("parent", name))
            return name, secret_id

        return method

    ParentStore = type(
        "ParentStore",
        (SecretsStoreMixin,),
        {name: parent_method(name) for name in names.values()},
    )
    if inherited:
        ParentStore = type("InheritedStore", (ParentStore,), {})

    def override(self, secret_id):
        calls.append(("child", names[override_name]))
        return getattr(super(ChildStore, self), names[override_name])(secret_id)

    ChildStore = type("ChildStore", (ParentStore,), {names[override_name]: override})
    assert getattr(ChildStore(), names[entry_name])("synthetic-id") == (
        names[entry_name],
        "synthetic-id",
    )
    expected = [("child", names[entry_name])] if entry_name == override_name else []
    assert calls == expected + [("parent", names[entry_name])]


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
@pytest.mark.parametrize("access", ["instance", "class"])
def test_generic_secret_method_reaches_legacy_only_store(operation, access):
    expected = object()
    calls = []

    def legacy_method(self, *args, **kwargs):
        calls.append((args, kwargs))
        return expected

    store_cls = type(
        "LegacyOnlyStore", (SecretsStoreMixin,), {f"{operation}_gateway_secret": legacy_method}
    )
    store = store_cls()
    if access == "instance":
        result = getattr(store, f"{operation}_secret")("synthetic-id")
    else:
        result = getattr(store_cls, f"{operation}_secret")(store, "synthetic-id")
    assert result is expected
    assert calls == [(("synthetic-id",), {})]


@pytest.mark.parametrize("entry_name", ["create_secret", "create_gateway_secret"])
def test_secret_aliases_preserve_nested_legacy_super_calls(
    tmp_path, db_uri, workspaces_enabled, entry_name
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    class ParentStore(store_cls):
        def create_gateway_secret(self, *args, **kwargs):
            calls.append("parent")
            return super().create_gateway_secret(*args, **kwargs)

    class ChildStore(ParentStore):
        def create_gateway_secret(self, *args, **kwargs):
            calls.append("child")
            return super().create_gateway_secret(*args, **kwargs)

    store = ChildStore(db_uri, (tmp_path / "artifacts").as_uri())
    created = getattr(store, entry_name)("custom-key", {"api_key": "synthetic"})
    assert calls == ["child", "parent"]
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic"}
    store.delete_secret(created.secret_id)


def test_concurrent_secret_calls_each_use_the_legacy_override(tmp_path, db_uri, workspaces_enabled):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    first_entered = Event()
    release_first = Event()
    second_entered = Event()

    class CustomStore(store_cls):
        def create_gateway_secret(self, secret_name, *args, **kwargs):
            if secret_name == "first-key":
                first_entered.set()
                assert release_first.wait(10)
            else:
                second_entered.set()
            return super().create_gateway_secret(secret_name, *args, **kwargs)

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="secret-store-override") as executor:
        first = executor.submit(
            copy_context().run, store.create_secret, "first-key", {"api_key": "synthetic-first"}
        )
        try:
            assert first_entered.wait(10)
            second = executor.submit(
                copy_context().run,
                store.create_secret,
                "second-key",
                {"api_key": "synthetic-second"},
            ).result(timeout=10)
            assert second_entered.is_set()
        finally:
            release_first.set()
        first = first.result(timeout=10)
    assert store._get_decrypted_secret(first.secret_id) == {"api_key": "synthetic-first"}
    assert store._get_decrypted_secret(second.secret_id) == {"api_key": "synthetic-second"}
    store.delete_secret(first.secret_id)
    store.delete_secret(second.secret_id)


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("cross_super", [False, True])
@pytest.mark.parametrize(
    "composition",
    [
        "legacy-first",
        "generic-first",
        "legacy-chain",
        "foreign-legacy",
        "foreign-generic",
        "diamond-legacy",
        "diamond-generic",
    ],
)
def test_secret_aliases_preserve_mixin_resolution(
    tmp_path, db_uri, workspaces_enabled, entry_name, cross_super, composition
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    def layer(label, bases, legacy):
        def override(operation):
            use_legacy_super = legacy != cross_super
            target = f"{operation}_{'gateway_' if use_legacy_super else ''}secret"

            def method(self, *args, **kwargs):
                calls.append((label, operation))
                return getattr(super(Layer, self), target)(*args, **kwargs)

            return method

        methods = {
            f"{operation}_{'gateway_' if legacy else ''}secret": override(operation)
            for operation in ("create", "update", "delete")
        }
        Layer = type(label, bases, methods)
        return Layer

    if composition.startswith("diamond"):
        legacy = composition == "diamond-legacy"
        Foreign = layer("foreign", (object,), legacy)
        A = type("A", (Foreign, store_cls), {})
        B = layer("B", (Foreign, store_cls), legacy)
        CustomStore = type("CustomStore", (A, B), {})
        # A cross-name super target is absent from the plain foreign mixin.
        expected_labels = ["B"] if cross_super else ["B", "foreign"]
        for operation in ("create", "update", "delete"):
            counterpart = f"{operation}_{'' if legacy else 'gateway_'}secret"
            assert counterpart not in vars(Foreign)
    elif composition.startswith("foreign"):
        Foreign = layer("foreign", (object,), composition == "foreign-legacy")
        CustomStore = type("CustomStore", (Foreign, store_cls), {})
        expected_labels = ["foreign"]
    else:
        Legacy = layer("legacy", (store_cls,), True)
        if composition == "legacy-chain":
            CustomStore = layer("child", (Legacy,), True)
            expected_labels = ["child", "legacy"]
        else:
            Generic = layer("generic", (store_cls,), False)
            if composition == "legacy-first":
                CustomStore = type("CustomStore", (Legacy, Generic), {})
                expected_labels = ["legacy", "generic"]
            else:
                CustomStore = type("CustomStore", (Generic, Legacy), {})
                expected_labels = ["generic", "legacy"]

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    created = getattr(store, f"create_{suffix}")("mixin-key", {"api_key": "synthetic"})
    getattr(store, f"update_{suffix}")(created.secret_id, {"api_key": "synthetic-rotated"})
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic-rotated"}
    getattr(store, f"delete_{suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    assert calls == [
        (label, operation)
        for operation in ("create", "update", "delete")
        for label in expected_labels
    ]


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("derived_override", [False, True])
@pytest.mark.parametrize("sibling_names", [("generic",), ("generic", "gateway")])
def test_secret_aliases_follow_runtime_diamond_continuation(
    tmp_path, db_uri, workspaces_enabled, entry_name, derived_override, sibling_names
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    def layer(label, bases, names):
        def override(operation, name):
            target = f"{operation}_{'gateway_' if name == 'gateway' else ''}secret"

            def method(self, *args, **kwargs):
                calls.append((label, operation, name))
                return getattr(super(Layer, self), target)(*args, **kwargs)

            return method

        Layer = type(
            label,
            bases,
            {
                f"{operation}_{'gateway_' if name == 'gateway' else ''}secret": override(
                    operation, name
                )
                for operation in ("create", "update", "delete")
                for name in names
            },
        )
        return Layer

    Parent = layer("parent", (store_cls,), ("gateway",))
    A = type("A", (Parent,), {})
    B = layer("sibling", (Parent,), sibling_names)
    CustomStore = layer("derived", (A, B), ("generic",) if derived_override else ())
    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    created = getattr(store, f"create_{suffix}")("diamond-key", {"api_key": "synthetic"})
    getattr(store, f"update_{suffix}")(created.secret_id, {"api_key": "rotated"})
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "rotated"}
    getattr(store, f"delete_{suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    sibling_name = entry_name if len(sibling_names) == 2 and not derived_override else "generic"
    assert calls == [
        call
        for operation in ("create", "update", "delete")
        for call in (
            ([("derived", operation, "generic")] if derived_override else [])
            + [("sibling", operation, sibling_name), ("parent", operation, "gateway")]
        )
    ]


@pytest.mark.parametrize("operation", ["create", "update", "delete"])
def test_secret_aliases_support_class_level_mocks(operation):
    legacy_name = f"{operation}_gateway_secret"
    generic_name = f"{operation}_secret"
    args = ("mock-key", {}) if operation == "create" else ("mock-id",)
    with patch.object(SqlAlchemyStore, legacy_name, autospec=True) as method:
        getattr(SqlAlchemyStore, legacy_name)(object(), *args)
        method.assert_called_once_with(ANY, *args)
    store = create_autospec(SqlAlchemyStore, instance=True)
    getattr(store, legacy_name)(*args)
    getattr(store, legacy_name).assert_called_once_with(*args)

    class Store(SecretsStoreMixin):
        pass

    with patch.object(Store, legacy_name, return_value="patched") as method:
        assert getattr(Store(), generic_name)(*args) == "patched"
        method.assert_called_once_with(*args)


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("override_name", ["generic", "gateway"])
def test_secret_aliases_preserve_decorated_overrides(
    tmp_path, db_uri, workspaces_enabled, entry_name, override_name
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    def override(operation):
        method_name = f"{operation}_{'gateway_' if override_name == 'gateway' else ''}secret"

        @wraps(getattr(store_cls, method_name))
        def method(self, *args, **kwargs):
            calls.append(operation)
            return getattr(super(CustomStore, self), method_name)(*args, **kwargs)

        return method

    CustomStore = type(
        "CustomStore",
        (store_cls,),
        {
            f"{operation}_{'gateway_' if override_name == 'gateway' else ''}secret": override(
                operation
            )
            for operation in ("create", "update", "delete")
        },
    )
    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    created = getattr(store, f"create_{suffix}")("decorated-key", {"api_key": "synthetic"})
    getattr(store, f"update_{suffix}")(created.secret_id, {"api_key": "rotated"})
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "rotated"}
    getattr(store, f"delete_{suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    assert calls == ["create", "update", "delete"]


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("wrapped_names", [("generic",), ("gateway",), ("generic", "gateway")])
@pytest.mark.parametrize("wrapper_style", ["wraps", "plain", "autospec"])
def test_secret_aliases_preserve_captured_original_wrappers(
    tmp_path, db_uri, workspaces_enabled, entry_name, wrapped_names, wrapper_style
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    class CustomStore(store_cls):
        pass

    def wrap(operation, name):
        method_name = f"{operation}_{'gateway_' if name == 'gateway' else ''}secret"
        original = getattr(CustomStore, method_name)

        def method(self, *args, **kwargs):
            calls.append((operation, name))
            return original(self, *args, **kwargs)

        if wrapper_style == "wraps":
            method = wraps(original)(method)
        elif wrapper_style == "autospec":
            method = create_autospec(original, side_effect=method)
        setattr(CustomStore, method_name, method)

    for operation in ("create", "update", "delete"):
        for name in wrapped_names:
            wrap(operation, name)

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    created = getattr(store, f"create_{suffix}")("wrapped-key", {"api_key": "synthetic"})
    getattr(store, f"update_{suffix}")(created.secret_id, {"api_key": "rotated"})
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "rotated"}
    getattr(store, f"delete_{suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    chosen_name = entry_name if len(wrapped_names) == 2 else wrapped_names[0]
    assert calls == [(operation, chosen_name) for operation in ("create", "update", "delete")]


@pytest.mark.parametrize("entry_name", ["generic", "gateway"])
@pytest.mark.parametrize("genuine_name", ["generic", "gateway"])
@pytest.mark.parametrize("decorated", [False, True])
@pytest.mark.parametrize("wrapper_style", ["wraps", "plain", "autospec"])
def test_captured_secret_alias_preserves_genuine_counterpart(
    tmp_path, db_uri, workspaces_enabled, entry_name, genuine_name, decorated, wrapper_style
):
    store_cls = WorkspaceAwareSqlAlchemyStore if workspaces_enabled else SqlAlchemyStore
    calls = []

    def override(operation):
        method_name = f"{operation}_{'gateway_' if genuine_name == 'gateway' else ''}secret"

        def method(self, *args, **kwargs):
            calls.append((operation, "genuine"))
            return getattr(super(CustomStore, self), method_name)(*args, **kwargs)

        return wraps(getattr(store_cls, method_name))(method) if decorated else method

    CustomStore = type(
        "CustomStore",
        (store_cls,),
        {
            f"{operation}_{'gateway_' if genuine_name == 'gateway' else ''}secret": override(
                operation
            )
            for operation in ("create", "update", "delete")
        },
    )

    def wrap_alias(operation):
        method_name = f"{operation}_{'' if genuine_name == 'gateway' else 'gateway_'}secret"
        original = getattr(CustomStore, method_name)

        def wrapper(self, *args, **kwargs):
            calls.append((operation, "wrapper"))
            return original(self, *args, **kwargs)

        if wrapper_style == "wraps":
            wrapper = wraps(original)(wrapper)
        elif wrapper_style == "autospec":
            wrapper = create_autospec(original, side_effect=wrapper)
        setattr(CustomStore, method_name, wrapper)

    for operation in ("create", "update", "delete"):
        wrap_alias(operation)

    store = CustomStore(db_uri, (tmp_path / "artifacts").as_uri())
    suffix = "gateway_secret" if entry_name == "gateway" else "secret"
    created = getattr(store, f"create_{suffix}")("counterpart-key", {"api_key": "synthetic"})
    getattr(store, f"update_{suffix}")(created.secret_id, {"api_key": "rotated"})
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "rotated"}
    getattr(store, f"delete_{suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    expected_labels = ["genuine"] if entry_name == genuine_name else ["wrapper", "genuine"]
    assert calls == [
        (operation, label)
        for operation in ("create", "update", "delete")
        for label in expected_labels
    ]


@pytest.mark.parametrize("hook_suffix", ["secret", "gateway_secret"])
@pytest.mark.parametrize("captured_suffix", ["secret", "gateway_secret"])
@pytest.mark.parametrize("entry_suffix", ["secret", "gateway_secret"])
def test_secret_instance_hooks_preserve_crud(
    store, monkeypatch, hook_suffix, captured_suffix, entry_suffix
):
    calls = []

    def install_hook(operation):
        original = getattr(store, f"{operation}_{captured_suffix}")

        @wraps(original)
        def tracked(*args, **kwargs):
            calls.append((operation, args, kwargs))
            return original(*args, **kwargs)

        monkeypatch.setattr(store, f"{operation}_{hook_suffix}", tracked)

    for operation in ("create", "update", "delete"):
        install_hook(operation)

    name = f"instance-hook-{uuid.uuid4().hex}"
    created = getattr(store, f"create_{entry_suffix}")(name, {"api_key": "synthetic-original"})
    assert store.get_secret_info(secret_id=created.secret_id).secret_id == created.secret_id
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic-original"}
    updated = getattr(store, f"update_{entry_suffix}")(
        created.secret_id, secret_value={"api_key": "synthetic-rotated"}
    )
    assert updated.secret_id == created.secret_id
    assert store._get_decrypted_secret(created.secret_id) == {"api_key": "synthetic-rotated"}
    getattr(store, f"delete_{entry_suffix}")(created.secret_id)
    with pytest.raises(MlflowException, match="not found"):
        store.get_secret_info(secret_id=created.secret_id)
    assert calls == [
        ("create", (name, {"api_key": "synthetic-original"}), {}),
        ("update", (created.secret_id,), {"secret_value": {"api_key": "synthetic-rotated"}}),
        ("delete", (created.secret_id,), {}),
    ]


def test_secret_instance_hooks_keep_explicit_entry_names():
    class Store(SecretsStoreMixin):
        pass

    store = Store()
    store.delete_secret = lambda secret_id: ("generic", secret_id)
    store.delete_gateway_secret = lambda secret_id: ("legacy", secret_id)
    assert store.delete_secret("synthetic-id") == ("generic", "synthetic-id")
    assert store.delete_gateway_secret("synthetic-id") == ("legacy", "synthetic-id")


@pytest.mark.parametrize("entry_name", ["delete_secret", "delete_gateway_secret"])
@pytest.mark.parametrize("data_descriptor", [False, True])
@pytest.mark.parametrize("inherited", [False, True])
def test_secret_instance_hooks_preserve_descriptor_precedence(
    entry_name, data_descriptor, inherited
):
    class NonDataDescriptor:
        def __get__(self, instance, owner):
            return lambda secret_id: ("descriptor", secret_id)

    class DataDescriptor(NonDataDescriptor):
        def __set__(self, instance, value):
            raise AssertionError("This descriptor cannot be replaced")

    descriptor = DataDescriptor() if data_descriptor else NonDataDescriptor()
    Store = type("Store", (SecretsStoreMixin,), {entry_name: descriptor})
    if inherited:
        Store = type("DerivedStore", (Store,), {})
    store = Store()
    counterpart = "delete_gateway_secret" if entry_name == "delete_secret" else "delete_secret"
    store.__dict__[counterpart] = lambda secret_id: ("counterpart", secret_id)
    expected = "descriptor" if data_descriptor else "counterpart"
    assert getattr(store, entry_name)("synthetic-id") == (expected, "synthetic-id")
    store.__dict__[entry_name] = lambda secret_id: ("own", secret_id)
    expected = "descriptor" if data_descriptor else "own"
    assert getattr(store, entry_name)("synthetic-id") == (expected, "synthetic-id")
    if data_descriptor:
        with pytest.raises(AssertionError, match="cannot be replaced"):
            setattr(store, entry_name, lambda secret_id: ("replacement", secret_id))


@pytest.mark.parametrize("entry_name", ["delete_secret", "delete_gateway_secret"])
def test_secret_instance_hooks_ignore_shadowed_counterpart_attributes(entry_name):
    counterpart = "delete_gateway_secret" if entry_name == "delete_secret" else "delete_secret"
    Store = type(
        "Store",
        (SecretsStoreMixin,),
        {
            entry_name: lambda self, secret_id: ("native", secret_id),
            counterpart: property(lambda self: lambda secret_id: ("descriptor", secret_id)),
        },
    )
    store = Store()
    store.__dict__[counterpart] = lambda secret_id: ("hidden", secret_id)
    assert getattr(store, entry_name)("synthetic-id") == ("native", "synthetic-id")
    assert getattr(store, counterpart)("synthetic-id") == ("descriptor", "synthetic-id")


@pytest.mark.parametrize("hook_name", ["delete_secret", "delete_gateway_secret"])
def test_secret_instance_hooks_preserve_cross_name_super_continuation(hook_name):
    calls = []

    class BaseStore(SecretsStoreMixin):
        def delete_secret(self, secret_id):
            calls.append("base")
            return secret_id

    class CustomStore(BaseStore):
        def delete_gateway_secret(self, secret_id):
            calls.append("class")
            return super().delete_secret(secret_id)

    store = CustomStore()
    entry_name = "delete_gateway_secret" if hook_name == "delete_secret" else "delete_secret"
    original = getattr(store, entry_name)

    def tracked(secret_id):
        calls.append("instance")
        return original(secret_id)

    setattr(store, hook_name, tracked)
    assert getattr(store, entry_name)("synthetic-id") == "synthetic-id"
    assert calls == ["instance", "class", "base"]


def test_secret_instance_hooks_support_hidden_instance_dict():
    class Store(SecretsStoreMixin):
        @property
        def __dict__(self):
            raise AttributeError("hidden")

        def delete_secret(self, secret_id):
            return secret_id

    assert Store().delete_secret("synthetic-id") == "synthetic-id"


def test_secret_instance_hooks_keep_cooperative_attribute_lookup():
    class AttributeMixin:
        def __getattribute__(self, name):
            if name == "ordinary_attribute":
                return "cooperative"
            return super().__getattribute__(name)

    class Store(SecretsStoreMixin, AttributeMixin):
        pass

    assert Store().ordinary_attribute == "cooperative"


@pytest.mark.parametrize("value", [None, 42])
def test_secret_instance_hooks_preserve_noncallable_values(value):
    class Store(SecretsStoreMixin):
        def delete_secret(self, secret_id):
            return secret_id

    store = Store()
    store.delete_gateway_secret = value
    assert store.delete_secret is value
    store.delete_secret = value
    store.delete_gateway_secret = object()
    assert store.delete_secret is value


def test_secret_instance_hooks_keep_explicit_none_class_shadows():
    class BaseStore(SecretsStoreMixin):
        @property
        def delete_secret(self):
            return lambda secret_id: ("descriptor", secret_id)

    class Store(BaseStore):
        delete_secret = None

    store = Store()
    store.delete_gateway_secret = lambda secret_id: ("hook", secret_id)
    assert store.delete_secret("synthetic-id") == ("hook", "synthetic-id")
