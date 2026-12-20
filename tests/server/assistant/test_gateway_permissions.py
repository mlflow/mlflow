import shutil
import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

import mlflow.server.auth
from mlflow.server.assistant import gateway_permissions as gp
from mlflow.server.auth.permissions import DENY, READ, USE
from mlflow.server.auth.sqlalchemy_store import SqlAlchemyStore


def _endpoint(name: str, endpoint_id: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, endpoint_id=endpoint_id)


@pytest.fixture
def auth_store(monkeypatch):
    store = mock.MagicMock()
    store.list_gateway_endpoint_permissions.return_value = []

    auth_module = types.ModuleType("mlflow.server.auth")
    auth_module.store = store
    perms_module = types.ModuleType("mlflow.server.auth.permissions")
    perms_module.USE = SimpleNamespace(name="USE")
    monkeypatch.setitem(sys.modules, "mlflow.server.auth", auth_module)
    monkeypatch.setitem(sys.modules, "mlflow.server.auth.permissions", perms_module)
    return store


def _patch_endpoints(monkeypatch, endpoints):
    tracking_store = mock.MagicMock()
    tracking_store.list_gateway_endpoints.return_value = endpoints
    monkeypatch.setattr(
        "mlflow.tracking._tracking_service.utils._get_store", lambda: tracking_store
    )


def test_noop_without_auth_plugin(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: False)
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_noop_without_username(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)

    gp.ensure_assistant_gateway_use_permission(None)

    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_noop_with_workspaces_enabled(monkeypatch, auth_store):
    # The grant would land in whatever workspace the request names, which may not be one the
    # caller belongs to, so it is skipped when workspaces are on.
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_grants_use_on_managed_endpoints_only(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(
        monkeypatch,
        [
            _endpoint("mlflow-assistant-openai", "e1"),
            # An operator's own endpoint is never auto-granted (that would escalate privilege) --
            # neither an unrelated name nor one that merely shares the prefix but is not an exact
            # managed name.
            _endpoint("team-shared-openai", "e2"),
            _endpoint("mlflow-assistant-custom", "e3"),
        ],
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_called_once_with(
        "alice", "gateway_endpoint", ["e1"], "USE"
    )


def test_grants_across_multiple_managed_endpoints(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(
        monkeypatch,
        [
            _endpoint("mlflow-assistant-openai", "e1"),
            _endpoint("mlflow-assistant-anthropic", "e2"),
        ],
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_called_once_with(
        "alice", "gateway_endpoint", ["e1", "e2"], "USE"
    )


def test_no_gateway_support_is_a_quiet_noop(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    tracking_store = mock.MagicMock()
    tracking_store.list_gateway_endpoints.side_effect = NotImplementedError("FileStore")
    monkeypatch.setattr(
        "mlflow.tracking._tracking_service.utils._get_store", lambda: tracking_store
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_endpoint_listing_failure_does_not_break_the_turn(monkeypatch, auth_store):
    # An unexpected error listing endpoints (not the expected no-gateway-support case) must fail
    # open rather than raise into the SSE stream.
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    tracking_store = mock.MagicMock()
    tracking_store.list_gateway_endpoints.side_effect = RuntimeError("store unavailable")
    monkeypatch.setattr(
        "mlflow.tracking._tracking_service.utils._get_store", lambda: tracking_store
    )

    gp.ensure_assistant_gateway_use_permission("alice")  # must not raise

    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_permission_read_failure_does_not_break_the_turn(monkeypatch, auth_store):
    # A failure reading existing permissions (e.g. a workspace/store error) must fail open, not
    # raise into the SSE stream.
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.side_effect = RuntimeError("db down")
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")  # must not raise

    auth_store.list_gateway_endpoint_permissions.assert_called_once_with("alice")
    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


@pytest.mark.parametrize("permission", ["USE", "READ", "DENY"])
def test_skips_endpoints_with_a_stored_grant(monkeypatch, auth_store, permission):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.return_value = [
        SimpleNamespace(endpoint_id="e1", permission=permission)
    ]
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.list_gateway_endpoint_permissions.assert_called_once_with("alice")
    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_skips_all_endpoints_with_a_stored_wildcard_grant(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.return_value = [
        SimpleNamespace(endpoint_id="*", permission="READ")
    ]
    _patch_endpoints(
        monkeypatch,
        [
            _endpoint("mlflow-assistant-openai", "e1"),
            _endpoint("mlflow-assistant-anthropic", "e2"),
        ],
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.list_gateway_endpoint_permissions.assert_called_once_with("alice")
    auth_store.grant_user_resource_permissions_if_ungranted.assert_not_called()


def test_partially_granted_endpoints_are_rechecked_on_the_primary(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.return_value = [
        SimpleNamespace(endpoint_id="e1", permission="DENY")
    ]
    _patch_endpoints(
        monkeypatch,
        [
            _endpoint("mlflow-assistant-openai", "e1"),
            _endpoint("mlflow-assistant-anthropic", "e2"),
        ],
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_called_once_with(
        "alice", "gateway_endpoint", ["e1", "e2"], "USE"
    )


def test_grant_failure_does_not_raise(monkeypatch, auth_store):
    # A failed grant must not break the turn; the gateway's USE check remains authoritative.
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.grant_user_resource_permissions_if_ungranted.side_effect = RuntimeError("db down")
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permissions_if_ungranted.assert_called_once()


@pytest.fixture
def sqlite_auth_store(monkeypatch, tmp_path):
    store = SqlAlchemyStore()
    store.init_db(f"sqlite:///{tmp_path / 'auth.db'}")
    store.create_user("alice", "password1234567")
    monkeypatch.setattr(mlflow.server.auth, "store", store)
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])
    return store


@pytest.mark.parametrize("permission", [DENY, READ])
def test_stored_grant_is_not_overwritten(sqlite_auth_store, permission):
    sqlite_auth_store.create_gateway_endpoint_permission("e1", "alice", permission.name)

    gp.ensure_assistant_gateway_use_permission("alice")

    stored = sqlite_auth_store.get_gateway_endpoint_permission("e1", "alice")
    assert stored.permission == permission.name


def test_missing_grant_is_created_in_auth_store(sqlite_auth_store):
    gp.ensure_assistant_gateway_use_permission("alice")

    stored = sqlite_auth_store.get_gateway_endpoint_permission("e1", "alice")
    assert stored.permission == USE.name


def test_wildcard_read_grant_is_not_overridden(sqlite_auth_store):
    sqlite_auth_store.grant_user_resource_permission("alice", "gateway_endpoint", "*", READ.name)

    gp.ensure_assistant_gateway_use_permission("alice")

    stored = sqlite_auth_store.list_gateway_endpoint_permissions("alice")
    assert [(p.endpoint_id, p.permission) for p in stored] == [("*", READ.name)]


def test_wildcard_read_on_primary_is_not_overridden_through_a_stale_replica(monkeypatch, tmp_path):
    primary_uri = f"sqlite:///{tmp_path / 'primary.db'}"
    seed = SqlAlchemyStore()
    seed.init_db(primary_uri)
    seed.create_user("alice", "password1234567")
    seed.engine.dispose()
    shutil.copy(tmp_path / "primary.db", tmp_path / "replica.db")
    store = SqlAlchemyStore()
    store.init_db(primary_uri, read_db_uri=f"sqlite:///{tmp_path / 'replica.db'}")
    monkeypatch.setattr(mlflow.server.auth, "store", store)
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])
    # The wildcard lands on the primary only, so the replica listing misses it.
    store.grant_user_resource_permission("alice", "gateway_endpoint", "*", READ.name)
    assert store.list_gateway_endpoint_permissions("alice") == []
    completed_grants = []
    grant = store.grant_user_resource_permissions_if_ungranted

    def grant_and_record(*args, **kwargs):
        result = grant(*args, **kwargs)
        completed_grants.append(result)
        return result

    monkeypatch.setattr(store, "grant_user_resource_permissions_if_ungranted", grant_and_record)

    gp.ensure_assistant_gateway_use_permission("alice")

    # The helper swallows store errors, so check the primary-side check ran and granted nothing.
    assert completed_grants == [[]]

    primary = SqlAlchemyStore()
    primary.init_db(primary_uri)
    stored = primary.list_gateway_endpoint_permissions("alice")
    assert [(p.endpoint_id, p.permission) for p in stored] == [("*", READ.name)]
