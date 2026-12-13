import sys
import types
from types import SimpleNamespace
from unittest import mock

import pytest

import mlflow.server.auth
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_ALREADY_EXISTS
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

    auth_store.grant_user_resource_permission.assert_not_called()


def test_noop_without_username(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)

    gp.ensure_assistant_gateway_use_permission(None)

    auth_store.grant_user_resource_permission.assert_not_called()


def test_noop_with_workspaces_enabled(monkeypatch, auth_store):
    # The grant would land in whatever workspace the request names, which may not be one the
    # caller belongs to, so it is skipped when workspaces are on.
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permission.assert_not_called()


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

    auth_store.grant_user_resource_permission.assert_called_once_with(
        "alice", "gateway_endpoint", "e1", "USE"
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

    granted = {c.args[2] for c in auth_store.grant_user_resource_permission.call_args_list}
    assert granted == {"e1", "e2"}


def test_no_gateway_support_is_a_quiet_noop(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    tracking_store = mock.MagicMock()
    tracking_store.list_gateway_endpoints.side_effect = NotImplementedError("FileStore")
    monkeypatch.setattr(
        "mlflow.tracking._tracking_service.utils._get_store", lambda: tracking_store
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permission.assert_not_called()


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

    auth_store.grant_user_resource_permission.assert_not_called()


def test_permission_read_failure_does_not_break_the_turn(monkeypatch, auth_store):
    # A failure reading existing permissions (e.g. a workspace/store error) must fail open, not
    # raise into the SSE stream.
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.side_effect = RuntimeError("db down")
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")  # must not raise

    auth_store.list_gateway_endpoint_permissions.assert_called_once_with("alice")
    auth_store.grant_user_resource_permission.assert_not_called()


@pytest.mark.parametrize("permission", ["USE", "READ", "DENY"])
def test_skips_endpoints_with_a_stored_grant(monkeypatch, auth_store, permission):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.list_gateway_endpoint_permissions.return_value = [
        SimpleNamespace(endpoint_id="e1", permission=permission)
    ]
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.list_gateway_endpoint_permissions.assert_called_once_with("alice")
    auth_store.grant_user_resource_permission.assert_not_called()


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
    auth_store.grant_user_resource_permission.assert_not_called()


def test_grant_stored_concurrently_is_kept(monkeypatch, auth_store):
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.grant_user_resource_permission.side_effect = [
        MlflowException("already exists", RESOURCE_ALREADY_EXISTS),
        None,
    ]
    _patch_endpoints(
        monkeypatch,
        [
            _endpoint("mlflow-assistant-openai", "e1"),
            _endpoint("mlflow-assistant-anthropic", "e2"),
        ],
    )

    gp.ensure_assistant_gateway_use_permission("alice")

    granted = [c.args[2] for c in auth_store.grant_user_resource_permission.call_args_list]
    assert granted == ["e1", "e2"]


def test_grant_failure_does_not_raise(monkeypatch, auth_store):
    # A failed grant must not break the turn; the gateway's USE check remains authoritative.
    monkeypatch.setattr(gp, "auth_plugin_active", lambda: True)
    auth_store.grant_user_resource_permission.side_effect = RuntimeError("db down")
    _patch_endpoints(monkeypatch, [_endpoint("mlflow-assistant-openai", "e1")])

    gp.ensure_assistant_gateway_use_permission("alice")

    auth_store.grant_user_resource_permission.assert_called_once()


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
