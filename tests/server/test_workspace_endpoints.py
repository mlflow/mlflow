from __future__ import annotations

import json
from unittest import mock

import pytest
from flask import Flask

from mlflow.entities import ViewType
from mlflow.entities.workspace import Workspace, WorkspaceDeletionMode
from mlflow.exceptions import MlflowException
from mlflow.server import handlers
from mlflow.server.handlers import get_endpoints
from mlflow.store.artifact.local_artifact_repo import LocalArtifactRepository
from mlflow.store.entities.paged_list import PagedList
from mlflow.store.tracing.registry import TraceStoreRegistry
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils import workspace_context

from tests.store.tracking.sqlalchemy_store.test_trace_store_associations import MemoryTraceStore


@pytest.fixture(autouse=True)
def enable_workspaces(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "true")


@pytest.fixture
def app(monkeypatch):
    flask_app = Flask(__name__)
    for rule, view_func, methods in get_endpoints():
        flask_app.add_url_rule(rule, view_func=view_func, methods=methods)
    return flask_app


@pytest.fixture
def mock_workspace_store(monkeypatch):
    store = mock.Mock()
    monkeypatch.setattr(
        "mlflow.server.handlers._get_workspace_store",
        lambda *_, **__: store,
    )
    return store


@pytest.fixture
def mock_tracking_store(monkeypatch):
    store = mock.Mock()
    store.artifact_root_uri = "/default/artifact/root"
    monkeypatch.setattr(
        "mlflow.server.handlers._get_tracking_store",
        lambda *_, **__: store,
    )
    return store


def _workspace_to_json(payload):
    return json.loads(payload)


def test_list_workspaces_endpoint(app, mock_workspace_store):
    mock_workspace_store.list_workspaces.return_value = [
        Workspace(name="default", description="Default"),
        Workspace(name="team-a", description=None),
    ]
    with app.test_client() as client:
        response = client.get("/api/3.0/mlflow/workspaces")

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload["workspaces"][0] == {"name": "default", "description": "Default"}
    assert payload["workspaces"][1] == {"name": "team-a"}
    mock_workspace_store.list_workspaces.assert_called_once_with()


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/api/3.0/mlflow/workspaces"),
        ("post", "/api/3.0/mlflow/workspaces"),
        ("get", "/api/3.0/mlflow/workspaces/team-a"),
        ("patch", "/api/3.0/mlflow/workspaces/team-a"),
        ("delete", "/api/3.0/mlflow/workspaces/team-a"),
    ],
)
def test_workspace_endpoints_reject_requests_when_workspaces_disabled(
    app, mock_workspace_store, monkeypatch, method, path
):
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", "false")
    with app.test_client() as client:
        response = getattr(client, method)(path)

    assert response.status_code == 400
    assert response.get_json()["error_code"] == "FEATURE_DISABLED"
    assert "without workspaces support" in response.get_json()["message"]
    assert mock_workspace_store.mock_calls == []


def test_create_workspace_endpoint(app, mock_workspace_store, mock_tracking_store):
    created = Workspace(
        name="team-b",
        description="Team B",
        trace_archival_location="s3://archive/team-b",
        trace_archival_retention="30d",
    )
    mock_workspace_store.create_workspace.return_value = created
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={
                "name": "team-b",
                "description": "Team B",
                "trace_archival_config": {
                    "location": "s3://archive/team-b",
                    "retention": "30d",
                },
            },
        )

    assert response.status_code == 201
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {
        "workspace": {
            "name": "team-b",
            "description": "Team B",
            "trace_archival_config": {
                "location": "s3://archive/team-b",
                "retention": "30d",
            },
        }
    }
    mock_workspace_store.create_workspace.assert_called_once()
    args, _ = mock_workspace_store.create_workspace.call_args
    assert args[0].trace_archival_location == "s3://archive/team-b"
    assert args[0].trace_archival_retention == "30d"
    mock_tracking_store.get_experiment_by_name.assert_not_called()
    mock_tracking_store.create_experiment.assert_not_called()


def test_get_workspace_endpoint(app, mock_workspace_store):
    mock_workspace_store.get_workspace.return_value = Workspace(name="team-c", description="Team C")
    with app.test_client() as client:
        response = client.get("/api/3.0/mlflow/workspaces/team-c")

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {"workspace": {"name": "team-c", "description": "Team C"}}
    mock_workspace_store.get_workspace.assert_called_once_with("team-c")


def test_update_workspace_endpoint(app, mock_workspace_store):
    updated = Workspace(
        name="team-d",
        description="Updated",
        trace_archival_location="s3://archive/team-d",
        trace_archival_retention="14d",
    )
    mock_workspace_store.update_workspace.return_value = updated
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-d",
            json={
                "description": "Updated",
                "trace_archival_config": {
                    "location": "s3://archive/team-d",
                    "retention": "14d",
                },
            },
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {
        "workspace": {
            "name": "team-d",
            "description": "Updated",
            "trace_archival_config": {
                "location": "s3://archive/team-d",
                "retention": "14d",
            },
        }
    }
    mock_workspace_store.update_workspace.assert_called_once()
    args, _ = mock_workspace_store.update_workspace.call_args
    assert args[0].trace_archival_location == "s3://archive/team-d"
    assert args[0].trace_archival_retention == "14d"


def test_update_default_workspace_allows_reserved_name(app, mock_workspace_store):
    updated = Workspace(name="default", default_artifact_root="s3://bucket/root")
    mock_workspace_store.update_workspace.return_value = updated

    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/default",
            json={"default_artifact_root": "s3://bucket/root"},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {
        "workspace": {"name": "default", "default_artifact_root": "s3://bucket/root"}
    }
    args, _ = mock_workspace_store.update_workspace.call_args
    assert args[0].name == "default"
    assert args[0].default_artifact_root == "s3://bucket/root"


def test_update_workspace_can_clear_default_artifact_root(
    app, mock_workspace_store, mock_tracking_store
):
    cleared = Workspace(name="team-clear", description=None, default_artifact_root=None)
    mock_workspace_store.update_workspace.return_value = cleared
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-clear",
            json={"default_artifact_root": " "},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {"workspace": {"name": "team-clear"}}
    args, _ = mock_workspace_store.update_workspace.call_args
    assert isinstance(args[0], Workspace)
    assert args[0].name == "team-clear"
    # Handler passes "" to indicate "clear"; the store converts "" to None
    assert args[0].default_artifact_root == ""


def test_update_workspace_can_clear_trace_archival_location(app, mock_workspace_store):
    cleared = Workspace(name="team-clear", description=None, trace_archival_location=None)
    mock_workspace_store.update_workspace.return_value = cleared
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-clear",
            json={"trace_archival_config": {"location": ""}},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {"workspace": {"name": "team-clear"}}
    args, _ = mock_workspace_store.update_workspace.call_args
    assert isinstance(args[0], Workspace)
    assert args[0].name == "team-clear"
    assert args[0].trace_archival_location == ""


def test_update_workspace_can_clear_trace_archival_retention(app, mock_workspace_store):
    cleared = Workspace(name="team-clear", description=None, trace_archival_retention=None)
    mock_workspace_store.update_workspace.return_value = cleared
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-clear",
            json={"trace_archival_config": {"retention": ""}},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {"workspace": {"name": "team-clear"}}
    args, _ = mock_workspace_store.update_workspace.call_args
    assert isinstance(args[0], Workspace)
    assert args[0].name == "team-clear"
    assert args[0].trace_archival_retention == ""


def test_update_workspace_with_only_trace_archival_location(app, mock_workspace_store):
    updated = Workspace(name="team-only-location", trace_archival_location="s3://archive/team-only")
    mock_workspace_store.update_workspace.return_value = updated
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-only-location",
            json={"trace_archival_config": {"location": "s3://archive/team-only"}},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {
        "workspace": {
            "name": "team-only-location",
            "trace_archival_config": {"location": "s3://archive/team-only"},
        }
    }
    args, _ = mock_workspace_store.update_workspace.call_args
    assert args[0].trace_archival_location == "s3://archive/team-only"
    assert args[0].trace_archival_retention is None


def test_update_workspace_with_only_trace_archival_retention(app, mock_workspace_store):
    updated = Workspace(name="team-only-retention", trace_archival_retention="14d")
    mock_workspace_store.update_workspace.return_value = updated
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-only-retention",
            json={"trace_archival_config": {"retention": "14d"}},
        )

    assert response.status_code == 200
    payload = _workspace_to_json(response.get_data(True))
    assert payload == {
        "workspace": {
            "name": "team-only-retention",
            "trace_archival_config": {"retention": "14d"},
        }
    }
    args, _ = mock_workspace_store.update_workspace.call_args
    assert args[0].trace_archival_location is None
    assert args[0].trace_archival_retention == "14d"


def test_create_workspace_rejects_conflicting_field_aliases(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={
                "name": "team-a",
                "default_artifact_root": "/a",
                "defaultArtifactRoot": "/b",
            },
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "both 'default_artifact_root' and 'defaultArtifactRoot'" in payload["message"]
    mock_workspace_store.create_workspace.assert_not_called()


def test_create_workspace_rejects_invalid_trace_archival_retention(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-bad", "trace_archival_config": {"retention": "90days"}},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.retention'. Expected a duration in the form "
        "`<int><unit>`, where unit is one of 'm', 'h', or 'd' (for example '30d' or '12h')."
    )
    mock_workspace_store.create_workspace.assert_not_called()


def test_create_workspace_rejects_invalid_trace_archival_location(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={
                "name": "team-bad",
                "trace_archival_config": {"location": "s3://archive/team#fragment"},
            },
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "trace_archival_config.location" in payload["message"]
    mock_workspace_store.create_workspace.assert_not_called()


def test_create_workspace_rejects_host_addressed_default_artifact_root(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-ftp", "default_artifact_root": "ftp://internal-host:21/pub"},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "'default_artifact_root' cannot use the 'ftp' scheme" in payload["message"]
    mock_workspace_store.create_workspace.assert_not_called()


def test_create_workspace_rejects_proxy_only_trace_archival_location(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={
                "name": "team-proxy",
                "trace_archival_config": {"location": "mlflow-artifacts:/archive/team-proxy"},
            },
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.location'. Trace archival location cannot use "
        "the proxy-only `mlflow-artifacts:` scheme."
    )
    mock_workspace_store.create_workspace.assert_not_called()


def test_create_workspace_rejects_non_uri_trace_archival_location(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={
                "name": "team-local-path",
                "trace_archival_config": {"location": "archive/team-local-path"},
            },
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.location'. Expected a URI string."
    )
    mock_workspace_store.create_workspace.assert_not_called()


def test_update_workspace_rejects_invalid_trace_archival_retention(app, mock_workspace_store):
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-bad",
            json={"trace_archival_config": {"retention": "5w"}},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.retention'. Expected a duration in the form "
        "`<int><unit>`, where unit is one of 'm', 'h', or 'd' (for example '30d' or '12h')."
    )
    mock_workspace_store.update_workspace.assert_not_called()


def test_create_workspace_rejects_trace_archival_retention_longer_than_32_chars(
    app, mock_workspace_store, mock_tracking_store
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-bad", "trace_archival_config": {"retention": f"{'1' * 32}d"}},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.retention'. Maximum length is 32 characters."
    )
    mock_workspace_store.create_workspace.assert_not_called()


def test_update_workspace_rejects_trace_archival_retention_longer_than_32_chars(
    app, mock_workspace_store
):
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-bad",
            json={"trace_archival_config": {"retention": f"{'1' * 32}d"}},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'trace_archival_config.retention'. Maximum length is 32 characters."
    )
    mock_workspace_store.update_workspace.assert_not_called()


def test_delete_workspace_endpoint(app, mock_workspace_store, mock_tracking_store):
    mock_tracking_store.supports_trace_stores.return_value = False
    with app.test_client() as client:
        response = client.delete("/api/3.0/mlflow/workspaces/team-e")

    assert response.status_code == 204
    mock_workspace_store.delete_workspace.assert_called_once_with(
        "team-e", mode=WorkspaceDeletionMode.RESTRICT
    )
    mock_tracking_store.before_workspace_deleted.assert_not_called()


@pytest.mark.parametrize("trace_uri", [None, "test://host/traces"], ids=["default", "explicit"])
@pytest.mark.parametrize(
    ("mode", "status"),
    [
        (WorkspaceDeletionMode.RESTRICT, 400),
        (WorkspaceDeletionMode.SET_DEFAULT, 400),
        (WorkspaceDeletionMode.CASCADE, 204),
    ],
)
def test_backend_workspace_hooks_run_through_host(
    app, mock_workspace_store, monkeypatch, db_uri, tmp_path, mode, status, trace_uri
):
    registry = TraceStoreRegistry()
    backend = MemoryTraceStore()
    if trace_uri is None:
        monkeypatch.delenv("MLFLOW_TRACE_STORE_URI", raising=False)
        registry.register("sqlite", lambda uri: backend)
    else:
        monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", trace_uri)
        registry.register("test", lambda uri: backend)
    monkeypatch.setattr("mlflow.store.tracing.registry._trace_store_registry", registry)
    monkeypatch.setattr(handlers, "_tracking_store", None)
    store = handlers._get_tracking_store(db_uri, tmp_path.as_uri())
    backend.traces["tr-orphan"] = ("team-e", mock.Mock())
    try:
        with app.test_client() as client:
            response = client.delete(f"/api/3.0/mlflow/workspaces/team-e?mode={mode.value}")
        assert response.status_code == status
        if status == 204:
            mock_workspace_store.delete_workspace.assert_called_once_with("team-e", mode=mode)
            assert backend.traces == {}
        else:
            mock_workspace_store.delete_workspace.assert_not_called()
            assert len(backend.traces) == 1
    finally:
        store._dispose_engine()


def test_plugin_pre_delete_failure_is_not_reported_as_unsupported_provider(
    app, mock_workspace_store, mock_tracking_store
):
    app.testing = True
    mock_tracking_store.before_workspace_deleted.side_effect = NotImplementedError("plugin hook")
    with app.test_client() as client, pytest.raises(NotImplementedError, match="plugin hook"):
        client.delete("/api/3.0/mlflow/workspaces/team-e")
    mock_tracking_store.before_workspace_deleted.assert_called_once_with(
        "team-e", WorkspaceDeletionMode.RESTRICT
    )
    mock_workspace_store.delete_workspace.assert_not_called()


def test_backend_workspace_cleanup_failure_is_logged_after_provider_success(
    app, mock_workspace_store, monkeypatch, db_uri, tmp_path, caplog
):
    monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", "test://host/traces")
    backend = MemoryTraceStore()
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    store.attach_trace_store(backend)
    try:
        with (
            mock.patch(
                "mlflow.server.handlers._get_tracking_store", return_value=store
            ) as get_store,
            mock.patch.object(
                backend, "on_workspace_deleted", side_effect=MlflowException("cleanup failed")
            ) as hook,
        ):
            with app.test_client() as client:
                response = client.delete("/api/3.0/mlflow/workspaces/team-e?mode=CASCADE")
        assert response.status_code == 204
        get_store.assert_called_once()
        hook.assert_called_once_with("team-e")
        mock_workspace_store.delete_workspace.assert_called_once_with(
            "team-e", mode=WorkspaceDeletionMode.CASCADE
        )
        assert "cleanup failed" in caplog.text
    finally:
        store._dispose_engine()


def _write_artifact(root, path):
    file = root / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("content")


def _experiment(experiment_id, artifact_location):
    return mock.Mock(experiment_id=experiment_id, artifact_location=artifact_location)


@pytest.mark.parametrize(
    ("mode", "removed"),
    [
        (WorkspaceDeletionMode.CASCADE, {"skills", "1", "moved-in", "custom-root"}),
        (WorkspaceDeletionMode.SET_DEFAULT, set()),
        (WorkspaceDeletionMode.RESTRICT, set()),
    ],
)
def test_cascade_delete_removes_proxied_workspace_artifacts(
    app, mock_workspace_store, mock_tracking_store, tmp_path, mode, removed
):
    mock_tracking_store.supports_trace_stores.return_value = False
    workspaces_seen = []

    def search_experiments(view_type, max_results, page_token):
        workspaces_seen.append(workspace_context.get_request_workspace())
        assert view_type == ViewType.ALL
        if page_token is None:
            return PagedList(
                [_experiment("1", "mlflow-artifacts:/workspaces/team-e/1")],
                "next",
            )
        return PagedList(
            [
                # Moved in from team-k with `--artifact-policy preserve`.
                _experiment("3", "mlflow-artifacts:/workspaces/team-k/3"),
                _experiment("4", "s3://bucket/4"),
                # Created under the workspace's own `mlflow-artifacts:/custom` root.
                _experiment("6", "mlflow-artifacts:/custom/6"),
                # A location that isn't named after the experiment isn't owned by it.
                _experiment("5", "mlflow-artifacts:/shared"),
            ],
            None,
        )

    mock_tracking_store.search_experiments.side_effect = search_experiments
    paths = {
        "skills": "workspaces/team-e/skills/@acme/tool/0123/SKILL.md",
        "1": "workspaces/team-e/1/run/artifacts/model.pkl",
        "moved-in": "workspaces/team-k/3/run/artifacts/model.pkl",
        "shared": "shared/run/artifacts/model.pkl",
        "custom-root": "workspaces/team-e/custom/6/run/artifacts/model.pkl",
        "unscoped-custom-root": "custom/6/run/artifacts/model.pkl",
        "moved": "workspaces/team-e/2/run/artifacts/model.pkl",
        "other": "workspaces/team-f/skills/@acme/tool/0123/SKILL.md",
        "other-experiment": "workspaces/team-f/1/run/artifacts/model.pkl",
    }
    for path in paths.values():
        _write_artifact(tmp_path, path)

    with (
        mock.patch.object(handlers, "_is_serving_proxied_artifacts", return_value=True),
        mock.patch.object(
            handlers,
            "_get_artifact_repo_mlflow_artifacts",
            return_value=LocalArtifactRepository(tmp_path.as_uri()),
        ),
        app.test_client() as client,
    ):
        response = client.delete(f"/api/3.0/mlflow/workspaces/team-e?mode={mode.value}")

    assert response.status_code == 204
    mock_workspace_store.delete_workspace.assert_called_once_with("team-e", mode=mode)
    assert {key for key, path in paths.items() if not (tmp_path / path).exists()} == removed
    assert workspaces_seen == (["team-e", "team-e"] if removed else [])


def test_cascade_delete_skips_artifacts_when_not_serving_artifacts(
    app, mock_workspace_store, mock_tracking_store
):
    mock_tracking_store.supports_trace_stores.return_value = False
    with (
        mock.patch.object(handlers, "_is_serving_proxied_artifacts", return_value=False),
        mock.patch.object(handlers, "_get_artifact_repo_mlflow_artifacts") as get_repo,
        app.test_client() as client,
    ):
        response = client.delete("/api/3.0/mlflow/workspaces/team-e?mode=CASCADE")

    assert response.status_code == 204
    mock_tracking_store.search_experiments.assert_not_called()
    get_repo.assert_not_called()


def test_cascade_delete_failure_leaves_artifacts(app, mock_workspace_store, mock_tracking_store):
    mock_tracking_store.supports_trace_stores.return_value = False
    mock_tracking_store.search_experiments.return_value = PagedList([], None)
    mock_workspace_store.delete_workspace.side_effect = MlflowException("integrity")
    with (
        mock.patch.object(handlers, "_is_serving_proxied_artifacts", return_value=True),
        mock.patch.object(handlers, "_get_artifact_repo_mlflow_artifacts") as get_repo,
        app.test_client() as client,
    ):
        response = client.delete("/api/3.0/mlflow/workspaces/team-e?mode=CASCADE")

    assert response.status_code != 204
    get_repo.assert_not_called()


def test_cascade_delete_artifact_cleanup_failure_is_logged(
    app, mock_workspace_store, mock_tracking_store, caplog
):
    mock_tracking_store.supports_trace_stores.return_value = False
    mock_tracking_store.search_experiments.return_value = PagedList(
        [_experiment("1", "mlflow-artifacts:/workspaces/team-e/1")], None
    )
    repo = mock.Mock()
    repo.delete_artifacts.side_effect = OSError("storage unavailable")
    with (
        mock.patch.object(handlers, "_is_serving_proxied_artifacts", return_value=True),
        mock.patch.object(handlers, "_get_artifact_repo_mlflow_artifacts", return_value=repo),
        app.test_client() as client,
    ):
        response = client.delete("/api/3.0/mlflow/workspaces/team-e?mode=CASCADE")

    assert response.status_code == 204
    assert repo.delete_artifacts.call_args_list == [
        mock.call("workspaces/team-e/skills"),
        mock.call("workspaces/team-e/1"),
    ]
    assert "storage unavailable" in caplog.text


def test_cascade_delete_artifact_repo_initialization_failure_is_logged(
    app, mock_workspace_store, mock_tracking_store, caplog
):
    mock_tracking_store.supports_trace_stores.return_value = False
    mock_tracking_store.search_experiments.return_value = PagedList([], None)
    with (
        mock.patch.object(handlers, "_is_serving_proxied_artifacts", return_value=True),
        mock.patch.object(
            handlers,
            "_get_artifact_repo_mlflow_artifacts",
            side_effect=ImportError("missing backend dependency"),
        ),
        app.test_client() as client,
    ):
        response = client.delete("/api/3.0/mlflow/workspaces/team-e?mode=CASCADE")

    assert response.status_code == 204
    mock_workspace_store.delete_workspace.assert_called_once_with(
        "team-e", mode=WorkspaceDeletionMode.CASCADE
    )
    assert "missing backend dependency" in caplog.text


def test_delete_default_workspace_rejected_by_validation(app, mock_workspace_store):
    with app.test_client() as client:
        response = client.delete("/api/3.0/mlflow/workspaces/default")

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "cannot be deleted" in payload["message"]
    mock_workspace_store.delete_workspace.assert_not_called()


def test_create_workspace_fails_without_artifact_root(app, mock_workspace_store, monkeypatch):
    tracking_store = mock.Mock()
    tracking_store.artifact_root_uri = None
    monkeypatch.setattr(
        "mlflow.server.handlers._get_tracking_store",
        lambda *_, **__: tracking_store,
    )
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-no-root"},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "artifact root" in payload["message"].lower()


def test_create_workspace_with_artifact_root_succeeds_without_server_default(
    app, mock_workspace_store, monkeypatch
):
    tracking_store = mock.Mock()
    tracking_store.artifact_root_uri = None
    monkeypatch.setattr(
        "mlflow.server.handlers._get_tracking_store",
        lambda *_, **__: tracking_store,
    )
    created = Workspace(name="team-with-root", default_artifact_root="s3://bucket/path")
    mock_workspace_store.create_workspace.return_value = created
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-with-root", "default_artifact_root": "s3://bucket/path"},
        )

    assert response.status_code == 201


def test_create_default_workspace_rejected(app, mock_workspace_store, mock_tracking_store):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "default"},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "reserved" in payload["message"]
    mock_workspace_store.create_workspace.assert_not_called()


def test_update_workspace_clear_artifact_root_fails_without_server_default(
    app, mock_workspace_store, monkeypatch
):
    tracking_store = mock.Mock()
    tracking_store.artifact_root_uri = None
    monkeypatch.setattr(
        "mlflow.server.handlers._get_tracking_store",
        lambda *_, **__: tracking_store,
    )
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-clear",
            json={"default_artifact_root": ""},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert "artifact root" in payload["message"].lower()


@pytest.mark.parametrize(
    "default_artifact_root", ["team-a", "relative/path", "./team-a", "C:team-a", "a:b"]
)
def test_create_workspace_rejects_non_uri_default_artifact_root(
    app, mock_workspace_store, mock_tracking_store, default_artifact_root
):
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-local", "default_artifact_root": default_artifact_root},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'default_artifact_root'. Expected a URI (for example "
        "'s3://bucket/prefix' or 'mlflow-artifacts:/prefix') or an absolute path, got "
        f"'{default_artifact_root}'."
    )
    mock_workspace_store.create_workspace.assert_not_called()


@pytest.mark.parametrize("default_artifact_root", [" team-a ", "C:team-a", "a:b"])
def test_update_workspace_rejects_non_uri_default_artifact_root(
    app, mock_workspace_store, default_artifact_root
):
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-local",
            json={"default_artifact_root": default_artifact_root},
        )

    assert response.status_code == 400
    payload = _workspace_to_json(response.get_data(True))
    assert payload["message"] == (
        "Invalid value for 'default_artifact_root'. Expected a URI (for example "
        "'s3://bucket/prefix' or 'mlflow-artifacts:/prefix') or an absolute path, got "
        f"'{default_artifact_root.strip()}'."
    )
    mock_workspace_store.update_workspace.assert_not_called()


@pytest.mark.parametrize(
    "default_artifact_root",
    ["s3://bucket/prefix", "mlflow-artifacts:/team-a", "file:///mnt/artifacts", "/mnt/artifacts"],
)
def test_create_workspace_accepts_uri_or_absolute_default_artifact_root(
    app, mock_workspace_store, mock_tracking_store, default_artifact_root
):
    created = Workspace(name="team-uri", default_artifact_root=default_artifact_root)
    mock_workspace_store.create_workspace.return_value = created
    with app.test_client() as client:
        response = client.post(
            "/api/3.0/mlflow/workspaces",
            json={"name": "team-uri", "default_artifact_root": default_artifact_root},
        )

    assert response.status_code == 201
    args, _ = mock_workspace_store.create_workspace.call_args
    assert args[0].default_artifact_root == default_artifact_root


@pytest.mark.parametrize(
    "default_artifact_root",
    ["s3://bucket/prefix", "mlflow-artifacts:/team-a", "file:///mnt/artifacts", "/mnt/artifacts"],
)
def test_update_workspace_accepts_uri_or_absolute_default_artifact_root(
    app, mock_workspace_store, default_artifact_root
):
    updated = Workspace(name="team-uri", default_artifact_root=default_artifact_root)
    mock_workspace_store.update_workspace.return_value = updated
    with app.test_client() as client:
        response = client.patch(
            "/api/3.0/mlflow/workspaces/team-uri",
            json={"default_artifact_root": default_artifact_root},
        )

    assert response.status_code == 200
    args, _ = mock_workspace_store.update_workspace.call_args
    assert args[0].default_artifact_root == default_artifact_root
