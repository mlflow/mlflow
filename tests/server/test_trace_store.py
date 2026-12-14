from unittest import mock

import pytest

import mlflow
import mlflow.server as server_module
from mlflow.entities import IssueReference
from mlflow.exceptions import MlflowException
from mlflow.gateway.tracing_utils import maybe_traced_gateway_call
from mlflow.server import app, handlers
from mlflow.store.tracing.abstract_store import AbstractTraceStore
from mlflow.store.tracing.registry import TraceStoreRegistry
from mlflow.store.tracking.dbmodels.models import SqlIssue, SqlTraceInfo
from mlflow.store.tracking.gateway.entities import GatewayEndpointConfig
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.tracking._tracking_service import utils

from tests.store.tracking.sqlalchemy_store.test_trace_store_associations import (
    MemoryTraceStore,
    create_trace,
)


@pytest.fixture
def selected_backend(monkeypatch):
    registry = TraceStoreRegistry()
    builder = mock.Mock(side_effect=lambda uri: MemoryTraceStore())
    registry.register("test", builder)
    monkeypatch.setattr("mlflow.store.tracing.registry._trace_store_registry", registry)
    monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", "test://host/traces")
    return builder


def test_server_constructs_backend_aware_host_once(monkeypatch, selected_backend, db_uri, tmp_path):
    monkeypatch.setattr(handlers, "_tracking_store", None)
    store = handlers._get_tracking_store(db_uri, tmp_path.as_uri())
    assert handlers._get_tracking_store() is store
    assert isinstance(store, SqlAlchemyStore)
    assert store.trace_store._tracking_store is store
    selected_backend.assert_called_once_with("test://host/traces")


@pytest.mark.parametrize("job_id", [None, "job"])
def test_only_server_owned_clients_select_backend(monkeypatch, job_id):
    monkeypatch.delenv("_MLFLOW_SERVER_BOOT_ID", raising=False)
    monkeypatch.setattr(server_module, "is_running_as_server", False)
    monkeypatch.setenv("MLFLOW_BACKEND_STORE_URI", "sqlite:///primary.db")
    monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", "test://host/traces")
    if job_id:
        monkeypatch.setenv("_MLFLOW_SERVER_JOB_ID", job_id)
    else:
        monkeypatch.delenv("_MLFLOW_SERVER_JOB_ID", raising=False)
    with mock.patch.object(
        utils._tracking_store_registry, "get_store", return_value=mock.sentinel.store
    ) as get_store:
        assert utils._get_store("sqlite:///primary.db") is mock.sentinel.store
    if job_id:
        get_store.assert_called_once_with(
            "sqlite:///primary.db", None, trace_store_uri="test://host/traces"
        )
    else:
        get_store.assert_called_once_with(
            "sqlite:///primary.db", None, trace_store_uri="sqlite:///primary.db"
        )


def test_invalid_backend_fails_server_construction(monkeypatch, db_uri, tmp_path):
    monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", "not-registered://host/traces")
    monkeypatch.setattr(handlers, "_tracking_store", None)
    with pytest.raises(MlflowException, match="Unknown trace store"):
        handlers._get_tracking_store(db_uri, tmp_path.as_uri())
    assert handlers._tracking_store is None


@pytest.mark.parametrize("async_export", [False, True])
def test_gateway_generated_traces_use_host_backend(monkeypatch, db_uri, async_export):
    backend = MemoryTraceStore()
    registry = TraceStoreRegistry()
    registry.register("test", lambda uri: backend)
    monkeypatch.setattr("mlflow.store.tracing.registry._trace_store_registry", registry)
    monkeypatch.setenv("_MLFLOW_SERVER_FILE_STORE", db_uri)
    monkeypatch.delenv("MLFLOW_BACKEND_STORE_URI", raising=False)
    monkeypatch.setenv("MLFLOW_TRACE_STORE_URI", "test://gateway")
    mlflow.set_tracking_uri(db_uri)
    store = utils._get_store()
    experiment_id = store.create_experiment("gateway-backend")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", str(async_export).lower())
    try:
        call = maybe_traced_gateway_call(
            lambda payload: {"result": payload},
            GatewayEndpointConfig(
                endpoint_id="endpoint",
                endpoint_name="test",
                experiment_id=experiment_id,
                usage_tracking=True,
                models=[],
            ),
        )
        assert call("hello") == {"result": "hello"}
        mlflow.flush_trace_async_logging()
        assert len(backend.traces) == 1
        with store.ManagedSessionMaker() as session:
            assert session.query(SqlTraceInfo).count() == 0
    finally:
        store._dispose_engine()


def test_server_rejects_sql_rollups_with_external_trace_store(
    monkeypatch, selected_backend, db_uri, tmp_path
):
    monkeypatch.setenv("MLFLOW_SQL_TRACE_ROLLUPS_ENABLED", "true")
    monkeypatch.setattr(handlers, "_tracking_store", None)
    with pytest.raises(MlflowException, match="built-in SQLAlchemy trace store"):
        handlers.initialize_backend_stores(db_uri, db_uri, tmp_path.as_uri())
    selected_backend.assert_called_once_with("test://host/traces")


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("post", "/api/2.0/mlflow/traces", {"experiment_id": "0", "timestamp_ms": 1}),
        ("patch", "/api/2.0/mlflow/traces/tr-a", {"timestamp_ms": 2, "status": "OK"}),
    ],
)
def test_legacy_writes_cannot_fall_through_to_sql(
    monkeypatch, db_uri, tmp_path, method, path, payload
):
    backend = MemoryTraceStore()
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    store.attach_trace_store(backend)
    monkeypatch.setattr(handlers, "_tracking_store", store)
    try:
        with app.test_client() as client:
            response = getattr(client, method)(
                path, json={**payload, "request_metadata": [], "tags": []}
            )
        assert response.status_code == 501
        assert response.get_json()["error_code"] == "NOT_IMPLEMENTED"
        assert backend.traces == {}
    finally:
        store._dispose_engine()


def test_unsupported_trace_mutation_returns_structured_501(monkeypatch, db_uri, tmp_path):
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    store.attach_trace_store(AbstractTraceStore())
    monkeypatch.setattr(handlers, "_tracking_store", store)
    try:
        with app.test_client() as client:
            response = client.patch(
                "/api/3.0/mlflow/traces/tr-a/tags", json={"key": "custom", "value": "value"}
            )
        assert response.status_code == 501
        assert response.get_json()["error_code"] == "NOT_IMPLEMENTED"
    finally:
        store._dispose_engine()


def test_issue_search_without_plugin_count_support(monkeypatch, db_uri, tmp_path):
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    store.attach_trace_store(AbstractTraceStore())
    monkeypatch.setattr(handlers, "_tracking_store", store)
    try:
        exp_id = store.create_experiment("no-count-support")
        issue = store.create_issue(exp_id, "Issue", "")
        with app.test_client() as client:
            url = "/api/3.0/mlflow/issues/search"
            response = client.post(url, json={"experiment_id": exp_id})
            assert response.status_code == 200
            row = response.get_json()["issues"][0]
            assert row["issue_id"] == issue.issue_id
            assert "trace_count" not in row
            response = client.post(
                url,
                json={"experiment_id": exp_id, "order_by": ["name"], "include_trace_count": True},
            )
            assert response.status_code == 501
            assert response.get_json()["error_code"] == "NOT_IMPLEMENTED"
    finally:
        store._dispose_engine()


def test_issue_http_crud_uses_tracking_and_counts_use_trace_store(monkeypatch, db_uri, tmp_path):
    backend = MemoryTraceStore()
    store = SqlAlchemyStore(db_uri, tmp_path.as_uri())
    store.attach_trace_store(backend)
    monkeypatch.setattr(handlers, "_tracking_store", store)
    try:
        exp_id = store.create_experiment("backend-http-issues")
        create_trace(store, exp_id, "tr-http")
        with app.test_client() as client:
            response = client.post(
                "/api/3.0/mlflow/issues",
                json={
                    "experiment_id": exp_id,
                    "name": "Issue",
                    "description": "Details",
                },
            )
            assert response.status_code == 200
            issue_id = response.get_json()["issue"]["issue_id"]
            store.create_assessment(
                IssueReference(issue_id=issue_id, issue_name="Issue", trace_id="tr-http")
            )
            second = store.create_issue(exp_id, "Issue without assessments", "")
            search_url = "/ajax-api/3.0/mlflow/issues/search"
            query = {"experiment_id": exp_id, "include_trace_count": True}
            response = client.post(search_url, json=query)
            assert response.status_code == 501
            assert response.get_json()["error_code"] == "NOT_IMPLEMENTED"
            assert "order_by" in response.get_json()["message"]
            query.update(
                order_by=["name ASC"], include_total_count=True, view="basic", max_results=1
            )
            response = client.post(search_url, json=query)
            assert response.status_code == 200
            assert response.get_json()["issues"][0]["trace_count"] == 1
            assert response.get_json()["total_count"] == 2
            response = client.post(
                search_url,
                json={**query, "page_token": response.get_json()["next_page_token"]},
            )
            assert response.status_code == 200
            assert response.get_json()["issues"][0]["issue_id"] == second.issue_id
            assert response.get_json()["issues"][0]["trace_count"] == 0
            response = client.patch(
                f"/api/3.0/mlflow/issues/{issue_id}",
                json={"issue_id": issue_id, "status": "resolved"},
            )
            assert response.status_code == 200
            response = client.get(f"/api/3.0/mlflow/issues/{issue_id}")
            assert response.status_code == 200
            assert response.get_json()["issue"]["status"] == "resolved"
        with store.ManagedSessionMaker() as session:
            assert session.query(SqlIssue).count() == 2
    finally:
        store._dispose_engine()
