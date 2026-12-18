from unittest import mock

import pytest

from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.server.jobs.utils import _check_requirements
from mlflow.store.jobs import registry as job_store_registry
from mlflow.store.jobs.registry import JobStoreRegistry
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore


@pytest.mark.parametrize(
    ("enable_workspaces", "store_cls"),
    [("false", SqlAlchemyJobStore), ("true", WorkspaceAwareSqlAlchemyJobStore)],
)
def test_builtin_job_store_for_database_uri(db_uri, monkeypatch, enable_workspaces, store_cls):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, enable_workspaces)
    store_uri = db_uri

    store = JobStoreRegistry().get_store_builder(store_uri)(store_uri)

    assert type(store) is store_cls


def test_job_store_entrypoint_replaces_builtin_store_for_its_scheme():
    def plugin_builder(store_uri):
        pass

    entrypoint = mock.Mock(load=mock.Mock(return_value=plugin_builder))
    entrypoint.name = "postgresql"

    with mock.patch(
        "mlflow.utils.plugins._get_entry_points",
        side_effect=lambda group: [entrypoint] if group == "mlflow.job_store" else [],
    ):
        registry = JobStoreRegistry()

    assert registry.get_store_builder("postgresql://user@host:5432/mlflow") is plugin_builder
    assert registry.get_store_builder("postgresql+psycopg2://user@host/mlflow") is plugin_builder
    assert registry.get_store_builder("mysql://user@host/mlflow") is not plugin_builder


def test_check_requirements_discovers_job_store_plugins_once(monkeypatch):
    monkeypatch.setattr(job_store_registry, "_job_store_registry", None)
    groups = []

    def get_entry_points(group):
        groups.append(group)
        return []

    with mock.patch("mlflow.utils.plugins._get_entry_points", side_effect=get_entry_points):
        for store_uri in ["sqlite:///a.db", "postgresql://user@host/mlflow"] * 5:
            _check_requirements(store_uri)

    assert groups.count("mlflow.job_store") == 1
