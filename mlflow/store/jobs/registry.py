import threading

from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.store.db.db_types import DATABASE_ENGINES
from mlflow.tracking.registry import StoreRegistry


class JobStoreRegistry(StoreRegistry):
    """Scheme-based registry for job store implementations

    The built-in SQLAlchemy job store serves every database scheme. Packages can provide a
    job store for a scheme through the `mlflow.job_store` entrypoint group, which replaces
    the built-in store for that scheme. A store builder is called with the store URI.
    """

    def __init__(self):
        super().__init__("mlflow.job_store")
        for scheme in DATABASE_ENGINES:
            self.register(scheme, _get_sqlalchemy_job_store)
        self.register_entrypoints()


_job_store_registry: JobStoreRegistry | None = None
_job_store_registry_lock = threading.Lock()


def _get_job_store_registry() -> JobStoreRegistry:
    """Return the registry of this process, so the server discovers job store plugins once."""
    global _job_store_registry
    if _job_store_registry is None:
        with _job_store_registry_lock:
            if _job_store_registry is None:
                _job_store_registry = JobStoreRegistry()
    return _job_store_registry


def _get_sqlalchemy_job_store(store_uri):
    from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
    from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore

    store_cls = (
        WorkspaceAwareSqlAlchemyJobStore if MLFLOW_ENABLE_WORKSPACES.get() else SqlAlchemyJobStore
    )
    return store_cls(store_uri)
