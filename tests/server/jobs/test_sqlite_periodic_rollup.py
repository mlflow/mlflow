import sys
import threading
import time

from mlflow.entities import TraceInfo, TraceState
from mlflow.entities.trace_location import TraceLocation
from mlflow.environment_variables import MLFLOW_SQL_TRACE_ROLLUPS_ENABLED
from mlflow.server.constants import (
    BACKEND_STORE_URI_ENV_VAR,
    HUEY_STORAGE_PATH_ENV_VAR,
    PERIODIC_TASKS_LEASE_KEY,
)
from mlflow.server.jobs.utils import _periodic_tasks_consumer_if_enabled
from mlflow.store.db.trace_rollups import RollupFamily
from mlflow.store.tracking.dbmodels.models import (
    SqlSchedulerLease,
    SqlTraceMetricDailyRollup,
    SqlTraceRollupRebuild,
)
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.process import _exec_cmd


def test_sqlite_periodic_rollup_commits_without_scheduler_lease(monkeypatch, db_uri, tmp_path):
    artifact_root = (tmp_path / "artifacts").as_uri()
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_BACKEND_STORE_URI", db_uri)
    monkeypatch.setenv("MLFLOW_DEFAULT_ARTIFACT_ROOT", artifact_root)
    monkeypatch.setenv(HUEY_STORAGE_PATH_ENV_VAR, str(tmp_path))
    monkeypatch.setenv(MLFLOW_SQL_TRACE_ROLLUPS_ENABLED.name, "true")
    monkeypatch.delenv("MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS", raising=False)
    monkeypatch.delenv("MLFLOW_SERVER_JOB_HUEY_REDIS_URL", raising=False)
    monkeypatch.delenv("MLFLOW_TRACE_ROLLUPS_SCHEDULE", raising=False)
    store = SqlAlchemyStore(db_uri, artifact_root)
    experiment_id = store.create_experiment("rollup")
    store.start_trace(
        TraceInfo(
            trace_id="tr-rollup",
            trace_location=TraceLocation.from_experiment_id(experiment_id),
            request_time=1_700_000_000_000,
            execution_duration=10,
            state=TraceState.OK,
        )
    )
    with store.ManagedSessionMaker() as session:
        assert (
            session
            .query(SqlTraceRollupRebuild)
            .filter_by(rollup_family=RollupFamily.TRACE_METRIC.value)
            .count()
            == 1
        )

    completed = tmp_path / "rollup-done"
    # Invoke the registered task without waiting for cron.
    script = f"""
import threading
from datetime import datetime
from pathlib import Path
from mlflow.server.jobs._periodic_tasks_consumer import huey_instance

for task in huey_instance.read_periodic(datetime(2025, 1, 1, 2)):
    if type(task).__name__ == 'sql_trace_rollup_scheduler':
        task.execute()
        break
else:
    raise AssertionError('No rollup task registered')
Path({str(completed)!r}).touch()
threading.Event().wait()
"""
    processes = []

    def launch_test_consumer(cmd, **kwargs):
        consumer = _exec_cmd([sys.executable, "-c", script], **kwargs)
        processes.append(consumer)
        return consumer

    monkeypatch.setattr("mlflow.server.jobs.utils._exec_cmd", launch_test_consumer)
    with _periodic_tasks_consumer_if_enabled(threading.Event()):
        deadline = time.monotonic() + 30
        while not completed.exists():
            assert time.monotonic() < deadline, "The SQLite rollup did not finish"
            assert not processes or processes[0].poll() is None
            time.sleep(0.1)

        with store.ManagedSessionMaker() as session:
            assert session.query(SqlTraceMetricDailyRollup).count() > 0
            assert session.query(SqlTraceRollupRebuild).count() == 0
            assert session.get(SqlSchedulerLease, PERIODIC_TASKS_LEASE_KEY) is None

    (consumer,) = processes
    assert consumer.returncode is not None
