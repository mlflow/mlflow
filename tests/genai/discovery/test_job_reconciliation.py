import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
import sqlalchemy
from sqlalchemy.dialects import mssql

from mlflow import MlflowClient
from mlflow.entities._job_status import JobStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.constants import (
    INVOKE_ISSUE_DETECTION_JOB_NAME,
    ISSUE_DETECTION_CANCELED_FROM,
    ISSUE_DETECTION_RECONCILIATION_PENDING,
    ISSUE_DETECTION_WORKER,
)
from mlflow.server import app, handlers
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs import cancel_job, job
from mlflow.server.jobs._executor_runner import _JobScheduler, _recover_orphaned_executor_jobs
from mlflow.server.jobs.executor import JobExecutorConfig, JobRecoveryResult
from mlflow.server.jobs.local_executor import LocalJobExecutor
from mlflow.server.jobs.utils import (
    MLFLOW_SERVER_JOB_ID_ENV_VAR,
    _enqueue_unfinished_jobs,
    _exec_job,
    _for_each_pending_detection_reconciliation,
    _job_name_to_fn_fullname_map,
    _prepare_job_subprocess,
    _reconcile_huey_detection_jobs,
)
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_JOB_ID,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)
from mlflow.utils.workspace_context import ServerWorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME


@job(name=INVOKE_ISSUE_DETECTION_JOB_NAME, max_workers=1)
def detection_worker_waiting_for_shutdown(experiment_id, ready_path, stop_path, run_id=None):
    client = MlflowClient()
    if run_id is None:
        run_id = client.create_run(
            experiment_id,
            tags={MLFLOW_ISSUE_DETECTION_JOB_ID: os.environ[MLFLOW_SERVER_JOB_ID_ENV_VAR]},
        ).info.run_id
    Path(ready_path).write_text(run_id)
    while not Path(stop_path).exists():
        time.sleep(0.01)
    client.set_tag(run_id, "last_worker_write", "completed before reconciliation")


@pytest.fixture(params=[False, True], ids=["single-workspace", "workspace-aware"])
def lifecycle_store(request, db_uri, monkeypatch):
    enabled = request.param
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(enabled).lower())
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    workspace = DEFAULT_WORKSPACE_NAME if enabled else None
    store_class = WorkspaceAwareSqlAlchemyJobStore if enabled else SqlAlchemyJobStore
    store = store_class(db_uri)
    with (
        ServerWorkspaceContext(workspace),
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.handlers._get_job_store", return_value=store),
    ):
        yield store, MlflowClient(tracking_uri=db_uri), workspace


def create_detection_job(store, client, name="invoke_issue_detection", **extra_params):
    experiment_id = client.create_experiment("detection-reconciliation")
    params = {"experiment_id": experiment_id, **extra_params}
    if name == "invoke_issue_detection":
        params["run_id"] = client.create_run(experiment_id).info.run_id
    submitted = store.create_job(name, json.dumps(params), timeout=60)
    return submitted, params


def pending_reconciliation(store):
    pending = []
    _for_each_pending_detection_reconciliation(
        store, lambda job, workspace: pending.append(job.job_id)
    )
    return pending


@pytest.mark.parametrize("engine", ["huey", "executor"])
@pytest.mark.parametrize("trigger", ["invoke_issue_detection", "scheduled_issue_detection"])
def test_restart_waits_for_a_registered_worker_to_exit(
    lifecycle_store, tmp_path, monkeypatch, engine, trigger
):
    store, client, workspace = lifecycle_store
    ready_path = tmp_path / "worker-ready"
    stop_path = tmp_path / "worker-stop"
    submitted, params = create_detection_job(
        store, client, trigger, ready_path=str(ready_path), stop_path=str(stop_path)
    )
    store.start_job(submitted.job_id)
    prepared = _prepare_job_subprocess(
        function_fullname=f"{__name__}.detection_worker_waiting_for_shutdown",
        params=params,
        python_env=None,
        transient_error_classes=None,
        tmpdir=str(tmp_path),
        job_id=submitted.job_id,
        job_name=trigger,
        workspace=workspace,
    )
    process = subprocess.Popen(
        prepared.command, env=prepared.env, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    try:
        deadline = time.monotonic() + 30
        while not ready_path.exists():
            assert process.poll() is None, process.communicate()[1].decode()
            assert time.monotonic() < deadline, "Detection subprocess did not become ready"
            time.sleep(0.01)
        run_id = ready_path.read_text()
        cancel_job(submitted.job_id)
        assert client.get_run(run_id).info.status == "RUNNING"
        monkeypatch.setenv("_MLFLOW_SERVER_UP_TIME", str(submitted.creation_time + 1))
        if engine == "executor":
            # A fresh local executor cannot see a previous runner's subprocess in its map.
            executor = LocalJobExecutor(JobExecutorConfig())
            scheduler = _JobScheduler(store, executor, lease_duration=None)
            _recover_orphaned_executor_jobs(store, executor, scheduler=scheduler)
            scheduler.tick()
            reconcile = scheduler.tick
        else:
            _enqueue_unfinished_jobs(submitted.creation_time + 1)
            reconcile = _reconcile_huey_detection_jobs
        assert client.get_run(run_id).info.status == "RUNNING"
        assert pending_reconciliation(store) == [submitted.job_id]
        stop_path.touch()
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, (stdout.decode(), stderr.decode())
        reconcile()
        run = client.get_run(run_id)
        assert run.info.status == "KILLED"
        assert run.data.tags["last_worker_write"] == "completed before reconciliation"
        assert pending_reconciliation(store) == []
        reconcile()
        assert client.get_run(run_id).info.status == "KILLED"
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=30)


def test_worker_cannot_start_after_cancellation_is_reconciled(lifecycle_store, tmp_path):
    store, client, workspace = lifecycle_store
    ready_path = tmp_path / "worker-ready"
    submitted, params = create_detection_job(
        store, client, ready_path=str(ready_path), stop_path=str(tmp_path / "unused")
    )
    store.start_job(submitted.job_id)
    prepared = _prepare_job_subprocess(
        function_fullname=f"{__name__}.detection_worker_waiting_for_shutdown",
        params=params,
        python_env=None,
        transient_error_classes=None,
        tmpdir=str(tmp_path),
        job_id=submitted.job_id,
        job_name=submitted.job_name,
        workspace=workspace,
    )
    cancel_job(submitted.job_id)
    _reconcile_huey_detection_jobs()
    assert client.get_run(params["run_id"]).info.status == "KILLED"
    process = subprocess.run(prepared.command, env=prepared.env, capture_output=True, timeout=30)
    assert process.returncode == 0, process.stderr.decode()
    assert not ready_path.exists()
    assert client.get_run(params["run_id"]).info.status == "KILLED"


@pytest.mark.parametrize("engine", ["huey", "executor", "pending cancellation"])
@pytest.mark.parametrize("operation", ["get_run", "set_terminated"])
def test_finalization_failure_remains_durable_until_a_retry_succeeds(
    lifecycle_store, monkeypatch, engine, operation
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    original = getattr(MlflowClient, operation)
    fail_next_operation = True

    def fail_once(client, *args, **kwargs):
        nonlocal fail_next_operation
        if fail_next_operation:
            fail_next_operation = False
            raise MlflowException("tracking store temporarily unavailable")
        return original(client, *args, **kwargs)

    if engine != "pending cancellation":
        store.start_job(submitted.job_id)
        cancel_job(submitted.job_id)
    monkeypatch.setattr(MlflowClient, operation, fail_once)
    if engine == "pending cancellation":
        cancel_job(submitted.job_id)
    elif engine == "huey":
        _enqueue_unfinished_jobs(submitted.creation_time + 1)
    else:
        executor = mock.Mock()
        executor.recover_jobs.side_effect = [
            [JobRecoveryResult(submitted.job_id, "requeue")],
            AssertionError("Shutdown was already confirmed before restart"),
        ]
        scheduler = _JobScheduler(store, executor, lease_duration=None)
        monkeypatch.setenv("_MLFLOW_SERVER_UP_TIME", str(submitted.creation_time + 1))
        _recover_orphaned_executor_jobs(store, executor, scheduler=scheduler)
        scheduler.tick()
        assert submitted.job_id in scheduler._in_flight
    assert client.get_run(params["run_id"]).info.status == "RUNNING"
    assert pending_reconciliation(store) == [submitted.job_id]
    # A newly constructed store and runner recover the persisted work, including read failures.
    replacement = type(store)(store.db_uri)
    with mock.patch("mlflow.server.handlers._get_job_store", return_value=replacement):
        if engine == "executor":
            _JobScheduler(replacement, executor, lease_duration=None).tick()
            executor.recover_jobs.assert_called_once_with([submitted.job_id])
        else:
            _reconcile_huey_detection_jobs()
    assert client.get_run(params["run_id"]).info.status == "KILLED"
    assert pending_reconciliation(replacement) == []


@pytest.mark.skipif(sys.platform != "linux", reason="Zombie process inspection uses Linux procfs")
@pytest.mark.parametrize("engine", ["huey", "executor"])
def test_an_exited_worker_need_not_be_reaped_before_reconciliation(lifecycle_store, engine):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    store.start_job(submitted.job_id)
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert store.register_issue_detection_worker(submitted.job_id, process.pid)
        cancel_job(submitted.job_id)
        process.kill()
        os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOWAIT)
        # Signal zero still succeeds for a zombie; it cannot write to the run any more.
        os.kill(process.pid, 0)
        if engine == "executor":
            executor = LocalJobExecutor(JobExecutorConfig())
            _JobScheduler(store, executor, lease_duration=None).tick()
        else:
            _reconcile_huey_detection_jobs()
        assert client.get_run(params["run_id"]).info.status == "KILLED"
        assert pending_reconciliation(store) == []
    finally:
        process.kill()
        process.wait(timeout=10)


def test_cancellation_reports_the_state_that_won_against_a_recovery_requeue(
    lifecycle_store, monkeypatch
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    store.start_job(submitted.job_id)
    store.mark_job_needs_recovery(submitted.job_id)
    update = store._conditional_status_update
    reset = False

    def cancel_during_recovery(session, job_id, statuses, values, **kwargs):
        nonlocal reset
        if statuses == (JobStatus.NEEDS_RECOVERY,) and not reset:
            reset = True
            type(store)(store.db_uri).reset_job(job_id)
        return update(session, job_id, statuses, values, **kwargs)

    monkeypatch.setattr(store, "_conditional_status_update", cancel_during_recovery)
    canceled = cancel_job(submitted.job_id)
    assert canceled.status_details[ISSUE_DETECTION_CANCELED_FROM] == "PENDING"
    assert client.get_run(params["run_id"]).info.status == "KILLED"
    assert pending_reconciliation(store) == []


@pytest.mark.parametrize("db_type", ["sqlite", "mssql"])
@pytest.mark.parametrize("operation", ["cancel", "status details"])
def test_concurrent_worker_registration_survives_status_details_updates(
    lifecycle_store, monkeypatch, operation, db_type
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    store.start_job(submitted.job_id)
    # Both dialects ignore row locking; exercise their guard using real SQLite transactions.
    monkeypatch.setattr(store, "db_type", db_type)
    update = store._conditional_status_update
    registered = False

    def register_before_update(session, job_id, statuses, values, **kwargs):
        nonlocal registered
        if not registered:
            registered = True
            assert type(store)(store.db_uri).register_issue_detection_worker(job_id, os.getpid())
        return update(session, job_id, statuses, values, **kwargs)

    monkeypatch.setattr(store, "_conditional_status_update", register_before_update)
    if operation == "cancel":
        cancel_job(submitted.job_id)
        _reconcile_huey_detection_jobs()
        assert client.get_run(params["run_id"]).info.status == "RUNNING"
    else:
        store.update_status_details(submitted.job_id, {"external_detail": "preserved"})
        assert store.get_job(submitted.job_id).status_details["external_detail"] == "preserved"
    assert (
        store.get_job(submitted.job_id).status_details[ISSUE_DETECTION_WORKER]["pid"] == os.getpid()
    )


@pytest.mark.parametrize("claimed", [False, True])
def test_http_cancellation_leaves_claimed_runs_for_the_runner(
    lifecycle_store, monkeypatch, tmp_path, claimed
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    run_id = params["run_id"]
    client.set_tag(run_id, MLFLOW_RUN_TYPE, MLFLOW_RUN_TYPE_ISSUE_DETECTION)
    client.set_tag(run_id, MLFLOW_ISSUE_DETECTION_JOB_ID, submitted.job_id)
    if claimed:
        store.start_job(submitted.job_id)
    monkeypatch.setattr(handlers, "_tracking_store", None)
    handlers._get_tracking_store(store.db_uri, str(tmp_path))
    with app.test_client() as http:
        response = http.post(f"/api/3.0/mlflow/issues/detection-runs/{run_id}/cancel", json={})
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["issue_detection_run"]["status"] == "canceled"
    with ServerWorkspaceContext(workspace):
        assert client.get_run(run_id).info.status == ("RUNNING" if claimed else "KILLED")


def test_setup_failure_after_concurrent_cancellation_finalizes_the_run(
    lifecycle_store, monkeypatch
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client)
    store.start_job(submitted.job_id)
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map,
        submitted.job_name,
        "mlflow.genai.discovery.job.invoke_issue_detection_job",
    )
    executor = mock.Mock()

    def fail_setup(**kwargs):
        cancel_job(submitted.job_id)
        raise RuntimeError("setup failed after cancellation")

    executor.submit_job.side_effect = fail_setup
    scheduler = _JobScheduler(store, executor, lease_duration=None)
    assert scheduler._start_worker(submitted, workspace, threading.Semaphore(), None, executor)
    scheduler.join(timeout=10)
    assert store.get_job(submitted.job_id).status == JobStatus.CANCELED
    assert client.get_run(params["run_id"]).info.status == "KILLED"
    assert pending_reconciliation(store) == []


@pytest.mark.parametrize("engine", ["huey", "executor"])
def test_lock_conflict_finalizes_a_job_already_canceled_elsewhere(
    lifecycle_store, monkeypatch, engine
):
    store, client, workspace = lifecycle_store
    submitted, params = create_detection_job(store, client, "scheduled_issue_detection")
    store.start_job(submitted.job_id)
    run_id = client.create_run(
        params["experiment_id"], tags={MLFLOW_ISSUE_DETECTION_JOB_ID: submitted.job_id}
    ).info.run_id
    store.cancel_job(submitted.job_id)
    if engine == "executor":
        _JobScheduler(store, mock.Mock(), lease_duration=None)._cancel_exclusivity_conflict(
            submitted, "held-by-another-job"
        )
    else:
        from huey.exceptions import TaskLockedException

        # The external Huey lock service reports another holder. The store and finalizer are real.
        huey = mock.Mock()
        huey.instance.lock_task.return_value.acquire.side_effect = TaskLockedException
        with mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance", return_value=huey):
            with pytest.raises(MlflowException, match="already finalized"):
                _exec_job(
                    submitted.job_id, workspace, submitted.job_name, params, None, exclusive=True
                )
    assert client.get_run(run_id).info.status == "KILLED"
    assert pending_reconciliation(store) == []


def test_reconciled_no_run_cancellations_and_other_job_names_are_not_revisited(lifecycle_store):
    store, client, workspace = lifecycle_store
    scheduled, params = create_detection_job(store, client, "scheduled_issue_detection")
    cancel_job(scheduled.job_id)
    unrelated = store.create_job("other_job", "{}")
    store.cancel_job(unrelated.job_id)
    assert (
        store.get_job(scheduled.job_id).status_details[ISSUE_DETECTION_RECONCILIATION_PENDING]
        is False
    )
    assert pending_reconciliation(store) == []
    with mock.patch.object(
        MlflowClient, "search_runs", side_effect=AssertionError("history rescanned")
    ):
        _enqueue_unfinished_jobs(scheduled.creation_time + 1)
        _reconcile_huey_detection_jobs()


def test_pending_reconciliation_filter_compiles_for_sql_server(lifecycle_store):
    store, client, workspace = lifecycle_store
    pending, params = create_detection_job(store, client)
    completed = store.create_job(pending.job_name, json.dumps(params))
    store.cancel_job(pending.job_id)
    store.cancel_job(completed.job_id)
    store.complete_issue_detection_reconciliation(completed.job_id)
    statements = []

    def capture(conn, statement, multiparams, params, execution_options):
        if isinstance(statement, sqlalchemy.sql.Select):
            statements.append(statement)

    sqlalchemy.event.listen(store.engine, "before_execute", capture)
    try:
        selected = list(
            store.list_jobs(
                job_name=pending.job_name,
                statuses=[JobStatus.CANCELED],
                reconciliation_pending=True,
            )
        )
    finally:
        sqlalchemy.event.remove(store.engine, "before_execute", capture)
    assert [job.job_id for job in selected] == [pending.job_id]
    assert len(statements) == 1
    predicate = str(
        statements[0].whereclause.compile(
            dialect=mssql.dialect(), compile_kwargs={"literal_binds": True}
        )
    )
    assert "JSON_VALUE" in predicate
    assert "END = 1" in predicate
