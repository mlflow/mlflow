import concurrent.futures
import json
import multiprocessing
import os
import threading
import time
from pathlib import Path
from unittest import mock

import pytest
from sqlalchemy import select

import mlflow
import mlflow.server.jobs
import mlflow.store.jobs.sqlalchemy_store
from mlflow.client import MlflowClient
from mlflow.entities._job import Job, JobProgress, JobScopedPermission
from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import (
    MLFLOW_ENABLE_WORKSPACES,
    MLFLOW_ENV_ROOT,
    MLFLOW_GATEWAY_URI,
    MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS,
    MLFLOW_WORKSPACE,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.job import invoke_scorer_job
from mlflow.server import handlers
from mlflow.server.constants import (
    ARTIFACT_ROOT_ENV_VAR,
    ARTIFACTS_DESTINATION_ENV_VAR,
    BACKEND_STORE_URI_ENV_VAR,
    PERIODIC_TASKS_LEASE_KEY,
    SERVE_ARTIFACTS_ENV_VAR,
)
from mlflow.server.handlers import _get_job_store
from mlflow.server.job_api import Job as JobApiResponse
from mlflow.server.jobs import (
    TransientError,
    _proxied_artifact_repository,
    cancel_job,
    get_job,
    job,
    submit_job,
    use_backend_store_for_tracking,
)
from mlflow.server.jobs._job_subproc_entry import _main
from mlflow.server.jobs.lock_manager import JobLockManager
from mlflow.server.jobs.utils import (
    MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR,
    MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR,
    MLFLOW_SERVER_JOB_PARAMS_ENV_VAR,
    MLFLOW_SERVER_JOB_RESULT_DUMP_PATH_ENV_VAR,
    MLFLOW_SERVER_JOB_TRANSIENT_ERROR_CLASSES_PATH_ENV_VAR,
    _enqueue_unfinished_jobs,
    _exec_job,
    _exec_job_in_subproc,
    _exit_when_orphaned,
    _periodic_tasks_consumer_if_enabled,
    _prepare_job_subprocess,
    _PreparedJobSetupCommand,
    _PreparedJobSubprocess,
    _start_huey_consumer_proc,
    _SubprocessJobResult,
)
from mlflow.store.artifact.artifact_repository_registry import (
    _artifact_repository_registry,
    get_artifact_repository,
)
from mlflow.store.artifact.mlflow_artifacts_repo import MlflowArtifactsRepository
from mlflow.store.db.utils import get_current_time_millis_expression
from mlflow.store.jobs.abstract_store import JobTerminalStateUpdateException, JobUpdateStatus
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.store.tracking.dbmodels.models import SqlJob, SqlJobLock, SqlSchedulerLease
from mlflow.utils.workspace_context import WorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

from tests.server.jobs.helpers import (
    _get_mlflow_repo_home,
    _launch_job_runner_for_test,
    _setup_job_runner,
    wait_for_process_exit,
    wait_job_finalize,
)

pytestmark = [
    pytest.mark.skipif(os.name == "nt", reason="MLflow job execution is not supported on Windows"),
]


@pytest.fixture(params=[False, True], ids=["workspace-disabled", "workspace-enabled"])
def workspaces_enabled(request, monkeypatch):
    """
    Run every test in this module with workspaces disabled and enabled to cover both code paths.
    """
    enabled = request.param
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true" if enabled else "false")
    if enabled:
        with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
            yield enabled
    else:
        yield enabled


@job(name="basic_job_fun", max_workers=1)
def basic_job_fun(x, y, sleep_secs=0):
    if sleep_secs > 0:
        time.sleep(sleep_secs)
    return x + y


def tracking_uri_job_fun():
    return mlflow.get_tracking_uri()


def test_job_runner_periodic_tasks_can_be_disabled(monkeypatch):
    monkeypatch.setenv(MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS.name, "false")
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, "sqlite:///mlflow.db")
    stop_event = threading.Event()
    with mock.patch("mlflow.server.jobs.utils._start_periodic_tasks_consumer_proc") as start:
        with _periodic_tasks_consumer_if_enabled(stop_event):
            assert not stop_event.is_set()

    start.assert_not_called()


@pytest.mark.parametrize("periodic_enabled", [True, False], ids=["periodic-on", "periodic-off"])
def test_basic_job(monkeypatch, tmp_path, db_uri, periodic_enabled):
    monkeypatch.setenv(MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS.name, str(periodic_enabled).lower())
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
        backend_store_uri=db_uri,
    ):
        submitted_job = submit_job(basic_job_fun, {"x": 3, "y": 4})
        wait_job_finalize(submitted_job.job_id)
        job = get_job(submitted_job.job_id)
        assert job.job_id == submitted_job.job_id
        assert job.job_name == "basic_job_fun"
        assert job.params == '{"x": 3, "y": 4}'
        assert job.timeout is None
        assert job.result == "7"
        assert job.parsed_result == 7
        assert job.status == JobStatus.SUCCEEDED
        assert job.retry_count == 0
        if not periodic_enabled:
            with _get_job_store().ManagedSessionMaker() as session:
                assert session.get(SqlSchedulerLease, PERIODIC_TASKS_LEASE_KEY) is None


@job(name="json_in_out_fun", max_workers=1)
def json_in_out_fun(data):
    x = data["x"]
    y = data["y"]
    return {"res": x + y}


def test_job_json_input_output(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.json_in_out_fun"],
        allowed_job_names=["json_in_out_fun"],
    ):
        submitted_job = submit_job(json_in_out_fun, {"data": {"x": 3, "y": 4}})
        wait_job_finalize(submitted_job.job_id)
        job = get_job(submitted_job.job_id)
        assert job.job_id == submitted_job.job_id
        assert job.job_name == "json_in_out_fun"
        assert job.params == '{"data": {"x": 3, "y": 4}}'
        assert job.result == '{"res": 7}'
        assert job.parsed_result == {"res": 7}
        assert job.status == JobStatus.SUCCEEDED
        assert job.retry_count == 0


@job(name="err_fun", max_workers=1)
def err_fun(data):
    raise RuntimeError()


def test_error_job(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.err_fun"],
        allowed_job_names=["err_fun"],
    ):
        submitted_job = submit_job(err_fun, {"data": None})
        wait_job_finalize(submitted_job.job_id)
        job = get_job(submitted_job.job_id)

        # check database record correctness.
        assert job.job_id == submitted_job.job_id
        assert job.job_name == "err_fun"
        assert job.params == '{"data": null}'
        assert job.result.startswith("RuntimeError()")
        assert job.error_message.startswith("RuntimeError()")
        assert job.status == JobStatus.FAILED
        assert job.retry_count == 0


def assert_job_result(job_id, expected_status, expected_result):
    job = get_job(job_id)
    assert job.status == expected_status
    assert job.parsed_result == expected_result


def test_job_resume_on_job_runner_restart(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
    ) as job_runner_proc:
        job1_id = submit_job(basic_job_fun, {"x": 3, "y": 4, "sleep_secs": 0}).job_id
        job2_id = submit_job(basic_job_fun, {"x": 5, "y": 6, "sleep_secs": 2}).job_id
        job3_id = submit_job(basic_job_fun, {"x": 7, "y": 8, "sleep_secs": 0}).job_id
        wait_job_finalize(job1_id)
        job_runner_proc.kill()
        job_runner_proc.wait()  # ensure the job runner process is killed.

        # assert that job1 has done, job2 is running, and job3 is pending.
        assert_job_result(job1_id, JobStatus.SUCCEEDED, 7)
        assert_job_result(job2_id, JobStatus.RUNNING, None)
        assert_job_result(job3_id, JobStatus.PENDING, None)

        # restart the job runner, and verify it resumes unfinished jobs (job2 and job3)
        with _launch_job_runner_for_test():
            wait_job_finalize(job2_id)
            wait_job_finalize(job3_id)
            # assert all jobs are done.
            assert_job_result(job1_id, JobStatus.SUCCEEDED, 7)
            assert_job_result(job2_id, JobStatus.SUCCEEDED, 11)
            assert_job_result(job3_id, JobStatus.SUCCEEDED, 15)


def test_job_resume_on_new_job_runner(monkeypatch, tmp_path):
    db_tmp_path = tmp_path / "db"
    db_tmp_path.mkdir()
    runner1_tmp_path = tmp_path / "runner1"
    runner1_tmp_path.mkdir()
    runner2_tmp_path = tmp_path / "runner2"
    runner2_tmp_path.mkdir()

    backend_store_uri = f"sqlite:///{db_tmp_path / 'mlflow.db'!s}"

    with _setup_job_runner(
        monkeypatch,
        runner1_tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
        backend_store_uri=backend_store_uri,
    ) as job_runner_proc:
        job1_id = submit_job(basic_job_fun, {"x": 3, "y": 4, "sleep_secs": 0}).job_id
        job2_id = submit_job(basic_job_fun, {"x": 5, "y": 6, "sleep_secs": 2}).job_id
        job3_id = submit_job(basic_job_fun, {"x": 7, "y": 8, "sleep_secs": 0}).job_id
        wait_job_finalize(job1_id)

        # assert that job1 has done, job2 is running, and job3 is pending.
        assert_job_result(job1_id, JobStatus.SUCCEEDED, 7)
        assert_job_result(job2_id, JobStatus.RUNNING, None)
        assert_job_result(job3_id, JobStatus.PENDING, None)

    # ensure the job runner process is killed.
    job_runner_proc.wait()

    with _setup_job_runner(
        monkeypatch,
        runner2_tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
        backend_store_uri=backend_store_uri,
    ):
        wait_job_finalize(job2_id)
        wait_job_finalize(job3_id)
        # assert all jobs are done.
        assert_job_result(job1_id, JobStatus.SUCCEEDED, 7)
        assert_job_result(job2_id, JobStatus.SUCCEEDED, 11)
        assert_job_result(job3_id, JobStatus.SUCCEEDED, 15)


@job(name="job_fun_parallelism2", max_workers=2)
def job_fun_parallelism2(x, y, sleep_secs=0):
    if sleep_secs > 0:
        time.sleep(sleep_secs)
    return x + y


@job(name="job_fun_parallelism3", max_workers=3)
def job_fun_parallelism3(x, y, sleep_secs=0):
    if sleep_secs > 0:
        time.sleep(sleep_secs)
    return x + y


def test_job_queue_parallelism(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=[
            "tests.server.jobs.test_jobs.job_fun_parallelism2",
            "tests.server.jobs.test_jobs.job_fun_parallelism3",
        ],
        allowed_job_names=["job_fun_parallelism2", "job_fun_parallelism3"],
    ):
        for x in range(4):
            submit_job(job_fun_parallelism2, {"x": x, "y": 1, "sleep_secs": 2})

        for x in range(6):
            submit_job(job_fun_parallelism3, {"x": x, "y": 1, "sleep_secs": 2})

        job_store = _get_job_store()
        p2_peak_parallelism = 0
        p3_peak_parallelism = 0

        deadline = time.time() + 60
        while time.time() < deadline:
            p2_parallelism = 0
            p3_parallelism = 0

            p2_succeeded_count = 0
            p3_succeeded_count = 0

            jobs = list(job_store.list_jobs())
            for job_info in jobs:
                if job_info.job_name == "job_fun_parallelism2":
                    if job_info.status == JobStatus.RUNNING:
                        p2_parallelism += 1
                    elif job_info.status == JobStatus.SUCCEEDED:
                        p2_succeeded_count += 1
                elif job_info.job_name == "job_fun_parallelism3":
                    if job_info.status == JobStatus.RUNNING:
                        p3_parallelism += 1
                    elif job_info.status == JobStatus.SUCCEEDED:
                        p3_succeeded_count += 1

            if p2_parallelism > p2_peak_parallelism:
                p2_peak_parallelism = p2_parallelism

            if p3_parallelism > p3_peak_parallelism:
                p3_peak_parallelism = p3_parallelism

            if p2_succeeded_count + p3_succeeded_count == 10:
                break
            time.sleep(1)
        else:
            assert False, "Submitted Jobs do not succeed within timeout."

        assert p2_peak_parallelism == 2
        assert p3_peak_parallelism == 3


@job(name="transient_err_fun_always_fail", max_workers=1)
def transient_err_fun_always_fail():
    raise TransientError(RuntimeError("test transient error."))


@job(name="transient_err_fun_fail_then_succeed", max_workers=1)
def transient_err_fun_fail_then_succeed(counter_file: str):
    counter_path = Path(counter_file)

    try:
        current = int(counter_path.read_text()) if counter_path.exists() else 0
    except (ValueError, FileNotFoundError):
        current = 0

    current += 1
    counter_path.write_text(str(current))

    if current >= 2:
        return 100
    raise TransientError(RuntimeError("test transient error."))


@job(
    name="transient_err_fun2_fail_then_succeed",
    max_workers=1,
    transient_error_classes=[TimeoutError],
)
def transient_err_fun2_fail_then_succeed(counter_file: str):
    counter_path = Path(counter_file)

    try:
        current = int(counter_path.read_text()) if counter_path.exists() else 0
    except (ValueError, FileNotFoundError):
        current = 0

    current += 1
    counter_path.write_text(str(current))

    if current >= 2:
        return 100
    raise TimeoutError("test transient timeout error.")


def test_job_retry_on_transient_error(monkeypatch, tmp_path):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY", "1")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "2")
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=[
            "tests.server.jobs.test_jobs.transient_err_fun_always_fail",
            "tests.server.jobs.test_jobs.transient_err_fun_fail_then_succeed",
            "tests.server.jobs.test_jobs.transient_err_fun2_fail_then_succeed",
        ],
        allowed_job_names=[
            "transient_err_fun_always_fail",
            "transient_err_fun_fail_then_succeed",
            "transient_err_fun2_fail_then_succeed",
        ],
    ):
        store = _get_job_store()

        # Test 1: Job that always fails should exhaust retries and fail
        job1_id = submit_job(transient_err_fun_always_fail, {}).job_id
        wait_job_finalize(job1_id)
        assert_job_result(job1_id, JobStatus.FAILED, "RuntimeError('test transient error.')")
        job1 = store.get_job(job1_id)
        assert job1.status == JobStatus.FAILED
        assert job1.result == "RuntimeError('test transient error.')"
        assert job1.error_message == "RuntimeError('test transient error.')"
        assert job1.retry_count == 2

        # Test 2: Job that fails once then succeeds should succeed with retry_count=1
        job2_counter = tmp_path / "job2_counter.txt"
        job2_id = submit_job(
            transient_err_fun_fail_then_succeed, {"counter_file": str(job2_counter)}
        ).job_id
        wait_job_finalize(job2_id)
        assert_job_result(job2_id, JobStatus.SUCCEEDED, 100)
        job2 = store.get_job(job2_id)
        assert job2.status == JobStatus.SUCCEEDED
        assert job2.result == "100"
        assert job2.error_message is None
        assert job2.retry_count == 1

        # Test 3: Same as test 2 but with custom transient_error_classes
        job3_counter = tmp_path / "job3_counter.txt"
        job3_id = submit_job(
            transient_err_fun2_fail_then_succeed, {"counter_file": str(job3_counter)}
        ).job_id
        wait_job_finalize(job3_id)
        assert_job_result(job3_id, JobStatus.SUCCEEDED, 100)
        job3 = store.get_job(job3_id)
        assert job3.status == JobStatus.SUCCEEDED
        assert job3.result == "100"
        assert job3.error_message is None
        assert job3.retry_count == 1


@pytest.mark.parametrize("managed", [False, True], ids=["legacy", "managed"])
def test_retry_exhaustion_clears_attempt_fields(monkeypatch, db_uri, managed):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "0")
    store = SqlAlchemyJobStore(db_uri)

    job = store.create_job("test_job", "{}", timeout=60)
    if managed:
        assert store.claim_executor_job(job.job_id, "claim", 60, 60) == JobUpdateStatus.APPLIED
        assert JobLockManager(store).acquire_exclusive_lock("key", job.job_id, claim_id="claim")
    else:
        assert store.claim_job(job.job_id, 60) == JobUpdateStatus.APPLIED

    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.status_message: "running",
            SqlJob.progress: {"completed": 1, "total": 2},
            SqlJob.progress_updated_at: int(time.time() * 1000),
            SqlJob.token_hash: "abc123",
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "1",
                    "workspace": None,
                    "permission": "EDIT",
                }
            ],
        })

    if managed:
        assert (
            store.finish_executor_job(
                job.job_id,
                "claim",
                JobStatus.FAILED,
                "retry exhausted",
                stopped=True,
                transient=True,
            )
            == JobUpdateStatus.APPLIED
        )
    else:
        assert store.retry_or_fail_job(job.job_id, "retry exhausted") is None

    updated_job = store.get_job(job.job_id)
    assert updated_job.status == JobStatus.FAILED
    assert updated_job.result == "retry exhausted"
    assert updated_job.error_message == "retry exhausted"
    assert updated_job.retry_count == 0
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None

    with store.ManagedSessionMaker() as session:
        sql_job = session.query(SqlJob).filter(SqlJob.id == job.job_id).one()
        assert sql_job.lease_expires_at is None
        assert sql_job.token_hash is None
        assert sql_job.scoped_permissions is None
        assert sql_job.claim_id is None
        assert sql_job.hard_timeout_at is None
        assert session.query(SqlJobLock).filter_by(job_id=job.job_id).one_or_none() is None


def test_retry_or_fail_job_rejects_needs_recovery_jobs(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "0")
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)
    assert store.reattach_job(job.job_id, lease_duration=30.0) == JobUpdateStatus.WRONG_STATE
    assert store.requeue_job(job.job_id) == JobUpdateStatus.WRONG_STATE
    assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED

    with pytest.raises(MlflowException, match="cannot fail \\(must be RUNNING\\)"):
        store.retry_or_fail_job(job.job_id, "retry exhausted")


def test_retry_or_fail_job_rejects_pending_jobs(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "0")
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")

    with pytest.raises(MlflowException, match="cannot fail \\(must be RUNNING\\)"):
        store.retry_or_fail_job(job.job_id, "retry exhausted")


def test_retry_or_fail_job_returns_incremented_retry_count(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "2")
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    retry_count = store.retry_or_fail_job(job.job_id, "retry me")

    assert retry_count == 1
    assert store.get_job(job.job_id).retry_count == 1


def test_transient_retry_backoff_seconds_is_exponential_and_capped(monkeypatch):
    from mlflow.store.jobs.sqlalchemy_store import _transient_retry_backoff_seconds

    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY", "10")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY", "60")

    assert _transient_retry_backoff_seconds(1) == 10  # 10 * 2**0
    assert _transient_retry_backoff_seconds(2) == 20  # 10 * 2**1
    assert _transient_retry_backoff_seconds(3) == 40  # 10 * 2**2
    assert _transient_retry_backoff_seconds(4) == 60  # 80 clamped to the max
    assert _transient_retry_backoff_seconds(10) == 60  # stays clamped


def test_retry_or_fail_job_stamps_future_next_attempt_at(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_MAX_RETRIES", "2")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_BASE_DELAY", "30")
    monkeypatch.setenv("MLFLOW_SERVER_JOB_TRANSIENT_ERROR_RETRY_MAX_DELAY", "60")
    store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'test.db'}")

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    before = int(time.time() * 1000)
    store.retry_or_fail_job(job.job_id, "temp")

    with store.ManagedSessionMaker() as session:
        sql_job = session.query(SqlJob).filter(SqlJob.id == job.job_id).one()
        # retry_count 1 -> 30s backoff, so the job is not claimable until ~30s from now.
        assert sql_job.next_attempt_at is not None
        assert sql_job.next_attempt_at >= before + 30_000


def test_claim_job_defers_until_next_attempt_at(tmp_path: Path):
    store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'test.db'}")
    job = store.create_job("test_job", "{}")

    future = int(time.time() * 1000) + 3_600_000
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.next_attempt_at: future
        })

    # A PENDING job whose next_attempt_at is in the future is withheld from claiming.
    assert store.claim_job(job.job_id, lease_duration=30.0) == JobUpdateStatus.WRONG_STATE
    assert store.get_job(job.job_id).status == JobStatus.PENDING

    # Once the deadline has passed, the same job is claimable.
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.next_attempt_at: int(time.time() * 1000) - 1_000
        })
    assert store.claim_job(job.job_id, lease_duration=30.0) == JobUpdateStatus.APPLIED
    assert store.get_job(job.job_id).status == JobStatus.RUNNING


def test_reset_job_clears_next_attempt_at(tmp_path: Path):
    store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'test.db'}")
    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    # Stamp a future deadline as a transient retry would, then reset the job back to PENDING.
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.next_attempt_at: int(time.time() * 1000) + 3_600_000
        })
    store.reset_job(job.job_id)

    with store.ManagedSessionMaker() as session:
        sql_job = session.query(SqlJob).filter(SqlJob.id == job.job_id).one()
        assert sql_job.next_attempt_at is None
    # A reset job carries no deadline, so it is immediately claimable.
    assert store.claim_job(job.job_id, lease_duration=30.0) == JobUpdateStatus.APPLIED


def test_claim_job_and_renew_lease(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")

    with pytest.raises(MlflowException, match="must be provided when renewing a job lease"):
        store.renew_job_lease(job.job_id, None)

    assert store.renew_job_lease(job.job_id, 30.0) == JobUpdateStatus.WRONG_STATE
    assert store.claim_job(job.job_id, lease_duration=5.0) == JobUpdateStatus.APPLIED
    assert store.claim_job(job.job_id, lease_duration=5.0) == JobUpdateStatus.WRONG_STATE

    claimed_job = store.get_job(job.job_id)
    assert claimed_job.status == JobStatus.RUNNING
    assert claimed_job.lease_expires_at is not None
    assert claimed_job.lease_expires_at > int(time.time() * 1000)

    first_lease_expiration = claimed_job.lease_expires_at
    assert store.renew_job_lease(job.job_id, 30.0) == JobUpdateStatus.APPLIED

    renewed_job = store.get_job(job.job_id)
    assert renewed_job.lease_expires_at is not None
    assert renewed_job.lease_expires_at > first_lease_expiration


def test_job_lease_uses_database_clock(db_uri, workspaces_enabled):
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(db_uri)
    job = store.create_job("test_job", "{}")

    def database_now():
        with store.ManagedSessionMaker() as session:
            return session.scalar(select(get_current_time_millis_expression(store.db_type)))

    with mock.patch.object(
        mlflow.store.jobs.sqlalchemy_store, "get_current_time_millis", return_value=1
    ) as runner_clock:
        for update_lease in (store.claim_job, store.renew_job_lease, store.reattach_job):
            if update_lease == store.reattach_job:
                assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED
            before = database_now()
            assert update_lease(job.job_id, lease_duration=30.0) == JobUpdateStatus.APPLIED
            expires_at = store.get_job(job.job_id).lease_expires_at
            assert before + 30_000 <= expires_at <= database_now() + 30_000
        runner_clock.assert_called()


def test_status_only_monitor_updates_match_a_reattached_job(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    original_monitor = SqlAlchemyJobStore(db_uri)
    job = store.create_job("test_job", "{}")
    assert original_monitor.claim_job(job.job_id, 30) == JobUpdateStatus.APPLIED
    assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED
    assert store.reattach_job(job.job_id, 30) == JobUpdateStatus.APPLIED

    # Characterize the gap: the original monitor can still renew and finalize the new claim.
    assert original_monitor.renew_job_lease(job.job_id, 30) == JobUpdateStatus.APPLIED
    original_monitor.report_job_result(job.job_id, JobStatus.SUCCEEDED, result="old monitor")
    assert store.get_job(job.job_id).result == "old monitor"


def test_job_lease_expiry_can_be_reused_on_reattachment(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("test_job", "{}")
    with mock.patch.object(
        mlflow.store.jobs.sqlalchemy_store,
        "get_current_time_millis_expression",
        return_value=select(1_000).scalar_subquery(),
    ) as clock:
        assert store.claim_job(job.job_id, 30) == JobUpdateStatus.APPLIED
        original_expiry = store.get_job(job.job_id).lease_expires_at
        assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED
        assert store.reattach_job(job.job_id, 30) == JobUpdateStatus.APPLIED
        clock.assert_called()

    assert store.get_job(job.job_id).lease_expires_at == original_expiry == 31_000


@pytest.mark.parametrize("stopped_in_time", [True, False])
def test_canceled_executor_claim_has_fixed_stop_window(db_uri, workspaces_enabled, stopped_in_time):
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(db_uri)
    job = store.create_job("test_job", "{}")
    now = 1_000
    with mock.patch.object(
        mlflow.store.jobs.sqlalchemy_store,
        "get_current_time_millis_expression",
        side_effect=lambda *args, **kwargs: select(now).scalar_subquery(),
    ) as clock:
        assert store.claim_executor_job(job.job_id, "original", 5, 60) == JobUpdateStatus.APPLIED
        now = 3_000
        assert store.cancel_job(job.job_id).last_update_time == now
        for now in (5_000, 7_000):
            assert store.renew_job_lease(job.job_id, 5, claim_id="original") == (
                JobUpdateStatus.APPLIED
            )
            updated = store.get_job(job.job_id)
            assert updated.lease_expires_at == 8_000
            assert updated.last_update_time == 3_000
            assert store.list_executor_jobs_for_recovery() == []

        if stopped_in_time:
            assert (
                store.finish_executor_job(job.job_id, "original", JobStatus.CANCELED, stopped=True)
                == JobUpdateStatus.APPLIED
            )
            assert store.get_job(job.job_id).lease_expires_at is None
        else:
            now = 8_000
            assert store.renew_job_lease(job.job_id, 5, claim_id="original") == (
                JobUpdateStatus.WRONG_STATE
            )
            [(candidate, previous_claim)] = store.list_executor_jobs_for_recovery()
            assert (candidate.job_id, previous_claim) == (job.job_id, "original")
            assert store.claim_executor_recovery(job.job_id, "original", "successor", 5) == (
                JobUpdateStatus.APPLIED
            )
        clock.assert_called()
    assert store.get_job(job.job_id).status == JobStatus.CANCELED


def test_lease_renewal_overwrites_the_claim_timestamp(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    job = store.create_job("test_job", "{}", timeout=60)
    target = "mlflow.store.jobs.sqlalchemy_store.get_current_time_millis"
    claimed_at = job.creation_time + 600_000
    renewed_at = claimed_at + 70_000

    with mock.patch(target, return_value=claimed_at) as clock:
        assert store.claim_job(job.job_id, 30) == JobUpdateStatus.APPLIED
        assert store.get_job(job.job_id).last_update_time == claimed_at
        clock.assert_called()
    with mock.patch(target, return_value=renewed_at) as clock:
        assert store.renew_job_lease(job.job_id, 30) == JobUpdateStatus.APPLIED
        clock.assert_called()

    renewed_job = store.get_job(job.job_id)
    assert renewed_job.creation_time == job.creation_time
    assert renewed_job.last_update_time == renewed_at


def test_claim_job_respects_workspace_isolation(tmp_path: Path, workspaces_enabled):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(backend_store_uri)

    if workspaces_enabled:
        with WorkspaceContext("workspace-b"):
            job = store.create_job("test_job", "{}")

        with pytest.raises(MlflowException, match=f"Job with ID {job.job_id} not found"):
            store.claim_job(job.job_id, lease_duration=5.0)

        with WorkspaceContext("workspace-b"):
            assert store.claim_job(job.job_id, lease_duration=5.0) == JobUpdateStatus.APPLIED
    else:
        job = store.create_job("test_job", "{}")
        assert store.claim_job(job.job_id, lease_duration=5.0) == JobUpdateStatus.APPLIED


def test_claim_job_is_atomic(tmp_path: Path, workspaces_enabled):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(backend_store_uri)

    job = store.create_job("test.function", '{"param": "value"}')
    assert job.status == JobStatus.PENDING

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=5, thread_name_prefix="test-concurrent-claims"
    ) as executor:
        futures = [executor.submit(store.claim_job, job.job_id, 5.0) for _ in range(5)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert results.count(JobUpdateStatus.APPLIED) == 1
    assert results.count(JobUpdateStatus.WRONG_STATE) == 4
    assert store.get_job(job.job_id).status == JobStatus.RUNNING


def test_lifecycle_transitions_raise_for_missing_job(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)
    missing_job_id = "missing-job-id"

    with pytest.raises(MlflowException, match=f"Job with ID {missing_job_id} not found"):
        store.claim_job(missing_job_id, lease_duration=5.0)

    with pytest.raises(MlflowException, match=f"Job with ID {missing_job_id} not found"):
        store.renew_job_lease(missing_job_id, 5.0)

    with pytest.raises(MlflowException, match=f"Job with ID {missing_job_id} not found"):
        store.mark_job_needs_recovery(missing_job_id)

    with pytest.raises(MlflowException, match=f"Job with ID {missing_job_id} not found"):
        store.reattach_job(missing_job_id, lease_duration=5.0)

    with pytest.raises(MlflowException, match=f"Job with ID {missing_job_id} not found"):
        store.requeue_job(missing_job_id)


def test_retry_job_clears_transient_fields(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.status_message: "running",
            SqlJob.progress: {"completed": 1, "total": 2},
            SqlJob.progress_updated_at: int(time.time() * 1000),
            SqlJob.token_hash: "abc123",
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "1",
                    "workspace": None,
                    "permission": "EDIT",
                }
            ],
        })

    retry_count = store.retry_job(job.job_id)
    assert retry_count == 1

    updated_job = store.get_job(job.job_id)
    assert updated_job.status == JobStatus.PENDING
    assert updated_job.retry_count == 1
    assert updated_job.result is None
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None
    assert updated_job.token_hash is None
    assert updated_job.scoped_permissions is None
    assert updated_job.lease_expires_at is None


def test_report_job_result_clears_transient_fields(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.status_message: "running",
            SqlJob.progress: {"completed": 1, "total": 2},
            SqlJob.progress_updated_at: int(time.time() * 1000),
            SqlJob.token_hash: "abc123",
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "1",
                    "workspace": None,
                    "permission": "EDIT",
                }
            ],
        })

    assert store.report_job_result(job.job_id, JobStatus.SUCCEEDED, result='{"ok": true}') is None

    with pytest.raises(MlflowException, match="already finalized"):
        store.report_job_result(job.job_id, JobStatus.SUCCEEDED, result='{"ok": true}')

    updated_job = store.get_job(job.job_id)
    assert updated_job.status == JobStatus.SUCCEEDED
    assert updated_job.parsed_result == {"ok": True}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None
    assert updated_job.token_hash is None
    assert updated_job.scoped_permissions is None
    assert updated_job.lease_expires_at is None


def test_recovery_transitions_preserve_and_clear_expected_fields(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.claim_job(job.job_id, lease_duration=30.0)

    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.status_message: "running",
            SqlJob.progress: {"phase": "scoring", "completed": 1, "total": 2, "unit": "trace"},
            SqlJob.progress_updated_at: int(time.time() * 1000),
            SqlJob.token_hash: "abc123",
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "1",
                    "workspace": None,
                    "permission": "EDIT",
                }
            ],
        })

    assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED

    recovery_job = store.get_job(job.job_id)
    assert recovery_job.status == JobStatus.NEEDS_RECOVERY
    assert recovery_job.lease_expires_at is None
    assert recovery_job.status_message == "running"
    assert recovery_job.progress == JobProgress(phase="scoring", completed=1, total=2, unit="trace")
    assert recovery_job.token_hash == "abc123"
    assert recovery_job.scoped_permissions == [
        JobScopedPermission(
            resource_type="experiment",
            resource_identifier="1",
            workspace=None,
            permission="EDIT",
        )
    ]

    assert store.reattach_job(job.job_id, lease_duration=30.0) == JobUpdateStatus.APPLIED
    running_job = store.get_job(job.job_id)
    assert running_job.status == JobStatus.RUNNING
    assert running_job.lease_expires_at is not None

    assert store.mark_job_needs_recovery(job.job_id) == JobUpdateStatus.APPLIED
    assert store.requeue_job(job.job_id) == JobUpdateStatus.APPLIED

    pending_job = store.get_job(job.job_id)
    assert pending_job.status == JobStatus.PENDING
    assert pending_job.result is None
    assert pending_job.status_message is None
    assert pending_job.progress is None
    assert pending_job.progress_updated_at is None
    assert pending_job.token_hash is None
    assert pending_job.scoped_permissions is None
    assert pending_job.lease_expires_at is None


def test_job_progress_hydrates_to_dataclass(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.progress: {
                "phase": "scoring",
                "completed": 2,
                "total": 5,
                "unit": "traces",
            }
        })

    updated_job = store.get_job(job.job_id)
    assert updated_job.progress == JobProgress(
        phase="scoring",
        completed=2,
        total=5,
        unit="traces",
    )


def test_job_progress_round_trips_to_proto():
    progress = JobProgress(phase="scoring", completed=2, total=5, unit="traces")

    proto = progress.to_proto()
    assert JobProgress.from_proto(proto) == progress


def test_job_progress_round_trips_empty_strings_to_proto():
    progress = JobProgress(phase="", unit="")

    proto = progress.to_proto()
    assert proto.HasField("phase")
    assert proto.HasField("unit")
    assert JobProgress.from_proto(proto) == progress


def test_job_api_response_keeps_null_progress_keys():
    job = Job(
        job_id="job-123",
        creation_time=1234567890000,
        job_name="test_job",
        params="{}",
        timeout=None,
        status=JobStatus.RUNNING,
        result=None,
        retry_count=0,
        last_update_time=1234567890000,
        progress=JobProgress(phase="scoring"),
    )

    response = JobApiResponse.from_job_entity(job).model_dump()
    assert response["progress"] == {
        "phase": "scoring",
        "completed": None,
        "total": None,
        "unit": None,
    }


def test_job_rejects_invalid_progress_type():
    with pytest.raises(MlflowException, match="`progress` must be a JobProgress, dict, or None"):
        Job(
            job_id="job-123",
            creation_time=1234567890000,
            job_name="test_job",
            params="{}",
            timeout=None,
            status=JobStatus.PENDING,
            result=None,
            retry_count=0,
            last_update_time=1234567890000,
            progress=["bad-payload"],
        )


def test_job_scoped_permissions_payload_hydrates_to_dataclass(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "2",
                    "workspace": "team-a",
                    "permission": "EDIT",
                },
                {
                    "resource_type": "gateway_endpoint",
                    "resource_identifier": "endpoint-1",
                    "workspace": "team-a",
                    "permission": "USE",
                },
            ]
        })

    updated_job = store.get_job(job.job_id)
    assert updated_job.scoped_permissions == [
        JobScopedPermission(
            resource_type="experiment",
            resource_identifier="2",
            workspace="team-a",
            permission="EDIT",
        ),
        JobScopedPermission(
            resource_type="gateway_endpoint",
            resource_identifier="endpoint-1",
            workspace="team-a",
            permission="USE",
        ),
    ]


def test_job_scoped_permissions_payload_defaults_permission_to_read(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.scoped_permissions: [
                {
                    "resource_type": "experiment",
                    "resource_identifier": "2",
                    "workspace": "team-a",
                }
            ]
        })

    updated_job = store.get_job(job.job_id)
    assert updated_job.scoped_permissions == [
        JobScopedPermission(
            resource_type="experiment",
            resource_identifier="2",
            workspace="team-a",
            permission="READ",
        )
    ]


def test_job_scoped_permissions_mixed_inputs_are_normalized():
    job = Job(
        job_id="job-123",
        creation_time=1234567890000,
        job_name="test_job",
        params="{}",
        timeout=None,
        status=JobStatus.PENDING,
        result=None,
        retry_count=0,
        last_update_time=1234567890000,
        scoped_permissions=[
            JobScopedPermission(
                resource_type="experiment",
                resource_identifier="2",
                workspace="team-a",
                permission="EDIT",
            ),
            {
                "resource_type": "gateway_endpoint",
                "resource_identifier": "endpoint-1",
                "workspace": "team-a",
                "permission": "USE",
            },
        ],
    )

    assert job.scoped_permissions == [
        JobScopedPermission(
            resource_type="experiment",
            resource_identifier="2",
            workspace="team-a",
            permission="EDIT",
        ),
        JobScopedPermission(
            resource_type="gateway_endpoint",
            resource_identifier="endpoint-1",
            workspace="team-a",
            permission="USE",
        ),
    ]


def test_job_rejects_invalid_scoped_permissions_entry():
    with pytest.raises(
        MlflowException,
        match="`scoped_permissions` entries must be JobScopedPermission or dict",
    ):
        Job(
            job_id="job-123",
            creation_time=1234567890000,
            job_name="test_job",
            params="{}",
            timeout=None,
            status=JobStatus.PENDING,
            result=None,
            retry_count=0,
            last_update_time=1234567890000,
            scoped_permissions=["bad-permission"],
        )


# `submit_job` API is designed to be called inside MLflow server handler,
# MLflow server handler might be executed in multiple MLflow server workers
# so that we need a test to cover the case that executes `submit_job` in
# multi-processes case.
def test_submit_jobs_from_multi_processes(monkeypatch, tmp_path):
    context = multiprocessing.get_context("spawn")
    with (
        _setup_job_runner(
            monkeypatch,
            tmp_path,
            supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
            allowed_job_names=["basic_job_fun"],
        ),
        context.Pool(2) as pool,
    ):
        job_id = submit_job(basic_job_fun, {"x": 1, "y": 1, "sleep_secs": 0}).job_id
        wait_job_finalize(job_id)

        async_res_list = [
            pool.apply_async(
                submit_job,
                args=(basic_job_fun,),
                kwds={"params": {"x": x, "y": 1, "sleep_secs": 2}},
            )
            for x in range(2)
        ]
        job_ids = [async_res.get().job_id for async_res in async_res_list]
        for job_id in job_ids:
            wait_job_finalize(job_id)
        for x in range(2):
            assert_job_result(job_ids[x], JobStatus.SUCCEEDED, x + 1)


@job(name="sleep_fun", max_workers=1)
def sleep_fun(sleep_secs, tmp_dir):
    (Path(tmp_dir) / "pid").write_text(str(os.getpid()))
    time.sleep(sleep_secs)


def test_job_timeout(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.sleep_fun"],
        allowed_job_names=["sleep_fun"],
    ):
        job_tmp_path = tmp_path / "job"
        job_tmp_path.mkdir()

        # warm up
        job_id = submit_job(sleep_fun, {"sleep_secs": 0, "tmp_dir": str(job_tmp_path)}).job_id
        wait_job_finalize(job_id)

        job_id = submit_job(
            sleep_fun, {"sleep_secs": 10, "tmp_dir": str(job_tmp_path)}, timeout=3
        ).job_id
        wait_job_finalize(job_id)
        pid = int((job_tmp_path / "pid").read_text())
        wait_for_process_exit(pid)

        assert_job_result(job_id, JobStatus.TIMEOUT, None)

        store = _get_job_store()
        job = store.get_job(job_id)

        # check database record correctness.
        assert job.job_id == job_id
        assert job.job_name == "sleep_fun"
        assert job.timeout == 3.0
        assert job.result is None
        assert job.error_message is None
        assert job.status == JobStatus.TIMEOUT
        assert job.retry_count == 0


def test_update_status_details_raises_specific_exception_for_terminal_job(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", "{}")
    store.fail_job(job.job_id, "boom")

    with pytest.raises(JobTerminalStateUpdateException, match="already finalized"):
        store.update_status_details(job.job_id, {"stage": "late-heartbeat"})

    assert store.get_job(job.job_id).status_details is None


def test_list_job_pagination(monkeypatch, tmp_path):
    monkeypatch.setattr(mlflow.store.jobs.sqlalchemy_store, "_LIST_JOB_PAGE_SIZE", 3)
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
    ):
        job_ids = [submit_job(basic_job_fun, {"x": x, "y": 4}).job_id for x in range(10)]

        listed_jobs = _get_job_store().list_jobs()
        assert [job.job_id for job in listed_jobs] == job_ids


def bad_job_function() -> None:
    return


def test_job_function_without_decorator(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.bad_job_function"],
        allowed_job_names=["bad_job_function"],
    ):
        with pytest.raises(
            MlflowException,
            match="The job function tests.server.jobs.test_jobs.bad_job_function is not decorated",
        ):
            submit_job(bad_job_function, params={})


@job(name="job_use_process", max_workers=1)
def job_use_process(tmp_dir):
    (Path(tmp_dir) / str(os.getpid())).write_text("")


def test_job_use_process(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.job_use_process"],
        allowed_job_names=["job_use_process"],
    ):
        job_tmp_path = tmp_path / "job"
        job_tmp_path.mkdir()

        job_id1 = submit_job(job_use_process, {"tmp_dir": str(job_tmp_path)}).job_id
        job_id2 = submit_job(job_use_process, {"tmp_dir": str(job_tmp_path)}).job_id
        wait_job_finalize(job_id1)
        wait_job_finalize(job_id2)
        assert len(os.listdir(str(job_tmp_path))) == 2


def test_submit_job_bad_call(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.basic_job_fun"],
        allowed_job_names=["basic_job_fun"],
    ):
        with pytest.raises(
            MlflowException,
            match="When calling 'submit_job', the 'params' argument must be a dict.",
        ):
            submit_job(basic_job_fun, params=None)


@job(
    name="python_env_checker",
    max_workers=1,
    python_version="3.11.9",
    pip_requirements=["openai==1.108.2", "pytest<9"],
)
def check_python_env_fn():
    import openai

    from mlflow.server.jobs.utils import (
        MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR,
        MLFLOW_SERVER_JOB_NAME_ENV_VAR,
    )
    from mlflow.utils import PYTHON_VERSION

    assert PYTHON_VERSION == "3.11.9"
    assert openai.__version__ == "1.108.2"

    assert os.environ.get(MLFLOW_SERVER_JOB_NAME_ENV_VAR) == "python_env_checker"
    assert (
        os.environ.get(MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR)
        == "tests.server.jobs.test_jobs.check_python_env_fn"
    )


def test_job_with_python_env(monkeypatch, tmp_path):
    monkeypatch.delenv("PIP_CONSTRAINT", raising=False)
    monkeypatch.delenv("UV_CONSTRAINT", raising=False)
    monkeypatch.setenv("MLFLOW_HOME", _get_mlflow_repo_home())
    monkeypatch.setenv(MLFLOW_ENV_ROOT.name, str(tmp_path / "envs"))

    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.check_python_env_fn"],
        allowed_job_names=["python_env_checker"],
    ):
        job_id = submit_job(check_python_env_fn, params={}).job_id
        wait_job_finalize(job_id, timeout=600)
        job = get_job(job_id)
        assert job.status == JobStatus.SUCCEEDED


def test_start_job_is_atomic(tmp_path: Path, workspaces_enabled):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(backend_store_uri)

    job = store.create_job("test.function", '{"param": "value"}')
    assert job.status == JobStatus.PENDING

    results = []

    def try_start_job() -> str:
        try:
            store.start_job(job.job_id)
            return "success"
        except MlflowException:
            return "failed"

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=5, thread_name_prefix="test-concurrent-jobs"
    ) as executor:
        futures = [executor.submit(try_start_job) for _ in range(5)]
        results = [f.result() for f in concurrent.futures.as_completed(futures)]

    assert results.count("success") == 1
    assert results.count("failed") == 4

    final_job = store.get_job(job.job_id)
    assert final_job.status == JobStatus.RUNNING


def test_exec_job_fails_job_on_unexpected_error(tmp_path: Path, workspaces_enabled):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(backend_store_uri)
    handlers._job_store = store

    try:
        # "no_such_job" is not in _job_name_to_fn_fullname_map, so
        # get_job_fn_fullname() raises after start_job() transitions the job to RUNNING.
        job = store.create_job("no_such_job", "{}")
        workspace = job.workspace

        with pytest.raises(MlflowException, match="Invalid job name"):
            _exec_job(job.job_id, workspace, "no_such_job", {}, None)

        # The job must be FAILED, not stuck in RUNNING
        assert store.get_job(job.job_id).status == JobStatus.FAILED
    finally:
        handlers._job_store.engine.dispose()
        handlers._job_store = None


def test_cancel_job(monkeypatch, tmp_path: Path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.sleep_fun"],
        allowed_job_names=["sleep_fun"],
    ):
        job_tmp_path = tmp_path / "job"
        job_tmp_path.mkdir()

        job_id = submit_job(sleep_fun, {"sleep_secs": 120, "tmp_dir": str(job_tmp_path)}).job_id

        while not (job_tmp_path / "pid").exists():
            time.sleep(1)  # wait for job process starting

        cancel_job(job_id)

        pid = int((job_tmp_path / "pid").read_text())
        wait_for_process_exit(pid, timeout=10)

        assert get_job(job_id).status == JobStatus.CANCELED


def test_delete_jobs_only_deletes_finalized(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    pending_job = store.create_job("pending_job", "{}")
    assert pending_job.status == JobStatus.PENDING

    running_job = store.create_job("running_job", "{}")
    store.start_job(running_job.job_id)
    running_job = store.get_job(running_job.job_id)
    assert running_job.status == JobStatus.RUNNING

    succeeded_job = store.create_job("succeeded_job", "{}")
    store.start_job(succeeded_job.job_id)
    store.finish_job(succeeded_job.job_id, "result")
    succeeded_job = store.get_job(succeeded_job.job_id)
    assert succeeded_job.status == JobStatus.SUCCEEDED

    failed_job = store.create_job("failed_job", "{}")
    store.start_job(failed_job.job_id)
    store.fail_job(failed_job.job_id, "error")
    failed_job = store.get_job(failed_job.job_id)
    assert failed_job.status == JobStatus.FAILED

    timeout_job = store.create_job("timeout_job", "{}")
    store.start_job(timeout_job.job_id)
    store.mark_job_timed_out(timeout_job.job_id)
    timeout_job = store.get_job(timeout_job.job_id)
    assert timeout_job.status == JobStatus.TIMEOUT
    assert timeout_job.error_message is None

    canceled_job = store.create_job("canceled_job", "{}")
    store.cancel_job(canceled_job.job_id)
    canceled_job = store.get_job(canceled_job.job_id)
    assert canceled_job.status == JobStatus.CANCELED

    needs_recovery_job = store.create_job("needs_recovery_job", "{}")
    store.start_job(needs_recovery_job.job_id)
    with store.ManagedSessionMaker(read_only=False) as session:
        session.query(SqlJob).filter(SqlJob.id == needs_recovery_job.job_id).update({
            SqlJob.status: JobStatus.NEEDS_RECOVERY.to_int(),
            SqlJob.last_update_time: int(time.time() * 1000),
        })
    needs_recovery_job = store.get_job(needs_recovery_job.job_id)
    assert needs_recovery_job.status == JobStatus.NEEDS_RECOVERY

    deleted_ids = store.delete_jobs()

    # Should only delete finalized jobs
    assert len(deleted_ids) == 4
    assert succeeded_job.job_id in deleted_ids
    assert failed_job.job_id in deleted_ids
    assert timeout_job.job_id in deleted_ids
    assert canceled_job.job_id in deleted_ids

    # Non-finalized jobs should still exist
    assert store.get_job(pending_job.job_id).status == JobStatus.PENDING
    assert store.get_job(running_job.job_id).status == JobStatus.RUNNING
    assert store.get_job(needs_recovery_job.job_id).status == JobStatus.NEEDS_RECOVERY

    # Finalized jobs should be deleted
    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(succeeded_job.job_id)
    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(failed_job.job_id)
    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(timeout_job.job_id)
    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(canceled_job.job_id)


def test_delete_jobs_with_job_ids_filter(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job1 = store.create_job("job1", "{}")
    store.start_job(job1.job_id)
    store.finish_job(job1.job_id, "result")

    job2 = store.create_job("job2", "{}")
    store.start_job(job2.job_id)
    store.finish_job(job2.job_id, "result")

    job3 = store.create_job("job3", "{}")
    store.start_job(job3.job_id)
    store.finish_job(job3.job_id, "result")

    deleted_ids = store.delete_jobs(job_ids=[job1.job_id, job2.job_id])

    assert len(deleted_ids) == 2
    assert job1.job_id in deleted_ids
    assert job2.job_id in deleted_ids

    assert store.get_job(job3.job_id).status == JobStatus.SUCCEEDED

    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(job1.job_id)
    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(job2.job_id)


def test_delete_jobs_skips_non_finalized_even_with_job_ids(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    pending_job = store.create_job("pending_job", "{}")
    assert pending_job.status == JobStatus.PENDING

    succeeded_job = store.create_job("succeeded_job", "{}")
    store.start_job(succeeded_job.job_id)
    store.finish_job(succeeded_job.job_id, "result")
    assert store.get_job(succeeded_job.job_id).status == JobStatus.SUCCEEDED

    deleted_ids = store.delete_jobs(job_ids=[pending_job.job_id, succeeded_job.job_id])

    assert len(deleted_ids) == 1
    assert succeeded_job.job_id in deleted_ids

    assert store.get_job(pending_job.job_id).status == JobStatus.PENDING

    with pytest.raises(MlflowException, match=r"Job .+ not found"):
        store.get_job(succeeded_job.job_id)


@job(name="env_var_reader_fun", max_workers=1)
def env_var_reader_fun(env_var_name: str):
    return os.environ.get(env_var_name)


@job(name="multiple_env_vars_fun", max_workers=1)
def multiple_env_vars_fun(env_var_names: list[str]):
    return {name: os.environ.get(name) for name in env_var_names}


@job(name="exclusive_sleep_fun", max_workers=2, exclusive=True)
def exclusive_sleep_fun(sleep_secs: int, experiment_id: str, tmp_dir: str):
    pid_file = Path(tmp_dir) / f"pid_{experiment_id}"
    pid_file.write_text(str(os.getpid()))
    time.sleep(sleep_secs)
    return experiment_id


def test_exclusive_job_skips_duplicate(monkeypatch, tmp_path: Path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.exclusive_sleep_fun"],
        allowed_job_names=["exclusive_sleep_fun"],
    ):
        job_tmp_path = tmp_path / "job"
        job_tmp_path.mkdir()

        params = {"sleep_secs": 2, "experiment_id": "exp1", "tmp_dir": str(job_tmp_path)}

        job1_id = submit_job(exclusive_sleep_fun, params).job_id
        job2_id = submit_job(exclusive_sleep_fun, params).job_id

        wait_job_finalize(job1_id)
        wait_job_finalize(job2_id)

        job1 = get_job(job1_id)
        job2 = get_job(job2_id)

        # One job succeeds, the other is canceled (skipped due to exclusive lock)
        statuses = {job1.status, job2.status}
        assert JobStatus.SUCCEEDED in statuses
        assert JobStatus.CANCELED in statuses


def test_exclusive_job_allows_different_params(monkeypatch, tmp_path: Path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.exclusive_sleep_fun"],
        allowed_job_names=["exclusive_sleep_fun"],
    ):
        job_tmp_path = tmp_path / "job"
        job_tmp_path.mkdir()

        job1_id = submit_job(
            exclusive_sleep_fun,
            {"sleep_secs": 2, "experiment_id": "exp1", "tmp_dir": str(job_tmp_path)},
        ).job_id
        job2_id = submit_job(
            exclusive_sleep_fun,
            {"sleep_secs": 2, "experiment_id": "exp2", "tmp_dir": str(job_tmp_path)},
        ).job_id

        wait_job_finalize(job1_id)
        wait_job_finalize(job2_id)

        # Both jobs should succeed since they have different params
        assert get_job(job1_id).status == JobStatus.SUCCEEDED
        assert get_job(job2_id).status == JobStatus.SUCCEEDED


def test_submit_job_with_extra_envs(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.multiple_env_vars_fun"],
        allowed_job_names=["multiple_env_vars_fun"],
    ):
        job_id = submit_job(
            multiple_env_vars_fun,
            {"env_var_names": ["VAR1", "VAR2", "VAR3"]},
            extra_envs={"VAR1": "value1", "VAR2": "value2", "VAR3": "value3"},
        ).job_id
        wait_job_finalize(job_id)

        job = get_job(job_id)
        assert job.status == JobStatus.SUCCEEDED
        assert job.parsed_result == {"VAR1": "value1", "VAR2": "value2", "VAR3": "value3"}
    for name in ["VAR1", "VAR2", "VAR3"]:
        assert os.environ.get(name) is None


def test_submit_job_without_extra_envs(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.env_var_reader_fun"],
        allowed_job_names=["env_var_reader_fun"],
    ):
        job_id = submit_job(
            env_var_reader_fun,
            {"env_var_name": "NONEXISTENT_VAR"},
        ).job_id
        wait_job_finalize(job_id)

        job = get_job(job_id)
        assert job.status == JobStatus.SUCCEEDED
        assert job.parsed_result is None


@job(name="workspace_env_checker", max_workers=1)
def workspace_env_checker():
    return MLFLOW_WORKSPACE.get()


def test_submit_job_workspace_propagation(monkeypatch, tmp_path, workspaces_enabled):
    expected_workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None

    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["tests.server.jobs.test_jobs.workspace_env_checker"],
        allowed_job_names=["workspace_env_checker"],
    ):
        submitted_job = submit_job(workspace_env_checker, {})
        wait_job_finalize(submitted_job.job_id)

        job = get_job(submitted_job.job_id)
        assert job.status == JobStatus.SUCCEEDED
        assert job.parsed_result == expected_workspace


def test_reenqueued_jobs_respect_workspace_disabled(monkeypatch, db_uri):
    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "true")
    with WorkspaceContext(DEFAULT_WORKSPACE_NAME):
        job_store = SqlAlchemyJobStore(db_uri)
        job_store.create_job("basic_job_fun", '{"x": 1, "y": 2}', None)

    monkeypatch.setenv(MLFLOW_ENABLE_WORKSPACES.name, "false")

    with (
        mock.patch("mlflow.server.handlers._get_job_store", return_value=job_store),
        mock.patch(
            "mlflow.server.jobs.utils.get_job_fn_fullname",
            return_value="tests.server.jobs.test_jobs.basic_job_fun",
        ),
        mock.patch("mlflow.server.jobs.utils._load_function", return_value=basic_job_fun),
        mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance") as mock_huey,
    ):
        mock_submit = mock.Mock()
        mock_huey.return_value.submit_task = mock_submit

        _enqueue_unfinished_jobs(int(time.time() * 1000))

        mock_submit.assert_called_once()
        _, workspace, *_ = mock_submit.call_args[0]
        assert workspace is None


def test_reenqueued_needs_recovery_jobs_are_reset_and_resubmitted(monkeypatch, db_uri):
    job_store = SqlAlchemyJobStore(db_uri)
    job = job_store.create_job("basic_job_fun", '{"x": 1, "y": 2}', None)
    job_store.start_job(job.job_id)

    with job_store.ManagedSessionMaker() as session:
        session.query(SqlJob).filter(SqlJob.id == job.job_id).update({
            SqlJob.status: JobStatus.NEEDS_RECOVERY.to_int()
        })

    with (
        mock.patch("mlflow.server.handlers._get_job_store", return_value=job_store),
        mock.patch(
            "mlflow.server.jobs.utils.get_job_fn_fullname",
            return_value="tests.server.jobs.test_jobs.basic_job_fun",
        ),
        mock.patch("mlflow.server.jobs.utils._load_function", return_value=basic_job_fun),
        mock.patch("mlflow.server.jobs.utils._get_or_init_huey_instance") as mock_huey,
    ):
        mock_submit = mock.Mock()
        mock_huey.return_value.submit_task = mock_submit

        _enqueue_unfinished_jobs(int(time.time() * 1000))

    mock_submit.assert_called_once()
    assert job_store.get_job(job.job_id).status == JobStatus.PENDING


def test_update_status_details(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    assert job.status_details is None

    store.update_status_details(job.job_id, {"stage": "preprocessing"})
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_details == {"stage": "preprocessing"}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None

    store.update_status_details(job.job_id, {"stage": "processing", "progress": "50%"})
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_details == {"stage": "processing", "progress": "50%"}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None


def test_update_status_details_rejects_finalized_job(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.start_job(job.job_id)
    store.finish_job(job.job_id, "done")

    with pytest.raises(MlflowException, match="already finalized"):
        store.update_status_details(job.job_id, {"stage": "should-fail"})


def test_update_job_progress(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')

    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_message == "Processing traces"
    assert updated_job.progress == JobProgress(
        phase="scoring", completed=42, total=100, unit="traces"
    )
    assert updated_job.progress_updated_at is not None


def test_update_job_progress_preserves_omitted_fields(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    first_updated_at = store.get_job(job.job_id).progress_updated_at

    store.update_job_progress(job.job_id, message="Uploading artifacts")
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_message == "Uploading artifacts"
    assert updated_job.progress == JobProgress(
        phase="scoring", completed=42, total=100, unit="traces"
    )
    assert updated_job.progress_updated_at is not None
    assert updated_job.progress_updated_at >= first_updated_at


def test_update_job_progress_ignores_none_message_updates(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    first_updated_at = store.get_job(job.job_id).progress_updated_at

    store.update_job_progress(
        job.job_id,
        message=None,
        progress=JobProgress(phase="uploading", completed=1, total=2, unit="artifacts"),
    )
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_message == "Processing traces"
    assert updated_job.progress == JobProgress(
        phase="uploading", completed=1, total=2, unit="artifacts"
    )
    assert updated_job.progress_updated_at is not None
    assert updated_job.progress_updated_at >= first_updated_at


def test_update_job_progress_refreshes_timestamp_for_same_heartbeat(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    first_updated_at = store.get_job(job.job_id).progress_updated_at

    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    updated_job = store.get_job(job.job_id)
    assert updated_job.progress_updated_at is not None
    assert updated_job.progress_updated_at >= first_updated_at


def test_update_job_progress_with_no_fields_is_noop(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.update_job_progress(
        job.job_id,
        message="Processing traces",
        progress=JobProgress(phase="scoring", completed=42, total=100, unit="traces"),
    )
    first_job = store.get_job(job.job_id)

    store.update_job_progress(job.job_id)
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_message == first_job.status_message
    assert updated_job.progress == first_job.progress
    assert updated_job.progress_updated_at == first_job.progress_updated_at


def test_update_job_progress_rejects_finalized_job(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')
    store.start_job(job.job_id)
    store.finish_job(job.job_id, "done")

    with pytest.raises(MlflowException, match="already finalized"):
        store.update_job_progress(job.job_id, message="should-fail")

    updated_job = store.get_job(job.job_id)
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None


def test_delete_jobs_cascades_job_locks(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("finished_job", "{}")
    store.start_job(job.job_id)
    store.finish_job(job.job_id, "result")

    with store.ManagedSessionMaker(read_only=False) as session:
        session.add(
            SqlJobLock(
                lock_key="finished_job:1234",
                job_id=job.job_id,
                acquired_at=int(time.time() * 1000),
            )
        )

    deleted_ids = store.delete_jobs(job_ids=[job.job_id])
    assert deleted_ids == [job.job_id]

    with store.ManagedSessionMaker() as session:
        remaining_locks = session.query(SqlJobLock).filter(SqlJobLock.job_id == job.job_id).count()
        assert remaining_locks == 0


def test_finalized_jobs_cannot_be_retransitioned(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("finished_job", "{}")
    store.start_job(job.job_id)
    store.finish_job(job.job_id, "result")

    with pytest.raises(MlflowException, match="already finalized"):
        store.cancel_job(job.job_id)


def test_update_status_details_merges_with_existing(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    job = store.create_job("test_job", '{"param": "value"}')

    store.update_status_details(job.job_id, {"stage": "preprocessing", "step": "1"})
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_details == {"stage": "preprocessing", "step": "1"}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None

    store.update_status_details(job.job_id, {"stage": "processing", "progress": "50%"})
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_details == {"stage": "processing", "step": "1", "progress": "50%"}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None

    store.update_status_details(job.job_id, {"progress": "100%"})
    updated_job = store.get_job(job.job_id)
    assert updated_job.status_details == {"stage": "processing", "step": "1", "progress": "100%"}
    assert updated_job.status_message is None
    assert updated_job.progress is None
    assert updated_job.progress_updated_at is None


def test_update_status_details_on_nonexistent_job(tmp_path: Path):
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store = SqlAlchemyJobStore(backend_store_uri)

    with pytest.raises(MlflowException, match="Job .+ not found"):
        store.update_status_details("nonexistent-job-id", {"stage": "test"})


def test_exit_when_orphaned_exits_when_parent_pid_changes():
    with (
        mock.patch.dict(
            "mlflow.server.jobs.utils.os.environ",
            {MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR: "123"},
            clear=False,
        ),
        mock.patch("mlflow.server.jobs.utils.os.getppid", side_effect=[123, 123, 456]),
        mock.patch("mlflow.server.jobs.utils.time.sleep"),
        # Neutralize the process-group kill so it cannot signal the test runner.
        mock.patch("mlflow.server.jobs.utils.os.killpg"),
        mock.patch("mlflow.server.jobs.utils.os._exit", side_effect=SystemExit(1)) as mock_exit,
        pytest.raises(SystemExit, match="1"),
    ):
        _exit_when_orphaned(poll_interval=0)

    mock_exit.assert_called_once_with(1)


def test_exit_when_orphaned_exits_when_already_orphaned():
    with (
        mock.patch.dict(
            "mlflow.server.jobs.utils.os.environ",
            {MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR: "123"},
            clear=False,
        ),
        mock.patch("mlflow.server.jobs.utils.os.getppid", return_value=1),
        # Neutralize the process-group kill so it cannot signal the test runner.
        mock.patch("mlflow.server.jobs.utils.os.killpg"),
        mock.patch("mlflow.server.jobs.utils.os._exit", side_effect=SystemExit(1)) as mock_exit,
        pytest.raises(SystemExit, match="1"),
    ):
        _exit_when_orphaned(poll_interval=0)

    mock_exit.assert_called_once_with(1)


def test_exit_when_orphaned_does_not_exit_when_server_runs_as_pid_one():
    # When the original parent legitimately runs as PID 1 (e.g. the MLflow server
    # as a container's init process), a healthy child also observes getppid()==1,
    # so the watcher must not treat that as orphaning and kill the process group.
    class _StopLoop(Exception):
        pass

    with (
        mock.patch.dict(
            "mlflow.server.jobs.utils.os.environ",
            {MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR: "1"},
            clear=False,
        ),
        mock.patch("mlflow.server.jobs.utils.os.getppid", return_value=1),
        mock.patch("mlflow.server.jobs.utils.time.sleep", side_effect=_StopLoop("stop loop")),
        mock.patch("mlflow.server.jobs.utils.os.killpg") as mock_killpg,
        mock.patch("mlflow.server.jobs.utils.os._exit") as mock_exit,
        pytest.raises(_StopLoop, match="stop loop"),
    ):
        _exit_when_orphaned(poll_interval=0)

    mock_exit.assert_not_called()
    mock_killpg.assert_not_called()


def test_exit_when_orphaned_ignores_invalid_parent_pid_env():
    with (
        mock.patch.dict(
            "mlflow.server.jobs.utils.os.environ",
            {MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR: "not-a-pid"},
            clear=False,
        ),
        mock.patch("mlflow.server.jobs.utils.os.getppid", side_effect=[123, 123, 456]),
        mock.patch("mlflow.server.jobs.utils.time.sleep"),
        # Neutralize the process-group kill so it cannot signal the test runner.
        mock.patch("mlflow.server.jobs.utils.os.killpg"),
        mock.patch("mlflow.server.jobs.utils.os._exit", side_effect=SystemExit(1)) as mock_exit,
        pytest.raises(SystemExit, match="1"),
    ):
        _exit_when_orphaned(poll_interval=0)

    mock_exit.assert_called_once_with(1)


def test_start_huey_consumer_proc_passes_original_parent_pid():
    with (
        mock.patch("mlflow.server.jobs.utils.os.getpid", return_value=321),
        mock.patch("mlflow.utils.process._exec_cmd") as mock_exec_cmd,
    ):
        _start_huey_consumer_proc("basic_job_fun", 3)

    assert mock_exec_cmd.call_count == 1
    assert mock_exec_cmd.call_args.kwargs["extra_env"][MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR] == "321"


def test_exec_job_in_subproc_passes_original_parent_pid(tmp_path: Path):
    mock_job_store = mock.Mock()
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps({"succeeded": True, "result": "3", "is_transient_error": None, "error": None})
    )
    mock_popen = mock.MagicMock()
    mock_popen.__enter__.return_value = mock_popen
    mock_popen.__exit__.return_value = False
    mock_popen.poll.return_value = 0
    mock_popen.returncode = 0

    with (
        mock.patch("mlflow.server.jobs.utils.os.getpid", return_value=654),
        mock.patch("mlflow.server.jobs.utils.subprocess.Popen", return_value=mock_popen) as popen,
    ):
        job_result = _exec_job_in_subproc(
            function_fullname="tests.server.jobs.test_jobs.basic_job_fun",
            params={"x": 1, "y": 2},
            python_env=None,
            transient_error_classes=None,
            timeout=None,
            tmpdir=str(tmp_path),
            job_store=mock_job_store,
            job_id="job-1",
            job_name="basic_job_fun",
            workspace=None,
        )

    assert job_result is not None
    assert job_result.succeeded is True
    assert job_result.result == "3"
    assert popen.call_args.kwargs["env"][MLFLOW_ORIGINAL_PARENT_PID_ENV_VAR] == "654"


def test_exec_job_in_subproc_runs_prepared_setup_commands(tmp_path: Path):
    result_path = tmp_path / "result.json"
    result_path.write_text(
        json.dumps({"succeeded": True, "result": "3", "is_transient_error": None, "error": None})
    )
    setup_command = _PreparedJobSetupCommand(
        command=["uv", "venv", "/tmp/job-env"],
        cwd=str(tmp_path),
        extra_env={"UV_TEST": "true"},
    )
    prepared_subprocess = _PreparedJobSubprocess(
        command=["python", "-m", "mlflow.server.jobs._job_subproc_entry"],
        env={},
        result_path=str(result_path),
        setup_commands=(setup_command,),
    )
    mock_popen = mock.MagicMock()
    mock_popen.__enter__.return_value = mock_popen
    mock_popen.__exit__.return_value = False
    mock_popen.poll.return_value = 0
    mock_popen.returncode = 0

    with (
        mock.patch(
            "mlflow.server.jobs.utils._prepare_job_subprocess",
            return_value=prepared_subprocess,
        ),
        mock.patch("mlflow.server.jobs.utils._exec_cmd") as exec_cmd,
        mock.patch("mlflow.server.jobs.utils.subprocess.Popen", return_value=mock_popen),
    ):
        result = _exec_job_in_subproc(
            function_fullname="tests.server.jobs.test_jobs.basic_job_fun",
            params={"x": 1, "y": 2},
            python_env=None,
            transient_error_classes=None,
            timeout=None,
            tmpdir=str(tmp_path),
            job_store=mock.Mock(),
            job_id="job-1",
            job_name="basic_job_fun",
            workspace=None,
        )

    assert result.succeeded is True
    exec_cmd.assert_called_once_with(
        setup_command.command,
        cwd=setup_command.cwd,
        extra_env=setup_command.extra_env,
        capture_output=False,
    )


def test_prepare_job_subprocess_clears_inherited_workspace(monkeypatch, tmp_path: Path):
    monkeypatch.setenv(MLFLOW_WORKSPACE.name, "inherited-workspace")

    prepared_subprocess = _prepare_job_subprocess(
        function_fullname="tests.server.jobs.test_jobs.basic_job_fun",
        params={"x": 1, "y": 2},
        python_env=None,
        transient_error_classes=None,
        tmpdir=str(tmp_path),
        job_id="job-1",
        job_name="basic_job_fun",
        workspace=None,
    )

    assert MLFLOW_WORKSPACE.name not in prepared_subprocess.env


def test_prepare_job_subprocess_removes_extra_envs_set_to_none(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("INHERITED_API_KEY", "server-key")
    monkeypatch.setenv("KEPT_VAR", "kept")

    prepared_subprocess = _prepare_job_subprocess(
        function_fullname="tests.server.jobs.test_jobs.basic_job_fun",
        params={"x": 1, "y": 2},
        python_env=None,
        transient_error_classes=None,
        tmpdir=str(tmp_path),
        job_id="job-1",
        job_name="basic_job_fun",
        workspace=None,
        extra_envs={"INHERITED_API_KEY": None, "ABSENT_VAR": None, "NEW_VAR": "new"},
    )

    assert "INHERITED_API_KEY" not in prepared_subprocess.env
    assert "ABSENT_VAR" not in prepared_subprocess.env
    assert prepared_subprocess.env["NEW_VAR"] == "new"
    assert prepared_subprocess.env["KEPT_VAR"] == "kept"


def test_subproc_entry_telemetry(tmp_path, monkeypatch):
    result_path = str(tmp_path / "result.json")
    transient_error_path = tmp_path / "transient_errors.txt"
    transient_error_path.write_text("")
    monkeypatch.setenv(
        MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR,
        "tests.server.jobs.test_jobs.basic_job_fun",
    )
    monkeypatch.setenv(MLFLOW_SERVER_JOB_PARAMS_ENV_VAR, json.dumps({"x": 1, "y": 2}))
    monkeypatch.setenv(MLFLOW_SERVER_JOB_RESULT_DUMP_PATH_ENV_VAR, result_path)
    monkeypatch.setenv(
        MLFLOW_SERVER_JOB_TRANSIENT_ERROR_CLASSES_PATH_ENV_VAR, str(transient_error_path)
    )

    mock_client = mock.Mock()
    with (
        mock.patch(
            "mlflow.server.jobs._job_subproc_entry.set_telemetry_client"
        ) as mock_set_telemetry,
        mock.patch(
            "mlflow.server.jobs._job_subproc_entry.get_telemetry_client",
            return_value=mock_client,
        ),
        mock.patch("mlflow.server.jobs._job_subproc_entry._exit_when_orphaned"),
    ):
        _main()

    mock_set_telemetry.assert_called_once()
    mock_client.flush.assert_called_once()


def test_create_job_records_creator(tmp_path: Path, workspaces_enabled):
    # creator round-trips through both stores; optional when unauthenticated.
    backend_store_uri = f"sqlite:///{tmp_path / 'test.db'}"
    store_cls = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_cls(backend_store_uri)

    job = store.create_job("test.function", "{}", creator="alice")
    assert job.creator == "alice"
    assert store.get_job(job.job_id).creator == "alice"

    # creator is optional (job created without authentication)
    anon = store.create_job("test.function", "{}")
    assert anon.creator is None
    assert store.get_job(anon.job_id).creator is None


def test_create_job_persists_executor_backend(tmp_path: Path):
    store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'test.db'}")
    job = store.create_job("invoke_scorer", "{}", None, executor_backend="local")
    assert store.get_job(job.job_id).executor_backend == "local"


def test_create_job_executor_backend_defaults_to_none(tmp_path: Path):
    store = SqlAlchemyJobStore(f"sqlite:///{tmp_path / 'test.db'}")
    job = store.create_job("invoke_scorer", "{}", None)
    assert store.get_job(job.job_id).executor_backend is None


def _custom_scorer_params():
    return {
        "experiment_id": "e",
        "trace_ids": ["t1"],
        "serialized_scorer": json.dumps({
            "name": "c",
            "call_source": "    return 1\n",
            "call_signature": "(inputs, outputs)",
            "original_func_name": "c",
        }),
    }


def _builtin_scorer_params():
    return {
        "experiment_id": "e",
        "trace_ids": ["t1"],
        "serialized_scorer": json.dumps({"name": "b"}),
    }


def test_submit_custom_scorer_rejected_when_flag_off(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", raising=False)
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        with pytest.raises(MlflowException, match="disabled on this server"):
            submit_job(invoke_scorer_job, _custom_scorer_params())


def test_submit_persists_default_backend(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
        submitted = submit_job(invoke_scorer_job, _builtin_scorer_params())
        assert get_job(submitted.job_id).executor_backend == "local"


def test_submit_leaves_backend_unset_on_default_engine(monkeypatch, tmp_path):
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        monkeypatch.delenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", raising=False)
        submitted = submit_job(invoke_scorer_job, _builtin_scorer_params())
        assert get_job(submitted.job_id).executor_backend is None


def test_submit_routes_custom_scorer_to_separate_backend(monkeypatch, tmp_path):
    # With a separate custom-scorer backend configured, a custom scorer job records that backend
    # (the runner dispatches on it) while other jobs stay on the default backend.
    from mlflow.server.jobs.executor import AbstractJobExecutor, JobExecutorConfig
    from mlflow.server.jobs.executor_registry import (
        get_executor_registry,
        shutdown_executor_registry,
    )

    class _FakeLocal(AbstractJobExecutor):
        def submit_job(self, *args, **kwargs): ...

        def wait_for_job(self, job_id): ...

        def cancel_job(self, job_id): ...

        def recover_jobs(self, ids):
            return []

        @property
        def remote_execution(self):
            return False

    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        try:
            monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
            shutdown_executor_registry()
            get_executor_registry().register("custom-sandbox", _FakeLocal(JobExecutorConfig()))
            monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "custom-sandbox")

            custom = submit_job(invoke_scorer_job, _custom_scorer_params())
            builtin = submit_job(invoke_scorer_job, _builtin_scorer_params())
            assert get_job(custom.job_id).executor_backend == "custom-sandbox"
            assert get_job(builtin.job_id).executor_backend == "local"
        finally:
            shutdown_executor_registry()


def test_submit_refuses_custom_scorer_job_the_custom_backend_cannot_run(monkeypatch, tmp_path):
    # Running it on the default backend would run the custom scorer code on the server host, so
    # it is refused before a job is stored.
    from mlflow.server.jobs.executor import AbstractJobExecutor, JobExecutorConfig
    from mlflow.server.jobs.executor_registry import (
        get_executor_registry,
        shutdown_executor_registry,
    )

    class _FakeSandbox(AbstractJobExecutor):
        def submit_job(self, *args, **kwargs): ...

        def wait_for_job(self, job_id): ...

        def cancel_job(self, job_id): ...

        def recover_jobs(self, ids):
            return []

        @property
        def remote_execution(self):
            return False

        def supports_job(self, job_name, params):
            return False

    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        try:
            monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
            shutdown_executor_registry()
            get_executor_registry().register("custom-sandbox", _FakeSandbox(JobExecutorConfig()))
            monkeypatch.setenv("MLFLOW_JOB_CUSTOM_SCORER_EXECUTOR_BACKEND", "custom-sandbox")
            jobs_before = len(list(_get_job_store().list_jobs()))

            with pytest.raises(MlflowException, match="does not run code-based scorers") as e:
                submit_job(invoke_scorer_job, _custom_scorer_params())

            assert e.value.error_code == "INVALID_PARAMETER_VALUE"
            assert len(list(_get_job_store().list_jobs())) == jobs_before
            # A job without custom scorer code still runs on the default backend.
            builtin = submit_job(invoke_scorer_job, _builtin_scorer_params())
            assert get_job(builtin.job_id).executor_backend == "local"
        finally:
            shutdown_executor_registry()


def test_remote_backend_allows_direct_provider_when_executor_opts_in(monkeypatch, tmp_path):
    # A remote executor that provisions provider credentials itself can opt in via
    # supports_direct_provider_models, so the direct-provider rejection does not apply to it.
    from mlflow.server.jobs.executor import AbstractJobExecutor, JobExecutorConfig
    from mlflow.server.jobs.executor_registry import (
        get_executor_registry,
        shutdown_executor_registry,
    )

    class _FakeRemoteWithDirectProviders(AbstractJobExecutor):
        def submit_job(self, *args, **kwargs): ...

        def wait_for_job(self, job_id): ...

        def cancel_job(self, job_id): ...

        def recover_jobs(self, ids):
            return []

        @property
        def remote_execution(self):
            return True

        @property
        def supports_direct_provider_models(self):
            return True

    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        try:
            monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
            shutdown_executor_registry()
            get_executor_registry().register(
                "fake-remote-direct", _FakeRemoteWithDirectProviders(JobExecutorConfig())
            )
            monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "fake-remote-direct")

            params = {
                "experiment_id": "e",
                "trace_ids": ["t1"],
                "serialized_scorer": json.dumps({
                    "name": "j",
                    "instructions_judge_pydantic_data": {"model": "openai:/gpt-4"},
                }),
            }
            # Not rejected: the job is created (PENDING) despite the direct-provider model.
            submitted = submit_job(invoke_scorer_job, params)
            assert get_job(submitted.job_id).status == JobStatus.PENDING
        finally:
            shutdown_executor_registry()


def test_remote_backend_rejects_direct_provider_scorer(monkeypatch, tmp_path):
    from mlflow.server.jobs.executor import AbstractJobExecutor, JobExecutorConfig
    from mlflow.server.jobs.executor_registry import (
        get_executor_registry,
        shutdown_executor_registry,
    )

    class _FakeRemote(AbstractJobExecutor):
        def submit_job(self, *args, **kwargs): ...

        def wait_for_job(self, job_id): ...

        def cancel_job(self, job_id): ...

        def recover_jobs(self, ids):
            return []

        @property
        def remote_execution(self):
            return True

    with _setup_job_runner(
        monkeypatch,
        tmp_path,
        supported_job_functions=["mlflow.genai.scorers.job.invoke_scorer_job"],
        allowed_job_names=["invoke_scorer"],
    ):
        try:
            monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", "executor")
            shutdown_executor_registry()
            get_executor_registry().register("fake-remote", _FakeRemote(JobExecutorConfig()))
            monkeypatch.setenv("MLFLOW_JOB_DEFAULT_EXECUTOR_BACKEND", "fake-remote")

            params = {
                "experiment_id": "e",
                "trace_ids": ["t1"],
                "serialized_scorer": json.dumps({
                    "name": "j",
                    "instructions_judge_pydantic_data": {"model": "openai:/gpt-4"},
                }),
            }
            with pytest.raises(MlflowException, match="direct-provider model"):
                submit_job(invoke_scorer_job, params)
        finally:
            shutdown_executor_registry()


@pytest.fixture
def store_backed_tracking(monkeypatch, tmp_path):
    """The job runner's environment: tracking points at the server, the store is configured.

    Yields the store URI and restores everything the redirect replaces process-wide.
    """
    store_uri = f"sqlite:///{tmp_path / 'backend-store.db'}"
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, store_uri)
    monkeypatch.setenv(ARTIFACT_ROOT_ENV_VAR, str(tmp_path / "artifacts"))
    monkeypatch.setattr(mlflow.server.jobs, "_http_tracking_uri", None)
    previous = mlflow.get_tracking_uri()
    try:
        mlflow.set_tracking_uri("http://127.0.0.1:1")
        yield store_uri
    finally:
        mlflow.set_tracking_uri(previous)
        _artifact_repository_registry.register("mlflow-artifacts", MlflowArtifactsRepository)


@pytest.fixture
def separate_artifact_server(store_backed_tracking, monkeypatch, tmp_path):
    """``--no-serve-artifacts``: proxied locations belong to another host, not the destination."""
    destination = tmp_path / "not-ours"
    destination.mkdir()
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, str(destination))
    monkeypatch.delenv(SERVE_ARTIFACTS_ENV_VAR, raising=False)
    # Host-addressed proxied locations need the server's allowlist.
    monkeypatch.setenv("MLFLOW_ALLOWED_HOST_ADDRESSED_ARTIFACT_SCHEMES", "mlflow-artifacts")
    mlflow.set_tracking_uri("http://tracking-host:5000")
    return destination


def test_use_backend_store_for_tracking_points_away_from_the_server(store_backed_tracking):
    assert mlflow.get_tracking_uri() == "http://127.0.0.1:1"
    use_backend_store_for_tracking()
    assert mlflow.get_tracking_uri() == store_backed_tracking


def test_use_backend_store_for_tracking_requires_a_backend_store(
    store_backed_tracking, monkeypatch
):
    monkeypatch.delenv(BACKEND_STORE_URI_ENV_VAR)
    with pytest.raises(MlflowException, match=f"{BACKEND_STORE_URI_ENV_VAR} is unset"):
        use_backend_store_for_tracking()
    assert mlflow.get_tracking_uri() == "http://127.0.0.1:1"


def test_use_backend_store_for_tracking_redirects_when_the_store_is_already_resolved(
    store_backed_tracking, monkeypatch
):
    # `_get_tracking_store()` redirects only on the first resolution; this must not rely on it.
    monkeypatch.setattr(handlers, "_tracking_store", mock.MagicMock())
    use_backend_store_for_tracking()
    assert mlflow.get_tracking_uri() == store_backed_tracking


def test_use_backend_store_for_tracking_keeps_proxied_artifacts_reachable(
    store_backed_tracking, monkeypatch, tmp_path
):
    destination = tmp_path / "artifacts-destination"
    destination.mkdir()
    monkeypatch.setenv(ARTIFACTS_DESTINATION_ENV_VAR, str(destination))
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    use_backend_store_for_tracking()

    # The default handler needs an HTTP tracking URI, which the redirect gave up.
    with pytest.raises(MlflowException, match="must be a valid http or https URI"):
        MlflowArtifactsRepository("mlflow-artifacts:/7/run-1/artifacts")

    repo = get_artifact_repository("mlflow-artifacts:/7/run-1/artifacts")
    assert repo.artifact_dir == str(destination / "7/run-1/artifacts")


def test_proxied_artifact_repository_without_a_destination_names_the_missing_setting(monkeypatch):
    monkeypatch.setenv(SERVE_ARTIFACTS_ENV_VAR, "true")
    monkeypatch.delenv(ARTIFACTS_DESTINATION_ENV_VAR, raising=False)
    with pytest.raises(MlflowException, match="is unset"):
        _proxied_artifact_repository("mlflow-artifacts:/7/run-1/artifacts")


def test_use_backend_store_for_tracking_keeps_a_separate_artifact_server_on_http(
    separate_artifact_server,
):
    use_backend_store_for_tracking()

    repo = get_artifact_repository("mlflow-artifacts://artifact-host:6000/3/run-1/artifacts")

    assert repo.artifact_uri.startswith("http://artifact-host:6000/")
    assert "3/run-1/artifacts" in repo.artifact_uri
    assert str(separate_artifact_server) not in repo.artifact_uri


def test_use_backend_store_for_tracking_falls_back_to_the_gateway_uri_for_artifacts(
    store_backed_tracking, separate_artifact_server, monkeypatch
):
    # The executor engine starts a job on the store URI, so the gateway URI is the HTTP one left.
    monkeypatch.setenv(MLFLOW_GATEWAY_URI.name, "http://tracking-host:5000")
    mlflow.set_tracking_uri(store_backed_tracking)
    use_backend_store_for_tracking()

    repo = get_artifact_repository("mlflow-artifacts:/3/run-1/artifacts")

    assert repo.artifact_uri == (
        "http://tracking-host:5000/api/2.0/mlflow-artifacts/artifacts/3/run-1/artifacts"
    )


def test_a_client_built_after_the_redirect_still_reaches_a_separate_artifact_server(
    store_backed_tracking, separate_artifact_server
):
    # `TrackingServiceClient._get_artifact_repo` passes its own (store) tracking URI explicitly.
    use_backend_store_for_tracking()
    client = MlflowClient()
    experiment_id = client.create_experiment(
        "separate-artifacts", artifact_location="mlflow-artifacts://artifact-host:6000/9"
    )
    run = client.create_run(experiment_id)
    assert client.tracking_uri == store_backed_tracking

    repo = client._tracking_client._get_artifact_repo(run.info.run_id)
    assert repo.artifact_uri.startswith("http://artifact-host:6000/")
    assert str(separate_artifact_server) not in repo.artifact_uri


def _run_subproc_entry(monkeypatch, tmp_path) -> _SubprocessJobResult:
    result_path = tmp_path / "result.json"
    transient_error_path = tmp_path / "transient_errors.txt"
    transient_error_path.write_text("")
    monkeypatch.setenv(
        MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR,
        "tests.server.jobs.test_jobs.tracking_uri_job_fun",
    )
    monkeypatch.setenv(MLFLOW_SERVER_JOB_PARAMS_ENV_VAR, json.dumps({}))
    monkeypatch.setenv(MLFLOW_SERVER_JOB_RESULT_DUMP_PATH_ENV_VAR, str(result_path))
    monkeypatch.setenv(
        MLFLOW_SERVER_JOB_TRANSIENT_ERROR_CLASSES_PATH_ENV_VAR, str(transient_error_path)
    )
    with (
        mock.patch("mlflow.server.jobs._job_subproc_entry.set_telemetry_client"),
        mock.patch("mlflow.server.jobs._job_subproc_entry.get_telemetry_client", return_value=None),
        mock.patch("mlflow.server.jobs._job_subproc_entry._exit_when_orphaned"),
    ):
        _main()
    return _SubprocessJobResult.load(str(result_path))


def test_subproc_entry_points_tracking_at_the_backend_store(
    store_backed_tracking, monkeypatch, tmp_path
):
    result = _run_subproc_entry(monkeypatch, tmp_path)
    assert result.succeeded, result.error
    assert json.loads(result.result) == store_backed_tracking


def test_subproc_entry_leaves_tracking_alone_without_a_backend_store(monkeypatch, tmp_path):
    # A job container is handed no store.
    monkeypatch.delenv(BACKEND_STORE_URI_ENV_VAR, raising=False)
    previous = mlflow.get_tracking_uri()
    result = _run_subproc_entry(monkeypatch, tmp_path)
    assert result.succeeded, result.error
    assert json.loads(result.result) == previous
