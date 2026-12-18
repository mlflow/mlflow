import os
import runpy
import threading
import time
from unittest import mock

import psutil
import pytest
from sqlalchemy.exc import OperationalError

from mlflow.exceptions import MlflowException
from mlflow.server.constants import (
    BACKEND_STORE_URI_ENV_VAR,
    HUEY_STORAGE_PATH_ENV_VAR,
    PERIODIC_TASKS_LEASE_KEY,
    PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR,
)
from mlflow.server.jobs._scheduler_leadership import (
    _run_periodic_tasks_consumer_with_leadership,
    _SchedulerLeadershipCoordinator,
)
from mlflow.server.jobs.lock_manager import JobLockManager, SchedulerLease
from mlflow.server.jobs.utils import (
    _launch_job_execution_runner,
    _periodic_tasks_consumer_if_enabled,
    _start_periodic_tasks_consumer_proc,
    _uses_single_scheduler,
)
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.utils.os import is_windows


@pytest.mark.parametrize(
    ("uri", "single_scheduler"),
    [
        ("sqlite:///mlflow.db", True),
        ("sqlite+pysqlite:////tmp/mlflow.db", True),
        ("sqlite:///file:mlflow.db?uri=true", True),
        ("sqlite://", False),
        ("sqlite:///:memory:", False),
        ("sqlite:///file::memory:?uri=true&cache=shared", False),
        ("sqlite:///file:memdb?mode=memory&uri=true", False),
        ("postgresql://db/mlflow", False),
        ("mysql+pymysql://db/mlflow", False),
        ("mssql+pyodbc://db/mlflow", False),
        ("./mlruns", False),
    ],
)
def test_single_scheduler_requires_file_backed_sqlite(monkeypatch, uri, single_scheduler):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, uri)
    assert _uses_single_scheduler() is single_scheduler


def test_shared_sql_consumer_requires_lease_token(monkeypatch):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, "postgresql://db/mlflow")
    monkeypatch.delenv(PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR, raising=False)
    with pytest.raises(MlflowException, match="without a lease token"):
        _start_periodic_tasks_consumer_proc(None)
    with pytest.raises(MlflowException, match="without a lease token"):
        runpy.run_module("mlflow.server.jobs._periodic_tasks_consumer")


def test_shared_sql_supervisor_starts_lease_coordinator(monkeypatch):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, "postgresql://db/mlflow")
    monkeypatch.delenv("MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS", raising=False)
    stop_event = threading.Event()
    with mock.patch(
        "mlflow.server.jobs._scheduler_leadership._run_periodic_tasks_consumer_with_leadership",
        side_effect=lambda start, stop: stop.wait(),
    ) as run_with_leadership:
        with _periodic_tasks_consumer_if_enabled(stop_event):
            assert not stop_event.is_set()

    run_with_leadership.assert_called_once_with(_start_periodic_tasks_consumer_proc, stop_event)


@pytest.mark.skipif(is_windows(), reason="MLflow job execution is not supported on Windows")
@pytest.mark.parametrize("engine", [None, "executor"], ids=["huey", "executor"])
def test_job_runner_reaps_sqlite_periodic_consumer_on_shutdown(
    monkeypatch, db_uri, tmp_path, engine
):
    monkeypatch.delenv("MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS", raising=False)
    monkeypatch.delenv("MLFLOW_SERVER_JOB_HUEY_REDIS_URL", raising=False)
    if engine is None:
        monkeypatch.delenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", raising=False)
    else:
        monkeypatch.setenv("MLFLOW_SERVER_JOB_EXECUTION_ENGINE", engine)
    env = {BACKEND_STORE_URI_ENV_VAR: db_uri, HUEY_STORAGE_PATH_ENV_VAR: str(tmp_path)}
    consumer_arg = "mlflow.server.jobs._periodic_tasks_consumer.huey_instance"

    with _launch_job_execution_runner(env, os.getpid()) as runner:
        try:
            parent = psutil.Process(runner.pid)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                assert runner.poll() is None
                for child in parent.children():
                    try:
                        if consumer_arg in child.cmdline():
                            break
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        continue
                else:
                    time.sleep(0.05)
                    continue
                break
            else:
                pytest.fail("The job runner did not start a periodic consumer")

            runner.terminate()
            assert runner.wait(timeout=15) == 0
            assert not child.is_running()
        finally:
            if runner.poll() is None:
                runner.kill()


def test_job_store_startup_retries_and_acquires_leadership(db_uri):
    store = SqlAlchemyJobStore(db_uri)
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def start_consumer(lease):
        stop_event.set()
        return consumer

    start = mock.Mock(side_effect=start_consumer)
    with (
        mock.patch(
            "mlflow.server.handlers._get_job_store",
            side_effect=[OperationalError(None, None, OSError("database unavailable")), store],
        ) as get_store,
        mock.patch.object(stop_event, "wait", side_effect=[False, True]) as wait,
    ):
        _run_periodic_tasks_consumer_with_leadership(start, stop_event)

    assert get_store.call_args_list == [mock.call(), mock.call()]
    assert 5 <= wait.call_args_list[0].args[0] <= 6
    start.assert_called_once()
    assert start.call_args.args[0].lease_key == PERIODIC_TASKS_LEASE_KEY
    consumer.kill.assert_called_once()
    consumer.wait.assert_called_once_with(timeout=5.0)


def test_job_store_startup_can_stop_during_retry_wait():
    stop_event = threading.Event()
    start = mock.Mock()
    wait_for_stop = stop_event.wait

    def request_stop(delay):
        stop_event.set()
        return wait_for_stop(delay)

    with (
        mock.patch(
            "mlflow.server.handlers._get_job_store",
            side_effect=OperationalError(None, None, OSError("database unavailable")),
        ) as get_store,
        mock.patch.object(stop_event, "wait", side_effect=request_stop) as wait,
    ):
        _run_periodic_tasks_consumer_with_leadership(start, stop_event)

    get_store.assert_called_once_with()
    wait.assert_called_once()
    start.assert_not_called()


def test_job_store_startup_does_not_retry_invalid_configuration():
    stop_event = threading.Event()
    start = mock.Mock()
    with (
        mock.patch(
            "mlflow.server.handlers._get_job_store",
            side_effect=MlflowException.invalid_parameter_value("Job store requires a backend URI"),
        ) as get_store,
        mock.patch.object(stop_event, "wait") as wait,
        pytest.raises(MlflowException, match="Job store requires a backend URI"),
    ):
        _run_periodic_tasks_consumer_with_leadership(start, stop_event)

    get_store.assert_called_once_with()
    wait.assert_not_called()
    start.assert_not_called()


def _coordinator(lock_manager, start_consumer, stop_event, **kwargs):
    return _SchedulerLeadershipCoordinator(
        lock_manager,
        start_consumer,
        stop_event=stop_event,
        lease_ttl_seconds=kwargs.get("lease_ttl_seconds", 30),
        renew_interval_seconds=kwargs.get("renew_interval_seconds", 60),
        follower_retry_seconds=0,
        follower_retry_jitter_seconds=0,
        child_poll_interval_seconds=0,
    )


def test_leader_starts_periodic_consumer():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30, "owner")
    lock_manager = mock.Mock()
    lock_manager.acquire_scheduler_lease.return_value = lease
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def start_consumer(owner_lease):
        assert owner_lease == lease
        stop_event.set()
        return consumer

    _coordinator(lock_manager, start_consumer, stop_event).run()

    lock_manager.acquire_scheduler_lease.assert_called_once_with(
        "periodic-tasks-scheduler", ttl_seconds=30
    )
    consumer.kill.assert_called_once()
    consumer.wait.assert_called_once_with(timeout=5.0)


def test_follower_does_not_start_periodic_consumer_and_retries():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    lock_manager.acquire_scheduler_lease.side_effect = [None, lease]
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def start_consumer(owner_lease):
        stop_event.set()
        return consumer

    start_consumer = mock.Mock(side_effect=start_consumer)
    _coordinator(lock_manager, start_consumer, stop_event).run()

    assert lock_manager.acquire_scheduler_lease.call_count == 2
    start_consumer.assert_called_once_with(lease)


def test_leader_renews_lease():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    renewed_lease = SchedulerLease("periodic-tasks-scheduler", 2, 30)
    lock_manager = mock.Mock()
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def renew(*args, **kwargs):
        stop_event.set()
        return renewed_lease

    lock_manager.renew_scheduler_lease.side_effect = renew
    coordinator = _coordinator(
        lock_manager, lambda _: consumer, stop_event, renew_interval_seconds=0
    )
    coordinator._consumer = consumer

    coordinator._run_as_leader(lease)

    lock_manager.renew_scheduler_lease.assert_called_once_with(lease, ttl_seconds=30)
    consumer.kill.assert_called_once()


def test_renewal_refusal_stops_periodic_consumer():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    lock_manager.renew_scheduler_lease.return_value = None
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None
    coordinator = _coordinator(
        lock_manager, lambda _: consumer, stop_event, renew_interval_seconds=0
    )
    coordinator._consumer = consumer

    coordinator._run_as_leader(lease)

    lock_manager.renew_scheduler_lease.assert_called_once_with(lease, ttl_seconds=30)
    consumer.kill.assert_called_once()


def test_renewal_error_stops_periodic_consumer():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    lock_manager.renew_scheduler_lease.side_effect = RuntimeError("database unavailable")
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None
    coordinator = _coordinator(
        lock_manager, lambda _: consumer, stop_event, renew_interval_seconds=0
    )
    coordinator._consumer = consumer

    coordinator._run_as_leader(lease)

    lock_manager.renew_scheduler_lease.assert_called_once_with(lease, ttl_seconds=30)
    consumer.kill.assert_called_once()


def test_blocked_renewal_stops_consumer_at_lease_deadline():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 1)
    renewed_lease = SchedulerLease("periodic-tasks-scheduler", 2, 1)
    lock_manager = mock.Mock()
    renewal_started = threading.Event()
    release_renewal = threading.Event()
    consumer_stopped = threading.Event()

    def renew(*args, **kwargs):
        renewal_started.set()
        release_renewal.wait(timeout=5)
        return renewed_lease

    lock_manager.renew_scheduler_lease.side_effect = renew
    consumer = mock.Mock()
    consumer.poll.return_value = None
    consumer.kill.side_effect = consumer_stopped.set
    start_consumer = mock.Mock()
    coordinator = _coordinator(
        lock_manager,
        start_consumer,
        threading.Event(),
        lease_ttl_seconds=1,
        renew_interval_seconds=0,
    )
    coordinator._consumer = consumer
    thread = threading.Thread(
        target=coordinator._run_as_leader,
        args=(lease,),
        name="test-blocked-scheduler-renewal",
    )
    thread.start()

    try:
        assert renewal_started.wait(timeout=5)
        assert consumer_stopped.wait(timeout=5)
        assert not release_renewal.is_set()
    finally:
        release_renewal.set()
        thread.join(timeout=5)

    assert not thread.is_alive()
    start_consumer.assert_not_called()
    consumer.kill.assert_called_once()


def test_expired_lease_does_not_restart_periodic_consumer():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    lock_manager.renew_scheduler_lease.return_value = None
    exited_consumer = mock.Mock(returncode=1)
    exited_consumer.poll.return_value = 1
    start_consumer = mock.Mock()
    coordinator = _coordinator(
        lock_manager, start_consumer, threading.Event(), renew_interval_seconds=0
    )
    coordinator._consumer = exited_consumer

    coordinator._run_as_leader(lease, lease_deadline=0)

    lock_manager.renew_scheduler_lease.assert_not_called()
    start_consumer.assert_not_called()
    exited_consumer.wait.assert_called_once_with(timeout=5.0)


def test_consumer_is_reaped_when_it_exits_during_stop():
    consumer = mock.Mock()
    consumer.poll.return_value = None
    consumer.kill.side_effect = ProcessLookupError
    coordinator = _coordinator(mock.Mock(), mock.Mock(), threading.Event())
    coordinator._consumer = consumer

    coordinator._stop_consumer()

    consumer.kill.assert_called_once()
    consumer.wait.assert_called_once_with(timeout=5.0)


def test_acquisition_error_is_retried_as_follower():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    lock_manager.acquire_scheduler_lease.side_effect = [RuntimeError("database unavailable"), lease]
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def start_consumer(owner_lease):
        stop_event.set()
        return consumer

    start_consumer = mock.Mock(side_effect=start_consumer)
    _coordinator(lock_manager, start_consumer, stop_event).run()

    assert lock_manager.acquire_scheduler_lease.call_count == 2
    start_consumer.assert_called_once_with(lease)


def test_consumer_start_error_is_retried_while_leadership_is_held():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    stop_event = threading.Event()
    consumer = mock.Mock()
    consumer.poll.return_value = None

    def start_consumer(owner_lease):
        if start_consumer.call_count == 1:
            raise RuntimeError("could not start consumer")
        stop_event.set()
        return consumer

    start_consumer = mock.Mock(side_effect=start_consumer)
    coordinator = _coordinator(
        lock_manager,
        start_consumer,
        stop_event,
        renew_interval_seconds=60,
    )

    coordinator._run_as_leader(lease)

    assert start_consumer.call_args_list == [mock.call(lease)] * 2
    consumer.kill.assert_called_once()


def test_exited_periodic_consumer_restarts_while_leadership_is_held():
    lease = SchedulerLease("periodic-tasks-scheduler", 1, 30)
    lock_manager = mock.Mock()
    stop_event = threading.Event()
    exited_consumer = mock.Mock(returncode=1)
    exited_consumer.poll.return_value = 1
    running_consumer = mock.Mock()
    running_consumer.poll.return_value = None

    def start_consumer(owner_lease):
        if start_consumer.call_count == 2:
            stop_event.set()
        return [exited_consumer, running_consumer][start_consumer.call_count - 1]

    start_consumer = mock.Mock(side_effect=start_consumer)
    coordinator = _coordinator(
        lock_manager,
        start_consumer,
        stop_event,
        renew_interval_seconds=60,
    )

    coordinator._run_as_leader(lease)

    assert start_consumer.call_args_list == [mock.call(lease)] * 2
    exited_consumer.kill.assert_not_called()
    running_consumer.kill.assert_called_once()


def test_only_one_coordinator_starts_periodic_consumer(db_uri):
    stop_events = [threading.Event(), threading.Event()]
    outcome_observed = [threading.Event(), threading.Event()]
    started_by = []
    coordinators = []

    for replica, (stop_event, observed) in enumerate(
        zip(stop_events, outcome_observed, strict=True)
    ):
        real_lock_manager = JobLockManager(SqlAlchemyJobStore(db_uri))

        def acquire(lease_key, *, ttl_seconds, _observed=observed, _manager=real_lock_manager):
            lease = _manager.acquire_scheduler_lease(lease_key, ttl_seconds=ttl_seconds)
            if lease is None:
                _observed.set()
            return lease

        lock_manager = mock.Mock(
            wraps=real_lock_manager, acquire_scheduler_lease=mock.Mock(side_effect=acquire)
        )

        def start_consumer(lease, _replica=replica, _observed=observed):
            consumer = mock.Mock()
            consumer.poll.return_value = None
            started_by.append(_replica)
            _observed.set()
            return consumer

        coordinators.append(_coordinator(lock_manager, start_consumer, stop_event))

    threads = [
        threading.Thread(target=coordinator.run, name=f"test-scheduler-coordinator-{index}")
        for index, coordinator in enumerate(coordinators)
    ]
    for thread in threads:
        thread.start()

    try:
        # A granted lease is not observed until the consumer starts: shutdown could prevent it.
        assert all(observed.wait(timeout=5) for observed in outcome_observed)
    finally:
        for stop_event in stop_events:
            stop_event.set()
        for thread in threads:
            thread.join(timeout=5)

    assert all(not thread.is_alive() for thread in threads)
    assert len(started_by) == 1


def test_follower_takes_over_expired_lease_and_stale_leader_stops(db_uri):
    patch_time = "mlflow.server.jobs.lock_manager.get_current_time_millis_expression"
    leader_lock_manager = JobLockManager(SqlAlchemyJobStore(db_uri))
    follower_lock_manager = JobLockManager(SqlAlchemyJobStore(db_uri))

    with mock.patch(patch_time, return_value=0) as acquisition_time:
        leader_lease = leader_lock_manager.acquire_scheduler_lease(
            "periodic-tasks-scheduler", ttl_seconds=30
        )
    acquisition_time.assert_called_once()
    with mock.patch(patch_time, return_value=31_000) as takeover_time:
        follower_lease = follower_lock_manager.acquire_scheduler_lease(
            "periodic-tasks-scheduler", ttl_seconds=30
        )

    takeover_time.assert_called_once()
    assert leader_lease is not None
    assert follower_lease is not None

    leader_consumer = mock.Mock()
    leader_consumer.poll.return_value = None
    stale_leader = _coordinator(
        leader_lock_manager,
        lambda _: leader_consumer,
        threading.Event(),
        renew_interval_seconds=0,
    )
    stale_leader._consumer = leader_consumer
    stale_leader._run_as_leader(leader_lease)

    leader_consumer.kill.assert_called_once()

    follower_stop = threading.Event()
    follower_consumer = mock.Mock()
    follower_consumer.poll.return_value = None

    def start_follower_consumer(owner_lease):
        assert owner_lease == follower_lease
        follower_stop.set()
        return follower_consumer

    follower = _coordinator(
        follower_lock_manager,
        start_follower_consumer,
        follower_stop,
        renew_interval_seconds=60,
    )
    follower._run_as_leader(follower_lease)

    follower_consumer.kill.assert_called_once()
