import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pytest
import requests
from docker.errors import NotFound

from mlflow.entities._job_status import JobStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.scorers.job import ONLINE_SESSION_SCORER_JOB_NAME, ONLINE_TRACE_SCORER_JOB_NAME
from mlflow.server.jobs import docker_executor as de
from mlflow.server.jobs import job
from mlflow.server.jobs import job_container as jc
from mlflow.server.jobs.executor import (
    JobExecutionContext,
    JobExecutorConfig,
    _managed_submission,
    _ManagedSubmission,
)
from mlflow.server.jobs.utils import (
    MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR,
    MLFLOW_SERVER_JOB_ID_ENV_VAR,
    MLFLOW_SERVER_JOB_PARAMS_ENV_VAR,
    _SubprocessJobResult,
)

from tests.server.jobs.docker_fakes import FakeClient, FakeContainer, succeed_with

pytestmark = pytest.mark.skipif(
    os.name == "nt", reason="The docker job executor requires a POSIX host"
)


@job(name="fake_docker_job", max_workers=1)
def fake_docker_job(x):
    return x


@job(
    name="fake_docker_job",
    max_workers=1,
    resource_limits={"cpu": "2", "memory": "256Mi"},
)
def fake_docker_job_with_limits(x):
    return x


def _fake_planner(params, input_dir, container_input_dir):
    (Path(input_dir) / "inputs.json").write_text(json.dumps(params))
    return jc.DockerJobPlan(
        fn_fullname="some.module.compute",
        params={"inputs_path": f"{container_input_dir}/inputs.json"},
        finalize=lambda value: {"finalized": value},
    )


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(de._JOB_PLANNERS, "fake_docker_job", f"{__name__}._fake_planner")
    return FakeClient()


@pytest.fixture
def executor(client):
    ex = de.DockerJobExecutor(JobExecutorConfig(default_timeout=30.0))
    ex._client = client
    return ex


def _submit(
    executor, job_id="job-1", job_name="fake_docker_job", fn_name="fake_docker_job", **kwargs
):
    executor.submit_job(
        job_id=job_id,
        job_name=job_name,
        fn_fullname=f"{__name__}.{fn_name}",
        params={"x": 1},
        context=JobExecutionContext(job_id=job_id, tracking_uri="sqlite:///unused.db"),
        **kwargs,
    )


_CUSTOM_SCORER = {
    "name": "custom",
    "call_source": "return True",
    "call_signature": "(outputs)",
    "original_func_name": "custom",
}


@pytest.mark.parametrize(
    ("job_name", "params", "expected"),
    [
        ("fake_docker_job", {"x": 1}, True),
        ("invoke_scorer", {"serialized_scorer": json.dumps(_CUSTOM_SCORER)}, True),
        (
            "invoke_scorer",
            {"serialized_scorer": json.dumps({"name": "s", "builtin_scorer_class": "Safety"})},
            False,
        ),
        ("invoke_scorer", {"serialized_scorer": "not json"}, False),
        ("invoke_scorer", {}, False),
        ("invoke_genai_evaluate", {"serialized_scorers": [json.dumps(_CUSTOM_SCORER)]}, False),
        ("run_online_trace_scorer", {}, False),
    ],
)
def test_supports_only_planned_jobs(executor, job_name, params, expected):
    assert executor.supports_job(job_name, params) is expected


def test_container_is_hardened_and_has_no_network(executor, client):
    _submit(executor)
    container = client.started[0]
    kwargs = container.kwargs

    assert kwargs["network_mode"] == "none"
    assert kwargs["read_only"] is True
    assert kwargs["cap_drop"] == ["ALL"]
    assert kwargs["security_opt"] == ["no-new-privileges:true"]
    assert kwargs["pids_limit"] == jc._PIDS_LIMIT
    assert kwargs["mem_limit"] == kwargs["memswap_limit"] == jc._DEFAULT_MEMORY_BYTES
    assert kwargs["nano_cpus"] == jc._DEFAULT_NANO_CPUS
    assert kwargs["labels"][jc.LABEL_JOB_ID] == "job-1"
    assert kwargs["labels"][jc.LABEL_JOB_NAME] == "fake_docker_job"
    mounts = {spec["bind"]: spec["mode"] for spec in kwargs["volumes"].values()}
    assert mounts == {jc._CONTAINER_INPUT_DIR: "ro", jc._CONTAINER_OUTPUT_DIR: "rw"}
    env = kwargs["environment"]
    # The container runs the plan's function and gets no tracking or gateway address.
    assert env[MLFLOW_SERVER_JOB_FUNCTION_FULLNAME_ENV_VAR] == "some.module.compute"
    assert json.loads(env[MLFLOW_SERVER_JOB_PARAMS_ENV_VAR]) == {
        "inputs_path": f"{jc._CONTAINER_INPUT_DIR}/inputs.json"
    }
    assert not any(key in env for key in ("MLFLOW_TRACKING_URI", "MLFLOW_GATEWAY_URI"))
    assert MLFLOW_SERVER_JOB_ID_ENV_VAR not in env
    assert kwargs["log_config"] == jc._LOG_CONFIG
    (fsize,) = kwargs["ulimits"]
    assert (fsize.name, fsize.soft, fsize.hard) == (
        "fsize",
        jc._MAX_FILE_BYTES,
        jc._MAX_FILE_BYTES,
    )


def test_successful_run_returns_the_finalized_result(executor, client):
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.SUCCEEDED
    assert json.loads(result.result) == {"finalized": {"score": 1}}
    container = client.started[0]
    assert container.removed
    workdir = next(iter(container.kwargs["volumes"]))
    assert not Path(workdir).exists()


def test_missing_result_fails_with_container_logs(executor, client):
    client.on_wait = lambda container: {"StatusCode": 137}
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "exited with code 137" in result.error_message
    assert "container log line" in result.error_message
    assert client.started[0].logs_tail == jc._LOG_TAIL_LINES


def test_container_out_of_memory_names_the_scorer_run_setting(executor, client, monkeypatch):
    monkeypatch.setitem(de._JOB_PLANNERS, "invoke_scorer", f"{__name__}._fake_planner")

    def on_wait(container):
        container.oom_killed = True
        return {"StatusCode": 137}

    client.on_wait = on_wait
    _submit(executor, job_name="invoke_scorer")
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "ran out of memory (its memory limit is 1Gi)" in result.error_message
    assert "MLFLOW_JOB_RESOURCE_LIMITS_invoke_scorer" in result.error_message


def test_failed_job_reports_transient_flag(executor, client):
    def on_wait(container):
        _SubprocessJobResult(succeeded=False, is_transient_error=True, error="boom").dump(
            str(container._output_dir() / jc._RESULT_FILE)
        )
        return {"StatusCode": 0}

    client.on_wait = on_wait
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert result.error_message == "boom"
    assert result.is_transient_error


@pytest.mark.parametrize(
    "contents",
    [
        "not json",
        json.dumps({"succeeded": True, "extra": 1}),
        json.dumps(["succeeded"]),
        json.dumps({"succeeded": "no"}),
        json.dumps({"succeeded": False, "error": {"not": "a string"}}),
        json.dumps({"succeeded": False, "is_transient_error": "yes"}),
        json.dumps({"succeeded": True, "result": 1}),
        # A short ID: pytest puts the test ID in an environment variable, and Windows limits those
        # to 32,767 characters, even for tests this module skips there.
        pytest.param("[" * 100_000, id="deeply-nested-json"),
    ],
)
def test_malformed_result_fails(executor, client, contents):
    def on_wait(container):
        (container._output_dir() / jc._RESULT_FILE).write_text(contents)
        return {"StatusCode": 0}

    client.on_wait = on_wait
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "malformed result" in result.error_message


def test_oversized_result_fails(executor, client, monkeypatch):
    monkeypatch.setattr(jc, "_MAX_RESULT_BYTES", 10)
    client.on_wait = succeed_with({"score": "x" * 100})
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "larger than" in result.error_message


def _write_result_entry(make_entry):
    def on_wait(container):
        make_entry(container._output_dir() / jc._RESULT_FILE)
        return {"StatusCode": 0}

    return on_wait


def test_result_symlink_to_host_file_is_not_followed(executor, client, tmp_path):
    host_file = tmp_path / "host.json"
    _SubprocessJobResult(succeeded=True, result=json.dumps({"leak": "host"})).dump(str(host_file))
    client.on_wait = _write_result_entry(lambda path: path.symlink_to(host_file))
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "could not be opened" in result.error_message


def test_result_symlink_to_device_is_not_read(executor, client):
    client.on_wait = _write_result_entry(lambda path: path.symlink_to("/dev/zero"))
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED


def test_result_fifo_is_rejected_without_blocking(executor, client):
    client.on_wait = _write_result_entry(lambda path: os.mkfifo(path))
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "not a regular file" in result.error_message


def test_result_directory_is_rejected(executor, client):
    client.on_wait = _write_result_entry(lambda path: path.mkdir())
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED


@pytest.mark.skipif(os.name != "nt" and os.geteuid() == 0, reason="root can read any file")
def test_unreadable_result_fails_the_job(executor, client):
    def make_unreadable(path):
        _SubprocessJobResult(succeeded=True, result="1").dump(str(path))
        path.chmod(0)

    client.on_wait = _write_result_entry(make_unreadable)
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "could not be opened" in result.error_message


def test_finalize_error_fails_the_job(executor, client, monkeypatch):
    def planner(params, input_dir, container_input_dir):
        def finalize(value):
            raise MlflowException("results for traces outside this job")

        return jc.DockerJobPlan(fn_fullname="m.f", params={}, finalize=finalize)

    monkeypatch.setattr(
        de,
        "_load_function",
        lambda name: planner if name == de._JOB_PLANNERS["fake_docker_job"] else fake_docker_job,
    )
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.FAILED
    assert "outside this job" in result.error_message


def test_timeout_kills_the_container(executor, client):
    def on_wait(container):
        raise requests.exceptions.ReadTimeout("Read timed out.")

    client.on_wait = on_wait
    _submit(executor, timeout=1.0)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.TIMEOUT
    assert client.started[0].killed
    assert client.started[0].removed


def test_deadline_used_up_before_the_container_runs_reports_timeout(executor, client):
    # The deadline also covers the host-side planning step, which can use all of it.
    _submit(executor, timeout=1e-9)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.TIMEOUT
    assert client.started[0].killed


def test_lost_container_requires_recovery(executor, client):
    _submit(executor)
    record = executor._jobs["job-1"]
    client.get_error = RuntimeError("Docker unavailable")

    with pytest.raises(MlflowException, match="Lost track of the container"):
        executor.wait_for_job("job-1")
    with pytest.raises(RuntimeError, match="Docker unavailable"):
        executor.recover_jobs(["job-1"])
    assert executor._jobs["job-1"] is record

    client.get_error = None
    [result] = executor.recover_jobs(["job-1"])
    assert result.action == "requeue"
    assert client.started[0].removed
    assert executor._jobs == {}
    assert not Path(record.workdir.name).exists()


@pytest.mark.parametrize("missing_on", ["get", "remove"])
def test_recovery_confirms_missing_container(executor, client, missing_on):
    _submit(executor)
    record = executor._jobs["job-1"]
    target = client.containers if missing_on == "get" else client.started[0]
    with mock.patch.object(target, missing_on, side_effect=NotFound("gone")) as missing:
        stopped = executor._bind_recovery("job-1")()
    if missing_on == "get":
        missing.assert_called_once_with(record.container_id)
    else:
        missing.assert_called_once_with(force=True)
    assert stopped.result is None
    assert executor._jobs["job-1"] is record
    client.get_error = RuntimeError("Docker unavailable again")
    [retry] = executor.recover_jobs(["job-1"])
    assert retry.action == "requeue"
    assert executor._jobs == {}
    assert not Path(record.workdir.name).exists()


def test_recovery_keeps_result_from_finalizing_container(executor, client):
    _submit(executor)
    finalize = de.job_result_from_container

    def finish(*args):
        with pytest.raises(MlflowException, match="still finalizing"):
            executor._bind_recovery("job-1")()
        return finalize(*args)

    with mock.patch.object(de, "job_result_from_container", side_effect=finish) as finalize_job:
        monitored = executor._wait_for_managed_job("job-1")
        recovered = executor._bind_recovery("job-1")()
    finalize_job.assert_called_once()
    assert recovered.result == monitored.result
    assert recovered.result.status == JobStatus.SUCCEEDED
    assert not client.started[0].killed
    recovered.acknowledge()
    assert executor._jobs == {}
    assert client.started[0].removed


@pytest.mark.parametrize("lookup_fails", [True, False])
def test_recovery_lookup_does_not_discard_success(executor, client, lookup_fails):
    write_result = succeed_with({"score": 1})

    def wait(container):
        outcome = write_result(container)
        if lookup_fails:
            with mock.patch.object(
                client.containers, "get", side_effect=RuntimeError("Docker unavailable")
            ) as lookup:
                with pytest.raises(RuntimeError, match="Docker unavailable"):
                    executor._bind_recovery("job-1")()
            lookup.assert_called_once_with(container.id)
        return outcome

    client.on_wait = wait
    _submit(executor)
    [container] = client.started
    if lookup_fails:
        monitored = executor._wait_for_managed_job("job-1")
        recovered = executor._bind_recovery("job-1")()
    else:
        # Complete the wait while recovery is between selecting the record and acting on it.
        get_container = client.containers.get
        monitored = None

        def lookup_and_wait(container_id):
            nonlocal monitored
            if lookup.call_count == 1:
                monitored = executor._wait_for_managed_job("job-1")
            return get_container(container_id)

        with mock.patch.object(client.containers, "get", side_effect=lookup_and_wait) as lookup:
            recovered = executor._bind_recovery("job-1")()
        assert lookup.call_args_list == [mock.call(container.id), mock.call(container.id)]

    assert recovered.result is not None
    assert recovered.result.status == JobStatus.SUCCEEDED
    assert json.loads(recovered.result.result) == {"finalized": {"score": 1}}
    assert monitored is not None
    assert recovered.result == monitored.result
    assert not container.killed
    recovered.acknowledge()
    assert container.removed


@pytest.mark.parametrize("has_result", [False, True])
def test_recovery_rejects_evidence_from_another_execution(executor, client, has_result):
    _submit(executor)
    record = executor._jobs["job-1"]
    record.attempt_id = "original"
    stopped = (
        executor._wait_for_managed_job("job-1")
        if has_result
        else executor._bind_recovery("job-1", attempt_id="original")()
    )

    with mock.patch.object(client.containers, "get", wraps=client.containers.get) as lookup:
        assert executor._bind_recovery("job-1", attempt_id="retry")().action == "fail"
        original = executor._bind_recovery("job-1", attempt_id="original")()
        lookup.assert_not_called()
    assert executor._jobs["job-1"] is record
    assert original.result is stopped.result
    original.acknowledge()


def test_cancel_kills_the_container_and_reports_canceled(executor, client):
    def on_wait(container):
        executor.cancel_job("job-1")
        assert container.killed
        return {"StatusCode": 137}

    client.on_wait = on_wait
    _submit(executor)
    result = executor.wait_for_job("job-1")

    assert result.status == JobStatus.CANCELED


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"job_name": "invoke_genai_evaluate"}, "does not support job type"),
        ({"python_env": object()}, "cannot install"),
    ],
)
def test_rejects_unsupported_submissions(executor, client, kwargs, match):
    with pytest.raises(MlflowException, match=match):
        _submit(executor, **kwargs)
    assert client.started == []


def test_container_that_fails_to_start_is_removed(executor, client):
    client.start_error = RuntimeError("exec: python: not found")
    with pytest.raises(RuntimeError, match="python: not found"):
        _submit(executor)

    assert [c.removed for c in client.leftovers] == [True]
    assert executor._jobs == {}


def test_managed_start_error_cleans_only_its_attempt(executor, client):
    labels = jc._container_labels("job-1", "fake_docker_job")
    labels[jc._LABEL_EXECUTION_ATTEMPT] = "other-attempt"
    other = FakeContainer(client, {"labels": labels})
    client.leftovers.append(other)
    client.start_error = RuntimeError("start reply lost")
    token = _managed_submission.set(_ManagedSubmission("original", lambda: nullcontext(True)))
    try:
        with pytest.raises(RuntimeError, match="start reply lost"):
            _submit(executor)
    finally:
        _managed_submission.reset(token)

    assert [container.removed for container in client.leftovers] == [False, True]
    assert executor._jobs["job-1"].attempt_id == "original"
    assert executor._bind_recovery("job-1", attempt_id="original")().action == "fail"


def test_planner_error_fails_submission_and_cleans_up(executor, client, monkeypatch):
    def planner(params, input_dir, container_input_dir):
        raise MlflowException("Traces not found: ['tr-1']")

    monkeypatch.setattr(de, "_load_function", lambda name: planner)
    with pytest.raises(MlflowException, match="Traces not found"):
        _submit(executor)
    assert client.started == []
    assert executor._jobs == {}


def test_recover_removes_known_container_and_requeues(executor, client):
    _submit(executor)
    [leftover] = client.started
    client.leftovers = [leftover]

    results = executor.recover_jobs(["job-1"])

    assert [(r.job_id, r.action) for r in results] == [("job-1", "requeue")]
    assert leftover.killed
    assert leftover.removed


def test_wait_after_requeue_observes_original_container(executor, client):
    submitted = threading.Event()
    resume_wait = threading.Event()
    client.on_wait = lambda container: {"StatusCode": 137}

    def submit_and_wait():
        _submit(executor)
        submitted.set()
        assert resume_wait.wait(10)
        return executor.wait_for_job("job-1")

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="docker-original-wait") as pool:
        original_wait = pool.submit(submit_and_wait)
        try:
            assert submitted.wait(10)
            [recovery] = executor.recover_jobs(["job-1"])
            assert recovery.action == "requeue"
            assert client.started[0].removed
            client.on_wait = succeed_with({"score": 2})
            _submit(executor)
            replacement = executor._jobs["job-1"]
        finally:
            resume_wait.set()
        assert original_wait.result(timeout=10).status == JobStatus.CANCELED

    assert executor._jobs.get("job-1") is replacement
    assert not client.started[1].removed
    result = executor.wait_for_job("job-1")
    assert result.status == JobStatus.SUCCEEDED
    assert json.loads(result.result) == {"finalized": {"score": 2}}


def test_recover_does_not_remove_container_without_original_runner(executor, client):
    leftover = FakeContainer(client, {"volumes": {}, "labels": {jc.LABEL_JOB_ID: "job-1"}})
    client.leftovers = [leftover]

    [result] = executor.recover_jobs(["job-1"])

    assert not leftover.removed
    assert result.action == "fail"
    assert "original Docker runner" in result.error_message


def test_recover_does_not_requeue_an_unverified_container(executor):
    [result] = executor.recover_jobs(["missing-job"])

    assert result.action == "fail"
    assert "original Docker runner" in result.error_message


def test_recovery_waits_for_start_error_cleanup_across_executors(executor, client):
    successor = de.DockerJobExecutor(executor.config)
    successor._client = client
    client.start_error = RuntimeError("start response lost")
    cleanup_entered = threading.Event()
    resume_cleanup = threading.Event()
    cleanup = executor._remove_job_containers

    def delayed_cleanup(job_id):
        cleanup_entered.set()
        assert resume_cleanup.wait(10)
        cleanup(job_id)

    with mock.patch.object(executor, "_remove_job_containers", side_effect=delayed_cleanup):
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="docker-start-cleanup") as pool:
            submission = pool.submit(_submit, executor)
            try:
                assert cleanup_entered.wait(10)
                [leftover] = client.leftovers
                with pytest.raises(MlflowException, match="still starting"):
                    executor.recover_jobs(["job-1"])
                [result] = successor.recover_jobs(["job-1"])
                assert result.action == "fail"
                assert not leftover.removed
            finally:
                resume_cleanup.set()
            with pytest.raises(RuntimeError, match="start response lost"):
                submission.result(timeout=10)
    assert leftover.removed
    client.start_error = None
    _submit(successor)
    assert not client.started[-1].removed
    assert successor.wait_for_job("job-1").status == JobStatus.SUCCEEDED


def test_delayed_recovery_cannot_stop_replacement_in_another_executor(executor, client):
    successor = de.DockerJobExecutor(executor.config)
    successor._client = client
    _submit(executor)
    [original] = client.started
    lookup_entered = threading.Event()
    resume_lookup = threading.Event()
    get_container = client.containers.get

    def get(container_id):
        if not lookup_entered.is_set():
            lookup_entered.set()
            assert resume_lookup.wait(10)
        return get_container(container_id)

    with mock.patch.object(client.containers, "get", side_effect=get) as lookup:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="docker-stale-recovery") as pool:
            stale_recovery = pool.submit(executor.recover_jobs, ["job-1"])
            try:
                assert lookup_entered.wait(10)
                [result] = executor.recover_jobs(["job-1"])
                assert result.action == "requeue"
                _submit(successor)
            finally:
                resume_lookup.set()
            stale_recovery.result(timeout=10)
        assert lookup.call_args_list == [mock.call(original.id), mock.call(original.id)]
    assert not client.started[-1].removed
    assert successor.wait_for_job("job-1").status == JobStatus.SUCCEEDED


def test_stop_executor_kills_in_flight_containers(executor, client):
    _submit(executor)
    executor.stop_executor()

    assert client.started[0].killed
    with pytest.raises(MlflowException, match="stopped"):
        _submit(executor, job_id="job-2")


def test_job_stopped_mid_run_is_left_for_recovery(executor, client):
    # Raising (instead of reporting FAILED) makes the runner mark the job for recovery.
    def on_wait(container):
        executor.stop_executor()
        return {"StatusCode": 137}

    client.on_wait = on_wait
    _submit(executor)
    with pytest.raises(MlflowException, match="will need recovery"):
        executor.wait_for_job("job-1")
    assert client.started[0].removed


def test_no_container_starts_after_stop(executor, client, monkeypatch):
    def planner(params, input_dir, container_input_dir):
        # Shutdown happens while the host is still preparing the job's inputs.
        executor.stop_executor()
        return jc.DockerJobPlan(fn_fullname="m.f", params={}, finalize=lambda value: value)

    monkeypatch.setattr(
        de,
        "_load_function",
        lambda name: planner if name == de._JOB_PLANNERS["fake_docker_job"] else fake_docker_job,
    )
    _submit(executor)

    assert client.started == []
    with pytest.raises(MlflowException, match="will need recovery"):
        executor.wait_for_job("job-1")


def test_check_requirements_rejects_malformed_container_settings(executor, monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_EXTRA_LABELS", "not json")
    with pytest.raises(MlflowException, match="MLFLOW_JOB_EXTRA_LABELS"):
        executor.check_requirements()


def test_extra_labels_cannot_override_job_labels(executor, client, monkeypatch):
    monkeypatch.setenv(
        "MLFLOW_JOB_EXTRA_LABELS", json.dumps({"team": "ml", jc.LABEL_JOB_ID: "spoofed"})
    )
    _submit(executor)
    labels = client.started[0].kwargs["labels"]

    assert labels["team"] == "ml"
    assert labels[jc.LABEL_JOB_ID] == "job-1"


@pytest.mark.parametrize("raw", ["not json", json.dumps(["a"]), json.dumps({"k": 1})])
def test_invalid_extra_labels_are_rejected(raw, monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_EXTRA_LABELS", raw)
    with pytest.raises(MlflowException, match="MLFLOW_JOB_EXTRA_LABELS"):
        jc._container_labels("job-1", "fake_docker_job")


def test_resource_limit_override(monkeypatch):
    monkeypatch.setenv(
        "MLFLOW_JOB_RESOURCE_LIMITS_fake_docker_job", json.dumps({"cpu": "500m", "memory": "512Mi"})
    )
    assert jc._resource_limits("fake_docker_job") == (512 * 1024**2, 500_000_000)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("1048576", 1048576),
        ("1Ki", 1024),
        ("2Gi", 2 * 1024**3),
        ("1G", 1000**3),
        ("512M", 512 * 1000**2),
    ],
)
def test_parse_memory(value, expected):
    assert jc._parse_memory(value) == expected


@pytest.mark.parametrize(("value", "expected"), [("500m", 500_000_000), ("2", 2_000_000_000)])
def test_parse_cpu(value, expected):
    assert jc._parse_cpu(value) == expected


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"cpu": "-1"}),
        json.dumps({"memory": "lots"}),
        json.dumps({"cpu": "inf"}),
        json.dumps({"memory": "inf"}),
        json.dumps({"memory": "nan"}),
    ],
)
def test_invalid_resource_limits_are_rejected(raw, monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_RESOURCE_LIMITS_fake_docker_job", raw)
    with pytest.raises(MlflowException, match="MLFLOW_JOB_RESOURCE_LIMITS_fake_docker_job"):
        jc._resource_limits("fake_docker_job")


def _in_another_thread(fn):
    # Runs ``fn`` the way the job runner would: from another thread while a submit is starting
    # the container. It must not wait for the submit to finish.
    thread = threading.Thread(target=fn, name="docker-executor-test-concurrent-call")
    thread.start()
    thread.join(timeout=5)
    assert not thread.is_alive(), "blocked behind a container start"


def test_cancel_during_container_start_does_not_block_and_kills_the_container(executor, client):
    client.on_run = lambda: _in_another_thread(lambda: executor.cancel_job("job-1"))
    _submit(executor)

    assert client.started[0].killed
    assert executor.wait_for_job("job-1").status == JobStatus.CANCELED
    assert client.started[0].removed


def test_stop_waits_for_a_container_start_and_then_kills_it(executor, client):
    stopper = threading.Thread(target=executor.stop_executor, name="docker-executor-test-stop")

    def on_run():
        stopper.start()
        # Let stop_executor reach its wait for the start in progress.
        deadline = time.monotonic() + 5
        while not executor._stopped and time.monotonic() < deadline:
            time.sleep(0.01)

    client.on_run = on_run
    _submit(executor)
    stopper.join(timeout=5)

    assert not stopper.is_alive()
    assert client.started[0].killed
    assert client.started[0].removed
    with pytest.raises(MlflowException, match="will need recovery"):
        executor.wait_for_job("job-1")


def test_stop_gives_up_on_a_start_that_hangs(executor, client, monkeypatch):
    # A hung daemon must not block shutdown: stop returns after its bounded wait, and the start,
    # once it does finish, kills its own container.
    monkeypatch.setattr(de, "_STOP_WAIT_FOR_STARTS_SECONDS", 0.1)
    client.on_run = lambda: _in_another_thread(executor.stop_executor)
    _submit(executor)

    assert client.started[0].killed
    with pytest.raises(MlflowException, match="will need recovery"):
        executor.wait_for_job("job-1")
    assert client.started[0].removed


def test_container_started_for_a_finalized_job_is_removed(executor, client):
    def on_run():
        job = executor._jobs["job-1"]
        executor._finalize("job-1", job)

    client.on_run = on_run
    _submit(executor)

    assert client.started[0].killed
    assert client.started[0].removed


def test_declared_resource_limits_apply(executor, client):
    _submit(executor, fn_name="fake_docker_job_with_limits")
    kwargs = client.started[0].kwargs

    assert kwargs["mem_limit"] == 256 * 1024**2
    assert kwargs["nano_cpus"] == 2_000_000_000


def test_env_resource_limits_override_declared_ones_per_field(monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_RESOURCE_LIMITS_fake_docker_job", json.dumps({"cpu": "500m"}))
    assert jc._resource_limits("fake_docker_job", {"cpu": "2", "memory": "256Mi"}) == (
        256 * 1024**2,
        500_000_000,
    )


def test_check_requirements_rejects_invalid_declared_resource_limits(executor, monkeypatch):
    monkeypatch.setattr(de, "_declared_resource_limits", lambda job_name: {"memory": "lots"})
    with pytest.raises(MlflowException, match="declared resource_limits"):
        executor.check_requirements()


def test_oversized_result_error_names_the_batch_size_setting(executor, client, monkeypatch):
    monkeypatch.setattr(jc, "_MAX_RESULT_BYTES", 10)
    client.on_wait = succeed_with({"score": "x" * 100})
    _submit(executor)

    assert "MLFLOW_SERVER_SCORER_INVOKE_BATCH_SIZE" in executor.wait_for_job("job-1").error_message


def test_invalid_declared_resource_limits_fail_the_submission(executor, client, monkeypatch):
    monkeypatch.setattr(
        fake_docker_job_with_limits._job_fn_metadata, "resource_limits", {"memory": "lots"}
    )
    with pytest.raises(MlflowException, match="declared resource_limits"):
        _submit(executor, fn_name="fake_docker_job_with_limits")
    assert client.started == []
    assert executor._jobs == {}


def test_check_requirements_validates_online_scoring_resource_limits(executor, monkeypatch):
    monkeypatch.setenv("MLFLOW_JOB_RESOURCE_LIMITS_run_online_trace_scorer", "not json")
    with pytest.raises(MlflowException, match="run_online_trace_scorer"):
        executor.check_requirements()


def test_online_container_job_names_match_the_online_jobs():
    assert de._ONLINE_CONTAINER_JOB_NAMES == (
        ONLINE_TRACE_SCORER_JOB_NAME,
        ONLINE_SESSION_SCORER_JOB_NAME,
    )
