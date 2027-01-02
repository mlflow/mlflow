import collections
import logging
import os
import subprocess
import sys
import threading
import time
from io import BytesIO, StringIO
from unittest import mock

import pytest

import mlflow.pyfunc
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.pyfunc.scoring_server.client import ScoringServerClient, StdinScoringServerClient
from mlflow.utils import env_manager as _EnvManager


@pytest.fixture(params=[False, True], ids=["binary", "text"])
def start_model_server(tmp_path, monkeypatch, request):
    model_path = tmp_path / "model"
    model_path.mkdir()
    Model().save(model_path / "MLmodel")
    processes = []
    # Environment restoration is external to the startup pipe lifecycle under test.
    backend = mock.Mock()
    monkeypatch.setattr(mlflow.pyfunc, "get_flavor_backend", lambda *a, **kw: backend)
    monkeypatch.setattr(mlflow.pyfunc, "check_port_connectivity", lambda: True)

    def start(code, wait_ready, http=True):
        def serve(**kwargs):
            process = subprocess.Popen(
                [sys.executable, "-c", code],
                stdout=kwargs["stdout"],
                stderr=kwargs["stderr"],
                text=request.param,
                encoding="utf-8" if request.param else None,
            )
            processes.append(process)
            return process

        backend.serve.side_effect = serve
        backend.serve_stdin.side_effect = lambda *a, **kw: serve(stdout=None, stderr=None)
        monkeypatch.setattr(mlflow.pyfunc, "check_port_connectivity", lambda: http)
        monkeypatch.setattr(ScoringServerClient, "wait_server_ready", wait_ready)
        monkeypatch.setattr(StdinScoringServerClient, "wait_server_ready", wait_ready)
        return mlflow.pyfunc._load_model_or_server(str(model_path), _EnvManager.VIRTUALENV)

    yield start, processes

    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
    for thread in threading.enumerate():
        if thread.name.startswith((
            "mlflow_pyfunc_model_server_log_drainer_",
            "mlflow_pyfunc_model_server_log_forwarder_",
        )):
            thread.join(timeout=10)
    for process in processes:
        if process.stdout is not None:
            process.stdout.close()


@pytest.mark.parametrize("newline", ["", "\n"])
@pytest.mark.parametrize("prefix", [b"", b"\xff"])
def test_startup_output_is_drained_before_readiness(start_model_server, tmp_path, newline, prefix):
    start, processes = start_model_server
    ready = tmp_path / "ready"
    code = (
        "import os,pathlib,time; "
        f"os.write(1, {prefix!r} + b'x' * 1_000_000 + {newline.encode()!r}); "
        f"pathlib.Path({str(ready)!r}).touch(); time.sleep(60)"
    )

    def wait_ready(self, **kwargs):
        deadline = time.monotonic() + 5
        while not ready.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("startup output blocked readiness")
            time.sleep(0.01)

    model = start(code, wait_ready)
    assert model.pid == processes[0].pid
    assert ready.exists()


def test_startup_failure_reports_bounded_output_tail(start_model_server):
    start, processes = start_model_server
    code = (
        "import os; os.write(1, b'x' * 1_000_000); "
        "os.write(1, b'\\xff final startup failure\\n'); raise SystemExit(7)"
    )

    def wait_ready(self, scoring_server_proc, **kwargs):
        scoring_server_proc.wait(timeout=5)
        raise RuntimeError("server exited")

    with pytest.raises(MlflowException, match="final startup failure") as exc:
        start(code, wait_ready)
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert "\ufffd final startup failure" in str(exc.value)
    assert len(str(exc.value)) < 300_000
    assert processes[0].returncode == 7
    assert processes[0].stdout.closed
    assert not any(
        t.name.startswith("mlflow_pyfunc_model_server_log_drainer_") for t in threading.enumerate()
    )


def test_readiness_failure_kills_and_reaps_server(start_model_server):
    start, processes = start_model_server

    def wait_ready(self, **kwargs):
        raise TimeoutError("readiness failed")

    with pytest.raises(MlflowException, match="MLflow model server failed to launch") as exc:
        start("import time; time.sleep(60)", wait_ready)
    assert isinstance(exc.value.__cause__, TimeoutError)
    assert processes[0].returncode is not None
    assert processes[0].stdout.closed
    assert not any(
        t.name.startswith("mlflow_pyfunc_model_server_log_drainer_") for t in threading.enumerate()
    )


def test_stdin_readiness_failure_without_captured_output(start_model_server):
    start, processes = start_model_server

    def wait_ready(self, **kwargs):
        raise RuntimeError("stdin server failed")

    with pytest.raises(MlflowException, match="MLflow model server failed to launch") as exc:
        start("import time; time.sleep(60)", wait_ready, http=False)
    assert str(exc.value.__cause__) == "stdin server failed"
    assert processes[0].stdout is None
    assert processes[0].returncode is not None


@pytest.fixture
def blocked_server_logging():
    started = threading.Event()
    release = threading.Event()

    class BlockingHandler(logging.Handler):
        def emit(self, record):
            if record.msg == "[model server] %s":
                started.set()
                release.wait(timeout=30)

    handler = BlockingHandler()
    logger = mlflow.pyfunc._logger
    logger.addHandler(handler)
    try:
        yield started, release
    finally:
        release.set()
        logger.removeHandler(handler)
        handler.close()


def test_startup_output_is_drained_when_log_handler_blocks(
    start_model_server, blocked_server_logging, tmp_path
):
    start, processes = start_model_server
    logging_started, _ = blocked_server_logging
    ready = tmp_path / "ready"
    code = (
        "import os,pathlib,time; os.write(1, b'x' * 1_000_000); "
        f"pathlib.Path({str(ready)!r}).touch(); time.sleep(60)"
    )

    def wait_ready(self, **kwargs):
        assert logging_started.wait(timeout=5)
        deadline = time.monotonic() + 5
        while not ready.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError("blocked logging prevented readiness")
            time.sleep(0.01)

    model = start(code, wait_ready)
    assert model.pid == processes[0].pid
    assert ready.exists()


def test_blocked_logging_keeps_draining_with_bounded_forwarding(blocked_server_logging, caplog):
    logging_started, release_logging = blocked_server_logging
    forwarder_prefix = "mlflow_pyfunc_model_server_log_forwarder_"
    tail = collections.deque(maxlen=64)
    drained = threading.Event()

    def drain():
        mlflow.pyfunc._drain_server_output(BytesIO(b"x" * 1_000_000 + b"final output\n"), tail)
        drained.set()

    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        thread = threading.Thread(target=drain, name="test_blocked_log_drainer")
        thread.start()
        try:
            assert logging_started.wait(timeout=5)
            assert drained.wait(timeout=2)
            assert "".join(tail).endswith("final output\n")
            assert len("".join(tail)) <= 64 * 4096
        finally:
            release_logging.set()
            thread.join(timeout=5)
            for forwarder in threading.enumerate():
                if forwarder.name.startswith(forwarder_prefix):
                    forwarder.join(timeout=5)

    forwarded = [r for r in caplog.records if r.msg == "[model server] %s"]
    assert len(forwarded) <= 65
    dropped = [r for r in caplog.records if "Dropped %s model server output chunks" in r.msg]
    assert len(dropped) == 1
    assert dropped[0].args[0] > 0
    assert not thread.is_alive()
    assert not any(t.name.startswith(forwarder_prefix) for t in threading.enumerate())


def test_output_forwarding_is_bounded_across_streams_and_recovers(blocked_server_logging, caplog):
    logging_started, release_logging = blocked_server_logging
    forwarder_prefix = "mlflow_pyfunc_model_server_log_forwarder_"
    first_drained = threading.Event()

    def drain_first():
        mlflow.pyfunc._drain_server_output(BytesIO(b"first stream\n"))
        first_drained.set()

    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        thread = threading.Thread(target=drain_first, name="test_overlapping_log_drainer")
        thread.start()
        try:
            assert logging_started.wait(timeout=5)
            assert first_drained.wait(timeout=2)
            for index in range(3):
                output = f"overlapping stream {index}\n"
                tail = collections.deque(maxlen=64)
                mlflow.pyfunc._drain_server_output(BytesIO(output.encode()), tail)
                assert "".join(tail) == output
                forwarders = [
                    t for t in threading.enumerate() if t.name.startswith(forwarder_prefix)
                ]
                assert len(forwarders) == 1
        finally:
            release_logging.set()
            thread.join(timeout=5)
            for forwarder in threading.enumerate():
                if forwarder.name.startswith(forwarder_prefix):
                    forwarder.join(timeout=5)

        mlflow.pyfunc._drain_server_output(BytesIO(b"forwarding recovered\n"))

    messages = [r.getMessage() for r in caplog.records]
    assert "[model server] forwarding recovered" in messages
    assert not any("overlapping stream" in message for message in messages)


@pytest.mark.parametrize("text", [False, True], ids=["binary", "text"])
def test_live_stream_starts_forwarding_when_capacity_returns(blocked_server_logging, caplog, text):
    logging_started, release_logging = blocked_server_logging
    forwarder_prefix = "mlflow_pyfunc_model_server_log_forwarder_"
    read_fd, write_fd = os.pipe()
    reader = os.fdopen(read_fd, "r", encoding="utf-8") if text else os.fdopen(read_fd, "rb")
    writer = os.fdopen(write_fd, "wb", buffering=0)
    tail = collections.deque(maxlen=64)

    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        mlflow.pyfunc._drain_server_output(BytesIO(b"first stream\n"))
        assert logging_started.wait(timeout=5)
        thread = threading.Thread(
            target=mlflow.pyfunc._drain_server_output,
            args=(reader, tail),
            name="test_handoff_log_drainer",
        )
        thread.start()
        try:
            writer.write(b"overlapping startup\n")
            deadline = time.monotonic() + 5
            while not tail and time.monotonic() < deadline:
                time.sleep(0.01)
            assert "".join(tail) == "overlapping startup\n"

            release_logging.set()
            for forwarder in threading.enumerate():
                if forwarder.name.startswith(forwarder_prefix):
                    forwarder.join(timeout=5)

            writer.write(b"inference error after handoff\n")
            expected = "[model server] inference error after handoff"
            deadline = time.monotonic() + 5
            while not any(r.getMessage() == expected for r in caplog.records):
                if time.monotonic() >= deadline:
                    pytest.fail("live stream did not resume forwarding after capacity returned")
                time.sleep(0.01)
            assert thread.is_alive()
        finally:
            release_logging.set()
            writer.close()
            thread.join(timeout=5)
            reader.close()
            for forwarder in threading.enumerate():
                if forwarder.name.startswith(forwarder_prefix):
                    forwarder.join(timeout=5)

    assert "".join(tail) == "overlapping startup\ninference error after handoff\n"
    assert not thread.is_alive()


@pytest.mark.parametrize(
    "stream", [BytesIO(b"x" * 100_000 + b"\xff"), StringIO("x" * 100_000 + "\ufffd")]
)
def test_output_drainer_bounds_unterminated_chunks(caplog, stream):
    tail = collections.deque(maxlen=2)
    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        mlflow.pyfunc._drain_server_output(stream, tail)
    assert len("".join(tail)) <= 8192
    assert "".join(tail).endswith("\ufffd")
    assert max(len(record.args[0]) for record in caplog.records) <= 4096


@pytest.mark.parametrize("character", ["\u00e9", "\u20ac", "\U0001f600"])
@pytest.mark.parametrize("prefix_length", [4093, 4094, 4095])
def test_output_drainer_preserves_utf8_across_chunk_boundaries(caplog, character, prefix_length):
    output = "x" * prefix_length + character + "\n"
    tail = collections.deque(maxlen=64)
    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        mlflow.pyfunc._drain_server_output(BytesIO(output.encode()), tail)
    assert "".join(tail) == output
    assert "".join(record.args[0] for record in caplog.records) == output.rstrip()


@pytest.mark.parametrize("suffix", [b"\xc3", b"\xe2\x82", b"\xf0\x9f\x98"])
def test_output_drainer_replaces_incomplete_utf8_at_eof(caplog, suffix):
    tail = collections.deque(maxlen=64)
    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        mlflow.pyfunc._drain_server_output(BytesIO(b"x" * 4095 + suffix), tail)
    assert "".join(tail) == "x" * 4095 + "\ufffd"
    assert "".join(record.args[0] for record in caplog.records) == "x" * 4095 + "\ufffd"
