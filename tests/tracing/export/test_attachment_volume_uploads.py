import logging
import threading
import time
from unittest import mock

import pytest
from databricks.sdk.errors import (
    AlreadyExists,
    InternalError,
    NotFound,
    PermissionDenied,
    TooManyRequests,
)

import mlflow
from mlflow.tracing.export import attachment_volume_uploads
from mlflow.tracing.export.attachment_volume_uploads import (
    AttachmentVolumeUploader,
    VolumeFile,
    flush_attachment_volume_uploads,
    get_attachment_volume_uploader,
)

PATH = "/Volumes/catalog/schema/media/0123456789abcdef0123456789abcdef/{}"


class FakeFilesApi:
    """Records uploads. While `gate` is cleared, uploads wait for it, to hold files in the queue."""

    def __init__(self, error=None):
        self.uploads = []
        self.gate = threading.Event()
        self.gate.set()
        self.error = error
        self._lock = threading.Lock()

    def upload(self, file_path, contents, *, overwrite=None):
        self.gate.wait(10)
        with self._lock:
            self.uploads.append((file_path, contents.read(), overwrite))
        if self.error:
            raise self.error


@pytest.fixture
def files_api():
    return FakeFilesApi()


def _uploader(files_api, monkeypatch, *, max_queue_bytes=None, max_workers=None):
    if max_queue_bytes is not None:
        monkeypatch.setenv("MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES", str(max_queue_bytes))
    if max_workers is not None:
        monkeypatch.setenv("MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_WORKERS", str(max_workers))
    uploader = AttachmentVolumeUploader("databricks")
    uploader._files_api = files_api
    return uploader


def _file(name, size):
    return VolumeFile(PATH.format(name), b"x" * size)


def test_uploads_files_without_overwriting(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch)

    rejected = uploader.submit("trace-1", [_file("a", 3), _file("b", 4)])

    assert rejected == []
    assert uploader.flush(timeout=10)
    assert sorted(files_api.uploads) == [
        (PATH.format("a"), b"xxx", False),
        (PATH.format("b"), b"xxxx", False),
    ]


def test_uploads_a_file_once_per_trace(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch)

    uploader.submit("trace-1", [_file("a", 3), _file("a", 3)])
    # Another span of the same trace with the same file.
    assert uploader.submit("trace-1", [_file("a", 3)]) == []
    # Another trace's file at the same path is its own upload.
    uploader.submit("trace-2", [_file("a", 3)])
    uploader.flush(timeout=10)

    assert [path for path, _, _ in files_api.uploads] == [PATH.format("a")] * 2


def test_forgets_the_oldest_traces(files_api, monkeypatch):
    monkeypatch.setattr(attachment_volume_uploads, "_MAX_TRACKED_TRACES", 2)
    uploader = _uploader(files_api, monkeypatch)

    for trace_id in ["trace-1", "trace-2", "trace-3", "trace-1"]:
        uploader.submit(trace_id, [_file("a", 1)])
    uploader.flush(timeout=10)

    # trace-1 was the oldest when trace-3 came in, so its file was uploaded again.
    assert len(files_api.uploads) == 4


def test_rejects_files_over_the_queue_budget(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch, max_queue_bytes=10, max_workers=1)
    files_api.gate.clear()

    first = uploader.submit("trace-1", [_file("a", 8)])
    second = uploader.submit("trace-1", [_file("b", 5), _file("c", 2)])

    assert first == []
    # 8 + 5 is over the budget, 8 + 2 isn't: later files in a span are still considered.
    assert second == [_file("b", 5)]
    files_api.gate.set()
    uploader.flush(timeout=10)
    assert sorted(path for path, _, _ in files_api.uploads) == [PATH.format("a"), PATH.format("c")]


def test_accepts_a_file_over_the_budget_when_nothing_is_waiting(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch, max_queue_bytes=10)

    assert uploader.submit("trace-1", [_file("big", 50)]) == []
    uploader.flush(timeout=10)
    assert [path for path, _, _ in files_api.uploads] == [PATH.format("big")]


def test_uploaded_files_free_the_budget(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch, max_queue_bytes=10, max_workers=1)

    uploader.submit("trace-1", [_file("a", 8)])
    uploader.flush(timeout=10)

    assert uploader.submit("trace-1", [_file("b", 8)]) == []


def test_a_rejected_file_can_be_accepted_later(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch, max_queue_bytes=10, max_workers=1)
    files_api.gate.clear()
    uploader.submit("trace-1", [_file("a", 8)])
    assert uploader.submit("trace-1", [_file("b", 5)]) == [_file("b", 5)]
    files_api.gate.set()
    uploader.flush(timeout=10)

    # Not remembered as uploaded, so a later span's reference to it gets the file.
    assert uploader.submit("trace-1", [_file("b", 5)]) == []
    uploader.flush(timeout=10)
    assert PATH.format("b") in [path for path, _, _ in files_api.uploads]


def test_warns_once_when_the_queue_is_full(files_api, monkeypatch, caplog):
    uploader = _uploader(files_api, monkeypatch, max_queue_bytes=10, max_workers=1)
    files_api.gate.clear()
    uploader.submit("trace-1", [_file("a", 8)])

    with caplog.at_level(logging.WARNING, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("b", 5)])
        uploader.submit("trace-1", [_file("c", 5)])
    files_api.gate.set()

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES" in warnings[0]
    assert "stored inline" in warnings[0]


def test_a_file_that_already_exists_counts_as_uploaded(monkeypatch, caplog):
    files_api = FakeFilesApi(error=AlreadyExists("exists"))
    uploader = _uploader(files_api, monkeypatch)

    with caplog.at_level(logging.WARNING, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("a", 3)])
        assert uploader.flush(timeout=10)

    assert caplog.records == []


def test_logs_an_error_when_an_upload_fails(monkeypatch, caplog):
    files_api = FakeFilesApi(error=InternalError("server error"))
    uploader = _uploader(files_api, monkeypatch)

    with caplog.at_level(logging.ERROR, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("a", 3)])
        assert uploader.flush(timeout=10)

    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert PATH.format("a") in record.getMessage()
    assert "server error" in record.getMessage()
    # The failed file's bytes don't stay counted against the budget.
    assert uploader._queued_bytes == 0


def test_flush_gives_up_after_the_timeout(files_api, monkeypatch, caplog):
    uploader = _uploader(files_api, monkeypatch, max_workers=1)
    files_api.gate.clear()
    uploader.submit("trace-1", [_file("a", 1), _file("b", 1)])

    with caplog.at_level(logging.WARNING, logger=attachment_volume_uploads.__name__):
        assert not uploader.flush(timeout=0.1)
    files_api.gate.set()

    (record,) = caplog.records
    assert "2 files" in record.getMessage()
    assert "MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS" in record.getMessage()


def test_flush_waits_for_the_configured_timeout_by_default(files_api, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS", "0.1")
    uploader = _uploader(files_api, monkeypatch)
    files_api.gate.clear()
    uploader.submit("trace-1", [_file("a", 1)])

    assert not uploader.flush()
    files_api.gate.set()


def test_uses_the_configured_number_of_daemon_workers(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch, max_workers=2)
    uploader.submit("trace-1", [_file("a", 1)])

    assert len(uploader._workers) == 2
    # Daemon threads, so exiting waits only as long as the flush at exit allows.
    assert all(worker.daemon for worker in uploader._workers)
    uploader.flush(timeout=10)


def test_files_api_uses_tracking_uri_credentials_and_a_short_retry_budget():
    config = mock.MagicMock()
    with (
        mock.patch(
            "mlflow.utils.databricks_utils.get_databricks_workspace_client_config",
            return_value=config,
        ) as mock_config,
        mock.patch("databricks.sdk.WorkspaceClient") as mock_client,
    ):
        files = AttachmentVolumeUploader("databricks://my-profile")._get_files_api()

    mock_config.assert_called_once_with("databricks://my-profile")
    assert config.retry_timeout_seconds == 30
    mock_client.assert_called_once_with(config=config)
    assert files is mock_client.return_value.files


def test_files_api_falls_back_to_default_databricks_credentials():
    with (
        mock.patch(
            "mlflow.utils.databricks_utils.get_databricks_workspace_client_config"
        ) as mock_config,
        mock.patch("databricks.sdk.WorkspaceClient"),
    ):
        AttachmentVolumeUploader("file:///tmp/mlruns")._get_files_api()

    mock_config.assert_called_once_with("databricks")


@pytest.fixture
def no_uploaders(monkeypatch):
    monkeypatch.setattr(attachment_volume_uploads, "_uploaders", {})


@pytest.mark.usefixtures("no_uploaders")
def test_one_uploader_per_tracking_uri_flushed_at_exit():
    with mock.patch("atexit.register") as mock_register:
        first = get_attachment_volume_uploader("databricks")
        assert get_attachment_volume_uploader("databricks") is first
        other = get_attachment_volume_uploader("databricks://other")

    assert other is not first
    mock_register.assert_called_once_with(flush_attachment_volume_uploads)


@pytest.mark.usefixtures("no_uploaders")
def test_flush_trace_async_logging_flushes_every_uploader():
    with mock.patch("atexit.register"):
        uploaders = [
            get_attachment_volume_uploader("databricks"),
            get_attachment_volume_uploader("databricks://other"),
        ]
    with mock.patch.object(AttachmentVolumeUploader, "flush") as mock_flush:
        mlflow.flush_trace_async_logging()

    assert mock_flush.call_count == len(uploaders)


def test_signing_in_doesnt_hold_up_submitting(files_api, monkeypatch):
    uploader = _uploader(files_api, monkeypatch)
    uploader._files_api = None
    signing_in = threading.Event()
    release = threading.Event()

    def slow_sign_in(_):
        signing_in.set()
        release.wait(10)
        return mock.MagicMock()

    with (
        mock.patch(
            "mlflow.utils.databricks_utils.get_databricks_workspace_client_config",
            side_effect=slow_sign_in,
        ),
        mock.patch("databricks.sdk.WorkspaceClient"),
    ):
        uploader.submit("trace-1", [_file("a", 1)])
        assert signing_in.wait(10)
        # Another span ends while the first upload is still signing in.
        done = threading.Event()
        threading.Thread(
            name="test-second-span",
            target=lambda: (uploader.submit("trace-1", [_file("b", 1)]), done.set()),
        ).start()
        assert done.wait(5)
        release.set()
        uploader.flush(timeout=10)


# --- Throttling and volumes that refuse uploads ---

OTHER_VOLUME_PATH = "/Volumes/catalog/schema/other/0123456789abcdef0123456789abcdef/{}"


class ScriptedFilesApi(FakeFilesApi):
    """Fails uploads with the next scripted error, or the volume's error, and records when."""

    def __init__(self, outcomes=(), errors_by_volume=None):
        super().__init__()
        self.outcomes = list(outcomes)
        self.errors_by_volume = errors_by_volume or {}
        self.upload_times = {}

    def upload(self, file_path, contents, *, overwrite=None):
        self.gate.wait(10)
        with self._lock:
            self.uploads.append((file_path, contents.read(), overwrite))
            self.upload_times[file_path] = time.monotonic()
            error = self.outcomes.pop(0) if self.outcomes else None
        for volume, volume_error in self.errors_by_volume.items():
            if file_path.startswith(volume):
                raise volume_error
        if error:
            raise error


def _throttled():
    return TooManyRequests("rate limited")


def _uploaded(files_api):
    return [path for path, _, _ in files_api.uploads]


def _messages(caplog, level):
    return [r.getMessage() for r in caplog.records if r.levelno == level]


@pytest.fixture
def short_pause(monkeypatch):
    monkeypatch.setattr(attachment_volume_uploads, "_PAUSE_SECONDS", 0.3)


def test_pauses_uploads_after_repeated_throttling(monkeypatch, caplog):
    files_api = ScriptedFilesApi([_throttled()] * 3)
    uploader = _uploader(files_api, monkeypatch, max_workers=1)

    with caplog.at_level(logging.WARNING, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("a", 1), _file("b", 1), _file("c", 1)])
        uploader.flush(timeout=10)
        # Paused: new media goes inline.
        assert uploader.submit("trace-1", [_file("d", 1)]) == [_file("d", 1)]
        assert uploader.submit("trace-2", [_file("e", 1)]) == [_file("e", 1)]

    (warning,) = _messages(caplog, logging.WARNING)
    assert "throttled 3 uploads" in warning
    assert "60 seconds" in warning
    assert "stored inline" in warning
    # The queue-full warning is only for a full queue.
    assert "MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES" not in warning
    assert len(_messages(caplog, logging.ERROR)) == 3


def test_throttling_that_doesnt_repeat_doesnt_pause(monkeypatch):
    files_api = ScriptedFilesApi([_throttled(), _throttled(), None, _throttled(), _throttled()])
    uploader = _uploader(files_api, monkeypatch, max_workers=1)

    uploader.submit("trace-1", [_file(name, 1) for name in "abcde"])
    uploader.flush(timeout=10)

    assert uploader.submit("trace-1", [_file("f", 1)]) == []


@pytest.mark.usefixtures("short_pause")
def test_resumes_after_a_test_upload_succeeds(monkeypatch, caplog):
    files_api = ScriptedFilesApi([_throttled()] * 3)
    uploader = _uploader(files_api, monkeypatch, max_workers=2)
    uploader.submit("trace-1", [_file("a", 1), _file("b", 1), _file("c", 1)])
    uploader.flush(timeout=10)
    time.sleep(0.4)

    with caplog.at_level(logging.INFO, logger=attachment_volume_uploads.__name__):
        # After the pause, one file is accepted to test with, and the rest still go inline.
        assert uploader.submit("trace-1", [_file("test", 1), _file("next", 1)]) == [
            _file("next", 1)
        ]
        uploader.flush(timeout=10)

    assert _uploaded(files_api)[-1] == PATH.format("test")
    assert any("resumed" in message for message in _messages(caplog, logging.INFO))
    assert uploader.submit("trace-1", [_file("after", 1), _file("more", 1)]) == []


@pytest.mark.usefixtures("short_pause")
def test_files_already_waiting_upload_after_the_pause(monkeypatch):
    files_api = ScriptedFilesApi([_throttled()] * 3)
    uploader = _uploader(files_api, monkeypatch, max_workers=1)

    uploader.submit("trace-1", [_file(name, 1) for name in "abcde"])
    assert uploader.flush(timeout=10)

    assert _uploaded(files_api) == [PATH.format(name) for name in "abcde"]
    times = files_api.upload_times
    # "d" waited out the pause and tested; "e" followed once it succeeded.
    assert times[PATH.format("d")] - times[PATH.format("c")] >= 0.25
    assert times[PATH.format("e")] >= times[PATH.format("d")]


@pytest.mark.usefixtures("short_pause")
def test_a_throttled_test_upload_pauses_again(monkeypatch):
    files_api = ScriptedFilesApi([_throttled()] * 4)
    uploader = _uploader(files_api, monkeypatch, max_workers=1)
    uploader.submit("trace-1", [_file("a", 1), _file("b", 1), _file("c", 1)])
    uploader.flush(timeout=10)
    time.sleep(0.4)

    uploader.submit("trace-1", [_file("test", 1)])
    uploader.flush(timeout=10)

    assert uploader.submit("trace-1", [_file("during", 1)]) == [_file("during", 1)]
    time.sleep(0.4)
    assert uploader.submit("trace-1", [_file("after", 1)]) == []
    uploader.flush(timeout=10)
    assert _uploaded(files_api)[-1] == PATH.format("after")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (PermissionDenied("denied"), "needs the WRITE VOLUME privilege on the volume"),
        (NotFound("no such volume"), "it doesn't exist"),
    ],
)
def test_stops_uploading_to_a_volume_that_refuses(monkeypatch, caplog, error, expected):
    files_api = ScriptedFilesApi(errors_by_volume={"/Volumes/catalog/schema/media/": error})
    uploader = _uploader(files_api, monkeypatch, max_workers=1)
    files_api.gate.clear()

    with caplog.at_level(logging.ERROR, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("a", 1), _file("b", 1)])
        files_api.gate.set()
        uploader.flush(timeout=10)
        rejected = uploader.submit("trace-1", [_file("c", 1)])

    (message,) = _messages(caplog, logging.ERROR)
    assert "catalog.schema.media" in message
    assert expected in message
    # The file already waiting is skipped, and new media for the volume goes inline.
    assert _uploaded(files_api) == [PATH.format("a")]
    assert rejected == [_file("c", 1)]


def test_other_volumes_keep_uploading_after_one_refuses(monkeypatch):
    files_api = ScriptedFilesApi(
        errors_by_volume={"/Volumes/catalog/schema/media/": PermissionDenied("denied")}
    )
    uploader = _uploader(files_api, monkeypatch, max_workers=1)
    uploader.submit("trace-1", [_file("a", 1)])
    uploader.flush(timeout=10)

    other = VolumeFile(OTHER_VOLUME_PATH.format("b"), b"x")
    assert uploader.submit("trace-2", [other]) == []
    uploader.flush(timeout=10)
    assert _uploaded(files_api)[-1] == OTHER_VOLUME_PATH.format("b")


@pytest.mark.usefixtures("short_pause")
def test_warns_about_pausing_once(monkeypatch, caplog):
    files_api = ScriptedFilesApi([_throttled()] * 3 + [None] + [_throttled()] * 3)
    uploader = _uploader(files_api, monkeypatch, max_workers=1)

    with caplog.at_level(logging.WARNING, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file(name, 1) for name in "abc"])
        uploader.flush(timeout=10)
        time.sleep(0.4)
        # The test upload succeeds, then uploads are throttled again and pause again.
        uploader.submit("trace-1", [_file("test", 1)])
        uploader.flush(timeout=10)
        uploader.submit("trace-1", [_file(name, 1) for name in "def"])
        uploader.flush(timeout=10)
        assert uploader.submit("trace-1", [_file("g", 1)]) == [_file("g", 1)]

    assert len(_messages(caplog, logging.WARNING)) == 1


def test_logs_one_error_per_refusing_volume(monkeypatch, caplog):
    files_api = ScriptedFilesApi(
        errors_by_volume={"/Volumes/catalog/schema/media/": PermissionDenied("denied")}
    )
    uploader = _uploader(files_api, monkeypatch, max_workers=2)
    files_api.gate.clear()

    with caplog.at_level(logging.ERROR, logger=attachment_volume_uploads.__name__):
        uploader.submit("trace-1", [_file("a", 1), _file("b", 1)])
        # Both uploads are in progress when the volume refuses them.
        deadline = time.monotonic() + 5
        while (len(uploader._workers) < 2 or uploader._queue.qsize()) and (
            time.monotonic() < deadline
        ):
            time.sleep(0.01)
        files_api.gate.set()
        uploader.flush(timeout=10)

    assert len(_uploaded(files_api)) == 2
    assert len(_messages(caplog, logging.ERROR)) == 1
