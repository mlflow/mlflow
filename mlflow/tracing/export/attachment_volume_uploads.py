"""
Uploads media from traces stored in a Databricks Unity Catalog table prefix location to the
experiment's attachment volume. Uploads run in their own threads, separately from span export, so
a slow or throttled Files API never holds up sending spans.
"""

import atexit
import io
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from queue import Queue

from mlflow.environment_variables import (
    MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS,
    MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES,
    MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_WORKERS,
)
from mlflow.utils.uri import is_databricks_uri

_logger = logging.getLogger(__name__)

# One file's upload gives up after this long, retrying throttling and server errors in between,
# instead of the Databricks SDK's default of 300 seconds.
_UPLOAD_RETRY_TIMEOUT_SECONDS = 30
# The number of traces whose files are remembered, so a file repeated across a trace's spans is
# uploaded once.
_MAX_TRACKED_TRACES = 1000


@dataclass(frozen=True)
class VolumeFile:
    """A file to upload, at the path the span's reference points to."""

    volume_path: str
    content_bytes: bytes


class AttachmentVolumeUploader:
    """
    Uploads files to Unity Catalog volumes in background threads, with the total size of files
    waiting to be uploaded limited by `MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES`.
    """

    def __init__(self, tracking_uri: str | None):
        self._tracking_uri = tracking_uri
        self._max_workers = max(MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_WORKERS.get(), 1)
        self._max_queue_bytes = MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES.get()
        self._queue: Queue[VolumeFile] = Queue()
        self._condition = threading.Condition()
        # Bytes and files accepted but not uploaded yet, counting uploads in progress.
        self._queued_bytes = 0
        self._unfinished = 0
        # Paths already accepted for each recent trace, oldest first.
        self._paths_by_trace: OrderedDict[str, set[str]] = OrderedDict()
        self._workers: list[threading.Thread] = []
        # Separate from the queue's lock, so signing in doesn't hold up spans that are ending.
        self._files_api_lock = threading.Lock()
        self._files_api = None
        self._queue_full_warning_logged = False

    def submit(self, trace_id: str, files: list[VolumeFile]) -> list[VolumeFile]:
        """
        Accept files for upload, in order. Returns the files that weren't accepted because the
        queue is full, for the caller to store inline instead. A file already accepted for the
        trace isn't uploaded again, and counts as accepted.
        """
        rejected = []
        with self._condition:
            paths = self._paths_by_trace.pop(trace_id, set())
            self._paths_by_trace[trace_id] = paths
            while len(self._paths_by_trace) > _MAX_TRACKED_TRACES:
                self._paths_by_trace.popitem(last=False)
            for file in files:
                if file.volume_path in paths:
                    continue
                size = len(file.content_bytes)
                # A file is accepted when nothing is waiting, even if it's over the limit, so a
                # single large file is still uploaded rather than always stored inline.
                if self._unfinished and self._queued_bytes + size > self._max_queue_bytes:
                    rejected.append(file)
                    continue
                paths.add(file.volume_path)
                self._queued_bytes += size
                self._unfinished += 1
                self._queue.put(file)
            self._start_workers()
        if rejected and not self._queue_full_warning_logged:
            self._queue_full_warning_logged = True
            _logger.warning(
                "Media from traces is waiting to be uploaded to the attachment volume up to the "
                f"limit of {self._max_queue_bytes} bytes "
                "(MLFLOW_TRACE_ATTACHMENT_UPLOAD_MAX_QUEUE_BYTES), so media in spans that end "
                "while it's full is stored inline in the span instead, up to 4 MiB per span."
            )
        return rejected

    def flush(self, timeout: float | None = None) -> bool:
        """
        Wait for the accepted files to be uploaded, up to `timeout` seconds (by default
        `MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS`). Returns whether they all were.
        """
        if timeout is None:
            timeout = MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS.get()
        with self._condition:
            done = self._condition.wait_for(lambda: self._unfinished == 0, timeout=timeout)
            unfinished = self._unfinished
        if not done:
            _logger.warning(
                f"{unfinished} files of media from traces weren't uploaded to the attachment "
                f"volume within {timeout} seconds "
                "(MLFLOW_TRACE_ATTACHMENT_UPLOAD_FLUSH_TIMEOUT_SECONDS). If the process exits "
                "now, the traces' references to them show as missing."
            )
        return done

    def _start_workers(self) -> None:
        # Daemon threads, so that exiting only waits for uploads as long as `flush` allows.
        while len(self._workers) < self._max_workers:
            worker = threading.Thread(
                target=self._work,
                name=f"MlflowAttachmentVolumeUploader-{len(self._workers)}",
                daemon=True,
            )
            worker.start()
            self._workers.append(worker)

    def _work(self) -> None:
        while True:
            file = self._queue.get()
            try:
                self._upload(file)
            finally:
                with self._condition:
                    self._queued_bytes -= len(file.content_bytes)
                    self._unfinished -= 1
                    self._condition.notify_all()

    def _upload(self, file: VolumeFile) -> None:
        from databricks.sdk.errors import AlreadyExists, ResourceAlreadyExists

        try:
            self._get_files_api().upload(
                file.volume_path, io.BytesIO(file.content_bytes), overwrite=False
            )
        except (AlreadyExists, ResourceAlreadyExists):
            # The file is named by its content's hash, so another span or process already
            # uploaded the same bytes.
            pass
        except Exception as e:
            _logger.error(
                f"Failed to upload media from a trace to {file.volume_path}, so references to it "
                f"show as missing: {e}"
            )

    def _get_files_api(self):
        with self._files_api_lock:
            if self._files_api is None:
                from databricks.sdk import WorkspaceClient

                from mlflow.utils.databricks_utils import get_databricks_workspace_client_config

                # Uploads run as the identity that runs the agent, from the tracking URI's
                # credentials or the default Databricks credentials.
                server_uri = (
                    self._tracking_uri
                    if self._tracking_uri and is_databricks_uri(self._tracking_uri)
                    else "databricks"
                )
                config = get_databricks_workspace_client_config(server_uri)
                config.retry_timeout_seconds = _UPLOAD_RETRY_TIMEOUT_SECONDS
                self._files_api = WorkspaceClient(config=config).files
            return self._files_api


_uploaders: dict[str | None, AttachmentVolumeUploader] = {}
_uploaders_lock = threading.Lock()


def get_attachment_volume_uploader(tracking_uri: str | None) -> AttachmentVolumeUploader:
    """The process's uploader for the given tracking URI's credentials."""
    with _uploaders_lock:
        if tracking_uri not in _uploaders:
            if not _uploaders:
                atexit.register(flush_attachment_volume_uploads)
            _uploaders[tracking_uri] = AttachmentVolumeUploader(tracking_uri)
        return _uploaders[tracking_uri]


def flush_attachment_volume_uploads(timeout: float | None = None) -> None:
    """Wait for pending uploads of every uploader, up to `timeout` seconds each."""
    with _uploaders_lock:
        uploaders = list(_uploaders.values())
    for uploader in uploaders:
        try:
            uploader.flush(timeout)
        except Exception as e:
            _logger.debug(f"Failed to flush attachment volume uploads: {e}", exc_info=True)
