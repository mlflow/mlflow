"""Built-in local subprocess job executor."""

import collections
import os
import select
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

from mlflow.entities._job_status import JobStatus
from mlflow.environment_variables import MLFLOW_GATEWAY_URI, MLFLOW_TRACKING_URI
from mlflow.exceptions import MlflowException
from mlflow.server.jobs.executor import (
    AbstractJobExecutor,
    JobExecutionContext,
    JobExecutorConfig,
    JobRecoveryResult,
    JobResult,
    _guard_managed_launch,
    _JobLaunchRejected,
    _managed_submission,
    _StoppedJob,
    _UnsubmittedJobError,
)
from mlflow.server.jobs.utils import (
    _kill_process,
    _load_function,
    _normalize_python_env,
    _prepare_job_subprocess,
    _PreparedJobSetupCommand,
    _reap_process,
    _SubprocessJobResult,
)
from mlflow.utils.environment import _PythonEnv
from mlflow.utils.process import ShellCommandException, _exec_cmd


class _LocalJobSubmissionCanceled(Exception):
    pass


class _LocalJobSubmissionTimedOut(Exception):
    """Raised internally when the hard deadline elapses during environment setup."""


def _verify_process_group_stopped(process: subprocess.Popen, *, wait: bool = False) -> None:
    # A reaped leader is not proof its children exited. Probe, but never signal a group
    # by its old numeric ID after reaping: it may have been reused.
    deadline = time.monotonic() + (1 if wait else 0)
    while True:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        if time.monotonic() >= deadline:
            raise MlflowException(f"Could not verify local process group {process.pid} stopped")
        time.sleep(0.01)


_STDERR_TAIL_MAX_CHARS = 4000
# A line of job output longer than this, with no newline yet, is forwarded in pieces.
_FORWARD_MAX_LINE_BYTES = 8 * 1024
# Job output waiting to be written to the server's stderr, in lines and in bytes. When
# either is reached, new lines are dropped rather than slowing down the job.
_FORWARD_MAX_QUEUED_LINES = 1000
_FORWARD_MAX_QUEUED_BYTES = 1024 * 1024


def _utf8_boundary(data: bytearray, cut: int) -> int:
    """Move ``cut`` back to the start of the UTF-8 character that it falls inside, if any."""
    # Continuation bytes look like 0b10xxxxxx, and a character has at most 3 of them.
    for start in range(cut, max(cut - 4, 0), -1):
        if data[start] & 0xC0 != 0x80:
            return start
    return cut


def _stderr_writer() -> Callable[[bytes], None] | None:
    """A function that writes bytes to this process's stderr, or None if there is none."""
    stderr = sys.stderr
    if stderr is None:
        return None
    try:
        buffer = stderr.buffer
    except AttributeError:
        # A text-only stream, such as io.StringIO.
        try:
            write_text = stderr.write
        except AttributeError:
            return None

        def write(data: bytes) -> None:
            write_text(data.decode("utf-8", errors="replace"))
            stderr.flush()

        return write

    def write(data: bytes) -> None:
        buffer.write(data)
        buffer.flush()

    return write


class _BoundedStderrReader:
    """Drain a subprocess's stderr into a bounded in-memory tail, and forward it to this
    process's stderr.

    A background thread reads the stream continuously so a job that emits a large
    volume of stderr can neither deadlock ``process.wait()`` (as an unread PIPE
    would once its buffer fills) nor force the server to hold all of it in memory.
    Only the trailing ``max_bytes`` bytes are retained.

    Each complete line read is also forwarded to this process's stderr, prefixed with
    ``[job <job_id>]``, so what a job logs reaches the server log even when the job
    succeeds. A line is forwarded once it is complete, or in pieces of at most
    ``_FORWARD_MAX_LINE_BYTES``, cut between UTF-8 characters, if it has no newline yet.
    A separate writer thread does the writing, so a slow or blocked stderr never slows
    the drain: when the writer falls behind, lines are dropped, and a note where they are
    missing says how many. If stderr stays blocked, the writer outlives its job, holding
    the lines still queued, until stderr takes them.
    Unlike a job that inherits the server's stderr, output is delayed until a line is
    complete, a newline is added to a last line that has none, and what a descendant
    writes after the reader stops is lost.

    The drain loop polls the raw fd with ``select`` on a short interval and reads
    with ``os.read`` rather than blocking in ``stream.read()``. This keeps the
    thread interruptible: if a job spawns a descendant that inherits the PIPE
    write end and outlives the job (so the pipe never reaches EOF), ``close()``
    can stop the reader within one poll interval instead of stalling. Closing the
    stream to interrupt a blocked ``BufferedReader.read`` is deliberately avoided:
    the close would itself block on the buffered-IO lock the in-flight read holds,
    so it would hang until the descendant exited rather than unblocking anything.
    """

    _POLL_INTERVAL = 0.5
    _MAX_READS_AFTER_STOP = 4

    def __init__(
        self,
        stream: Any,
        max_bytes: int = _STDERR_TAIL_MAX_CHARS * 4,
        job_id: str | None = None,
    ) -> None:
        self._stream = stream
        self._max_bytes = max_bytes
        self._buffer = bytearray()
        self._truncated = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._prefix = f"[job {job_id}] ".encode() if job_id else b""
        self._write = _stderr_writer()
        self._partial_line = bytearray()
        # Each item is (lines dropped just before this line, the line or None at the end).
        self._lines: collections.deque[tuple[int, bytes | None]] = collections.deque()
        self._queued_bytes = 0
        self._dropped_lines = 0
        self._pending_drops = 0
        self._drain_done = False
        self._lines_ready = threading.Condition()
        # Started with the first line to forward.
        self._writer: threading.Thread | None = None
        self._thread = threading.Thread(
            target=self._drain, name="local-job-stderr-reader", daemon=True
        )
        self._thread.start()

    def _drain(self) -> None:
        try:
            self._drain_stream()
        finally:
            if self._partial_line:
                self._enqueue(bytes(self._partial_line))
                self._partial_line.clear()
            with self._lines_ready:
                if self._pending_drops:
                    self._lines.append((self._pending_drops, None))
                    self._pending_drops = 0
                self._drain_done = True
                self._lines_ready.notify()

    def _drain_stream(self) -> None:
        try:
            fd = self._stream.fileno()
        except (OSError, ValueError, AttributeError):
            return
        if not isinstance(fd, int):
            # A mocked stream (in tests) whose fileno() is not a real descriptor.
            return
        reads_after_stop = 0
        try:
            while True:
                try:
                    ready, _, _ = select.select([fd], [], [], self._POLL_INTERVAL)
                except (OSError, ValueError):
                    break
                if ready:
                    # Retain a bounded amount of stderr after a stop request so
                    # close() cannot be kept alive by a continuously writing descendant.
                    try:
                        chunk = os.read(fd, 4096)
                    except (OSError, ValueError):
                        break
                    if not chunk:
                        break  # EOF: every write end (job and descendants) closed.
                    with self._lock:
                        self._buffer.extend(chunk)
                        overflow = len(self._buffer) - self._max_bytes
                        if overflow > 0:
                            del self._buffer[:overflow]
                            self._truncated = True
                    self._forward(chunk)
                    if self._stop.is_set():
                        reads_after_stop += 1
                        if reads_after_stop >= self._MAX_READS_AFTER_STOP:
                            break
                    continue
                # No data right now: stop if asked, otherwise keep polling.
                if self._stop.is_set():
                    break
        finally:
            try:
                self._stream.close()
            except (OSError, ValueError):
                pass

    def _forward(self, chunk: bytes) -> None:
        if self._write is None:
            return
        self._partial_line.extend(chunk)
        while True:
            end = self._partial_line.find(b"\n") + 1
            if not end:
                # Wait for a byte past the cut, to tell whether the cut splits a character.
                if len(self._partial_line) <= _FORWARD_MAX_LINE_BYTES:
                    return
                end = _utf8_boundary(self._partial_line, _FORWARD_MAX_LINE_BYTES)
            self._enqueue(bytes(self._partial_line[:end]))
            del self._partial_line[:end]

    def _enqueue(self, line: bytes) -> None:
        with self._lines_ready:
            if self._write is None:
                return
            if (
                len(self._lines) >= _FORWARD_MAX_QUEUED_LINES
                or self._queued_bytes + len(line) > _FORWARD_MAX_QUEUED_BYTES
            ):
                self._pending_drops += 1
                self._dropped_lines += 1
                return
            self._lines.append((self._pending_drops, line))
            self._pending_drops = 0
            self._queued_bytes += len(line)
            if self._writer is None:
                self._writer = threading.Thread(
                    target=self._write_lines, name="local-job-stderr-writer", daemon=True
                )
                self._writer.start()
            self._lines_ready.notify()

    def _write_lines(self) -> None:
        while True:
            with self._lines_ready:
                while not self._lines and not self._drain_done:
                    self._lines_ready.wait()
                if not self._lines:
                    # The drain has finished and every line is written.
                    return
                dropped, line = self._lines.popleft()
                if line is not None:
                    self._queued_bytes -= len(line)
            try:
                if dropped:
                    self._write(
                        self._prefix
                        + f"({dropped} lines of job output were not forwarded because the "
                        "server's stderr was too slow)\n".encode()
                    )
                if line is not None:
                    self._write(self._prefix + (line if line.endswith(b"\n") else line + b"\n"))
            except Exception:
                # Forwarding is best effort: a failing stderr must not affect the job.
                with self._lines_ready:
                    self._write = None
                    self._lines.clear()
                    self._queued_bytes = 0
                return

    def close(self) -> None:
        """Stop the reader and wait for it, so no daemon thread lingers."""
        self._stop.set()
        self._thread.join(timeout=5)
        if self._writer is not None:
            # Give the writer a moment to write the last lines, without waiting on a stderr
            # that does not take them.
            self._writer.join(timeout=0.5)

    def tail(self, max_chars: int = _STDERR_TAIL_MAX_CHARS) -> str:
        """Return the trailing captured stderr, stopping the reader first."""
        # The process has exited by the time this is called. In the common case
        # the pipe is already at EOF and the reader has finished; close() just
        # joins it. If a descendant still holds the write end, close() stops the
        # reader within one poll interval rather than waiting for that descendant.
        self.close()
        with self._lock:
            data = bytes(self._buffer)
            truncated = self._truncated
        content = data.decode("utf-8", errors="replace").strip()
        if len(content) > max_chars:
            content = content[-max_chars:]
            truncated = True
        if truncated:
            return "...(truncated)...\n" + content
        return content


@dataclass
class _LocalJobProcess:
    active_process: subprocess.Popen | None
    temporary_directory: tempfile.TemporaryDirectory
    result_path: str
    function_fullname: str
    timeout: float
    # Hard deadline (monotonic clock) armed at submit-entry so the timeout covers
    # environment setup in addition to job execution. Always set at construction.
    deadline: float
    attempt_id: str | None = None
    stderr_reader: _BoundedStderrReader | None = None
    cancel_requested: bool = False
    timed_out: bool = False
    # Set True only once the job subprocess (not a setup subprocess) has been
    # launched. Used by cancel_job to decide whether a failed cancellation should
    # roll back cancel_requested.
    job_process_launched: bool = False
    finalizing: bool = False
    result: JobResult | None = None
    recovering: bool = False
    recovery_stopped: bool = False


class LocalJobExecutor(AbstractJobExecutor):
    """Default executor that runs jobs as local subprocesses.

    Args:
        config: Framework-level executor configuration.
    """

    def __init__(self, config: JobExecutorConfig) -> None:
        super().__init__(config)
        self._processes: dict[str, _LocalJobProcess] = {}
        # Protects:
        # - self._processes
        # - self._stopped
        # - mutable fields on _LocalJobProcess stored in self._processes
        # Never hold while blocking on process.wait().
        self._state_lock = threading.RLock()
        # A runner pairs submit and wait on one thread. Recovery may remove that attempt's
        # record from the shared job-ID index before its monitor resumes.
        self._submission = threading.local()
        self._stopped = False

    @property
    def supports_direct_provider_models(self) -> bool:
        # Local jobs run as subprocesses on the server host and inherit its environment, so they
        # can reach direct-provider (non-Gateway) model URIs. This is only consulted for a remote
        # executor (a local executor is not remote), but set it accurately for semantic clarity.
        return True

    def _effective_timeout(self, timeout: float | None) -> float:
        return timeout if timeout is not None else self.config.default_timeout

    def _finalize_record(self, job_id: str, record: _LocalJobProcess) -> None:
        with self._state_lock:
            if self._processes.get(job_id) is record:
                self._processes.pop(job_id, None)
        if record.stderr_reader is not None:
            record.stderr_reader.close()
        record.temporary_directory.cleanup()

    def _bind_stopped_cleanup(self, job_id: str) -> Callable[[], None] | None:
        with self._state_lock:
            record = self._processes.get(job_id)
            if record is None or (record.result is None and not record.recovery_stopped):
                return None
        return lambda: self._finalize_record(job_id, record)

    def _run_setup_command(
        self,
        job_id: str,
        record: _LocalJobProcess,
        setup_command: _PreparedJobSetupCommand,
    ) -> None:
        with _guard_managed_launch(), self._state_lock:
            if self._processes.get(job_id) is not record or record.cancel_requested:
                raise _LocalJobSubmissionCanceled
            if time.monotonic() >= record.deadline:
                record.timed_out = True
                raise _LocalJobSubmissionTimedOut

            process = _exec_cmd(
                setup_command.command,
                cwd=setup_command.cwd,
                extra_env=setup_command.extra_env,
                capture_output=False,
                synchronous=False,
                start_new_session=True,
            )
            record.active_process = process

        # The hard deadline was armed at submission start, so it bounds the total
        # setup + execution time. Enforce the remaining budget on this setup phase.
        remaining_timeout = max(record.deadline - time.monotonic(), 0.0)
        try:
            returncode = process.wait(timeout=remaining_timeout)
        except subprocess.TimeoutExpired:
            with self._state_lock:
                record.timed_out = True
                _kill_process(process)
            process.wait(timeout=5)
            if record.attempt_id is not None:
                _verify_process_group_stopped(process, wait=True)
            with self._state_lock:
                if record.active_process is process:
                    record.active_process = None
            raise _LocalJobSubmissionTimedOut

        if record.attempt_id is not None:
            _verify_process_group_stopped(process, wait=record.cancel_requested)
        with self._state_lock:
            if record.active_process is process:
                record.active_process = None
            is_active = self._processes.get(job_id) is record
            cancel_requested = record.cancel_requested

        if not is_active or cancel_requested:
            raise _LocalJobSubmissionCanceled
        if returncode != 0:
            raise ShellCommandException.from_completed_process(
                subprocess.CompletedProcess(process.args, returncode)
            )

    def submit_job(
        self,
        job_id: str,
        job_name: str,
        fn_fullname: str,
        params: dict[str, Any],
        context: JobExecutionContext,
        python_env: _PythonEnv | None = None,
        timeout: float | None = None,
    ) -> None:
        if context.job_id != job_id:
            raise MlflowException.invalid_parameter_value(
                f"Job ID mismatch: context.job_id={context.job_id!r} does not match {job_id!r}"
            )

        submission = _managed_submission.get()
        effective_timeout = self._effective_timeout(timeout)
        try:
            workdir = tempfile.TemporaryDirectory()
        except OSError as exc:
            if submission is not None:
                raise _UnsubmittedJobError from exc
            raise
        record = _LocalJobProcess(
            active_process=None,
            temporary_directory=workdir,
            result_path="",
            function_fullname=fn_fullname,
            timeout=effective_timeout,
            # Arm the hard deadline before any setup work so the timeout covers
            # environment setup in addition to job execution.
            deadline=time.monotonic() + effective_timeout,
            attempt_id=submission.attempt_id if submission is not None else None,
        )
        with self._state_lock:
            if self._stopped:
                record.temporary_directory.cleanup()
                raise MlflowException("LocalJobExecutor is stopped and cannot accept new jobs.")
            if job_id in self._processes:
                record.temporary_directory.cleanup()
                raise MlflowException.invalid_parameter_value(
                    f"Job {job_id!r} is already being managed by LocalJobExecutor."
                )
            self._processes[job_id] = record
        self._submission.job = (job_id, record)

        try:
            function = _load_function(fn_fullname)
            if not hasattr(function, "_job_fn_metadata"):
                raise MlflowException.invalid_parameter_value(
                    f"The job function {fn_fullname} is not decorated by 'mlflow.server.jobs.job'."
                )
            transient_error_classes = function._job_fn_metadata.transient_error_classes

            normalized_python_env = _normalize_python_env(python_env)
            extra_envs = {
                MLFLOW_TRACKING_URI.name: context.tracking_uri,
                MLFLOW_GATEWAY_URI.name: context.gateway_uri or context.tracking_uri,
            }

            with self._state_lock:
                if self._processes.get(job_id) is not record or record.cancel_requested:
                    raise _LocalJobSubmissionCanceled

            # _prepare_job_subprocess only reads this record's own temporary
            # directory and never mutates shared executor state, so it runs
            # outside _state_lock. Holding the lock across its file I/O (and the
            # module import already performed above) would serialize other jobs'
            # submit/cancel behind this job's setup. A cancel that races in is
            # still honored: _run_setup_command re-checks cancellation under the
            # lock before launching anything.
            prepared_subprocess = _prepare_job_subprocess(
                function_fullname=fn_fullname,
                params=params,
                python_env=normalized_python_env,
                transient_error_classes=transient_error_classes,
                tmpdir=record.temporary_directory.name,
                job_id=job_id,
                job_name=job_name,
                workspace=context.workspace,
                extra_envs=extra_envs,
            )
            record.result_path = prepared_subprocess.result_path

            for setup_command in prepared_subprocess.setup_commands:
                self._run_setup_command(job_id, record, setup_command)

            with _guard_managed_launch(), self._state_lock:
                if self._processes.get(job_id) is not record or record.cancel_requested:
                    raise _LocalJobSubmissionCanceled
                if time.monotonic() >= record.deadline:
                    record.timed_out = True
                    raise _LocalJobSubmissionTimedOut

                # Capture the job subprocess stderr so a diagnostic tail can be
                # surfaced if the subprocess crashes, and forwarded to the server's
                # stderr. A background reader drains the pipe into a bounded buffer,
                # which both avoids deadlocking process.wait() (an unread PIPE stalls
                # once its buffer fills) and caps how much stderr the server holds in
                # memory.
                process = subprocess.Popen(
                    prepared_subprocess.command,
                    env=prepared_subprocess.env,
                    stderr=subprocess.PIPE,
                    start_new_session=True,
                )
                record.active_process = process
                record.job_process_launched = True
                record.stderr_reader = _BoundedStderrReader(process.stderr, job_id=job_id)
        except _LocalJobSubmissionCanceled:
            return
        except _LocalJobSubmissionTimedOut:
            # The record is intentionally left in place (with timed_out=True) so
            # wait_for_job can report a TIMEOUT result to the caller.
            return
        except Exception as exc:
            if record.active_process is None:
                self._finalize_record(job_id, record)
                if submission is not None and not isinstance(exc, _JobLaunchRejected):
                    raise _UnsubmittedJobError from exc
            raise

    def wait_for_job(self, job_id: str) -> JobResult:
        stopped = self._wait_for_managed_job(job_id)
        stopped.acknowledge()
        assert stopped.result is not None
        return stopped.result

    def _wait_for_managed_job(self, job_id: str) -> _StoppedJob:
        submitted_id, record = getattr(self._submission, "job", (None, None))
        if submitted_id == job_id:
            del self._submission.job
        else:
            with self._state_lock:
                record = self._processes.get(job_id)

        if record is None:
            raise MlflowException.invalid_parameter_value(
                f"Unknown job ID for LocalJobExecutor: {job_id!r}"
            )

        result = self._wait(job_id, record)
        with self._state_lock:
            if record.recovering and record.result is None and record.attempt_id is not None:
                raise MlflowException(f"Local job {job_id!r} is being stopped for recovery")
            if not record.recovering:
                record.result = result
        return _StoppedJob(result, lambda: self._finalize_record(job_id, record))

    def _wait(self, job_id: str, record: _LocalJobProcess) -> JobResult:
        process = record.active_process
        if process is None:
            if record.cancel_requested:
                return JobResult(status=JobStatus.CANCELED)

            if record.timed_out:
                return JobResult(
                    status=JobStatus.TIMEOUT,
                    error_message=(
                        f"Local job {job_id!r} ({record.function_fullname}) timed out after "
                        f"{record.timeout} seconds during environment setup."
                    ),
                )

            return JobResult(
                status=JobStatus.FAILED,
                error_message=(
                    f"The local subprocess for job {job_id!r} "
                    f"({record.function_fullname}) was never started."
                ),
            )

        remaining_timeout = max(record.deadline - time.monotonic(), 0.0)
        timed_out = False
        try:
            process.wait(timeout=remaining_timeout)
            timed_out = time.monotonic() >= record.deadline
        except subprocess.TimeoutExpired:
            timed_out = True

        if timed_out:
            with self._state_lock:
                if record.result is not None:
                    return record.result
                cancel_requested = record.cancel_requested
                _kill_process(process)
            status = JobStatus.CANCELED if cancel_requested else JobStatus.TIMEOUT
            process.wait(timeout=5)
            if record.attempt_id is not None:
                _verify_process_group_stopped(process, wait=True)
            return JobResult(
                status=status,
                error_message=(
                    None
                    if cancel_requested
                    else (
                        f"Local job {job_id!r} ({record.function_fullname}) "
                        f"timed out after {record.timeout} seconds."
                    )
                ),
            )

        if record.attempt_id is not None:
            _verify_process_group_stopped(process, wait=record.cancel_requested)
        with self._state_lock:
            if record.result is not None:
                return record.result
            if record.cancel_requested:
                return JobResult(status=JobStatus.CANCELED)
            if record.finalizing:
                raise MlflowException(f"Local job {job_id!r} is still finalizing")
            record.finalizing = True

        return self._finish_result(record, process)

    def _finish_result(self, record: _LocalJobProcess, process: subprocess.Popen) -> JobResult:
        try:
            result = self._read_result(record, process)
            with self._state_lock:
                record.result = result
            return result
        finally:
            with self._state_lock:
                record.finalizing = False

    def _read_result(self, record: _LocalJobProcess, process: subprocess.Popen) -> JobResult:
        if process.returncode != 0:
            # Read the captured stderr before _finalize_record joins the reader.
            stderr_tail = record.stderr_reader.tail() if record.stderr_reader else ""
            error_message = (
                "The subprocess that executes job function "
                f"{record.function_fullname} exited with error code {process.returncode}"
            )
            if stderr_tail:
                error_message += f"\nSubprocess stderr (tail):\n{stderr_tail}"
            return JobResult(status=JobStatus.FAILED, error_message=error_message)

        try:
            subprocess_result = _SubprocessJobResult.load(record.result_path)
        except Exception as exc:
            stderr_tail = record.stderr_reader.tail() if record.stderr_reader else ""
            error_message = (
                "Failed to load the local subprocess result for "
                f"{record.function_fullname}: {exc!r}"
            )
            if stderr_tail:
                error_message += f"\nSubprocess stderr (tail):\n{stderr_tail}"
            return JobResult(status=JobStatus.FAILED, error_message=error_message)

        if subprocess_result.succeeded:
            return JobResult(status=JobStatus.SUCCEEDED, result=subprocess_result.result)

        return JobResult(
            status=JobStatus.FAILED,
            error_message=subprocess_result.error,
            is_transient_error=bool(subprocess_result.is_transient_error),
        )

    def cancel_job(self, job_id: str) -> None:
        with self._state_lock:
            record = self._processes.get(job_id)
            if record is None or record.cancel_requested:
                return

            record.cancel_requested = True
            process = record.active_process
            cancellation_delivered = _kill_process(process)
            # Only roll back the cancellation when a live job subprocess failed to
            # receive the signal. During environment setup active_process may be a
            # transient setup subprocess (or briefly None between setup steps), so
            # a rolled-back flag there would let submit_job go on to launch the job
            # after cancel_job returned, leaking a process the caller asked to stop.
            # Latch cancellation until the job subprocess itself is running.
            if record.job_process_launched and process is not None and not cancellation_delivered:
                record.cancel_requested = False

    def recover_jobs(self, unfinished_job_ids: list[str]) -> list[JobRecoveryResult]:
        results = []
        for job_id in unfinished_job_ids:
            result = self._bind_recovery(job_id)()
            if isinstance(result, _StoppedJob):
                result.acknowledge()
                result = JobRecoveryResult(job_id, "requeue")
            results.append(result)
        return results

    def _bind_recovery(
        self, job_id: str, *, attempt_id: str | None = None, timed_out: bool = False
    ) -> Callable[[], JobRecoveryResult | _StoppedJob]:
        with self._state_lock:
            record = self._processes.get(job_id)

        def acknowledge():
            self._finalize_record(job_id, record)

        def recover() -> JobRecoveryResult | _StoppedJob:
            with self._state_lock:
                if (
                    record is None
                    or (attempt_id is not None and record.attempt_id != attempt_id)
                    or self._processes.get(job_id) is not record
                ):
                    return JobRecoveryResult(
                        job_id, "fail", "The original local process could not be inspected."
                    )
                if record.result is not None or record.recovery_stopped:
                    return _StoppedJob(record.result, acknowledge)
                if record.finalizing:
                    raise MlflowException(f"Local job {job_id!r} is still finalizing")
                process = record.active_process
                exited = (
                    record.job_process_launched
                    and process is not None
                    and process.poll() is not None
                    and not record.cancel_requested
                    and not record.recovering
                )
                if exited:
                    _verify_process_group_stopped(process)
                    # poll() proves exit, not that it happened before the deadline.
                    if timed_out or time.monotonic() >= record.deadline:
                        record.result = JobResult(JobStatus.TIMEOUT)
                        return _StoppedJob(record.result, acknowledge)
                    record.finalizing = True
                else:
                    # The setup and launch paths check this latch under the same lock.
                    record.recovering = record.cancel_requested = True
                    if (
                        process is not None
                        and not _kill_process(process)
                        and process.poll() is None
                    ):
                        raise MlflowException(f"Could not stop local process for job {job_id}")

            if exited:
                return _StoppedJob(self._finish_result(record, process), acknowledge)
            if process is not None:
                process.wait(timeout=5)
                _verify_process_group_stopped(process, wait=True)
            with self._state_lock:
                record.recovery_stopped = True
            return _StoppedJob(None, acknowledge)

        return recover

    def stop_executor(self) -> None:
        with self._state_lock:
            self._stopped = True
            records = list(self._processes.items())
            for _, record in records:
                record.cancel_requested = True
                _kill_process(record.active_process)

        for job_id, record in records:
            _reap_process(record.active_process)
            self._finalize_record(job_id, record)

    def check_requirements(self) -> None:
        if os.name == "nt":
            raise MlflowException("MLflow job backend does not support Windows system.")
