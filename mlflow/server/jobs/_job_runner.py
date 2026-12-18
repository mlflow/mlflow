"""
This module is used for launching the job runner process.

The job runner will:
* enqueue all unfinished huey tasks when MLflow server is down last time.
* Watch the `_MLFLOW_HUEY_STORAGE_PATH` path,
  if new files (named like `XXX.mlflow-huey-store`) are created,
  it means a new Huey queue is created, then the job runner
  launches an individual Huey consumer process for each Huey queue.
  See module `mlflow/server/jobs/_huey_consumer.py` for details of Huey consumer.
* Initialize periodic tasks on a dedicated Huey instance.
"""

import logging
import os

from mlflow.server.constants import MLFLOW_SERVER_UP_TIME
from mlflow.server.jobs.utils import (
    _enqueue_unfinished_jobs,
    _job_name_to_fn_fullname_map,
    _job_runner_stop_event,
    _launch_huey_consumer,
    _periodic_tasks_consumer_if_enabled,
)

if __name__ == "__main__":
    server_up_time = int(os.environ[MLFLOW_SERVER_UP_TIME])
    stop_event = _job_runner_stop_event()

    for job_name in _job_name_to_fn_fullname_map:
        try:
            _launch_huey_consumer(job_name)
        except Exception as e:
            logging.warning(f"Launch Huey consumer for {job_name} jobs failed, root cause: {e!r}")

    with _periodic_tasks_consumer_if_enabled(stop_event):
        if not stop_event.wait(10):  # Wait for the Huey consumers to launch.
            try:
                _enqueue_unfinished_jobs(server_up_time)
            except Exception:
                logging.exception("Huey job recovery failed at startup; continuing.")
        stop_event.wait()
