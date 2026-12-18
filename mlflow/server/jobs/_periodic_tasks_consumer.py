"""
This module is used for launching the periodic tasks Huey consumer.

This is a dedicated consumer that only runs periodic tasks (like the online scoring scheduler).
It is launched by the job runner and runs in a separate process from job execution consumers.
"""

import logging
import os
import threading

from mlflow.exceptions import MlflowException
from mlflow.server.constants import PERIODIC_TASKS_LEASE_KEY, PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR
from mlflow.server.jobs.executor_registry import warm_executor_registry_in_background
from mlflow.server.jobs.logging_utils import configure_logging_for_jobs
from mlflow.server.jobs.utils import (
    HUEY_PERIODIC_TASKS_INSTANCE_KEY,
    _exit_when_orphaned,
    _get_or_init_huey_instance,
    _uses_single_scheduler,
    register_periodic_tasks,
)
from mlflow.store.jobs.abstract_store import SchedulerLeaseOwner

_logger = logging.getLogger(__name__)

lease_token = os.environ.pop(PERIODIC_TASKS_LEASE_TOKEN_ENV_VAR, None)
if not lease_token and not _uses_single_scheduler():
    raise MlflowException("Cannot start the periodic-tasks consumer without a lease token.")

# Configure Python logging to suppress noisy job logs
configure_logging_for_jobs()

# Ensure the subprocess exits if its original parent dies and it gets reparented.
# The direct parent is the job runner for the configured execution engine.
threading.Thread(
    target=_exit_when_orphaned,
    name="exit_when_orphaned",
    daemon=True,
).start()

huey_instance = _get_or_init_huey_instance(HUEY_PERIODIC_TASKS_INSTANCE_KEY).instance

scheduler_owner = (
    SchedulerLeaseOwner(PERIODIC_TASKS_LEASE_KEY, lease_token) if lease_token else None
)
register_periodic_tasks(huey_instance, scheduler_owner=scheduler_owner)

# The online scoring scheduler submits jobs from this process.
try:
    warm_executor_registry_in_background()
except Exception:
    _logger.warning("Could not start checking the job executor backends", exc_info=True)
