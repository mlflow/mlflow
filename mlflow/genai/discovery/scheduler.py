"""The dispatcher that turns a saved detection schedule into runs.

Registered as a periodic task, it wakes every 15 minutes, finds the experiments carrying a
schedule, and submits one detection job for each schedule whose next fire time has arrived. It
does no analysis itself: deciding what is due is cheap and must stay so, while detection is slow
and belongs in the job system where it is already bounded, retried and observable.
"""

from __future__ import annotations

import logging
import random
import time
from contextlib import nullcontext

from mlflow.entities.experiment import Experiment
from mlflow.entities.run_status import RunStatus
from mlflow.entities.run_tag import RunTag
from mlflow.entities.view_type import ViewType
from mlflow.environment_variables import MLFLOW_ENABLE_WORKSPACES
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import (
    FIRST_RUN_LOOKBACK_MS,
    SampleWindow,
    read_detection_checkpoint,
    sample_window,
)
from mlflow.genai.discovery.schedule import (
    POLL_INTERVAL_MS,
    DetectionSchedule,
    ScheduleModel,
    adopt_timing,
    claim_first_occurrence,
    claim_occurrence,
    due_occurrence_ms,
    read_detection_schedule,
    read_detection_schedule_state,
    reanchor_timing,
    scheduled_run_username,
    write_detection_schedule_state,
)
from mlflow.genai.discovery.settings import read_detection_settings
from mlflow.genai.discovery.utils import in_flight_scheduled_detection_run
from mlflow.store.tracking.abstract_store import AbstractStore
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_SCHEDULE,
)
from mlflow.utils.workspace_context import ServerWorkspaceContext

_logger = logging.getLogger(__name__)

# How many experiments one pass will dispatch, so an installation with a very large number of
# scheduled experiments spreads its work over several passes rather than overrunning one. Applied
# after shuffling the whole set, which is what keeps a schedule from being starved by always
# landing beyond it.
MAX_EXPERIMENTS_PER_PASS = 500

_EXPERIMENTS_PAGE_SIZE = 100

# Only experiments that carry a schedule tag at all are considered, so the cost of a pass tracks
# the number of scheduled experiments rather than the size of the installation.
_SCHEDULED_EXPERIMENTS_FILTER = f"tags.`{MLFLOW_ISSUE_DETECTION_SCHEDULE}` != ''"

# What the run history says about an occurrence whose key could not be used. Fixed text, because
# anyone who can read the experiment can read it, and the error it stands in for can name the
# stored secret or say how the server encrypts it. That error goes to the server log.
_UNUSABLE_KEY_REASON = (
    "Issue detection was skipped because the API key configured for this schedule could not be "
    "used. The schedule needs a usable key before issue detection can run again."
)


def _workspace_contexts():
    if not MLFLOW_ENABLE_WORKSPACES.get():
        return [nullcontext()]

    from mlflow.server.workspace_helpers import _get_workspace_store

    workspaces = list(_get_workspace_store().list_workspaces())
    if not workspaces:
        _logger.info("Issue detection scheduler found no workspaces; skipping.")
        return []

    # The dispatcher runs on a thread of the periodic-tasks consumer, next to other periodic
    # tasks, so each workspace is set for this thread only rather than in the process environment.
    return [ServerWorkspaceContext(workspace.name) for workspace in workspaces]


def _scheduled_experiments(store: AbstractStore) -> list[Experiment]:
    """
    Every active experiment carrying a detection schedule, shuffled.

    The whole set is read rather than the first page's worth. Stopping at the dispatch bound
    would shuffle only the experiments already fetched, and ``search_experiments`` orders them
    deterministically, so everything past the bound would never be anchored or dispatched at
    all. The set is small by construction -- one entry per experiment that has a schedule --
    which is how the online scoring scheduler reads its active scorers too.
    """
    experiments: list[Experiment] = []
    page_token = None
    while True:
        page = store.search_experiments(
            view_type=ViewType.ACTIVE_ONLY,
            max_results=_EXPERIMENTS_PAGE_SIZE,
            filter_string=_SCHEDULED_EXPERIMENTS_FILTER,
            page_token=page_token,
        )
        experiments.extend(page)
        if not (page_token := page.token):
            break
    # Shuffled before the dispatch bound is applied, so a pass that cannot reach all of them
    # drops a different subset every time rather than the same tail forever.
    random.shuffle(experiments)
    return experiments


def _provider_credentials(
    store: AbstractStore, model: ScheduleModel | None
) -> dict[str, str | None]:
    """
    The credential environment a scheduled run needs for its chosen model.

    Resolved from the secret the schedule names, not by searching the provider's secrets: on a
    server with more than one user, the newest secret for a provider is as likely to be a key
    somebody else saved for their own use. A schedule runs on the credential its owner chose or
    it does not run.

    Raises when the named secret can no longer be read -- deleted, or rotated by replacement --
    so the occurrence fails visibly instead of quietly falling back to a different key or to the
    server's environment, either of which bills someone who did not agree to it.

    An empty mapping means "nothing to deliver", which leaves the run on the server's own
    environment: an AI Gateway endpoint, which carries its own credential, or a schedule saved
    before the secret id was recorded.
    """
    from mlflow.genai.discovery.job import _fetch_provider_credentials

    if model is None or not (secret_id := model.credential_secret_id):
        return {}
    if not hasattr(store, "_get_decrypted_secret"):
        return {}
    return _fetch_provider_credentials(store, model.provider.lower(), secret_id)


def _record_unusable_key(
    store: AbstractStore,
    experiment_id: str,
    categories: list[str],
    model: str | None,
    window: SampleWindow,
) -> None:
    """
    Record an occurrence that was skipped because its key could not be used: a failed scheduled
    run carrying the reason.

    Without a run the experiment's history shows nothing, so a schedule that skips every
    occurrence looks the same as one that never fires.

    The run is finished before it is tagged. The dispatcher waits on a RUNNING run tagged as a
    scheduled detection run, so tagging first would let a failure part-way through hold up the
    schedule until the job timeout. Untagged, the run is neither waited on nor listed.
    """
    from mlflow.genai.discovery.job import _scheduled_run_tags

    tags = _scheduled_run_tags(categories, model, total_traces=0, window=window)
    tags[MLFLOW_ISSUE_DETECTION_ERROR] = _UNUSABLE_KEY_REASON
    now_ms = int(time.time() * 1000)
    # No user, as on the runs a scheduled job records.
    run_id = store.create_run(
        experiment_id, user_id="unknown", start_time=now_ms, tags=[], run_name=None
    ).info.run_id
    try:
        store.update_run_info(run_id, RunStatus.FAILED, end_time=now_ms, run_name=None)
        store.log_batch(
            run_id, metrics=[], params=[], tags=[RunTag(key, value) for key, value in tags.items()]
        )
    except Exception:
        # Left as it is, the run would sit in the experiment's run list explaining nothing.
        try:
            store.delete_run(run_id)
        except Exception:
            _logger.warning(
                "Could not remove run %s, left incomplete while recording a skipped issue "
                "detection occurrence for experiment %s",
                run_id,
                experiment_id,
                exc_info=True,
            )
        raise


def _submit_occurrence(
    store: AbstractStore,
    experiment: Experiment,
    schedule: DetectionSchedule,
    fire_time_ms: int,
) -> str:
    from mlflow.genai.discovery.job import run_scheduled_issue_detection_job
    from mlflow.server.jobs import submit_job

    # The window is fixed here, at claim time, so the occurrence covers exactly the stretch the
    # dispatcher decided it covers -- not whatever had arrived by the time a queued job ran.
    window = sample_window(
        read_detection_checkpoint(experiment),
        now_ms=fire_time_ms,
        first_run_lookback_ms=FIRST_RUN_LOOKBACK_MS[schedule.cadence.value],
    )
    settings = read_detection_settings(experiment)
    model = schedule.model.to_model_uri() if schedule.model else None
    try:
        credentials = _provider_credentials(store, schedule.model)
    except MlflowException:
        # Nothing is submitted, so the occurrence cannot run on another key or on the server's
        # environment. Recording it is best-effort: what the caller must see is why the key could
        # not be used, not why that could not be written down.
        try:
            _record_unusable_key(
                store, experiment.experiment_id, list(settings.categories), model, window
            )
        except Exception:
            _logger.warning(
                "Could not record that issue detection for experiment %s was skipped",
                experiment.experiment_id,
                exc_info=True,
            )
        raise
    submitted = submit_job(
        function=run_scheduled_issue_detection_job,
        params={
            "experiment_id": experiment.experiment_id,
            "window_lower_bound_ms": window.lower_bound_ms,
            "window_upper_bound_ms": window.now_ms,
            "categories": list(settings.categories),
            "instructions": settings.instructions,
            "trace_filter": schedule.to_filter_string(),
            "model": model,
            # Nobody is making a request when an occurrence fires, so on a server with
            # authentication the run calls an AI Gateway endpoint as the user recorded when the
            # schedule was saved.
            "username": scheduled_run_username(experiment, schedule),
        },
        extra_envs=credentials,
    )
    return submitted.job_id


def _dispatch_if_due(store: AbstractStore, experiment: Experiment, now_ms: int) -> None:
    schedule = read_detection_schedule(experiment)
    if schedule is None:
        return
    state = read_detection_schedule_state(experiment)
    if state is None:
        # First time this server has seen the schedule. Anchor it and wait: its first run belongs
        # at the next fire time, not the moment it was noticed.
        write_detection_schedule_state(
            store,
            experiment.experiment_id,
            claim_first_occurrence(now_ms, schedule),
        )
        return
    if state.timing != schedule.timing:
        if state.timing is None:
            # Dispatched before this server recorded timings. Written down without moving the
            # anchor, so an upgrade does not delay anybody's next occurrence, and then treated
            # as any other pass -- nothing about the schedule has actually changed.
            state = adopt_timing(state, schedule)
            write_detection_schedule_state(store, experiment.experiment_id, state)
        else:
            # The owner moved the schedule, and this pass is finding out afterwards. Anchored
            # at the previous pass rather than at this instant: that pass saw the old timing, so
            # the edit is no older than it, and anchoring here instead would step over an
            # occurrence the edit placed in between -- 16:00 chosen at 15:55, noticed now.
            # A save gets this exactly right on its own; see the schedule-state endpoint.
            state = reanchor_timing(state, schedule, now_ms - POLL_INTERVAL_MS)
            write_detection_schedule_state(store, experiment.experiment_id, state)
            _logger.info(
                "Issue detection schedule for experiment %s was retimed; its next occurrence is %s",
                experiment.experiment_id,
                state.next_fire_time_ms,
            )
    # Not returned after a re-anchor: an occurrence the edit placed between the previous pass and
    # this one is due now, and dispatching it here is what makes "16:00, chosen at 15:55" run at
    # 16:00 rather than tomorrow.
    fire_time_ms = due_occurrence_ms(schedule, state, now_ms)
    if fire_time_ms is None:
        return

    # Not claimed while the previous scheduled run is still going, so this occurrence is retried
    # on the next poll rather than lost. Waiting costs nothing because the watermark only advances
    # when a run finishes, so whenever this occurrence does run its window still reaches back
    # over everything it would have covered. Ad-hoc runs don't hold it up.
    if in_flight_run_id := in_flight_scheduled_detection_run(
        store, experiment.experiment_id, now_ms
    ):
        _logger.info(
            "Issue detection for experiment %s is due at %d but scheduled run %s is still going; "
            "leaving the occurrence unclaimed for a later pass",
            experiment.experiment_id,
            fire_time_ms,
            in_flight_run_id,
        )
        return

    # Claim before submitting. A crash between the two loses this occurrence rather than running
    # it twice, and losing one costs nothing: the watermark only advances when a run finishes, so
    # the next occurrence's window still covers the traces this one would have analyzed.
    write_detection_schedule_state(
        store,
        experiment.experiment_id,
        claim_occurrence(state, fire_time_ms, schedule, now_ms),
    )
    try:
        job_id = _submit_occurrence(store, experiment, schedule, fire_time_ms)
    except Exception:
        # The claim is already written, so this occurrence is skipped rather than retried. Said
        # here because the caller only sees "could not dispatch": without this, the one trace of
        # a lost occurrence is a claim with no matching submission, which reads like a silent
        # drop rather than the deliberate at-most-once behaviour above.
        _logger.warning(
            "Issue detection for experiment %s was claimed at fire time %d but not submitted, so "
            "this occurrence is skipped; the next one covers its traces",
            experiment.experiment_id,
            fire_time_ms,
        )
        raise
    _logger.info(
        "Submitted scheduled issue detection job %s for experiment %s (%s occurrence at %d)",
        job_id,
        experiment.experiment_id,
        schedule.cadence.value,
        fire_time_ms,
    )


def run_issue_detection_scheduler(now_ms: int | None = None) -> None:
    """
    Dispatch every issue-detection schedule whose fire time has arrived.

    One experiment's failure never stops the pass: a schedule that cannot be read or whose job
    cannot be submitted is logged and skipped, so one bad experiment tag cannot stop detection
    across an installation.

    Args:
        now_ms: The instant to evaluate schedules against. Defaults to now; a caller passes one
            to drive the clock in tests.
    """
    from mlflow.server.handlers import _get_tracking_store

    store = _get_tracking_store()
    now_ms = int(time.time() * 1000) if now_ms is None else now_ms
    for workspace_ctx in _workspace_contexts():
        with workspace_ctx:
            experiments = _scheduled_experiments(store)
            _logger.debug(
                "Issue detection scheduler found %d experiment(s) with a schedule",
                len(experiments),
            )
            if len(experiments) > MAX_EXPERIMENTS_PER_PASS:
                _logger.info(
                    "Issue detection scheduler is dispatching %d of %d scheduled experiments this "
                    "pass; the rest are picked up by later passes",
                    MAX_EXPERIMENTS_PER_PASS,
                    len(experiments),
                )
            for experiment in experiments[:MAX_EXPERIMENTS_PER_PASS]:
                try:
                    _dispatch_if_due(store, experiment, now_ms)
                except Exception:
                    _logger.exception(
                        "Could not dispatch issue detection for experiment %s",
                        experiment.experiment_id,
                    )
