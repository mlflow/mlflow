from typing import Annotated

from pydantic import Field

from mlflow.entities import LifecycleStage, RunStatus, ViewType
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import StdioToolContext, ToolContext
from mlflow.mcp.tools._types import (
    CreatedRun,
    LinkedTraces,
    OrderBy,
    PageToken,
    RunRef,
    View,
)
from mlflow.protos import service_pb2
from mlflow.protos.databricks_pb2 import ErrorCode
from mlflow.store.tracking import MAX_TRACE_LINKS_PER_REQUEST, SEARCH_MAX_RESULTS_DEFAULT
from mlflow.tracking.context.registry import resolve_tags
from mlflow.utils.mlflow_tags import MLFLOW_PARENT_RUN_ID, MLFLOW_RUN_NOTE, MLFLOW_USER
from mlflow.utils.time import get_current_time_millis

_TERMINAL_STATUSES = {
    RunStatus.to_string(status): status
    for status in RunStatus.all_status()
    if RunStatus.is_terminated(status)
}


def list_runs(
    ctx: ToolContext,
    /,
    experiment_id: Annotated[str, Field(description="ID of the experiment to list runs of.")],
    view: View = "active_only",
    max_results: Annotated[
        int | None,
        Field(
            description="Runs per page (1–1000; default 1000).", ge=1, le=SEARCH_MAX_RESULTS_DEFAULT
        ),
    ] = SEARCH_MAX_RESULTS_DEFAULT,
    page_token: PageToken = None,
    filter_string: Annotated[
        str | None,
        Field(description="Search filter, e.g. \"metrics.rmse < 1 and params.model = 'tree'\"."),
    ] = None,
    order_by: OrderBy = None,
    include_metrics: Annotated[
        bool,
        Field(description="Include the latest metrics in each run's data. Omitted by default."),
    ] = False,
) -> service_pb2.SearchRuns.Response:
    """List the runs of an experiment, newest first unless ``order_by`` is given."""
    page = ctx.tracking.search_runs(
        experiment_ids=[experiment_id],
        filter_string=filter_string or "",
        run_view_type=ViewType.from_string(view),
        max_results=SEARCH_MAX_RESULTS_DEFAULT if max_results is None else max_results,
        order_by=order_by,
        page_token=page_token,
    )
    response = service_pb2.SearchRuns.Response(
        runs=[run.to_proto() for run in page],
        next_page_token=page.token or None,
    )
    if not include_metrics:
        for run in response.runs:
            run.data.ClearField("metrics")
    return response


def delete_run(
    ctx: ToolContext,
    /,
    run_id: Annotated[str, Field(description="ID of the run to delete.")],
) -> RunRef:
    """
    Mark a run for deletion. A deleted run can be restored with ``restore_run`` until it is
    permanently deleted.
    """
    ctx.tracking.delete_run(run_id)
    return RunRef(run_id=run_id)


def restore_run(
    ctx: ToolContext,
    /,
    run_id: Annotated[str, Field(description="ID of the run to restore.")],
) -> RunRef:
    """Restore a deleted run."""
    ctx.tracking.restore_run(run_id)
    return RunRef(run_id=run_id)


def describe_run(
    ctx: ToolContext,
    /,
    run_id: Annotated[str, Field(description="ID of the run to describe.")],
) -> service_pb2.GetRun.Response:
    """Get a run's details: info, latest metrics, params, tags, inputs and outputs."""
    return service_pb2.GetRun.Response(run=ctx.tracking.get_run(run_id).to_proto())


def _run_tags(ctx: ToolContext, user_tags: dict[str, str]) -> dict[str, str]:
    if isinstance(ctx, StdioToolContext):
        # The stdio server runs on the caller's machine: resolve the same context tags (user,
        # source, git commit) as ``mlflow.start_run``.
        return resolve_tags(user_tags)
    # Served over HTTP the process belongs to the tracking server, so its local context says
    # nothing about the caller. The run is attributed to the authenticated user instead.
    tags = dict(user_tags)
    if ctx.username is not None:
        tags[MLFLOW_USER] = ctx.username
    return tags


def create_run(
    ctx: ToolContext,
    /,
    experiment_id: Annotated[
        str | None,
        Field(
            description="ID of the experiment to create the run in. Give this or experiment_name."
        ),
    ] = None,
    experiment_name: Annotated[
        str | None,
        Field(
            description="Name of the experiment to create the run in; created when missing. "
            "Give this or experiment_id."
        ),
    ] = None,
    run_name: Annotated[str | None, Field(description="Human-readable name for the run.")] = None,
    description: Annotated[
        str | None, Field(description="Longer description of what the run represents.")
    ] = None,
    tags: Annotated[
        dict[str, str] | None,
        Field(description="Run tags as a mapping of names to values."),
    ] = None,
    status: Annotated[
        str,
        Field(
            description="Final status of the run: FINISHED (default), FAILED or KILLED. "
            "Case-insensitive."
        ),
    ] = "FINISHED",
    parent_run_id: Annotated[
        str | None, Field(description="ID of a parent run in the same experiment.")
    ] = None,
) -> CreatedRun:
    """
    Create a run and immediately end it with the given status, e.g. to record a completed
    experiment.
    """
    if (experiment_id is None) == (experiment_name is None):
        raise MlflowException.invalid_parameter_value(
            "Must specify exactly one of experiment_id or experiment_name."
        )
    # CreateRun doesn't take a final status. Reject it before creating a run or experiment.
    final_status = _TERMINAL_STATUSES.get(status.upper())
    if final_status is None:
        raise MlflowException.invalid_parameter_value(
            f"Invalid status '{status}'. Must be one of {', '.join(_TERMINAL_STATUSES)}."
        )
    user_tags = dict(tags or {})
    if description:
        if MLFLOW_RUN_NOTE in user_tags:
            raise MlflowException.invalid_parameter_value(
                f"Description is already set via the tag {MLFLOW_RUN_NOTE} in tags."
            )
        user_tags[MLFLOW_RUN_NOTE] = description

    # Resolve both spellings through the same authorized GetRun operation.
    if (
        parent_run_id is not None
        and user_tags.setdefault(MLFLOW_PARENT_RUN_ID, parent_run_id) != parent_run_id
    ):
        raise MlflowException.invalid_parameter_value(
            f"parent_run_id '{parent_run_id}' and the {MLFLOW_PARENT_RUN_ID} tag "
            f"'{user_tags[MLFLOW_PARENT_RUN_ID]}' name different runs."
        )

    client = ctx.tracking
    parent_experiment_id = None
    if (parent_run_id := user_tags.get(MLFLOW_PARENT_RUN_ID)) is not None:
        parent_run = client.get_run(parent_run_id)
        if parent_run.info.lifecycle_stage == LifecycleStage.DELETED:
            raise MlflowException.invalid_parameter_value(
                f"Cannot create a run under parent run with ID {parent_run_id} because it is in "
                "the deleted state."
            )
        parent_experiment_id = parent_run.info.experiment_id

    created_experiment = False
    if experiment_name is not None:
        if experiment := client.get_experiment_by_name(experiment_name):
            experiment_id = experiment.experiment_id
        elif parent_experiment_id is None:
            try:
                experiment_id = client.create_experiment(experiment_name)
                created_experiment = True
            except MlflowException as exc:
                if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise
                # Another caller created it after our lookup. Don't assume we can read it.
                if (experiment := client.get_experiment_by_name(experiment_name)) is None:
                    raise
                experiment_id = experiment.experiment_id

    if parent_experiment_id is not None and experiment_id != parent_experiment_id:
        raise MlflowException.invalid_parameter_value(
            "The parent run must belong to the requested experiment."
        )

    try:
        run = client.create_run(experiment_id, tags=_run_tags(ctx, user_tags), run_name=run_name)
    except MlflowException as exc:
        if not created_experiment:
            raise
        raise MlflowException(
            f"Created experiment {experiment_id}, but run creation failed: {exc}",
            ErrorCode.Value(exc.error_code),
        ) from exc
    try:
        client.store.update_run_info(run.info.run_id, final_status, get_current_time_millis(), None)
    except MlflowException as exc:
        raise MlflowException(
            f"Created run {run.info.run_id}, but could not finalize its status: {exc}",
            ErrorCode.Value(exc.error_code),
        ) from exc
    return CreatedRun(
        run_id=run.info.run_id,
        experiment_id=run.info.experiment_id,
        run_name=run.info.run_name,
        status=RunStatus.to_string(final_status),
    )


def link_traces_to_run(
    ctx: ToolContext,
    /,
    run_id: Annotated[str, Field(description="ID of the run to link the traces to.")],
    trace_ids: Annotated[
        list[str],
        Field(
            description="IDs of the traces to link.",
            min_length=1,
            json_schema_extra={"maxItems": MAX_TRACE_LINKS_PER_REQUEST},
        ),
    ],
) -> LinkedTraces:
    """Link traces to an existing run."""
    ctx.tracking.link_traces_to_run(trace_ids, run_id)
    return LinkedTraces(run_id=run_id, trace_ids=trace_ids)
