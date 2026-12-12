from unittest.mock import patch

import pytest

import mlflow
from mlflow import MlflowClient
from mlflow.entities import LoggedModelInput
from mlflow.exceptions import MlflowException
from mlflow.mcp.request_context import ServerToolContext
from mlflow.mcp.tools.runs import (
    create_run,
    delete_run,
    describe_run,
)
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.mlflow_tags import (
    MLFLOW_PARENT_RUN_ID,
    MLFLOW_RUN_NOTE,
    MLFLOW_SOURCE_NAME,
    MLFLOW_USER,
)


@pytest.fixture
def experiment_id():
    return MlflowClient().create_experiment("exp")


def test_create_run_uses_the_client_and_leaves_fluent_state_alone(ctx, experiment_id):
    created = create_run(
        ctx,
        experiment_id=experiment_id,
        run_name="baseline",
        description="first try",
        tags={"env": "prod"},
        status="failed",
    )
    assert created.status == "FAILED"
    assert created.run_name == "baseline"
    assert mlflow.active_run() is None
    assert mlflow.tracking.fluent._active_experiment_id is None

    run = MlflowClient().get_run(created.run_id)
    assert run.info.status == "FAILED"
    assert run.info.end_time is not None
    assert run.data.tags["env"] == "prod"
    assert run.data.tags[MLFLOW_RUN_NOTE] == "first try"
    # Created from the caller's machine: local context tags, like ``mlflow.start_run``.
    assert MLFLOW_SOURCE_NAME in run.data.tags
    assert MLFLOW_USER in run.data.tags


def test_create_run_over_http_without_identity_does_not_use_the_server_user(experiment_id):
    created = create_run(
        ServerToolContext(_get_store(), None, lambda: None), experiment_id=experiment_id
    )
    run = MlflowClient().get_run(created.run_id)
    assert run.info.user_id == "unknown"
    assert MLFLOW_USER not in run.data.tags


@pytest.mark.parametrize(
    "parent_arguments",
    [
        lambda parent: {"parent_run_id": parent},
        lambda parent: {"tags": {MLFLOW_PARENT_RUN_ID: parent}},
    ],
    ids=["argument", "tag-object"],
)
def test_create_run_nests_under_parent(ctx, experiment_id, parent_arguments):
    parent = create_run(ctx, experiment_id=experiment_id)
    child = create_run(ctx, experiment_id=experiment_id, **parent_arguments(parent.run_id))
    tags = MlflowClient().get_run(child.run_id).data.tags
    assert tags[MLFLOW_PARENT_RUN_ID] == parent.run_id

    # Every way of naming the parent goes through the same validation.
    with pytest.raises(MlflowException, match="no-such-run"):
        create_run(ctx, experiment_id=experiment_id, **parent_arguments("no-such-run"))
    delete_run(ctx, parent.run_id)
    with pytest.raises(MlflowException, match="deleted state"):
        create_run(ctx, experiment_id=experiment_id, **parent_arguments(parent.run_id))


def test_create_run_rejects_a_parent_argument_and_tag_that_disagree(ctx, experiment_id):
    parent = create_run(ctx, experiment_id=experiment_id)
    other = create_run(ctx, experiment_id=experiment_id)
    with pytest.raises(MlflowException, match="name different runs"):
        create_run(
            ctx,
            experiment_id=experiment_id,
            parent_run_id=parent.run_id,
            tags={MLFLOW_PARENT_RUN_ID: other.run_id},
        )
    child = create_run(
        ctx,
        experiment_id=experiment_id,
        parent_run_id=parent.run_id,
        tags={MLFLOW_PARENT_RUN_ID: parent.run_id},
    )
    assert MlflowClient().get_run(child.run_id).data.tags[MLFLOW_PARENT_RUN_ID] == parent.run_id


@pytest.mark.parametrize(
    "target", [{"experiment_id": "0"}, {"experiment_name": "Default"}, {"experiment_name": "new"}]
)
def test_parent_must_belong_to_target_experiment(ctx, experiment_id, target):
    parent = create_run(ctx, experiment_id=experiment_id)
    with pytest.raises(
        MlflowException, match=r"^The parent run must belong to the requested experiment\.$"
    ):
        create_run(ctx, parent_run_id=parent.run_id, **target)
    assert MlflowClient().get_experiment_by_name("new") is None
    assert MlflowClient().search_runs(["0"]) == []


def test_failed_run_creation_reports_new_experiment(ctx):
    with patch.object(
        TrackingServiceClient, "create_run", side_effect=MlflowException("creation failed")
    ) as create:
        with pytest.raises(MlflowException, match="creation failed") as exc:
            create_run(ctx, experiment_name="new")
        create.assert_called_once()
    experiment_id = MlflowClient().get_experiment_by_name("new").experiment_id
    assert f"Created experiment {experiment_id}, but run creation failed" in str(exc.value)


def test_failed_finalization_reports_created_run(ctx, experiment_id):
    with patch.object(
        ctx.tracking.store,
        "update_run_info",
        side_effect=MlflowException.invalid_parameter_value("bad update"),
    ) as update:
        with pytest.raises(MlflowException, match="bad update") as exc:
            create_run(ctx, experiment_id=experiment_id)
        update.assert_called_once()
    (created,) = MlflowClient().search_runs([experiment_id])
    assert f"Created run {created.info.run_id}, but could not finalize" in str(exc.value)
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "exactly one of experiment_id or experiment_name"),
        ({"experiment_id": "0", "experiment_name": "Default"}, "exactly one of"),
        ({"experiment_id": "0", "status": "RUNNING"}, "Invalid status"),
        (
            {"experiment_id": "0", "tags": {MLFLOW_RUN_NOTE: "x"}, "description": "y"},
            "Description is already set",
        ),
    ],
)
def test_create_run_validates_inputs(ctx, kwargs, match):
    with pytest.raises(MlflowException, match=match):
        create_run(ctx, **kwargs)


@pytest.mark.parametrize("status", ["RUNNING", "typo"])
def test_invalid_final_status_does_not_create_experiment(ctx, status):
    with pytest.raises(MlflowException, match="Invalid status"):
        create_run(ctx, experiment_name="should-not-exist", status=status)
    assert MlflowClient().get_experiment_by_name("should-not-exist") is None


@pytest.mark.parametrize("visible", [True, False])
def test_concurrent_experiment_creation_only_reuses_a_visible_experiment(ctx, visible):
    winner = MlflowClient().create_experiment("shared")
    experiment = MlflowClient().get_experiment(winner)
    with patch.object(
        TrackingServiceClient,
        "get_experiment_by_name",
        side_effect=[None, experiment if visible else None],
    ) as lookup:
        if visible:
            assert create_run(ctx, experiment_name="shared").experiment_id == winner
        else:
            with pytest.raises(MlflowException, match="already exists") as exc:
                create_run(ctx, experiment_name="shared")
            assert exc.value.error_code == "RESOURCE_ALREADY_EXISTS"
        assert lookup.call_count == 2


def test_describe_run_serializes_logged_model_inputs(ctx, experiment_id):
    client = MlflowClient()
    run_id = client.create_run(experiment_id).info.run_id
    model_id = client.create_logged_model(experiment_id).model_id
    client.log_inputs(run_id, models=[LoggedModelInput(model_id)])

    assert [m.model_id for m in describe_run(ctx, run_id).run.inputs.model_inputs] == [model_id]
