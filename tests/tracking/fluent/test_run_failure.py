import re
from unittest import mock

import pytest

import mlflow
from mlflow import MlflowClient
from mlflow.utils.mlflow_tags import MLFLOW_RUN_ERROR
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH


@pytest.mark.parametrize("message", ["training failed", "", "line one\nline two", "x" * 9000])
def test_run_failure_reason(message):
    error = ValueError(message)
    with pytest.raises(ValueError, match=re.escape(message)) as raised:
        with mlflow.start_run() as run:
            raise error

    assert raised.value is error
    stored = MlflowClient().get_run(run.info.run_id)
    expected = f"ValueError: {message}"
    if len(expected) > MAX_TAG_VAL_LENGTH:
        expected = expected[: MAX_TAG_VAL_LENGTH - 3] + "..."
    assert stored.info.status == "FAILED"
    assert stored.data.tags[MLFLOW_RUN_ERROR] == expected
    assert mlflow.active_run() is None


def test_successful_run_has_no_failure_reason():
    with mlflow.start_run() as run:
        pass
    stored = MlflowClient().get_run(run.info.run_id)
    assert stored.info.status == "FINISHED"
    assert MLFLOW_RUN_ERROR not in stored.data.tags


def test_failure_reason_logging_does_not_mask_original_error():
    error = ValueError("training failed")
    with mock.patch.object(
        MlflowClient, "set_tag", side_effect=RuntimeError("unavailable")
    ) as set_tag_mock:
        with pytest.raises(ValueError, match="training failed") as raised:
            with mlflow.start_run() as run:
                raise error
        set_tag_mock.assert_called_once_with(
            run.info.run_id, MLFLOW_RUN_ERROR, "ValueError: training failed", synchronous=True
        )
    assert raised.value is error
    assert MlflowClient().get_run(run.info.run_id).info.status == "FAILED"
    assert mlflow.active_run() is None


def test_nested_failure_reason_is_scoped_to_failed_run():
    with mlflow.start_run() as parent:
        with pytest.raises(ValueError, match="child failed"):
            with mlflow.start_run(nested=True) as child:
                raise ValueError("child failed")
        assert mlflow.active_run().info.run_id == parent.info.run_id
    client = MlflowClient()
    assert (
        client.get_run(child.info.run_id).data.tags[MLFLOW_RUN_ERROR] == "ValueError: child failed"
    )
    assert MLFLOW_RUN_ERROR not in client.get_run(parent.info.run_id).data.tags
    assert client.get_run(parent.info.run_id).info.status == "FINISHED"


def test_ended_run_does_not_receive_failure_reason():
    with pytest.raises(ValueError, match="after end"):  # noqa: PT012
        with mlflow.start_run() as run:
            mlflow.end_run()
            raise ValueError("after end")
    stored = MlflowClient().get_run(run.info.run_id)
    assert stored.info.status == "FINISHED"
    assert MLFLOW_RUN_ERROR not in stored.data.tags


@pytest.mark.parametrize("status", ["FAILED", "FINISHED"])
def test_resumed_run_clears_previous_failure_reason(status):
    with pytest.raises(ValueError, match="first attempt"):
        with mlflow.start_run() as run:
            raise ValueError("first attempt")
    with mlflow.start_run(run_id=run.info.run_id):
        assert MLFLOW_RUN_ERROR not in mlflow.get_run(run.info.run_id).data.tags
        mlflow.end_run(status)
    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.status == status
    assert MLFLOW_RUN_ERROR not in stored.data.tags


def test_resume_failure_to_clear_reason_does_not_prevent_resumption(caplog):
    with pytest.raises(ValueError, match="first attempt"):
        with mlflow.start_run() as run:
            raise ValueError("first attempt")
    with mock.patch.object(
        MlflowClient, "delete_tag", side_effect=RuntimeError("unavailable")
    ) as delete_tag_mock:
        with mlflow.start_run(run_id=run.info.run_id) as resumed:
            assert mlflow.active_run().info.run_id == run.info.run_id
            assert mlflow.get_run(resumed.info.run_id).info.status == "RUNNING"
        delete_tag_mock.assert_called_once_with(run.info.run_id, MLFLOW_RUN_ERROR)
    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.status == "FINISHED"
    assert stored.data.tags[MLFLOW_RUN_ERROR] == "ValueError: first attempt"
    assert "Failed to clear the previous run failure reason" in caplog.text
    assert mlflow.active_run() is None
