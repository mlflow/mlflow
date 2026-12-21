import re
from unittest import mock

import pytest

import mlflow
from mlflow import MlflowClient
from mlflow.environment_variables import MLFLOW_RUN_ID
from mlflow.exceptions import MlflowException
from mlflow.tracking._tracking_service.utils import _get_store
from mlflow.utils.mlflow_tags import MLFLOW_RUN_ERROR
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH


@pytest.mark.parametrize("message", ["training failed", "", "line one\nline two", "x" * 9000])
def test_run_failure_reason(message, monkeypatch):
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", "message")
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


def test_failure_reason_logging_does_not_mask_original_error(caplog):
    error = ValueError("training failed with private details")
    store = _get_store()
    update = store.update_run_info

    def fail_diagnostics(*args, **kwargs):
        if "error_message" in kwargs:
            raise RuntimeError("synthetic-sensitive-diagnostic-write-error")
        return update(*args, **kwargs)

    with mock.patch.object(store, "update_run_info", side_effect=fail_diagnostics) as update_mock:
        with pytest.raises(ValueError, match="training failed") as raised:
            with mlflow.start_run() as run:
                raise error
    assert any(
        call.kwargs.get("error_message") == "ValueError" for call in update_mock.call_args_list
    )
    assert raised.value is error
    assert MlflowClient().get_run(run.info.run_id).info.status == "FAILED"
    assert "synthetic-sensitive" not in caplog.text
    assert "private details" not in caplog.text
    assert mlflow.active_run() is None


def test_nested_failure_reason_is_scoped_to_failed_run():
    with mlflow.start_run() as parent:
        with pytest.raises(ValueError, match="child failed"):
            with mlflow.start_run(nested=True) as child:
                raise ValueError("child failed")
        assert mlflow.active_run().info.run_id == parent.info.run_id
    client = MlflowClient()
    assert client.get_run(child.info.run_id).data.tags[MLFLOW_RUN_ERROR] == "ValueError"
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


def test_resumption_clears_reason_without_a_separate_tag_delete():
    with pytest.raises(ValueError, match="first attempt"):
        with mlflow.start_run() as run:
            raise ValueError("first attempt")
    with mock.patch.object(
        MlflowClient, "delete_tag", side_effect=RuntimeError("unavailable")
    ) as delete_tag:
        with mlflow.start_run(run_id=run.info.run_id):
            resumed = mlflow.get_run(run.info.run_id)
            assert resumed.info.status == "RUNNING"
            assert MLFLOW_RUN_ERROR not in resumed.data.tags
            mlflow.end_run("FAILED")
        delete_tag.assert_not_called()
    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.status == "FAILED"
    assert MLFLOW_RUN_ERROR not in stored.data.tags


@pytest.mark.parametrize(
    ("mode", "expected"), [("type", "ValueError"), ("disabled", None), ("invalid", "ValueError")]
)
def test_failure_capture_modes(mode, expected, monkeypatch):
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", mode)
    with pytest.raises(ValueError, match="synthetic-credential"):
        with mlflow.start_run() as run:
            raise ValueError("password=synthetic-credential")
    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.status == "FAILED"
    assert stored.data.tags.get(MLFLOW_RUN_ERROR) == expected


def test_message_capture_redacts_before_persistence(monkeypatch):
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", "message")
    with pytest.raises(ValueError, match="synthetic-credential"):
        with mlflow.start_run() as run:
            raise ValueError("password=synthetic-credential\nmissing dataset")
    assert mlflow.get_run(run.info.run_id).data.tags[MLFLOW_RUN_ERROR] == (
        "ValueError: password=[REDACTED]\nmissing dataset"
    )


def test_termination_failure_does_not_replace_original_error(caplog):
    error = ValueError("synthetic-private-original-error")
    with mock.patch.object(
        MlflowClient, "set_terminated", side_effect=RuntimeError("synthetic-private-store-error")
    ) as set_terminated:
        with pytest.raises(ValueError, match="synthetic-private-original-error") as raised:
            with mlflow.start_run() as run:
                raise error
    set_terminated.assert_called_once_with(run.info.run_id, "FAILED", error_message="ValueError")
    assert raised.value is error
    assert "synthetic-private" not in caplog.text
    assert mlflow.active_run() is None


def test_failure_reason_is_saved_with_async_logging_enabled(monkeypatch):
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "true")
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", "message")
    with pytest.raises(ValueError, match="synthetic-secret"):
        with mlflow.start_run() as run:
            raise ValueError("password=synthetic-secret")
    stored = mlflow.get_run(run.info.run_id)
    assert stored.info.status == "FAILED"
    assert stored.data.tags[MLFLOW_RUN_ERROR] == "ValueError: password=[REDACTED]"


@pytest.mark.parametrize("status", ["FINISHED", "RUNNING", "KILLED"])
def test_invalid_end_run_reason_preserves_active_run(status, monkeypatch):
    with mlflow.start_run() as run:
        monkeypatch.setenv(MLFLOW_RUN_ID.name, run.info.run_id)
        with pytest.raises(MlflowException, match="requires FAILED"):
            mlflow.end_run(status, error_message="ValueError")
        assert mlflow.active_run().info.run_id == run.info.run_id
        assert MLFLOW_RUN_ID.get() == run.info.run_id
        assert mlflow.get_run(run.info.run_id).info.status == "RUNNING"
    assert mlflow.get_run(run.info.run_id).info.status == "FINISHED"


@pytest.mark.parametrize("rename_api", ["update_run", "set_tag"])
def test_renaming_failed_run_preserves_reason(rename_api):
    client = MlflowClient()
    with pytest.raises(ValueError, match="training failed"):
        with mlflow.start_run() as run:
            raise ValueError("training failed")
    original = client.get_run(run.info.run_id)
    if rename_api == "update_run":
        client.update_run(run.info.run_id, name="renamed")
    else:
        client.set_tag(run.info.run_id, "mlflow.runName", "renamed")
    renamed = client.get_run(run.info.run_id)
    assert renamed.info.run_name == "renamed"
    assert renamed.info.status == "FAILED"
    assert renamed.info.end_time == original.info.end_time
    assert renamed.data.tags[MLFLOW_RUN_ERROR] == "ValueError"
