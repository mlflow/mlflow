from unittest import mock

import pytest

from mlflow.entities import RunStatus
from mlflow.server import app, handlers
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.mlflow_tags import MLFLOW_RUN_ERROR


@pytest.fixture
def store(tmp_path):
    return SqlAlchemyStore(f"sqlite:///{tmp_path / 'mlflow.db'}", str(tmp_path / "artifacts"))


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("status", ["FAILED", "FINISHED"])
def test_update_run_failure_supports_legacy_store(store, monkeypatch, legacy, status):
    run = store.create_run("0", "user", 1, [], "failure")

    class LegacyStore:
        def update_run_info(self, run_id, run_status, end_time, run_name):
            return store.update_run_info(run_id, run_status, end_time, run_name)

    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: LegacyStore() if legacy else store)
    with app.test_request_context(
        "/api/2.0/mlflow/runs/update",
        method="POST",
        json={
            "run_id": run.info.run_id,
            "status": status,
            "end_time": 2,
            "error_message": "ValueError: password=synthetic-secret",
        },
    ):
        response = handlers._update_run()
    stored = store.get_run(run.info.run_id)
    if status != "FAILED":
        assert response.status_code == 400
        assert response.get_json()["error_code"] == "INVALID_PARAMETER_VALUE"
        assert stored.info.status == "RUNNING"
        assert stored.info.end_time is None
        assert MLFLOW_RUN_ERROR not in stored.data.tags
        return
    assert response.status_code == 200
    assert stored.info.status == "FAILED"
    assert stored.info.end_time == 2
    assert stored.data.tags.get(MLFLOW_RUN_ERROR) == (
        None if legacy else "ValueError: password=[REDACTED]"
    )


def test_update_run_failure_does_not_retry_internal_type_error(store, monkeypatch):
    run = store.create_run("0", "user", 1, [], "failure")
    monkeypatch.setattr(handlers, "_get_tracking_store", lambda: store)
    with (
        mock.patch.object(
            store, "update_run_info", side_effect=TypeError("internal failure")
        ) as update,
        app.test_request_context(
            "/api/2.0/mlflow/runs/update",
            method="POST",
            json={"run_id": run.info.run_id, "status": "FAILED", "error_message": "ValueError"},
        ),
        pytest.raises(TypeError, match="internal failure"),
    ):
        handlers._update_run()
    update.assert_called_once_with(
        run.info.run_id, RunStatus.FAILED, None, None, error_message="ValueError"
    )
    assert store.get_run(run.info.run_id).info.status == "RUNNING"
