from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.server import app
from mlflow.server.handlers import _disable_if_review_queue_parity_disabled


def test_server_info_review_queue_parity_is_off_by_default_and_only_adds_its_key(monkeypatch):
    monkeypatch.delenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", raising=False)
    with app.test_client() as c:
        off = c.get("/api/3.0/mlflow/server-info").get_json()
        monkeypatch.setenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", "true")
        on = c.get("/api/3.0/mlflow/server-info").get_json()

    assert off["features_enabled"].pop("review_queue_parity") is False
    assert on["features_enabled"].pop("review_queue_parity") is True
    assert set(off["features_enabled"]) == {"gateway", "tracking_mcp", "scheduled_issue_detection"}
    assert on == off


def test_disable_if_review_queue_parity_disabled(monkeypatch):
    handler = mock.Mock(return_value="ok")
    wrapped = _disable_if_review_queue_parity_disabled(handler)

    monkeypatch.delenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", raising=False)
    with pytest.raises(MlflowException, match="MLFLOW_ENABLE_REVIEW_QUEUE_PARITY") as e:
        wrapped()
    assert e.value.error_code == "FEATURE_DISABLED"
    handler.assert_not_called()

    monkeypatch.setenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", "true")
    assert wrapped("arg", key="value") == "ok"
    handler.assert_called_once_with("arg", key="value")
