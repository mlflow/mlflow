import pytest

from mlflow.genai.review_queues.parity import is_review_queue_parity_enabled


def test_review_queue_parity_is_off_by_default(monkeypatch):
    monkeypatch.delenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", raising=False)
    assert is_review_queue_parity_enabled() is False


@pytest.mark.parametrize(("value", "expected"), [("true", True), ("1", True), ("false", False)])
def test_review_queue_parity_follows_the_env_var(monkeypatch, value: str, expected: bool):
    monkeypatch.setenv("MLFLOW_ENABLE_REVIEW_QUEUE_PARITY", value)
    assert is_review_queue_parity_enabled() is expected
