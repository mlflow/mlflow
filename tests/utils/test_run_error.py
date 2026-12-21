from unittest import mock

import pytest

from mlflow.utils.run_error import format_run_error, redact_run_error
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("missing training data\nprovide dataset", "missing training data\nprovide dataset"),
        ("password=synthetic-secret", "password=[REDACTED]"),
        ('{"api_key": "synthetic-secret"}', '{"api_key": [REDACTED]}'),
        ("token='synthetic secret'", "token=[REDACTED]"),
        ('password="synthetic secret without closing quote', "password=[REDACTED]"),
        ("Authorization: Bearer synthetic-secret", "Authorization: [REDACTED]"),
        ("Authorization: Basic synthetic-secret", "Authorization: [REDACTED]"),
        (
            "https://user:synthetic-secret@example.test/path?token=synthetic-token",
            "https://***@example.test/path",
        ),
        (
            "-----BEGIN PRIVATE KEY-----\nsynthetic-key\n-----END PRIVATE KEY-----",
            "[REDACTED PRIVATE KEY]",
        ),
        ("-----BEGIN RSA PRIVATE KEY-----\nsynthetic-key", "[REDACTED PRIVATE KEY]"),
        ("sk-synthetic_example_123456789", "[REDACTED]"),
        (
            "https://user:synthetic'password@example.test/path?token=synthetic-token",
            "https://***@example.test/path",
        ),
        ("Authorization: Token synthetic-secret", "Authorization: [REDACTED]"),
        ("proxy_authorization=Token synthetic-secret", "proxy_authorization=[REDACTED]"),
        (
            r'{"Authorization": "Digest username=\"synthetic\", response=\"synthetic-secret\""}',
            '{"Authorization": [REDACTED]}',
        ),
        ("db_password=synthetic-secret", "db_password=[REDACTED]"),
        ("MLFLOW_TRACKING_PASSWORD=synthetic-secret", "MLFLOW_TRACKING_PASSWORD=[REDACTED]"),
        ("OPENAI_API_KEY=synthetic-secret", "OPENAI_API_KEY=[REDACTED]"),
        ("max_tokens=100", "max_tokens=100"),
        (r'{"password": "synthetic\"suffix"}', '{"password": [REDACTED]}'),
        (r"password='synthetic\'suffix'", "password=[REDACTED]"),
        (r'password="synthetic\"suffix', "password=[REDACTED]"),
        ('password="synthetic\\', "password=[REDACTED]"),
    ],
)
def test_redact_run_error(message, expected):
    assert redact_run_error(message) == expected
    assert redact_run_error(expected) == expected


def test_message_limit_is_applied_after_redaction():
    message = "password=" + "x" * 9000
    assert redact_run_error(message) == "password=[REDACTED]"
    assert redact_run_error("x" * 9000) == "x" * (MAX_TAG_VAL_LENGTH - 3) + "..."
    assert "omitted" in redact_run_error("x" * (MAX_TAG_VAL_LENGTH * 8 + 1))


@pytest.mark.parametrize("mode", ["type", "disabled", "unknown"])
def test_safe_modes_do_not_format_exception(mode, monkeypatch):
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", mode)
    exception = mock.Mock(spec=Exception)
    exception.__str__ = mock.Mock(side_effect=AssertionError("must not format"))
    assert format_run_error(ValueError, exception) == (None if mode == "disabled" else "ValueError")
    exception.__str__.assert_not_called()


def test_redaction_failure_falls_back_to_type(monkeypatch, caplog):
    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", "message")
    with mock.patch("mlflow.utils.run_error.redact_run_error", side_effect=RuntimeError("secret")):
        assert format_run_error(ValueError, ValueError("sensitive message")) == "ValueError"
    assert "secret" not in caplog.text
    assert "sensitive" not in caplog.text


def test_exception_formatting_failure_falls_back_to_type(monkeypatch):
    class BrokenError(Exception):
        def __str__(self):
            raise RuntimeError("private detail")

    monkeypatch.setenv("MLFLOW_RUN_ERROR_CAPTURE_MODE", "message")
    assert format_run_error(BrokenError, BrokenError()) == "BrokenError"
