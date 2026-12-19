import pytest
import requests

from mlflow.exceptions import MlflowException, get_error_code
from mlflow.genai.optimize.optimizers.base import _reflection_error_code
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    REQUEST_LIMIT_EXCEEDED,
)


def _http_error(status):
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError("Reflection request failed", response=response)


@pytest.mark.parametrize("status", [400, 401, 403, 429, 503])
def test_reflection_error_code_preserves_wrapped_http_status(status):
    error = MlflowException("Reflection failed")
    error.__cause__ = _http_error(status)

    assert _reflection_error_code(error) == get_error_code(status)


@pytest.mark.parametrize("code", [INVALID_PARAMETER_VALUE, REQUEST_LIMIT_EXCEEDED])
def test_reflection_error_code_preserves_explicit_mlflow_code(code):
    error = MlflowException("Reflection failed", error_code=code)
    error.__cause__ = _http_error(503)

    assert _reflection_error_code(error) == code


@pytest.mark.parametrize("suppress_context", [False, True])
def test_reflection_error_code_respects_suppressed_context(suppress_context):
    error = MlflowException("Reflection failed")
    error.__context__ = _http_error(429)
    error.__suppress_context__ = suppress_context

    expected = INTERNAL_ERROR if suppress_context else get_error_code(429)
    assert _reflection_error_code(error) == expected


def test_reflection_error_code_prefers_explicit_cause_to_context():
    error = MlflowException("Reflection failed")
    error.__cause__ = _http_error(403)
    error.__context__ = _http_error(429)

    assert _reflection_error_code(error) == get_error_code(403)


def test_reflection_error_code_handles_exception_cycles():
    error = MlflowException("Reflection failed")
    cause = requests.HTTPError("No response")
    error.__cause__ = cause
    cause.__cause__ = error

    assert _reflection_error_code(error) == INTERNAL_ERROR
