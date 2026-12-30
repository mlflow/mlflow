import pytest

from mlflow.genai.judges.adapters.litellm_adapter import _extract_litellm_error
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("provider unavailable", ("provider unavailable", INTERNAL_ERROR)),
        (
            "prefix {'detail': {'message': 'unavailable', 'error_code': 'BAD_REQUEST'}} suffix",
            ("unavailable", "BAD_REQUEST"),
        ),
        ("{'detail':\n\t{'message': 'unavailable'}}", ("unavailable", INTERNAL_ERROR)),
        ("{'detail':{}}", ("{'detail':{}}", INTERNAL_ERROR)),
        (
            "{'detail':{'message': 'incomplete'} then {'detail': {'message': 'valid'}}",
            ("valid", INTERNAL_ERROR),
        ),
        (
            "{'detail':{invalid}} then {'detail': {'message': 'valid'}}",
            ("{'detail':{invalid}} then {'detail': {'message': 'valid'}}", INTERNAL_ERROR),
        ),
    ],
)
def test_extract_litellm_error(text, expected):
    assert _extract_litellm_error(Exception(text)) == expected


@pytest.mark.timeout(5)
def test_extract_litellm_error_handles_many_unclosed_markers():
    text = "{'detail':{" * 131072
    assert _extract_litellm_error(Exception(text)) == (text, INTERNAL_ERROR)
