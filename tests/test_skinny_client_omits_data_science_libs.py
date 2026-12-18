import json
import os
import sys
from typing import Any
from unittest import mock

import pytest


@pytest.fixture(autouse=True)
def is_skinny():
    if "MLFLOW_SKINNY" not in os.environ:
        pytest.skip("This test is only valid for the skinny client")


def test_fails_import_flask():
    import mlflow  # noqa: F401

    with pytest.raises(ImportError, match="flask"):
        import flask  # noqa: F401


def test_fails_import_pandas():
    import mlflow  # noqa: F401

    with pytest.raises(ImportError, match="pandas"):
        import pandas  # noqa: F401


def test_fails_import_numpy():
    import mlflow  # noqa: F401

    with pytest.raises(ImportError, match="numpy"):
        import numpy  # noqa: F401


def test_make_judge_does_not_import_pandas_or_numpy():
    from mlflow.genai.judges import make_judge

    make_judge(
        name="is_greeting",
        instructions="Is {{ outputs }} a greeting?",
        model="openai:/gpt-4o-mini",
        feedback_value_type=bool,
    )

    assert "pandas" not in sys.modules
    assert "numpy" not in sys.modules


def _chat_completion(result: bool | str) -> dict[str, Any]:
    content = json.dumps({"result": result, "rationale": "The response is a greeting."})
    return {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def test_judge_call_does_not_import_pandas_or_numpy(monkeypatch: pytest.MonkeyPatch):
    from mlflow.genai.judges import make_judge

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    judge = make_judge(
        name="is_greeting",
        instructions="Is {{ outputs }} a greeting?",
        model="openai:/gpt-4o-mini",
        feedback_value_type=bool,
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
        return_value=_chat_completion(True),
    ) as mock_send_chat_request:
        feedback = judge(outputs="hello")

    mock_send_chat_request.assert_called_once()
    assert feedback.value is True
    assert "pandas" not in sys.modules
    assert "numpy" not in sys.modules


def test_builtin_scorer_call_does_not_import_pandas_or_numpy(monkeypatch: pytest.MonkeyPatch):
    from mlflow.genai.scorers import Guidelines

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    scorer = Guidelines(
        name="is_greeting",
        guidelines="The response must be a greeting.",
        model="openai:/gpt-4o-mini",
    )
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request",
        return_value=_chat_completion("yes"),
    ) as mock_send_chat_request:
        feedback = scorer(inputs={"question": "hi"}, outputs="hello")

    mock_send_chat_request.assert_called_once()
    assert feedback.value == "yes"
    assert "pandas" not in sys.modules
    assert "numpy" not in sys.modules
