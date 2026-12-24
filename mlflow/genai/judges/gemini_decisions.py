"""Gemini Decisions API invocation for instructions judges."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from typing import Any, Literal, get_args, get_origin

from mlflow.entities.assessment import Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai.judges.decisions import _REFERENCE_PATTERN, _feedback
from mlflow.metrics.genai.model_utils import _parse_model_uri
from mlflow.protos.databricks_pb2 import BAD_REQUEST, INTERNAL_ERROR
from mlflow.tracing.constant import AssessmentMetadataKey

_QUESTION_NAME = "evaluation"


def _gemini_decision_question(instructions: str, feedback_value_type: Any) -> dict[str, Any]:
    instructions = _REFERENCE_PATTERN.sub(
        lambda match: f'the "{match.group(1)}" field in the input', instructions
    )
    if feedback_value_type is bool:
        return {"type": "noul", "instructions": instructions}
    values = get_args(feedback_value_type)
    if (
        get_origin(feedback_value_type) is not Literal
        or not 2 <= len(values) <= 255
        or any(
            type(value) is not str
            or not value
            or value != value.strip()
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            for value in values
        )
    ):
        raise MlflowException.invalid_parameter_value(
            "Gemini Decisions judges require feedback_value_type=bool or a Literal of "
            "2 to 255 non-empty strings without control characters or surrounding whitespace."
        )
    return {"type": "choice", "instructions": instructions, "criteria": dict.fromkeys(values, "")}


@contextmanager
def _gemini_client(base_url: str | None, extra_headers: dict[str, str] | None):
    try:
        from google import genai
    except ImportError:
        raise MlflowException.invalid_parameter_value(
            "Install google-genai>=3.2 to use Gemini Decisions judges."
        ) from None
    if not hasattr(genai.Client, "decisions"):
        raise MlflowException.invalid_parameter_value(
            "Update to google-genai>=3.2 to use Gemini Decisions judges."
        )
    from google.genai import _interactions

    http_options = {}
    if base_url:
        http_options["base_url"] = base_url
    if extra_headers:
        http_options["headers"] = extra_headers
    api_key = next(
        (value for key, value in (extra_headers or {}).items() if key.lower() == "x-goog-api-key"),
        None,
    )
    try:
        client = genai.Client(vertexai=False, api_key=api_key, http_options=http_options or None)
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(str(e)) from e

    try:
        with client:
            yield client
    except _interactions.APIStatusError as e:
        error_code = BAD_REQUEST if e.status_code < 500 else INTERNAL_ERROR
        raise MlflowException(
            f"Gemini Decisions request failed with HTTP {e.status_code}.", error_code=error_code
        ) from e
    except _interactions.APITimeoutError as e:
        raise MlflowException(
            "Gemini Decisions request timed out.", error_code=INTERNAL_ERROR
        ) from e
    except _interactions.APIConnectionError as e:
        raise MlflowException(
            "Could not connect to the Gemini Decisions API.", error_code=INTERNAL_ERROR
        ) from e
    except _interactions.APIError as e:
        raise _invalid_response() from e


def _invalid_response() -> MlflowException:
    return MlflowException("Gemini Decisions returned an invalid response.", error_code=BAD_REQUEST)


def _probability(value: Any) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        raise _invalid_response()
    return float(value)


def _invoke_gemini_decisions_judge(
    model_uri: str,
    *,
    instructions: str,
    input_text: str,
    feedback_value_type: Any,
    assessment_name: str,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Feedback:
    question = _gemini_decision_question(instructions, feedback_value_type)
    _, model_name = _parse_model_uri(model_uri)
    with _gemini_client(base_url, extra_headers) as client:
        response = client.decisions.create(
            model=model_name if model_name.startswith("models/") else f"models/{model_name}",
            input=input_text,
            questions={_QUESTION_NAME: question},
        )
    if block_reason := getattr(getattr(response, "prompt_feedback", None), "block_reason", None):
        raise MlflowException(
            f"Gemini Decisions blocked the evaluation question: {block_reason}.",
            error_code=BAD_REQUEST,
        )
    answers = getattr(response, "answers", None)
    if not isinstance(answers, dict) or set(answers) != {_QUESTION_NAME}:
        raise _invalid_response()
    answer = answers[_QUESTION_NAME]
    if getattr(answer, "type", None) != question["type"]:
        raise _invalid_response()
    confidence = _probability(getattr(answer, "confidence", None))
    metadata = {"gemini.decisions.confidence": json.dumps(confidence)}
    if question["type"] == "noul":
        probability = _probability(getattr(answer, "noul", None))
        value = probability >= 0.5
        metadata["gemini.decisions.probability"] = json.dumps(probability)
    else:
        value = getattr(answer, "choice", None)
        probabilities = getattr(answer, "probabilities", None)
        if (
            not isinstance(value, str)
            or value not in question["criteria"]
            or not isinstance(probabilities, dict)
            or set(probabilities) != set(question["criteria"])
        ):
            raise _invalid_response()
        probabilities = {key: _probability(prob) for key, prob in probabilities.items()}
        if not math.isclose(sum(probabilities.values()), 1, abs_tol=1e-3):
            raise _invalid_response()
        metadata["gemini.decisions.probabilities"] = json.dumps(probabilities, ensure_ascii=False)
    usage = getattr(response, "usage", None)
    for field, key in (
        ("total_input_tokens", AssessmentMetadataKey.JUDGE_INPUT_TOKENS),
        ("total_output_tokens", AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS),
    ):
        count = getattr(usage, field, None)
        if count is not None:
            if type(count) is not int or count < 0:
                raise _invalid_response()
            metadata[key] = str(count)
    return _feedback(model_uri, assessment_name, value, metadata)
