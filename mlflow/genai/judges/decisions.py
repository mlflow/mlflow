"""Decision API invocation for instructions judges."""

from __future__ import annotations

import json
import math
import os
import re
import unicodedata
from typing import Any, Literal, get_args, get_origin

from mlflow.entities.assessment import Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType
from mlflow.exceptions import MlflowException
from mlflow.metrics.genai.model_utils import _parse_model_uri
from mlflow.protos.databricks_pb2 import BAD_REQUEST, INTERNAL_ERROR
from mlflow.tracing.constant import AssessmentMetadataKey

_QUESTION_NAME = "evaluation"
_REFERENCE_PATTERN = re.compile(r"\{\{\s*([a-z_]+)\s*\}\}")


def _openai_client(base_url: str | None, extra_headers: dict[str, str] | None):
    try:
        import openai
    except ImportError:
        raise MlflowException.invalid_parameter_value(
            "Install the openai package to use OpenAI Decisions judges."
        ) from None

    if not hasattr(openai, "OpenAI"):
        raise MlflowException.invalid_parameter_value(
            "Update the openai package to use OpenAI Decisions judges."
        )

    client_kwargs = {}
    if (
        api_base := base_url
        or os.environ.get("OPENAI_API_BASE")
        or os.environ.get("OPENAI_BASE_URL")
    ):
        client_kwargs["base_url"] = api_base
    if extra_headers:
        client_kwargs["default_headers"] = extra_headers
        # The SDK requires an API key even when a custom Authorization header supplies it.
        if not os.environ.get("OPENAI_API_KEY") and any(
            key.lower() == "authorization" for key in extra_headers
        ):
            client_kwargs["api_key"] = "unused"
    try:
        return openai.OpenAI(**client_kwargs)
    except openai.OpenAIError as e:
        raise MlflowException.invalid_parameter_value(str(e)) from e


def _model_name(model_uri: str) -> str:
    provider, model_name = _parse_model_uri(model_uri)
    if provider != "openai":
        raise MlflowException.invalid_parameter_value(
            "OpenAI Decisions require an openai:/ model URI."
        )
    return model_name


def _feedback(
    model_uri: str,
    assessment_name: str,
    value: Any,
    metadata: dict[str, str],
) -> Feedback:
    return Feedback(
        name=assessment_name,
        value=value,
        rationale=None,
        source=AssessmentSource(
            source_type=AssessmentSourceType.LLM_JUDGE,
            source_id=model_uri,
        ),
        metadata=metadata,
    )


def _usage_metadata(
    usage: Any,
    input_field: str = "input_tokens",
    output_field: str = "output_tokens",
    provider: str = "OpenAI",
) -> dict[str, str]:
    if usage is None:
        return {}
    metadata = {}
    for field, key in (
        (input_field, AssessmentMetadataKey.JUDGE_INPUT_TOKENS),
        (output_field, AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS),
    ):
        count = getattr(usage, field, None)
        if count is not None:
            if type(count) is not int or count < 0:
                raise _invalid_response("usage", provider)
            metadata[key] = str(count)
    return metadata


def _invalid_response(subject: str, provider: str = "OpenAI") -> MlflowException:
    return MlflowException(
        f"{provider} {subject} returned an invalid response.", error_code=BAD_REQUEST
    )


def _call_openai(action: str, callback):
    import openai

    try:
        return callback()
    except openai.APIStatusError as e:
        error_code = BAD_REQUEST if e.status_code < 500 else INTERNAL_ERROR
        raise MlflowException(
            f"OpenAI {action} request failed with HTTP {e.status_code}.", error_code=error_code
        ) from e
    except openai.APIConnectionError as e:
        raise MlflowException(
            f"Could not connect to the OpenAI {action} API.", error_code=INTERNAL_ERROR
        ) from e


def _reference_input_fields(instructions: str) -> str:
    return _REFERENCE_PATTERN.sub(
        lambda match: f'the "{match.group(1)}" field in the input', instructions
    )


def _decision_question(instructions: str, feedback_value_type: Any) -> dict[str, Any]:
    question = {"name": _QUESTION_NAME, "instructions": _reference_input_fields(instructions)}
    if feedback_value_type is bool:
        return {**question, "type": "predicate"}

    if get_origin(feedback_value_type) is not Literal:
        raise MlflowException.invalid_parameter_value(
            "OpenAI Decisions judges require feedback_value_type=bool or a "
            "Literal of strings or booleans."
        )
    values = get_args(feedback_value_type)
    if len(values) < 2 or any(type(value) not in (str, bool) for value in values):
        raise MlflowException.invalid_parameter_value(
            "OpenAI Decisions choice judges require at least two string or boolean Literal values."
        )
    return {**question, "type": "choice", "choices": [{"value": value} for value in values]}


def _probability(value: Any, provider: str = "OpenAI") -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        raise _invalid_response("Decisions", provider)
    return float(value)


def _same_choice(left: Any, right: Any) -> bool:
    return type(left) is type(right) and left == right


def _parse_decision_answer(answer: Any, question: dict[str, Any]) -> tuple[Any, dict[str, str]]:
    if getattr(answer, "name", None) != _QUESTION_NAME:
        raise _invalid_response("Decisions")
    answer_type = getattr(answer, "type", None)
    if answer_type == "refusal":
        raise MlflowException(
            "OpenAI Decisions refused the evaluation question.", error_code=BAD_REQUEST
        )
    if answer_type != question["type"]:
        raise _invalid_response("Decisions")

    if answer_type == "predicate":
        probability = _probability(getattr(answer, "probability", None))
        return probability >= 0.5, {"openai.decisions.probability": json.dumps(probability)}

    choices = [entry["value"] for entry in question["choices"]]
    selected = getattr(answer, "choice", None)
    if not any(_same_choice(selected, choice) for choice in choices):
        raise _invalid_response("Decisions")
    confidence = _probability(getattr(answer, "confidence", None))
    probabilities = getattr(answer, "probabilities", None)
    if not isinstance(probabilities, list) or len(probabilities) != len(choices):
        raise _invalid_response("Decisions")
    parsed = []
    for choice in choices:
        matches = [
            item for item in probabilities if _same_choice(getattr(item, "value", None), choice)
        ]
        if len(matches) != 1:
            raise _invalid_response("Decisions")
        parsed.append({
            "value": choice,
            "probability": _probability(getattr(matches[0], "probability", None)),
        })
    if not math.isclose(sum(item["probability"] for item in parsed), 1, abs_tol=1e-3):
        raise _invalid_response("Decisions")
    return selected, {
        "openai.decisions.confidence": json.dumps(confidence),
        "openai.decisions.probabilities": json.dumps(parsed, ensure_ascii=False),
    }


def _invoke_openai_decisions_judge(
    model_uri: str,
    *,
    instructions: str,
    input_text: str,
    feedback_value_type: Any,
    assessment_name: str,
    base_url: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> Feedback:
    """Use a predicate or finite choice from the Decisions API as judge feedback."""
    client = _openai_client(base_url, extra_headers)
    if not callable(getattr(getattr(client, "decisions", None), "create", None)):
        raise MlflowException.invalid_parameter_value(
            "Update the openai package to a version with Decisions API support."
        )
    question = _decision_question(instructions, feedback_value_type)
    response = _call_openai(
        "Decisions",
        lambda: client.decisions.create(
            model=_model_name(model_uri), input=input_text, questions=[question]
        ),
    )
    answers = getattr(response, "answers", None)
    if not isinstance(answers, list) or len(answers) != 1:
        raise _invalid_response("Decisions")
    value, metadata = _parse_decision_answer(answers[0], question)
    model = getattr(response, "model", None)
    if not isinstance(model, str) or not model:
        raise _invalid_response("Decisions")
    metadata["openai.decisions.model"] = model
    usage = getattr(response, "usage", None)
    if usage is None:
        raise _invalid_response("Decisions")
    usage_metadata = _usage_metadata(usage)
    if AssessmentMetadataKey.JUDGE_INPUT_TOKENS not in usage_metadata or (
        AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS not in usage_metadata
    ):
        raise _invalid_response("Decisions")
    metadata.update(usage_metadata)
    return _feedback(model_uri, assessment_name, value, metadata)


_GEMINI_BLOCK_ERROR_CODES = frozenset({
    "safety",
    "prohibited_content",
    "blocklist",
    "image_safety",
    "content_blocked",
})


def _gemini_client(base_url: str | None, extra_headers: dict[str, str] | None):
    try:
        from google import genai
    except ImportError:
        raise MlflowException.invalid_parameter_value(
            "Install the google-genai package to use Gemini Decisions judges."
        ) from None

    # The Decisions endpoint is only served from v1beta.
    http_options = {"api_version": "v1beta"}
    if base_url:
        http_options["base_url"] = base_url
    if extra_headers:
        http_options["headers"] = extra_headers
    try:
        # Match MLflow's Gemini chat route: GEMINI_API_KEY on the Developer API, never Vertex AI.
        return genai.Client(
            api_key=os.environ.get("GEMINI_API_KEY"), vertexai=False, http_options=http_options
        )
    except ValueError as e:
        raise MlflowException.invalid_parameter_value(str(e)) from e


def _call_gemini(callback):
    try:
        return callback()
    except Exception as e:
        # google-genai exposes its HTTP errors only from this private module, so import it
        # only when a call fails.
        from google.genai._interactions import APIConnectionError, APIStatusError

        if isinstance(e, APIStatusError):
            match e.body:
                case {"error": {"code": str() as code}} if code in _GEMINI_BLOCK_ERROR_CODES:
                    raise MlflowException(
                        f"Gemini Decisions blocked the evaluation input ({code}).",
                        error_code=BAD_REQUEST,
                    ) from e
            error_code = BAD_REQUEST if e.status_code < 500 else INTERNAL_ERROR
            raise MlflowException(
                f"Gemini Decisions request failed with HTTP {e.status_code}.",
                error_code=error_code,
            ) from e
        if isinstance(e, APIConnectionError):
            raise MlflowException(
                "Could not connect to the Gemini Decisions API.", error_code=INTERNAL_ERROR
            ) from e
        raise


def _gemini_decision_question(instructions: str, feedback_value_type: Any) -> dict[str, Any]:
    question = {"instructions": _reference_input_fields(instructions)}
    if feedback_value_type is bool:
        return {**question, "type": "noul"}

    if get_origin(feedback_value_type) is not Literal:
        raise MlflowException.invalid_parameter_value(
            "Gemini Decisions judges require feedback_value_type=bool or a Literal of strings."
        )
    values = get_args(feedback_value_type)
    # Gemini rejects option IDs that are empty, contain control characters, or have
    # leading/trailing whitespace.
    if not 2 <= len(values) <= 255 or any(
        type(value) is not str
        or not value
        or value != value.strip()
        or any(unicodedata.category(char) == "Cc" for char in value)
        for value in values
    ):
        raise MlflowException.invalid_parameter_value(
            "Gemini Decisions choice judges require between 2 and 255 non-empty string "
            "Literal values without control characters or leading/trailing whitespace."
        )
    # Gemini choice options map each option key to a description; an empty description
    # means the key is self-explanatory.
    return {**question, "type": "choice", "criteria": dict.fromkeys(values, "")}


def _parse_gemini_answer(answer: Any, question: dict[str, Any]) -> tuple[Any, dict[str, str]]:
    if getattr(answer, "type", None) != question["type"]:
        raise _invalid_response("Decisions", "Gemini")
    confidence = _probability(getattr(answer, "confidence", None), "Gemini")
    metadata = {"gemini.decisions.confidence": json.dumps(confidence)}

    if question["type"] == "noul":
        probability = _probability(getattr(answer, "noul", None), "Gemini")
        metadata["gemini.decisions.probability"] = json.dumps(probability)
        return probability >= 0.5, metadata

    choices = list(question["criteria"])
    selected = getattr(answer, "choice", None)
    probabilities = getattr(answer, "probabilities", None)
    if (
        selected not in choices
        or not isinstance(probabilities, dict)
        or set(probabilities) != set(choices)
    ):
        raise _invalid_response("Decisions", "Gemini")
    parsed = [
        {"value": choice, "probability": _probability(probabilities[choice], "Gemini")}
        for choice in choices
    ]
    if not math.isclose(sum(item["probability"] for item in parsed), 1, abs_tol=1e-3):
        raise _invalid_response("Decisions", "Gemini")
    metadata["gemini.decisions.probabilities"] = json.dumps(parsed, ensure_ascii=False)
    return selected, metadata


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
    """Use a noul or choice answer from the Gemini Decisions API as judge feedback."""
    provider, model_name = _parse_model_uri(model_uri)
    if provider != "gemini":
        raise MlflowException.invalid_parameter_value(
            "Gemini Decisions require a gemini:/ model URI."
        )
    question = _gemini_decision_question(instructions, feedback_value_type)
    with _gemini_client(base_url, extra_headers) as client:
        if not callable(getattr(getattr(client, "decisions", None), "create", None)):
            raise MlflowException.invalid_parameter_value(
                "Update the google-genai package to 3.2 or later to use Gemini Decisions judges."
            )
        response = _call_gemini(
            lambda: client.decisions.create(
                model=model_name, input=input_text, questions={_QUESTION_NAME: question}
            )
        )
    if block_reason := getattr(getattr(response, "prompt_feedback", None), "block_reason", None):
        raise MlflowException(
            "Gemini Decisions blocked the evaluation input "
            f"({getattr(block_reason, 'value', block_reason)}).",
            error_code=BAD_REQUEST,
        )
    answers = getattr(response, "answers", None)
    if not isinstance(answers, dict) or set(answers) != {_QUESTION_NAME}:
        raise _invalid_response("Decisions", "Gemini")
    value, metadata = _parse_gemini_answer(answers[_QUESTION_NAME], question)
    metadata.update(
        _usage_metadata(
            getattr(response, "usage", None),
            input_field="total_input_tokens",
            output_field="total_output_tokens",
            provider="Gemini",
        )
    )
    return _feedback(model_uri, assessment_name, value, metadata)
