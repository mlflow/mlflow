"""Map OpenTelemetry GenAI ``gen_ai.evaluation.result`` events to MLflow feedback.

Spec: https://github.com/open-telemetry/semantic-conventions-genai (``gen_ai.evaluation.result``).
"""

import math
from collections.abc import Mapping
from typing import Any

from mlflow.entities.assessment import AssessmentError, Feedback
from mlflow.entities.assessment_source import AssessmentSource, AssessmentSourceType

EVALUATION_RESULT_EVENT = "gen_ai.evaluation.result"
EVALUATION_NAME = "gen_ai.evaluation.name"
EVALUATION_SCORE_VALUE = "gen_ai.evaluation.score.value"
EVALUATION_SCORE_LABEL = "gen_ai.evaluation.score.label"
EVALUATION_EXPLANATION = "gen_ai.evaluation.explanation"
RESPONSE_ID = "gen_ai.response.id"
ERROR_TYPE = "error.type"

# OTel doesn't say whether the evaluator is a human, a judge, or code, so claim the least.
OTEL_EVALUATION_SOURCE = AssessmentSource(
    source_type=AssessmentSourceType.CODE, source_id="opentelemetry"
)


def feedback_from_evaluation_event(
    attributes: Mapping[str, Any], trace_id: str, span_id: str | None, time_unix_nano: int
) -> Feedback | None:
    """
    Build the feedback for one ``gen_ai.evaluation.result`` event, or return None when the
    event has no evaluation name, which the spec requires.
    """
    name = attributes.get(EVALUATION_NAME)
    if not isinstance(name, str) or not name.strip():
        return None

    score = attributes.get(EVALUATION_SCORE_VALUE)
    label = attributes.get(EVALUATION_SCORE_LABEL)
    # NaN and infinity can't be stored as feedback values, so fall back to the label.
    if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
        value = score
    else:
        value = str(label) if label is not None else None

    metadata = {}
    if label is not None and value != label:
        metadata[EVALUATION_SCORE_LABEL] = str(label)
    if (response_id := attributes.get(RESPONSE_ID)) is not None:
        metadata[RESPONSE_ID] = str(response_id)

    error = None
    if (error_type := attributes.get(ERROR_TYPE)) is not None:
        error = AssessmentError(error_code=str(error_type))
    elif value is None:
        return None

    explanation = attributes.get(EVALUATION_EXPLANATION)
    return Feedback(
        name=name,
        value=value,
        error=error,
        source=OTEL_EVALUATION_SOURCE,
        trace_id=trace_id,
        span_id=span_id,
        metadata=metadata or None,
        rationale=str(explanation) if explanation is not None else None,
        create_time_ms=time_unix_nano // 1_000_000 if time_unix_nano else None,
    )
