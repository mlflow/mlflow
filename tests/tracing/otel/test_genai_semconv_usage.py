import json
from typing import Any
from unittest import mock

import pytest

from mlflow.tracing.constant import SpanAttributeKey
from mlflow.tracing.otel.translation import translate_span_when_storing

from tests.tracing.helper import create_otlp_ingested_span

_USAGE = {"gen_ai.usage.input_tokens": 100, "gen_ai.usage.output_tokens": 50}
_COMPUTED_COST = {"input_cost": 1.0, "output_cost": 2.0, "total_cost": 3.0}


def _translate(
    attributes: dict[str, Any], events: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    span = create_otlp_ingested_span(
        {"gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o", **attributes}, events
    )
    with mock.patch(
        "mlflow.tracing.otel.translation.calculate_cost_by_model_and_token_usage",
        return_value=_COMPUTED_COST,
    ):
        return translate_span_when_storing(span)["attributes"]


def test_reasoning_and_modality_tokens_are_kept_in_usage():
    attributes = _translate({
        **_USAGE,
        "gen_ai.usage.reasoning.output_tokens": 30,
        "gen_ai.usage.text.input_tokens": 80,
        "gen_ai.usage.image.input_tokens": 20,
        "gen_ai.usage.audio.output_tokens": 5,
        "gen_ai.usage.text.cache_read.input_tokens": 40,
    })
    assert json.loads(attributes[SpanAttributeKey.CHAT_USAGE]) == {
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "reasoning_output_tokens": 30,
        "text_input_tokens": 80,
        "image_input_tokens": 20,
        "audio_output_tokens": 5,
        "text_cache_read_input_tokens": 40,
    }


@pytest.mark.parametrize("cost", [0.0123, "0.0123", 0])
def test_sender_cost_wins_over_computed_cost(cost):
    attributes = _translate({**_USAGE, "gen_ai.usage.cost": cost})
    assert json.loads(attributes[SpanAttributeKey.LLM_COST]) == {"total_cost": float(cost)}


def test_sender_cost_read_from_operation_details_event():
    event = {
        "name": "gen_ai.client.inference.operation.details",
        "attributes": {"gen_ai.usage.cost": 0.5},
    }
    attributes = _translate(_USAGE, [event])
    assert json.loads(attributes[SpanAttributeKey.LLM_COST]) == {"total_cost": 0.5}


@pytest.mark.parametrize("cost", [None, -1, "free", "nan", True])
def test_missing_or_invalid_sender_cost_falls_back_to_computed_cost(cost):
    extra = {} if cost is None else {"gen_ai.usage.cost": cost}
    attributes = _translate({**_USAGE, **extra})
    assert json.loads(attributes[SpanAttributeKey.LLM_COST]) == _COMPUTED_COST
