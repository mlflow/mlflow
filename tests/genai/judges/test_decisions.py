import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Literal
from unittest import mock

import httpx
import pytest

from mlflow.entities.assessment import Feedback
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import ModelAPI, decisions, make_judge, meets_guidelines
from mlflow.genai.judges.typesafe import _GatewayEndpointNotSystemOne
from mlflow.genai.scorers.base import Scorer
from mlflow.tracing.constant import AssessmentMetadataKey


def _decision_response(answer):
    return SimpleNamespace(
        answers=[answer],
        model="gpt-6-luna",
        usage=SimpleNamespace(input_tokens=12, output_tokens=0),
    )


@pytest.mark.parametrize(("probability", "expected"), [(0.49, False), (0.5, True), (1.0, True)])
def test_decisions_predicate_preserves_probability(monkeypatch, probability, expected):
    request = {}

    def create(**kwargs):
        request.update(kwargs)
        return _decision_response(
            SimpleNamespace(name="evaluation", type="predicate", probability=probability)
        )

    monkeypatch.setattr(
        decisions,
        "_openai_client",
        lambda *_: SimpleNamespace(decisions=SimpleNamespace(create=create)),
    )
    judge = make_judge(
        name="correctness",
        instructions="Is {{ outputs }} correct for {{ inputs }}?",
        model="openai:/gpt-6-luna",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=bool,
    )
    feedback = judge(inputs={"question": "2+2"}, outputs="4")

    assert request["model"] == "gpt-6-luna"
    assert request["questions"] == [
        {
            "name": "evaluation",
            "instructions": 'Is the "outputs" field in the input correct for the "inputs" field '
            "in the input?",
            "type": "predicate",
        }
    ]
    assert '"question": "2+2"' in request["input"]
    assert feedback.value is expected
    assert feedback.rationale is None
    assert json.loads(feedback.metadata["openai.decisions.probability"]) == probability
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == "12"


def test_decisions_choice_and_registered_judge_roundtrip(monkeypatch):
    request = {}

    def create(**kwargs):
        request.update(kwargs)
        return _decision_response(
            SimpleNamespace(
                name="evaluation",
                type="choice",
                choice="pass",
                confidence=0.8,
                probabilities=[
                    SimpleNamespace(value="pass", probability=0.8),
                    SimpleNamespace(value="fail", probability=0.2),
                ],
            )
        )

    monkeypatch.setattr(
        decisions,
        "_openai_client",
        lambda *_: SimpleNamespace(decisions=SimpleNamespace(create=create)),
    )
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="openai:/gpt-6-luna",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=Literal["pass", "fail"],
    )
    restored = Scorer.model_validate(judge.model_dump())
    feedback = restored(outputs="good")

    assert restored.model_api is ModelAPI.DECISIONS
    assert restored.model_dump()["instructions_judge_pydantic_data"]["model_api"] == "decisions"
    assert request["questions"][0]["choices"] == [{"value": "pass"}, {"value": "fail"}]
    assert feedback.value == "pass"
    assert json.loads(feedback.metadata["openai.decisions.probabilities"]) == [
        {"value": "pass", "probability": 0.8},
        {"value": "fail", "probability": 0.2},
    ]


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        (SimpleNamespace(name="evaluation", type="refusal"), "refused"),
        (
            SimpleNamespace(name="evaluation", type="predicate", probability=float("nan")),
            "invalid response",
        ),
    ],
)
def test_decisions_refusal_and_malformed_answers_fail(monkeypatch, answer, error):
    monkeypatch.setattr(
        decisions,
        "_openai_client",
        lambda *_: SimpleNamespace(
            decisions=SimpleNamespace(create=lambda **_: _decision_response(answer))
        ),
    )
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="openai:/gpt-6-luna",
        model_api="decisions",
        feedback_value_type=bool,
    )
    with pytest.raises(MlflowException, match=error):
        judge(outputs="text")


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"model_api": "unknown"}, "model_api must"),
        ({"model_api": ""}, "model_api must"),
        ({"model_api": "responses"}, "model_api must"),
        ({"model_api": "decisions", "feedback_value_type": str}, "require"),
        ({"model_api": "decisions", "feedback_value_type": Literal[1, 2]}, "string"),
        ({"model_api": "decisions", "inference_params": {"temperature": 0}}, "inference"),
        ({"model_api": "decisions", "generate_rationale_first": True}, "rationale"),
    ],
)
def test_decisions_reject_unsupported_options(kwargs, error):
    with pytest.raises(MlflowException, match=error):
        make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model="openai:/gpt-6-luna",
            **{"feedback_value_type": bool, **kwargs},
        )


@pytest.mark.parametrize(
    ("model", "model_api"),
    [
        ("openai:/gpt-6-luna", ModelAPI.DECISIONS),
        ("gemini:/gemini-decision-1", ModelAPI.DECISIONS),
        ("typesafe:/jev-latest", ModelAPI.DEFAULT),
        ("gateway:/jev-endpoint", ModelAPI.DECISIONS),
    ],
)
def test_decisions_reject_trace_tools(model, model_api):
    with pytest.raises(MlflowException, match="trace.*tool calling"):
        make_judge(
            name="quality",
            instructions="Judge {{ trace }}.",
            model=model,
            model_api=model_api,
            feedback_value_type=bool,
        )


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openai:/gpt-6-luna", ModelAPI.CHAT_COMPLETIONS),
        ("gemini:/gemini-decision-1", ModelAPI.CHAT_COMPLETIONS),
        ("typesafe:/jev-latest", ModelAPI.DECISIONS),
        ("gateway:/judge-endpoint", ModelAPI.DEFAULT),
        ("anthropic:/claude-sonnet", ModelAPI.CHAT_COMPLETIONS),
    ],
)
def test_default_api_uses_provider_route(model, expected):
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model=model,
        feedback_value_type=bool,
    )
    assert judge.model_api is ModelAPI.DEFAULT
    assert judge._model_api_mode is expected
    assert "model_api" not in judge.model_dump()["instructions_judge_pydantic_data"]
    restored = Scorer.model_validate(judge.model_dump())
    assert restored.model_api is ModelAPI.DEFAULT
    assert restored._model_api_mode is expected


@pytest.mark.parametrize(
    ("model", "model_api"),
    [
        ("typesafe:/jev-latest", ModelAPI.DEFAULT),
        ("typesafe:/jev-latest", ModelAPI.DECISIONS),
        ("gateway:/jev-endpoint", ModelAPI.DEFAULT),
        ("gateway:/jev-endpoint", ModelAPI.DECISIONS),
    ],
)
def test_system_one_routes_preserve_rationale_flag_compatibility(model, model_api):
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model=model,
        model_api=model_api,
        feedback_value_type=bool,
        generate_rationale_first=True,
    )
    assert judge.model_api is model_api
    assert judge._generate_rationale_first is True
    restored = Scorer.model_validate(judge.model_dump())
    assert restored.model_api is model_api
    assert restored._generate_rationale_first is True


@pytest.mark.parametrize(
    ("model", "model_api"),
    [
        ("typesafe:/jev-latest", ModelAPI.CHAT_COMPLETIONS),
        ("anthropic:/claude-sonnet", ModelAPI.DECISIONS),
    ],
)
def test_model_api_rejects_unsupported_provider_route(model, model_api):
    with pytest.raises(MlflowException, match="not supported"):
        make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model=model,
            model_api=model_api,
            feedback_value_type=bool,
        )


@pytest.mark.parametrize("model", ["openai:/gpt-6-luna", "gemini:/gemini-decision-1"])
def test_builtin_judges_reject_provider_decision_apis(model):
    with pytest.raises(MlflowException, match="Built-in judges support model_api='decisions' only"):
        meets_guidelines(
            guidelines="Be polite.", context={"response": "Hi"}, model=model, model_api="decisions"
        )


@pytest.mark.parametrize("model_api", [ModelAPI.DEFAULT, ModelAPI.DECISIONS])
def test_typesafe_default_and_explicit_decisions_use_native_route(model_api):
    result = Feedback(name="quality", value=True)
    with (
        mock.patch(
            "mlflow.genai.judges.instructions_judge._invoke_typesafe_judge",
            return_value=result,
        ) as invoke_decisions,
        mock.patch("mlflow.genai.judges.instructions_judge.invoke_judge_model") as invoke_chat,
    ):
        judge = make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model="typesafe:/jev-latest",
            model_api=model_api,
            feedback_value_type=bool,
        )
        assert judge(outputs="good") is result

    invoke_decisions.assert_called_once()
    invoke_chat.assert_not_called()


@pytest.mark.parametrize(
    ("model_api", "route"),
    [
        (ModelAPI.DEFAULT, "auto"),
        (ModelAPI.CHAT_COMPLETIONS, "chat"),
        (ModelAPI.DECISIONS, "decision"),
    ],
)
def test_gateway_model_api_controls_route(model_api, route):
    result = Feedback(name="quality", value=True)
    with (
        mock.patch(
            "mlflow.genai.judges.instructions_judge._invoke_gateway_judge",
            return_value=result,
        ) as invoke_auto,
        mock.patch(
            "mlflow.genai.judges.instructions_judge._invoke_typesafe_judge",
            return_value=result,
        ) as invoke_decisions,
        mock.patch(
            "mlflow.genai.judges.instructions_judge.invoke_judge_model",
            return_value=result,
        ) as invoke_chat,
    ):
        judge = make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model="gateway:/judge-endpoint",
            model_api=model_api,
            feedback_value_type=bool,
        )
        assert judge(outputs="good") is result

    assert invoke_auto.call_count == (route == "auto")
    assert invoke_chat.call_count == (route == "chat")
    assert invoke_decisions.call_count == (route == "decision")


def test_explicit_decisions_reject_chat_gateway_endpoint():
    with mock.patch(
        "mlflow.genai.judges.instructions_judge._invoke_typesafe_judge",
        side_effect=_GatewayEndpointNotSystemOne,
    ):
        judge = make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model="gateway:/chat-endpoint",
            model_api=ModelAPI.DECISIONS,
            feedback_value_type=bool,
        )
        with pytest.raises(MlflowException, match="does not serve a System One model"):
            judge(outputs="good")


_GEMINI_INVALID_RESPONSE = "Gemini Decisions returned an invalid response"


def _gemini_response(answer):
    return SimpleNamespace(
        answers={"evaluation": answer},
        prompt_feedback=None,
        usage=SimpleNamespace(total_input_tokens=12, total_output_tokens=0),
    )


def _mock_gemini_client(monkeypatch, create):
    monkeypatch.setattr(
        decisions,
        "_gemini_client",
        lambda *_: nullcontext(SimpleNamespace(decisions=SimpleNamespace(create=create))),
    )


@pytest.mark.parametrize(
    ("probability", "expected"), [(0.01, False), (0.49, False), (0.5, True), (0.99, True)]
)
def test_gemini_decisions_noul_preserves_probability(monkeypatch, probability, expected):
    request = {}

    def create(**kwargs):
        request.update(kwargs)
        return _gemini_response(
            SimpleNamespace(
                type="noul", noul=probability, confidence=max(probability, 1 - probability)
            )
        )

    _mock_gemini_client(monkeypatch, create)
    judge = make_judge(
        name="correctness",
        instructions="Is {{ outputs }} correct for {{ inputs }}?",
        model="gemini:/gemini-decision-1",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=bool,
    )
    feedback = judge(inputs={"question": "2+2"}, outputs="4")

    assert request["model"] == "gemini-decision-1"
    assert request["questions"] == {
        "evaluation": {
            "instructions": 'Is the "outputs" field in the input correct for the "inputs" field '
            "in the input?",
            "type": "noul",
        }
    }
    assert '"question": "2+2"' in request["input"]
    assert feedback.value is expected
    assert feedback.rationale is None
    assert feedback.source.source_id == "gemini:/gemini-decision-1"
    assert json.loads(feedback.metadata["gemini.decisions.probability"]) == probability
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == "12"
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == "0"


def test_gemini_decisions_choice_and_registered_judge_roundtrip(monkeypatch):
    request = {}

    def create(**kwargs):
        request.update(kwargs)
        return _gemini_response(
            SimpleNamespace(
                type="choice",
                choice="pass",
                confidence=0.8,
                probabilities={"fail": 0.2, "pass": 0.8},
            )
        )

    _mock_gemini_client(monkeypatch, create)
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="gemini:/gemini-decision-1",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=Literal["pass", "fail"],
    )
    restored = Scorer.model_validate(judge.model_dump())
    feedback = restored(outputs="good")

    assert restored.model_api is ModelAPI.DECISIONS
    assert request["questions"]["evaluation"]["type"] == "choice"
    assert request["questions"]["evaluation"]["criteria"] == {"pass": "", "fail": ""}
    assert feedback.value == "pass"
    assert json.loads(feedback.metadata["gemini.decisions.confidence"]) == 0.8
    assert json.loads(feedback.metadata["gemini.decisions.probabilities"]) == [
        {"value": "pass", "probability": 0.8},
        {"value": "fail", "probability": 0.2},
    ]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            SimpleNamespace(
                answers=None, prompt_feedback=SimpleNamespace(block_reason="SAFETY"), usage=None
            ),
            r"blocked the evaluation input \(SAFETY\)",
        ),
        (SimpleNamespace(answers={}, prompt_feedback=None, usage=None), _GEMINI_INVALID_RESPONSE),
        (
            _gemini_response(
                SimpleNamespace(type="choice", choice="pass", confidence=1.0, probabilities={})
            ),
            _GEMINI_INVALID_RESPONSE,
        ),
        (
            _gemini_response(SimpleNamespace(type="noul", noul=float("nan"), confidence=0.5)),
            _GEMINI_INVALID_RESPONSE,
        ),
    ],
)
def test_gemini_decisions_blocked_and_malformed_responses_fail(monkeypatch, response, error):
    _mock_gemini_client(monkeypatch, lambda **_: response)
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="gemini:/gemini-decision-1",
        model_api="decisions",
        feedback_value_type=bool,
    )
    with pytest.raises(MlflowException, match=error):
        judge(outputs="text")


@pytest.mark.parametrize(
    ("probabilities", "choice"),
    [
        ({"pass": 0.8, "fail": 0.2}, "other"),
        ({"pass": 0.8, "other": 0.2}, "pass"),
        ({"pass": 0.8, "fail": 0.1}, "pass"),
    ],
)
def test_gemini_decisions_choice_rejects_inconsistent_answers(monkeypatch, probabilities, choice):
    answer = SimpleNamespace(
        type="choice", choice=choice, confidence=0.8, probabilities=probabilities
    )
    _mock_gemini_client(monkeypatch, lambda **_: _gemini_response(answer))
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="gemini:/gemini-decision-1",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=Literal["pass", "fail"],
    )
    with pytest.raises(MlflowException, match=_GEMINI_INVALID_RESPONSE):
        judge(outputs="text")


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (
            400,
            {"error": {"code": "safety", "message": "Blocked."}},
            r"blocked the evaluation input \(safety\)",
        ),
        (429, {"error": {"code": 429, "message": "Quota exceeded."}}, "failed with HTTP 429"),
        (503, None, "failed with HTTP 503"),
    ],
)
def test_gemini_decisions_http_errors(monkeypatch, status, body, error):
    interactions = pytest.importorskip("google.genai._interactions")
    request = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/decisions")

    def create(**_):
        raise interactions.APIStatusError(
            "error", response=httpx.Response(status, request=request), body=body
        )

    _mock_gemini_client(monkeypatch, create)
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="gemini:/gemini-decision-1",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=bool,
    )
    with pytest.raises(MlflowException, match=error):
        judge(outputs="text")


@pytest.mark.parametrize(
    ("feedback_value_type", "error"),
    [
        (str, "require feedback_value_type=bool"),
        (Literal[True, False], "string Literal values"),
        (Literal["only"], "between 2 and 255"),
        (Literal["yes", ""], "non-empty"),
        (Literal["yes", " no"], "leading/trailing whitespace"),
        (Literal["yes", "no\n"], "leading/trailing whitespace"),
        (Literal["yes", "n\x00o"], "control characters"),
    ],
)
def test_gemini_decisions_reject_unsupported_feedback_types(feedback_value_type, error):
    with pytest.raises(MlflowException, match=error):
        make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model="gemini:/gemini-decision-1",
            model_api=ModelAPI.DECISIONS,
            feedback_value_type=feedback_value_type,
        )
