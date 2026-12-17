import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Literal
from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.genai.evaluation.rate_limiter import is_rate_limit_error
from mlflow.genai.judges import ModelAPI, make_judge
from mlflow.genai.judges import gemini_decisions as decisions
from mlflow.genai.scorers.base import Scorer
from mlflow.tracing.constant import AssessmentMetadataKey


def _judge(feedback_value_type=bool, **kwargs):
    return make_judge(
        name="quality",
        instructions="Is {{ outputs }} supported by {{ inputs }}?",
        model="gemini:/gemini-decision-1",
        model_api=ModelAPI.DECISIONS,
        feedback_value_type=feedback_value_type,
        **kwargs,
    )


def _response(answer=None, **kwargs):
    return SimpleNamespace(
        answers={"evaluation": answer or SimpleNamespace(type="noul", noul=0.8, confidence=0.8)},
        **kwargs,
    )


def _mock_client(monkeypatch, response):
    client = mock.Mock()
    client.decisions.create.return_value = response
    factory = mock.Mock(return_value=nullcontext(client))
    monkeypatch.setattr(decisions, "_gemini_client", factory)
    return client, factory


@pytest.mark.parametrize(("probability", "expected"), [(0.49, False), (0.5, True), (0.99, True)])
def test_noul(monkeypatch, probability, expected):
    client, factory = _mock_client(
        monkeypatch,
        _response(
            SimpleNamespace(
                type="noul", noul=probability, confidence=max(probability, 1 - probability)
            ),
            usage=SimpleNamespace(total_input_tokens=12, total_output_tokens=0),
        ),
    )
    feedback = _judge(base_url="https://example.test", extra_headers={"x-test": "value"})(
        inputs="2+2=4", outputs="4"
    )
    assert feedback.value is expected
    assert feedback.rationale is None
    assert feedback.source.source_id == "gemini:/gemini-decision-1"
    assert json.loads(feedback.metadata["gemini.decisions.probability"]) == probability
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == "12"
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == "0"
    factory.assert_called_once_with("https://example.test", {"x-test": "value"})
    request = client.decisions.create.call_args.kwargs
    assert request["model"] == "models/gemini-decision-1"
    assert request["questions"] == {
        "evaluation": {
            "type": "noul",
            "instructions": 'Is the "outputs" field in the input supported by the "inputs" '
            "field in the input?",
        }
    }
    assert "2+2=4" in request["input"]


def test_choice_roundtrip(monkeypatch):
    client, _ = _mock_client(
        monkeypatch,
        _response(
            SimpleNamespace(
                type="choice",
                choice="pass",
                confidence=0.8,
                probabilities={"pass": 0.8, "fail": 0.2},
            )
        ),
    )
    judge = Scorer.model_validate(_judge(Literal["pass", "fail"]).model_dump())
    assert judge.model_api is ModelAPI.DECISIONS
    feedback = judge(inputs="2+2=4", outputs="4")
    assert feedback.value == "pass"
    assert json.loads(feedback.metadata["gemini.decisions.probabilities"]) == {
        "pass": 0.8,
        "fail": 0.2,
    }
    assert json.loads(feedback.metadata["gemini.decisions.confidence"]) == 0.8
    assert client.decisions.create.call_args.kwargs["questions"]["evaluation"]["criteria"] == {
        "pass": "",
        "fail": "",
    }


@pytest.mark.parametrize(
    "value_type",
    [
        str,
        int,
        Literal[True, False],
        Literal["x", True],
        Literal["x"],
        Literal["", "x"],
        Literal[" x", "y"],
        Literal["x\n", "y"],
    ],
)
def test_invalid_feedback_type(value_type):
    with pytest.raises(MlflowException, match="Gemini Decisions judges require"):
        _judge(value_type)


@pytest.mark.parametrize(
    "answer",
    [
        SimpleNamespace(type="noul", noul=float("nan"), confidence=0.8),
        SimpleNamespace(type="noul", noul=True, confidence=0.8),
        SimpleNamespace(type="noul", noul=-0.1, confidence=0.8),
        SimpleNamespace(type="noul", noul=0.8, confidence=None),
        SimpleNamespace(type="choice", noul=0.8, confidence=0.8),
    ],
)
def test_invalid_answer(monkeypatch, answer):
    _mock_client(monkeypatch, _response(answer))
    with pytest.raises(MlflowException, match="invalid response"):
        _judge()(inputs="x", outputs="y")


@pytest.mark.parametrize(
    "response",
    [
        SimpleNamespace(answers=None),
        SimpleNamespace(answers={}),
        SimpleNamespace(answers=[]),
        SimpleNamespace(answers={"wrong": None}),
        _response(usage=SimpleNamespace(total_input_tokens=-1)),
    ],
)
def test_invalid_response(monkeypatch, response):
    _mock_client(monkeypatch, response)
    with pytest.raises(MlflowException, match="invalid response"):
        _judge()(inputs="x", outputs="y")


def test_safety_block(monkeypatch):
    _mock_client(
        monkeypatch,
        SimpleNamespace(answers=None, prompt_feedback=SimpleNamespace(block_reason="safety")),
    )
    with pytest.raises(MlflowException, match="blocked the evaluation question: safety"):
        _judge()(inputs="x", outputs="y")


def test_default_stays_chat():
    judge = make_judge(
        name="quality", instructions="Judge {{ outputs }}.", model="gemini:/gemini-decision-1"
    )
    assert judge._model_api_mode is ModelAPI.CHAT_COMPLETIONS


@pytest.mark.parametrize(
    "kwargs", [{"inference_params": {"temperature": 0}}, {"generate_rationale_first": True}]
)
def test_unsupported_options(kwargs):
    with pytest.raises(MlflowException, match="not"):
        _judge(**kwargs)


@pytest.fixture
def gemini_http(monkeypatch):
    genai = pytest.importorskip("google.genai", minversion="3.2.0")
    from google.genai import _api_client, types

    httpx = _api_client.httpx or _api_client.httpx2
    requests = []
    handler = mock.Mock(
        return_value=httpx.Response(
            200, json={"answers": {"evaluation": {"type": "noul", "noul": 0.8, "confidence": 0.8}}}
        )
    )

    def handle(request):
        requests.append(request)
        return handler(request)

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    original = genai.Client
    clients = []

    def client(**kwargs):
        options = kwargs["http_options"] or {}
        options["client_args"] = {"transport": httpx.MockTransport(handle)}
        options["retry_options"] = {"attempts": 1}
        kwargs["http_options"] = types.HttpOptions(**options)
        result = original(**kwargs)
        result.close = mock.Mock(wraps=result.close)
        clients.append(result)
        return result

    monkeypatch.setattr(genai, "Client", client)
    # The production guard checks the SDK class before constructing it.
    client.decisions = original.decisions
    yield SimpleNamespace(httpx=httpx, requests=requests, handler=handler, clients=clients)
    for result in clients:
        result.close.assert_called_once()


@pytest.mark.parametrize(
    "enterprise_env", ["GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"]
)
def test_sdk_http_contract(monkeypatch, gemini_http, enterprise_env):
    monkeypatch.setenv(enterprise_env, "true")
    feedback = _judge()(inputs="x", outputs="y")
    assert feedback.value is True
    assert len(gemini_http.requests) == 1
    request = gemini_http.requests[0]
    body = json.loads(request.content)
    assert body["model"] == "models/gemini-decision-1"
    assert body["questions"]["evaluation"]["type"] == "noul"
    assert request.headers["x-goog-api-key"] == "test-key"
    assert request.url.host == "generativelanguage.googleapis.com"


@pytest.mark.parametrize(
    ("probabilities", "choice"),
    [
        ({"pass": 0.8}, "pass"),
        ({"pass": 0.8, "fail": 0.4}, "pass"),
        ({"pass": float("inf"), "fail": 0.2}, "pass"),
        ({"pass": 0.8, "fail": 0.2}, "other"),
    ],
)
def test_invalid_choice(monkeypatch, probabilities, choice):
    _mock_client(
        monkeypatch,
        _response(
            SimpleNamespace(
                type="choice", choice=choice, confidence=0.8, probabilities=probabilities
            )
        ),
    )
    with pytest.raises(MlflowException, match="invalid response"):
        _judge(Literal["pass", "fail"])(inputs="x", outputs="y")


def test_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "google", None)
    with pytest.raises(MlflowException, match="Install google-genai>=3.2"):
        with decisions._gemini_client(None, None):
            pass


def test_old_sdk(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "google", SimpleNamespace(genai=SimpleNamespace(Client=type("Client", (), {})))
    )
    with pytest.raises(MlflowException, match="Update to google-genai>=3.2"):
        with decisions._gemini_client(None, None):
            pass


@pytest.mark.parametrize("header", ["x-goog-api-key", "X-Goog-Api-Key"])
def test_sdk_header_api_key(monkeypatch, gemini_http, header):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    feedback = _judge(base_url="https://proxy.example.test", extra_headers={header: "proxy-key"})(
        inputs="x", outputs="y"
    )
    assert feedback.value is True
    request = gemini_http.requests[0]
    assert request.url.host == "proxy.example.test"
    assert request.headers["x-goog-api-key"] == "proxy-key"


def test_sdk_missing_api_key(monkeypatch, gemini_http):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(MlflowException, match="No API key") as exc:
        _judge()(inputs="x", outputs="y")
    assert exc.value.error_code == "INVALID_PARAMETER_VALUE"
    assert isinstance(exc.value.__cause__, ValueError)
    assert gemini_http.requests == []


@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
def test_sdk_http_errors(gemini_http, status):
    gemini_http.handler.return_value = gemini_http.httpx.Response(
        status, json={"error": {"code": status, "message": "provider error"}}
    )
    with pytest.raises(MlflowException, match=f"HTTP {status}") as exc:
        _judge()(inputs="x", outputs="y")
    assert exc.value.error_code == ("BAD_REQUEST" if status < 500 else "INTERNAL_ERROR")
    assert exc.value.__cause__ is not None
    assert is_rate_limit_error(exc.value) is (status == 429)


@pytest.mark.parametrize("error_type", ["ConnectError", "ReadTimeout"])
def test_sdk_transport_errors(gemini_http, error_type):
    def fail(request):
        raise getattr(gemini_http.httpx, error_type)("transport error", request=request)

    gemini_http.handler.side_effect = fail
    message = "Could not connect" if error_type == "ConnectError" else "timed out"
    with pytest.raises(MlflowException, match=message) as exc:
        _judge()(inputs="x", outputs="y")
    assert exc.value.error_code == "INTERNAL_ERROR"
    assert exc.value.__cause__ is not None


@pytest.mark.parametrize(
    ("body", "content_type"),
    [("invalid json", "application/json"), ("<html>not json</html>", "text/html")],
)
def test_sdk_response_validation_error(gemini_http, body, content_type):
    gemini_http.handler.return_value = gemini_http.httpx.Response(
        200, text=body, headers={"content-type": content_type}
    )
    with pytest.raises(MlflowException, match="invalid response") as exc:
        _judge()(inputs="x", outputs="y")
    assert exc.value.error_code == "BAD_REQUEST"
    assert exc.value.__cause__ is not None
