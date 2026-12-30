import json
from unittest import mock

import pytest
import requests

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.genai.judges import ModelAPI, make_judge, meets_guidelines
from mlflow.genai.judges.adapters import gateway_adapter
from mlflow.genai.judges.adapters.gateway_adapter import _chat_payload_to_responses
from mlflow.genai.judges.adapters.utils import is_context_window_error
from mlflow.genai.judges.tools.base import JudgeTool
from mlflow.genai.scorers import ExpectationsGuidelines, Guidelines
from mlflow.genai.scorers.base import Scorer
from mlflow.tracing.constant import AssessmentMetadataKey
from mlflow.types.llm import ToolDefinition


@pytest.mark.parametrize("model_api", ["responses", ModelAPI.RESPONSES])
def test_responses_model_api_accepted_for_openai(model_api):
    judge = make_judge(
        name="quality",
        instructions="Judge {{ outputs }}.",
        model="openai:/gpt-5",
        model_api=model_api,
        feedback_value_type=bool,
    )
    assert judge.model_api is ModelAPI.RESPONSES
    assert Scorer.model_validate(judge.model_dump()).model_api is ModelAPI.RESPONSES


@pytest.mark.parametrize(
    "model", ["anthropic:/claude-sonnet", "gateway:/endpoint", "gemini:/gemini-2"]
)
def test_responses_model_api_rejects_unsupported_provider(model):
    with pytest.raises(MlflowException, match="model_api='responses' is not supported"):
        make_judge(
            name="quality",
            instructions="Judge {{ outputs }}.",
            model=model,
            model_api=ModelAPI.RESPONSES,
            feedback_value_type=bool,
        )


@pytest.mark.parametrize("scorer_class", [Guidelines, ExpectationsGuidelines])
def test_responses_model_api_rejected_when_builtin_scorer_is_built(scorer_class):
    kwargs = {"guidelines": "Be polite."} if scorer_class is Guidelines else {}
    with pytest.raises(MlflowException, match="Built-in judges do not support"):
        scorer_class(model="openai:/gpt-5", model_api="responses", **kwargs)


def test_responses_model_api_rejected_for_builtin_judge_function():
    with pytest.raises(MlflowException, match="Built-in judges do not support"):
        meets_guidelines(
            guidelines="Be polite.",
            context={"response": "hi"},
            model="openai:/gpt-5",
            model_api="responses",
        )


def _response(output, usage=None):
    return {
        "id": "resp_1",
        "object": "response",
        "output": output,
        "usage": usage or {"input_tokens": 10, "output_tokens": 5},
    }


def _message_output(text):
    return {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text}],
    }


@pytest.fixture
def send_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with mock.patch(
        "mlflow.genai.judges.adapters.gateway_adapter.send_chat_request"
    ) as send_chat_request:
        yield send_chat_request


def test_responses_judge_single_call_structured_output(send_request):
    send_request.return_value = _response([
        {"type": "reasoning", "id": "rs_1", "summary": []},
        _message_output(json.dumps({"result": True, "rationale": "Correct."})),
    ])
    judge = make_judge(
        name="quality",
        instructions="Is {{ outputs }} a good answer to {{ inputs }}?",
        model="openai:/gpt-5",
        model_api="responses",
        feedback_value_type=bool,
        inference_params={"reasoning_effort": "medium", "max_tokens": 256, "temperature": 1},
    )

    feedback = judge(inputs="2+2", outputs="4")

    assert feedback.value is True
    assert feedback.rationale == "Correct."
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == 10
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == 5

    send_request.assert_called_once()
    kwargs = send_request.call_args.kwargs
    assert kwargs["endpoint"] == "https://api.openai.com/v1/responses"
    payload = kwargs["payload"]
    assert payload["model"] == "gpt-5"
    assert [item["role"] for item in payload["input"]] == ["system", "user"]
    assert payload["reasoning"] == {"effort": "medium"}
    assert payload["max_output_tokens"] == 256
    assert payload["temperature"] == 1
    assert "reasoning_effort" not in payload
    assert "max_tokens" not in payload
    assert "messages" not in payload
    assert "tools" not in payload
    text_format = payload["text"]["format"]
    assert text_format["type"] == "json_schema"
    assert text_format["strict"] is True
    assert set(text_format["schema"]["properties"]) == {"result", "rationale"}


@pytest.mark.parametrize(
    ("base_url", "endpoint"),
    [
        ("http://proxy/v1", "http://proxy/v1/responses"),
        ("http://proxy/v1/chat/completions", "http://proxy/v1/responses"),
        ("http://proxy/v1/responses", "http://proxy/v1/responses"),
    ],
)
def test_responses_judge_base_url(send_request, base_url, endpoint):
    send_request.return_value = _response([
        _message_output(json.dumps({"result": True, "rationale": "ok"}))
    ])
    judge = make_judge(
        name="quality",
        instructions="Is {{ outputs }} good?",
        model="openai:/gpt-5",
        model_api="responses",
        feedback_value_type=bool,
        base_url=base_url,
    )
    judge(outputs="4")
    assert send_request.call_args.kwargs["endpoint"] == endpoint


def test_responses_trace_judge_runs_tool_loop(send_request):
    @mlflow.trace
    def agent(question):
        return "4"

    agent("2+2")
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())

    send_request.side_effect = [
        _response([
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "get_trace_info",
                "arguments": "{}",
            },
        ]),
        _response(
            [_message_output(json.dumps({"result": "yes", "rationale": "Trace is fine."}))],
            usage={"input_tokens": 20, "output_tokens": 7},
        ),
    ]
    judge = make_judge(
        name="trace_quality",
        instructions="Did the agent in {{ trace }} answer correctly?",
        model="openai:/gpt-5",
        model_api=ModelAPI.RESPONSES,
        feedback_value_type=str,
        inference_params={"reasoning_effort": "medium"},
    )

    feedback = judge(trace=trace)

    assert feedback.value == "yes"
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_INPUT_TOKENS] == 30
    assert feedback.metadata[AssessmentMetadataKey.JUDGE_OUTPUT_TOKENS] == 12
    assert send_request.call_count == 2

    first, second = (call.kwargs["payload"] for call in send_request.call_args_list)
    tool = next(t for t in first["tools"] if t["name"] == "get_trace_info")
    assert tool["type"] == "function"
    assert tool["strict"] is False
    assert "function" not in tool
    assert "parameters" in tool
    assert first["tool_choice"] == "auto"
    assert first["reasoning"] == {"effort": "medium"}

    function_call, function_output = second["input"][-2:]
    assert function_call == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "get_trace_info",
        "arguments": "{}",
    }
    assert function_output["type"] == "function_call_output"
    assert function_output["call_id"] == "call_1"
    assert trace.info.trace_id in function_output["output"]


def test_responses_trace_judge_respects_max_iterations(send_request, monkeypatch):
    monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "2")

    @mlflow.trace
    def agent(question):
        return "4"

    agent("2+2")
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    send_request.return_value = _response([
        {"type": "function_call", "call_id": "c", "name": "get_trace_info", "arguments": "{}"}
    ])
    judge = make_judge(
        name="trace_quality",
        instructions="Did the agent in {{ trace }} answer correctly?",
        model="openai:/gpt-5",
        model_api="responses",
        feedback_value_type=str,
    )

    with pytest.raises(MlflowException, match="iteration limit of 2 exceeded"):
        judge(trace=trace)

    assert send_request.call_count == 2


class _CustomJudgeTool(JudgeTool):
    calls = 0

    @property
    def name(self) -> str:
        return "custom_tool"

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            function={
                "name": "custom_tool",
                "description": "A custom tool",
                "parameters": {"type": "object", "properties": {}},
            },
            type="function",
        )

    def invoke(self, trace, **kwargs) -> str:
        type(self).calls += 1
        return "custom_result"


def test_responses_trace_judge_composes_custom_tools_and_max_iterations(send_request, monkeypatch):
    monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "10")
    _CustomJudgeTool.calls = 0

    @mlflow.trace
    def agent(question):
        return "4"

    agent("2+2")
    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    send_request.return_value = _response([
        {"type": "function_call", "call_id": "c", "name": "custom_tool", "arguments": "{}"}
    ])
    judge = make_judge(
        name="trace_quality",
        instructions="Did the agent in {{ trace }} answer correctly?",
        model="openai:/gpt-5",
        model_api="responses",
        feedback_value_type=str,
        tools=[_CustomJudgeTool()],
        max_iterations=2,
    )

    with pytest.raises(MlflowException, match="iteration limit of 2 exceeded"):
        judge(trace=trace)

    assert send_request.call_count == 2
    assert _CustomJudgeTool.calls == 2
    tools = send_request.call_args.kwargs["payload"]["tools"]
    assert tools == [
        {
            "type": "function",
            "strict": False,
            "name": "custom_tool",
            "description": "A custom tool",
            "parameters": {"type": "object", "properties": {}},
        }
    ]


def test_default_model_api_still_uses_chat_completions(send_request):
    send_request.return_value = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"result": True, "rationale": "ok"}),
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    judge = make_judge(
        name="quality",
        instructions="Is {{ outputs }} good?",
        model="openai:/gpt-5",
        feedback_value_type=bool,
    )
    assert judge(outputs="4").value is True
    assert send_request.call_args.kwargs["endpoint"].endswith("/chat/completions")
    assert "messages" in send_request.call_args.kwargs["payload"]


def test_chat_payload_to_responses_converts_image_turn():
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Fetched image:"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                ],
            }
        ]
    }
    assert _chat_payload_to_responses(payload, "gpt-5")["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Fetched image:"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,AA==",
                    "detail": "auto",
                },
            ],
        }
    ]


def _http_response(status_code, body):
    resp = requests.Response()
    resp.status_code = status_code
    resp._content = json.dumps(body).encode()
    return resp


@pytest.fixture
def agent_trace():
    @mlflow.trace
    def agent(question):
        return "4"

    agent("2+2")
    return mlflow.get_trace(mlflow.get_last_active_trace_id())


def test_responses_context_window_error_prunes_and_retries(monkeypatch, agent_trace):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    tool_call = {
        "type": "function_call",
        "call_id": "c1",
        "name": "get_trace_info",
        "arguments": "{}",
    }
    context_window_error = {
        "error": {
            "message": "Your input exceeds the context window of this model. "
            "Please adjust your input and try again.",
            "type": "invalid_request_error",
            "param": "input",
            "code": "context_length_exceeded",
        }
    }
    answer = _message_output(json.dumps({"result": "yes", "rationale": "ok"}))
    with mock.patch(
        "mlflow.genai.judges.adapters.utils.requests.post",
        side_effect=[
            _http_response(200, _response([tool_call])),
            _http_response(400, context_window_error),
            _http_response(200, _response([answer])),
        ],
    ) as post:
        judge = make_judge(
            name="trace_quality",
            instructions="Did the agent in {{ trace }} answer correctly?",
            model="openai:/gpt-5",
            model_api="responses",
            feedback_value_type=str,
        )
        feedback = judge(trace=agent_trace)

    assert feedback.value == "yes"
    assert post.call_count == 3
    # The retry after the context-window error drops the tool call and its output.
    retried_input = post.call_args_list[2].kwargs["json"]["input"]
    assert not any(item.get("type") == "function_call" for item in retried_input)
    assert not any(item.get("type") == "function_call_output" for item in retried_input)


def _payload(**params):
    return {"messages": [{"role": "user", "content": "hi"}], **params}


def test_chat_payload_to_responses_does_not_store_by_default():
    assert _chat_payload_to_responses(_payload(), "gpt-5")["store"] is False
    assert _chat_payload_to_responses(_payload(store=True), "gpt-5")["store"] is True


def test_chat_payload_to_responses_maps_json_object_format():
    request = _chat_payload_to_responses(_payload(response_format={"type": "json_object"}), "m")
    assert request["text"] == {"format": {"type": "json_object"}}
    assert "response_format" not in request


@pytest.mark.parametrize(("n", "expected"), [(1, None), (2, 2)])
def test_chat_payload_to_responses_drops_default_n(n, expected):
    assert _chat_payload_to_responses(_payload(n=n), "m").get("n") == expected


def test_chat_payload_to_responses_flattens_named_tool_choice():
    tool = {
        "type": "function",
        "function": {"name": "get_trace_info", "parameters": {}, "strict": True},
    }
    request = _chat_payload_to_responses(
        _payload(
            tools=[tool],
            tool_choice={"type": "function", "function": {"name": "get_trace_info"}},
        ),
        "m",
    )
    assert request["tool_choice"] == {"type": "function", "name": "get_trace_info"}
    # A tool's own strict flag wins over the non-strict default.
    assert request["tools"] == [
        {"type": "function", "name": "get_trace_info", "parameters": {}, "strict": True}
    ]


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (
            _response([
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "refusal", "refusal": "I can't help with that."}],
                }
            ]),
            "refused to answer: I can't help with that.",
        ),
        (
            {
                **_response([{"type": "reasoning", "id": "rs_1", "summary": []}]),
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            r"incomplete response \(reason: max_output_tokens\)",
        ),
        (
            {
                **_response([_message_output('{"result": true, "rationale": "Cor')]),
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            r"incomplete response \(reason: max_output_tokens\)",
        ),
        (
            {
                **_response([
                    {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "get_trace_info",
                        "arguments": '{"trace_',
                    }
                ]),
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
            },
            r"incomplete response \(reason: max_output_tokens\)",
        ),
    ],
)
def test_responses_judge_surfaces_empty_answer_reason(send_request, response, error):
    send_request.return_value = response
    judge = make_judge(
        name="quality",
        instructions="Is {{ outputs }} good?",
        model="openai:/gpt-5",
        model_api="responses",
        feedback_value_type=bool,
    )
    with pytest.raises(MlflowException, match=error):
        judge(outputs="4")


def test_responses_response_format_fallback_is_cached_per_api(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    schema_error = {
        "error": {
            "message": "Invalid schema for response_format 'ResponseFormat': "
            "In context=(), 'required' is required to be supplied.",
            "type": "invalid_request_error",
            "param": "text.format.schema",
            "code": "invalid_json_schema",
        }
    }
    answer = _message_output(json.dumps({"result": True, "rationale": "ok"}))
    with (
        mock.patch.dict(gateway_adapter._MODEL_RESPONSE_FORMAT_CAPABILITIES, clear=True),
        mock.patch(
            "mlflow.genai.judges.adapters.utils.requests.post",
            side_effect=[
                _http_response(400, schema_error),
                _http_response(200, _response([answer])),
            ],
        ) as post,
    ):
        judge = make_judge(
            name="quality",
            instructions="Is {{ outputs }} good?",
            model="openai:/gpt-5",
            model_api="responses",
            feedback_value_type=bool,
        )
        assert judge(outputs="4").value is True
        assert gateway_adapter._MODEL_RESPONSE_FORMAT_CAPABILITIES == {
            "openai/gpt-5/responses": False
        }

    first, second = (call.kwargs["json"] for call in post.call_args_list)
    assert "text" in first
    assert "text" not in second


def test_chat_payload_to_responses_merges_user_text_params():
    request = _chat_payload_to_responses(
        _payload(
            response_format={"type": "json_schema", "json_schema": {"name": "R", "schema": {}}},
            text={"verbosity": "low"},
        ),
        "m",
    )
    assert request["text"] == {
        "verbosity": "low",
        "format": {"type": "json_schema", "name": "R", "schema": {}},
    }


def test_chat_payload_to_responses_accepts_null_reasoning():
    request = _chat_payload_to_responses(_payload(reasoning=None, reasoning_effort="low"), "m")
    assert request["reasoning"] == {"effort": "low"}


@pytest.mark.parametrize(
    ("inference_params", "expected_effort", "expected_max_output_tokens"),
    [
        (None, None, None),
        ({"temperature": 0.0}, "none", None),
        ({"max_tokens": 100}, "none", 100),
        ({"temperature": 0.0, "reasoning_effort": "low"}, "low", None),
        ({"reasoning": {"effort": "medium"}, "max_tokens": 100}, "medium", 100),
    ],
)
def test_responses_trace_judge_keeps_luna_sampling_rule(
    send_request, agent_trace, inference_params, expected_effort, expected_max_output_tokens
):
    send_request.side_effect = [
        _response([
            {"type": "function_call", "call_id": "c1", "name": "get_trace_info", "arguments": "{}"}
        ]),
        _response([_message_output(json.dumps({"result": True, "rationale": "ok"}))]),
    ]
    judge = make_judge(
        name="quality",
        instructions="Is the agent in {{ trace }} correct?",
        model="openai:/gpt-6-luna",
        model_api="responses",
        inference_params=inference_params,
        feedback_value_type=bool,
    )
    assert judge(trace=agent_trace).value is True
    for call in send_request.call_args_list:
        payload = call.kwargs["payload"]
        assert payload["tools"]
        # Tools alone do not turn reasoning off on the Responses API.
        assert payload.get("reasoning", {}).get("effort") == expected_effort
        assert payload.get("max_output_tokens") == expected_max_output_tokens
        assert payload.get("temperature") == (inference_params or {}).get("temperature")
        assert "reasoning_effort" not in payload
        assert "max_completion_tokens" not in payload


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Your input exceeds the context window of this model.", True),
        ("Set a context window size in your request settings.", False),
    ],
)
def test_context_window_match_is_specific(message, expected):
    assert is_context_window_error(message) is expected
