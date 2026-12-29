import json
import threading
from unittest import mock

import pytest
from litellm.types.utils import ModelResponse

from mlflow.entities.trace import Trace
from mlflow.entities.trace_info import TraceInfo
from mlflow.entities.trace_location import TraceLocation
from mlflow.entities.trace_state import TraceState
from mlflow.exceptions import MlflowException
from mlflow.genai import make_judge
from mlflow.genai.judges.adapters.litellm_adapter import LiteLLMAdapter
from mlflow.genai.judges.tools.base import JudgeTool
from mlflow.genai.judges.tools.registry import _judge_tool_registry
from mlflow.genai.scorers.base import Scorer
from mlflow.types.llm import ToolDefinition

_TRACE_INSTRUCTIONS = "Evaluate {{ trace }}"
_FINAL = '{"result": "yes", "rationale": "ok"}'


class _CustomTool(JudgeTool):
    def __init__(self):
        self.calls = 0

    @property
    def name(self) -> str:
        return "custom_tool"

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            function={
                "name": "custom_tool",
                "description": "A custom tool",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            type="function",
        )

    def invoke(self, trace, **kwargs) -> str:
        self.calls += 1
        return "custom_result"


@pytest.fixture(autouse=True)
def _use_litellm_adapter(monkeypatch):
    # openai:/ models normally go through the native gateway adapter; force LiteLLM here.
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(
        "mlflow.genai.judges.utils.invocation_utils.get_adapter",
        lambda **_: LiteLLMAdapter(),
    )


@pytest.fixture
def mock_trace():
    info = TraceInfo(
        trace_id="test-trace",
        trace_location=TraceLocation.from_experiment_id("0"),
        request_time=1234567890,
        state=TraceState.OK,
    )
    return Trace(info=info, data=None)


def _tool_call_response(tool_name="custom_tool"):
    return ModelResponse(
        choices=[
            {
                "message": {
                    "tool_calls": [
                        {"id": "call_1", "function": {"name": tool_name, "arguments": "{}"}}
                    ],
                    "content": None,
                }
            }
        ]
    )


def _final_response():
    return ModelResponse(choices=[{"message": {"content": _FINAL}}])


def _judge(**kwargs):
    return make_judge(
        name="trace_judge",
        instructions=_TRACE_INSTRUCTIONS,
        model="openai:/gpt-4",
        **kwargs,
    )


def _tool_names(call):
    return [t["function"]["name"] for t in (call.kwargs["tools"] or [])]


def test_max_iterations_stops_tool_loop(mock_trace):
    judge = _judge(max_iterations=2)
    # The fake model calls a tool on every turn and would never finish on its own.
    with mock.patch(
        "litellm.completion", side_effect=lambda **_: _tool_call_response("get_trace_info")
    ) as mock_completion:
        with pytest.raises(MlflowException, match="iteration limit of 2 exceeded"):
            judge(trace=mock_trace)

    assert mock_completion.call_count == 2


def test_max_iterations_not_forwarded_for_non_trace_judge():
    judge = make_judge(
        name="j", instructions="Check {{ inputs }}", model="openai:/gpt-4", max_iterations=1
    )
    with mock.patch(
        "mlflow.genai.judges.instructions_judge.invoke_judge_model",
        return_value=mock.MagicMock(),
    ) as mock_invoke:
        judge(inputs="q")
    assert mock_invoke.call_args.kwargs["max_iterations"] is None


def test_max_iterations_none_uses_env_var(mock_trace, monkeypatch):
    monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "3")
    judge = _judge()
    with mock.patch(
        "litellm.completion", side_effect=lambda **_: _tool_call_response("get_trace_info")
    ) as mock_completion:
        with pytest.raises(MlflowException, match="iteration limit of 3 exceeded"):
            judge(trace=mock_trace)

    assert mock_completion.call_count == 3


def test_max_iterations_overrides_env_var(mock_trace, monkeypatch):
    monkeypatch.setenv("MLFLOW_JUDGE_MAX_ITERATIONS", "10")
    judge = _judge(max_iterations=1)
    with mock.patch(
        "litellm.completion", side_effect=lambda **_: _tool_call_response("get_trace_info")
    ) as mock_completion:
        with pytest.raises(MlflowException, match="iteration limit of 1 exceeded"):
            judge(trace=mock_trace)

    assert mock_completion.call_count == 1


@pytest.mark.parametrize("value", [0, -1, 1.5, "3", True])
def test_max_iterations_must_be_positive_int(value):
    with pytest.raises(MlflowException, match="max_iterations must be a positive integer"):
        _judge(max_iterations=value)


def test_tools_none_offers_global_registry(mock_trace):
    judge = _judge()
    with mock.patch("litellm.completion", return_value=_final_response()) as mock_completion:
        judge(trace=mock_trace)

    expected = {t.name for t in _judge_tool_registry.list_tools()}
    assert len(expected) >= 7
    assert set(_tool_names(mock_completion.call_args)) == expected


def test_tools_empty_list_offers_no_tools(mock_trace):
    judge = _judge(tools=[])
    with mock.patch("litellm.completion", return_value=_final_response()) as mock_completion:
        judge(trace=mock_trace)

    assert mock_completion.call_args.kwargs["tools"] is None


def test_tools_empty_list_with_trace_template_warns():
    with mock.patch("mlflow.genai.judges.instructions_judge._logger") as mock_logger:
        _judge(tools=[])
    mock_logger.warning.assert_called_once()


def test_custom_tools_are_only_ones_offered_and_invoked(mock_trace):
    tool = _CustomTool()
    judge = _judge(tools=[tool])
    with (
        mock.patch(
            "litellm.completion", side_effect=[_tool_call_response(), _final_response()]
        ) as mock_completion,
        mock.patch.object(_judge_tool_registry, "invoke") as mock_global_invoke,
    ):
        feedback = judge(trace=mock_trace)

    assert feedback.value == "yes"
    assert _tool_names(mock_completion.call_args_list[0]) == ["custom_tool"]
    assert tool.calls == 1
    mock_global_invoke.assert_not_called()
    tool_message = mock_completion.call_args_list[1].kwargs["messages"][-1]
    assert tool_message.content == "custom_result"


def test_custom_tools_do_not_reach_global_registry(mock_trace):
    before = [t.name for t in _judge_tool_registry.list_tools()]
    judge = _judge(tools=[_CustomTool()])
    with mock.patch("litellm.completion", side_effect=[_tool_call_response(), _final_response()]):
        judge(trace=mock_trace)

    assert [t.name for t in _judge_tool_registry.list_tools()] == before


def test_duplicate_tool_names_rejected():
    with pytest.raises(MlflowException, match=r"unique names.*custom_tool"):
        _judge(tools=[_CustomTool(), _CustomTool()])


def test_tools_list_is_copied():
    tools = [_CustomTool()]
    judge = _judge(tools=tools)
    tools.append(_CustomTool())
    assert len(judge._tools) == 1


def test_register_rejects_custom_tools_before_copying_judge():
    tool = _CustomTool()
    tool.lock = threading.Lock()  # not picklable, so deep-copying the judge would fail
    with pytest.raises(MlflowException, match="custom `tools`"):
        _judge(tools=[tool]).register()


def test_calling_tool_outside_custom_list_returns_error_to_model(mock_trace):
    judge = _judge(tools=[_CustomTool()])
    with mock.patch(
        "litellm.completion",
        side_effect=[_tool_call_response("get_trace_info"), _final_response()],
    ) as mock_completion:
        judge(trace=mock_trace)

    tool_message = mock_completion.call_args_list[1].kwargs["messages"][-1]
    assert "not found in registry" in tool_message.content


def test_custom_tools_not_used_by_non_trace_judge():
    tool = _CustomTool()
    judge = make_judge(
        name="plain_judge",
        instructions="Evaluate {{ outputs }}",
        model="openai:/gpt-4",
        tools=[tool],
    )
    # A model that returns a tool call without being offered any tools.
    with mock.patch(
        "litellm.completion", side_effect=[_tool_call_response(), _final_response()]
    ) as mock_completion:
        judge(outputs="hi")

    assert tool.calls == 0
    assert mock_completion.call_args_list[0].kwargs["tools"] is None


def test_tools_must_be_judge_tools():
    with pytest.raises(MlflowException, match="tools must be a list of JudgeTool"):
        _judge(tools=["get_trace_info"])


def test_max_iterations_round_trips_through_serialization():
    judge = _judge(max_iterations=5)
    dumped = judge.model_dump()
    assert dumped["instructions_judge_pydantic_data"]["max_iterations"] == 5

    restored = Scorer.model_validate(json.loads(json.dumps(dumped)))
    assert restored._max_iterations == 5


def test_max_iterations_omitted_from_serialization_when_unset():
    dumped = _judge().model_dump()
    assert "max_iterations" not in dumped["instructions_judge_pydantic_data"]
    assert Scorer.model_validate(dumped)._max_iterations is None


def test_custom_tools_cannot_be_serialized_or_registered():
    judge = _judge(tools=[_CustomTool()])
    with pytest.raises(MlflowException, match="custom `tools`"):
        judge.model_dump()
    with pytest.raises(MlflowException, match="custom `tools`"):
        judge.register()


def test_empty_tools_list_also_cannot_be_serialized():
    # [] differs from None (it removes all tools), so dropping it would change behavior.
    with pytest.raises(MlflowException, match="custom `tools`"):
        _judge(tools=[]).model_dump()
