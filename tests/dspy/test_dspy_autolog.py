import json
import time
from unittest import mock

import dspy
import dspy.teleprompt
import pytest
from dspy.evaluate import Evaluate
from dspy.evaluate.evaluate import EvaluationResult
from dspy.evaluate.metrics import answer_exact_match
from dspy.predict import Predict
from dspy.primitives.example import Example
from dspy.teleprompt import BootstrapFewShot
from dspy.utils.callback import BaseCallback, with_callbacks
from dspy.utils.dummies import DummyLM
from packaging.version import Version

import mlflow
from mlflow.entities import Feedback, LoggedModelOutput, SpanLogLevel, SpanType, Trace
from mlflow.tracing.constant import SpanAttributeKey, TokenUsageKey, TraceMetadataKey
from mlflow.version import IS_TRACING_SDK_ONLY

from tests.dspy.helper import DSPY_3_5_0_OR_NEWER, DSPY_VERSION, REASONING_LM_FIELD
from tests.tracing.helper import get_traces, score_in_model_serving, skip_when_testing_trace_sdk

if not IS_TRACING_SDK_ONLY:
    from mlflow.tracking import MlflowClient


_DSPY_3_2_0_OR_NEWER = DSPY_VERSION >= Version("3.2.0")

_DSPY_3_3_0_OR_NEWER = DSPY_VERSION >= Version("3.3.0")


# Test module
class CoT(dspy.Module):
    def __init__(self):
        super().__init__()
        self.prog = dspy.ChainOfThought("question -> answer")
        mlflow.models.set_retriever_schema(
            primary_key="id",
            text_column="text",
            doc_uri="source",
        )

    def forward(self, question):
        return self.prog(question=question)


class DummyLMWithUsage(DummyLM):
    def __call__(self, prompt=None, **kwargs):
        if dspy.settings.usage_tracker:
            dspy.settings.usage_tracker.add_usage(
                "openai/gpt-4.1",
                {
                    "prompt_tokens": 5,
                    "completion_tokens": 7,
                    "total_tokens": 12,
                },
            )

        return super().__call__(prompt=prompt, **kwargs)


def test_autolog_lm():
    mlflow.dspy.autolog()

    lm = DummyLMWithUsage([{"output": "test output"}])
    result = lm("test input")
    assert result == ["[[ ## output ## ]]\ntest output"]

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    assert trace.info.status == "OK"
    # Latency of LM is too small to get > 0 milliseconds difference
    assert trace.info.execution_time_ms is not None

    spans = trace.data.spans
    assert len(spans) == 1
    assert spans[0].name == "DummyLMWithUsage.__call__"
    assert spans[0].span_type == SpanType.CHAT_MODEL
    assert spans[0].status.status_code == "OK"
    assert spans[0].inputs["prompt"] == "test input"
    assert spans[0].outputs == ["[[ ## output ## ]]\ntest output"]
    assert spans[0].attributes["model"] == "dummy"
    assert spans[0].attributes["model_type"] == "chat"
    assert spans[0].attributes["temperature"] == 0.0
    assert spans[0].attributes["max_tokens"] == 1000
    assert spans[0].model_name == "dummy"


@pytest.mark.parametrize(
    ("model_type", "expected_span_type"),
    [
        ("chat", SpanType.CHAT_MODEL),
        ("text", SpanType.LLM),
        ("responses", SpanType.CHAT_MODEL),
        ("auto", SpanType.CHAT_MODEL),
    ],
)
def test_autolog_lm_span_type(model_type, expected_span_type):
    mlflow.dspy.autolog()

    # Some DSPy versions parse the response based on `model_type` (e.g. as a Responses API
    # response for "responses"), which `DummyLM`'s output doesn't match, so skip parsing.
    class StaticLM(DummyLM):
        @with_callbacks
        def __call__(self, prompt=None, **kwargs):
            return ["test output"]

    lm = StaticLM([{"output": "test output"}])
    # `DummyLM` always passes `model_type="chat"` to `BaseLM.__init__`
    lm.model_type = model_type
    lm("test input")

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    spans = trace.data.spans
    assert len(spans) == 1
    assert spans[0].span_type == expected_span_type
    assert spans[0].attributes["model_type"] == model_type


def test_autolog_lm_does_not_record_provider_credentials():
    mlflow.dspy.autolog()

    credentials = {
        "aws_secret_access_key": "secret-aws-key",
        "aws_session_token": "secret-aws-session",
        "vertex_credentials": '{"private_key": "secret-gcp-key"}',
        "token": "secret-token",
        "default_headers": {"Authorization": "Bearer secret-header"},
    }

    # Mirrors the `BaseLM.__call__` signature of DSPy 3.5+, which records per-call options
    # nested under `options`.
    class StaticLM(DummyLM):
        @with_callbacks
        def __call__(self, prompt=None, *, cache=None, rollout_id=None, **options):
            return ["test output"]

    static_lm = StaticLM([])
    static_lm.kwargs |= credentials
    static_lm(
        "test input",
        api_key="secret-per-call-key",
        aws_bearer_token="secret-per-call-bearer",
        temperature=0.5,
    )

    # `Predict` builds the LM request from `lm.kwargs`, which DSPy 3.5+ records inside the
    # `Request` passed as `prompt`.
    lm = DummyLM([{"answer": "test output"}])
    lm.kwargs |= credentials
    with dspy.context(lm=lm):
        Predict("question -> answer")(question="How are you?")

    traces = get_traces()
    assert len(traces) == 2
    lm_spans = [s for t in traces for s in t.data.spans if s.name.endswith("LM.__call__")]
    assert len(lm_spans) == 2
    static_lm_span = next(s for s in lm_spans if s.name == "StaticLM.__call__")
    assert static_lm_span.inputs["options"] == {"temperature": 0.5}
    for span in lm_spans:
        serialized = json.dumps({"inputs": span.inputs, "attributes": span.attributes})
        assert "secret" not in serialized
        assert span.attributes["temperature"] == 0.0
        assert span.attributes["max_tokens"] == 1000


def test_autolog_module_does_not_record_provider_credentials():
    mlflow.dspy.autolog()

    class StaticLM(DummyLM):
        @with_callbacks
        def __call__(self, prompt=None, *, cache=None, rollout_id=None, **options):
            return ["test output"]

    class Wrapper(dspy.Module):
        def __init__(self):
            super().__init__()
            self.lm = StaticLM([])

        def forward(self, question, table_headers, config):
            return self.lm(question, **config)

    Wrapper()(
        question="How are you?",
        table_headers=["name", "age"],
        config={
            "api_key": "secret-per-call-key",
            "aws_session_token": "secret-token",
            "temperature": 0.5,
        },
    )

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    spans = trace.data.spans
    assert [s.name for s in spans] == ["Wrapper.forward", "StaticLM.__call__"]
    # Signature inputs are recorded as-is; only `config` is sanitized
    assert spans[0].inputs == {
        "question": "How are you?",
        "table_headers": ["name", "age"],
        "config": {"temperature": 0.5},
    }
    for span in spans:
        assert "secret" not in json.dumps({"inputs": span.inputs, "attributes": span.attributes})


@pytest.mark.skipif(not DSPY_3_5_0_OR_NEWER, reason="lm15 `Request` is passed in DSPy 3.5+")
def test_autolog_lm_records_tool_arguments_named_like_credentials():
    from dspy._vendor.lm15.types import (
        Config,
        FunctionTool,
        Message,
        Request,
        TextPart,
        ToolCallPart,
    )

    mlflow.dspy.autolog()

    class StaticLM(DummyLM):
        @with_callbacks
        def __call__(self, prompt=None, *, cache=None, rollout_id=None, **options):
            return ["test output"]

    tool_parameters = {
        "type": "object",
        "properties": {
            "table": {"type": "string"},
            "page_token": {"type": "string"},
            "table_headers": {"type": "array"},
        },
    }
    tool_input = {"table": "t", "page_token": "p2", "table_headers": ["a"]}
    request = Request(
        model="openai/gpt-4o-mini",
        messages=(
            Message(role="user", parts=(TextPart(text="List rows"),)),
            Message(
                role="assistant",
                parts=(ToolCallPart(id="call_1", name="list_rows", input=tool_input),),
            ),
        ),
        tools=(FunctionTool(name="list_rows", parameters=tool_parameters),),
        config=Config(temperature=0.1, extensions={"api_key": "secret-per-call-key"}),
    )
    StaticLM([])(request)

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    span = trace.data.spans[0]
    prompt = span.inputs["prompt"]
    assert prompt["tools"][0]["parameters"] == tool_parameters
    assert prompt["messages"][1]["parts"][0]["input"] == tool_input
    assert prompt["config"]["temperature"] == 0.1
    assert "secret" not in json.dumps(span.inputs)


@pytest.mark.skipif(
    not DSPY_3_5_0_OR_NEWER, reason="XMLAdapter is the default adapter in DSPy 3.5+"
)
def test_autolog_cot_default_adapter():
    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLM([{"answer": "test output", "plan": "No more responses"}]), adapter=None
    )

    cot = dspy.ChainOfThought("question -> answer")
    result = cot(question="How are you?")
    assert result.answer == "test output"
    assert result.reasoning == "No more responses"

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace.info.status == "OK"
    spans = trace.data.spans
    assert [span.name for span in spans] == [
        "ChainOfThought.forward",
        "Predict.forward",
        "XMLAdapter.format",
        "DummyLM.__call__",
        "XMLAdapter.parse",
    ]
    assert spans[2].span_type == SpanType.PARSER
    assert spans[3].span_type == SpanType.CHAT_MODEL
    assert spans[4].span_type == SpanType.PARSER
    assert spans[0].outputs == {"reasoning": "No more responses", "answer": "test output"}


def test_autolog_cot():
    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLMWithUsage({
            "How are you?": {"answer": "test output", REASONING_LM_FIELD: "No more responses"}
        })
    )

    cot = dspy.ChainOfThought("question -> answer", n=3)

    result = cot(question="How are you?")
    assert result["answer"] == "test output"
    assert result["reasoning"] == "No more responses"

    # DSPy 3.5 calls the LM once per candidate instead of once with `n=3`
    num_lm_calls = 3 if DSPY_3_5_0_OR_NEWER else 1
    expected_usage = {
        TokenUsageKey.INPUT_TOKENS: 5 * num_lm_calls,
        TokenUsageKey.OUTPUT_TOKENS: 7 * num_lm_calls,
        TokenUsageKey.TOTAL_TOKENS: 12 * num_lm_calls,
    }

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0] is not None
    assert traces[0].info.status == "OK"
    assert traces[0].info.execution_time_ms > 0
    assert traces[0].info.token_usage == expected_usage

    spans = traces[0].data.spans
    assert len(spans) == 6 + num_lm_calls
    assert spans[0].name == "ChainOfThought.forward"
    assert spans[0].span_type == SpanType.CHAIN
    # CHAIN spans default to DEBUG; LLM children to INFO (asserted below).
    assert spans[0].log_level == SpanLogLevel.DEBUG
    assert spans[0].status.status_code == "OK"
    assert spans[0].inputs == {"question": "How are you?"}
    assert spans[0].outputs == {"answer": "test output", "reasoning": "No more responses"}
    assert spans[0].attributes["signature"] == "question -> reasoning, answer"
    assert spans[0].attributes[SpanAttributeKey.CHAT_USAGE] == expected_usage
    assert spans[1].name == "Predict.forward"
    assert spans[1].span_type == SpanType.LLM
    assert spans[1].log_level == SpanLogLevel.INFO
    assert spans[1].inputs["question"] == "How are you?"
    assert spans[1].outputs == {"answer": "test output", "reasoning": "No more responses"}
    assert spans[2].name == "ChatAdapter.format"
    assert spans[2].span_type == SpanType.PARSER
    assert spans[2].inputs == {
        "inputs": {"question": "How are you?"},
        "demos": mock.ANY,
        "signature": mock.ANY,
    }
    if DSPY_3_5_0_OR_NEWER:
        # DSPy 3.5 passes an lm15 `Request` as `prompt`; generation options live inside it.
        expected_lm_inputs = {
            "prompt": mock.ANY,
            "cache": None,
            "rollout_id": mock.ANY,
            "options": {},
        }
    else:
        expected_lm_inputs = {
            "prompt": None,
            "messages": mock.ANY,
            "n": 3,
            "temperature": 0.7,
        }
    if _DSPY_3_3_0_OR_NEWER and DSPY_VERSION < Version("3.4.0"):
        # DSPy 3.3.x added `*items` and `request` to `BaseLM.__call__`; 3.4.0 removed them.
        # The span records every bound argument. `items` is empty because
        # `DummyLMWithUsage.__call__` forwards to `super()` entirely by keyword.
        expected_lm_inputs |= {"items": [], "request": None}
    for i in range(num_lm_calls):
        lm_span = spans[3 + i]
        assert lm_span.name == "DummyLMWithUsage.__call__"
        assert lm_span.span_type == SpanType.CHAT_MODEL
        assert lm_span.inputs == expected_lm_inputs
        if DSPY_3_5_0_OR_NEWER:
            # The trace UI renders these lm15 `Request` and `Response` fields as chat messages
            request = lm_span.inputs["prompt"]
            assert "Your input fields are:" in request["system"]
            assert request["config"]["temperature"] == 0.7
            assert [message["role"] for message in request["messages"]] == ["user"]
            assert [part["type"] for part in request["messages"][0]["parts"]] == ["text"]
            assert "How are you?" in request["messages"][0]["parts"][0]["text"]
            response = lm_span.outputs["message"]
            assert response["role"] == "assistant"
            assert [part["type"] for part in response["parts"]] == ["text"]
            assert "test output" in response["parts"][0]["text"]
        else:
            assert len(lm_span.outputs) == 3
        assert lm_span.model_name == "dummy"
    # Output parser will run per completion output (n=3)
    for i in range(3):
        parse_span = spans[3 + num_lm_calls + i]
        assert parse_span.name == "ChatAdapter.parse"
        assert parse_span.span_type == SpanType.PARSER
        assert f"question -> {REASONING_LM_FIELD}, answer" in parse_span.inputs["signature"]


def test_mlflow_callback_exception():
    # dspy 3.2.0+ replaced litellm's ContextWindowExceededError with its own.
    # ChatAdapter only skips the JSONAdapter fallback for dspy.ContextWindowExceededError,
    # so we must raise the appropriate type to keep the expected span count.
    if _DSPY_3_2_0_OR_NEWER:
        ContextWindowExceededError = dspy.ContextWindowExceededError
    else:
        from litellm import ContextWindowExceededError

    mlflow.dspy.autolog()

    class ErrorLM(dspy.LM):
        @with_callbacks
        def __call__(self, prompt=None, **kwargs):
            time.sleep(0.1)
            if _DSPY_3_2_0_OR_NEWER:
                raise dspy.ContextWindowExceededError(message="Error")
            else:
                from litellm import ContextWindowExceededError as _CWE

                raise _CWE("Error", "invalid model", "provider")

    cot = dspy.ChainOfThought("question -> answer", n=3)

    with dspy.context(
        lm=ErrorLM(
            model="invalid",
            prompt={"How are you?": {"answer": "test output", "reasoning": "No more responses"}},
        ),
    ):
        with pytest.raises(ContextWindowExceededError, match="Error"):
            cot(question="How are you?")

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    assert trace.info.status == "ERROR"
    assert trace.info.execution_time_ms > 0

    spans = trace.data.spans
    assert len(spans) == 4
    assert spans[0].name == "ChainOfThought.forward"
    assert spans[0].inputs == {"question": "How are you?"}
    assert spans[0].outputs is None
    assert spans[0].status.status_code == "ERROR"
    assert spans[1].name == "Predict.forward"
    assert spans[1].status.status_code == "ERROR"
    assert spans[2].name == "ChatAdapter.format"
    assert spans[2].status.status_code == "OK"
    assert spans[3].name == "ErrorLM.__call__"
    assert spans[3].status.status_code == "ERROR"


def test_autolog_react():
    mlflow.dspy.autolog()

    if DSPY_3_5_0_OR_NEWER:
        # DSPy 3.5 rewrote ReAct around native tool calls and a `submit` tool, without the
        # trailing ChainOfThought extraction step.
        answers = [
            {
                "next_thought": "I need to search for the highest mountain in the world",
                "tool_calls": {
                    "tool_calls": [
                        {"name": "search", "args": {"query": "Highest mountain in the world"}}
                    ]
                },
            },
            {
                "next_thought": "I found the highest mountain in the world",
                "tool_calls": {
                    "tool_calls": [{"name": "submit", "args": {"answer": "Mount Everest"}}]
                },
            },
        ]
    else:
        answers = [
            {
                "next_thought": "I need to search for the highest mountain in the world",
                "next_tool_name": "search",
                "next_tool_args": {"query": "Highest mountain in the world"},
            },
            {
                "next_thought": "I found the highest mountain in the world",
                "next_tool_name": "finish",
                "next_tool_args": {"answer": "Mount Everest"},
            },
            {
                "answer": "Mount Everest",
                "reasoning": "No more responses",
            },
        ]
    dspy.settings.configure(lm=DummyLMWithUsage(answers), adapter=dspy.ChatAdapter())

    def search(query: str) -> list[str]:
        return "Mount Everest"

    tools = [dspy.Tool(search)]
    react = dspy.ReAct("question -> answer", tools=tools)
    result = react(question="What is the highest mountain in the world?")
    assert result["answer"] == "Mount Everest"

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    assert trace.info.status == "OK"
    assert trace.info.execution_time_ms > 0
    assert trace.info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 5 * len(answers),
        TokenUsageKey.OUTPUT_TOKENS: 7 * len(answers),
        TokenUsageKey.TOTAL_TOKENS: 12 * len(answers),
    }

    predict_spans = [
        "Predict.forward",
        "ChatAdapter.format",
        "DummyLMWithUsage.__call__",
        "ChatAdapter.parse",
    ]
    if DSPY_3_5_0_OR_NEWER:
        expected_span_names = [
            "ReAct.forward",
            *predict_spans,
            "Tool.search",
            *predict_spans,
            "Tool.submit",
        ]
    else:
        expected_span_names = [
            "ReAct.forward",
            *predict_spans,
            "Tool.search",
            *predict_spans,
            "ChainOfThought.forward",
            *predict_spans,
        ]
    spans = trace.data.spans
    assert [span.name for span in spans] == expected_span_names

    lm_spans = [span for span in spans if span.name == "DummyLMWithUsage.__call__"]
    assert len(lm_spans) == len(answers)
    for span in lm_spans:
        assert span.span_type == SpanType.CHAT_MODEL
        assert span.model_name == "dummy"


def test_autolog_retriever():
    mlflow.dspy.autolog()

    dspy.settings.configure(lm=DummyLM([{"output": "test output"}]))

    class DummyRetriever(dspy.Retrieve):
        def forward(self, query: str, n: int) -> list[str]:
            time.sleep(0.1)
            return ["test output"] * n

    retriever = DummyRetriever()
    result = retriever(query="test query", n=3)
    assert result == ["test output"] * 3

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    assert trace.info.status == "OK"
    assert trace.info.execution_time_ms > 0

    spans = trace.data.spans
    assert len(spans) == 1
    assert spans[0].name == "DummyRetriever.forward"
    assert spans[0].span_type == SpanType.RETRIEVER
    assert spans[0].status.status_code == "OK"
    assert spans[0].inputs == {"query": "test query", "n": 3}
    assert spans[0].outputs == ["test output"] * 3


class DummyRetriever(dspy.Retrieve):
    def forward(self, query: str) -> list[str]:
        time.sleep(0.1)
        return ["test output"]


class GenerateAnswer(dspy.Signature):
    """Answer questions with short factoid answers."""

    context = dspy.InputField(desc="may contain relevant facts")
    question = dspy.InputField()
    answer = dspy.OutputField(desc="often between 1 and 5 words")


class RAG(dspy.Module):
    def __init__(self):
        super().__init__()

        self.retrieve = DummyRetriever()
        self.generate_answer = dspy.ChainOfThought(GenerateAnswer)

    def forward(self, question):
        # Create a custom span inside the module using fluent API
        with mlflow.start_span(name="retrieve_context", span_type=SpanType.RETRIEVER) as span:
            span.set_inputs(question)
            docs = self.retrieve(question)
            context = "".join(docs)
            span.set_outputs(context)
        prediction = self.generate_answer(context=context, question=question)
        return dspy.Prediction(context=context, answer=prediction.answer)


def test_autolog_custom_module():
    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLMWithUsage([
            {
                "answer": "test output",
                REASONING_LM_FIELD: "No more responses",
            },
        ])
    )

    rag = RAG()
    result = rag("What castle did David Gregory inherit?")
    assert result.answer == "test output"

    traces = get_traces()
    assert len(traces) == 1, [trace.data.spans for trace in traces]
    assert traces[0] is not None
    assert traces[0].info.status == "OK"
    assert traces[0].info.execution_time_ms > 0
    assert traces[0].info.token_usage == {
        TokenUsageKey.INPUT_TOKENS: 5,
        TokenUsageKey.OUTPUT_TOKENS: 7,
        TokenUsageKey.TOTAL_TOKENS: 12,
    }

    spans = traces[0].data.spans
    assert len(spans) == 8
    assert [span.name for span in spans] == [
        "RAG.forward",
        "retrieve_context",
        "DummyRetriever.forward",
        "ChainOfThought.forward",
        "Predict.forward",
        "ChatAdapter.format",
        "DummyLMWithUsage.__call__",
        "ChatAdapter.parse",
    ]


def test_autolog_tracing_during_compilation_disabled_by_default():
    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLM({
            "What is 1 + 1?": {"answer": "2"},
            "What is 2 + 2?": {"answer": "1000"},
        })
    )

    # Samples from HotpotQA dataset
    trainset = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
    ]

    program = Predict("question -> answer")

    # Compile should NOT generate traces by default
    teleprompter = BootstrapFewShot()
    teleprompter.compile(program, trainset=trainset)

    assert len(get_traces()) == 0

    # If opted in, traces should be generated during compilation
    mlflow.dspy.autolog(log_traces_from_compile=True)

    teleprompter.compile(program, trainset=trainset)

    traces = get_traces()
    assert len(traces) == 2
    assert all(trace.info.status == "OK" for trace in traces)

    # Opt-out again
    mlflow.dspy.autolog(log_traces_from_compile=False)

    teleprompter.compile(program, trainset=trainset)
    assert len(get_traces()) == 2  # no new traces


def test_autolog_tracing_during_evaluation_enabled_by_default():
    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLM({
            "What is 1 + 1?": {"answer": "2"},
            "What is 2 + 2?": {"answer": "1000"},
        })
    )

    # Samples from HotpotQA dataset
    trainset = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
    ]

    program = Predict("question -> answer")

    # Evaluate should generate traces by default
    evaluator = Evaluate(devset=trainset)
    eval_res = evaluator(program, metric=answer_exact_match)

    score = eval_res if isinstance(eval_res, float) else eval_res.score
    assert score == 50.0
    traces = get_traces()
    assert len(traces) == 2
    assert all(trace.info.status == "OK" for trace in traces)

    # If opted out, traces should NOT be generated during evaluation
    mlflow.dspy.autolog(log_traces_from_eval=False)

    score = evaluator(program, metric=answer_exact_match)
    assert len(get_traces()) == 2  # no new traces


def test_autolog_should_not_override_existing_callbacks():
    class CustomCallback(BaseCallback):
        pass

    callback = CustomCallback()

    dspy.settings.configure(callbacks=[callback])

    mlflow.dspy.autolog()
    assert callback in dspy.settings.callbacks

    mlflow.dspy.autolog(disable=True)
    assert callback in dspy.settings.callbacks


def test_disable_autolog():
    lm = DummyLM([{"output": "test output"}])
    mlflow.dspy.autolog()
    lm("test input")

    assert len(get_traces()) == 1

    mlflow.dspy.autolog(disable=True)

    lm("test input")

    # no additional trace should be created
    assert len(get_traces()) == 1

    mlflow.dspy.autolog(log_traces=False)

    lm("test input")

    # no additional trace should be created
    assert len(get_traces()) == 1


@skip_when_testing_trace_sdk
def test_autolog_set_retriever_schema():
    from mlflow.models.dependencies_schemas import DependenciesSchemasType, _clear_retriever_schema

    mlflow.dspy.autolog()
    dspy.settings.configure(
        lm=DummyLM([
            {"answer": answer, REASONING_LM_FIELD: "reason"} for answer in ["4", "6", "8", "10"]
        ])
    )

    with mlflow.start_run():
        model_info = mlflow.dspy.log_model(CoT(), name="model")

    # Reset retriever schema
    _clear_retriever_schema()

    loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    loaded_model.predict({"question": "What is 2 + 2?"})

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    assert trace is not None
    assert trace.info.status == "OK"
    assert json.loads(trace.info.tags[DependenciesSchemasType.RETRIEVERS.value]) == [
        {
            "name": "retriever",
            "primary_key": "id",
            "text_column": "text",
            "doc_uri": "source",
            "other_columns": [],
        }
    ]


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("with_dependencies_schema", [True, False])
def test_dspy_auto_tracing_in_databricks_model_serving(with_dependencies_schema):
    from mlflow.models.dependencies_schemas import DependenciesSchemasType

    mlflow.dspy.autolog()

    dspy.settings.configure(
        lm=DummyLM(
            [
                {
                    "answer": "test output",
                    REASONING_LM_FIELD: "No more responses",
                },
            ]
            * 2
        )
    )

    if with_dependencies_schema:
        mlflow.models.set_retriever_schema(
            primary_key="primary-key",
            text_column="text-column",
            doc_uri="doc-uri",
            other_columns=["column1", "column2"],
        )

    input_example = "What castle did David Gregory inherit?"

    with mlflow.start_run():
        model_info = mlflow.dspy.log_model(RAG(), name="model", input_example=input_example)

    databricks_request_id, response, trace_dict = score_in_model_serving(
        model_info.model_uri,
        input_example,
    )

    trace = Trace.from_dict(trace_dict)
    assert trace.info.trace_id.startswith("tr-")
    assert trace.info.client_request_id == databricks_request_id
    assert trace.info.status == "OK"

    spans = trace.data.spans
    assert len(spans) == 8
    assert [span.name for span in spans] == [
        "RAG.forward",
        "retrieve_context",
        "DummyRetriever.forward",
        "ChainOfThought.forward",
        "Predict.forward",
        "ChatAdapter.format",
        "DummyLM.__call__",
        "ChatAdapter.parse",
    ]

    if with_dependencies_schema:
        assert json.loads(trace.info.tags[DependenciesSchemasType.RETRIEVERS.value]) == [
            {
                "name": "retriever",
                "primary_key": "primary-key",
                "text_column": "text-column",
                "doc_uri": "doc-uri",
                "other_columns": ["column1", "column2"],
            }
        ]


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("log_compiles", [True, False])
def test_autolog_log_compile(log_compiles):
    class DummyOptimizer(dspy.teleprompt.Teleprompter):
        def compile(self, program, kwarg1=None, kwarg2=None):
            callback = dspy.settings.callbacks[0]
            assert callback.optimizer_stack_level == 1
            return program

    mlflow.dspy.autolog(log_compiles=log_compiles)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    program = dspy.ChainOfThought("question -> answer")
    optimizer = DummyOptimizer()

    optimizer.compile(program, kwarg1=1, kwarg2="2")

    assert dspy.settings.callbacks[0].optimizer_stack_level == 0
    if log_compiles:
        run = mlflow.last_active_run()
        assert run is not None
        assert run.data.params == {
            "kwarg1": "1",
            "kwarg2": "2",
            "lm_params": json.dumps({
                "cache": True,
                "max_tokens": 1000,
                "model": "dummy",
                "model_type": "chat",
                "temperature": 0.0,
            }),
        }
        client = MlflowClient()
        artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
        assert "best_model.json" in artifacts

        # verify that a dummy model output is logged
        run = client.get_run(run.info.run_id)
        assert len(run.outputs.model_outputs) == 1
        assert isinstance(run.outputs.model_outputs[0], LoggedModelOutput)
    else:
        assert mlflow.last_active_run() is None


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("log_compiles", [True, False])
def test_autolog_log_compile_log_model_output_when_failure(log_compiles):
    class DummyOptimizer(dspy.teleprompt.Teleprompter):
        def compile(self, program, kwarg1=None, kwarg2=None):
            raise Exception("test error")

    mlflow.dspy.autolog(log_compiles=log_compiles)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    program = dspy.ChainOfThought("question -> answer")
    optimizer = DummyOptimizer()

    with pytest.raises(Exception, match="test error"):
        optimizer.compile(program, kwarg1=1, kwarg2="2")

    if log_compiles:
        run = mlflow.last_active_run()
        assert run is not None

        # verify that a dummy model output is logged even when compilation fails
        client = MlflowClient()
        run = client.get_run(run.info.run_id)
        assert len(run.outputs.model_outputs) == 1
        assert isinstance(run.outputs.model_outputs[0], LoggedModelOutput)
    else:
        assert mlflow.last_active_run() is None


@skip_when_testing_trace_sdk
def test_autolog_log_compile_disable():
    class DummyOptimizer(dspy.teleprompt.Teleprompter):
        def compile(self, program):
            return program

    mlflow.dspy.autolog(log_compiles=True)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    program = dspy.ChainOfThought("question -> answer")
    optimizer = DummyOptimizer()

    optimizer.compile(program)

    run = mlflow.last_active_run()
    assert run is not None

    # verify that run is not created when disabling autologging
    mlflow.dspy.autolog(disable=True)
    optimizer.compile(program)
    client = MlflowClient()
    runs = client.search_runs(run.info.experiment_id)
    assert len(runs) == 1


@skip_when_testing_trace_sdk
def test_autolog_log_nested_compile():
    class NestedOptimizer(dspy.teleprompt.Teleprompter):
        def compile(self, program):
            callback = dspy.settings.callbacks[0]
            assert callback.optimizer_stack_level == 2
            return program

    class DummyOptimizer(dspy.teleprompt.Teleprompter):
        def __init__(self):
            super().__init__()
            self.nested_optimizer = NestedOptimizer()

        def compile(self, program):
            self.nested_optimizer.compile(program)
            callback = dspy.settings.callbacks[0]
            assert callback.optimizer_stack_level == 1
            return program

    mlflow.dspy.autolog(log_compiles=True)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    program = dspy.ChainOfThought("question -> answer")
    optimizer = DummyOptimizer()

    optimizer.compile(program)

    assert dspy.settings.callbacks[0].optimizer_stack_level == 0
    run = mlflow.last_active_run()
    assert run is not None
    client = MlflowClient()
    artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
    assert "best_model.json" in artifacts


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("log_evals", [True, False])
@pytest.mark.parametrize(
    ("lm", "examples", "expected_result_table"),
    [
        (
            DummyLM({
                "What is 1 + 1?": {"answer": "2"},
                "What is 2 + 2?": {"answer": "1000"},
            }),
            [
                Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
                Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
            ],
            {
                "columns": ["score", "example_question", "example_answer", "pred_answer"],
                "data": [
                    [True, "What is 1 + 1?", "2", "2"],
                    [False, "What is 2 + 2?", "4", "1000"],
                ],
            },
        ),
        (
            DummyLM({
                "What is 1 + 1?": {"answer": "2"},
                "What is 2 + 2?": {"answer": "1000"},
            }),
            [
                Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
                Example(question="What is 2 + 2?", answer="4", reason="should be 4").with_inputs(
                    "question"
                ),
            ],
            {
                "columns": [
                    "score",
                    "example_question",
                    "example_answer",
                    "pred_answer",
                    "example_reason",
                ],
                "data": [
                    [True, "What is 1 + 1?", "2", "2", None],
                    [False, "What is 2 + 2?", "4", "1000", "should be 4"],
                ],
            },
        ),
    ],
)
def test_autolog_log_evals(tmp_path, log_evals, lm, examples, expected_result_table):
    mlflow.dspy.autolog(log_evals=log_evals)

    with dspy.context(lm=lm):
        program = Predict("question -> answer")
        evaluator = Evaluate(devset=examples, metric=answer_exact_match)
        evaluator(program, devset=examples)

    run = mlflow.last_active_run()
    if log_evals:
        assert run is not None
        assert run.data.metrics == {"eval": 50.0}
        assert run.data.params == {
            "Predict.signature.fields.0.description": "${question}",
            "Predict.signature.fields.0.prefix": "Question:",
            "Predict.signature.fields.1.description": "${answer}",
            "Predict.signature.fields.1.prefix": "Answer:",
            "Predict.signature.instructions": "Given the fields `question`, produce the fields `answer`.",  # noqa: E501
            "lm_params": json.dumps({
                "cache": True,
                "max_tokens": 1000,
                "model": "dummy",
                "model_type": "chat",
                "temperature": 0.0,
            }),
        }
        client = MlflowClient()
        artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
        assert "model.json" in artifacts
        assert "result_table.json" in artifacts
        client.download_artifacts(
            run_id=run.info.run_id, path="result_table.json", dst_path=tmp_path
        )
        result_table = json.loads((tmp_path / "result_table.json").read_text())
        assert result_table == expected_result_table
    else:
        assert run is None


@skip_when_testing_trace_sdk
def test_autolog_log_evals_disable_by_caller():
    mlflow.dspy.autolog(log_evals=True)
    examples = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
    ]
    evaluator = Evaluate(devset=examples, metric=answer_exact_match)
    program = Predict("question -> answer")
    with dspy.context(lm=DummyLM([{"answer": "2"}])):
        evaluator(program, devset=examples, callback_metadata={"disable_logging": True})

    assert mlflow.last_active_run() is None


@skip_when_testing_trace_sdk
def test_autolog_nested_evals():
    lm = DummyLM({
        "What is 1 + 1?": {"answer": "2"},
        "What is 2 + 2?": {"answer": "4"},
    })
    dspy.settings.configure(lm=lm)
    examples = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        Example(question="What is 2 + 2?", answer="2").with_inputs("question"),
    ]
    program = Predict("question -> answer")
    evaluator = Evaluate(devset=examples, metric=answer_exact_match)

    mlflow.dspy.autolog(log_evals=True)
    with mlflow.start_run() as active_run:
        evaluator(program, devset=examples[:1])
        evaluator(program, devset=examples[1:])

    client = MlflowClient()
    run = client.get_run(active_run.info.run_id)
    assert run.data.metrics == {"eval": 0.0}

    artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
    assert "model.json" in artifacts

    metric_history = client.get_metric_history(run.info.run_id, "eval")
    assert [metric.value for metric in metric_history] == [100.0, 0.0]

    child_runs = client.search_runs(
        run.info.experiment_id,
        filter_string=f"tags.mlflow.parentRunId = '{run.info.run_id}'",
        order_by=["attributes.start_time ASC"],
    )

    assert len(child_runs) == 0


@skip_when_testing_trace_sdk
@pytest.mark.parametrize("call_args", ["args", "kwargs", "mixed"])
def test_autolog_log_traces_from_evals(call_args):
    mlflow.dspy.autolog(log_evals=True, log_traces_from_eval=True)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    class DummyProgram(dspy.Module):
        def forward(self, question):
            return dspy.Prediction(answer="2")

    examples = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
    ]

    program = DummyProgram()
    evaluator = Evaluate(devset=examples, metric=answer_exact_match)

    if call_args == "args":
        result = evaluator(program, answer_exact_match, examples)
    elif call_args == "kwargs":
        result = evaluator(program=program, devset=examples, metric=answer_exact_match)
    else:
        result = evaluator(program, answer_exact_match, devset=examples)

    assert isinstance(result, EvaluationResult)

    traces = get_traces()
    assert len(traces) == 2
    assert all(trace.info.status == "OK" for trace in traces)

    actual_values = []

    assessments = traces[0].info.assessments
    assert len(assessments) == 1
    assert isinstance(assessments[0], Feedback)
    assert assessments[0].name == "answer_exact_match"
    actual_values.append(assessments[0].value)

    assessments = traces[1].info.assessments
    assert len(assessments) == 1
    assert isinstance(assessments[0], Feedback)
    assert assessments[0].name == "answer_exact_match"
    actual_values.append(assessments[0].value)

    assert set(actual_values) == {True, False}


@skip_when_testing_trace_sdk
def test_autolog_log_traces_from_evals_log_error_assessment():
    mlflow.dspy.autolog(log_evals=True, log_traces_from_eval=True)
    dspy.settings.configure(lm=DummyLM([{"answer": "4", REASONING_LM_FIELD: "reason"}]))

    class DummyProgram(dspy.Module):
        def forward(self, question):
            return dspy.Prediction(answer="2")

    def error_metric(program, devset):
        raise Exception("Error")

    examples = [Example(question="What is 1 + 1?", answer="2").with_inputs("question")]

    program = DummyProgram()
    evaluator = Evaluate(devset=examples, metric=error_metric)
    evaluator(program, error_metric, examples)

    traces = get_traces()
    assert len(traces) == 1
    assert traces[0].info.status == "OK"

    assessments = traces[0].info.assessments
    assert len(assessments) == 1
    assert isinstance(assessments[0], Feedback)
    assert assessments[0].name == "error_metric"
    assert assessments[0].value is None
    assert assessments[0].error.error_code == "Exception"
    assert assessments[0].error.error_message == "Error"
    assert assessments[0].error.stack_trace is not None


@skip_when_testing_trace_sdk
def test_autolog_log_compile_with_evals():
    class EvalOptimizer(dspy.teleprompt.Teleprompter):
        def compile(self, program, eval, trainset, valset):
            eval(program, devset=valset, callback_metadata={"metric_key": "eval_full"})
            eval(program, devset=trainset[:1], callback_metadata={"metric_key": "eval_minibatch"})
            eval(program, devset=valset, callback_metadata={"metric_key": "eval_full"})
            eval(program, devset=trainset[:1], callback_metadata={"metric_key": "eval_minibatch"})
            return program

    dspy.settings.configure(
        lm=DummyLM({
            "What is 1 + 1?": {"answer": "2"},
            "What is 2 + 2?": {"answer": "1000"},
        })
    )
    dataset = [
        Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
    ]
    program = Predict("question -> answer")
    evaluator = Evaluate(devset=dataset, metric=answer_exact_match)
    optimizer = EvalOptimizer()

    mlflow.dspy.autolog(log_compiles=True, log_evals=True)
    optimizer.compile(program, evaluator, trainset=dataset, valset=dataset)

    # callback state
    callback = dspy.settings.callbacks[0]
    assert callback.optimizer_stack_level == 0
    assert callback._call_id_to_metric_key == {}
    assert callback._evaluation_counter == {}

    # root run
    root_run = mlflow.last_active_run()
    assert root_run is not None
    client = MlflowClient()
    artifacts = (x.path for x in client.list_artifacts(root_run.info.run_id))
    assert "best_model.json" in artifacts
    assert "trainset.json" in artifacts
    assert "valset.json" in artifacts
    assert root_run.data.metrics == {
        "eval_full": 50.0,
        "eval_minibatch": 100.0,
    }

    # children runs
    child_runs = client.search_runs(
        root_run.info.experiment_id,
        filter_string=f"tags.mlflow.parentRunId = '{root_run.info.run_id}'",
        order_by=["attributes.start_time ASC"],
    )
    assert len(child_runs) == 4

    for i, run in enumerate(child_runs):
        if i % 2 == 0:
            assert run.data.metrics == {"eval": 50.0}
        else:
            assert run.data.metrics == {"eval": 100.0}
        artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
        assert "model.json" in artifacts
        assert run.data.params == {
            "Predict.signature.fields.0.description": "${question}",
            "Predict.signature.fields.0.prefix": "Question:",
            "Predict.signature.fields.1.description": "${answer}",
            "Predict.signature.fields.1.prefix": "Answer:",
            "Predict.signature.instructions": "Given the fields `question`, produce the fields `answer`.",  # noqa: E501
            "lm_params": json.dumps({
                "cache": True,
                "max_tokens": 1000,
                "model": "dummy",
                "model_type": "chat",
                "temperature": 0.0,
            }),
        }


@skip_when_testing_trace_sdk
def test_autolog_link_traces_loaded_model_custom_module():
    mlflow.dspy.autolog()
    dspy.settings.configure(
        lm=DummyLM([{"answer": "test output", REASONING_LM_FIELD: "No more responses"}] * 5)
    )
    dspy_model = CoT()

    model_infos = []
    for _ in range(5):
        with mlflow.start_run():
            model_infos.append(mlflow.dspy.log_model(dspy_model, name="model", pip_requirements=[]))

    for model_info in model_infos:
        loaded_model = mlflow.dspy.load_model(model_info.model_uri)
        loaded_model(model_info.model_id)

    traces = get_traces()
    assert len(traces) == len(model_infos)
    for trace in traces:
        model_id = json.loads(trace.data.request)["args"][0]
        assert model_id == trace.info.request_metadata[TraceMetadataKey.MODEL_ID]


@skip_when_testing_trace_sdk
def test_autolog_link_traces_loaded_model_custom_module_pyfunc():
    mlflow.dspy.autolog()
    dspy.settings.configure(
        lm=DummyLM([{"answer": "test output", REASONING_LM_FIELD: "No more responses"}] * 5)
    )
    dspy_model = CoT()

    model_infos = []
    for _ in range(5):
        with mlflow.start_run():
            model_infos.append(mlflow.dspy.log_model(dspy_model, name="model", pip_requirements=[]))

    for model_info in model_infos:
        pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
        pyfunc_model.predict(model_info.model_id)

    traces = get_traces()
    assert len(traces) == len(model_infos)
    for trace in traces:
        model_id = json.loads(trace.data.request)["args"][0]
        assert model_id == trace.info.request_metadata[TraceMetadataKey.MODEL_ID]


@skip_when_testing_trace_sdk
def test_autolog_link_traces_active_model():
    model = mlflow.create_external_model(name="test_model")
    mlflow.set_active_model(model_id=model.model_id)
    mlflow.dspy.autolog()
    dspy.settings.configure(
        lm=DummyLM([{"answer": "test output", REASONING_LM_FIELD: "No more responses"}] * 5)
    )
    dspy_model = CoT()

    model_infos = []
    for _ in range(5):
        with mlflow.start_run():
            model_infos.append(mlflow.dspy.log_model(dspy_model, name="model", pip_requirements=[]))

    for model_info in model_infos:
        pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
        pyfunc_model.predict(model_info.model_id)

    traces = get_traces()
    assert len(traces) == len(model_infos)
    for trace in traces:
        model_id = json.loads(trace.data.request)["args"][0]
        assert model_id != model.model_id
        assert trace.info.request_metadata[TraceMetadataKey.MODEL_ID] == model.model_id


@skip_when_testing_trace_sdk
def test_model_loading_set_active_model_id_without_fetching_logged_model():
    mlflow.dspy.autolog()
    dspy.settings.configure(
        lm=DummyLM([{"answer": "test output", REASONING_LM_FIELD: "No more responses"}])
    )
    dspy_model = CoT()

    model_info = mlflow.dspy.log_model(dspy_model, name="model", pip_requirements=[])

    with mock.patch("mlflow.get_logged_model", side_effect=Exception("get_logged_model failed")):
        loaded_model = mlflow.dspy.load_model(model_info.model_uri)
    loaded_model(model_info.model_id)

    traces = get_traces()
    assert len(traces) == 1
    model_id = json.loads(traces[0].data.request)["args"][0]
    assert model_id == traces[0].info.request_metadata[TraceMetadataKey.MODEL_ID]


def test_autolog_databricks_rm_retriever():
    mlflow.dspy.autolog()

    dspy.settings.configure(lm=DummyLM([{"output": "test output"}]))

    class DatabricksRM(dspy.Retrieve):
        def __init__(self, retrieve_uri):
            self.retrieve_uri = retrieve_uri

        def forward(self, query) -> list[str]:
            time.sleep(0.1)
            return dspy.Prediction(
                docs=["doc1", "doc2"],
                doc_ids=["id1", "id2"],
                doc_uris=["uri1", "uri2"] if self.retrieve_uri else None,
                extra_columns=[{"author": "Jim"}, {"author": "tom"}],
            )

    DatabricksRM.__module__ = "dspy.retrieve.databricks_rm"

    for retrieve_uri in [False, True]:
        retriever = DatabricksRM(retrieve_uri)
        result = retriever(query="test query")
        assert isinstance(result, dspy.Prediction)

        trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
        assert trace is not None
        assert trace.info.status == "OK"
        assert trace.info.execution_time_ms > 0

        spans = trace.data.spans
        assert len(spans) == 1
        assert spans[0].name == "DatabricksRM.forward"
        assert spans[0].span_type == SpanType.RETRIEVER
        assert spans[0].status.status_code == "OK"
        assert spans[0].inputs == {"query": "test query"}

        if retrieve_uri:
            uri1 = "uri1"
            uri2 = "uri2"
        else:
            uri1 = None
            uri2 = None

        assert spans[0].outputs == [
            {
                "page_content": "doc1",
                "metadata": {"doc_id": "id1", "doc_uri": uri1, "author": "Jim"},
                "id": "id1",
            },
            {
                "page_content": "doc2",
                "metadata": {"doc_id": "id2", "doc_uri": uri2, "author": "tom"},
                "id": "id2",
            },
        ]
