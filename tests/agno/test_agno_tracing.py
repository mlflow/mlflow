from unittest.mock import MagicMock, patch

import pytest
from agno.agent import Agent
from agno.models.anthropic import Claude
from anthropic.types import Message, TextBlock, Usage
from opentelemetry import trace

import mlflow
import mlflow.agno
from mlflow.agno import _otel
from mlflow.environment_variables import MLFLOW_USE_DEFAULT_TRACER_PROVIDER

from tests.tracing.helper import get_traces


def _create_message(content):
    return Message(
        id="1",
        model="claude-sonnet-4-20250514",
        content=[TextBlock(text=content, type="text")],
        role="assistant",
        stop_reason="end_turn",
        stop_sequence=None,
        type="message",
        usage=Usage(input_tokens=5, output_tokens=7, total_tokens=12),
    )


@pytest.fixture
def simple_agent():
    return Agent(
        model=Claude(id="claude-sonnet-4-20250514"),
        instructions="Be concise.",
        markdown=True,
    )


@pytest.fixture(params=["true", "false"], ids=["isolated", "unified"])
def tracer_provider_mode(request, monkeypatch):
    monkeypatch.setenv(MLFLOW_USE_DEFAULT_TRACER_PROVIDER.name, request.param)
    return request.param


def test_autolog_setup_teardown():
    original_instrumentor = _otel._agno_instrumentor

    try:
        _otel._agno_instrumentor = None

        with patch("mlflow.get_tracking_uri", return_value="http://localhost:5000"):
            mlflow.agno.autolog(log_traces=True)
            assert _otel._agno_instrumentor is not None

            mlflow.agno.autolog(log_traces=False)
            assert _otel._agno_instrumentor is None
    finally:
        _otel._agno_instrumentor = original_instrumentor


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [True, False], ids=["async", "sync"])
async def test_creates_otel_spans(simple_agent, is_async, tracer_provider_mode):
    try:
        mlflow.agno.autolog(log_traces=True)

        mock_client = MagicMock()
        if is_async:

            async def _mock_create(*args, **kwargs):
                return _create_message("Paris")

            mock_client.messages.create.side_effect = _mock_create
        else:
            mock_client.messages.create.return_value = _create_message("Paris")

        mock_method = "get_async_client" if is_async else "get_client"
        with patch.object(Claude, mock_method, return_value=mock_client):
            if is_async:
                resp = await simple_agent.arun("Capital of France?")
            else:
                resp = simple_agent.run("Capital of France?")

        assert resp.content == "Paris"

        # Agno spans are routed through MLflow's own tracer provider, so they are captured as an
        # MLflow trace rather than emitted to the global OpenTelemetry provider.
        traces = get_traces()
        assert len(traces) == 1
        assert len(traces[0].data.spans) > 0
    finally:
        mlflow.agno.autolog(disable=True)


def test_failure_creates_spans(simple_agent, tracer_provider_mode):
    try:
        mlflow.agno.autolog(log_traces=True)

        mock_client = MagicMock()
        mock_client.messages.create.side_effect = RuntimeError("bang")
        with patch.object(Claude, "get_client", return_value=mock_client):
            # In agno >= 2.3.14, errors are caught internally and returned as error status
            from agno.run import RunStatus

            result = simple_agent.run("fail")
            assert result.status == RunStatus.error
            assert "bang" in result.content

        traces = get_traces()
        assert len(traces) == 1
        spans = traces[0].data.spans
        assert len(spans) > 0
    finally:
        mlflow.agno.autolog(disable=True)


def test_spans_nest_under_manual_mlflow_span(simple_agent, tracer_provider_mode):
    # Agno's OpenInference spans must nest under a manually-created mlflow.start_span() span
    # (one combined trace) rather than starting their own disconnected trace.
    try:
        mlflow.agno.autolog(log_traces=True)

        mock_client = MagicMock()
        mock_client.messages.create.return_value = _create_message("Paris")
        with patch.object(Claude, "get_client", return_value=mock_client):
            with mlflow.start_span(name="outer"):
                resp = simple_agent.run("Capital of France?")

        assert resp.content == "Paris"

        traces = get_traces()
        assert len(traces) == 1
        spans = traces[0].data.spans

        # The manual span is the single root, and there are Agno spans on top of it.
        roots = [s for s in spans if s.parent_id is None]
        assert len(roots) == 1
        assert roots[0].name == "outer"
        assert len(spans) > 1

        # Every span (including the Agno ones) descends from the manual "outer" root.
        by_id = {s.span_id: s for s in spans}
        for span in spans:
            current = span
            while current.parent_id is not None:
                current = by_id[current.parent_id]
            assert current.name == "outer"
    finally:
        mlflow.agno.autolog(disable=True)


def test_invalid_span_context_still_nests_under_manual_mlflow_span(tracer_provider_mode):
    # For a top-level Agno Team, OpenInference hands the tracer a context wrapping INVALID_SPAN to
    # force a root span

    try:
        mlflow.agno.autolog(log_traces=True)

        tracer = _otel._MlflowTracerProvider().get_tracer("openinference.instrumentation.agno")
        with mlflow.start_span(name="outer"):
            with tracer.start_as_current_span(
                "team", context=trace.set_span_in_context(trace.INVALID_SPAN)
            ):
                pass

        traces = get_traces()
        assert len(traces) == 1
        spans = traces[0].data.spans

        roots = [s for s in spans if s.parent_id is None]
        assert len(roots) == 1
        assert roots[0].name == "outer"

        team_span = next(s for s in spans if s.name == "team")
        assert team_span.parent_id == roots[0].span_id
    finally:
        mlflow.agno.autolog(disable=True)
