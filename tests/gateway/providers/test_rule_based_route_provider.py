from typing import Any

import pytest

import mlflow
from mlflow.entities import RoutingAttribute, RoutingCondition, RoutingConfig, RoutingRule
from mlflow.entities import RoutingOperator as Op
from mlflow.exceptions import MlflowException
from mlflow.gateway.constants import GatewaySpanAttributeKey
from mlflow.gateway.providers.base import BaseProvider, PassthroughAction, RuleBasedRouteProvider
from mlflow.gateway.schemas import chat, embeddings


class _RecordingProvider(BaseProvider):
    """Stands in for an upstream LLM provider so tests can see which group was chosen."""

    DISPLAY_NAME = "Recording"

    def __init__(self, name: str):
        self.name = name

    async def chat(self, payload):
        return self.name

    async def chat_stream(self, payload):
        yield self.name

    async def embeddings(self, payload):
        return self.name

    async def passthrough(self, action, payload, headers=None):
        return self.name

    async def proxy(self, path, payload, headers=None):
        return self.name


def _provider(enable_tracing: bool = False) -> RuleBasedRouteProvider:
    config = RoutingConfig(
        default_group="budget",
        rules=[
            RoutingRule(
                name="long",
                route_to="frontier",
                conditions=[
                    RoutingCondition(
                        RoutingAttribute.ESTIMATED_INPUT_TOKENS, Op.GT, number_value=100
                    )
                ],
            ),
            RoutingRule(
                name="streaming",
                route_to="frontier",
                conditions=[RoutingCondition(RoutingAttribute.STREAM, Op.EQ, bool_value=True)],
            ),
        ],
    )
    return RuleBasedRouteProvider(
        group_providers={
            "budget": _RecordingProvider("budget"),
            "frontier": _RecordingProvider("frontier"),
        },
        routing_config=config,
        enable_tracing=enable_tracing,
    )


def _chat(content: str, **kwargs: Any) -> chat.RequestPayload:
    return chat.RequestPayload(messages=[{"role": "user", "content": content}], **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize(("content", "expected"), [("hi", "budget"), ("x" * 1000, "frontier")])
async def test_chat_routes_by_payload(content, expected):
    assert await _provider().chat(_chat(content)) == expected


@pytest.mark.asyncio
async def test_chat_stream_routes_by_payload():
    chunks = [c async for c in _provider().chat_stream(_chat("x" * 1000, stream=True))]
    assert chunks == ["frontier"]


@pytest.mark.asyncio
async def test_embeddings_route_by_input_size():
    provider = _provider()
    assert await provider.embeddings(embeddings.RequestPayload(input="hi")) == "budget"
    assert await provider.embeddings(embeddings.RequestPayload(input="x" * 1000)) == "frontier"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "payload", "expected"),
    [
        (
            PassthroughAction.OPENAI_CHAT,
            {"messages": [{"role": "user", "content": "hi"}]},
            "budget",
        ),
        (
            PassthroughAction.ANTHROPIC_MESSAGES,
            {"messages": [{"role": "user", "content": "x" * 1000}], "max_tokens": 10},
            "frontier",
        ),
        # Gemini picks streaming by route, not by a body field
        (
            PassthroughAction.GEMINI_STREAM_GENERATE_CONTENT,
            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            "frontier",
        ),
        (
            PassthroughAction.GEMINI_GENERATE_CONTENT,
            {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
            "budget",
        ),
    ],
)
async def test_passthrough_routes_by_payload(action, payload, expected):
    assert await _provider().passthrough(action, payload) == expected


@pytest.mark.asyncio
async def test_proxy_uses_default_group():
    assert await _provider().proxy("v1/anything", {"messages": "x" * 1000}) == "budget"


@pytest.mark.asyncio
async def test_records_routing_decision_on_active_span():
    provider = _provider(enable_tracing=True)
    with mlflow.start_span("gateway") as span:
        await provider.chat(_chat("x" * 1000))
    trace = mlflow.get_trace(span.trace_id)
    attributes = trace.data.spans[0].attributes
    assert attributes[GatewaySpanAttributeKey.ROUTING_GROUP] == "frontier"
    assert attributes[GatewaySpanAttributeKey.ROUTING_RULE] == "long"


def test_requires_default_group_provider():
    with pytest.raises(MlflowException, match="Default routing group 'budget' has no usable"):
        RuleBasedRouteProvider(
            group_providers={"frontier": _RecordingProvider("frontier")},
            routing_config=RoutingConfig(default_group="budget"),
        )
