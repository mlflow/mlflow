import copy

import pytest

from mlflow.gateway.config import EndpointConfig
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.base import FallbackProvider, PassthroughAction, TrafficRouteProvider
from mlflow.gateway.providers.bedrock import AmazonBedrockProvider
from mlflow.gateway.providers.gemini import GeminiProvider
from mlflow.gateway.providers.openai import OpenAIProvider


def _config(provider):
    return EndpointConfig(**{
        "name": "target",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "name": "gpt-4o-mini" if provider == "openai" else "gemini-2.5-flash",
            "provider": provider,
            "config": {f"{provider}_api_key": "local-test"},
        },
    })


def test_native_preparation_preserves_request_fields_and_does_not_mutate_original():
    provider = OpenAIProvider(_config("openai"))
    original = {
        "messages": [{"role": "developer", "content": "{{literal}}"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "seed": 9223372036854775807,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "dynamic",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                },
            }
        ],
    }
    before = copy.deepcopy(original)
    result = provider.prepare_replay(PassthroughAction.OPENAI_CHAT, original)
    assert result == {
        key: False if key == "stream" else value
        for key, value in before.items()
        if key != "stream_options"
    }
    assert original == before


@pytest.mark.parametrize(("weights", "accepted"), [([1.0, 0.0], True), ([1.0, 1.0], False)])
def test_preflight_validates_only_reachable_traffic_targets(weights, accepted):
    provider = TrafficRouteProvider(
        [_config("openai"), _config("gemini")], weights, "TRAFFIC_SPLIT"
    )
    payload = {"messages": []}
    if accepted:
        assert provider.prepare_replay(PassthroughAction.OPENAI_CHAT, payload) == payload
    else:
        with pytest.raises(AIGatewayException, match="Unsupported passthrough"):
            provider.prepare_replay(PassthroughAction.OPENAI_CHAT, payload)


@pytest.mark.parametrize(("attempts", "accepted"), [(1, True), (2, False)])
def test_preflight_validates_only_reachable_fallback_targets(attempts, accepted):
    provider = FallbackProvider(
        [OpenAIProvider(_config("openai")), GeminiProvider(_config("gemini"))],
        max_attempts=attempts,
    )
    payload = {"messages": []}
    if accepted:
        assert provider.prepare_replay(PassthroughAction.OPENAI_CHAT, payload) == payload
    else:
        with pytest.raises(AIGatewayException, match="Unsupported passthrough"):
            provider.prepare_replay(PassthroughAction.OPENAI_CHAT, payload)


@pytest.mark.parametrize(
    ("model", "credentials", "status"),
    [
        ("amazon.nova-pro-v1:0", {"aws_bearer_token": "local-test"}, 400),
        (
            "anthropic.claude-3-5-sonnet-20241022-v2:0",
            {
                "aws_access_key_id": "local-test",
                "aws_secret_access_key": "local-test",
            },
            501,
        ),
    ],
)
def test_preflight_rejects_bedrock_configuration_incompatible_with_anthropic(
    model, credentials, status
):
    provider = AmazonBedrockProvider(
        EndpointConfig(**{
            "name": "target",
            "endpoint_type": "llm/v1/chat",
            "model": {
                "name": model,
                "provider": "bedrock",
                "config": {
                    "aws_config": {**credentials, "aws_region": "us-east-1"},
                },
            },
        })
    )
    with pytest.raises(AIGatewayException, match="Anthropic Messages passthrough") as error:
        provider.prepare_replay(PassthroughAction.ANTHROPIC_MESSAGES, {"messages": []})
    assert error.value.status_code == status
