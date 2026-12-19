import base64
import io
import json
import struct
import zlib
from typing import Any
from unittest import mock

import pydantic
import pytest
from aiohttp import ClientTimeout
from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import ValidationError

from mlflow.environment_variables import MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS
from mlflow.exceptions import MlflowException
from mlflow.gateway.config import (
    AmazonBedrockConfig,
    AWSBaseConfig,
    AWSIdAndKey,
    AWSRole,
    EndpointConfig,
)
from mlflow.gateway.exceptions import AIGatewayException
from mlflow.gateway.providers.base import PassthroughAction
from mlflow.gateway.providers.bedrock import AmazonBedrockModelProvider, AmazonBedrockProvider
from mlflow.gateway.schemas import chat, completions, embeddings
from mlflow.gateway.ssrf import upstream_ssrf_protection

from tests.gateway.providers.test_anthropic import (
    completions_response as anthropic_completions_response,
)
from tests.gateway.providers.test_anthropic import (
    parsed_completions_response as anthropic_parsed_completions_response,
)
from tests.gateway.providers.test_cohere import completions_response as cohere_completions_response
from tests.gateway.tools import MockAsyncResponse, MockAsyncStreamingResponse, mock_http_client


def ai21_completion_response():
    return {
        "id": 1234,
        "prompt": {
            "text": "This is a test",
            "tokens": [
                {
                    "generatedToken": {
                        "token": "▁This▁is▁a",
                        "logprob": -7.127955436706543,
                        "raw_logprob": -7.127955436706543,
                    },
                    "topTokens": None,
                    "textRange": {"start": 0, "end": 9},
                },
                {
                    "generatedToken": {
                        "token": "▁test",
                        "logprob": -4.926638126373291,
                        "raw_logprob": -4.926638126373291,
                    },
                    "topTokens": None,
                    "textRange": {"start": 9, "end": 14},
                },
            ],
        },
        "completions": [
            {
                "data": {
                    "text": "\nIt looks like",
                    "tokens": [
                        {
                            "generatedToken": {
                                "token": "<|newline|>",
                                "logprob": -0.021781044080853462,
                                "raw_logprob": -0.021781044080853462,
                            },
                            "topTokens": None,
                            "textRange": {"start": 0, "end": 1},
                        },
                        {
                            "generatedToken": {
                                "token": "▁It▁looks▁like",
                                "logprob": -3.2340049743652344,
                                "raw_logprob": -3.2340049743652344,
                            },
                            "topTokens": None,
                            "textRange": {"start": 1, "end": 14},
                        },
                        {
                            "generatedToken": {
                                "token": "<|endoftext|>",
                                "logprob": -0.01683046855032444,
                                "raw_logprob": -0.01683046855032444,
                            },
                            "topTokens": None,
                            "textRange": {"start": 14, "end": 14},
                        },
                    ],
                },
                "finishReason": {"reason": "endoftext"},
            }
        ],
    }


def ai21_parsed_completion_response(mdl):
    return {
        "id": None,
        "object": "text_completion",
        "created": 1677858242,
        "model": mdl,
        "choices": [
            {
                "text": "\nIt looks like",
                "index": 0,
                "finish_reason": None,
            }
        ],
        "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
    }


bedrock_model_provider_fixtures = [
    {
        "provider": AmazonBedrockModelProvider.ANTHROPIC,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "anthropic.claude-v1",
            },
        },
        "response": anthropic_completions_response(),
        "expected": anthropic_parsed_completions_response(),
        "request": {"prompt": "How does a car work?", "max_tokens": 200},
        "model_request": {
            "max_tokens_to_sample": 200,
            "prompt": "\n\nHuman: How does a car work?\n\nAssistant:",
            "stop_sequences": ["\n\nHuman:"],
            "anthropic_version": "bedrock-2023-05-31",
        },
    },
    {
        "provider": AmazonBedrockModelProvider.ANTHROPIC,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "anthropic.claude-v2",
            },
        },
        "response": anthropic_completions_response(),
        "expected": anthropic_parsed_completions_response(),
        "request": {"prompt": "How does a car work?", "max_tokens": 200},
        "model_request": {
            "max_tokens_to_sample": 200,
            "prompt": "\n\nHuman: How does a car work?\n\nAssistant:",
            "stop_sequences": ["\n\nHuman:"],
            "anthropic_version": "bedrock-2023-05-31",
        },
    },
    {
        "provider": AmazonBedrockModelProvider.ANTHROPIC,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "anthropic.claude-instant-v1",
            },
        },
        "response": anthropic_completions_response(),
        "expected": anthropic_parsed_completions_response(),
        "request": {"prompt": "How does a car work?", "max_tokens": 200},
        "model_request": {
            "max_tokens_to_sample": 200,
            "prompt": "\n\nHuman: How does a car work?\n\nAssistant:",
            "stop_sequences": ["\n\nHuman:"],
            "anthropic_version": "bedrock-2023-05-31",
        },
    },
    {
        "provider": AmazonBedrockModelProvider.AMAZON,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "amazon.titan-tg1-large",
            },
        },
        "request": {
            "prompt": "This is a test",
            "n": 1,
            "temperature": 0.5,
            "stop": ["foobar"],
            "max_tokens": 1000,
        },
        "response": {
            "results": [
                {
                    "tokenCount": 5,
                    "outputText": "\nThis is a test",
                    "completionReason": "FINISH",
                }
            ],
            "inputTextTokenCount": 4,
        },
        "expected": {
            "id": None,
            "object": "text_completion",
            "created": 1677858242,
            "model": "amazon.titan-tg1-large",
            "choices": [
                {
                    "text": "\nThis is a test",
                    "index": 0,
                    "finish_reason": None,
                }
            ],
            "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
        },
        "model_request": {
            "inputText": "This is a test",
            "textGenerationConfig": {
                "temperature": 0.25,
                "stopSequences": ["foobar"],
                "maxTokenCount": 1000,
            },
        },
    },
    {
        # Titan names the nucleus-sampling field `topP`; forwarding `top_p` verbatim
        # sends a key Bedrock does not recognise and silently ignores.
        "provider": AmazonBedrockModelProvider.AMAZON,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "amazon.titan-tg1-large",
            },
        },
        "request": {
            "prompt": "This is a test",
            "max_tokens": 1000,
            "top_p": 0.9,
        },
        "response": {
            "results": [
                {
                    "tokenCount": 5,
                    "outputText": "\nThis is a test",
                    "completionReason": "FINISH",
                }
            ],
            "inputTextTokenCount": 4,
        },
        "expected": {
            "id": None,
            "object": "text_completion",
            "created": 1677858242,
            "model": "amazon.titan-tg1-large",
            "choices": [
                {
                    "text": "\nThis is a test",
                    "index": 0,
                    "finish_reason": None,
                }
            ],
            "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None},
        },
        "model_request": {
            "inputText": "This is a test",
            "textGenerationConfig": {
                "maxTokenCount": 1000,
                "topP": 0.9,
            },
        },
    },
    {
        "provider": AmazonBedrockModelProvider.AI21,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "ai21.j2-ultra",
            },
        },
        "request": {
            "prompt": "This is a test",
        },
        "response": ai21_completion_response(),
        "expected": ai21_parsed_completion_response("ai21.j2-ultra"),
        "model_request": {"prompt": "This is a test"},
    },
    {
        # Same as above for Jurassic, which also names the field `topP`.
        "provider": AmazonBedrockModelProvider.AI21,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "ai21.j2-ultra",
            },
        },
        "request": {
            "prompt": "This is a test",
            "max_tokens": 1000,
            "top_p": 0.9,
        },
        "response": ai21_completion_response(),
        "expected": ai21_parsed_completion_response("ai21.j2-ultra"),
        "model_request": {
            "prompt": "This is a test",
            "maxTokens": 1000,
            "topP": 0.9,
        },
    },
    {
        "provider": AmazonBedrockModelProvider.AI21,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "ai21.j2-mid",
            },
        },
        "request": {"prompt": "This is a test", "n": 2, "max_tokens": 1000, "stop": ["foobar"]},
        "response": ai21_completion_response(),
        "expected": ai21_parsed_completion_response("ai21.j2-mid"),
        "model_request": {
            "prompt": "This is a test",
            "stopSequences": ["foobar"],
            "maxTokens": 1000,
            "numResults": 2,
        },
    },
    {
        "provider": AmazonBedrockModelProvider.COHERE,
        "config": {
            "name": "completions",
            "endpoint_type": "llm/v1/completions",
            "model": {
                "provider": "bedrock",
                "name": "cohere.command",
            },
        },
        "request": {
            "prompt": "This is a test",
        },
        "response": cohere_completions_response(),
        "expected": {},
        "model_request": {},
    },
]

bedrock_aws_configs = [
    ({"aws_region": "us-east-1"}, AWSBaseConfig),
    (
        {
            "aws_region": "us-east-1",
            "aws_access_key_id": "test-access-key-id",
            "aws_secret_access_key": "test-secret-access-key",
            "aws_session_token": "test-session-token",
        },
        AWSIdAndKey,
    ),
    (
        {
            "aws_region": "us-east-1",
            "aws_access_key_id": "test-access-key-id",
            "aws_secret_access_key": "test-secret-access-key",
        },
        AWSIdAndKey,
    ),
    ({"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"}, AWSRole),
]


@pytest.mark.parametrize(
    "region",
    [
        "",
        "us-east-1",
        "eu-west-1",
        "ap-southeast-5",
        "us-gov-west-1",
        "cn-north-1",
        "us-iso-east-1",
        "us-isob-east-1",
        "eu-isoe-west-1",
        "us-isof-south-1",
        "eusc-de-east-1",
    ],
)
def test_aws_region_valid(region):
    config = AWSBaseConfig(aws_region=region)
    assert config.aws_region == region


_INVALID_AWS_REGIONS = [
    "evil.example",
    "evil.example#",
    "evil.example/#",
    "x.evil.example?",
    "https://example.com",
    "example/path",
    "region@host",
    "US-EAST-1",
    "us-east-1\n",
]


@pytest.mark.parametrize("region", _INVALID_AWS_REGIONS)
def test_aws_region_invalid(region):
    with pytest.raises(ValidationError, match="aws_region"):
        AWSBaseConfig(aws_region=region)


@pytest.mark.parametrize("region", _INVALID_AWS_REGIONS)
@pytest.mark.parametrize(
    "credentials",
    [
        {"aws_bearer_token": "bedrock-api-key"},
        {"aws_access_key_id": "test-access-key-id", "aws_secret_access_key": "test-secret"},
        {"aws_role_arn": "test-aws-role-arn"},
        {},
    ],
)
def test_bedrock_config_rejects_invalid_aws_region(credentials, region):
    with pytest.raises(ValidationError, match="aws_region"):
        AmazonBedrockConfig(aws_config={**credentials, "aws_region": region})


def test_endpoint_config_hides_bedrock_secrets_in_region_errors():
    config = {
        "name": "claude",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": "anthropic.claude-3-haiku",
            "config": {
                "aws_config": {"aws_region": "evil.example/#", "aws_bearer_token": "TOPSECRET"}
            },
        },
    }
    with pytest.raises(ValidationError, match="aws_region must contain only") as exc:
        EndpointConfig(**config)
    assert "TOPSECRET" not in str(exc.value)


def _merge_model_and_aws_config(config, aws_config):
    return {
        **config,
        "model": {
            **config["model"],
            "config": {**config["model"].get("config", {}), "aws_config": aws_config},
        },
    }


def _assert_any_call_at_least(mobj, *args, **kwargs):
    if not mobj.call_args_list:
        raise AssertionError(f"no calls to {mobj=}")
    for call in mobj.call_args_list:
        if all(call.kwargs.get(k) == v for k, v in kwargs.items()) and all(
            call.args[i] == v for i, v in enumerate(args)
        ):
            return
    else:
        raise AssertionError(f"No valid call to {mobj=} with {args=} and {kwargs=}")


def test_get_provider_name():
    provider = AmazonBedrockProvider.__new__(AmazonBedrockProvider)
    assert provider.DISPLAY_NAME == "Amazon Bedrock"
    assert provider.get_provider_name() == "bedrock"


@pytest.mark.parametrize(("aws_config", "expected"), bedrock_aws_configs)
def test_bedrock_aws_config(aws_config, expected):
    assert isinstance(
        AmazonBedrockConfig.model_validate({"aws_config": aws_config}).aws_config, expected
    )


@pytest.mark.parametrize(
    ("provider", "config"),
    [(fix["provider"], fix["config"]) for fix in bedrock_model_provider_fixtures][:1],
)
@pytest.mark.parametrize("aws_config", [c for c, _ in bedrock_aws_configs])
def test_bedrock_aws_client(provider, config, aws_config):
    with mock.patch("boto3.Session") as mock_session:
        mock_client = mock.Mock()
        mock_assume_role = mock.Mock()
        mock_assume_role.return_value = mock.MagicMock()

        mock_session.return_value.client = mock_client
        mock_client.return_value.assume_role = mock_assume_role

        provider = AmazonBedrockProvider(
            EndpointConfig(**_merge_model_and_aws_config(config, aws_config))
        )
        provider.get_bedrock_client()

        if "aws_region" in aws_config:
            _assert_any_call_at_least(mock_session, region_name=aws_config["aws_region"])

        if "aws_role_arn" in aws_config:
            _assert_any_call_at_least(mock_client, service_name="sts")
            _assert_any_call_at_least(mock_assume_role, RoleArn=aws_config["aws_role_arn"])
            _assert_any_call_at_least(mock_client, service_name="bedrock-runtime")

        elif {"aws_secret_access_key", "aws_access_key_id"} <= set(aws_config):
            _assert_any_call_at_least(mock_client, service_name="bedrock-runtime")
            _assert_any_call_at_least(
                mock_client,
                **{
                    k: v
                    for k, v in aws_config.items()
                    if k in {"aws_secret_access_key", "aws_access_key_id"}
                },
            )


def test_bedrock_config_api_base_defaults_to_none():
    config = AmazonBedrockConfig.model_validate({
        "aws_config": {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"}
    })
    assert config.api_base is None


def test_bedrock_config_accepts_api_base():
    config = AmazonBedrockConfig.model_validate({
        "aws_config": {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"},
        "api_base": "https://bedrock-runtime.example-vpce.amazonaws.com",
    })
    assert config.api_base == "https://bedrock-runtime.example-vpce.amazonaws.com"


def test_bedrock_client_maps_api_base_to_endpoint_url_when_set():
    fixture = bedrock_model_provider_fixtures[0]
    aws_config = {
        "aws_region": "us-east-1",
        "aws_access_key_id": "test-access-key-id",
        "aws_secret_access_key": "test-secret-access-key",
    }
    api_base = "https://bedrock-runtime.example-vpce.amazonaws.com"

    with mock.patch("boto3.Session") as mock_session:
        mock_client = mock.Mock()
        mock_session.return_value.client = mock_client

        endpoint_config = _merge_model_and_aws_config(fixture["config"], aws_config)
        endpoint_config["model"]["config"]["api_base"] = api_base

        provider = AmazonBedrockProvider(EndpointConfig(**endpoint_config))
        provider.get_bedrock_client()

        _assert_any_call_at_least(
            mock_client, service_name="bedrock-runtime", endpoint_url=api_base
        )


def test_bedrock_client_omits_endpoint_url_when_api_base_unset():
    fixture = bedrock_model_provider_fixtures[0]
    aws_config = {
        "aws_region": "us-east-1",
        "aws_access_key_id": "test-access-key-id",
        "aws_secret_access_key": "test-secret-access-key",
    }

    with mock.patch("boto3.Session") as mock_session:
        mock_client = mock.Mock()
        mock_session.return_value.client = mock_client

        provider = AmazonBedrockProvider(
            EndpointConfig(**_merge_model_and_aws_config(fixture["config"], aws_config))
        )
        provider.get_bedrock_client()

        runtime_calls = [
            call
            for call in mock_client.call_args_list
            if call.kwargs.get("service_name") == "bedrock-runtime"
        ]
        assert runtime_calls, "bedrock-runtime client was never created"
        assert all("endpoint_url" not in call.kwargs for call in runtime_calls)


def test_bedrock_role_client_keeps_sts_on_its_default_endpoint():
    # api_base names the Bedrock runtime endpoint only; sending AssumeRole there would fail.
    fixture = bedrock_model_provider_fixtures[0]
    aws_config = {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"}
    api_base = "https://bedrock-runtime.example-vpce.amazonaws.com"

    with mock.patch("boto3.Session") as mock_session:
        mock_client = mock.MagicMock()
        mock_session.return_value.client = mock_client

        endpoint_config = _merge_model_and_aws_config(fixture["config"], aws_config)
        endpoint_config["model"]["config"]["api_base"] = api_base
        AmazonBedrockProvider(EndpointConfig(**endpoint_config)).get_bedrock_client()

    clients = {call.kwargs["service_name"]: call.kwargs for call in mock_client.call_args_list}
    assert "endpoint_url" not in clients["sts"]
    assert clients["bedrock-runtime"]["endpoint_url"] == api_base


@pytest.mark.asyncio
@pytest.mark.parametrize("aws_config", [c[0] for c in bedrock_aws_configs])
@pytest.mark.parametrize(
    ("provider", "config", "payload", "response", "expected", "model_request"),
    [
        pytest.param(
            fix["provider"],
            fix["config"],
            fix["request"],
            fix["response"],
            fix["expected"],
            fix["model_request"],
            marks=[]
            if fix["provider"] is not AmazonBedrockModelProvider.COHERE
            else pytest.mark.skip("Cohere isn't available on Amazon Bedrock yet"),
        )
        for fix in bedrock_model_provider_fixtures
    ],
)
async def test_bedrock_request_response(
    provider, config, payload, response, expected, model_request, aws_config
):
    with (
        mock.patch("time.time", return_value=1677858242),
        mock.patch(
            "mlflow.gateway.providers.bedrock.AmazonBedrockProvider._request", return_value=response
        ) as mock_request,
    ):
        if not expected:
            pytest.skip("no expected value")

        expected["model"] = config["model"]["name"]

        provider = AmazonBedrockProvider(
            EndpointConfig(**_merge_model_and_aws_config(config, aws_config))
        )
        response = await provider.completions(completions.RequestPayload(**payload))
        assert jsonable_encoder(response) == expected

        mock_request.assert_called_once()
        mock_request.assert_called_once_with(model_request)


@pytest.mark.asyncio
@pytest.mark.parametrize("aws_config", [c[0] for c in bedrock_aws_configs])
async def test_bedrock_titan_rejects_top_p_zero(aws_config):
    # MLflow accepts top_p=0, but Titan requires topP to be strictly greater than 0.
    config = {
        "name": "completions",
        "endpoint_type": "llm/v1/completions",
        "model": {
            "provider": "bedrock",
            "name": "amazon.titan-tg1-large",
        },
    }
    provider = AmazonBedrockProvider(
        EndpointConfig(**_merge_model_and_aws_config(config, aws_config))
    )
    payload = completions.RequestPayload(prompt="This is a test", max_tokens=1000, top_p=0)

    with (
        mock.patch(
            "mlflow.gateway.providers.bedrock.AmazonBedrockProvider._request"
        ) as mock_request,
        pytest.raises(
            AIGatewayException, match="'top_p' must be greater than 0 for AWS Titan models"
        ) as exc_info,
    ):
        await provider.completions(payload)

    assert exc_info.value.status_code == 422
    mock_request.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_name", "model_family"),
    [("amazon.titan-tg1-large", "AWS Titan"), ("ai21.j2-ultra", "AI21 Labs")],
)
async def test_bedrock_completions_rejects_top_k(model_name, model_family):
    config = {
        "name": "completions",
        "endpoint_type": "llm/v1/completions",
        "model": {"provider": "bedrock", "name": model_name},
    }
    provider = AmazonBedrockProvider(
        EndpointConfig(**_merge_model_and_aws_config(config, bedrock_aws_configs[0][0]))
    )
    payload = completions.RequestPayload(prompt="This is a test", top_k=5)

    with (
        mock.patch(
            "mlflow.gateway.providers.bedrock.AmazonBedrockProvider._request"
        ) as mock_request,
        pytest.raises(
            AIGatewayException, match=f"'top_k' is not supported for {model_family} models"
        ) as exc_info,
    ):
        await provider.completions(payload)

    assert exc_info.value.status_code == 422
    mock_request.assert_not_called()


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("us.anthropic.claude-3-sonnet", AmazonBedrockModelProvider.ANTHROPIC),
        ("apac.anthropic.claude-3-haiku", AmazonBedrockModelProvider.ANTHROPIC),
        ("anthropic.claude-3-5-sonnet", AmazonBedrockModelProvider.ANTHROPIC),
        ("ai21.jamba-1-5-large-v1:0", AmazonBedrockModelProvider.AI21),
        ("cohere.embed-multilingual-v3", AmazonBedrockModelProvider.COHERE),
        ("us.amazon.nova-premier-v1:0", AmazonBedrockModelProvider.AMAZON),
    ],
)
def test_amazon_bedrock_model_provider(model_name, expected):
    provider = AmazonBedrockModelProvider.of_str(model_name)
    assert provider == expected


# ---- Converse API tests ----


def _make_converse_provider():
    """Create a provider with a mock boto3 client for Converse API tests."""

    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "config": {"aws_config": {"aws_region": "us-east-1"}},
        },
    }
    return AmazonBedrockProvider(EndpointConfig(**config))


def _converse_response():
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [{"text": "Hello from Bedrock!"}],
            }
        },
        "stopReason": "end_turn",
        "usage": {
            "inputTokens": 10,
            "outputTokens": 20,
            "totalTokens": 30,
        },
    }


def _converse_response_with_tool_use():
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {
                        "toolUse": {
                            "toolUseId": "tool_abc123",
                            "name": "add",
                            "input": {"a": 17, "b": 25},
                        }
                    }
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": {
            "inputTokens": 30,
            "outputTokens": 10,
            "totalTokens": 40,
        },
    }


def _converse_stream_response():
    return {
        "stream": iter([
            {"contentBlockDelta": {"delta": {"text": "Hello"}}},
            {"contentBlockDelta": {"delta": {"text": " from Bedrock!"}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": {"inputTokens": 10, "outputTokens": 20, "totalTokens": 30}}},
        ])
    }


def _embeddings_invoke_response():
    body = io.BytesIO(b'{"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 5}')
    return {"body": body}


@pytest.mark.asyncio
async def test_bedrock_converse_chat():

    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Hello"}],
        )
        response = await provider.chat(payload)

    result = jsonable_encoder(response)
    assert result["choices"][0]["message"]["content"] == "Hello from Bedrock!"
    assert result["choices"][0]["message"]["role"] == "assistant"
    assert result["usage"]["prompt_tokens"] == 10
    assert result["usage"]["completion_tokens"] == 20
    mock_client.converse.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_converse_chat_stream():

    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = _converse_stream_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "Hello"}],
        )
        chunks = [jsonable_encoder(chunk) async for chunk in provider.chat_stream(payload)]

    # Should have: 2 text deltas + 1 stop + 1 usage
    assert len(chunks) == 4
    assert chunks[0]["choices"][0]["delta"]["content"] == "Hello"
    assert chunks[1]["choices"][0]["delta"]["content"] == " from Bedrock!"
    assert chunks[2]["choices"][0]["finish_reason"] == "stop"
    assert chunks[3]["usage"]["prompt_tokens"] == 10
    mock_client.converse_stream.assert_called_once()


_CACHE_USAGE = {
    "inputTokens": 20,
    "outputTokens": 5,
    "totalTokens": 25,
    "cacheReadInputTokens": 2000,
    "cacheWriteInputTokens": 300,
}


def _assert_cache_usage(usage):
    assert usage["prompt_tokens"] == 2320
    assert usage["completion_tokens"] == 5
    assert usage["total_tokens"] == 2325
    assert usage["prompt_tokens_details"]["cached_tokens"] == 2000
    assert usage["cache_creation_input_tokens"] == 300


@pytest.mark.asyncio
async def test_bedrock_converse_chat_cache_tokens():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    response = _converse_response()
    response["usage"] = _CACHE_USAGE
    mock_client.converse.return_value = response

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        result = jsonable_encoder(await provider.chat(payload))

    _assert_cache_usage(result["usage"])
    mock_client.converse.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_converse_chat_stream_cache_tokens():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = {
        "stream": iter([
            {"contentBlockDelta": {"delta": {"text": "Hello"}}},
            {"messageStop": {"stopReason": "end_turn"}},
            {"metadata": {"usage": _CACHE_USAGE}},
        ])
    }

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        chunks = [jsonable_encoder(chunk) async for chunk in provider.chat_stream(payload)]

    _assert_cache_usage(chunks[-1]["usage"])
    mock_client.converse_stream.assert_called_once()


_STOP_REASON_CASES = [
    ("end_turn", "stop"),
    ("tool_use", "tool_calls"),
    ("max_tokens", "length"),
    ("model_context_window_exceeded", "length"),
    ("content_filtered", "content_filter"),
    ("guardrail_intervened", "content_filter"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("stop_reason", "expected"), _STOP_REASON_CASES)
async def test_bedrock_converse_chat_finish_reason(stop_reason, expected):
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    response = _converse_response()
    response["stopReason"] = stop_reason
    mock_client.converse.return_value = response

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        result = jsonable_encoder(await provider.chat(payload))

    assert result["choices"][0]["finish_reason"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("stop_reason", "expected"), _STOP_REASON_CASES)
async def test_bedrock_converse_chat_stream_finish_reason(stop_reason, expected):
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = {
        "stream": iter([
            {"contentBlockDelta": {"delta": {"text": "Hello"}}},
            {"messageStop": {"stopReason": stop_reason}},
        ])
    }

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        chunks = [jsonable_encoder(chunk) async for chunk in provider.chat_stream(payload)]

    assert chunks[-1]["choices"][0]["finish_reason"] == expected


def _tool_stream_events(*blocks):
    events = [{"messageStart": {"role": "assistant"}}]
    for i, block in enumerate(blocks):
        if block == "text":
            delta = {"text": "Let me check."}
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": delta}})
        else:
            start = {"toolUse": {"toolUseId": f"tool_{i}", "name": block}}
            events.append({"contentBlockStart": {"contentBlockIndex": i, "start": start}})
            delta = {"toolUse": {"input": "{}"}}
            events.append({"contentBlockDelta": {"contentBlockIndex": i, "delta": delta}})
        events.append({"contentBlockStop": {"contentBlockIndex": i}})
    events.append({"messageStop": {"stopReason": "tool_use"}})
    return {"stream": iter(events)}


def test_bedrock_config_guardrail_defaults_to_none():
    config = AmazonBedrockConfig.model_validate({
        "aws_config": {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"}
    })
    assert config.guardrail_config is None


@pytest.mark.parametrize("trace", [None, "enabled", "disabled", "enabled_full"])
def test_bedrock_config_accepts_guardrail(trace):
    guardrail = {"guardrail_identifier": "gr-abc123", "guardrail_version": "DRAFT"}
    if trace is not None:
        guardrail["trace"] = trace
    config = AmazonBedrockConfig.model_validate({
        "aws_config": {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"},
        "guardrail_config": guardrail,
    })
    assert config.guardrail_config.guardrail_identifier == "gr-abc123"
    assert config.guardrail_config.guardrail_version == "DRAFT"
    assert config.guardrail_config.trace == trace


def test_bedrock_config_rejects_invalid_guardrail_trace():
    with pytest.raises(pydantic.ValidationError, match="guardrail_config.trace"):
        AmazonBedrockConfig.model_validate({
            "aws_config": {"aws_region": "us-east-1", "aws_role_arn": "test-aws-role-arn"},
            "guardrail_config": {
                "guardrail_identifier": "gr-abc123",
                "guardrail_version": "DRAFT",
                "trace": "verbose",
            },
        })


def _make_converse_provider_with_guardrail(trace=None):
    guardrail = {"guardrail_identifier": "gr-abc123", "guardrail_version": "DRAFT"}
    if trace is not None:
        guardrail["trace"] = trace
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "config": {
                "aws_config": {"aws_region": "us-east-1"},
                "guardrail_config": guardrail,
            },
        },
    }
    return AmazonBedrockProvider(EndpointConfig(**config))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        (("text", "get_weather"), [(0, "tool_1"), (0, None)]),
        (
            ("text", "get_weather", "get_time"),
            [(0, "tool_1"), (0, None), (1, "tool_2"), (1, None)],
        ),
    ],
)
async def test_bedrock_converse_chat_stream_tool_call_index(blocks, expected):
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = _tool_stream_events(*blocks)

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        chunks = [jsonable_encoder(chunk) async for chunk in provider.chat_stream(payload)]

    tool_calls = [tc for c in chunks for tc in c["choices"][0]["delta"].get("tool_calls") or []]
    assert [(tc["index"], tc.get("id")) for tc in tool_calls] == expected
    mock_client.converse_stream.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("trace", "expected_guardrail"),
    [
        (None, {"guardrailIdentifier": "gr-abc123", "guardrailVersion": "DRAFT"}),
        (
            "enabled",
            {
                "guardrailIdentifier": "gr-abc123",
                "guardrailVersion": "DRAFT",
                "trace": "enabled",
            },
        ),
    ],
)
async def test_bedrock_converse_chat_passes_guardrail_config(trace, expected_guardrail):
    provider = _make_converse_provider_with_guardrail(trace=trace)
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    mock_client.converse.assert_called_once()
    assert mock_client.converse.call_args.kwargs["guardrailConfig"] == expected_guardrail


@pytest.mark.asyncio
async def test_bedrock_converse_chat_stream_passes_guardrail_config():
    provider = _make_converse_provider_with_guardrail()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = _converse_stream_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        [chunk async for chunk in provider.chat_stream(payload)]

    mock_client.converse_stream.assert_called_once()
    assert mock_client.converse_stream.call_args.kwargs["guardrailConfig"] == {
        "guardrailIdentifier": "gr-abc123",
        "guardrailVersion": "DRAFT",
    }


@pytest.mark.asyncio
async def test_bedrock_converse_chat_omits_guardrail_config_when_unset():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    mock_client.converse.assert_called_once()
    assert "guardrailConfig" not in mock_client.converse.call_args.kwargs


@pytest.mark.asyncio
async def test_bedrock_converse_chat_wraps_system_prompt_in_guard_content():
    provider = _make_converse_provider_with_guardrail()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(
            chat.RequestPayload(
                messages=[
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hello"},
                ]
            )
        )

    kwargs = mock_client.converse.call_args.kwargs
    assert kwargs["system"] == [{"guardContent": {"text": {"text": "You are helpful."}}}]
    # Regular messages stay untagged so the guardrail keeps assessing all of them.
    assert kwargs["messages"] == [{"role": "user", "content": [{"text": "Hello"}]}]


@pytest.mark.asyncio
async def test_bedrock_converse_chat_leaves_system_prompt_plain_without_guardrail():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(
            chat.RequestPayload(
                messages=[
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "Hello"},
                ]
            )
        )

    assert mock_client.converse.call_args.kwargs["system"] == [{"text": "You are helpful."}]


@pytest.mark.asyncio
async def test_bedrock_converse_chat_keeps_cache_points_when_wrapping_system_prompt():
    provider = _make_converse_provider_with_guardrail()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(
            chat.RequestPayload(
                messages=[
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "text": "Rules",
                                "cache_control": {"type": "ephemeral"},
                            },
                            {"type": "text", "text": "Tone"},
                        ],
                    },
                    {"role": "user", "content": "Hello"},
                ]
            )
        )

    assert mock_client.converse.call_args.kwargs["system"] == [
        {"guardContent": {"text": {"text": "Rules"}}},
        {"cachePoint": {"type": "default"}},
        {"guardContent": {"text": {"text": "Tone"}}},
    ]


@pytest.mark.asyncio
async def test_bedrock_converse_chat_stream_wraps_system_prompt_in_guard_content():
    provider = _make_converse_provider_with_guardrail()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = _converse_stream_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ]
        )
        [chunk async for chunk in provider.chat_stream(payload)]

    assert mock_client.converse_stream.call_args.kwargs["system"] == [
        {"guardContent": {"text": {"text": "You are helpful."}}}
    ]


@pytest.mark.parametrize("endpoint_type", ["llm/v1/completions", "llm/v1/embeddings"])
def test_bedrock_guardrail_rejected_on_non_chat_endpoint(endpoint_type):
    config = {
        "name": "not-chat",
        "endpoint_type": endpoint_type,
        "model": {
            "provider": "bedrock",
            "name": "amazon.titan-text-express-v1",
            "config": {
                "aws_config": {"aws_region": "us-east-1"},
                "guardrail_config": {
                    "guardrail_identifier": "gr-abc123",
                    "guardrail_version": "DRAFT",
                },
            },
        },
    }
    with pytest.raises(MlflowException, match="'guardrail_config' is only supported"):
        EndpointConfig(**config)


def test_bedrock_guardrail_allowed_on_chat_endpoint():
    provider = _make_converse_provider_with_guardrail()
    assert provider.bedrock_config.guardrail_config.guardrail_identifier == "gr-abc123"


def test_bedrock_non_chat_endpoint_without_guardrail_is_accepted():
    config = {
        "name": "completions",
        "endpoint_type": "llm/v1/completions",
        "model": {
            "provider": "bedrock",
            "name": "amazon.titan-text-express-v1",
            "config": {"aws_config": {"aws_region": "us-east-1"}},
        },
    }
    assert EndpointConfig(**config).model.config.guardrail_config is None


@pytest.mark.asyncio
async def test_bedrock_token_auth_converse_passes_guardrail_config():
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
            "config": {
                "aws_config": {
                    "aws_bearer_token": "bedrock-api-key",
                    "aws_region": "us-east-1",
                },
                "guardrail_config": {
                    "guardrail_identifier": "gr-abc123",
                    "guardrail_version": "DRAFT",
                    "trace": "enabled",
                },
            },
        },
    }
    provider = AmazonBedrockProvider(EndpointConfig(**config))

    with mock.patch(
        "mlflow.gateway.providers.bedrock.send_request",
        return_value=_converse_response(),
    ) as mock_send_request:
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    mock_send_request.assert_called_once()
    assert mock_send_request.call_args.kwargs["payload"]["guardrailConfig"] == {
        "guardrailIdentifier": "gr-abc123",
        "guardrailVersion": "DRAFT",
        "trace": "enabled",
    }


@pytest.mark.asyncio
async def test_bedrock_embeddings():

    config = {
        "name": "embeddings",
        "endpoint_type": "llm/v1/embeddings",
        "model": {
            "provider": "bedrock",
            "name": "amazon.titan-embed-text-v1",
            "config": {"aws_config": {"aws_region": "us-east-1"}},
        },
    }
    provider = AmazonBedrockProvider(EndpointConfig(**config))
    mock_client = mock.Mock()
    mock_client.invoke_model.return_value = _embeddings_invoke_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = embeddings.RequestPayload(input="Test text")
        response = await provider.embeddings(payload)

    result = jsonable_encoder(response)
    assert result["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert result["usage"]["prompt_tokens"] == 5
    mock_client.invoke_model.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["cohere.embed-english-v3", "cohere.embed-v4:0", "us.cohere.embed-v4:0"]
)
async def test_bedrock_embeddings_cohere(model):
    config = {
        "name": "embeddings",
        "endpoint_type": "llm/v1/embeddings",
        "model": {
            "provider": "bedrock",
            "name": model,
            "config": {"aws_config": {"aws_region": "us-east-1"}},
        },
    }
    provider = AmazonBedrockProvider(EndpointConfig(**config))
    mock_client = mock.Mock()
    # With embedding_types=["float"], Embed v3 and v4 both respond with "embeddings_by_type".
    mock_client.invoke_model.side_effect = lambda **_: {
        "body": io.BytesIO(b'{"embeddings": {"float": [[0.1, 0.2], [0.3, 0.4]]}}')
    }

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = embeddings.RequestPayload(input=["hello", "world"])
        response = await provider.embeddings(payload)

    mock_client.invoke_model.assert_called_once()
    assert json.loads(mock_client.invoke_model.call_args.kwargs["body"]) == {
        "texts": ["hello", "world"],
        "input_type": "search_document",
        "embedding_types": ["float"],
    }
    result = jsonable_encoder(response)
    assert [d["embedding"] for d in result["data"]] == [[0.1, 0.2], [0.3, 0.4]]
    assert result["model"] == model


@pytest.mark.asyncio
async def test_bedrock_converse_with_system_message():

    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ],
        )
        await provider.chat(payload)

    call_kwargs = mock_client.converse.call_args.kwargs
    assert call_kwargs["system"] == [{"text": "You are helpful"}]
    assert len(call_kwargs["messages"]) == 1  # only user message


@pytest.mark.asyncio
async def test_bedrock_converse_chat_with_tool_call():

    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response_with_tool_use()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=[{"role": "user", "content": "add 17 and 25"}])
        response = await provider.chat(payload)

    result = jsonable_encoder(response)
    tool_calls = result["choices"][0]["message"]["tool_calls"]
    assert tool_calls[0]["function"]["name"] == "add"


_TOOL_PARAMS = {"type": "object", "properties": {"city": {"type": "string"}}}


@pytest.mark.parametrize(
    ("function", "expected_tool_spec"),
    [
        (
            {"name": "get_weather", "parameters": _TOOL_PARAMS},
            {"name": "get_weather", "inputSchema": {"json": _TOOL_PARAMS}},
        ),
        (
            {"name": "get_time", "description": "Get the time"},
            {
                "name": "get_time",
                "description": "Get the time",
                "inputSchema": {"json": {"type": "object", "properties": {}}},
            },
        ),
        (
            {"name": "get_time"},
            {"name": "get_time", "inputSchema": {"json": {"type": "object", "properties": {}}}},
        ),
        (
            {"name": "get_weather", "description": "Get weather", "parameters": _TOOL_PARAMS},
            {
                "name": "get_weather",
                "description": "Get weather",
                "inputSchema": {"json": _TOOL_PARAMS},
            },
        ),
    ],
    ids=["no-description", "no-parameters", "name-only", "all-fields"],
)
@pytest.mark.asyncio
async def test_bedrock_converse_tool_optional_fields(function, expected_tool_spec):
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": function}],
        )
        await provider.chat(payload)

    mock_client.converse.assert_called_once()
    call_kwargs = mock_client.converse.call_args.kwargs
    assert call_kwargs["toolConfig"] == {"tools": [{"toolSpec": expected_tool_spec}]}


@pytest.mark.asyncio
async def test_bedrock_converse_serializes_assistant_tool_call_history():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "user", "content": "Compute 17+25"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tool_abc123",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 17, "b": 25}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "tool_abc123", "content": "42"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add two integers.",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
        )
        await provider.chat(payload)

    call_kwargs = mock_client.converse.call_args.kwargs
    assistant_blocks = call_kwargs["messages"][1]["content"]
    tool_uses = [b["toolUse"] for b in assistant_blocks if "toolUse" in b]
    assert tool_uses == [{"toolUseId": "tool_abc123", "name": "add", "input": {"a": 17, "b": 25}}]
    tool_results = [
        b["toolResult"] for b in call_kwargs["messages"][2]["content"] if "toolResult" in b
    ]
    assert tool_results == [{"toolUseId": "tool_abc123", "content": [{"text": "42"}]}]
    mock_client.converse.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_converse_groups_consecutive_tool_results_into_one_user_message():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "user", "content": "Compute both sums"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tool_abc123",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 17, "b": 25}'},
                        },
                        {
                            "id": "tool_def456",
                            "type": "function",
                            "function": {"name": "add", "arguments": '{"a": 10, "b": 5}'},
                        },
                    ],
                },
                {"role": "tool", "tool_call_id": "tool_abc123", "content": "42"},
                {"role": "tool", "tool_call_id": "tool_def456", "content": "15"},
            ],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "add",
                        "description": "Add two integers.",
                        "parameters": {
                            "type": "object",
                            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                            "required": ["a", "b"],
                        },
                    },
                }
            ],
        )
        await provider.chat(payload)

    call_kwargs = mock_client.converse.call_args.kwargs
    assert len(call_kwargs["messages"]) == 3
    tool_results = [
        b["toolResult"] for b in call_kwargs["messages"][2]["content"] if "toolResult" in b
    ]
    assert tool_results == [
        {"toolUseId": "tool_abc123", "content": [{"text": "42"}]},
        {"toolUseId": "tool_def456", "content": [{"text": "15"}]},
    ]
    mock_client.converse.assert_called_once()


@pytest.mark.parametrize("arguments", ["not-json", "", "   "])
@pytest.mark.asyncio
async def test_bedrock_converse_rejects_invalid_assistant_tool_call_arguments(arguments):
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "user", "content": "Compute 17+25"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tool_bad_args",
                            "type": "function",
                            "function": {"name": "add", "arguments": arguments},
                        }
                    ],
                },
            ]
        )
        with pytest.raises(
            AIGatewayException, match="Invalid assistant tool call arguments: not valid JSON"
        ) as exc_info:
            await provider.chat(payload)

    assert exc_info.value.status_code == 422
    assert "tool_call_id=tool_bad_args" in exc_info.value.detail
    assert "tool_name=add" in exc_info.value.detail
    mock_client.converse.assert_not_called()


@pytest.mark.asyncio
async def test_bedrock_converse_rejects_assistant_tool_call_with_missing_name():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(
            messages=[
                {"role": "user", "content": "Compute 17+25"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "tool_missing_name",
                            "type": "function",
                            "function": {"name": None, "arguments": '{"a": 17, "b": 25}'},
                        }
                    ],
                },
            ]
        )
        with pytest.raises(
            AIGatewayException, match="Invalid assistant tool call: missing function name"
        ) as exc_info:
            await provider.chat(payload)

    assert exc_info.value.status_code == 422
    assert "tool_call_id=tool_missing_name" in exc_info.value.detail
    mock_client.converse.assert_not_called()


# ---- Anthropic Messages passthrough tests ----

_CLAUDE_MODEL_ID = "eu.anthropic.claude-sonnet-4-5-20250929-v1:0"


def _make_api_key_provider(
    model_name: str = _CLAUDE_MODEL_ID, api_base: str | None = None
) -> AmazonBedrockProvider:
    provider_config = {
        "aws_config": {"aws_bearer_token": "bedrock-api-key", "aws_region": "eu-west-1"}
    }
    if api_base is not None:
        provider_config["api_base"] = api_base
    config = {
        "name": "claude",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": model_name,
            "config": provider_config,
        },
    }
    return AmazonBedrockProvider(EndpointConfig(**config))


def _anthropic_messages_response():
    return {
        "id": "msg_bdrk_01",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [
            {"type": "thinking", "thinking": "The user said hello.", "signature": "sig"},
            {"type": "text", "text": "Hello!"},
        ],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 20},
    }


def _anthropic_stream_events():
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_bdrk_01",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "claude-sonnet-4-5-20250929",
                "usage": {"input_tokens": 12, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "thinking", "thinking": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "The user said hello."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 30},
        },
        {"type": "message_stop"},
    ]


def _event_stream_message(headers: dict[str, str], payload: bytes) -> bytes:
    # AWS event stream framing: a prelude (total length, headers length, prelude CRC),
    # string-valued headers, the payload, then a CRC over the whole message.
    encoded_headers = b"".join(
        bytes([len(name)])
        + name.encode()
        + b"\x07"
        + struct.pack(">H", len(value))
        + value.encode()
        for name, value in headers.items()
    )
    prelude = struct.pack(">II", 16 + len(encoded_headers) + len(payload), len(encoded_headers))
    message = prelude + struct.pack(">I", zlib.crc32(prelude)) + encoded_headers + payload
    return message + struct.pack(">I", zlib.crc32(message))


def _bedrock_chunk(event: dict[str, Any]) -> bytes:
    return _event_stream_message(
        {":event-type": "chunk", ":content-type": "application/json", ":message-type": "event"},
        json.dumps({"bytes": base64.b64encode(json.dumps(event).encode()).decode()}).encode(),
    )


_VPCE_API_BASE = "https://bedrock-runtime.example-vpce.amazonaws.com"


@pytest.mark.asyncio
async def test_bedrock_token_auth_chat_posts_to_api_base():
    provider = _make_api_key_provider(api_base=_VPCE_API_BASE)
    mock_client = mock_http_client(MockAsyncResponse(_converse_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    url = mock_client.post.call_args.args[0]
    assert url == f"{_VPCE_API_BASE}/model/{_CLAUDE_MODEL_ID}/converse"


@pytest.mark.asyncio
async def test_bedrock_token_auth_chat_defaults_to_regional_endpoint():
    provider = _make_api_key_provider()
    mock_client = mock_http_client(MockAsyncResponse(_converse_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))

    url = mock_client.post.call_args.args[0]
    assert (
        url == f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{_CLAUDE_MODEL_ID}/converse"
    )


@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_posts_to_api_base():
    provider = _make_api_key_provider(api_base=_VPCE_API_BASE)
    mock_client = mock_http_client(MockAsyncResponse(_anthropic_messages_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES,
            {
                "model": "claude",
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 2048,
            },
        )

    url = mock_client.post.call_args.args[0]
    assert url == f"{_VPCE_API_BASE}/model/{_CLAUDE_MODEL_ID}/invoke"


@pytest.fixture
def protected_request():
    # Simulates a tracking-server request, where the middleware turns the upstream guard on.
    token = upstream_ssrf_protection.set(True)
    try:
        yield
    finally:
        upstream_ssrf_protection.reset(token)


def _addrinfo(*ips: str):
    return [(None, None, None, None, (ip, 0)) for ip in ips]


def _make_sigv4_provider(endpoint_type: str, model_name: str) -> AmazonBedrockProvider:
    config = {
        "name": "bedrock",
        "endpoint_type": endpoint_type,
        "model": {
            "provider": "bedrock",
            "name": model_name,
            "config": {"aws_config": {"aws_region": "us-east-1"}, "api_base": _VPCE_API_BASE},
        },
    }
    return AmazonBedrockProvider(EndpointConfig(**config))


async def _call_chat(provider):
    await provider.chat(chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}]))


async def _call_chat_stream(provider):
    payload = chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
    async for _ in provider.chat_stream(payload):
        pass


async def _call_embeddings(provider):
    await provider.embeddings(embeddings.RequestPayload(input="Hello"))


async def _call_completions(provider):
    await provider.completions(
        completions.RequestPayload(prompt="How does a car work?", max_tokens=200)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint_type", "model_name", "call"),
    [
        ("llm/v1/chat", _CLAUDE_MODEL_ID, _call_chat),
        ("llm/v1/chat", _CLAUDE_MODEL_ID, _call_chat_stream),
        ("llm/v1/embeddings", "amazon.titan-embed-text-v1", _call_embeddings),
        ("llm/v1/completions", "anthropic.claude-v2", _call_completions),
    ],
)
async def test_bedrock_boto3_paths_block_private_api_base_when_upstream_protection_is_on(
    protected_request, endpoint_type, model_name, call
):
    # boto3 uses its own HTTP client, so the aiohttp connect-time guard never sees these
    # requests; the provider must check the host itself before handing it to boto3.
    provider = _make_sigv4_provider(endpoint_type, model_name)
    with (
        mock.patch.object(provider, "get_bedrock_client") as mock_get_client,
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo", mock.AsyncMock(return_value=_addrinfo("10.0.0.1"))
        ),
    ):
        with pytest.raises(HTTPException, match="not a public IP address") as exc:
            await call(provider)

    assert exc.value.status_code == 502
    mock_get_client.assert_not_called()


@pytest.mark.asyncio
async def test_bedrock_boto3_chat_reaches_public_api_base_when_upstream_protection_is_on(
    protected_request,
):
    provider = _make_sigv4_provider("llm/v1/chat", _CLAUDE_MODEL_ID)
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()
    with (
        mock.patch.object(provider, "get_bedrock_client", return_value=mock_client),
        mock.patch(
            "mlflow.gateway.ssrf._getaddrinfo", mock.AsyncMock(return_value=_addrinfo("8.8.8.8"))
        ),
    ):
        await _call_chat(provider)

    mock_client.converse.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_boto3_chat_reaches_private_api_base_when_private_ips_allowed(
    protected_request, monkeypatch
):
    # A PrivateLink endpoint resolves to a VPC address, which operators opt into explicitly.
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    provider = _make_sigv4_provider("llm/v1/chat", _CLAUDE_MODEL_ID)
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()
    mock_getaddrinfo = mock.AsyncMock(return_value=_addrinfo("10.0.0.1"))
    with (
        mock.patch.object(provider, "get_bedrock_client", return_value=mock_client),
        mock.patch("mlflow.gateway.ssrf._getaddrinfo", mock_getaddrinfo),
    ):
        await _call_chat(provider)

    mock_client.converse.assert_called_once()
    mock_getaddrinfo.assert_not_called()


@pytest.mark.parametrize(
    ("model_name", "model_path"),
    [
        (_CLAUDE_MODEL_ID, _CLAUDE_MODEL_ID),
        (
            f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile/{_CLAUDE_MODEL_ID}",
            f"arn:aws:bedrock:eu-west-1:123456789012:inference-profile%2F{_CLAUDE_MODEL_ID}",
        ),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_posts_to_invoke(model_name, model_path):
    provider = _make_api_key_provider(model_name)
    payload = {
        "model": "claude",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2048,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }
    captured_session_headers = {}
    mock_client = mock_http_client(MockAsyncResponse(_anthropic_messages_response()))

    def mock_client_session(headers=None, **kwargs):
        captured_session_headers.update(headers or {})
        return mock_client

    with mock.patch("aiohttp.ClientSession", mock_client_session):
        response = await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES,
            payload,
            headers={
                "authorization": "Bearer client-token",
                "x-api-key": "client-key",
                "user-agent": "claude-cli/2.0.37 (external, cli)",
                "x-request-id": "req-1",
                "host": "gateway.example.com",
            },
        )

    assert response == _anthropic_messages_response()
    mock_client.post.assert_called_once_with(
        f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{model_path}/invoke",
        json={
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 2048,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
            "anthropic_version": "bedrock-2023-05-31",
        },
        timeout=ClientTimeout(total=MLFLOW_GATEWAY_ROUTE_TIMEOUT_SECONDS.get()),
        allow_redirects=False,
    )
    # FallbackProvider passes the same payload to the next provider if this one fails.
    assert payload["model"] == "claude"
    # A credential agent's own key is dropped too; Bedrock only accepts the endpoint's key.
    assert captured_session_headers["Authorization"] == "Bearer bedrock-api-key"
    assert "authorization" not in captured_session_headers
    assert "x-api-key" not in captured_session_headers
    assert "host" not in captured_session_headers
    assert captured_session_headers["x-request-id"] == "req-1"


@pytest.mark.parametrize(
    ("model_name", "model_path"),
    [
        (_CLAUDE_MODEL_ID, _CLAUDE_MODEL_ID),
        (
            "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/abc123",
            "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile%2Fabc123",
        ),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_converse_chat_with_api_key_posts_to_converse(model_name, model_path):
    provider = _make_api_key_provider(model_name)
    mock_client = mock_http_client(MockAsyncResponse(_converse_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        response = await provider.chat(
            chat.RequestPayload(messages=[{"role": "user", "content": "Hello"}])
        )

    assert response.choices[0].message.content == "Hello from Bedrock!"
    assert mock_client.post.call_args.args[0] == (
        f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{model_path}/converse"
    )


@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_stream_converts_event_stream_to_sse():
    provider = _make_api_key_provider()
    events = _anthropic_stream_events()
    data = b"".join(map(_bedrock_chunk, events))
    # Frames arrive split at arbitrary byte offsets, not one frame per read.
    chunks = [data[i : i + 37] for i in range(0, len(data), 37)]
    mock_client = mock_http_client(MockAsyncStreamingResponse(chunks))
    payload = {
        "model": "claude",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 64,
        "stream": True,
    }

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        mock.patch.object(provider, "_set_span_token_usage") as mock_set_span_token_usage,
    ):
        stream = await provider.passthrough(PassthroughAction.ANTHROPIC_MESSAGES, payload)
        output = b"".join([chunk async for chunk in stream])

    assert output == b"".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode() for event in events
    )
    mock_client.post.assert_called_once()
    assert mock_client.post.call_args[0][0] == (
        f"https://bedrock-runtime.eu-west-1.amazonaws.com/model/{_CLAUDE_MODEL_ID}"
        "/invoke-with-response-stream"
    )
    assert mock_client.post.call_args[1]["json"] == {
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 64,
        "anthropic_version": "bedrock-2023-05-31",
    }
    # FallbackProvider passes the same payload to the next provider if this one fails.
    assert payload == {
        "model": "claude",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 64,
        "stream": True,
    }
    mock_set_span_token_usage.assert_called_once_with({
        "input_tokens": 12,
        "output_tokens": 30,
        "total_tokens": 42,
    })


@pytest.mark.parametrize(
    ("exception_type", "status_code"),
    [
        ("throttlingException", 429),
        ("serviceUnavailableException", 503),
        ("modelTimeoutException", 408),
        ("internalServerException", 502),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_stream_raises_bedrock_exception(
    exception_type, status_code
):
    provider = _make_api_key_provider()
    data = _bedrock_chunk(_anthropic_stream_events()[0]) + _event_stream_message(
        {
            ":exception-type": exception_type,
            ":content-type": "application/json",
            ":message-type": "exception",
        },
        b'{"message": "The request could not be completed."}',
    )
    mock_client = mock_http_client(MockAsyncStreamingResponse([data]))
    payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64, "stream": True}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        stream = await provider.passthrough(PassthroughAction.ANTHROPIC_MESSAGES, payload)
        with pytest.raises(HTTPException, match=f"{exception_type} while streaming") as exc_info:
            [chunk async for chunk in stream]

    assert exc_info.value.status_code == status_code
    mock_client.post.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_stream_raises_bedrock_error_frame():
    # An error frame (":message-type: error") carries ":error-code"/":error-message" headers
    # with an empty payload, rather than an ":exception-type" and a JSON body, so the status
    # and detail come from those header fallbacks.
    provider = _make_api_key_provider()
    data = _bedrock_chunk(_anthropic_stream_events()[0]) + _event_stream_message(
        {
            ":error-code": "throttlingException",
            ":error-message": "Rate exceeded.",
            ":message-type": "error",
        },
        b"",
    )
    mock_client = mock_http_client(MockAsyncStreamingResponse([data]))
    payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64, "stream": True}

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        stream = await provider.passthrough(PassthroughAction.ANTHROPIC_MESSAGES, payload)
        with pytest.raises(
            HTTPException, match="throttlingException while streaming: Rate exceeded."
        ) as exc_info:
            [chunk async for chunk in stream]

    assert exc_info.value.status_code == 429
    mock_client.post.assert_called_once()


@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_stream_requires_botocore():
    provider = _make_api_key_provider()
    mock_client = mock_http_client(MockAsyncStreamingResponse([]))
    payload = {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64, "stream": True}

    with (
        mock.patch("aiohttp.ClientSession", return_value=mock_client),
        mock.patch.dict("sys.modules", {"botocore.eventstream": None}),
    ):
        stream = await provider.passthrough(PassthroughAction.ANTHROPIC_MESSAGES, payload)
        with pytest.raises(ImportError, match="requires boto3"):
            [chunk async for chunk in stream]

    # The import fails before the request is sent, so nothing reaches Bedrock.
    mock_client.post.assert_not_called()


def test_bedrock_anthropic_passthrough_token_usage():
    provider = _make_api_key_provider()
    usage = provider._extract_passthrough_token_usage(
        PassthroughAction.ANTHROPIC_MESSAGES, _anthropic_messages_response()
    )
    assert usage == {"input_tokens": 10, "output_tokens": 20, "total_tokens": 30}


def test_bedrock_anthropic_passthrough_token_usage_with_1h_cache_creation():
    provider = _make_api_key_provider()
    result = {
        "usage": {
            "input_tokens": 11,
            "output_tokens": 4,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 5411,
            "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 5411},
        },
    }
    usage = provider._extract_passthrough_token_usage(PassthroughAction.ANTHROPIC_MESSAGES, result)
    assert usage == {
        "input_tokens": 5422,
        "output_tokens": 4,
        "total_tokens": 5426,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 5411,
        "cache_creation_input_tokens_above_1hr": 5411,
    }


@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_rejects_non_anthropic_model():
    provider = _make_api_key_provider("amazon.nova-pro-v1:0")
    with pytest.raises(AIGatewayException, match="only supports Anthropic models") as exc_info:
        await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES, {"messages": [], "max_tokens": 64}
        )
    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("aws_config", [c for c, _ in bedrock_aws_configs])
@pytest.mark.asyncio
async def test_bedrock_anthropic_passthrough_requires_api_key_auth(aws_config):
    config = {
        "name": "claude",
        "endpoint_type": "llm/v1/chat",
        "model": {"provider": "bedrock", "name": _CLAUDE_MODEL_ID, "config": {}},
    }
    provider = AmazonBedrockProvider(
        EndpointConfig(**_merge_model_and_aws_config(config, aws_config))
    )
    with pytest.raises(AIGatewayException, match="API key") as exc_info:
        await provider.passthrough(
            PassthroughAction.ANTHROPIC_MESSAGES, {"messages": [], "max_tokens": 64}
        )
    assert exc_info.value.status_code == 501


@pytest.mark.asyncio
async def test_bedrock_passthrough_rejects_unsupported_action():
    provider = _make_api_key_provider()
    with pytest.raises(AIGatewayException, match="Unsupported passthrough endpoint"):
        await provider.passthrough(PassthroughAction.OPENAI_CHAT, {"messages": []})


# ---- Prompt caching (cachePoint) tests ----


def _make_converse_provider_for(model_name: str) -> AmazonBedrockProvider:
    config = {
        "name": "chat",
        "endpoint_type": "llm/v1/chat",
        "model": {
            "provider": "bedrock",
            "name": model_name,
            "config": {"aws_config": {"aws_region": "us-east-1"}},
        },
    }
    return AmazonBedrockProvider(EndpointConfig(**config))


async def _converse_kwargs(payload: dict[str, Any], model_name: str | None = None):
    provider = _make_converse_provider_for(model_name) if model_name else _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse.return_value = _converse_response()
    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        await provider.chat(chat.RequestPayload(**payload))
    return mock_client.converse.call_args.kwargs


def _cache_control_messages():
    return [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Rules", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "More rules"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Doc part 1"},
                {
                    "type": "text",
                    "text": "Doc part 2",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                },
                {"type": "text", "text": "Question"},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Answer", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "user", "content": "Follow up"},
    ]


_EXPECTED_CACHED_SYSTEM = [
    {"text": "Rules"},
    {"cachePoint": {"type": "default"}},
    {"text": "More rules"},
]

_EXPECTED_CACHED_MESSAGES = [
    {
        "role": "user",
        "content": [
            {"text": "Doc part 1\nDoc part 2"},
            {"cachePoint": {"type": "default", "ttl": "1h"}},
            {"text": "Question"},
        ],
    },
    {
        "role": "assistant",
        "content": [{"text": "Answer"}, {"cachePoint": {"type": "default"}}],
    },
    {"role": "user", "content": [{"text": "Follow up"}]},
]


@pytest.mark.asyncio
async def test_bedrock_converse_adds_cache_points_after_marked_parts():
    kwargs = await _converse_kwargs({"messages": _cache_control_messages()})

    assert kwargs["system"] == _EXPECTED_CACHED_SYSTEM
    assert kwargs["messages"] == _EXPECTED_CACHED_MESSAGES


@pytest.mark.asyncio
async def test_bedrock_converse_stream_adds_cache_points_after_marked_parts():
    provider = _make_converse_provider()
    mock_client = mock.Mock()
    mock_client.converse_stream.return_value = _converse_stream_response()

    with mock.patch.object(provider, "get_bedrock_client", return_value=mock_client):
        payload = chat.RequestPayload(messages=_cache_control_messages(), stream=True)
        [chunk async for chunk in provider.chat_stream(payload)]

    kwargs = mock_client.converse_stream.call_args.kwargs
    assert kwargs["system"] == _EXPECTED_CACHED_SYSTEM
    assert kwargs["messages"] == _EXPECTED_CACHED_MESSAGES


@pytest.mark.asyncio
async def test_bedrock_converse_with_api_key_adds_cache_points():
    provider = _make_api_key_provider()
    mock_client = mock_http_client(MockAsyncResponse(_converse_response()))

    with mock.patch("aiohttp.ClientSession", return_value=mock_client):
        await provider.chat(chat.RequestPayload(messages=_cache_control_messages()))

    body = mock_client.post.call_args.kwargs["json"]
    assert body["system"] == _EXPECTED_CACHED_SYSTEM
    assert body["messages"] == _EXPECTED_CACHED_MESSAGES


@pytest.mark.parametrize(
    ("cache_control", "expected_cache_point"),
    [
        ({"type": "ephemeral"}, {"type": "default"}),
        # 5 minutes is the default, and models that only support it can reject `ttl`.
        ({"type": "ephemeral", "ttl": "5m"}, {"type": "default"}),
        ({"type": "ephemeral", "ttl": "1h"}, {"type": "default", "ttl": "1h"}),
        # Other values are sent as is, so Bedrock reports the ones it does not support.
        ({"type": "ephemeral", "ttl": "24h"}, {"type": "default", "ttl": "24h"}),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_converse_cache_point_ttl(cache_control, expected_cache_point):
    payload = {
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": "Rules", "cache_control": cache_control}],
            },
            {"role": "user", "content": "Hello"},
        ]
    }

    kwargs = await _converse_kwargs(payload)

    assert kwargs["system"] == [{"text": "Rules"}, {"cachePoint": expected_cache_point}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        # Marker on a part that is not the last text part: the cachePoint would land after it.
        [
            {"type": "text", "text": "static", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "dynamic"},
        ],
        # Two markers in one tool result: only one cachePoint can follow the result.
        [
            {"type": "text", "text": "a", "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": "b", "cache_control": {"type": "ephemeral", "ttl": "1h"}},
        ],
    ],
)
async def test_bedrock_converse_rejects_tool_result_markers_it_cannot_place(content):
    payload = {
        "messages": [
            {"role": "user", "content": "add 17 and 25"},
            {
                "role": "assistant",
                "content": "Calling add",
                "tool_calls": [
                    {
                        "id": "tool_abc123",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 17, "b": 25}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "tool_abc123", "content": content},
        ]
    }

    with pytest.raises(AIGatewayException, match="single cache_control marker") as e:
        await _converse_kwargs(payload)
    assert e.value.status_code == 422


@pytest.mark.asyncio
async def test_bedrock_converse_adds_cache_point_after_marked_tool_result():
    payload = {
        "messages": [
            {"role": "user", "content": "add 17 and 25"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Calling add", "cache_control": {"type": "ephemeral"}}
                ],
                "tool_calls": [
                    {
                        "id": "tool_abc123",
                        "type": "function",
                        "function": {"name": "add", "arguments": '{"a": 17, "b": 25}'},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "tool_abc123",
                "content": [{"type": "text", "text": "42", "cache_control": {"type": "ephemeral"}}],
            },
        ]
    }

    kwargs = await _converse_kwargs(payload)

    assert kwargs["messages"][1:] == [
        {
            "role": "assistant",
            "content": [
                {"text": "Calling add"},
                {"cachePoint": {"type": "default"}},
                {
                    "toolUse": {
                        "toolUseId": "tool_abc123",
                        "name": "add",
                        "input": {"a": 17, "b": 25},
                    }
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"toolResult": {"toolUseId": "tool_abc123", "content": [{"text": "42"}]}},
                {"cachePoint": {"type": "default"}},
            ],
        },
    ]


def _messages_without_cache_control():
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": "Rules"}, {"type": "text", "text": "More"}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        },
        {"role": "assistant", "content": "Sure"},
        {"role": "user", "content": "Thanks"},
    ]


# The Converse request sent for `_messages_without_cache_control()`, as built before prompt
# caching support: each message is a single text block.
_EXPECTED_KWARGS_WITHOUT_CACHE_CONTROL = {
    "modelId": "us.anthropic.claude-3-5-sonnet-20241022-v2:0",
    "system": [{"text": "Rules\nMore"}],
    "messages": [
        {"role": "user", "content": [{"text": "Describe"}]},
        {"role": "assistant", "content": [{"text": "Sure"}]},
        {"role": "user", "content": [{"text": "Thanks"}]},
    ],
    "inferenceConfig": {"maxTokens": 100},
}


@pytest.mark.asyncio
async def test_bedrock_converse_without_cache_control_is_unchanged():
    kwargs = await _converse_kwargs({
        "messages": _messages_without_cache_control(),
        "max_tokens": 100,
    })

    assert kwargs == _EXPECTED_KWARGS_WITHOUT_CACHE_CONTROL


@pytest.mark.asyncio
async def test_bedrock_converse_ignores_cache_control_on_dropped_image_parts():
    messages = _messages_without_cache_control()
    messages[1]["content"][1]["cache_control"] = {"type": "ephemeral"}

    kwargs = await _converse_kwargs({"messages": messages, "max_tokens": 100})

    assert kwargs == _EXPECTED_KWARGS_WITHOUT_CACHE_CONTROL


@pytest.mark.parametrize(
    ("model_name", "keeps_cache_points"),
    [
        ("anthropic.claude-sonnet-4-6", True),
        ("us.anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("amazon.nova-pro-v1:0", True),
        ("us.amazon.nova-lite-v1:0", True),
        ("meta.llama3-70b-instruct-v1:0", False),
        ("amazon.titan-text-express-v1", False),
        ("arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123", False),
    ],
)
@pytest.mark.asyncio
async def test_bedrock_converse_cache_points_only_for_models_that_support_them(
    model_name, keeps_cache_points
):
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Doc", "cache_control": {"type": "ephemeral"}},
                    {"type": "text", "text": "Question"},
                ],
            }
        ]
    }

    kwargs = await _converse_kwargs(payload, model_name=model_name)

    if keeps_cache_points:
        expected = [{"text": "Doc"}, {"cachePoint": {"type": "default"}}, {"text": "Question"}]
    else:
        expected = [{"text": "Doc\nQuestion"}]
    assert kwargs["messages"] == [{"role": "user", "content": expected}]
