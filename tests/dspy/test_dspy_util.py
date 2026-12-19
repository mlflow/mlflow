import json
from collections import UserDict
from dataclasses import dataclass
from typing import Any

import dspy
import pydantic
import pytest

import mlflow
from mlflow.dspy.util import (
    log_dspy_dataset,
    log_dspy_lm_state,
    log_dspy_module_params,
    sanitize_params,
    save_dspy_module_state,
)
from mlflow.tracking import MlflowClient

from tests.dspy.helper import DSPY_3_5_0_OR_NEWER


def test_save_dspy_module_state(tmp_path):
    program = dspy.ChainOfThought("question -> answer")

    with mlflow.start_run() as run:
        save_dspy_module_state(program)

    client = MlflowClient()
    artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
    assert "model.json" in artifacts
    client.download_artifacts(run_id=run.info.run_id, path="model.json", dst_path=tmp_path)
    loaded_program = dspy.ChainOfThought("b -> a")
    loaded_program.load(tmp_path / "model.json")
    assert loaded_program.dump_state() == program.dump_state()


def test_log_dspy_module_state_params():
    program = dspy.Predict("question -> answer: list[str]")
    program.demos = [
        dspy.Example(question="What are cities in Japan?", answer=["Tokyo", "Osaka"]).with_inputs(
            "question"
        ),
    ]

    with mlflow.start_run() as run:
        log_dspy_module_params(program)

    run = mlflow.last_active_run()

    expected_params = {
        "Predict.signature.fields.0.description": "${question}",
        "Predict.signature.fields.0.prefix": "Question:",
        "Predict.signature.fields.1.description": "${answer}",
        "Predict.signature.fields.1.prefix": "Answer:",
        "Predict.signature.instructions": "Given the fields `question`, produce the fields `answer`.",  # noqa: E501
        "Predict.demos.0.question": "What are cities in Japan?",
    }

    # `log_dspy_module_params` stringifies the fields of demos serialized as `dspy.Example`
    # objects but flattens list values of demos serialized as plain dicts. Which one
    # `dump_state` emits depends on the DSPy version (e.g. 3.0.0 still uses `Example`, later
    # 3.x releases use plain dicts), so derive the expectation from the actual serialization.
    demo_state = (program.dump_state().get("demos") or [None])[0]
    if isinstance(demo_state, dspy.Example):
        expected_params["Predict.demos.0.answer"] = "['Tokyo', 'Osaka']"
    else:
        expected_params.update({
            "Predict.demos.0.answer.0": "Tokyo",
            "Predict.demos.0.answer.1": "Osaka",
        })

    assert run.data.params == expected_params


def test_log_dataset(tmp_path):
    dataset = [
        dspy.Example(question="What is 1 + 1?", answer="2").with_inputs("question"),
        dspy.Example(question="What is 2 + 2?", answer="4").with_inputs("question"),
    ]

    with mlflow.start_run() as run:
        log_dspy_dataset(dataset, "dataset.json")

    client = MlflowClient()
    artifacts = (x.path for x in client.list_artifacts(run.info.run_id))
    assert "dataset.json" in artifacts
    client.download_artifacts(run_id=run.info.run_id, path="dataset.json", dst_path=tmp_path)
    saved_dataset = json.loads((tmp_path / "dataset.json").read_text())
    assert saved_dataset == {
        "columns": ["question", "answer"],
        "data": [
            ["What is 1 + 1?", "2"],
            ["What is 2 + 2?", "4"],
        ],
    }


def test_log_dspy_lm_state():
    lm = dspy.LM(
        model="openai/gpt-4o-mini",
        temperature=0.7,
        max_tokens=1000,
        cache=True,
        top_p=0.9,
        api_key="secret-key",
        api_base="https://api.openai.com",
    )
    with dspy.context(lm=lm):
        with mlflow.start_run():
            log_dspy_lm_state()

        run = mlflow.last_active_run()
        assert "lm_params" in run.data.params

        lm_params = json.loads(run.data.params["lm_params"])

        # Verify expected attributes are present
        assert lm_params == {
            "model": "openai/gpt-4o-mini",
            "cache": True,
            # DSPy 3.5 changed the default `model_type` from "chat" to "auto".
            "model_type": "auto" if DSPY_3_5_0_OR_NEWER else "chat",
            "temperature": 0.7,
            "max_tokens": 1000,
            "top_p": 0.9,
        }

        # Verify sensitive attributes are filtered out
        assert "api_key" not in lm_params
        assert "api_base" not in lm_params


def test_sanitize_params():
    params = {
        "api_key": "secret-key",
        "api_base": "https://api.openai.com",
        "azure_ad_token": "secret-token",
        "client_secret": "secret-client-secret",
        "azure_password": "secret-azure-password",
        "extra_headers": {"Authorization": "Bearer secret-token"},
        "headers": {"Authorization": "Bearer secret-token"},
        "model": "gpt-4o-mini",
    }
    assert sanitize_params(params) == {"model": "gpt-4o-mini"}

    assert sanitize_params({}) == {}


@pytest.mark.parametrize(
    "key",
    [
        "aws_secret_access_key",
        "aws_session_token",
        "aws_bearer_token",
        "aws_web_identity_token",
        "vertex_credentials",
        "token",
        "access_token",
        "accessToken",
        "default_headers",
        "apikey",
        "api-key",
        "private_key",
        "base_url",
        "aws_bedrock_runtime_endpoint",
        "aws_sts_endpoint",
        "gigachat_auth_url",
        "oauth_token_url",
        "sagemaker_base_url",
    ],
)
def test_sanitize_params_removes_provider_credentials(key):
    params = {key: "secret-value", "model": "gpt-4o-mini"}
    assert sanitize_params(params) == {"model": "gpt-4o-mini"}


def test_sanitize_params_keeps_generation_options():
    params = {
        "model": "bedrock/anthropic.claude",
        "temperature": 0.7,
        "max_tokens": 1000,
        "max_completion_tokens": 500,
        "tokenizer": "cl100k_base",
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_region_name": "us-east-1",
        "stop": ["\n"],
    }
    assert sanitize_params(params) == params


def test_sanitize_params_removes_nested_credentials():
    @dataclass
    class Config:
        temperature: float
        extensions: dict[str, Any]

    class Request(pydantic.BaseModel):
        messages: list[dict[str, str]]

    params = {
        "options": {"api_key": "secret-key", "temperature": 0.1},
        "metadata": [{"Authorization": "Bearer secret-token", "user": "alice"}],
        "config": Config(
            temperature=0.2, extensions={"aws_session_token": "secret-token", "num_retries": 3}
        ),
        "request": Request(messages=[{"role": "user", "content": "hi", "password": "secret"}]),
    }
    assert sanitize_params(params) == {
        "options": {"temperature": 0.1},
        "metadata": [{"user": "alice"}],
        "config": {"temperature": 0.2, "extensions": {"num_retries": 3}},
        "request": {"messages": [{"role": "user", "content": "hi"}]},
    }


def test_sanitize_params_removes_credentials_from_mappings_and_bound_methods():
    @dataclass
    class Tool:
        api_key: str

        def run(self):
            pass

    params = {
        "options": UserDict({"api_key": "secret-key", "temperature": 0.1}),
        "tool": Tool(api_key="secret-key").run,
    }
    sanitized = sanitize_params(params)
    assert "secret" not in json.dumps(sanitized)
    assert sanitized["options"] == {"temperature": 0.1}


def test_sanitize_params_keeps_repeated_instances():
    @dataclass
    class Config:
        temperature: float

    class Message(pydantic.BaseModel):
        content: str

    config = Config(temperature=0.2)
    message = Message(content="hi")
    params = {"a": config, "b": config, "messages": [message, message]}
    assert sanitize_params(params) == {
        "a": {"temperature": 0.2},
        "b": {"temperature": 0.2},
        "messages": [{"content": "hi"}, {"content": "hi"}],
    }


def test_log_dspy_lm_state_removes_provider_credentials():
    lm = dspy.LM(
        model="bedrock/anthropic.claude",
        aws_secret_access_key="secret-key",
        aws_session_token="secret-token",
        vertex_credentials='{"private_key": "secret"}',
        default_headers={"Authorization": "Bearer secret"},
    )
    with dspy.context(lm=lm):
        with mlflow.start_run() as run:
            log_dspy_lm_state()

    lm_params = mlflow.get_run(run.info.run_id).data.params["lm_params"]
    assert "secret" not in lm_params
    assert json.loads(lm_params)["model"] == "bedrock/anthropic.claude"
