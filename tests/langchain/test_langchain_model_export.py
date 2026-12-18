import inspect
import json
import os
from unittest import mock

import cloudpickle
import pytest
import yaml
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

import mlflow
import mlflow.models.model
import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
from mlflow.environment_variables import MLFLOW_ALLOW_MODEL_CODE_EXECUTION
from mlflow.exceptions import MlflowException
from mlflow.langchain.langchain_tracer import MlflowLangchainTracer
from mlflow.langchain.utils.chat import try_transform_response_to_chat_format
from mlflow.models import Model
from mlflow.models.dependencies_schemas import DependenciesSchemasType
from mlflow.models.resources import (
    DatabricksFunction,
    DatabricksServingEndpoint,
    DatabricksSQLWarehouse,
    DatabricksVectorSearchIndex,
)
from mlflow.models.utils import load_serving_example
from mlflow.pyfunc.context import Context
from mlflow.tracing.constant import TraceMetadataKey
from mlflow.tracing.export.inference_table import pop_trace
from mlflow.tracking.artifact_utils import _download_artifact_from_uri

from tests.helper_functions import _compare_logged_code_paths, pyfunc_serve_and_score_model
from tests.tracing.helper import get_traces

# The mock OAI completion endpoint returns payload as it is
TEST_CONTENT = [{"role": "user", "content": "What is MLflow?"}]

SIMPLE_MODEL_CODE_PATH = "tests/langchain/sample_code/simple_runnable.py"


@pytest.fixture
def model_path(tmp_path):
    return tmp_path / "model"


def create_openai_runnable():
    prompt = PromptTemplate(
        input_variables=["product"],
        template="What is {product}?",
    )
    return prompt | ChatOpenAI(temperature=0.9) | StrOutputParser()


def test_langchain_agent_model_predict():
    input_example = {"input": "What is 2 * 3?"}

    with mlflow.start_run():
        logged_model = mlflow.langchain.log_model(
            "tests/langchain/sample_code/openai_agent.py",
            name="langchain_model",
            input_example=input_example,
        )

    loaded_model = mlflow.pyfunc.load_model(logged_model.model_uri)

    # Basic prediction
    response = loaded_model.predict([input_example])
    expected_output = "The result of 2 * 3 is 6."

    assert response[0]["messages"][-1]["content"] == expected_output

    # Stream prediction
    response = loaded_model.predict_stream([input_example])
    assert inspect.isgenerator(response)
    assert list(response) == [
        {"model": {"messages": [mock.ANY]}},
        {"tools": {"messages": [mock.ANY]}},
        {"model": {"messages": [mock.ANY]}},
    ]

    # Model serving
    inference_payload = load_serving_example(logged_model.model_uri)
    response = pyfunc_serve_and_score_model(
        logged_model.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    # TODO: The response is not wrapped by the "predictions" key. This is a bug in
    # output handling. Often the user input contains a key "input" because it is
    # used in popular agent prompts in the hub. However, this confuses the scoring
    # server to treat it as a llm/v1/completion request.
    response = json.loads(response.content.decode("utf-8"))
    assert response[0]["messages"][-1]["content"] == expected_output

    # The returned docs are non-deterministic when used with dummy embeddings,
    # so we cannot assert pred == {"predictions": [expected_result]}


def _get_message_content(predictions):
    return predictions[0]["choices"][0]["message"]["content"]


@pytest.mark.parametrize(
    ("chain_path", "model_config"),
    [
        (
            os.path.abspath("tests/langchain/sample_code/chain.py"),
            os.path.abspath("tests/langchain/sample_code/config.yml"),
        ),
        (
            "tests/langchain/../langchain/sample_code/chain.py",
            "tests/langchain/../langchain/sample_code/config.yml",
        ),
    ],
)
def test_save_load_chain_as_code(chain_path, model_config, monkeypatch):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    artifact_path = "model_path"
    with mlflow.start_run() as run:
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
            model_config=model_config,
        )

    client = mlflow.tracking.MlflowClient()
    run_id = run.info.run_id
    assert client.get_run(run_id).data.params == {
        "llm_prompt_template": "Answer the following question based on "
        "the context: {context}\nQuestion: {question}",
        "embedding_size": "5",
        "not_used_array": "[1, 2, 3]",
        "response": "Databricks",
    }

    assert mlflow.models.model_config.__mlflow_model_config__ is None
    loaded_model = mlflow.langchain.load_model(model_info.model_uri)

    # During the loading process, MLflow executes the chain.py file to
    # load the model class. It should not generate any traces even if
    # the code enables autologging and invoke chain.
    assert len(get_traces()) == 0

    assert mlflow.models.model_config.__mlflow_model_config__ is None
    answer = "Databricks"
    assert loaded_model.invoke(input_example) == answer
    pyfunc_loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    assert answer == _get_message_content(pyfunc_loaded_model.predict(input_example))

    inference_payload = load_serving_example(model_info.model_uri)
    response = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    predictions = json.loads(response.content.decode("utf-8"))
    # Mock out the `created` timestamp as it is not deterministic
    expected = [{**try_transform_response_to_chat_format(answer), "created": mock.ANY}]
    assert expected == predictions

    pyfunc_model_path = _download_artifact_from_uri(model_info.model_uri)
    reloaded_model = Model.load(os.path.join(pyfunc_model_path, "MLmodel"))
    assert reloaded_model.resources["databricks"] == {
        "serving_endpoint": [{"name": "fake-endpoint"}]
    }
    assert reloaded_model.metadata["dependencies_schemas"] == {
        DependenciesSchemasType.RETRIEVERS.value: [
            {
                "doc_uri": "doc-uri",
                "name": "retriever",
                "other_columns": ["column1", "column2"],
                "primary_key": "primary-key",
                "text_column": "text-column",
            }
        ]
    }

    # Emulate the model serving environment
    monkeypatch.setenv("IS_IN_DB_MODEL_SERVING_ENV", "true")
    monkeypatch.setenv("ENABLE_MLFLOW_TRACING", "true")
    mlflow.tracing.reset()

    request_id = "mock_request_id"
    tracer = MlflowLangchainTracer(prediction_context=Context(request_id))
    input_example = {"messages": [{"role": "user", "content": json.dumps(TEST_CONTENT)}]}
    response = pyfunc_loaded_model._model_impl._predict_with_callbacks(
        data=input_example, callback_handlers=[tracer]
    )
    assert response["choices"][0]["message"]["content"] == "Databricks"
    trace = pop_trace(request_id)
    assert trace["info"]["tags"][DependenciesSchemasType.RETRIEVERS.value] == json.dumps([
        {
            "doc_uri": "doc-uri",
            "name": "retriever",
            "other_columns": ["column1", "column2"],
            "primary_key": "primary-key",
            "text_column": "text-column",
        }
    ])


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/chain.py"),
        "tests/langchain/../langchain/sample_code/chain.py",
    ],
)
def test_save_load_chain_as_code_model_config_dict(chain_path):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name="model_path",
            input_example=input_example,
            model_config={
                "response": "modified response",
                "embedding_size": 5,
                "llm_prompt_template": "answer the question",
            },
        )

    loaded_model = mlflow.langchain.load_model(model_info.model_uri)
    answer = "modified response"
    assert loaded_model.invoke(input_example) == answer
    pyfunc_loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    assert answer == _get_message_content(pyfunc_loaded_model.predict(input_example))


@pytest.mark.parametrize(
    "model_config",
    [
        os.path.abspath("tests/langchain/sample_code/config.yml"),
        "tests/langchain/../langchain/sample_code/config.yml",
    ],
)
def test_save_load_chain_as_code_with_different_names(tmp_path, model_config):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }

    # Read the contents of the original chain file
    with open("tests/langchain/sample_code/chain.py") as chain_file:
        chain_file_content = chain_file.read()

    temp_file = tmp_path / "model.py"
    temp_file.write_text(chain_file_content)

    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            str(temp_file),
            name="model_path",
            input_example=input_example,
            model_config=model_config,
        )

    loaded_model = mlflow.langchain.load_model(model_info.model_uri)
    answer = "Databricks"
    assert loaded_model.invoke(input_example) == answer
    pyfunc_loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    assert answer == _get_message_content(pyfunc_loaded_model.predict(input_example))


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/chain.py"),
        "tests/langchain/../langchain/sample_code/chain.py",
    ],
)
@pytest.mark.parametrize(
    "model_config",
    [
        os.path.abspath("tests/langchain/sample_code/config.yml"),
        "tests/langchain/../langchain/sample_code/config.yml",
    ],
)
def test_save_load_chain_as_code_multiple_times(tmp_path, chain_path, model_config):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name="model_path",
            input_example=input_example,
            model_config=model_config,
        )

    loaded_model = mlflow.langchain.load_model(model_info.model_uri)
    with open(model_config) as f:
        base_config = yaml.safe_load(f)

    assert loaded_model.middle[0].messages[0].prompt.template == base_config["llm_prompt_template"]

    file_name = "config_updated.yml"
    new_config_file = str(tmp_path.joinpath(file_name))

    new_config = base_config.copy()
    new_config["llm_prompt_template"] = "new_template"
    with open(new_config_file, "w") as f:
        yaml.dump(new_config, f)

    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name="model_path",
            input_example=input_example,
            model_config=new_config_file,
        )

    loaded_model = mlflow.langchain.load_model(model_info.model_uri)
    assert loaded_model.middle[0].messages[0].prompt.template == new_config["llm_prompt_template"]


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/chain.py"),
        "tests/langchain/../langchain/sample_code/chain.py",
    ],
)
def test_save_load_chain_as_code_with_model_paths(chain_path):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    artifact_path = "model_path"
    with (
        mlflow.start_run(),
        mock.patch("mlflow.langchain.model._add_code_from_conf_to_system_path") as add_mock,
    ):
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
            code_paths=[__file__],
            model_config={
                "response": "modified response",
                "embedding_size": 5,
                "llm_prompt_template": "answer the question",
            },
        )
        loaded_model = mlflow.langchain.load_model(model_info.model_uri)
        answer = "modified response"
        _compare_logged_code_paths(__file__, model_info.model_uri, mlflow.langchain.FLAVOR_NAME)
        assert loaded_model.invoke(input_example) == answer
        add_mock.assert_called()


@pytest.mark.parametrize("chain_path", [os.path.abspath("tests/langchain1/sample_code/chain.py")])
def test_save_load_chain_errors(chain_path):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    with mlflow.start_run():
        with pytest.raises(
            MlflowException,
            match=f"The provided model path '{chain_path}' does not exist. "
            "Ensure the file path is valid and try again.",
        ):
            mlflow.langchain.log_model(
                chain_path,
                name="model_path",
                input_example=input_example,
                model_config="tests/langchain/state_of_the_union.txt",
            )


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/no_config/chain.py"),
        "tests/langchain/../langchain/sample_code/no_config/chain.py",
    ],
)
def test_save_load_chain_as_code_optional_code_path(chain_path):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    artifact_path = "new_model_path"
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
        )

    assert mlflow.models.model_config.__mlflow_model_config__ is None
    loaded_model = mlflow.langchain.load_model(model_info.model_uri)
    assert mlflow.models.model_config.__mlflow_model_config__ is None
    answer = "Databricks"
    assert loaded_model.invoke(input_example) == answer
    pyfunc_loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)
    assert (
        pyfunc_loaded_model
        .predict(input_example)[0]
        .get("choices")[0]
        .get("message")
        .get("content")
        == answer
    )

    inference_payload = load_serving_example(model_info.model_uri)
    response = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    # avoid minor diff of created time in the response
    prediction_result = json.loads(response.content.decode("utf-8"))
    prediction_result[0]["created"] = 123
    expected_prediction = try_transform_response_to_chat_format(answer)
    expected_prediction["created"] = 123
    assert prediction_result == [expected_prediction]

    pyfunc_model_path = _download_artifact_from_uri(model_info.model_uri)
    reloaded_model = Model.load(os.path.join(pyfunc_model_path, "MLmodel"))
    assert reloaded_model.resources["databricks"] == {
        "serving_endpoint": [{"name": "fake-endpoint"}]
    }
    assert reloaded_model.metadata is None


@pytest.mark.parametrize("env_var", ["MLFLOW_ENABLE_TRACE_IN_SERVING", "ENABLE_MLFLOW_TRACING"])
def test_langchain_model_not_inject_callback_when_disabled(monkeypatch, model_path, env_var):
    # Emulate the model serving environment
    monkeypatch.setenv("IS_IN_DB_MODEL_SERVING_ENV", "true")

    # Disable tracing
    monkeypatch.setenv(env_var, "false")

    mlflow.langchain.save_model(SIMPLE_MODEL_CODE_PATH, model_path)

    loaded_model = mlflow.pyfunc.load_model(model_path)
    loaded_model.predict({"product": "shoe"})

    # Trace should be logged to the inference table
    from mlflow.tracing.export.inference_table import _TRACE_BUFFER

    assert _TRACE_BUFFER == {}


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/no_config/chain.py"),
        "tests/langchain/../langchain/sample_code/no_config/chain.py",
    ],
)
def test_save_model_as_code_correct_streamable(chain_path):
    input_example = {"messages": [{"role": "user", "content": "Who owns MLflow?"}]}
    answer = "Databricks"
    artifact_path = "model_path"
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
        )

    assert model_info.flavors["langchain"]["streamable"] is True
    pyfunc_loaded_model = mlflow.pyfunc.load_model(model_info.model_uri)

    with mock.patch("time.time", return_value=1677858242):
        assert pyfunc_loaded_model._model_impl._predict_with_callbacks(input_example) == {
            "id": None,
            "object": "chat.completion",
            "created": 1677858242,
            "model": "",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Databricks",
                    },
                    "finish_reason": None,
                }
            ],
            "usage": {
                "prompt_tokens": None,
                "completion_tokens": None,
                "total_tokens": None,
            },
        }

    inference_payload = load_serving_example(model_info.model_uri)
    response = pyfunc_serve_and_score_model(
        model_info.model_uri,
        data=inference_payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        extra_args=["--env-manager", "local"],
    )
    # avoid minor diff of created time in the response
    prediction_result = json.loads(response.content.decode("utf-8"))
    prediction_result[0]["created"] = 123
    expected_prediction = try_transform_response_to_chat_format(answer)
    expected_prediction["created"] = 123
    assert prediction_result == [expected_prediction]

    pyfunc_model_path = _download_artifact_from_uri(model_info.model_uri)
    reloaded_model = Model.load(os.path.join(pyfunc_model_path, "MLmodel"))
    assert reloaded_model.resources["databricks"] == {
        "serving_endpoint": [{"name": "fake-endpoint"}]
    }


@pytest.mark.parametrize(
    "chain_path",
    [
        os.path.abspath("tests/langchain/sample_code/chain.py"),
        "tests/langchain/../langchain/sample_code/chain.py",
    ],
)
@pytest.mark.parametrize(
    "model_config",
    [
        os.path.abspath("tests/langchain/sample_code/config.yml"),
        "tests/langchain/../langchain/sample_code/config.yml",
    ],
)
def test_load_chain_with_model_config_overrides_saved_config(chain_path, model_config):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    artifact_path = "model_path"
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
            model_config=model_config,
        )

    with mock.patch("mlflow.langchain.model._load_model_code_path") as load_model_code_path_mock:
        mlflow.pyfunc.load_model(model_info.model_uri, model_config={"embedding_size": 2})
        args, kwargs = load_model_code_path_mock.call_args
        assert args[1] == {
            "embedding_size": 2,
            "llm_prompt_template": "Answer the following question based on the "
            "context: {context}\nQuestion: {question}",
            "not_used_array": [
                1,
                2,
                3,
            ],
            "response": "Databricks",
        }


def test_invoking_model_with_params():
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            os.path.abspath("tests/langchain/sample_code/model_with_config.py"),
            name="model",
        )
    pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
    data = {"x": 0}
    pyfunc_model.predict(data)
    params = {"config": {"temperature": 3.0}}
    with mock.patch("mlflow.pyfunc._validate_prediction_input", return_value=(data, params)):
        # This proves the temperature is passed to the model
        with pytest.raises(MlflowException, match=r"Input should be less than or equal to 2"):
            pyfunc_model.predict(data=data, params=params)


def test_custom_resources(tmp_path):
    input_example = {
        "messages": [
            {
                "role": "user",
                "content": "What is a good name for a company that makes MLflow?",
            }
        ]
    }
    expected_resources = {
        "api_version": "1",
        "databricks": {
            "serving_endpoint": [
                {"name": "databricks-mixtral-8x7b-instruct"},
                {"name": "databricks-bge-large-en"},
                {"name": "azure-eastus-model-serving-2_vs_endpoint"},
            ],
            "vector_search_index": [{"name": "rag.studio_bugbash.databricks_docs_index"}],
            "sql_warehouse": [{"name": "testid"}],
            "function": [
                {"name": "rag.studio.test_function_a"},
                {"name": "rag.studio.test_function_b"},
            ],
        },
    }
    artifact_path = "model_path"
    chain_path = "tests/langchain/sample_code/chain.py"
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path,
            input_example=input_example,
            model_config="tests/langchain/sample_code/config.yml",
            resources=[
                DatabricksServingEndpoint(endpoint_name="databricks-mixtral-8x7b-instruct"),
                DatabricksServingEndpoint(endpoint_name="databricks-bge-large-en"),
                DatabricksServingEndpoint(endpoint_name="azure-eastus-model-serving-2_vs_endpoint"),
                DatabricksVectorSearchIndex(index_name="rag.studio_bugbash.databricks_docs_index"),
                DatabricksSQLWarehouse(warehouse_id="testid"),
                DatabricksFunction(function_name="rag.studio.test_function_a"),
                DatabricksFunction(function_name="rag.studio.test_function_b"),
            ],
        )

        model_path = _download_artifact_from_uri(model_info.model_uri)
        reloaded_model = Model.load(os.path.join(model_path, "MLmodel"))
        assert reloaded_model.resources == expected_resources

    yaml_file = tmp_path.joinpath("resources.yaml")
    with open(yaml_file, "w") as f:
        f.write(
            """
            api_version: "1"
            databricks:
                vector_search_index:
                - name: rag.studio_bugbash.databricks_docs_index
                serving_endpoint:
                - name: databricks-mixtral-8x7b-instruct
                - name: databricks-bge-large-en
                - name: azure-eastus-model-serving-2_vs_endpoint
                sql_warehouse:
                - name: testid
                function:
                - name: rag.studio.test_function_a
                - name: rag.studio.test_function_b
            """
        )

    artifact_path_2 = "model_path_2"
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            chain_path,
            name=artifact_path_2,
            input_example=input_example,
            model_config="tests/langchain/sample_code/config.yml",
            resources=yaml_file,
        )

        model_path = _download_artifact_from_uri(model_info.model_uri)
        reloaded_model = Model.load(os.path.join(model_path, "MLmodel"))
        assert reloaded_model.resources == expected_resources


def test_pyfunc_converts_chat_request_for_non_chat_model():
    input_example = {"messages": [{"role": "user", "content": "Hello"}]}
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            lc_model=SIMPLE_MODEL_CODE_PATH,
            input_example=input_example,
        )

    pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
    result = pyfunc_model.predict(input_example)
    # output are converted to chatResponse format
    assert isinstance(result[0]["choices"][0]["message"]["content"], str)

    response = pyfunc_model.predict_stream(input_example)
    assert inspect.isgenerator(response)
    assert isinstance(list(response)[0]["choices"][0]["delta"]["content"], str)


def test_log_langchain_model_with_prompt():
    mlflow.register_prompt(
        name="qa_prompt",
        template="What is a good name for a company that makes {{product}}?",
        commit_message="Prompt for generating company names",
    )
    mlflow.set_prompt_alias("qa_prompt", alias="production", version=1)

    mlflow.register_prompt(name="another_prompt", template="Hi")

    # If the model code involves `mlflow.load_prompt()` call, the prompt version
    # should be automatically logged to the Run
    with mlflow.start_run():
        model_info = mlflow.langchain.log_model(
            os.path.abspath("tests/langchain/sample_code/chain_with_mlflow_prompt.py"),
            name="model",
            # Manually associate another prompt
            prompts=["prompts:/another_prompt/1"],
        )

    # Check that prompts were linked to the run via the linkedPrompts tag
    from mlflow.tracing.constant import TraceTagKey

    run = mlflow.MlflowClient().get_run(model_info.run_id)
    linked_prompts_tag = run.data.tags.get(TraceTagKey.LINKED_PROMPTS)
    assert linked_prompts_tag is not None

    linked_prompts = json.loads(linked_prompts_tag)
    assert len(linked_prompts) == 2
    assert {p["name"] for p in linked_prompts} == {"qa_prompt", "another_prompt"}

    prompt = mlflow.load_prompt("qa_prompt", 1)
    assert prompt.aliases == ["production"]

    prompt = mlflow.load_prompt("another_prompt", 1)

    pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)
    response = pyfunc_model.predict({"product": "shoe"})
    # Fake OpenAI server echo the input
    assert (
        response
        == '[{"role": "user", "content": "What is a good name for a company that makes shoe?"}]'
    )


def test_predict_with_callbacks_with_tracing(monkeypatch):
    # Simulate the model serving environment
    monkeypatch.setenv("IS_IN_DB_MODEL_SERVING_ENV", "true")
    monkeypatch.setenv("ENABLE_MLFLOW_TRACING", "true")
    mlflow.tracing.reset()

    model_info = mlflow.langchain.log_model(
        os.path.abspath("tests/langchain/sample_code/workflow.py"),
        name="model_path",
        input_example={"messages": [{"role": "user", "content": "What is MLflow?"}]},
    )
    # serving environment only reads from this environment variable
    monkeypatch.setenv("MLFLOW_EXPERIMENT_ID", mlflow.last_logged_model().experiment_id)

    pyfunc_model = mlflow.pyfunc.load_model(model_info.model_uri)

    request_id = "mock_request_id"
    tracer = MlflowLangchainTracer(prediction_context=Context(request_id))
    input_example = {"messages": [{"role": "user", "content": TEST_CONTENT}]}

    with mock.patch("mlflow.tracing.client.TracingClient.start_trace") as mock_start_trace:
        pyfunc_model._model_impl._predict_with_callbacks(
            data=input_example, callback_handlers=[tracer]
        )
        mlflow.flush_trace_async_logging()
        mock_start_trace.assert_called_once()
        trace_info = mock_start_trace.call_args[0][0]
        assert trace_info.client_request_id == request_id
        assert trace_info.request_metadata[TraceMetadataKey.MODEL_ID] == model_info.model_id


def test_langchain_v1_save_model_as_pickle_error():
    model = create_openai_runnable()
    with mlflow.start_run():
        with pytest.raises(
            MlflowException,
            match="LangChain v1 onward only supports models-from-code",
        ):
            mlflow.langchain.log_model(
                model, name="langchain_model", input_example={"product": "MLflow"}
            )


@pytest.mark.parametrize("allow_execution", [True, False])
def test_load_legacy_pickled_runnable(tmp_path, monkeypatch, allow_execution):
    (tmp_path / "model.pkl").write_bytes(cloudpickle.dumps(RunnableLambda(str.upper)))
    model = Model()
    model.add_flavor(
        "langchain", model_load="runnable_load", model_type="RunnableLambda", model_data="model.pkl"
    )
    mlflow.pyfunc.add_to_model(model, loader_module="mlflow.langchain")
    model.save(tmp_path / "MLmodel")

    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, str(allow_execution))
    if allow_execution:
        assert mlflow.langchain.load_model(str(tmp_path)).invoke("hello") == "HELLO"
    else:
        with pytest.raises(MlflowException, match="Deserializing model using pickle is disallowed"):
            mlflow.langchain.load_model(str(tmp_path))
