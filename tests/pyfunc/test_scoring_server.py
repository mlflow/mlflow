import json
import logging
import math
import os
import random
import signal
import subprocess
import sys
import threading
from io import BytesIO, StringIO
from typing import Any, NamedTuple
from unittest import mock

import keras
import numpy as np
import pandas as pd
import pydantic
import pytest
import sklearn.linear_model as logreg_module
from fastapi.testclient import TestClient
from opentelemetry.sdk._logs import LoggerProvider
from packaging.version import Version
from sklearn import datasets

import mlflow.pyfunc.scoring_server as pyfunc_scoring_server
import mlflow.sklearn
from mlflow.environment_variables import MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT
from mlflow.exceptions import MlflowException
from mlflow.models import ModelSignature, infer_signature
from mlflow.models.utils import _enforce_schema
from mlflow.protos.databricks_pb2 import BAD_REQUEST, ErrorCode
from mlflow.pyfunc import PythonModel
from mlflow.pyfunc.scoring_server import _get_jsonable_obj, get_cmd
from mlflow.pyfunc.scoring_server.client import ScoringServerClient
from mlflow.types import ColSpec, DataType, ParamSchema, ParamSpec, Schema, TensorSpec
from mlflow.types.schema import AnyType, Array, Object, Property
from mlflow.utils import env_manager as _EnvManager
from mlflow.utils.file_utils import TempDir
from mlflow.utils.proto_json_utils import MlflowInvalidInputException, NumpyEncoder
from mlflow.version import VERSION

from tests.helper_functions import (
    expect_status_code,
    random_int,
    random_str,
)
from tests.pyfunc.utils import score_model_in_process

if Version(keras.__version__) >= Version("2.6.0"):
    from tensorflow.keras.layers import Concatenate, Dense, Input
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import SGD
else:
    from keras.layers import Concatenate, Dense, Input
    from keras.models import Model
    from keras.optimizers import SGD


class ModelWithData(NamedTuple):
    model: Any
    inference_data: Any


def build_and_save_sklearn_model(model_path):
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression

    X, y = load_iris(return_X_y=True)
    model = LogisticRegression().fit(X, y)

    mlflow.sklearn.save_model(model, path=model_path)


class MyChatLLM(PythonModel):
    def predict(self, context, model_input, params=None):
        # If (and only-if) we define model signature, input is converted
        # to pandas DataFrame in _enforce_schema applied in Pyfunc.predict.
        # TODO: Confirm if this is ok, for me it sounds confusing.
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input.to_dict(orient="records")[0]

        messages = model_input["messages"]
        ret = " ".join([m["content"] for m in messages])

        return {
            "id": "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
            "object": "chat.completion",
            "created": 1698916461,
            "model": "llama-2-70b-chat-hf",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": ret,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 47, "completion_tokens": 49, "total_tokens": 96},
            # Echo model input and params for testing purposes
            "model_input": model_input,
            "params": params,
        }


class MyCompletionsLLM(PythonModel):
    # Example model that takes "prompt" as model input
    def predict(self, context, model_input, params=None):
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input.to_dict(orient="records")[0]

        ret = model_input["prompt"]

        return {
            "choices": [
                {
                    "index": 0,
                    "text": ret,
                    "finish_reason": "stop",
                }
            ],
            # Echo model input and params for testing purposes
            "model_input": model_input,
            "params": params,
        }


class MyEmbeddingsLLM(PythonModel):
    # Example model that takes "input" as model input
    def predict(self, context, model_input, params=None):
        if isinstance(model_input, pd.DataFrame):
            model_input = model_input.to_dict(orient="records")[0]

        return {
            "data": [
                {
                    "index": 0,
                    "embedding": [0.1, 0.2, 0.3],
                }
            ],
            # Echo model input and params for testing purposes
            "model_input": model_input,
            "params": params,
        }


@pytest.fixture
def pandas_df_with_all_types():
    pdf = pd.DataFrame({
        "boolean": [True, False, True],
        "integer": np.array([1, 2, 3], np.int32),
        "long": np.array([1, 2, 3], np.int64),
        "float": np.array([math.pi, 2 * math.pi, 3 * math.pi], np.float32),
        "double": [math.pi, 2 * math.pi, 3 * math.pi],
        "binary": [bytearray([1, 2, 3]), bytearray([4, 5, 6]), bytearray([7, 8, 9])],
        "datetime": [
            np.datetime64("2021-01-01 00:00:00"),
            np.datetime64("2021-02-02 00:00:00"),
            np.datetime64("2021-03-03 12:00:00"),
        ],
    })
    pdf["string"] = pd.Series(["a", "b", "c"], dtype=DataType.string.to_pandas())
    return pdf


@pytest.fixture
def pandas_df_with_csv_types():
    pdf = pd.DataFrame({
        "boolean": [True, False, True],
        "integer": np.array([1, 2, 3], np.int32),
        "long": np.array([1, 2, 3], np.int64),
        "float": np.array([math.pi, 2 * math.pi, 3 * math.pi], np.float32),
        "double": [math.pi, 2 * math.pi, 3 * math.pi],
        "datetime": pd.to_datetime([
            "2024-01-01 10:00:00",
            "2024-01-02 11:30:00",
            "2024-01-03 00:00:01",
        ]),
    })
    pdf["string"] = pd.Series(["a", "b", "c"], dtype=DataType.string.to_pandas())
    return pdf


@pytest.fixture(scope="module")
def sklearn_model():
    iris = datasets.load_iris()
    X = iris.data[:, :2]  # we only take the first two features.
    y = iris.target
    logreg_model = logreg_module.LogisticRegression()
    logreg_model.fit(X, y)
    return ModelWithData(model=logreg_model, inference_data=X)


@pytest.fixture(scope="module")
def keras_model():
    iris = datasets.load_iris()
    data = pd.DataFrame(
        data=np.c_[iris["data"], iris["target"]], columns=iris["feature_names"] + ["target"]
    )
    y = data["target"]
    X = data.drop("target", axis=1).values
    input_a = Input(shape=(2,), name="a")
    input_b = Input(shape=(2,), name="b")
    output = Dense(1)(Dense(3, input_dim=4)(Concatenate()([input_a, input_b])))
    model = Model(inputs=[input_a, input_b], outputs=output)
    model.compile(loss="mean_squared_error", optimizer=SGD())
    model.fit([X[:, :2], X[:, -2:]], y)
    return ModelWithData(model=model, inference_data=X)


@pytest.fixture
def model_path(tmp_path):
    return os.path.join(tmp_path, "model")


def test_scoring_server_ping_with_keyword_only_otel_get_logger(
    sklearn_model, model_path, monkeypatch
):
    # Mimics the keyword-only signature introduced in opentelemetry-api 1.46.0
    def get_logger(name, *, version=None, logger_provider=None, schema_url=None, attributes=None):
        pass

    # `init` sets this env var; setenv makes monkeypatch restore its original state after the test
    monkeypatch.setenv("_MLFLOW_IS_IN_SERVING_ENVIRONMENT", "false")
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)
    model = mlflow.pyfunc.load_model(model_path)
    with (
        mock.patch("opentelemetry._logs.get_logger_provider", return_value=LoggerProvider()),
        mock.patch("opentelemetry._logs.get_logger", autospec=get_logger) as mock_get_logger,
    ):
        app = pyfunc_scoring_server.init(model)
        response = TestClient(app).get("/ping")
    assert response.status_code == 200
    mock_get_logger.assert_not_called()


def test_scoring_server_responds_to_malformed_json_input_with_error_code_and_message(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    malformed_json_content = "this is,,,, not valid json"
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=malformed_json_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    response_json = json.loads(response.content)
    assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
    message = response_json.get("message")
    expected_message = "Invalid input. Ensure that input is a valid JSON formatted string."
    assert expected_message in message


def test_scoring_server_responds_to_invalid_json_format_with_error_code_and_message(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)
    for not_a_dict_content in [1, "1", [1]]:
        incorrect_json_content = json.dumps(not_a_dict_content)
        response = score_model_in_process(
            model_uri=os.path.abspath(model_path),
            data=incorrect_json_content,
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )
        response_json = json.loads(response.content)
        assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
        assert "message" in response_json
        message = response_json.get("message")
        assert "The input must be a JSON dictionary with exactly one of the input fields" in message

    for incorrect_format in [
        {"not": "a serialized dataframe"},
        {"dataframe_records": [], "dataframe_split": {"data": []}},
    ]:
        incorrect_json_content = json.dumps(incorrect_format)
        response = score_model_in_process(
            model_uri=os.path.abspath(model_path),
            data=incorrect_json_content,
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )
        response_json = json.loads(response.content)
        assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
        message = response_json.get("message")
        assert "The input must be a JSON dictionary with exactly one of the input fields" in message


def test_scoring_server_responds_to_invalid_pandas_input_format_with_error_code(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    pdf = pd.DataFrame(sklearn_model.inference_data)
    wrong_records_content = json.dumps({"dataframe_records": pdf.to_dict(orient="split")})
    wrong_split_content = json.dumps({"dataframe_split": pdf.to_dict(orient="records")})

    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=wrong_split_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    response_json = json.loads(response.content)
    assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
    message = response_json.get("message")
    assert "Dataframe split format must be a dictionary. Got list" in message

    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=wrong_records_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    response_json = json.loads(response.content)
    assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
    message = response_json.get("message")
    assert "Dataframe records format must be a list of records. Got dictionary." in message


def test_scoring_server_responds_to_invalid_dataframe_with_error_code(sklearn_model, model_path):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    invalid_dataframe_content = json.dumps({
        "dataframe_split": {"index": [1, 2], "data": [[1], [2], [3]]}
    })

    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=invalid_dataframe_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    response_json = json.loads(response.content)
    assert response_json.get("error_code") == ErrorCode.Name(BAD_REQUEST)
    message = response_json.get("message")
    assert "Provided dataframe_split field is not a valid dataframe representation" in message


def test_scoring_server_responds_to_incompatible_inference_dataframe_with_error_code(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)
    incompatible_df = pd.DataFrame(np.array(range(10)))

    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=incompatible_df,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    response_json = json.loads(response.content)
    assert "error_code" in response_json
    assert response_json["error_code"] == ErrorCode.Name(BAD_REQUEST)
    assert "message" in response_json
    assert "stack_trace" not in response_json


def test_scoring_server_responds_to_invalid_csv_input_with_error_code(sklearn_model, model_path):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    # Any empty string is not valid pandas CSV
    incorrect_csv_content = ""
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=incorrect_csv_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_CSV,
    )
    response_json = json.loads(response.content)
    assert "error_code" in response_json
    assert response_json["error_code"] == ErrorCode.Name(BAD_REQUEST)
    assert "message" in response_json
    assert "stack_trace" not in response_json


def test_scoring_server_responds_to_invalid_parquet_input_with_error_code(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    # Any empty string is not valid pandas parquet input
    incorrect_parquet_content = ""
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=incorrect_parquet_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_PARQUET,
    )
    response_json = json.loads(response.content)
    assert "error_code" in response_json
    assert response_json["error_code"] == ErrorCode.Name(BAD_REQUEST)
    assert "message" in response_json
    assert "stack_trace" not in response_json


@pytest.mark.parametrize(
    ("data", "content_type"),
    [
        ("", pyfunc_scoring_server.CONTENT_TYPE_CSV),
        ("not parquet", pyfunc_scoring_server.CONTENT_TYPE_PARQUET),
    ],
)
def test_scoring_server_logs_parse_error_as_warning(
    sklearn_model, model_path, data, content_type, caplog
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    with caplog.at_level("INFO", logger=pyfunc_scoring_server.__name__):
        response = score_model_in_process(
            model_uri=os.path.abspath(model_path), data=data, content_type=content_type
        )

    assert response.status_code == 400
    assert "Traceback" not in response.text
    assert "stack_trace" not in response.json()
    records = [r for r in caplog.records if r.name == pyfunc_scoring_server.__name__]
    assert any(
        r.levelname == "WARNING" and "Failed to parse input" in r.getMessage() for r in records
    )
    assert not any(r.levelno >= logging.ERROR or r.exc_info for r in records)


def test_scoring_server_logs_predict_error_traceback_instead_of_returning_it(
    sklearn_model, model_path, caplog
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    with caplog.at_level("ERROR", logger=pyfunc_scoring_server.__name__):
        response = score_model_in_process(
            model_uri=os.path.abspath(model_path),
            data=pd.DataFrame(np.array(range(10))),
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )

    assert response.status_code == 400
    assert "Traceback" not in response.text
    response_json = response.json()
    assert "stack_trace" not in response_json
    assert "Encountered an unexpected error (ValueError)" in response_json["message"]
    assert any(
        record.name == pyfunc_scoring_server.__name__
        and record.levelname == "ERROR"
        and record.exc_info
        for record in caplog.records
    )


def test_drain_server_output_consumes_all_lines(caplog):
    server_stdout = BytesIO(b"line 1\n" + b"x" * 100_000 + b"\nline 3\n")

    with caplog.at_level("INFO", logger=mlflow.pyfunc.__name__):
        mlflow.pyfunc._drain_server_output(server_stdout)

    assert server_stdout.read() == b""
    messages = [r.getMessage() for r in caplog.records if r.name == mlflow.pyfunc.__name__]
    assert messages[0] == "[model server] line 1"
    assert messages[-1] == "[model server] line 3"


@pytest.mark.parametrize("is_port_connectable", [True, False])
def test_load_model_or_server_drains_output_only_for_http_server(
    sklearn_model, model_path, monkeypatch, is_port_connectable
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)
    server_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read(); print('server output')"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    backend = mock.Mock()
    backend.serve.return_value = server_proc
    backend.serve_stdin.return_value = server_proc
    monkeypatch.setattr(mlflow.pyfunc, "check_port_connectivity", lambda: is_port_connectable)
    monkeypatch.setattr(mlflow.pyfunc, "get_flavor_backend", lambda *args, **kwargs: backend)
    monkeypatch.setattr(ScoringServerClient, "wait_server_ready", lambda *args, **kwargs: None)
    drain_server_output = mock.Mock(wraps=mlflow.pyfunc._drain_server_output)
    monkeypatch.setattr(mlflow.pyfunc, "_drain_server_output", drain_server_output)

    try:
        mlflow.pyfunc._load_model_or_server(model_path, _EnvManager.VIRTUALENV)
        server_proc.stdin.close()
        server_proc.wait(timeout=10)
        for thread in threading.enumerate():
            if thread.name.startswith("mlflow_pyfunc_model_server_log_drainer_"):
                thread.join(timeout=10)
    finally:
        server_proc.kill()
        server_proc.wait()

    if is_port_connectable:
        drain_server_output.assert_called_once_with(server_proc.stdout, mock.ANY)
    else:
        drain_server_output.assert_not_called()


def test_scoring_server_successfully_evaluates_correct_dataframes_with_pandas_records_orientation(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    pandas_record_content = json.dumps({
        "dataframe_records": pd.DataFrame(sklearn_model.inference_data).to_dict(orient="records")
    })

    response_records_content_type = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_record_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response_records_content_type, 200)

    # Testing the charset parameter
    response_records_content_type = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_record_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; charset=UTF-8",
    )
    expect_status_code(response_records_content_type, 200)


def test_scoring_server_successfully_evaluates_correct_dataframes_with_pandas_split_orientation(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    pandas_split_content = json.dumps({
        "dataframe_split": pd.DataFrame(sklearn_model.inference_data).to_dict(orient="split")
    })

    # Testing the charset parameter
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_split_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; charset=UTF-8",
    )

    expect_status_code(response, 200)

    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_split_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response, 200)


def test_scoring_server_responds_to_invalid_content_type_request_with_unsupported_content_type_code(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    pandas_split_content = pd.DataFrame(sklearn_model.inference_data).to_json(orient="split")
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_split_content,
        content_type="not_a_supported_content_type",
    )
    expect_status_code(response, 415)


def test_scoring_server_responds_to_invalid_content_type_request_with_unrecognized_content_param(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)
    pandas_split_content = pd.DataFrame(sklearn_model.inference_data).to_json(orient="split")
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=pandas_split_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; something=something",
    )
    expect_status_code(response, 415)


def test_scoring_server_successfully_evaluates_correct_tf_serving_sklearn(
    sklearn_model, model_path
):
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path)

    inp_dict = {"instances": sklearn_model.inference_data.tolist()}
    response_records_content_type = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(inp_dict),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response_records_content_type, 200)


def test_scoring_server_successfully_evaluates_correct_tf_serving_keras_instances(
    keras_model, model_path
):
    mlflow.tensorflow.save_model(keras_model.model, path=model_path)

    inp_dict = {
        "instances": [
            {"a": a.tolist(), "b": b.tolist()}
            for (a, b) in zip(keras_model.inference_data[:, :2], keras_model.inference_data[:, -2:])
        ]
    }
    response_records_content_type = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(inp_dict),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response_records_content_type, 200)


def test_scoring_server_successfully_evaluates_correct_tf_serving_keras_inputs(
    keras_model, model_path
):
    mlflow.tensorflow.save_model(keras_model.model, path=model_path)

    inp_dict = {
        "inputs": {
            "a": keras_model.inference_data[:, :2].tolist(),
            "b": keras_model.inference_data[:, -2:].tolist(),
        }
    }
    response_records_content_type = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(inp_dict),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response_records_content_type, 200)


def test_parse_json_input_records_oriented():
    size = 2
    data = {
        "col_m": [random_int(0, 1000) for _ in range(size)],
        "col_z": [random_str() for _ in range(size)],
        "col_a": [random_int() for _ in range(size)],
    }
    p1 = pd.DataFrame.from_dict(data)
    records_content = json.dumps({"dataframe_records": p1.to_dict(orient="records")})
    records_content, _ = pyfunc_scoring_server._split_data_and_params(records_content)
    p2 = pyfunc_scoring_server.infer_and_parse_data(records_content)
    # "records" orient may shuffle column ordering. Hence comparing each column Series
    for col in data:
        assert all(p1[col] == p2[col])


def test_parse_json_input_split_oriented():
    size = 200
    data = {
        "col_m": [random_int(0, 1000) for _ in range(size)],
        "col_z": [random_str() for _ in range(size)],
        "col_a": [random_int() for _ in range(size)],
    }
    p1 = pd.DataFrame.from_dict(data)
    split_content = json.dumps({"dataframe_split": p1.to_dict(orient="split")})
    split_content, _ = pyfunc_scoring_server._split_data_and_params(split_content)
    p2 = pyfunc_scoring_server.infer_and_parse_data(split_content)
    assert all(p1 == p2)


def test_records_oriented_json_to_df():
    # test that datatype for "zip" column is not converted to "int64"
    jstr = """
      {
        "dataframe_records": [
          {"zip":"95120","cost":10.45,"score":8},
          {"zip":"95128","cost":23.0,"score":0},
          {"zip":"95128","cost":12.1,"score":10}
        ]
      }
    """
    jstr, _ = pyfunc_scoring_server._split_data_and_params(jstr)
    df = pyfunc_scoring_server.infer_and_parse_data(jstr)
    assert set(df.columns) == {"zip", "cost", "score"}
    # pandas 3 infers StringDtype where pandas 2 used object
    assert pd.api.types.is_string_dtype(df["zip"])
    assert df["cost"].dtype == "float64"
    assert df["score"].dtype == "int64"


def _shuffle_pdf(pdf):
    cols = list(pdf.columns)
    random.shuffle(cols)
    return pdf[cols]


def test_split_oriented_json_to_df():
    # test that datatype for "zip" column is not converted to "int64"
    jstr = """
      {
        "dataframe_split": {
          "columns":["zip","cost","count"],
          "index":[0,1,2],
          "data":[["95120",10.45,-8],["95128",23.0,-1],["95128",12.1,1000]]
        }
      }
    """
    jstr, _ = pyfunc_scoring_server._split_data_and_params(jstr)
    df = pyfunc_scoring_server.infer_and_parse_data(jstr)

    assert set(df.columns) == {"zip", "cost", "count"}
    # pandas 3 infers StringDtype where pandas 2 used object
    assert pd.api.types.is_string_dtype(df["zip"])
    assert df["cost"].dtype == "float64"
    assert df["count"].dtype == "int64"


def test_parse_with_schema_csv(pandas_df_with_csv_types):
    schema = Schema([ColSpec(c, c) for c in pandas_df_with_csv_types.columns])
    df = _shuffle_pdf(pandas_df_with_csv_types)
    csv_str = df.to_csv(index=False)
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert schema == infer_signature(df[schema.input_names()]).inputs


def test_parse_csv_with_datetime_schema_handles_missing_and_mixed_formats():
    schema = Schema([ColSpec("datetime", "ts"), ColSpec("double", "x")])
    csv_str = "ts,x\n2024-01-01 10:00:00,1.5\n,2.5\n2024-01-03T00:00:00.000,3.5\n"
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["ts"].dtype == DataType.datetime.to_pandas()
    assert df["ts"].tolist()[0] == pd.Timestamp("2024-01-01 10:00:00")
    assert pd.isna(df["ts"].tolist()[1])
    assert df["ts"].tolist()[2] == pd.Timestamp("2024-01-03")


def test_parse_csv_with_unnamed_datetime_schema():
    schema = Schema([ColSpec("datetime"), ColSpec("double")])
    csv_str = "0,1\n2024-01-01 10:00:00,1.5\n2024-01-02,2.5\n"
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["0"].dtype == DataType.datetime.to_pandas()
    assert df["0"].tolist() == [pd.Timestamp("2024-01-01 10:00:00"), pd.Timestamp("2024-01-02")]
    assert df["1"].dtype == "float64"


def test_parse_csv_with_datetime_schema_rejects_invalid_values():
    schema = Schema([ColSpec("datetime", "ts")])
    with pytest.raises(MlflowException, match="Failed to parse input as a Pandas DataFrame") as e:
        pyfunc_scoring_server.parse_csv_input(StringIO("ts\nnot-a-date\n"), schema=schema)
    assert e.value.error_code == ErrorCode.Name(BAD_REQUEST)


def test_parse_csv_with_boolean_schema_accepts_text_and_numeric_values():
    schema = Schema([ColSpec("boolean", "flag")])
    csv_str = "flag\nTrue\nfalse\nTRUE\nTrUe\nFaLsE\n1\n0.0\n"
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["flag"].dtype == bool
    assert df["flag"].tolist() == [True, False, True, True, False, True, False]


def test_parse_csv_with_optional_boolean_schema_keeps_blanks_missing():
    schema = Schema([ColSpec("double", "x"), ColSpec("boolean", "flag", required=False)])
    df = pyfunc_scoring_server.parse_csv_input(
        StringIO("x,flag\n1.0,True\n2.0,\n3.0,0\n"), schema=schema
    )
    assert df["flag"].dtype == object
    assert df["flag"].tolist()[0] is True
    assert pd.isna(df["flag"].tolist()[1])
    assert df["flag"].tolist()[2] is False


def test_parse_csv_with_unnamed_boolean_schema():
    schema = Schema([ColSpec("double"), ColSpec("boolean")])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("0,1\n1.5,True\n2.5,0\n"), schema=schema)
    assert df["1"].dtype == bool
    assert df["1"].tolist() == [True, False]


@pytest.mark.parametrize("value", ["2", "yes", "t"])
def test_parse_csv_with_boolean_schema_rejects_invalid_values(value):
    schema = Schema([ColSpec("boolean", "flag")])
    with pytest.raises(MlflowException, match="Invalid boolean value") as e:
        pyfunc_scoring_server.parse_csv_input(StringIO(f"flag\n{value}\n"), schema=schema)
    assert e.value.error_code == ErrorCode.Name(BAD_REQUEST)


def test_predict_csv_with_optional_boolean_blank(tmp_path):
    class FlagModel(PythonModel):
        def predict(self, context, model_input, params=None):
            return [str(v) for v in model_input["flag"]]

    schema = Schema([ColSpec("double", "x"), ColSpec("boolean", "flag", required=False)])
    model_path = tmp_path / "model"
    mlflow.pyfunc.save_model(
        model_path, python_model=FlagModel(), signature=ModelSignature(inputs=schema)
    )
    csv_str = "x,flag\n1.0,True\n2.0,\n"
    input_path = tmp_path / "input.csv"
    input_path.write_text(csv_str)
    output_path = tmp_path / "output.json"

    pyfunc_scoring_server._predict(str(model_path), str(input_path), str(output_path), "csv")

    assert json.loads(output_path.read_text()) == {"predictions": ["True", "nan"]}

    response = score_model_in_process(
        str(model_path), csv_str, pyfunc_scoring_server.CONTENT_TYPE_CSV
    )
    assert response.status_code == 200
    assert response.json() == {"predictions": ["True", "nan"]}


@pytest.mark.parametrize(
    ("schema", "csv_str", "match"),
    [
        (Schema([ColSpec("integer", "a")]), "a\n1\n2147483648\n", "out of range"),
        (Schema([ColSpec("long", "a")]), "a\n9223372036854775808\n", "out of range"),
        (Schema([ColSpec("long", "a")]), "a\n1e999999999\n", "out of range"),
        (Schema([ColSpec("integer", "a")]), "a\n1.0\n1.5\n", "Invalid integer value"),
        (Schema([ColSpec("integer", "a")]), "a\ninf\n", "Invalid integer value"),
        (Schema([ColSpec("double", "a")]), "a\n9007199254740993\n", "represented exactly"),
        (Schema([ColSpec("double", "a")]), "a\n9007199254740993\n0.5\n", "represented exactly"),
        (Schema([ColSpec("double", "a")]), "a\n9007199254740993.0\n", "represented exactly"),
        (Schema([ColSpec("double", "a")]), "a\n9.007199254740993e15\n", "represented exactly"),
        (Schema([ColSpec("float", "a")]), "a\n123456789.0\n", "represented exactly"),
        (Schema([ColSpec("float", "a")]), "a\n100000000000000000000\n", "represented exactly"),
        (Schema([ColSpec("float", "a")]), "a\n-16777217\n", "represented exactly"),
        (Schema([ColSpec("float", "a")]), "a\n1e39\n", "out of range"),
        (Schema([ColSpec("double", "a")]), "a\n1e400\n", "Failed to parse input"),
        (Schema([TensorSpec(np.dtype("uint8"), (-1, 2))]), "0,1\n1,2\n256,-1\n", "out of range"),
        (
            Schema([TensorSpec(np.dtype("float64"), (-1, 2))]),
            "0,1\n9007199254740993,0.5\n",
            "represented exactly",
        ),
    ],
    ids=[
        "integer",
        "long",
        "long_large_exponent",
        "integer_fraction",
        "integer_infinity",
        "double",
        "double_with_decimal_row",
        "double_decimal_notation",
        "double_scientific_notation",
        "float_decimal_notation",
        "float_integer_token",
        "float",
        "float_overflow",
        "double_overflow",
        "uint8_tensor",
        "float64_tensor_with_decimal",
    ],
)
def test_parse_csv_rejects_numbers_the_schema_dtype_cannot_hold(schema, csv_str, match):
    with pytest.raises(MlflowException, match=match) as e:
        pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert e.value.error_code == ErrorCode.Name(BAD_REQUEST)


def test_parse_csv_casts_numbers_the_schema_dtype_can_hold():
    schema = Schema([ColSpec("integer", "i"), ColSpec("long", "l"), ColSpec("double", "d")])
    csv_str = (
        "i,l,d\n"
        "2147483647,9007199254740993,9007199254740992\n"
        "-2147483648,1.0,-9007199254740994\n"
        "1e3,2,0.5\n"
    )
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["i"].dtype == np.int32
    assert df["i"].tolist() == [2147483647, -2147483648, 1000]
    assert df["l"].dtype == np.int64
    assert df["l"].tolist() == [9007199254740993, 1, 2]
    assert df["d"].dtype == np.float64
    assert df["d"].tolist() == [2.0**53, -(2.0**53 + 2), 0.5]


def test_parse_csv_accepts_large_floats_written_by_to_csv():
    values = [8.011182072309089e17, -1.2345678901234567e20, 2.0**60, 6.02e23, 1e30]
    csv_str = pd.DataFrame({"a": values}).to_csv(index=False)
    schema = Schema([ColSpec("double", "a")])
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["a"].tolist() == values


def test_parse_csv_accepts_large_float32_values_written_by_to_csv():
    values = np.array([1e20, 123456792.0, -3.4e38], dtype=np.float32)
    csv_str = pd.DataFrame({"a": values}).to_csv(index=False)
    schema = Schema([ColSpec("float", "a")])
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert df["a"].dtype == np.float32
    assert df["a"].tolist() == values.tolist()


@pytest.mark.skipif(
    np.dtype(np.longdouble).itemsize <= 8, reason="longdouble is float64 on this platform"
)
def test_parse_csv_leaves_wide_float_tensors_to_read_csv():
    schema = Schema([TensorSpec(np.dtype(np.longdouble), (-1, 2))])
    csv_str = "0,1\n1.0000000000000000001,1e400\n"
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    pd.testing.assert_frame_equal(df, pd.read_csv(StringIO(csv_str)))


@pytest.mark.parametrize(
    ("schema", "csv_str"),
    [
        (Schema([ColSpec("double", "a")]), "a\n-0\n-0.0\n"),
        (Schema([ColSpec("float", "a")]), "a\n-0\n-0.0\n"),
        # A large value makes the column parse from its text
        (Schema([ColSpec("double", "a")]), "a\n-0\n-0.0\n9007199254740994\n"),
    ],
    ids=["double", "float", "double_parsed_from_text"],
)
def test_parse_csv_preserves_negative_zero(schema, csv_str):
    df = pyfunc_scoring_server.parse_csv_input(StringIO(csv_str), schema=schema)
    assert np.signbit(df["a"].to_numpy()[:2]).all()


class _UnseekableStringIO(StringIO):
    def seekable(self):
        return False


def test_parse_csv_rereads_unseekable_stream_for_exact_parsing():
    schema = Schema([ColSpec("long", "a"), ColSpec("double", "b")])
    csv_input = _UnseekableStringIO("a,b\n9007199254740993,9007199254740994\n1.0,0.5\n")
    df = pyfunc_scoring_server.parse_csv_input(csv_input, schema=schema)
    assert df["a"].tolist() == [9007199254740993, 1]
    assert df["b"].tolist() == [9007199254740994.0, 0.5]


def test_parse_csv_with_blank_in_integer_column_returns_floats():
    schema = Schema([ColSpec("integer", "a"), ColSpec("string", "b")])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("a,b\n1,x\n,y\n"), schema=schema)
    assert df["a"].dtype == np.float64
    assert df["a"].tolist()[0] == 1.0
    assert pd.isna(df["a"].tolist()[1])


@pytest.mark.parametrize("shape", [(-1,), (-1, 1)])
def test_parse_csv_leaves_single_column_tensor_casting_to_schema_enforcement(shape):
    schema = Schema([TensorSpec(np.dtype("bool"), shape)])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("a\n2\n0\n"), schema=schema)
    assert df["a"].tolist() == [2, 0]
    assert _enforce_schema(df, schema).reshape(-1).tolist() == [True, False]


def test_parse_csv_with_tensor_schema_applies_dtype():
    schema = Schema([TensorSpec(np.dtype("float64"), (-1, 2))])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("0,1\n1,0\n"), schema=schema)
    pd.testing.assert_frame_equal(df, pd.DataFrame({"0": [1.0], "1": [0.0]}))


def test_parse_csv_with_non_primitive_column_types():
    schema = Schema([
        ColSpec("double", "x"),
        ColSpec(AnyType(), "any"),
        ColSpec(Array("string"), "arr", required=False),
    ])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("x,any\n1,a\n2,3\n"), schema=schema)
    pd.testing.assert_frame_equal(df, pd.DataFrame({"x": [1.0, 2.0], "any": ["a", "3"]}))


def test_parse_csv_with_named_tensor_schema_ignores_schema():
    schema = Schema([TensorSpec(np.dtype("float64"), (-1,), "a")])
    df = pyfunc_scoring_server.parse_csv_input(StringIO("a\n1\n"), schema=schema)
    pd.testing.assert_frame_equal(df, pd.DataFrame({"a": [1]}))


@pytest.mark.parametrize(
    ("x", "csv_str"),
    [
        (
            pd.DataFrame({"x1": [0.5, 1.5, 2.5, 3.5], "x2": [1.0, 0.0, 1.0, 0.0]}),
            "x1,x2\n1,0\n3,1\n",
        ),
        (
            np.array([[0.5, 1.0], [1.5, 0.0], [2.5, 1.0], [3.5, 0.0]]),
            "0,1\n1.0,0.0\n3.0,1.0\n",
        ),
        (
            np.array([[0.5, 1.0], [1.5, 0.0], [2.5, 1.0], [3.5, 0.0]]),
            "0,1\n1,0\n3,1\n",
        ),
    ],
    ids=["column_schema", "tensor_schema", "tensor_schema_whole_numbers"],
)
def test_predict_csv_applies_model_schema(tmp_path, x, csv_str):
    model = logreg_module.LogisticRegression().fit(x, [0, 0, 1, 1])
    model_path = tmp_path / "model"
    mlflow.sklearn.save_model(model, model_path, signature=infer_signature(x, model.predict(x)))
    input_path = tmp_path / "input.csv"
    input_path.write_text(csv_str)
    output_path = tmp_path / "output.json"

    pyfunc_scoring_server._predict(str(model_path), str(input_path), str(output_path), "csv")

    assert json.loads(output_path.read_text()) == {"predictions": [0, 1]}

    response = score_model_in_process(
        str(model_path), csv_str, pyfunc_scoring_server.CONTENT_TYPE_CSV
    )
    assert response.status_code == 200
    assert response.json() == {"predictions": [0, 1]}


def test_parse_parquet_schema(pandas_df_with_all_types):
    schema = Schema([ColSpec(c, c) for c in pandas_df_with_all_types.columns])
    df = _shuffle_pdf(pandas_df_with_all_types)
    parquet_stream = df.to_parquet()
    df = pyfunc_scoring_server.parse_parquet_input(BytesIO(parquet_stream))
    assert schema == infer_signature(df[schema.input_names()]).inputs


def test_parse_with_schema(pandas_df_with_all_types):
    schema = Schema([ColSpec(c, c) for c in pandas_df_with_all_types.columns])
    df = _shuffle_pdf(pandas_df_with_all_types)
    json_str = json.dumps({"dataframe_split": df.to_dict(orient="split")}, cls=NumpyEncoder)
    json_str, _ = pyfunc_scoring_server._split_data_and_params(json_str)
    df = pyfunc_scoring_server.infer_and_parse_data(json_str, schema=schema)
    json_str = json.dumps({"dataframe_records": df.to_dict(orient="records")}, cls=NumpyEncoder)
    json_str, _ = pyfunc_scoring_server._split_data_and_params(json_str)
    df = pyfunc_scoring_server.infer_and_parse_data(json_str, schema=schema)
    assert schema == infer_signature(df[schema.input_names()]).inputs

    # String columns keep the parsed JSON values
    data = {"dataframe_split": {"columns": ["a"], "data": [[1], [2], [3]]}}
    df = pyfunc_scoring_server.infer_and_parse_data(data, schema=Schema([ColSpec("string", "a")]))
    assert df["a"].tolist() == [1, 2, 3]


def _parse_json_column(input_format, values, spec):
    match input_format:
        case "dataframe_split":
            data = {"columns": ["a"], "data": [[v] for v in values]}
        case "inputs":
            data = {"a": values}
        case _:
            data = [{"a": v} for v in values]
    return pyfunc_scoring_server.infer_and_parse_data({input_format: data}, Schema([spec]))["a"]


@pytest.mark.parametrize(
    "input_format", ["dataframe_split", "dataframe_records", "inputs", "instances"]
)
@pytest.mark.parametrize(
    ("data_type", "values", "expected"),
    [
        ("boolean", ["false", "False", "0", "true", "TRUE", "1.0"], [False] * 3 + [True] * 3),
        ("boolean", [True, "false"], [True, False]),
        ("boolean", [0, 1.0], [False, True]),
        ("long", [30.0, 1e18], [30, 10**18]),
        ("long", ["30", 2], [30, 2]),
        ("long", [2**63 - 1, -(2**63)], [2**63 - 1, -(2**63)]),
        ("long", [2**63 - 1, 1.0], [2**63 - 1, 1]),
        ("long", [2**53 + 1, 1.0], [2**53 + 1, 1]),
        ("integer", [2**31 - 1, -(2**31)], [2**31 - 1, -(2**31)]),
        ("float", [0.1, 1], [np.float32(0.1), 1]),
        ("float", [float("inf"), 1.5], [float("inf"), 1.5]),
        ("float", ["1.5", "-Infinity"], [1.5, float("-inf")]),
        ("double", ["1e300", "inf"], [1e300, float("inf")]),
        ("double", [float("inf"), 1.5], [float("inf"), 1.5]),
    ],
)
def test_parse_json_with_col_spec_schema_keeps_values(input_format, data_type, values, expected):
    result = _parse_json_column(input_format, values, ColSpec(data_type, "a"))
    assert result.dtype == DataType[data_type].to_numpy()
    assert result.tolist() == expected


@pytest.mark.parametrize(
    "input_format", ["dataframe_split", "dataframe_records", "inputs", "instances"]
)
@pytest.mark.parametrize(
    ("data_type", "values"),
    [
        ("boolean", ["no"]),
        ("boolean", [""]),
        ("boolean", [1.5]),
        ("boolean", [2]),
        ("long", [30.7]),
        ("long", [True, 1.5]),
        ("long", ["1", 30.7]),
        ("long", [2**63]),
        ("long", [2.0**63]),
        ("long", [2**63 - 1, 1.5]),
        ("long", [2**63, 1.0]),
        ("integer", [3000000000]),
        ("integer", [-3000000000.0]),
        ("integer", ["3000000000"]),
        ("float", [1e300]),
        ("float", ["1e39"]),
        ("float", ["1e400"]),
        ("double", ["1e400"]),
        ("double", ["-1e400", 1.5]),
    ],
)
def test_parse_json_with_col_spec_schema_rejects_lossy_values(input_format, data_type, values):
    with pytest.raises(MlflowException, match="Invalid input") as e:
        _parse_json_column(input_format, values, ColSpec(data_type, "a"))
    assert e.value.error_code == ErrorCode.Name(BAD_REQUEST)


@pytest.mark.parametrize(
    "input_format", ["dataframe_split", "dataframe_records", "inputs", "instances"]
)
def test_parse_json_with_optional_boolean_schema_validates_non_missing_values(input_format):
    spec = ColSpec("boolean", "a", required=False)
    first, missing, last = _parse_json_column(input_format, ["false", None, "true"], spec).tolist()
    assert (first, last) == (False, True)
    assert pd.isna(missing)
    for value in (1.5, "no"):
        with pytest.raises(MlflowException, match="Invalid boolean value"):
            _parse_json_column(input_format, [value, None], spec)


def test_serving_model_with_schema(pandas_df_with_all_types):
    class TestModel(PythonModel):
        def predict(self, context, model_input, params=None):
            return [[k, str(v)] for k, v in model_input.dtypes.items()]

    schema = Schema([ColSpec(c, c) for c in pandas_df_with_all_types.columns])
    df = _shuffle_pdf(pandas_df_with_all_types)
    with TempDir(chdr=True):
        with mlflow.start_run():
            model_info = mlflow.pyfunc.log_model(
                name="model", python_model=TestModel(), signature=ModelSignature(schema)
            )
        response = score_model_in_process(
            model_uri=model_info.model_uri,
            data=json.dumps({"dataframe_split": df.to_dict(orient="split")}, cls=NumpyEncoder),
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )
        response_json = json.loads(response.content)["predictions"]

        expected_types = {
            **{k: str(v) for k, v in pandas_df_with_all_types.dtypes.items()},
            # Schema enforcement normalizes datetimes to nanoseconds, while pandas 3 infers a
            # coarser unit for the fixture
            "datetime": "datetime64[ns]",
            # "object" on pandas 2, "str" on pandas 3
            "string": str(pd.Series([""]).dtype),
        }
        assert response_json == [[k, v] for k, v in expected_types.items()]
        response = score_model_in_process(
            model_uri=model_info.model_uri,
            data=json.dumps(
                {"dataframe_records": pandas_df_with_all_types.to_dict(orient="records")},
                cls=NumpyEncoder,
            ),
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )
        response_json = json.loads(response.content)["predictions"]
        assert response_json == [[k, v] for k, v in expected_types.items()]

        # Test 'inputs' format
        response = score_model_in_process(
            model_uri=model_info.model_uri,
            data=json.dumps({"inputs": df.to_dict(orient="list")}, cls=NumpyEncoder),
            content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
        )
        response_json = json.loads(response.content)["predictions"]
        assert response_json == [[k, v] for k, v in expected_types.items()]


def test_serving_model_with_param_schema(sklearn_model, model_path):
    dataframe = {
        "dataframe_split": pd.DataFrame(sklearn_model.inference_data).to_dict(orient="split")
    }
    signature = infer_signature(sklearn_model.inference_data)
    param_schema = ParamSchema([
        ParamSpec("param1", DataType.datetime, np.datetime64("2023-07-01"))
    ])
    signature.params = param_schema
    mlflow.sklearn.save_model(sk_model=sklearn_model.model, path=model_path, signature=signature)

    # Success if passing no parameters
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(dataframe),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; charset=UTF-8",
    )
    expect_status_code(response, 200)

    # Raise error if invalid value is passed
    payload = dataframe.copy()
    payload.update({"params": {"param1": "invalid_value1"}})
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(payload),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; charset=UTF-8",
    )
    expect_status_code(response, 400)
    assert (
        " Failed to convert value `invalid_value1` from type `<class 'str'>` "
        "to `DataType.datetime`" in json.loads(response.content.decode("utf-8"))["message"]
    )

    # Ignore parameters specified in payload if it is not defined in ParamSchema
    payload = dataframe.copy()
    payload.update({"params": {"invalid_param": "value"}})
    response = score_model_in_process(
        model_uri=os.path.abspath(model_path),
        data=json.dumps(payload),
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON + "; charset=UTF-8",
    )
    expect_status_code(response, 200)


def test_get_jsonnable_obj():
    py_ary = [["a", "b", "c"], ["e", "f", "g"]]
    np_ary = _get_jsonable_obj(np.array(py_ary))
    assert json.dumps(py_ary, cls=NumpyEncoder) == json.dumps(np_ary, cls=NumpyEncoder)
    np_ary = _get_jsonable_obj(np.array(py_ary, dtype=type(str)))
    assert json.dumps(py_ary, cls=NumpyEncoder) == json.dumps(np_ary, cls=NumpyEncoder)


def test_numpy_encoder_for_pydantic():
    class Message(pydantic.BaseModel):
        role: str
        content: str

    class Messages(pydantic.BaseModel):
        messages: list[Message]

    messages = Messages(
        messages=[Message(role="user", content="hello!"), Message(role="assistant", content="hi!")]
    )
    msg_dict = messages.model_dump()
    assert json.dumps(_get_jsonable_obj(messages), cls=NumpyEncoder) == json.dumps(
        msg_dict, cls=NumpyEncoder
    )


def test_parse_parquet_input():
    class TestModel(PythonModel):
        def predict(self, context, model_input, params=None):
            return 1

    with mlflow.start_run() as run:
        mlflow.pyfunc.log_model(name="model", python_model=TestModel())

    pandas_df = pd.DataFrame({
        "foo": [3.0, 4.0],
        "bar": [1.0, 2.0],
    })

    response_records_content_type = score_model_in_process(
        model_uri=f"runs:/{run.info.run_id}/model",
        data=pandas_df,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_PARQUET,
    )
    expect_status_code(response_records_content_type, 200)


def test_parse_json_input_including_path():
    class TestModel(PythonModel):
        def predict(self, context, model_input, params=None):
            return 1

    with mlflow.start_run() as run:
        mlflow.pyfunc.log_model(name="model", python_model=TestModel())

    pandas_split_content = pd.DataFrame({
        "url": ["http://foo.com", "https://bar.com"],
        "bad_protocol": ["aaa://bbb", "address:/path"],
    })

    response_records_content_type = score_model_in_process(
        model_uri=f"runs:/{run.info.run_id}/model",
        data=pandas_split_content,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response_records_content_type, 200)


@pytest.mark.parametrize(
    ("args", "expected", "timeout"),
    [
        (
            {"port": 5000, "host": "0.0.0.0", "nworkers": 4, "timeout": 60},
            "--host 0.0.0.0 --port 5000 --workers 4",
            "60",
        ),
        (
            {"host": "0.0.0.0", "nworkers": 4, "timeout": 60},
            "--host 0.0.0.0 --workers 4",
            "60",
        ),
        (
            {"port": 5000, "nworkers": 4, "timeout": 60},
            "--port 5000 --workers 4",
            "60",
        ),
        ({"nworkers": 4, "timeout": 60}, "--workers 4", "60"),
        ({"timeout": 30}, "", "30"),
    ],
)
def test_get_cmd(args: dict[str, Any], expected: str, timeout: str):
    cmd, env = get_cmd(model_uri="foo", **args)

    assert cmd == (f"uvicorn {expected} mlflow.pyfunc.scoring_server.app:app")
    assert env[MLFLOW_SCORING_SERVER_REQUEST_TIMEOUT.name] == timeout


def test_scoring_server_client(sklearn_model, model_path):
    from mlflow.models.flavor_backend_registry import get_flavor_backend
    from mlflow.pyfunc.scoring_server.client import ScoringServerClient
    from mlflow.utils import find_free_port

    mlflow.sklearn.save_model(
        sk_model=sklearn_model.model, path=model_path, metadata={"metadata_key": "value"}
    )
    expected_result = sklearn_model.model.predict(sklearn_model.inference_data)

    port = find_free_port()
    timeout = 60
    server_proc = None
    try:
        server_proc = get_flavor_backend(
            model_path, env_manager=_EnvManager.CONDA, workers=1, install_mlflow=False
        ).serve(
            model_uri=model_path,
            port=port,
            host="127.0.0.1",
            timeout=timeout,
            synchronous=False,
        )

        client = ScoringServerClient(host="127.0.0.1", port=port)
        client.wait_server_ready()

        data = pd.DataFrame(sklearn_model.inference_data)
        result = client.invoke(data).get_predictions().to_numpy()[:, 0]
        np.testing.assert_allclose(result, expected_result, rtol=1e-5)

        version = client.get_version()
        assert version == VERSION
    finally:
        if server_proc is not None:
            os.kill(server_proc.pid, signal.SIGTERM)


_LLM_CHAT_INPUT_SCHEMA = Schema([
    ColSpec(
        Array(
            Object([
                Property("role", DataType.string),
                Property("content", DataType.string),
            ]),
        ),
        name="messages",
    )
])


@pytest.mark.parametrize(
    ("signature", "expected_model_input", "expected_params"),
    [
        # Test case: no signature, everything should go to data
        (
            None,
            {
                "messages": [{"role": "user", "content": "hello!"}],
                "max_tokens": 20,
                "temperature": 0.5,
            },
            {},
        ),
        # Test case: signature with params, split params and data
        (
            ModelSignature(
                inputs=_LLM_CHAT_INPUT_SCHEMA,
                params=ParamSchema([
                    ParamSpec("temperature", DataType.double, default=0.5),
                    ParamSpec("max_tokens", DataType.integer, default=20),
                    ParamSpec("top_p", DataType.double, default=0.9),
                ]),
            ),
            {
                "messages": [{"role": "user", "content": "hello!"}],
            },
            {
                "temperature": 0.5,
                "max_tokens": 20,
                "top_p": 0.9,  # filled with the default value
            },
        ),
        # Test case: if some params are not defined in either input and params schema,
        # they will be dropped
        (
            ModelSignature(
                inputs=_LLM_CHAT_INPUT_SCHEMA,
                params=ParamSchema([
                    ParamSpec("temperature", DataType.double, default=0.5),
                ]),
            ),
            {
                "messages": [{"role": "user", "content": "hello!"}],
            },
            {
                # only params defined in the schema are passed
                "temperature": 0.5,
            },
        ),
        # Test case: params can be defined in the input schema
        (
            ModelSignature(
                inputs=Schema([
                    *_LLM_CHAT_INPUT_SCHEMA.inputs,
                    ColSpec(DataType.long, "max_tokens", required=False),
                    ColSpec(DataType.double, "temperature", required=False),
                ]),
            ),
            {
                "messages": [{"role": "user", "content": "hello!"}],
                "temperature": 0.5,
                "max_tokens": 20,
            },
            {},
        ),
    ],
)
def test_scoring_server_allows_payloads_with_llm_chat_keys_for_pyfunc(
    model_path, signature, expected_model_input, expected_params
):
    mlflow.pyfunc.save_model(model_path, python_model=MyChatLLM(), signature=signature)

    payload = json.dumps({
        "messages": [{"role": "user", "content": "hello!"}],
        "temperature": 0.5,
        "max_tokens": 20,
    })
    response = score_model_in_process(
        model_uri=model_path,
        data=payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response, 200)
    assert json.loads(response.content)["choices"][0]["message"]["content"] == "hello!"
    assert json.loads(response.content)["model_input"] == expected_model_input
    assert json.loads(response.content)["params"] == expected_params


_LLM_COMPLETIONS_INPUT_SCHEMA = Schema([
    ColSpec(
        DataType.string,
        name="prompt",
    )
])


@pytest.mark.parametrize(
    ("signature", "expected_model_input", "expected_params"),
    [
        # Test case: no signature, everything should go to data
        (
            None,
            {
                "prompt": "hello!",
                "max_tokens": 20,
                "temperature": 0.5,
            },
            {},
        ),
        # Test case: signature with params, split params and data
        (
            ModelSignature(
                inputs=_LLM_COMPLETIONS_INPUT_SCHEMA,
                params=ParamSchema([
                    ParamSpec("temperature", DataType.double, default=0.5),
                    ParamSpec("max_tokens", DataType.integer, default=20),
                    ParamSpec("top_p", DataType.double, default=0.9),
                ]),
            ),
            {
                "prompt": "hello!",
            },
            {
                "temperature": 0.5,
                "max_tokens": 20,
                "top_p": 0.9,  # filled with the default value
            },
        ),
    ],
)
def test_scoring_server_allows_payloads_with_llm_completions_keys_for_pyfunc(
    model_path, signature, expected_model_input, expected_params
):
    mlflow.pyfunc.save_model(model_path, python_model=MyCompletionsLLM(), signature=signature)

    payload = json.dumps({
        "prompt": "hello!",
        "temperature": 0.5,
        "max_tokens": 20,
    })
    response = score_model_in_process(
        model_uri=model_path,
        data=payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response, 200)
    assert json.loads(response.content)["choices"][0]["text"] == "hello!"
    assert json.loads(response.content)["model_input"] == expected_model_input
    assert json.loads(response.content)["params"] == expected_params


_LLM_EMBEDDINGS_INPUT_SCHEMA = Schema([
    ColSpec(
        DataType.string,
        name="input",
    )
])


@pytest.mark.parametrize(
    ("signature", "expected_model_input", "expected_params"),
    [
        # Test case: no signature, everything should go to data
        (
            None,
            {
                "input": "hello!",
                "random": "test",
            },
            {},
        ),
        # Test case: signature with no params accepted, ignores params
        (
            ModelSignature(
                inputs=_LLM_EMBEDDINGS_INPUT_SCHEMA,
            ),
            {
                "input": "hello!",
            },
            {},
        ),
    ],
)
def test_scoring_server_allows_payloads_with_llm_embeddings_keys_for_pyfunc(
    model_path, signature, expected_model_input, expected_params
):
    mlflow.pyfunc.save_model(model_path, python_model=MyEmbeddingsLLM(), signature=signature)

    payload = json.dumps({
        "input": "hello!",
        "random": "test",
    })
    response = score_model_in_process(
        model_uri=model_path,
        data=payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response, 200)
    assert json.loads(response.content)["data"][0]["embedding"] == [0.1, 0.2, 0.3]
    assert json.loads(response.content)["model_input"] == expected_model_input
    assert json.loads(response.content)["params"] == expected_params


def test_scoring_server_allows_payloads_with_messages_for_pyfunc_wrapped(model_path):
    sklearn_path = model_path + "-sklearn"
    build_and_save_sklearn_model(sklearn_path)

    # wrapped pyfuncs count as pyfuncs (sklearn is not present in model.metadata.flavors)
    class WrappedSklearn(PythonModel):
        def load_context(self, context):
            self.model = mlflow.pyfunc.load_model(context.artifacts["model_path"])

        # note: model_input is the value of "messages", not a dict
        def predict(self, context, model_input):
            weird_but_valid_parse = [json.loads(model_input["messages"][0]["content"])]
            return self.model.predict(weird_but_valid_parse)

    mlflow.pyfunc.save_model(
        model_path, python_model=WrappedSklearn(), artifacts={"model_path": sklearn_path}
    )

    payload = json.dumps({
        "messages": [{"role": "user", "content": "[2,2,2,2]"}],
        "max_tokens": 20,
    })
    response = score_model_in_process(
        model_uri=model_path,
        data=payload,
        content_type=pyfunc_scoring_server.CONTENT_TYPE_JSON,
    )
    expect_status_code(response, 200)


@pytest.mark.parametrize(
    ("dict_input", "param_schema", "expected"),
    [
        (
            # no param signature, everything should go
            # to data no params should get dropped
            {"messages": ["test"], "max_tokens": 20, "random": "test"},
            None,
            ({"messages": ["test"], "max_tokens": 20, "random": "test"}, {}),
        ),
        (
            # params defined in the param schema should go to params
            # rest should go to data
            {"messages": ["test"], "max_tokens": 20, "random": "test"},
            ParamSchema([
                ParamSpec("max_tokens", DataType.integer, default=20),
            ]),
            ({"messages": ["test"], "random": "test"}, {"max_tokens": 20}),
        ),
    ],
)
def test_split_data_and_params_for_llm_input(dict_input, param_schema, expected):
    data, params = pyfunc_scoring_server._split_data_and_params_for_llm_input(
        dict_input, param_schema
    )
    expected_data, expected_params = expected
    assert data == expected_data
    assert params == expected_params


def test_decode_json_input_rejects_non_utf8_body():
    with pytest.raises(MlflowInvalidInputException, match="valid JSON formatted string"):
        pyfunc_scoring_server._decode_json_input(b"\x80\x81")


def test_decode_json_input_still_rejects_malformed_json():
    with pytest.raises(MlflowInvalidInputException, match="valid JSON formatted string"):
        pyfunc_scoring_server._decode_json_input(b"{not json")


def test_invocations_rejects_non_utf8_csv_body():
    with pytest.raises(MlflowInvalidInputException, match="valid UTF-8 encoded string"):
        pyfunc_scoring_server.invocations(
            b"\x80\x81",
            content_type=pyfunc_scoring_server.CONTENT_TYPE_CSV,
            model=mock.MagicMock(),
            input_schema=None,
        )
