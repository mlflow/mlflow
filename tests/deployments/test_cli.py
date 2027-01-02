import json
import os
from unittest import mock

import pytest
import requests
from click.testing import CliRunner

from mlflow.deployments import cli
from mlflow.exceptions import MlflowException
from mlflow.utils.rest_utils import MlflowHostCreds

f_model_uri = "fake_model_uri"
f_name = "fake_deployment_name"
f_flavor = "fake_flavor"
f_target = "faketarget"
runner = CliRunner()


def test_create():
    res = runner.invoke(
        cli.create_deployment,
        ["--flavor", f_flavor, "--model-uri", f_model_uri, "--target", f_target, "--name", f_name],
    )
    assert f"{f_flavor} deployment {f_name} is created" in res.stdout
    res = runner.invoke(
        cli.create_deployment, ["-f", f_flavor, "-m", f_model_uri, "-t", f_target, "--name", f_name]
    )
    assert f"{f_flavor} deployment {f_name} is created" in res.stdout


@pytest.mark.parametrize(
    ("extra_args", "expected_config"),
    [
        ([], {}),
        (
            ["-C", "key=value", "--config", "expression=value=other"],
            {"key": "value", "expression": "value=other"},
        ),
    ],
)
def test_create_endpoint(extra_args, expected_config):
    endpoint_name = "synthetic-endpoint"
    with mock.patch(
        "mlflow.deployments.cli.interface.get_deploy_client",
        return_value=mock.Mock(
            create_endpoint=mock.Mock(return_value={"name": "synthetic-created-endpoint"})
        ),
    ) as get_deploy_client:
        client = get_deploy_client.return_value
        res = runner.invoke(
            cli.commands,
            ["create-endpoint", "--endpoint", endpoint_name, "--target", f_target, *extra_args],
        )

    assert res.exit_code == 0
    get_deploy_client.assert_called_once_with(f_target)
    client.create_endpoint.assert_called_once_with(endpoint_name, config=expected_config)
    assert "Endpoint synthetic-created-endpoint is created" in res.stdout


def test_update():
    res = runner.invoke(
        cli.update_deployment,
        ["--flavor", f_flavor, "--model-uri", f_model_uri, "--target", f_target, "--name", f_name],
    )
    assert f"Deployment {f_name} is updated (with flavor {f_flavor})" in res.stdout


def test_delete():
    res = runner.invoke(cli.delete_deployment, ["--name", f_name, "--target", f_target])
    assert f"Deployment {f_name} is deleted" in res.stdout


def test_update_no_flavor():
    res = runner.invoke(
        cli.update_deployment, ["--name", f_name, "--target", f_target, "-m", f_model_uri]
    )
    assert f"Deployment {f_name} is updated (with flavor None)" in res.stdout


def test_list():
    res = runner.invoke(cli.list_deployment, ["--target", f_target])
    assert f"[{{'name': '{f_name}'}}]" in res.stdout


def test_create_deployment_with_custom_args():
    res = runner.invoke(
        cli.create_deployment,
        [
            "--model-uri",
            f_model_uri,
            "--target",
            f_target,
            "--name",
            f_name,
            "-C",
            "raiseError=True",
        ],
    )
    assert isinstance(res.exception, RuntimeError)


def test_delete_deployment_with_custom_args():
    res = runner.invoke(
        cli.delete_deployment,
        ["--target", f_target, "--name", f_name, "-C", "raiseError=True"],
    )
    assert isinstance(res.exception, RuntimeError)


def test_get():
    res = runner.invoke(cli.get_deployment, ["--name", f_name, "--target", f_target])
    assert "key1: val1" in res.stdout
    assert "key2: val2" in res.stdout


@pytest.mark.skipif(
    "MLFLOW_SKINNY" in os.environ,
    reason="Skinny Client does not support predict due to the pandas dependency",
)
def test_predict(tmp_path):
    temp_input_file_path = tmp_path.joinpath("input.json")
    temp_input_file_path.write_text('{"data": [5000]}')

    temp_output_file_path = tmp_path.joinpath("output.json")
    res = runner.invoke(
        cli.predict, ["--target", f_target, "--name", f_name, "--input-path", temp_input_file_path]
    )
    assert '{"predictions": [1, 2, 3]}' in res.stdout

    res = runner.invoke(
        cli.predict,
        [
            "--target",
            f_target,
            "--name",
            f_name,
            "--input-path",
            temp_input_file_path,
            "--output-path",
            temp_output_file_path,
        ],
    )
    with open(temp_output_file_path) as f:
        assert json.load(f) == {"predictions": [1, 2, 3]}


@pytest.mark.parametrize("scheme", ["http", "https"])
@pytest.mark.parametrize("output_to_file", [False, True])
def test_predict_gateway_json(tmp_path, scheme, output_to_file):
    target = f"{scheme}://127.0.0.1:20004"
    payload = {"messages": [{"role": "user", "content": "Hello"}]}
    response_body = {
        "id": "synthetic-completion",
        "choices": [{"message": {"role": "assistant", "content": "Hello"}}],
    }
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(payload))
    output_path = tmp_path / "output.json"
    args = [
        "predict",
        "--target",
        target,
        "--endpoint",
        "synthetic-chat",
        "--input-path",
        str(input_path),
    ]
    if output_to_file:
        args.extend(["--output-path", str(output_path)])

    response = requests.Response()
    response.status_code = 200
    response._content = json.dumps(response_body).encode()
    with (
        mock.patch(
            "mlflow.deployments.mlflow.get_default_host_creds",
            return_value=MlflowHostCreds(target),
        ),
        mock.patch("requests.Session.send", return_value=response) as send,
    ):
        res = runner.invoke(cli.commands, args)

    assert res.exit_code == 0, res.exception
    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert request.url == f"{target}/endpoints/synthetic-chat/invocations"
    assert json.loads(request.body) == payload
    output = output_path.read_text() if output_to_file else res.stdout
    assert json.loads(output) == response_body


@pytest.mark.parametrize("target", ["databricks", "databricks://synthetic-profile", "openai"])
def test_predict_json_targets(tmp_path, target):
    payload = {"prompt": "Hello", "max_tokens": 10}
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(payload))

    def predict(deployment_name=None, inputs=None, endpoint=None):
        assert deployment_name is None
        assert inputs == payload
        assert endpoint == "synthetic-completions"
        return {"choices": [{"text": "Hello"}]}

    with mock.patch(
        "mlflow.deployments.cli.interface.get_deploy_client",
        return_value=mock.Mock(predict=predict),
    ):
        res = runner.invoke(
            cli.commands,
            [
                "predict",
                "--target",
                target,
                "--endpoint",
                "synthetic-completions",
                "--input-path",
                str(input_path),
            ],
        )

    assert res.exit_code == 0, res.exception
    assert json.loads(res.stdout) == {"choices": [{"text": "Hello"}]}


def test_predict_modal_json(tmp_path):
    payload = {"prompt": "Hello", "max_tokens": 10}
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(payload))

    def predict(deployment_name, inputs):
        assert deployment_name == f_name
        assert inputs == payload
        return {"choices": [{"text": "Hello"}]}

    with mock.patch(
        "mlflow.deployments.cli.interface.get_deploy_client",
        return_value=mock.Mock(predict=predict),
    ):
        res = runner.invoke(
            cli.commands,
            [
                "predict",
                "--target",
                "modal",
                "--name",
                f_name,
                "--input-path",
                str(input_path),
            ],
        )

    assert res.exit_code == 0, res.exception
    assert json.loads(res.stdout) == {"choices": [{"text": "Hello"}]}


@pytest.mark.parametrize("supports_endpoint", [False, True])
@pytest.mark.parametrize("output_filename", [None, "output.json", "output.json.gz"])
@pytest.mark.skipif(
    "MLFLOW_SKINNY" in os.environ,
    reason="Skinny Client does not support DataFrame inputs due to the pandas dependency",
)
def test_predict_dataframe_plugin(tmp_path, supports_endpoint, output_filename):
    import pandas as pd

    input_path = tmp_path / "input.json"
    input_path.write_text('{"data": [5000]}')
    predictions = pd.DataFrame({"predictions": [1, 2, 3]})

    def predict(deployment_name, inputs):
        assert deployment_name == f_name
        pd.testing.assert_frame_equal(inputs, pd.DataFrame({"data": [5000]}))
        return predictions

    def predict_with_endpoint(deployment_name, inputs, endpoint=None):
        assert endpoint is None
        return predict(deployment_name, inputs)

    args = ["--target", f_target, "--name", f_name, "--input-path", str(input_path)]
    if output_filename:
        output_path = tmp_path / output_filename
        args.extend(["--output-path", str(output_path)])
    with mock.patch(
        "mlflow.deployments.cli.interface.get_deploy_client",
        return_value=mock.Mock(predict=predict_with_endpoint if supports_endpoint else predict),
    ):
        res = runner.invoke(cli.predict, args)

    assert res.exit_code == 0, res.exception
    if output_filename:
        pd.testing.assert_frame_equal(pd.read_json(output_path), predictions)
    else:
        assert json.loads(res.stdout) == json.loads(predictions.to_json())


def test_target_help():
    res = runner.invoke(cli.target_help, ["--target", f_target])
    assert "Target help is called" in res.stdout


def test_run_local():
    res = runner.invoke(
        cli.run_local, ["-f", f_flavor, "-m", f_model_uri, "-t", f_target, "--name", f_name]
    )
    assert f"Deployed locally at the key {f_name}" in res.stdout
    assert f"using the model from {f_model_uri}." in res.stdout
    assert f"It's flavor is {f_flavor} and config is {{}}" in res.stdout


@pytest.mark.skipif(
    "MLFLOW_SKINNY" in os.environ,
    reason="Skinny Client does not support explain due to the pandas dependency",
)
def test_explain(tmp_path):
    temp_input_file_path = tmp_path.joinpath("input.json")
    temp_input_file_path.write_text('{"data": [5000]}')
    res = runner.invoke(
        cli.explain, ["--target", f_target, "--name", f_name, "--input-path", temp_input_file_path]
    )
    assert "1" in res.stdout


def test_explain_with_no_target_implementation(tmp_path):
    file_path = tmp_path.joinpath("input.json")
    file_path.write_text('{"data": [5000]}')
    mock_error = MlflowException("MOCK ERROR")
    with mock.patch.object(CliRunner, "invoke", return_value=mock_error) as mock_explain:
        res = runner.invoke(
            cli.explain, ["--target", f_target, "--name", f_name, "--input-path", file_path]
        )
        assert type(res) == MlflowException
        mock_explain.assert_called_once()
