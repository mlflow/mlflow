import os
import re
import signal
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import yaml

import mlflow.models
from mlflow.environment_variables import MLFLOW_ALLOW_MODEL_CODE_EXECUTION
from mlflow.exceptions import MlflowException
from mlflow.models.container import (
    _await_subprocess_exit_any,
    _install_model_dependencies_to_env,
    _serve_pyfunc,
    _sigterm_handler,
)
from mlflow.utils import env_manager as em


@pytest.mark.parametrize("env_manager", [em.LOCAL, em.CONDA, em.VIRTUALENV])
def test_model_code_disabled_refuses_container_dependencies(monkeypatch, tmp_path, env_manager):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "false")
    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=False
        ) as managed_environment,
        mock.patch("mlflow.models.container.Model.load") as load,
        mock.patch(
            "mlflow.models.container.Popen",
            side_effect=AssertionError("Dependency installation must not run"),
        ) as popen,
        mock.patch(
            "mlflow.models.container._get_or_create_virtualenv",
            side_effect=AssertionError("Environment creation must not run"),
        ) as virtualenv,
    ):
        with pytest.raises(MlflowException, match=MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name):
            _install_model_dependencies_to_env(str(tmp_path), env_manager)

    managed_environment.assert_called_once_with()
    load.assert_not_called()
    popen.assert_not_called()
    virtualenv.assert_not_called()


@pytest.mark.parametrize(("allow_model_code", "managed"), [("true", False), ("false", True)])
def test_allowed_container_dependencies(monkeypatch, tmp_path, allow_model_code, managed):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, allow_model_code)
    _create_model_artifact(tmp_path, dependencies=["example-package==1.0"])
    with (
        mock.patch(
            "mlflow.utils.model_utils._is_in_databricks_managed_environment", return_value=managed
        ) as managed_environment,
        mock.patch(
            "mlflow.models.container.Popen", **{"return_value.wait.return_value": 0}
        ) as popen,
    ):
        assert _install_model_dependencies_to_env(str(tmp_path), em.LOCAL) == []

    if allow_model_code == "false":
        managed_environment.assert_called_once_with()
    else:
        managed_environment.assert_not_called()
    popen.assert_called_once_with([sys.executable, "-m", "pip", "install", "example-package==1.0"])
    popen.return_value.wait.assert_called_once_with()


def _create_model_artifact(model_path, dependencies, build_dependencies=None):
    """Helper to create a minimal model artifact for testing."""
    with open(os.path.join(model_path, "MLmodel"), "w") as f:
        yaml.dump(
            {
                "flavors": {
                    "python_function": {
                        "env": {"virtualenv": "python_env.yaml"},
                        "loader_module": "mlflow.pyfunc.model",
                    }
                }
            },
            f,
        )

    with open(os.path.join(model_path, "requirements.txt"), "w") as f:
        f.write("")

    with open(os.path.join(model_path, "python_env.yaml"), "w") as f:
        yaml.dump(
            {
                "python": "3.12",
                "build_dependencies": build_dependencies or [],
                "dependencies": dependencies,
            },
            f,
        )


def test_command_injection_via_semicolon_blocked(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["numpy; echo INJECTED > /tmp/test_injection_semicolon.txt; #"],
    )

    evidence_file = "/tmp/test_injection_semicolon.txt"
    if os.path.exists(evidence_file):
        os.remove(evidence_file)

    with pytest.raises(Exception, match="Failed to install model dependencies"):
        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

    assert not os.path.exists(evidence_file), "Command injection via semicolon succeeded!"


def test_command_injection_via_pipe_blocked(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["numpy | echo INJECTED > /tmp/test_injection_pipe.txt"],
    )

    evidence_file = "/tmp/test_injection_pipe.txt"
    if os.path.exists(evidence_file):
        os.remove(evidence_file)

    with pytest.raises(Exception, match="Failed to install model dependencies"):
        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

    assert not os.path.exists(evidence_file), "Command injection via pipe succeeded!"


def test_command_injection_via_backticks_blocked(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["`echo INJECTED > /tmp/test_injection_backtick.txt`"],
    )

    evidence_file = "/tmp/test_injection_backtick.txt"
    if os.path.exists(evidence_file):
        os.remove(evidence_file)

    with pytest.raises(Exception, match="Failed to install model dependencies"):
        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

    assert not os.path.exists(evidence_file), "Command injection via backticks succeeded!"


def test_command_injection_via_dollar_parens_blocked(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["$(echo INJECTED > /tmp/test_injection_dollar.txt)"],
    )

    evidence_file = "/tmp/test_injection_dollar.txt"
    if os.path.exists(evidence_file):
        os.remove(evidence_file)

    with pytest.raises(Exception, match="Failed to install model dependencies"):
        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

    assert not os.path.exists(evidence_file), "Command injection via $() succeeded!"


def test_command_injection_via_ampersand_blocked(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["numpy && echo INJECTED > /tmp/test_injection_ampersand.txt"],
    )

    evidence_file = "/tmp/test_injection_ampersand.txt"
    if os.path.exists(evidence_file):
        os.remove(evidence_file)

    with pytest.raises(Exception, match="Failed to install model dependencies"):
        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

    assert not os.path.exists(evidence_file), "Command injection via && succeeded!"


def test_legitimate_package_install(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["pip"],
        build_dependencies=[],
    )

    result = _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)
    assert result == []


def test_requirements_file_reference(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["-r requirements.txt"],
        build_dependencies=["pip"],
    )

    with open(os.path.join(model_path, "requirements.txt"), "w") as f:
        f.write("# empty requirements\n")

    result = _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)
    assert result == []


def test_requirements_path_replacement(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["-r requirements.txt"],
    )

    with open(os.path.join(model_path, "requirements.txt"), "w") as f:
        f.write("six\n")

    with mock.patch("mlflow.models.container.Popen") as mock_popen:
        mock_popen.return_value.wait.return_value = 0

        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

        call_args = mock_popen.call_args[0][0]
        assert isinstance(call_args, list), "Should use list args, not shell string"

        assert "-r" in call_args
        req_index = call_args.index("-r")
        req_path = call_args[req_index + 1]
        assert req_path == os.path.join(model_path, "requirements.txt")


def test_no_shell_execution(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["pip"],
    )

    with mock.patch("mlflow.models.container.Popen") as mock_popen:
        mock_popen.return_value.wait.return_value = 0

        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

        call_args = mock_popen.call_args
        assert isinstance(call_args[0][0], list)
        assert call_args[1].get("shell") is not True


@pytest.mark.parametrize("conda_file", ["conda env.yaml", "conda; touch injected.yaml"])
def test_conda_env_create_runs_without_shell(monkeypatch, tmp_path, conda_file):
    monkeypatch.setenv(MLFLOW_ALLOW_MODEL_CODE_EXECUTION.name, "true")
    model = mlflow.models.Model(flavors={"python_function": {"env": {"conda": conda_file}}})
    env_path_dst = os.path.join("/opt/mlflow/", conda_file)
    with (
        mock.patch("mlflow.models.container.Model.load", return_value=model) as load,
        mock.patch("mlflow.models.container.os.path.exists", return_value=False) as exists,
        mock.patch("mlflow.models.container.os.makedirs") as makedirs,
        mock.patch("mlflow.models.container.shutil.copy2") as copy2,
        mock.patch(
            "mlflow.models.container.Popen", **{"return_value.wait.return_value": 0}
        ) as popen,
    ):
        result = _install_model_dependencies_to_env(str(tmp_path), em.CONDA)

    load.assert_called_once_with(os.path.join(str(tmp_path), "MLmodel"))
    exists.assert_called_once_with("/opt/mlflow")
    makedirs.assert_called_once_with("/opt/mlflow")
    copy2.assert_called_once_with(os.path.join("/opt/ml/model", conda_file), env_path_dst)
    popen.assert_called_once_with([
        "conda",
        "env",
        "create",
        "-n",
        "custom_env",
        "-f",
        env_path_dst,
    ])
    popen.return_value.wait.assert_called_once_with()
    assert result == ["source /miniconda/bin/activate custom_env"]


def test_build_dependencies_processed(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["pip"],
        build_dependencies=["setuptools", "wheel"],
    )

    with mock.patch("mlflow.models.container.Popen") as mock_popen:
        mock_popen.return_value.wait.return_value = 0

        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

        call_args = mock_popen.call_args[0][0]
        assert "setuptools" in call_args
        assert "wheel" in call_args
        assert "pip" in call_args


def test_package_name_with_requirements_substring_not_modified(tmp_path):
    model_path = str(tmp_path)
    _create_model_artifact(
        model_path,
        dependencies=["my-requirements.txt-parser", "requirements.txt-tools"],
    )

    with mock.patch("mlflow.models.container.Popen") as mock_popen:
        mock_popen.return_value.wait.return_value = 0

        _install_model_dependencies_to_env(model_path, env_manager=em.LOCAL)

        call_args = mock_popen.call_args[0][0]
        assert "my-requirements.txt-parser" in call_args
        assert "requirements.txt-tools" in call_args
        assert not any(model_path in arg for arg in call_args if "parser" in arg or "tools" in arg)


@pytest.mark.parametrize("env_manager", [em.UV, "unknown"])
def test_unsupported_env_manager_raises(tmp_path, env_manager):
    model_path = str(tmp_path)
    _create_model_artifact(model_path, dependencies=["pip"])

    with pytest.raises(MlflowException, match=r"Building a model container supports one of"):
        _install_model_dependencies_to_env(model_path, env_manager=env_manager)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/ping", True),
        ("/health", True),
        ("/version", True),
        ("/invocations", True),
        ("/", False),
        ("/foo", False),
        ("/metrics", False),
    ],
)
def test_nginx_proxies_scoring_server_endpoints(path, expected):
    nginx_conf = Path(mlflow.models.__file__).parent.joinpath(
        "container", "scoring_server", "nginx.conf"
    )
    proxied = re.findall(r"location ~ (\S+) \{", nginx_conf.read_text())
    assert proxied
    assert any(re.search(pattern, path) for pattern in proxied) is expected


@pytest.mark.parametrize(
    ("disable_nginx", "expected_args"),
    [
        ("false", "uvicorn --port 8000 --workers 1 "),
        ("true", "uvicorn --host 0.0.0.0 --port 8080 --workers 1 "),
    ],
)
def test_serve_pyfunc_inference_server_address(monkeypatch, disable_nginx, expected_args):
    monkeypatch.setenv("DISABLE_NGINX", disable_nginx)
    monkeypatch.setenv("MLFLOW_MODELS_WORKERS", "1")
    model = mock.Mock(flavors={"python_function": {}})
    with (
        mock.patch("mlflow.models.container.Popen") as popen,
        mock.patch("mlflow.models.container.check_call") as check_call,
        mock.patch("mlflow.models.container.signal.signal") as signal,
        mock.patch(
            "mlflow.models.container._await_subprocess_exit_any", return_value=([101, 102], 0)
        ) as await_exit,
        mock.patch("mlflow.models.container._sigterm_handler") as sigterm_handler,
    ):
        _serve_pyfunc(model, em.LOCAL)

    inference_server_cmd = popen.call_args_list[-1].args[0]
    assert inference_server_cmd[:2] == ["/bin/bash", "-c"]
    assert inference_server_cmd[2].startswith(expected_args)
    if disable_nginx == "true":
        popen.assert_called_once()
        check_call.assert_not_called()
    else:
        assert popen.call_count == 2
        assert check_call.call_count == 2
    signal.assert_called_once()
    await_exit.assert_called_once()
    sigterm_handler.assert_called_once_with(await_exit.return_value[0], exit_code=0)


@pytest.mark.skipif(
    sys.platform == "win32", reason="Container supervision uses POSIX wait and signals"
)
@pytest.mark.parametrize("returncode", [0, 3, 17, "SIGTERM", "SIGKILL"])
def test_await_subprocess_exit_any_preserves_status(returncode, caplog):
    if isinstance(returncode, str):
        returncode = -getattr(signal, returncode)
    command = (
        f"import sys; sys.exit({returncode})"
        if returncode >= 0
        else f"import os; os.kill(os.getpid(), {-returncode})"
    )
    with (
        subprocess.Popen([sys.executable, "-c", command]) as proc,
        caplog.at_level("INFO", logger="mlflow.models.container"),
    ):
        pids, exit_code = _await_subprocess_exit_any([proc])

    assert pids == [proc.pid]
    assert exit_code == (returncode if returncode >= 0 else 128 - returncode)
    assert caplog.messages == [f"Serving process with PID {proc.pid} exited with code {exit_code}."]


@pytest.mark.skipif(
    sys.platform == "win32", reason="Container supervision uses POSIX wait and signals"
)
def test_await_subprocess_exit_any_ignores_unrelated_children(caplog):
    procs = [mock.Mock(pid=101), mock.Mock(pid=102)]
    with (
        mock.patch("mlflow.models.container.os.wait", side_effect=[(103, 0), (102, 7 << 8)]),
        caplog.at_level("INFO", logger="mlflow.models.container"),
    ):
        assert _await_subprocess_exit_any(procs) == ([101, 102], 7)
    assert caplog.messages == ["Serving process with PID 102 exited with code 7."]


@pytest.mark.parametrize("exit_code", [0, 3, 137])
def test_serve_pyfunc_propagates_child_status(monkeypatch, exit_code):
    monkeypatch.setenv("DISABLE_NGINX", "false")
    monkeypatch.setenv("MLFLOW_MODELS_WORKERS", "1")
    model = mock.Mock(flavors={"python_function": {}})
    with (
        mock.patch(
            "mlflow.models.container.Popen", side_effect=[mock.Mock(pid=101), mock.Mock(pid=102)]
        ),
        mock.patch("mlflow.models.container.check_call"),
        mock.patch("mlflow.models.container.signal.signal"),
        mock.patch(
            "mlflow.models.container._await_subprocess_exit_any",
            return_value=([101, 102], exit_code),
        ),
        mock.patch("mlflow.models.container.os.kill") as kill,
    ):
        with pytest.raises(SystemExit, match=f"^{exit_code}$"):
            _serve_pyfunc(model, em.LOCAL)

    assert kill.call_args_list == [mock.call(101, signal.SIGTERM), mock.call(102, signal.SIGTERM)]


def test_sigterm_handler_exits_gracefully_if_child_already_exited():
    with mock.patch(
        "mlflow.models.container.os.kill", side_effect=[ProcessLookupError(), None]
    ) as kill:
        with pytest.raises(SystemExit, match="^0$"):
            _sigterm_handler([101, 102])

    assert kill.call_args_list == [mock.call(101, signal.SIGTERM), mock.call(102, signal.SIGTERM)]
