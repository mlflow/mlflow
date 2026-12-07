import platform
import subprocess
from unittest import mock

import pytest

from mlflow.utils import env_manager as em
from mlflow.utils.environment import _PythonEnv
from mlflow.utils.os import is_windows
from mlflow.utils.virtualenv import _create_virtualenv


@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("env_manager", [em.UV, em.VIRTUALENV])
def test_create_virtualenv_pip_requirements_override_avoids_shell(
    tmp_path, monkeypatch, windows, env_manager
):
    model_path = tmp_path / "model"
    model_path.mkdir()
    env_dir = tmp_path / "env"
    overrides = ["packaging>=21,<22", 'numpy; platform_machine in "x86_64,aarch64"']

    monkeypatch.setattr("mlflow.utils.virtualenv.is_windows", lambda: windows)
    monkeypatch.setattr(
        "mlflow.utils.virtualenv._install_python",
        lambda *args, **kwargs: "/fake/python",
    )
    with mock.patch("mlflow.utils.virtualenv._exec_cmd") as mock_exec_cmd:
        _create_virtualenv(
            local_model_path=model_path,
            python_env=_PythonEnv(python="3.11.0"),
            env_dir=env_dir,
            env_manager=env_manager,
            pip_requirements_override=overrides,
        )

    expected_python = str(
        env_dir / "Scripts" / "python.exe" if windows else env_dir / "bin" / "python"
    )
    expected_cmd = (
        [expected_python, "-m", "pip", "install", "--quiet", *overrides]
        if env_manager == em.VIRTUALENV
        else ["uv", "pip", "install", "--python", expected_python, "--quiet", *overrides]
    )
    assert mock_exec_cmd.call_args_list[-1].args[0] == expected_cmd


def test_create_virtualenv_pip_requirements_override_with_version_specifiers(tmp_path, monkeypatch):
    model_path = tmp_path / "model"
    model_path.mkdir()
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    env_dir = tmp_path / "env"

    _create_virtualenv(
        local_model_path=model_path,
        python_env=_PythonEnv(python=platform.python_version()),
        env_dir=env_dir,
        env_manager=em.UV,
        pip_requirements_override=["packaging>=21,<22"],
    )

    python_bin = env_dir / ("Scripts" if is_windows() else "bin") / "python"
    version = subprocess.check_output(
        [python_bin, "-c", "import packaging; print(packaging.__version__)"], text=True
    ).strip()
    assert version.startswith("21.")
    assert list(cwd.iterdir()) == []
