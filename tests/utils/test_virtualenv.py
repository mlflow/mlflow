import os
import platform
import subprocess
from pathlib import Path
from unittest import mock

import pytest

from mlflow.utils import env_manager as em
from mlflow.utils.environment import _PythonEnv
from mlflow.utils.os import is_windows
from mlflow.utils.virtualenv import _copy_model_to_writable_destination, _create_virtualenv


@pytest.mark.parametrize("env_manager", [em.VIRTUALENV, em.UV])
def test_create_virtualenv_reports_skipped_installation(tmp_path, caplog, env_manager):
    env_dir = tmp_path / "env"
    env_dir.mkdir()
    with caplog.at_level("INFO", logger="mlflow.utils.virtualenv"):
        _create_virtualenv(
            local_model_path=tmp_path,
            python_env=_PythonEnv(python="3.11", dependencies=["custom-repo"]),
            env_dir=env_dir,
            env_manager=env_manager,
        )

    assert str(env_dir) in caplog.text
    assert "Skipping dependency installation" in caplog.text


@pytest.mark.parametrize("cwd_layout", ["empty", "matching", "opposite"])
def test_copy_model_to_writable_destination_uses_source_paths(tmp_path, monkeypatch, cwd_layout):
    model_path = tmp_path / "model"
    artifacts = model_path / "artifacts" / "nested"
    artifacts.mkdir(parents=True)
    (artifacts / "weights.txt").write_text("model weights")
    (model_path / "requirements.txt").write_text("-r extra-requirements.txt")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    if cwd_layout == "matching":
        (cwd / "artifacts").mkdir()
        (cwd / "requirements.txt").write_text("unrelated")
    elif cwd_layout == "opposite":
        (cwd / "artifacts").write_text("unrelated")
        (cwd / "requirements.txt").mkdir()
    monkeypatch.chdir(cwd)
    destination = tmp_path / "destination"

    _copy_model_to_writable_destination(model_path, destination)

    assert (destination / "artifacts" / "nested" / "weights.txt").read_text() == "model weights"
    assert (destination / "requirements.txt").read_text() == "-r extra-requirements.txt"
    (destination / "requirements.txt").write_text("changed copy")
    assert (model_path / "requirements.txt").read_text() == "-r extra-requirements.txt"


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("dangling", [False, True])
def test_copy_model_to_writable_destination_replaces_symlinks(tmp_path, directory, dangling):
    model_path = tmp_path / "model"
    model_path.mkdir()
    source = model_path / "item"
    if directory:
        source.mkdir()
        (source / "data.txt").write_text("original")
    else:
        source.write_text("original")
    destination = tmp_path / "destination"
    destination.mkdir()
    target = destination / "item"
    target.symlink_to(tmp_path / "missing" if dangling else source, target_is_directory=directory)

    _copy_model_to_writable_destination(model_path, destination)

    assert not target.is_symlink()
    copied_file = target / "data.txt" if directory else target
    assert copied_file.read_text() == "original"
    copied_file.write_text("changed copy")
    assert (source / "data.txt" if directory else source).read_text() == "original"


def test_copy_model_to_writable_destination_keeps_root_writable(tmp_path):
    model_path = tmp_path / "model"
    artifacts = model_path / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "data.txt").write_text("model data")
    requirements = model_path / "requirements.txt"
    requirements.write_text("dependency")
    requirements.chmod(0o444)
    (artifacts / "data.txt").chmod(0o444)
    artifacts.chmod(0o555)
    model_path.chmod(0o555)
    destination = tmp_path / "destination"
    try:
        _copy_model_to_writable_destination(model_path, destination)
        (destination / "generated-requirements.txt").write_text("additional dependency")
        assert (destination / "requirements.txt").read_text() == "dependency"
        assert (destination / "artifacts" / "data.txt").read_text() == "model data"
        assert not (model_path / "generated-requirements.txt").exists()
    finally:
        for root in (model_path, destination):
            if root.exists():
                root.chmod(0o755)
                for path in root.rglob("*"):
                    path.chmod(0o755 if path.is_dir() else 0o644)


@pytest.mark.parametrize("env_manager", [em.UV, em.VIRTUALENV])
@pytest.mark.parametrize("successful_links", [0, 1, 2])
@pytest.mark.parametrize("install_fails", [False, True])
def test_create_virtualenv_copy_fallback(
    tmp_path, monkeypatch, env_manager, successful_links, install_fails
):
    model_path = tmp_path / "model"
    artifacts = model_path / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "data.txt").write_text("model data")
    (model_path / "requirements.txt").write_text("-r extra-requirements.txt")
    (model_path / "extra-requirements.txt").write_text("dependency")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    env_dir = tmp_path / "env"
    real_symlink = os.symlink
    attempts = 0
    staged_paths = []

    def restricted_symlink(src, dst):
        nonlocal attempts
        if attempts == successful_links:
            raise OSError("symlinks unavailable")
        attempts += 1
        real_symlink(src, dst)

    def run_command(cmd, **kwargs):
        if "cwd" not in kwargs:
            env_dir.mkdir()
            return
        staged = Path(kwargs["cwd"])
        staged_paths.append(staged)
        assert (staged / "artifacts" / "data.txt").read_text() == "model data"
        assert (staged / "requirements.txt").read_text() == "-r extra-requirements.txt"
        assert (staged / "extra-requirements.txt").read_text() == "dependency"
        assert all(not item.is_symlink() for item in staged.iterdir())
        (staged / "requirements.txt").write_text("changed copy")
        if install_fails:
            raise RuntimeError("installer failed")

    # Inject OS link failures and avoid launching environment installers in this filesystem test.
    monkeypatch.setattr("mlflow.utils.virtualenv.os.symlink", restricted_symlink)
    monkeypatch.setattr("mlflow.utils.virtualenv._install_python", lambda *args, **kwargs: "python")
    monkeypatch.setattr("mlflow.utils.virtualenv._exec_cmd", run_command)
    kwargs = {
        "local_model_path": model_path,
        "python_env": _PythonEnv(
            python=platform.python_version(), dependencies=["-r requirements.txt"]
        ),
        "env_dir": env_dir,
        "env_manager": env_manager,
    }
    if install_fails:
        with pytest.raises(RuntimeError, match="installer failed"):
            _create_virtualenv(**kwargs)
        assert not env_dir.exists()
    else:
        _create_virtualenv(**kwargs)
        assert env_dir.is_dir()

    assert staged_paths
    assert all(not staged.exists() for staged in staged_paths)
    assert (model_path / "requirements.txt").read_text() == "-r extra-requirements.txt"
    assert (artifacts / "data.txt").read_text() == "model data"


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
