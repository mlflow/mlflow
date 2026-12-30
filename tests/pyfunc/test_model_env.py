import json
import os
import posixpath
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from unittest import mock

import pytest

from mlflow.exceptions import MlflowException
from mlflow.pyfunc import _prebuild_env_internal
from mlflow.pyfunc.dbconnect_artifact_cache import archive_directory, extract_archive_to_dir
from mlflow.utils.os import is_windows
from mlflow.utils.virtualenv import _normalize_env_symlinks

pytestmark = pytest.mark.skipif(
    is_windows(), reason="Databricks environment archives require POSIX"
)


def _assert_safe_symlinks(archive_path):
    with tarfile.open(archive_path) as archive:
        for member in archive.getmembers():
            assert not posixpath.isabs(member.name)
            assert ".." not in Path(member.name).parts
            if member.issym() or member.islnk():
                assert not posixpath.isabs(member.linkname)
                assert ".." not in Path(member.linkname).parts
                target = posixpath.normpath(
                    posixpath.join(posixpath.dirname(member.name), member.linkname)
                )
                assert target != ".."
                assert not target.startswith("../")


@pytest.mark.parametrize("env_manager", ["virtualenv", "uv"])
@pytest.mark.parametrize("bundled_python", [True, False])
def test_prebuild_env_normalizes_python_symlinks(
    tmp_path, monkeypatch, env_manager, bundled_python
):
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    monkeypatch.setattr("mlflow.pyfunc._PREBUILD_ENV_ROOT_LOCATION", str(build_dir))
    env_root = build_dir / "mlflow-test"
    python_relative_path = Path("virtualenv_envs/mlflow-test/bin/python")
    python_contents = b"bundled interpreter"

    def prepare_env(**kwargs):
        python_target = (
            env_root / "pyenv_root/versions/3.12.3/bin/python"
            if bundled_python
            else tmp_path / "system/bin/python3.12"
        )
        python_target.parent.mkdir(parents=True)
        python_target.write_bytes(python_contents)
        python_target.chmod(0o755)
        python_path = env_root / python_relative_path
        python_path.parent.mkdir(parents=True)
        python_path.symlink_to(python_target)
        (python_path.parent / "python3").symlink_to("python")
        cache_path = env_root / "pip_cache_pkgs"
        cache_path.mkdir()
        (cache_path / "cached-wheel").write_text("excluded")

    with mock.patch("mlflow.pyfunc.get_flavor_backend") as get_backend:
        get_backend.return_value.prepare_env.side_effect = prepare_env
        archive_path = _prebuild_env_internal("model", "mlflow-test", str(tmp_path), env_manager)

    assert not env_root.exists()
    if not bundled_python:
        shutil.rmtree(tmp_path / "system")
    _assert_safe_symlinks(archive_path)
    restored_dir = tmp_path / "restored"
    extract_archive_to_dir(archive_path, restored_dir)
    python_path = restored_dir / python_relative_path
    assert python_path.read_bytes() == python_contents
    assert os.access(python_path, os.X_OK)
    assert not python_path.is_symlink()
    assert (python_path.parent / "python3").is_symlink()
    assert (python_path.parent / "python3").readlink() == Path("python")
    assert (python_path.parent / "python3").read_bytes() == python_contents
    assert not (restored_dir / "pip_cache_pkgs").exists()


def test_normalize_env_directory_symlinks(tmp_path):
    env_root = tmp_path / "env"
    internal_dir = env_root / "lib"
    internal_dir.mkdir(parents=True)
    (internal_dir / "internal.py").write_text("internal")
    (env_root / "lib64").symlink_to(internal_dir, target_is_directory=True)
    external_dir = tmp_path / "external"
    external_dir.mkdir()
    (external_dir / "external.py").write_text("external")
    (external_dir / "alias.py").symlink_to(external_dir / "external.py")
    (env_root / "include").symlink_to(external_dir, target_is_directory=True)

    _normalize_env_symlinks(env_root)
    archive_path = archive_directory(env_root, tmp_path / "env.tar.gz")
    shutil.rmtree(env_root)
    shutil.rmtree(external_dir)
    _assert_safe_symlinks(archive_path)
    restored_dir = tmp_path / "restored"
    extract_archive_to_dir(archive_path, restored_dir)
    assert (restored_dir / "lib64/internal.py").read_text() == "internal"
    assert (restored_dir / "include/external.py").read_text() == "external"
    assert (restored_dir / "include/alias.py").read_text() == "external"
    assert (restored_dir / "lib64").is_symlink()
    assert not (restored_dir / "include").is_symlink()
    assert not (restored_dir / "include/alias.py").is_symlink()


def test_normalize_env_symlinks_materializes_parent_traversal_and_copies_libpython(tmp_path):
    env_root = tmp_path / "env"
    # Simulate a shared Python installation with libpython and internal `..` symlinks
    py_home = env_root / "pyenv_root/cpython-3.11"
    (py_home / "bin").mkdir(parents=True)
    py_bin = py_home / "bin/python3.11"
    py_bin.write_bytes(b"fake-python")
    py_bin.chmod(0o755)
    (py_home / "lib").mkdir()
    (py_home / "lib/libpython3.11.so.1.0").write_bytes(b"fake-libpython")
    (py_home / "lib/libpython3.11.so").symlink_to("libpython3.11.so.1.0")
    (py_home / "lib/libpython3.11.a").write_bytes(b"static-archive")
    # Same-directory absolute symlink -> should stay a relative symlink without `..`
    (env_root / "pyenv_root/cpython-3").symlink_to(py_home)
    # Relative `..` symlink (e.g. terminfo) -> must be materialized
    (py_home / "share/terminfo/a").mkdir(parents=True)
    (py_home / "share/terminfo/7").mkdir(parents=True)
    (py_home / "share/terminfo/a/att").write_text("terminfo")
    (py_home / "share/terminfo/7/730").symlink_to("../a/att")
    # Dangling `..` symlink -> must be removed rather than failing extraction
    (py_home / "share/terminfo/7/broken").symlink_to("../a/missing")

    venv = env_root / "virtualenv_envs/mlflow-test"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib").mkdir(parents=True)
    (venv / "bin/python").symlink_to(py_bin)
    (venv / "bin/python3").symlink_to("python")

    with mock.patch(
        "mlflow.utils.virtualenv._needs_python_shared_libs", return_value=True
    ) as needs_shared_libs:
        _normalize_env_symlinks(env_root)
    needs_shared_libs.assert_called_once_with(py_bin.resolve())

    archive_path = archive_directory(env_root, tmp_path / "env.tar.gz")
    shutil.rmtree(env_root)
    _assert_safe_symlinks(archive_path)

    restored = tmp_path / "restored"
    extract_archive_to_dir(archive_path, restored)
    restored_venv = restored / "virtualenv_envs/mlflow-test"
    assert not (restored_venv / "bin/python").is_symlink()
    assert (restored_venv / "bin/python3").is_symlink()
    assert (restored_venv / "lib/libpython3.11.so.1.0").read_bytes() == b"fake-libpython"
    assert (restored_venv / "lib/libpython3.11.so").is_symlink()
    assert (restored_venv / "lib/libpython3.11.so").readlink() == Path("libpython3.11.so.1.0")
    assert not (restored_venv / "lib/libpython3.11.a").exists()
    assert (restored / "pyenv_root/cpython-3").is_symlink()
    assert (restored / "pyenv_root/cpython-3").readlink() == Path("cpython-3.11")
    assert not (restored / "pyenv_root/cpython-3.11/share/terminfo/7/730").is_symlink()
    assert (restored / "pyenv_root/cpython-3.11/share/terminfo/7/730").read_text() == "terminfo"
    assert not (restored / "pyenv_root/cpython-3.11/share/terminfo/7/broken").exists()


def test_normalize_env_symlinks_copies_libpython_link_into_subdirectory(tmp_path):
    env_root = tmp_path / "env"
    py_home = env_root / "pyenv_root/cpython-3.11"
    (py_home / "bin").mkdir(parents=True)
    py_bin = py_home / "bin/python3.11"
    py_bin.write_bytes(b"fake-python")
    (py_home / "lib/x86_64-linux-gnu").mkdir(parents=True)
    (py_home / "lib/x86_64-linux-gnu/libpython3.11.so.1.0").write_bytes(b"fake-libpython")
    (py_home / "lib/libpython3.11.so").symlink_to("x86_64-linux-gnu/libpython3.11.so.1.0")
    venv = env_root / "virtualenv_envs/mlflow-test"
    (venv / "bin").mkdir(parents=True)
    (venv / "lib").mkdir()
    (venv / "bin/python").symlink_to(py_bin)

    with mock.patch(
        "mlflow.utils.virtualenv._needs_python_shared_libs", return_value=True
    ) as needs_shared_libs:
        _normalize_env_symlinks(env_root)
    needs_shared_libs.assert_called_once_with(py_bin.resolve())

    assert not (venv / "lib/libpython3.11.so").is_symlink()
    assert (venv / "lib/libpython3.11.so").read_bytes() == b"fake-libpython"


def test_normalize_env_symlinks_handles_nested_dangling_and_cyclic_dirs(tmp_path, monkeypatch):
    # copytree used to check relative links against the working directory
    monkeypatch.chdir(tmp_path)
    env_root = tmp_path / "env"
    (env_root / "src").mkdir(parents=True)
    (env_root / "src/good.txt").write_text("ok")
    (env_root / "src/alias.txt").symlink_to("good.txt")
    (env_root / "src/dead").symlink_to("missing")
    (env_root / "sub").mkdir()
    (env_root / "sub/linked").symlink_to("../src")

    _normalize_env_symlinks(env_root)
    assert not (env_root / "sub/linked").is_symlink()
    assert (env_root / "sub/linked/good.txt").read_text() == "ok"
    assert (env_root / "sub/linked/alias.txt").read_text() == "ok"
    assert not (env_root / "sub/linked/dead").exists()

    nested_cyclic_root = tmp_path / "nested_cyclic"
    (nested_cyclic_root / "src/child").mkdir(parents=True)
    (nested_cyclic_root / "src/child/back").symlink_to("..")
    (nested_cyclic_root / "sub").mkdir()
    (nested_cyclic_root / "sub/linked").symlink_to("../src")
    with pytest.raises(MlflowException, match="cyclic directory symlink"):
        _normalize_env_symlinks(nested_cyclic_root)

    # A nested link back to an ancestor of the copy destination would copy it into itself
    dst_cyclic_root = tmp_path / "dst_cyclic"
    (dst_cyclic_root / "sub").mkdir(parents=True)
    (tmp_path / "ext/child").mkdir(parents=True)
    (tmp_path / "ext/child/up").symlink_to(dst_cyclic_root / "sub")
    (dst_cyclic_root / "sub/linked").symlink_to(tmp_path / "ext")
    with pytest.raises(MlflowException, match="cyclic directory symlink"):
        _normalize_env_symlinks(dst_cyclic_root)

    cyclic_root = tmp_path / "cyclic"
    (cyclic_root / "a/b").mkdir(parents=True)
    (cyclic_root / "a/b/loop").symlink_to("..")
    with pytest.raises(MlflowException, match="cyclic directory symlink"):
        _normalize_env_symlinks(cyclic_root)


@pytest.mark.skipif(sys.platform != "linux", reason="Databricks prebuilt environments run on Linux")
@pytest.mark.parametrize("env_manager", ["virtualenv", "uv"])
@pytest.mark.parametrize("bundled_python", [True, False])
def test_prebuilt_env_python_runs(tmp_path, monkeypatch, env_manager, bundled_python):
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    monkeypatch.setattr("mlflow.pyfunc._PREBUILD_ENV_ROOT_LOCATION", str(build_dir))
    env_root = build_dir / "mlflow-test"
    env_dir = env_root / "virtualenv_envs/mlflow-test"

    def prepare_env(**kwargs):
        if env_manager == "virtualenv":
            subprocess.check_call([sys.executable, "-m", "venv", "--without-pip", str(env_dir)])
        else:
            subprocess.check_call([
                "uv",
                "venv",
                "--python",
                sys.executable,
                "--no-project",
                str(env_dir),
            ])
        python_path = env_dir / "bin/python"
        assert python_path.is_symlink()
        if bundled_python:
            python_target = env_root / "pyenv_root/versions/test/bin/python"
            python_target.parent.mkdir(parents=True)
            shutil.copy2(python_path.resolve(), python_target)
            python_path.unlink()
            python_path.symlink_to(python_target)
        assert python_path.resolve().is_relative_to(env_root) == bundled_python
        site_packages = subprocess.check_output(
            [str(python_path), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
        Path(site_packages, "model_dependency.py").write_text("def predict(x): return x * 2\n")

    with mock.patch("mlflow.pyfunc.get_flavor_backend") as get_backend:
        get_backend.return_value.prepare_env.side_effect = prepare_env
        archive_path = _prebuild_env_internal("model", "mlflow-test", str(tmp_path), env_manager)

    _assert_safe_symlinks(archive_path)
    restored_dir = tmp_path / "restored"
    extract_archive_to_dir(archive_path, restored_dir)
    python_path = restored_dir / "virtualenv_envs/mlflow-test/bin/python"
    assert python_path.resolve().is_relative_to(restored_dir)
    output = subprocess.check_output(
        [
            str(python_path),
            "-c",
            "import json, ssl, sqlite3, sys; import model_dependency; "
            "print(json.dumps({'prediction': model_dependency.predict(21), 'prefix': sys.prefix}))",
        ],
        text=True,
    )
    result = json.loads(output)
    assert result["prediction"] == 42
    assert Path(result["prefix"]) == python_path.parent.parent


def test_archive_directory_treats_option_like_filenames_as_data(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "regular.txt").write_text("regular")
    # A filename that GNU tar would interpret as a checkpoint-action option, running the
    # command after "exec=" (archiving runs with cwd=input_dir, so the marker would land
    # there), if entry names were not separated from options.
    injection = "--checkpoint-action=exec=touch marker"
    (input_dir / injection).write_text("")
    (input_dir / "--checkpoint=1").write_text("")

    archive_path = archive_directory(input_dir, tmp_path / "archive.tar.gz")

    assert not (input_dir / "marker").exists()
    with tarfile.open(archive_path) as archive:
        names = set(archive.getnames())
    assert "regular.txt" in names
    assert "--checkpoint=1" in names
    assert injection in names


def test_archive_directory_does_not_decode_escaped_filenames(tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    escaped = r"\056\056\057secret.txt"
    (input_dir / escaped).write_text("artifact")

    archive_path = archive_directory(input_dir, tmp_path / "archive.tar.gz")

    with tarfile.open(archive_path) as archive:
        assert archive.getnames() == [escaped]
        assert archive.extractfile(escaped).read() == b"artifact"
