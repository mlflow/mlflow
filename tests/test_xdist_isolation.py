import os
from pathlib import Path

import pytest

from tests import conftest


@pytest.mark.parametrize("worker", ["gw0", "gw1"])
def test_worker_environment_roots_are_session_unique_and_cleaned_up(tmp_path, monkeypatch, worker):
    monkeypatch.setenv("PYTEST_XDIST_WORKER", worker)
    variables = ["MLFLOW_ENV_ROOT", "CONDA_ENVS_PATH", "CONDA_PKGS_DIRS"]
    for variable in variables:
        monkeypatch.setenv(variable, str(tmp_path / "inherited"))
    monkeypatch.setenv("CONDA_REGISTER_ENVS", "true")
    monkeypatch.setattr(conftest, "_profile_tests", conftest._profile_tests)
    config_file = tmp_path / "pytest.ini"
    config_file.write_text("[pytest]\n")
    configs = []
    roots = []
    try:
        for _ in range(2):
            config = pytest.Config.fromdictargs(
                {"profile": None}, ["-c", str(config_file), str(tmp_path)]
            )
            config.pluginmanager.register(conftest)
            configs.append(config)
            conftest.pytest_configure(config)
            paths = [Path(os.environ[variable]) for variable in variables]
            root = paths[0].parent
            assert [path.name for path in paths] == ["envs", "conda_envs", "conda_pkgs"]
            assert all(path.parent == root for path in paths)
            assert root.is_dir()
            assert root != tmp_path
            assert os.environ["CONDA_REGISTER_ENVS"] == "false"
            (root / "active-environment").touch()
            roots.append(root)

        assert roots[0] != roots[1]
        configs[0]._ensure_unconfigure()
        assert not roots[0].exists()
        assert (roots[1] / "active-environment").exists()
    finally:
        for config in configs:
            config._ensure_unconfigure()
    assert all(not root.exists() for root in roots)
