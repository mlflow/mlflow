import os
import subprocess

import pytest

from mlflow.utils.uv_utils import export_uv_requirements, is_uv_available


@pytest.mark.skipif(not is_uv_available(), reason="Requires the real uv executable")
def test_explicit_dev_group_is_exported_without_including_it_by_default(tmp_path):
    dependency = tmp_path / "dev-marker"
    dependency.mkdir()
    (dependency / "pyproject.toml").write_text(
        '[project]\nname = "maintenance-dev-marker"\nversion = "0.0.1"\n', encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "uv-export-regression"\nversion = "0.0.1"\n'
        'requires-python = ">=3.11"\n'
        '[dependency-groups]\ndev = ["maintenance-dev-marker"]\n'
        '[tool.uv.sources]\nmaintenance-dev-marker = { path = "dev-marker" }\n',
        encoding="utf-8",
    )
    lock_env = os.environ.copy()
    lock_env.pop("UV_FROZEN", None)
    subprocess.run(
        ["uv", "lock", "--offline"],
        cwd=tmp_path,
        env=lock_env,
        check=True,
        capture_output=True,
        timeout=60,
    )
    default = export_uv_requirements(tmp_path)
    selected = export_uv_requirements(tmp_path, groups=["dev"])
    assert default == []
    assert selected is not None
    assert any("dev-marker" in requirement for requirement in selected)
