import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_guardrail_edits_survive_endpoint_refresh(tmp_path):
    """Run the React regression with the frontend's configured Jest environment."""
    frontend = Path(__file__).resolve().parents[2] / "mlflow/server/js"
    craco = frontend / "node_modules/@craco/craco/bin/craco.js"
    node = shutil.which("node")
    if node is None or not craco.is_file():
        pytest.skip("Node.js and the MLflow frontend dependencies are required")

    result = subprocess.run(
        [
            node,
            str(craco),
            "test",
            "--env=jsdom",
            "--watchAll=false",
            "--watchman=false",
            "--runInBand",
            "--cacheDirectory",
            str(tmp_path / "jest-cache"),
            "--runTestsByPath",
            "src/gateway/components/guardrails/GuardrailDetailModal.test.tsx",
        ],
        cwd=frontend,
        env={**os.environ, "CI": "true"},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr
