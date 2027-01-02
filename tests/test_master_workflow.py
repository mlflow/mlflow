import subprocess
from pathlib import Path

import pytest
import yaml

_WORKFLOW = Path(__file__).parents[1] / ".github" / "workflows" / "master.yml"


@pytest.mark.parametrize(
    ("parallel_exit", "docker_exit", "expected_exit"),
    [(0, 0, 0), (1, 0, 1), (0, 2, 2), (1, 2, 2)],
)
def test_pyfunc_runs_docker_tests_after_parallel_failures(
    parallel_exit, docker_exit, expected_exit
):
    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["pyfunc"]["steps"]
    script = next(step["run"] for step in steps if step.get("name") == "Run tests")
    # Replace only the test runner: execute the workflow's real shell control flow locally.
    runner = """
uv() {
  case "$*" in
    *--ignore*) echo parallel; return "$PARALLEL_EXIT" ;;
    *tests/pyfunc/docker*) echo docker; return "$DOCKER_EXIT" ;;
    *) echo parallel; return "$PARALLEL_EXIT" ;;
  esac
}
"""
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", runner + script],
        env={
            "SPLITS": "4",
            "GROUP": "1",
            "PARALLEL_EXIT": str(parallel_exit),
            "DOCKER_EXIT": str(docker_exit),
        },
        capture_output=True,
        text=True,
    )
    assert result.stdout.splitlines() == ["parallel", "docker"]
    assert result.returncode == expected_exit, result.stderr


def test_spark_connect_tests_run_in_one_named_step():
    steps = yaml.safe_load(_WORKFLOW.read_text())["jobs"]["pyfunc"]["steps"]
    step = next(step for step in steps if step.get("name") == "Run Spark Connect tests")
    assert step["if"] == "matrix.group == 1"
    assert step["run"].strip() == "uv run --no-sync pytest tests/pyfunc/test_spark_connect.py"
