import os
import subprocess
import sys
import uuid

import pytest

import mlflow
from mlflow.tracking._tracking_service.client import TrackingServiceClient
from mlflow.version import IS_TRACING_SDK_ONLY

pytestmark = pytest.mark.skipif(
    not IS_TRACING_SDK_ONLY, reason="Requires the installed mlflow-tracing wheel"
)

_TRACING_WHEEL_CHECKS = """
from importlib.metadata import PackageNotFoundError, distribution

from mlflow.version import IS_TRACING_SDK_ONLY

assert IS_TRACING_SDK_ONLY
distribution("mlflow-tracing")
for package in ("mlflow", "mlflow-skinny"):
    try:
        distribution(package)
    except PackageNotFoundError:
        pass
    else:
        raise AssertionError(f"Unexpected installed distribution: {package}")
"""


def _run_tracing_wheel(code, tmp_path, experiment_env, *args):
    env = dict(os.environ)
    for name in ("MLFLOW_EXPERIMENT_ID", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_TRACING_DESTINATION"):
        env.pop(name, None)
    env.update(experiment_env)
    env["MLFLOW_TRACKING_URI"] = mlflow.get_tracking_uri()
    result = subprocess.run(
        # Isolated mode prevents the source checkout on PYTHONPATH from masking the wheel.
        [sys.executable, "-I", "-c", _TRACING_WHEEL_CHECKS + code, *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "configuration",
    [
        "id",
        "name",
        "new_name",
        "matching",
        "destination",
        "span_destination",
        "environment_destination",
    ],
)
def test_tracing_wheel_experiment_destination(configuration, tmp_path):
    client = TrackingServiceClient(mlflow.get_tracking_uri())
    experiment_name = f"tracing-wheel-{uuid.uuid4().hex}"
    experiment_id = "" if configuration == "new_name" else client.create_experiment(experiment_name)
    if configuration == "id":
        experiment_env = {"MLFLOW_EXPERIMENT_ID": experiment_id}
    elif configuration in ("name", "new_name"):
        experiment_env = {"MLFLOW_EXPERIMENT_NAME": experiment_name}
    elif configuration == "matching":
        experiment_env = {
            "MLFLOW_EXPERIMENT_ID": experiment_id,
            "MLFLOW_EXPERIMENT_NAME": experiment_name,
        }
    else:
        experiment_env = {
            "MLFLOW_EXPERIMENT_ID": "999999999999999999",
            "MLFLOW_EXPERIMENT_NAME": f"unused-{uuid.uuid4().hex}",
        }
        if configuration == "environment_destination":
            experiment_env["MLFLOW_TRACING_DESTINATION"] = experiment_id

    trace_id_path = tmp_path / "trace_id"
    _run_tracing_wheel(
        """
import sys
from pathlib import Path

import mlflow
from mlflow.entities.trace_location import MlflowExperimentLocation

configuration, experiment_id, trace_id_path = sys.argv[1:]
destination = MlflowExperimentLocation(experiment_id) if experiment_id else None
if configuration == "destination":
    mlflow.tracing.set_destination(destination)

with mlflow.start_span(
    "tracing-wheel",
    trace_destination=destination if configuration == "span_destination" else None,
) as span:
    span.set_inputs({"value": 2})
    span.set_outputs({"value": 3})

trace_id = mlflow.get_last_active_trace_id()
assert trace_id is not None
Path(trace_id_path).write_text(trace_id)
mlflow.flush_trace_async_logging()
""",
        tmp_path,
        experiment_env,
        configuration,
        experiment_id,
        str(trace_id_path),
    )

    experiment = client.get_experiment_by_name(experiment_name)
    assert experiment is not None
    trace = mlflow.get_trace(trace_id_path.read_text())
    assert trace is not None
    assert trace.info.experiment_id == experiment.experiment_id
    assert len(trace.data.spans) == 1
    assert trace.data.spans[0].name == "tracing-wheel"
    assert trace.data.spans[0].inputs == {"value": 2}
    assert trace.data.spans[0].outputs == {"value": 3}
    if configuration in ("destination", "span_destination", "environment_destination"):
        assert client.get_experiment_by_name(experiment_env["MLFLOW_EXPERIMENT_NAME"]) is None


@pytest.mark.parametrize("configuration", ["missing_id", "mismatched_name_and_id"])
def test_tracing_wheel_invalid_experiment_env(configuration, tmp_path):
    experiment_env = {"MLFLOW_EXPERIMENT_ID": "999999999999999999"}
    if configuration == "mismatched_name_and_id":
        client = TrackingServiceClient(mlflow.get_tracking_uri())
        experiment_name = f"tracing-wheel-{uuid.uuid4().hex}"
        client.create_experiment(experiment_name)
        experiment_env["MLFLOW_EXPERIMENT_NAME"] = experiment_name
        expected_message = "does not match the experiment id"
    else:
        expected_message = "does not exist in the tracking server"

    _run_tracing_wheel(
        """
import sys

from mlflow.exceptions import MlflowException
from mlflow.tracking.fluent import _get_experiment_id_from_env

try:
    _get_experiment_id_from_env()
except MlflowException as exc:
    assert exc.error_code == "INVALID_PARAMETER_VALUE"
    assert sys.argv[1] in str(exc)
else:
    raise AssertionError("Invalid experiment environment was accepted")
""",
        tmp_path,
        experiment_env,
        expected_message,
    )
