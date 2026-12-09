import inspect
from typing import Any

from fastapi import FastAPI


def fastapi_telemetry_kwargs(**flags: bool) -> dict[str, Any]:
    """
    Build keyword arguments for ``FastAPI(...)`` that configure its native telemetry
    (FastAPI >= 0.142). Returns an empty dict on FastAPI versions without ``telemetry``.

    MLflow servers pass ``logs=False`` because FastAPI's native log telemetry calls
    ``opentelemetry._logs.get_logger`` with positional arguments, which opentelemetry-api
    1.46.0 rejects, failing every request.
    https://github.com/open-telemetry/opentelemetry-python/issues/6017
    """
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        return {"telemetry": flags}
    return {}
