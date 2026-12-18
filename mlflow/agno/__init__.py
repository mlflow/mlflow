from mlflow.telemetry.events import AutologgingEvent
from mlflow.telemetry.track import _record_event
from mlflow.utils.annotations import experimental as experimental
from mlflow.utils.autologging_utils import autologging_integration

FLAVOR_NAME = "agno"


def autolog(*, log_traces: bool = True, disable: bool = False, silent: bool = False) -> None:
    """
    Enables (or disables) and configures autologging from Agno to MLflow.

    Uses OpenTelemetry instrumentation via OpenInference.

    Args:
        log_traces: If ``True``, traces are logged for Agno Agents.
        disable: If ``True``, disables Agno autologging.
        silent: If ``True``, suppresses all MLflow event logs and warnings.
    """
    from mlflow.agno._otel import _setup_otel_instrumentation, _uninstrument_otel

    # The integration decorator skips the wrapped function when disabled, so cleanup must
    # run outside the decorated function.
    _autolog(log_traces=log_traces, disable=disable, silent=silent)

    if disable or not log_traces:
        _uninstrument_otel()
    else:
        _setup_otel_instrumentation()

    _record_event(
        AutologgingEvent, {"flavor": FLAVOR_NAME, "log_traces": log_traces, "disable": disable}
    )


# This is required by mlflow.autolog()
autolog.integration_name = FLAVOR_NAME


@autologging_integration(FLAVOR_NAME)
def _autolog(
    log_traces: bool,
    disable: bool = False,
    silent: bool = False,
):
    pass
