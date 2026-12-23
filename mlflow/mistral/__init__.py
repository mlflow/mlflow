from mlflow.mistral.autolog import (
    async_patched_class_call,
    async_patched_stream_call,
    patched_class_call,
    patched_stream_call,
)
from mlflow.telemetry.events import AutologgingEvent
from mlflow.telemetry.track import _record_event
from mlflow.utils.autologging_utils import autologging_integration, safe_patch

FLAVOR_NAME = "mistral"


@autologging_integration(FLAVOR_NAME)
def autolog(
    log_traces: bool = True,
    disable: bool = False,
    silent: bool = False,
):
    """
    Enables (or disables) and configures autologging from Mistral AI to MLflow.
    Synchronous, asynchronous, and streaming calls to the Chat Completion, Agents Completion, and
    Fill-in-the-Middle (FIM) Completion APIs, and synchronous and asynchronous calls to the
    Embeddings API are supported.

    Args:
        log_traces: If ``True``, traces are logged for Mistral AI models.
            If ``False``, no traces are collected during inference. Default to ``True``.
        disable: If ``True``, disables the Mistral AI autologging. Default to ``False``.
        silent: If ``True``, suppress all event logs and warnings from MLflow during Mistral AI
            autologging. If ``False``, show all events and warnings.
    """
    try:  # mistralai >= 2.0
        from mistralai.client.agents import Agents
        from mistralai.client.chat import Chat
        from mistralai.client.embeddings import Embeddings
        from mistralai.client.fim import Fim
    except ImportError:  # mistralai < 2.0
        from mistralai.agents import Agents
        from mistralai.chat import Chat
        from mistralai.embeddings import Embeddings
        from mistralai.fim import Fim

    for cls in (Chat, Agents, Fim):
        safe_patch(FLAVOR_NAME, cls, "complete", patched_class_call)
        safe_patch(FLAVOR_NAME, cls, "complete_async", async_patched_class_call)
        safe_patch(FLAVOR_NAME, cls, "stream", patched_stream_call)
        safe_patch(FLAVOR_NAME, cls, "stream_async", async_patched_stream_call)

    safe_patch(FLAVOR_NAME, Embeddings, "create", patched_class_call)
    safe_patch(FLAVOR_NAME, Embeddings, "create_async", async_patched_class_call)

    _record_event(
        AutologgingEvent, {"flavor": FLAVOR_NAME, "log_traces": log_traces, "disable": disable}
    )
