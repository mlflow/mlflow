import json
import logging
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import mlflow
from mlflow.client import MlflowClient
from mlflow.entities._job import Job
from mlflow.entities._job_status import JobStatus
from mlflow.entities.run import Run
from mlflow.entities.run_status import RunStatus
from mlflow.entities.run_tag import RunTag
from mlflow.entities.view_type import ViewType
from mlflow.environment_variables import (
    _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN,
    MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS,
    MLFLOW_SERVER_SCHEDULED_ISSUE_DETECTION_MAX_WORKERS,
)
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import (
    MAX_SCHEDULED_SESSION_SAMPLE_SIZE,
    CheckpointTrace,
    SampleWindow,
    advance_checkpoint,
    read_detection_checkpoint,
    write_detection_checkpoint,
)
from mlflow.genai.discovery.constants import (
    DEFAULT_MODEL,
    INVOKE_ISSUE_DETECTION_JOB_NAME,
    SCHEDULED_ISSUE_DETECTION_JOB_NAME,
)
from mlflow.genai.discovery.entities import DiscoverIssuesResult
from mlflow.genai.discovery.pipeline import discover_issues
from mlflow.genai.discovery.sampling import sample_traces
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs import job
from mlflow.server.jobs.utils import MLFLOW_SERVER_JOB_ID_ENV_VAR
from mlflow.store.tracking import MAX_TRACE_LINKS_PER_REQUEST
from mlflow.store.tracking.sqlalchemy_store import SqlAlchemyStore
from mlflow.utils.credentials import read_mlflow_creds
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_JOB_ID,
    MLFLOW_ISSUE_DETECTION_TRIGGER,
    MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
    MLFLOW_ISSUE_DETECTION_WINDOW_END,
    MLFLOW_ISSUE_DETECTION_WINDOW_START,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)
from mlflow.utils.providers import _CORE_PROVIDER_ENV_VARS, provider_credential_env_vars
from mlflow.utils.validation import MAX_TAG_VAL_LENGTH, _validate_gateway_region_keys
from mlflow.utils.workspace_context import ServerWorkspaceContext, get_request_workspace
from mlflow.webhooks.issue_detection import (
    deliver_issue_detection_run_completed_webhook,
    issue_detection_run_completed_payload,
)

_logger = logging.getLogger(__name__)

_COMPLETED_ISSUES_KEY = "issue_detection_completed_issues"
_COMPLETED_ISSUES_TAG = "mlflow.issueDetection.completedIssues"
_COMPLETED_WEBHOOK_TAG = "mlflow.issueDetection.completionWebhookDispatched"
_notification_lock = threading.Lock()
_pending_completion_notifications: dict[tuple[str, str | None, str], list[Future[None]] | None] = {}

# Variables beyond ``_CORE_PROVIDER_ENV_VARS`` that LiteLLM, or the SDK it calls, reads a
# provider's credential or account from. A job that runs on a stored secret has these removed, so
# the server's own values can't be used in place of, or alongside, the secret's.
_INHERITED_CREDENTIAL_ENV_VARS = {
    # LiteLLM falls back to ``ANTHROPIC_AUTH_TOKEN`` when no API key is set.
    "anthropic": ["ANTHROPIC_AUTH_TOKEN"],
    # LiteLLM reads ``AZURE_OPENAI_API_KEY`` ahead of ``AZURE_API_KEY``, and falls back to
    # ``AZURE_AD_TOKEN`` when no key is set. When LiteLLM passes no credential at all, the OpenAI
    # SDK's Azure client reads ``AZURE_OPENAI_AD_TOKEN``, and it also sends ``OPENAI_ORG_ID`` and
    # ``OPENAI_PROJECT_ID`` as headers. LiteLLM also builds a username/password Entra token
    # provider from ``AZURE_USERNAME`` and ``AZURE_PASSWORD`` even when ``api_key`` is set, which
    # makes the OpenAI SDK send a server Entra bearer token to the secret's host.
    "azure": [
        "AZURE_OPENAI_API_KEY",
        "AZURE_AD_TOKEN",
        "AZURE_OPENAI_AD_TOKEN",
        "AZURE_USERNAME",
        "AZURE_PASSWORD",
        "OPENAI_ORG_ID",
        "OPENAI_PROJECT_ID",
    ],
    # botocore reads ``AWS_SECURITY_TOKEN`` ahead of ``AWS_SESSION_TOKEN``, and LiteLLM prefers
    # ``AWS_BEARER_TOKEN_BEDROCK`` over SigV4 keys. LiteLLM also tries web identity, role
    # assumption and a named profile ahead of explicit access keys.
    "bedrock": [
        "AWS_SECURITY_TOKEN",
        "AWS_BEARER_TOKEN_BEDROCK",
        "AWS_PROFILE_NAME",
        "AWS_ROLE_NAME",
        "AWS_WEB_IDENTITY_TOKEN",
        "AWS_SESSION_NAME",
        "AWS_EXTERNAL_ID",
    ],
    # LiteLLM's Gemini route reads ``GOOGLE_API_KEY`` ahead of ``GEMINI_API_KEY``.
    "gemini": ["GOOGLE_API_KEY"],
    # LiteLLM's Mistral route reads ``MISTRAL_AZURE_API_KEY`` ahead of ``MISTRAL_API_KEY``.
    "mistral": ["MISTRAL_AZURE_API_KEY"],
    # The organization and project LiteLLM and the OpenAI SDK send with the key.
    "openai": ["OPENAI_ORGANIZATION", "OPENAI_ORG_ID", "OPENAI_PROJECT", "OPENAI_PROJECT_ID"],
    # LiteLLM's OpenRouter route falls back to ``OR_API_KEY``.
    "openrouter": ["OR_API_KEY"],
    # LiteLLM's Together route reads ``TOGETHER_API_KEY`` and ``TOGETHER_AI_API_KEY`` ahead of
    # ``TOGETHERAI_API_KEY``, and also falls back to ``TOGETHER_AI_TOKEN``.
    "togetherai": ["TOGETHER_API_KEY", "TOGETHER_AI_API_KEY", "TOGETHER_AI_TOKEN"],
}

# Credential variables a secret may leave out, such as the session token of long-lived AWS keys.
_OPTIONAL_CREDENTIAL_ENV_VARS = {"AWS_SESSION_TOKEN"}

# Bedrock auth modes in which the secret names no credential of its own: the job runs on the
# server's AWS identity, optionally assuming a role from it, as the gateway does.
_BEDROCK_AMBIENT_AUTH_MODES = {"iam_role", "default_chain"}
_BEDROCK_AMBIENT_ENV_VARS = {
    "aws_role_name": "AWS_ROLE_NAME",
    "aws_session_name": "AWS_SESSION_NAME",
    "aws_region_name": "AWS_REGION_NAME",
}


def _non_empty_str(mapping: dict[str, Any], key: str) -> str | None:
    value = mapping.get(key)
    if isinstance(value, str) and value.strip():
        return value
    return None


def _bedrock_auth_mode(secret_dict: dict[str, Any]) -> str:
    if auth_mode := _non_empty_str(secret_dict, "auth_mode"):
        return auth_mode
    # Secrets saved without an ``auth_mode`` default to the bearer token, as in the gateway,
    # unless they hold access keys.
    if _non_empty_str(secret_dict, "aws_access_key_id") or _non_empty_str(
        secret_dict, "aws_secret_access_key"
    ):
        return "access_keys"
    return "api_key"


def _fetch_provider_credentials(
    store: SqlAlchemyStore, provider: str, secret_id: str
) -> dict[str, str | None]:
    """
    Retrieve and extract provider credentials from secret.

    The result is the job's ``extra_envs``: a ``None`` value removes that variable from the job's
    environment.

    Args:
        provider: The provider name (e.g., "openai", "anthropic").
        secret_id: The ID of the secret containing the credentials.
    """
    env_var_config = _CORE_PROVIDER_ENV_VARS.get(provider.lower())
    if env_var_config is None:
        raise MlflowException(
            f"Unknown provider '{provider}'. "
            f"Supported providers: {', '.join(_CORE_PROVIDER_ENV_VARS.keys())}. "
            "To use other providers, create an AI Gateway endpoint instead."
        )

    secret_info = store.get_secret_info(secret_id=secret_id)
    # A key saved for one provider is not sent to another provider's API. Checked before the
    # secret is decrypted. A secret saved without a provider is taken for any.
    if secret_info.provider and secret_info.provider.lower() != provider.lower():
        raise MlflowException.invalid_parameter_value(
            f"The stored secret is for provider '{secret_info.provider}', not '{provider}'. "
            f"Use a secret saved for '{provider}'."
        )
    secret_value = store._get_decrypted_secret(secret_id)
    auth_config = secret_info.auth_config or {}
    secret_dict = secret_value | auth_config
    credentials: dict[str, str | None] = {}
    if isinstance(env_var_config, dict):
        for secret_key, env_var_name in env_var_config.items():
            if value := _non_empty_str(secret_dict, secret_key):
                credentials[env_var_name] = value
    else:
        if api_key := _non_empty_str(secret_dict, "api_key"):
            credentials[env_var_config] = api_key

    provider_name = provider.lower()
    credential_env_vars = provider_credential_env_vars(provider_name) or []
    required_env_vars = credential_env_vars
    inherited_env_vars = _INHERITED_CREDENTIAL_ENV_VARS.get(provider_name, [])
    if provider_name == "bedrock":
        aws_region = _non_empty_str(secret_dict, "aws_region_name")
        if aws_region is not None:
            # LiteLLM interpolates AWS_REGION_NAME into the Bedrock endpoint hostname, so enforce
            # the same bare-region format as gateway secret creation for pre-existing secrets too.
            _validate_gateway_region_keys(
                {"aws_region_name": aws_region},
                "secret",
                show_value="aws_region_name" in auth_config,
            )
        auth_mode = _bedrock_auth_mode(secret_dict)
        if auth_mode in _BEDROCK_AMBIENT_AUTH_MODES:
            # The user chose the server's own AWS identity, so it is left in place.
            credentials = {
                env_var_name: value
                for secret_key, env_var_name in _BEDROCK_AMBIENT_ENV_VARS.items()
                if (value := _non_empty_str(secret_dict, secret_key))
            }
            if auth_mode == "iam_role" and not credentials.get("AWS_ROLE_NAME"):
                raise MlflowException.invalid_parameter_value(
                    f"The stored secret for provider '{provider}' is missing its credential "
                    "(AWS_ROLE_NAME). Save the credential in the secret, or run without a secret "
                    "to use the MLflow server's own credential."
                )
            if auth_mode == "iam_role" or "AWS_ROLE_NAME" in credentials:
                # A server bearer token would bypass SigV4 and the role assumption, and a server
                # external ID would be sent with the secret's AssumeRole call.
                credentials |= {
                    "AWS_BEARER_TOKEN_BEDROCK": None,
                    "AWS_EXTERNAL_ID": None,
                }
            return credentials
        if auth_mode == "api_key":
            credentials = {}
            if api_key := _non_empty_str(secret_dict, "api_key"):
                credentials["AWS_BEARER_TOKEN_BEDROCK"] = api_key
            # LiteLLM sends the bearer token ahead of SigV4, so the server's AWS access keys and
            # session tokens stay in place for boto3 artifact and trace access.
            required_env_vars = ["AWS_BEARER_TOKEN_BEDROCK"]
            credential_env_vars = []
            inherited_env_vars = [v for v in inherited_env_vars if v != "AWS_SECURITY_TOKEN"]
        if aws_region is not None:
            credentials["AWS_REGION_NAME"] = aws_region
    # Refused here rather than in the job so the request, or the scheduled occurrence, fails
    # instead of starting a run that can only fail. Checking at use also covers secrets saved
    # before this check existed. Without its key, a client could also fall back to the server's
    # own identity: LiteLLM's Azure route to the Microsoft Entra ID identity in ``AZURE_TENANT_ID``
    # and the like, and botocore to ``AWS_PROFILE`` or instance metadata.
    if missing := [
        env_var_name
        for env_var_name in required_env_vars
        if env_var_name not in _OPTIONAL_CREDENTIAL_ENV_VARS and not credentials.get(env_var_name)
    ]:
        raise MlflowException.invalid_parameter_value(
            f"The stored secret for provider '{provider}' is missing its credential "
            f"({', '.join(missing)}). Save the credential in the secret, or run without a secret "
            "to use the MLflow server's own credential."
        )

    # LiteLLM reads ``OPENAI_BASE_URL`` ahead of ``OPENAI_API_BASE``, so a server that sets it
    # would otherwise override the secret's destination.
    if provider_name == "openai" and (api_base := credentials.get("OPENAI_API_BASE")):
        credentials["OPENAI_BASE_URL"] = api_base

    # The job's environment starts from the server's own ``os.environ``, so a credential variable
    # the secret omits would otherwise be inherited from the server. A secret that supplies a
    # destination (``api_base``) but only part of its credential would then send the server's
    # own credential there. Remove every such variable rather than blanking it: some clients
    # prefer an empty value to a key the secret does supply, for example the OpenAI SDK sends an
    # empty ``AZURE_OPENAI_AD_TOKEN`` as a bearer token instead of the ``api-key`` header.
    for env_var_name in [*credential_env_vars, *inherited_env_vars]:
        credentials.setdefault(env_var_name, None)

    return credentials


def _newest_trace_matching(experiment_id: str, filter_string: str) -> CheckpointTrace | None:
    """
    The newest trace matching ``filter_string``, or ``None`` when nothing matches.

    This is what the watermark advances to, so it is read directly rather than taken from the
    sample: the sample is random and drops whole sessions, and a watermark taken from it would
    leave the traces it skipped to be re-covered by the next occurrence.
    """
    traces = mlflow.search_traces(
        experiment_ids=[experiment_id],
        filter_string=filter_string,
        order_by=["timestamp_ms DESC"],
        max_results=1,
        return_type="list",
    )
    if not traces:
        return None
    return CheckpointTrace(trace_id=traces[0].info.trace_id, time_ms=traces[0].info.request_time)


def _uses_backend_store() -> bool:
    """Whether this process writes detection runs directly to the server's backend store."""
    return bool(os.environ.get(BACKEND_STORE_URI_ENV_VAR))


def _experiment_name(client: MlflowClient, experiment_id: str) -> str | None:
    try:
        return client.get_experiment(experiment_id).name
    except Exception:
        _logger.debug("Could not read the name of experiment %s", experiment_id, exc_info=True)
        return None


def _read_completed_issue_details(tags: dict[str, str]) -> dict[str, Any] | None:
    try:
        count = int(tags.get(_COMPLETED_ISSUES_TAG, "0"))
        if not count:
            return None
        details = json.loads("".join(tags[f"{_COMPLETED_ISSUES_TAG}.{i}"] for i in range(count)))
        return {key: details[key] for key in ("new_issues", "updated_issues")}
    except (KeyError, TypeError, ValueError):
        _logger.warning("Could not read persisted webhook issue summaries", exc_info=True)
        return None


def _complete_notification(
    client: MlflowClient, run_id: str, key: tuple[str, str | None, str]
) -> bool:
    with _notification_lock:
        futures = _pending_completion_notifications.get(key)
        if futures is None or any(not future.done() for future in futures):
            return False
        if any(future.cancelled() or future.exception() is not None for future in futures):
            del _pending_completion_notifications[key]
            return False
        try:
            with ServerWorkspaceContext(key[1]):
                client.set_tag(run_id, _COMPLETED_WEBHOOK_TAG, "true", synchronous=True)
        except Exception:
            # Retain completed futures so retrying the receipt does not repeat delivery.
            _logger.warning("Could not record webhook dispatch for run %s", run_id, exc_info=True)
            return False
        del _pending_completion_notifications[key]
        return True


def _run_needs_completion_notification(run: Run) -> bool:
    return run.info.status in ("FINISHED", "FAILED") and (
        run.data.tags.get(_COMPLETED_WEBHOOK_TAG) != "true"
    )


def _notify_run_completed(
    client: MlflowClient,
    run_id: str,
    result: DiscoverIssuesResult | None = None,
    *,
    wait: bool = True,
    issue_details: dict[str, Any] | None = None,
) -> bool:
    """
    Fire ``issue_detection_run.completed`` for a detection run that has just ended.

    Never raises: it runs after the run has ended, on the failure path too, where an error here
    would replace the one that failed the run or fail a run that finished.

    Args:
        client: The client the run was written with.
        run_id: The detection run, already terminated.
        result: What the run found, when it analyzed traces.
        wait: Block until delivery finishes. Request handlers and server runners enqueue delivery.
        issue_details: Issue summaries saved by the worker before it stopped.

    Returns:
        Whether no notification remains pending. A dispatch receipt records completed delivery
        attempts, including their configured retries, rather than successful HTTP responses.
    """
    # The runner delivers after the subprocess has stopped, outside its cancel/timeout budget.
    if not _uses_backend_store() or os.environ.get(MLFLOW_SERVER_JOB_ID_ENV_VAR):
        return False
    key = (os.environ[BACKEND_STORE_URI_ENV_VAR], get_request_workspace(), run_id)
    with _notification_lock:
        pending = key in _pending_completion_notifications
        if not pending:
            _pending_completion_notifications[key] = None
    if pending:
        return _complete_notification(client, run_id, key)
    try:
        run = client.get_run(run_id)
        if run.data.tags.get(_COMPLETED_WEBHOOK_TAG) == "true":
            with _notification_lock:
                del _pending_completion_notifications[key]
            return True
        payload = issue_detection_run_completed_payload(
            run,
            experiment_name=_experiment_name(client, run.info.experiment_id),
            issues=result.issues if result else [],
            new_issue_ids=result.new_issue_ids if result else [],
        )
        if payload is None:
            with _notification_lock:
                del _pending_completion_notifications[key]
            return True
        issue_details = _read_completed_issue_details(run.data.tags) or issue_details
        if issue_details and payload["outcome"] == "COMPLETED":
            for field in ("new_issues", "updated_issues"):
                payload[field] = issue_details[field]
        futures = deliver_issue_detection_run_completed_webhook(payload, wait=wait)
        if futures is None:
            with _notification_lock:
                del _pending_completion_notifications[key]
            return False
        with _notification_lock:
            _pending_completion_notifications[key] = futures
        if wait or all(future.done() for future in futures):
            return _complete_notification(client, run_id, key)
        for future in futures:
            future.add_done_callback(lambda _: _complete_notification(client, run_id, key))
        return False
    except Exception:
        with _notification_lock:
            _pending_completion_notifications.pop(key, None)
        _logger.warning(
            "Could not send the issue_detection_run.completed webhook for run %s",
            run_id,
            exc_info=True,
        )
        return False


def _detect_issues_into_run(
    client: MlflowClient,
    experiment_id: str,
    trace_ids: list[str],
    categories: list[str],
    run_id: str,
    model: str | None,
    instructions: str | None = None,
    *,
    on_success: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """
    Link the traces to the run, analyze them, and finish the run either way.

    Shared by the manual and the scheduled path so both record a detection run the same way; they
    differ only in how they arrived at ``trace_ids``.
    """
    try:
        # Cannot link more than MAX_TRACE_LINKS_PER_REQUEST traces to a run in a single request
        for i in range(0, len(trace_ids), MAX_TRACE_LINKS_PER_REQUEST):
            batch = trace_ids[i : i + MAX_TRACE_LINKS_PER_REQUEST]
            client.link_traces_to_run(batch, run_id)
        traces = client._tracing_client.batch_get_traces(trace_ids)
        result = discover_issues(
            experiment_id=experiment_id,
            traces=traces,
            model=model,
            run_id=run_id,
            categories=categories,
            instructions=instructions,
            _finish_run=False,
        )
        client.set_tag(run_id, "total_cost_usd", result.total_cost_usd)
        # How many traces the model was actually shown, which the sampler caps below the number
        # submitted: the ``total_traces`` tag counts what was
        # handed in, so a run given 200 sessionless traces carries 200 there and 100 here.
        client.set_tag(run_id, "total_traces_analyzed", result.total_traces_analyzed)
        if os.environ.get(MLFLOW_SERVER_JOB_ID_ENV_VAR):
            try:
                payload = issue_detection_run_completed_payload(
                    client.get_run(run_id),
                    experiment_name=None,
                    issues=result.issues,
                    new_issue_ids=result.new_issue_ids,
                )
                if payload is not None:
                    details = json.dumps({
                        "new_issues": payload["new_issues"],
                        "updated_issues": payload["updated_issues"],
                    })
                    chunks = [
                        details[i : i + MAX_TAG_VAL_LENGTH]
                        for i in range(0, len(details), MAX_TAG_VAL_LENGTH)
                    ]
                    # Run tags remain writable after the job row has been canceled.
                    client.log_batch(
                        run_id,
                        tags=[RunTag(_COMPLETED_ISSUES_TAG, str(len(chunks)))]
                        + [
                            RunTag(f"{_COMPLETED_ISSUES_TAG}.{i}", chunk)
                            for i, chunk in enumerate(chunks)
                        ],
                        synchronous=True,
                    )
            except Exception:
                _logger.warning("Could not save webhook issue summaries for run %s", run_id)
        if on_success is not None:
            on_success()
        client.set_terminated(run_id, RunStatus.to_string(RunStatus.FINISHED))
    except Exception as error:
        _record_failure(client, run_id, error)
        raise
    _notify_run_completed(client, run_id, result)
    return {
        "summary": result.summary,
        "issues": len(result.issues),
        "new_issue_count": result.new_issue_count,
        "total_traces_analyzed": result.total_traces_analyzed,
        "total_cost_usd": result.total_cost_usd,
    }


def _record_failure(
    client: MlflowClient,
    run_id: str,
    error: BaseException,
    *,
    wait_for_webhooks: bool = True,
) -> bool:
    """
    Finish a detection run as FAILED, with why, and announce it.

    Args:
        client: The client the run was written with.
        run_id: The detection run.
        error: Why it failed.
        wait_for_webhooks: Block until the ``issue_detection_run.completed`` webhooks are
            delivered. Callers in a request handler pass False.
    """
    # Recorded before the status so a run that reads as FAILED already carries its reason,
    # and best-effort so a store that refuses the tag cannot swallow the original failure.
    try:
        client.set_tag(run_id, MLFLOW_ISSUE_DETECTION_ERROR, _describe_failure(error))
    except Exception:
        _logger.warning("Could not record why detection run %s failed", run_id, exc_info=True)
    client.set_terminated(run_id, RunStatus.to_string(RunStatus.FAILED))
    return _notify_run_completed(client, run_id, wait=wait_for_webhooks)


def _identify_to_gateway(username: str | None) -> None:
    """
    Make this job's judge calls on a ``gateway:/`` model as ``username``.

    A server with authentication refuses a gateway call that names no user. The job has no
    password to present, so it vouches for the user with the token the server shares with its own
    job processes, which the gateway accepts in place of one.
    """
    if username is not None:
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        if internal_token := _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.get():
            os.environ["MLFLOW_TRACKING_PASSWORD"] = internal_token


def _unowned_gateway_schedule_error(
    model: str | None, username: str | None
) -> MlflowException | None:
    """
    Why a scheduled run cannot call its AI Gateway endpoint, when it has no user to call it as.

    Only on a server with authentication, which is the only kind that holds the internal gateway
    token: any other server's endpoints ask for no identity, and the run goes ahead without one.
    Said here because the endpoint would only answer "You are not authenticated", which reads as
    a broken server rather than a schedule that needs saving again.
    """
    if username is not None or not model or not model.startswith("gateway:/"):
        return None
    if not _MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN.get():
        return None
    creds = read_mlflow_creds()
    if creds.username and creds.password:
        # The server was started with MLflow credentials of its own, which its jobs inherit and
        # the gateway call presents. Such a server's schedules ran before owners were recorded.
        return None
    endpoint_name = model.removeprefix("gateway:/")
    return MlflowException.invalid_parameter_value(
        f"This schedule runs on the AI Gateway endpoint '{endpoint_name}', but the server has no "
        "record of which user to call it as. Save the schedule again as a user who can use "
        "that endpoint."
    )


@job(name=INVOKE_ISSUE_DETECTION_JOB_NAME, max_workers=MLFLOW_SERVER_JUDGE_INVOKE_MAX_WORKERS.get())
def invoke_issue_detection_job(
    experiment_id: str,
    trace_ids: list[str] | None,
    categories: list[str],
    run_id: str,
    model: str | None = None,
    instructions: str | None = None,
    username: str | None = None,
    filter_string: str | None = None,
) -> dict[str, Any]:
    """
    Job function to run issue detection on traces.

    Analyzes ``trace_ids`` when given. When ``trace_ids`` is ``None``, the run samples the traces
    matching ``filter_string`` instead -- the same way and up to the same size a scheduled
    occurrence does -- so a filter matching a large share of the experiment cannot make one run
    analyze an unbounded number of traces. Sampling happens here rather than in the request
    because it reads whole traces.

    Note: Provider credentials should be passed via environment variables set by submit_job().
    """
    _identify_to_gateway(username)

    client = MlflowClient()
    if trace_ids is None:
        try:
            traces = sample_traces(
                MAX_SCHEDULED_SESSION_SAMPLE_SIZE,
                search_kwargs={"experiment_ids": [experiment_id], "filter_string": filter_string},
            )
            trace_ids = [trace.info.trace_id for trace in traces]
            client.set_tag(run_id, "total_traces", str(len(trace_ids)))
            if not trace_ids:
                # Nothing matched, so there is nothing to analyze: finish the run over zero traces
                # rather than failing it, as a scheduled occurrence over a quiet window does.
                client.set_tag(run_id, "total_cost_usd", 0.0)
                client.set_tag(run_id, "total_traces_analyzed", 0)
                client.set_terminated(run_id, RunStatus.to_string(RunStatus.FINISHED))
        except Exception as error:
            _record_failure(client, run_id, error)
            raise
        if not trace_ids:
            _notify_run_completed(client, run_id)
            return {"total_traces_analyzed": 0, "total_cost_usd": 0.0}
    return _detect_issues_into_run(
        client, experiment_id, trace_ids, categories, run_id, model, instructions
    )


# How much of a failure message a run tag carries. Long enough for a provider's own explanation,
# short enough that a stack-trace-sized payload cannot land in a tag.
MAX_ERROR_TAG_LENGTH = 500


def _describe_failure(error: BaseException) -> str:
    """
    One line naming what went wrong, for the run tag a failed occurrence leaves behind.

    The type is kept because the message alone is often empty, and the message is kept because the
    type alone rarely says what to fix -- a missing key and a rejected key are both
    ``MlflowException``. Truncated rather than summarized: a provider's wording is the useful part,
    and rewriting it here would hide the detail someone needs.
    """
    message = str(error).strip()
    described = f"{type(error).__name__}: {message}" if message else type(error).__name__
    if len(described) <= MAX_ERROR_TAG_LENGTH:
        return described
    return described[: MAX_ERROR_TAG_LENGTH - 1] + "\u2026"


def _create_scheduled_run(
    client: MlflowClient,
    experiment_id: str,
    categories: list[str],
    model: str | None,
    window: SampleWindow,
) -> str:
    """
    Create the run that records one scheduled occurrence.

    Every occurrence that fires records one, including an occurrence that found nothing to analyze:
    without a run there is no way for an experiment's owner to tell a schedule that fired over a
    quiet window from one that never fired at all.
    """
    tags = {
        MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_ISSUE_DETECTION,
        MLFLOW_ISSUE_DETECTION_TRIGGER: MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
        "categories": ",".join(categories),
        "model": model or DEFAULT_MODEL,
        # The stretch of trace history this occurrence was entitled to cover. Recorded here
        # because the checkpoint keeps only the newest watermark, so after the next occurrence
        # advances it there is nothing left that says how far back this one reached.
        MLFLOW_ISSUE_DETECTION_WINDOW_START: str(window.lower_bound_ms),
        MLFLOW_ISSUE_DETECTION_WINDOW_END: str(window.now_ms),
    }
    # The same tag the manual path sets from the submitting handler. Without it the Issues tab
    # cannot poll this run's job: it treats a RUNNING detection run carrying no job id as a
    # submission that never started, so a scheduled run would vanish from the tab after a couple
    # of minutes and let someone start a second one over the top of it. Read from the environment
    # because nothing passes the id into a running job.
    if job_id := os.environ.get(MLFLOW_SERVER_JOB_ID_ENV_VAR):
        tags[MLFLOW_ISSUE_DETECTION_JOB_ID] = job_id
    return client.create_run(experiment_id=experiment_id, tags=tags).info.run_id


def _record_quiet_occurrence(
    client: MlflowClient,
    run_id: str,
) -> str:
    """
    Record zero-trace statistics before the occurrence commits its checkpoint and finishes.

    A schedule that fired over a quiet window and one that never fired are otherwise
    indistinguishable. Nothing is linked and the model is never called, so this costs nothing
    beyond the run itself, and it carries the same tags as any other scheduled run -- a
    ``total_traces`` of zero is what tells them apart.
    """
    client.set_tag(run_id, "total_traces", "0")
    client.set_tag(run_id, "total_cost_usd", 0.0)
    client.set_tag(run_id, "total_traces_analyzed", 0)
    return run_id


@job(
    name=SCHEDULED_ISSUE_DETECTION_JOB_NAME,
    # Sized separately from judge invocation: these occurrences are unattended and spend on a
    # cadence, so an operator may want to bound how many run at once without touching the
    # concurrency of judge calls a user is waiting on.
    max_workers=MLFLOW_SERVER_SCHEDULED_ISSUE_DETECTION_MAX_WORKERS.get(),
    # One scheduled run per experiment at a time, so two occurrences can never publish findings
    # for the same experiment concurrently.
    exclusive=["experiment_id"],
)
def run_scheduled_issue_detection_job(
    experiment_id: str,
    window_lower_bound_ms: int,
    window_upper_bound_ms: int,
    categories: list[str],
    instructions: str | None = None,
    trace_filter: str = "",
    model: str | None = None,
    username: str | None = None,
) -> dict[str, Any]:
    """
    Run one scheduled occurrence over the traces in its window.

    Unlike the manual path, which is handed the traces a user selected, this samples its own from
    the window, and records a run either way -- see ``_record_quiet_occurrence`` for why an
    occurrence that found nothing still leaves one.

    The watermark advances only on success, and only as far as ``advance_checkpoint`` allows, so a
    failed run leaves the next occurrence to cover this window again.

    The experiment's saved detection priorities -- its category selection and its free-text
    instructions -- are read by the dispatcher and handed over here, as the ``DetectIssues``
    handler hands them to an ad-hoc run, so a scheduled run analyzes an experiment the way its
    owner configured it. Its credentials arrive the same way, resolved by the dispatcher from the
    model's provider.

    ``username`` is who the dispatcher found recorded as the schedule's owner. A run on an AI
    Gateway endpoint calls it as that user, as a manual run calls it as whoever started it.
    """
    _identify_to_gateway(username)

    client = MlflowClient()
    # The bounds arrive fixed at dispatch time, but this job may have waited behind another
    # occurrence for the same experiment -- ``exclusive`` serializes them without refreshing what
    # they were told to cover. So the lower bound is raised to the watermark as it stands now:
    # whatever ran first has already covered up to there, and re-analyzing it would spend on the
    # same traces twice and re-derive findings cross-run matching then has to discard.
    #
    # The upper bound is left alone. It is this occurrence's fire time, which is what the
    # dispatcher decided it covers; moving it would let a delayed job swallow the next
    # occurrence's window.
    covered = read_detection_checkpoint(client.get_experiment(experiment_id))
    lower_bound_ms = max(
        window_lower_bound_ms,
        covered.last_scanned_trace_time_ms if covered is not None else window_lower_bound_ms,
    )
    if lower_bound_ms > window_lower_bound_ms:
        _logger.info(
            "Scheduled issue detection for experiment %s raised its window lower bound from %d "
            "to the watermark at %d: another occurrence covered that stretch while this one was "
            "queued",
            experiment_id,
            window_lower_bound_ms,
            lower_bound_ms,
        )
    window = SampleWindow(lower_bound_ms=lower_bound_ms, now_ms=window_upper_bound_ms)
    window_clause = window.to_filter_clause()

    # Record the occurrence before trace lookup or sampling can fail.
    run_id = _create_scheduled_run(client, experiment_id, categories, model, window)
    try:
        # The schedule filter scopes analysis, while the window alone determines coverage.
        newest = _newest_trace_matching(experiment_id, window_clause)
        traces = []
        if newest is not None:
            filter_string = " AND ".join(filter(None, [window_clause, trace_filter]))
            traces = sample_traces(
                MAX_SCHEDULED_SESSION_SAMPLE_SIZE,
                search_kwargs={"experiment_ids": [experiment_id], "filter_string": filter_string},
            )
        if traces:
            try:
                client.set_tag(run_id, "total_traces", str(len(traces)))
            except Exception:
                _logger.warning(
                    "Could not record the trace count for run %s", run_id, exc_info=True
                )
    except Exception as error:
        _record_failure(client, run_id, error)
        raise

    def write_checkpoint() -> None:
        if newest is not None and (checkpoint := advance_checkpoint(newest, run_id=run_id)):
            write_detection_checkpoint(client, experiment_id, checkpoint)

    if not traces:
        try:
            _record_quiet_occurrence(client, run_id)
            write_checkpoint()
            client.set_terminated(run_id, RunStatus.to_string(RunStatus.FINISHED))
        except Exception as error:
            _record_failure(client, run_id, error)
            raise
        _notify_run_completed(client, run_id)
        return {"traces_in_window": 0, "run_id": run_id}

    if error := _unowned_gateway_schedule_error(model, username):
        # Recorded on a run of its own, so the schedule's history shows why nothing was analyzed.
        _record_failure(client, run_id, error)
        raise error
    result = _detect_issues_into_run(
        client,
        experiment_id,
        [trace.info.trace_id for trace in traces],
        categories,
        run_id,
        model,
        instructions,
        on_success=write_checkpoint,
    )
    return result | {"traces_in_window": len(traces), "run_id": run_id}


_ISSUE_DETECTION_JOB_NAMES = {
    invoke_issue_detection_job._job_fn_metadata.name,
    run_scheduled_issue_detection_job._job_fn_metadata.name,
}


def _runs_of_job(client: MlflowClient, job: Job) -> list[str]:
    """The detection runs ``job`` ended up writing to."""
    params = json.loads(job.params)
    # An ad hoc job is handed the run it fills in. A scheduled job creates its own and tags it
    # with the job, and may have created none yet if it was cancelled while still queued.
    if run_id := params.get("run_id"):
        return [run_id]
    runs = client.search_runs(
        experiment_ids=[params["experiment_id"]],
        filter_string=f"tags.`{MLFLOW_ISSUE_DETECTION_JOB_ID}` = '{job.job_id}'",
        run_view_type=ViewType.ALL,
    )
    return [run.info.run_id for run in runs]


def end_cancelled_detection_run(job: Job) -> None:
    """Finalize a cancellation only after its worker has stopped, or before it started."""
    if job.status == JobStatus.CANCELED:
        finalize_detection_job(job, only_active=True)


def detection_job_needs_reconciliation(job: Job) -> bool:
    if job.job_name not in _ISSUE_DETECTION_JOB_NAMES or not _uses_backend_store():
        return False
    client = MlflowClient(tracking_uri=os.environ[BACKEND_STORE_URI_ENV_VAR])
    run_ids = _runs_of_job(client, job)
    # A scheduled worker may have been interrupted before it created its run.
    return not run_ids or any(
        run.info.status in ("RUNNING", "SCHEDULED") or _run_needs_completion_notification(run)
        for run in (client.get_run(run_id) for run_id in run_ids)
    )


def finalize_detection_job(job: Job, *, only_active: bool = False) -> bool:
    """Reconcile a terminal job after worker shutdown and deliver its completion event."""
    if job.job_name not in _ISSUE_DETECTION_JOB_NAMES or not JobStatus.is_finalized(job.status):
        return True
    if not _uses_backend_store():
        return True
    try:
        client = MlflowClient(tracking_uri=os.environ[BACKEND_STORE_URI_ENV_VAR])
        complete = True
        for run_id in _runs_of_job(client, job):
            run = client.get_run(run_id)
            active = run.info.status in ("RUNNING", "SCHEDULED")
            if only_active and not active and not _run_needs_completion_notification(run):
                continue
            if active:
                if job.status == JobStatus.CANCELED:
                    client.set_terminated(run_id, RunStatus.to_string(RunStatus.KILLED))
                    continue
                else:
                    notified = _record_failure(
                        client,
                        run_id,
                        RuntimeError("Issue detection worker did not complete"),
                        wait_for_webhooks=False,
                    )
                    complete = notified and complete
                    continue
            details = job.status_details if isinstance(job.status_details, dict) else {}
            if issue_details := details.get(_COMPLETED_ISSUES_KEY):
                notified = _notify_run_completed(
                    client, run_id, wait=False, issue_details=issue_details
                )
            else:
                notified = _notify_run_completed(client, run_id, wait=False)
            complete = notified and complete
        return complete
    except Exception:
        _logger.warning("Could not finalize the detection run of job %s", job.job_id, exc_info=True)
        return False
