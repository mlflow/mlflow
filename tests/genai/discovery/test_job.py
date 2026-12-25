import json
import os
import threading
from concurrent.futures import Future
from unittest import mock

import pytest

from mlflow import MlflowClient
from mlflow.entities._job_status import JobStatus
from mlflow.entities.issue import Issue, IssueSeverity, IssueStatus
from mlflow.entities.run_status import RunStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import MAX_SCHEDULED_SESSION_SAMPLE_SIZE
from mlflow.genai.discovery.entities import DiscoverIssuesResult, _TriageResult
from mlflow.genai.discovery.job import (
    _detect_issues_into_run,
    _fetch_provider_credentials,
    _notify_run_completed,
    detection_job_needs_reconciliation,
    end_cancelled_detection_run,
    finalize_detection_job,
    invoke_issue_detection_job,
)
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs import cancel_job
from mlflow.server.jobs._executor_runner import (
    _execute_claimed_job,
    _JobScheduler,
    _recover_orphaned_executor_jobs,
)
from mlflow.server.jobs.executor import JobExecutorConfig, JobRecoveryResult, JobResult
from mlflow.server.jobs.progress import JobTracker, _set_job_tracker
from mlflow.server.jobs.utils import _exec_job, _job_name_to_fn_fullname_map, _SubprocessJobResult
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.store.jobs.sqlalchemy_workspace_store import WorkspaceAwareSqlAlchemyJobStore
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_JOB_ID,
    MLFLOW_ISSUE_DETECTION_TRIGGER,
    MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)
from mlflow.utils.workspace_context import ServerWorkspaceContext
from mlflow.utils.workspace_utils import DEFAULT_WORKSPACE_NAME

_OPENAI_REMOVED = {
    "OPENAI_ORGANIZATION": None,
    "OPENAI_ORG_ID": None,
    "OPENAI_PROJECT": None,
    "OPENAI_PROJECT_ID": None,
}
_AZURE_REMOVED = {
    "AZURE_OPENAI_API_KEY": None,
    "AZURE_AD_TOKEN": None,
    "AZURE_OPENAI_AD_TOKEN": None,
    "AZURE_USERNAME": None,
    "AZURE_PASSWORD": None,
    "OPENAI_ORG_ID": None,
    "OPENAI_PROJECT_ID": None,
}
_BEDROCK_SELECTORS_REMOVED = {
    "AWS_PROFILE_NAME": None,
    "AWS_ROLE_NAME": None,
    "AWS_WEB_IDENTITY_TOKEN": None,
    "AWS_SESSION_NAME": None,
    "AWS_EXTERNAL_ID": None,
}
_BEDROCK_REMOVED = {
    "AWS_SECURITY_TOKEN": None,
    "AWS_BEARER_TOKEN_BEDROCK": None,
    **_BEDROCK_SELECTORS_REMOVED,
}
_BEDROCK_ROLE_REMOVED = {"AWS_BEARER_TOKEN_BEDROCK": None, "AWS_EXTERNAL_ID": None}


def _mock_store(secret_value, auth_config, provider=None):
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = secret_value
    mock_store.get_secret_info.return_value.auth_config = auth_config
    # The provider the secret was saved for. Unset on a secret saved without one.
    mock_store.get_secret_info.return_value.provider = provider
    return mock_store


@pytest.mark.parametrize(
    ("provider", "secret_value", "auth_config", "expected_credentials"),
    [
        (
            "openai",
            {"api_key": "test-key"},
            {},
            {"OPENAI_API_KEY": "test-key", **_OPENAI_REMOVED},
        ),
        (
            "openai",
            {"api_key": "test-key"},
            {"api_base": "https://custom.example.com/v1"},
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_API_BASE": "https://custom.example.com/v1",
                # LiteLLM reads OPENAI_BASE_URL ahead of OPENAI_API_BASE.
                "OPENAI_BASE_URL": "https://custom.example.com/v1",
                **_OPENAI_REMOVED,
            },
        ),
        (
            "anthropic",
            {"api_key": "test-key"},
            {},
            {"ANTHROPIC_API_KEY": "test-key", "ANTHROPIC_AUTH_TOKEN": None},
        ),
        (
            "gemini",
            {"api_key": "test-key"},
            {},
            # LiteLLM reads GOOGLE_API_KEY ahead of GEMINI_API_KEY.
            {"GEMINI_API_KEY": "test-key", "GOOGLE_API_KEY": None},
        ),
        (
            "mistral",
            {"api_key": "test-key"},
            {},
            # LiteLLM reads MISTRAL_AZURE_API_KEY ahead of MISTRAL_API_KEY.
            {"MISTRAL_API_KEY": "test-key", "MISTRAL_AZURE_API_KEY": None},
        ),
        (
            "openrouter",
            {"api_key": "test-key"},
            {},
            {"OPENROUTER_API_KEY": "test-key", "OR_API_KEY": None},
        ),
        (
            "togetherai",
            {"api_key": "test-key"},
            {},
            # LiteLLM reads TOGETHER_API_KEY and TOGETHER_AI_API_KEY ahead of TOGETHERAI_API_KEY.
            {
                "TOGETHERAI_API_KEY": "test-key",
                "TOGETHER_API_KEY": None,
                "TOGETHER_AI_API_KEY": None,
                "TOGETHER_AI_TOKEN": None,
            },
        ),
        (
            "azure",
            {"api_key": "test-key"},
            {"api_base": "https://my-resource.openai.azure.com", "api_version": "2024-02-01"},
            {
                "AZURE_API_KEY": "test-key",
                "AZURE_API_BASE": "https://my-resource.openai.azure.com",
                "AZURE_API_VERSION": "2024-02-01",
                **_AZURE_REMOVED,
            },
        ),
        (
            "bedrock",
            {
                "aws_access_key_id": "access-key",
                "aws_secret_access_key": "secret-key",
                "aws_session_token": "session-token",
            },
            {},
            {
                "AWS_ACCESS_KEY_ID": "access-key",
                "AWS_SECRET_ACCESS_KEY": "secret-key",
                "AWS_SESSION_TOKEN": "session-token",
                **_BEDROCK_REMOVED,
            },
        ),
        (
            "bedrock",
            {"aws_access_key_id": "access-key", "aws_secret_access_key": "secret-key"},
            {"auth_mode": "access_keys", "aws_region_name": "eu-west-1"},
            {
                "AWS_ACCESS_KEY_ID": "access-key",
                "AWS_SECRET_ACCESS_KEY": "secret-key",
                "AWS_REGION_NAME": "eu-west-1",
                "AWS_SESSION_TOKEN": None,
                **_BEDROCK_REMOVED,
            },
        ),
        # Bearer mode leaves the server's SigV4 keys and session tokens in place for boto3
        # artifact/trace access, since LiteLLM prefers AWS_BEARER_TOKEN_BEDROCK over SigV4.
        (
            "bedrock",
            {"api_key": "bearer-token"},
            {"auth_mode": "api_key", "aws_region_name": "eu-west-1"},
            {
                "AWS_BEARER_TOKEN_BEDROCK": "bearer-token",
                "AWS_REGION_NAME": "eu-west-1",
                **_BEDROCK_SELECTORS_REMOVED,
            },
        ),
        # A secret saved without an auth_mode defaults to the bearer token, as in the gateway.
        (
            "bedrock",
            {"api_key": "bearer-token"},
            {},
            {
                "AWS_BEARER_TOKEN_BEDROCK": "bearer-token",
                **_BEDROCK_SELECTORS_REMOVED,
            },
        ),
        # These modes run on the server's own AWS identity, which is left in place.
        ("bedrock", {}, {"auth_mode": "default_chain"}, {}),
        (
            "bedrock",
            {},
            {"auth_mode": "default_chain", "aws_region_name": "eu-west-1"},
            {"AWS_REGION_NAME": "eu-west-1"},
        ),
        (
            "bedrock",
            {},
            {
                "auth_mode": "default_chain",
                "aws_role_name": "arn:aws:iam::123456789012:role/cross-account",
                "aws_session_name": "detection",
                "aws_region_name": "eu-west-1",
            },
            {
                "AWS_ROLE_NAME": "arn:aws:iam::123456789012:role/cross-account",
                "AWS_SESSION_NAME": "detection",
                "AWS_REGION_NAME": "eu-west-1",
                **_BEDROCK_ROLE_REMOVED,
            },
        ),
        # Access keys left over from an earlier auth mode are not used, and a server bearer
        # token or external ID is removed so role assumption runs as configured.
        (
            "bedrock",
            {"aws_access_key_id": "stale-key", "aws_secret_access_key": "stale-secret"},
            {
                "auth_mode": "iam_role",
                "aws_role_name": "arn:aws:iam::123456789012:role/r",
                "aws_region_name": "eu-west-1",
            },
            {
                "AWS_ROLE_NAME": "arn:aws:iam::123456789012:role/r",
                "AWS_REGION_NAME": "eu-west-1",
                **_BEDROCK_ROLE_REMOVED,
            },
        ),
    ],
)
def test_fetch_provider_credentials_success(
    provider, secret_value, auth_config, expected_credentials
):
    mock_store = _mock_store(secret_value, auth_config)
    credentials = _fetch_provider_credentials(mock_store, provider, "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    assert credentials == expected_credentials


def test_fetch_provider_credentials_unknown_provider():
    mock_store = mock.MagicMock()
    with pytest.raises(MlflowException, match="Unknown provider 'unknown'. Supported providers:"):
        _fetch_provider_credentials(mock_store, "unknown", "secret-123")


def test_fetch_provider_credentials_case_insensitive():
    mock_store = _mock_store({"api_key": "test-key"}, {})
    credentials = _fetch_provider_credentials(mock_store, "OpenAI", "secret-123")
    assert credentials == {"OPENAI_API_KEY": "test-key", **_OPENAI_REMOVED}


def test_fetch_provider_credentials_rejects_a_secret_saved_for_another_provider():
    # Otherwise an OpenAI key would be sent to Anthropic's API as its key.
    mock_store = _mock_store({"api_key": "test-key"}, {}, provider="openai")

    with pytest.raises(
        MlflowException, match="The stored secret is for provider 'openai', not 'anthropic'"
    ) as e:
        _fetch_provider_credentials(mock_store, "anthropic", "secret-123")

    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    mock_store._get_decrypted_secret.assert_not_called()


@pytest.mark.parametrize("secret_provider", ["openai", "OpenAI", None])
def test_fetch_provider_credentials_accepts_a_secret_for_the_same_or_no_provider(secret_provider):
    mock_store = _mock_store({"api_key": "test-key"}, {}, provider=secret_provider)

    credentials = _fetch_provider_credentials(mock_store, "openai", "secret-123")

    assert credentials == {"OPENAI_API_KEY": "test-key", **_OPENAI_REMOVED}


@pytest.mark.parametrize(
    ("provider", "secret_value", "auth_config", "missing"),
    [
        ("openai", {}, {}, "OPENAI_API_KEY"),
        # A secret that names a destination but supplies no key would otherwise send the
        # server's own key to that destination.
        ("openai", {}, {"api_base": "https://caller.example/v1"}, "OPENAI_API_KEY"),
        ("anthropic", {"api_key": ""}, {}, "ANTHROPIC_API_KEY"),
        # A whitespace-only key is treated as unset by LiteLLM and must not bypass validation.
        ("anthropic", {"api_key": "   "}, {}, "ANTHROPIC_API_KEY"),
        # With no key, LiteLLM's Azure route would request a token for the server's own
        # Microsoft Entra ID identity and send it to the secret's api_base.
        (
            "azure",
            {},
            {"api_base": "https://caller.example", "api_version": "2024-02-01"},
            "AZURE_API_KEY",
        ),
        (
            "azure",
            {"api_key": "   "},
            {"api_base": "https://caller.example", "api_version": "2024-02-01"},
            "AZURE_API_KEY",
        ),
        # Without its access key id, botocore would fall back to the server's own profile or
        # instance identity.
        (
            "bedrock",
            {"aws_secret_access_key": "secret-key", "aws_session_token": "session-token"},
            {},
            "AWS_ACCESS_KEY_ID",
        ),
        ("bedrock", {}, {"auth_mode": "api_key"}, "AWS_BEARER_TOKEN_BEDROCK"),
        ("bedrock", {}, {"auth_mode": "iam_role"}, "AWS_ROLE_NAME"),
    ],
)
def test_fetch_provider_credentials_rejects_secret_without_credential(
    provider, secret_value, auth_config, missing
):
    mock_store = _mock_store(secret_value, auth_config)
    with pytest.raises(MlflowException, match=f"is missing its credential \\({missing}\\)") as e:
        _fetch_provider_credentials(mock_store, provider, "secret-123")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


@pytest.mark.parametrize(
    ("secret_value", "auth_config"),
    [
        ({}, {"auth_mode": "default_chain", "aws_region_name": "us-east-1.attacker.example/x#"}),
        (
            {},
            {
                "auth_mode": "iam_role",
                "aws_role_name": "arn:aws:iam::123456789012:role/r",
                "aws_region_name": "us-east-1.attacker.example/x#",
            },
        ),
        (
            {"api_key": "bearer-token"},
            {"auth_mode": "api_key", "aws_region_name": "US_EAST_1"},
        ),
        (
            {"aws_access_key_id": "access-key", "aws_secret_access_key": "secret-key"},
            {"auth_mode": "access_keys", "aws_region_name": "us-east-1/evil"},
        ),
    ],
)
def test_fetch_provider_credentials_rejects_invalid_bedrock_region(secret_value, auth_config):
    mock_store = _mock_store(secret_value, auth_config)
    with pytest.raises(
        MlflowException, match="must contain only lowercase letters, digits, and hyphens"
    ) as e:
        _fetch_provider_credentials(mock_store, "bedrock", "secret-123")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"


def test_fetch_provider_credentials_rejects_invalid_bedrock_region_in_secret_value_without_echo():
    bad_region = "us-east-1.attacker.example/x#"
    mock_store = _mock_store({"aws_region_name": bad_region}, {"auth_mode": "default_chain"})
    with pytest.raises(
        MlflowException, match="must contain only lowercase letters, digits, and hyphens"
    ) as e:
        _fetch_provider_credentials(mock_store, "bedrock", "secret-123")
    assert e.value.error_code == "INVALID_PARAMETER_VALUE"
    assert bad_region not in str(e.value)


def test_fetch_provider_credentials_bedrock_missing_optional_token():
    mock_store = _mock_store(
        {"aws_access_key_id": "access-key", "aws_secret_access_key": "secret-key"}, {}
    )
    credentials = _fetch_provider_credentials(mock_store, "bedrock", "secret-123")
    # The omitted optional token is removed so the keys are not paired with the server's own.
    assert credentials == {
        "AWS_ACCESS_KEY_ID": "access-key",
        "AWS_SECRET_ACCESS_KEY": "secret-key",
        "AWS_SESSION_TOKEN": None,
        **_BEDROCK_REMOVED,
    }


def test_fetch_provider_credentials_none_auth_config():
    mock_store = _mock_store({"api_key": "test-key"}, None)
    credentials = _fetch_provider_credentials(mock_store, "openai", "secret-123")
    assert credentials == {"OPENAI_API_KEY": "test-key", **_OPENAI_REMOVED}


def test_fetch_provider_credentials_azure_partial_auth_config():
    mock_store = _mock_store(
        {"api_key": "test-key"}, {"api_base": "https://my-resource.openai.azure.com"}
    )
    credentials = _fetch_provider_credentials(mock_store, "azure", "secret-123")
    assert credentials == {
        "AZURE_API_KEY": "test-key",
        "AZURE_API_BASE": "https://my-resource.openai.azure.com",
        **_AZURE_REMOVED,
    }


def test_invoke_issue_detection_job_has_metadata():
    assert hasattr(invoke_issue_detection_job, "_job_fn_metadata")
    metadata = invoke_issue_detection_job._job_fn_metadata
    assert metadata.name == "invoke_issue_detection"


def test_invoke_issue_detection_job_success():
    mock_client = mock.MagicMock()
    mock_trace_1 = mock.MagicMock()
    mock_trace_2 = mock.MagicMock()
    mock_traces = [mock_trace_1, mock_trace_2]

    mock_result = mock.MagicMock()
    mock_result.summary = "Found 3 issues"
    mock_result.issues = [mock.MagicMock(), mock.MagicMock(), mock.MagicMock()]
    mock_result.total_traces_analyzed = 2
    mock_result.total_cost_usd = 0.15
    mock_result.new_issue_count = 1

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.discover_issues", return_value=mock_result),
    ):
        mock_client._tracing_client.batch_get_traces.return_value = mock_traces

        result = invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1", "trace-2"],
            categories=["correctness", "safety"],
            run_id="run-123",
            model="openai:/gpt-4o",
        )

        mock_client.link_traces_to_run.assert_called_once_with(["trace-1", "trace-2"], "run-123")
        mock_client._tracing_client.batch_get_traces.assert_called_once_with(["trace-1", "trace-2"])
        mock_client.set_terminated.assert_called_once_with(
            "run-123", RunStatus.to_string(RunStatus.FINISHED)
        )
        mock_client.set_tag.assert_any_call("run-123", "total_cost_usd", 0.15)
        # The count the sampler actually analyzed, which the run's own `total_traces` tag -- set
        # from the submitted trace ids when the run was created -- can be larger than.
        mock_client.set_tag.assert_any_call("run-123", "total_traces_analyzed", 2)

        assert result["summary"] == "Found 3 issues"
        assert result["issues"] == 3
        assert result["new_issue_count"] == 1
        assert result["total_traces_analyzed"] == 2
        assert result["total_cost_usd"] == 0.15


def test_invoke_issue_detection_job_with_endpoint():
    mock_client = mock.MagicMock()
    mock_traces = [mock.MagicMock()]

    mock_result = mock.MagicMock()
    mock_result.summary = "Found 1 issue"
    mock_result.issues = [mock.MagicMock()]
    mock_result.total_traces_analyzed = 1
    mock_result.total_cost_usd = 0.05

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch(
            "mlflow.genai.discovery.job.discover_issues", return_value=mock_result
        ) as mock_discover_issues,
    ):
        mock_client._tracing_client.batch_get_traces.return_value = mock_traces

        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-123",
            model="gateway:/my-endpoint",
        )

        # Verify gateway endpoint format is passed to discover_issues
        mock_discover_issues.assert_called_once()
        call_args = mock_discover_issues.call_args
        assert call_args.kwargs["model"] == "gateway:/my-endpoint"


def test_invoke_issue_detection_job_propagates_username_for_gateway_auth(monkeypatch):
    # setenv (not delenv) so monkeypatch restores both after the job overwrites os.environ
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "")
    monkeypatch.setenv("_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN", "internal-token")
    captured_env = {}

    def _capture_env(*args, **kwargs):
        captured_env["username"] = os.environ.get("MLFLOW_TRACKING_USERNAME")
        captured_env["password"] = os.environ.get("MLFLOW_TRACKING_PASSWORD")
        return mock.MagicMock(issues=[], total_traces_analyzed=1, total_cost_usd=0.0)

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient") as mock_client_cls,
        mock.patch(
            "mlflow.genai.discovery.job.discover_issues", side_effect=_capture_env
        ) as mock_discover_issues,
    ):
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-123",
            model="gateway:/my-endpoint",
            username="alice",
        )

    mock_client_cls.assert_called_once()
    mock_discover_issues.assert_called_once()
    assert captured_env == {"username": "alice", "password": "internal-token"}


def test_invoke_issue_detection_job_skips_username_propagation_when_none(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "unchanged")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "unchanged")
    monkeypatch.setenv("_MLFLOW_INTERNAL_GATEWAY_AUTH_TOKEN", "internal-token")

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient"),
        mock.patch("mlflow.genai.discovery.job.discover_issues") as mock_discover_issues,
    ):
        mock_discover_issues.return_value = mock.MagicMock(
            issues=[], total_traces_analyzed=1, total_cost_usd=0.0
        )
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-123",
            model="gateway:/my-endpoint",
        )

    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "unchanged"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "unchanged"


def test_invoke_issue_detection_job_batches_large_trace_list():
    mock_client = mock.MagicMock()
    mock_traces = [mock.MagicMock() for _ in range(250)]

    mock_result = mock.MagicMock()
    mock_result.summary = "Summary"
    mock_result.issues = []
    mock_result.total_traces_analyzed = 250
    mock_result.total_cost_usd = 1.0

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.discover_issues", return_value=mock_result),
    ):
        mock_client._tracing_client.batch_get_traces.return_value = mock_traces

        trace_ids = [f"trace-{i}" for i in range(250)]
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=trace_ids,
            categories=["correctness"],
            run_id="run-123",
            model="openai:/gpt-4o",
        )

        # Should batch link_traces_to_run calls (100 traces per call)
        assert mock_client.link_traces_to_run.call_count == 3
        call_args_list = mock_client.link_traces_to_run.call_args_list
        assert len(call_args_list[0][0][0]) == 100
        assert len(call_args_list[1][0][0]) == 100
        assert len(call_args_list[2][0][0]) == 50


def test_invoke_issue_detection_job_failure_marks_run_failed():
    mock_client = mock.MagicMock()
    mock_client._tracing_client.batch_get_traces.side_effect = Exception("API error")

    with mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client):
        with pytest.raises(Exception, match="API error"):
            invoke_issue_detection_job(
                experiment_id="exp-123",
                trace_ids=["trace-1"],
                categories=["correctness"],
                run_id="run-123",
                model="openai:/gpt-4o",
            )

        mock_client.set_terminated.assert_called_once_with(
            "run-123", RunStatus.to_string(RunStatus.FAILED)
        )


def test_invoke_issue_detection_job_forwards_the_saved_priorities():
    # The settings the experiment carries only mean something if they reach the pipeline, and
    # the job is the one hop between the handler and `discover_issues` that can drop them.
    mock_client = mock.MagicMock()
    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.discover_issues") as discover,
    ):
        mock_client._tracing_client.batch_get_traces.return_value = [mock.MagicMock()]
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-123",
            model="openai:/gpt-4o",
            instructions="Only report high severity issues.",
        )

    assert discover.call_args.kwargs["instructions"] == "Only report high severity issues."


def test_invoke_issue_detection_job_without_priorities_passes_none():
    mock_client = mock.MagicMock()
    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.discover_issues") as discover,
    ):
        mock_client._tracing_client.batch_get_traces.return_value = [mock.MagicMock()]
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-123",
        )

    assert discover.call_args.kwargs["instructions"] is None


def _trace(trace_id):
    trace = mock.MagicMock()
    trace.info.trace_id = trace_id
    return trace


def test_invoke_issue_detection_job_without_trace_ids_samples_the_filtered_traces():
    mock_client = mock.MagicMock()
    traces = [_trace("trace-1"), _trace("trace-2")]
    mock_client._tracing_client.batch_get_traces.return_value = traces
    mock_result = mock.MagicMock()
    mock_result.summary = "Found 1 issue"
    mock_result.issues = [mock.MagicMock()]
    mock_result.total_traces_analyzed = 2
    mock_result.total_cost_usd = 0.05
    mock_result.new_issue_count = 1

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch(
            "mlflow.genai.discovery.job.sample_traces", return_value=traces
        ) as mock_sample_traces,
        mock.patch(
            "mlflow.genai.discovery.job.discover_issues", return_value=mock_result
        ) as mock_discover_issues,
    ):
        result = invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=None,
            run_id="run-123",
            categories=["correctness"],
            model="openai:/gpt-5-mini",
            filter_string="trace.status = 'ERROR'",
            instructions="Focus on refunds.",
        )

    mock_sample_traces.assert_called_once_with(
        MAX_SCHEDULED_SESSION_SAMPLE_SIZE,
        search_kwargs={"experiment_ids": ["exp-123"], "filter_string": "trace.status = 'ERROR'"},
    )
    mock_client.set_tag.assert_any_call("run-123", "total_traces", "2")
    mock_client.link_traces_to_run.assert_called_once_with(["trace-1", "trace-2"], "run-123")
    assert mock_discover_issues.call_args.kwargs["categories"] == ["correctness"]
    assert mock_discover_issues.call_args.kwargs["instructions"] == "Focus on refunds."
    assert mock_discover_issues.call_args.kwargs["model"] == "openai:/gpt-5-mini"
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    assert result["issues"] == 1


def test_invoke_issue_detection_job_finishes_without_analyzing_when_nothing_matches():
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]),
        mock.patch("mlflow.genai.discovery.job.discover_issues") as mock_discover_issues,
    ):
        result = invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=None,
            run_id="run-123",
            categories=["correctness"],
            model="gateway:/e",
            filter_string="tags.env = 'nowhere'",
        )

    mock_discover_issues.assert_not_called()
    mock_client.link_traces_to_run.assert_not_called()
    mock_client.set_tag.assert_any_call("run-123", "total_traces", "0")
    mock_client.set_tag.assert_any_call("run-123", "total_traces_analyzed", 0)
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    assert result == {"total_traces_analyzed": 0, "total_cost_usd": 0.0}


def test_invoke_issue_detection_job_fails_the_run_when_recording_the_sample_fails():
    mock_client = mock.MagicMock()
    mock_client.set_tag.side_effect = [MlflowException("store unavailable"), None]

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]),
        pytest.raises(MlflowException, match="store unavailable"),
    ):
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=None,
            run_id="run-123",
            categories=["correctness"],
            model="gateway:/e",
        )

    mock_client.set_tag.assert_called_with(
        "run-123", MLFLOW_ISSUE_DETECTION_ERROR, "MlflowException: store unavailable"
    )
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FAILED)
    )


def test_invoke_issue_detection_job_fails_the_run_when_sampling_fails():
    mock_client = mock.MagicMock()

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch(
            "mlflow.genai.discovery.job.sample_traces",
            side_effect=MlflowException("store unavailable"),
        ),
        pytest.raises(MlflowException, match="store unavailable"),
    ):
        invoke_issue_detection_job(
            experiment_id="exp-123",
            trace_ids=None,
            run_id="run-123",
            categories=["correctness"],
            model="gateway:/e",
        )

    mock_client.set_tag.assert_called_once_with(
        "run-123", MLFLOW_ISSUE_DETECTION_ERROR, "MlflowException: store unavailable"
    )
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FAILED)
    )


@pytest.fixture
def backend_store(monkeypatch):
    # Server-side lifecycle reconciliation needs the backend store URI.
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, "sqlite:///mlflow.db")


@pytest.fixture
def build_payload():
    with mock.patch("mlflow.genai.discovery.job.issue_detection_run_completed_payload") as build:
        yield build


@pytest.fixture
def deliver():
    with mock.patch(
        "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
    ) as deliver:
        yield deliver


def _detection_result():
    result = mock.MagicMock()
    result.issues = [mock.MagicMock(), mock.MagicMock()]
    result.new_issue_ids = ["iss-new"]
    result.total_traces_analyzed = 2
    result.total_cost_usd = 0.15
    return result


def _invoke(mock_client, mock_result=None, **overrides):
    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch(
            "mlflow.genai.discovery.job.discover_issues",
            return_value=mock_result or _detection_result(),
        ),
    ):
        return invoke_issue_detection_job(**{
            "experiment_id": "exp-123",
            "trace_ids": ["trace-1"],
            "categories": ["correctness"],
            "run_id": "run-123",
            "model": "openai:/gpt-5-mini",
            **overrides,
        })


@pytest.mark.usefixtures("backend_store")
def test_a_finished_run_announces_what_it_found(build_payload, deliver):
    mock_client = mock.MagicMock()
    mock_result = _detection_result()

    _invoke(mock_client, mock_result)

    mock_client.get_run.assert_called_once_with("run-123")
    mock_client.get_experiment.assert_called_once_with(
        mock_client.get_run.return_value.info.experiment_id
    )
    build_payload.assert_called_once_with(
        mock_client.get_run.return_value,
        experiment_name=mock_client.get_experiment.return_value.name,
        issues=mock_result.issues,
        new_issue_ids=["iss-new"],
    )
    deliver.assert_called_once_with(build_payload.return_value, wait=True)


@pytest.mark.usefixtures("backend_store", "build_payload", "deliver")
def test_a_finished_run_is_announced_after_its_counts_are_recorded():
    # The payload reads the run's tags, so it has to be read once the job has written them.
    mock_client = mock.MagicMock()

    _invoke(mock_client)

    calls = mock_client.mock_calls
    read = calls.index(mock.call.get_run("run-123"))
    assert calls.index(mock.call.set_tag("run-123", "total_cost_usd", mock.ANY)) < read
    assert calls.index(mock.call.set_tag("run-123", "total_traces_analyzed", mock.ANY)) < read
    assert calls.index(mock.call.set_terminated("run-123", "FINISHED")) < read


@pytest.mark.usefixtures("build_payload")
def test_a_job_without_the_backend_store_does_not_announce_the_run(monkeypatch, deliver):
    # A job in a job container writes through the server's HTTP API and has no store to read
    # webhooks from.
    monkeypatch.delenv(BACKEND_STORE_URI_ENV_VAR, raising=False)
    mock_client = mock.MagicMock()

    _invoke(mock_client)

    deliver.assert_not_called()
    mock_client.get_run.assert_not_called()


@pytest.mark.usefixtures("backend_store", "build_payload")
def test_a_run_whose_announcement_fails_still_finishes(deliver):
    deliver.side_effect = RuntimeError("webhook store unreachable")
    mock_client = mock.MagicMock()
    mock_result = _detection_result()

    result = _invoke(mock_client, mock_result)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    assert result["summary"] == mock_result.summary
    deliver.assert_called_once()


@pytest.mark.usefixtures("backend_store")
def test_a_run_is_announced_without_its_experiment_name_when_that_cannot_be_read(
    build_payload, deliver
):
    mock_client = mock.MagicMock()
    mock_client.get_experiment.side_effect = MlflowException("experiment deleted")

    _invoke(mock_client)

    assert build_payload.call_args.kwargs["experiment_name"] is None
    deliver.assert_called_once()


@pytest.mark.usefixtures("backend_store")
def test_a_failed_run_is_announced_and_raises_its_own_error(build_payload, deliver):
    deliver.side_effect = RuntimeError("webhook store unreachable")
    mock_client = mock.MagicMock()
    mock_client._tracing_client.batch_get_traces.side_effect = MlflowException("API error")

    with pytest.raises(MlflowException, match="API error"):
        _invoke(mock_client)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FAILED)
    )
    build_payload.assert_called_once_with(
        mock_client.get_run.return_value,
        experiment_name=mock_client.get_experiment.return_value.name,
        issues=[],
        new_issue_ids=[],
    )
    deliver.assert_called_once_with(build_payload.return_value, wait=True)


@pytest.mark.usefixtures("backend_store", "build_payload")
def test_a_run_whose_filter_matches_no_traces_is_announced(deliver):
    mock_client = mock.MagicMock()

    with mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]):
        result = _invoke(mock_client, trace_ids=None, filter_string="tags.env = 'nowhere'")

    assert result == {"total_traces_analyzed": 0, "total_cost_usd": 0.0}
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    deliver.assert_called_once()


@pytest.mark.usefixtures("backend_store", "build_payload")
def test_a_run_whose_announcement_fails_after_sampling_nothing_still_finishes(deliver):
    deliver.side_effect = RuntimeError("webhook store unreachable")
    mock_client = mock.MagicMock()

    with mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]):
        _invoke(mock_client, trace_ids=None)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )

    deliver.assert_called_once()


@pytest.mark.usefixtures("backend_store", "build_payload")
def test_a_run_that_fails_while_sampling_is_announced(deliver):
    mock_client = mock.MagicMock()

    with (
        mock.patch(
            "mlflow.genai.discovery.job.sample_traces",
            side_effect=MlflowException("store unavailable"),
        ),
        pytest.raises(MlflowException, match="store unavailable"),
    ):
        _invoke(mock_client, trace_ids=None)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FAILED)
    )
    deliver.assert_called_once_with(mock.ANY, wait=True)


def _job(job_name="invoke_issue_detection", status=JobStatus.CANCELED, **params):
    return mock.Mock(job_id="job-1", job_name=job_name, status=status, params=json.dumps(params))


@pytest.mark.usefixtures("backend_store")
def test_cancelling_an_ad_hoc_job_ends_its_run():
    mock_client = mock.MagicMock()
    mock_client.get_run.return_value.info.status = "RUNNING"

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client) as client,
        mock.patch("mlflow.genai.discovery.job._notify_run_completed") as notify,
    ):
        end_cancelled_detection_run(_job(run_id="run-123", experiment_id="exp-1"))

    client.assert_called_once_with(tracking_uri="sqlite:///mlflow.db")
    mock_client.search_runs.assert_not_called()
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.KILLED)
    )
    notify.assert_not_called()


@pytest.mark.usefixtures("backend_store")
def test_cancelling_a_scheduled_job_ends_the_run_it_created():
    mock_client = mock.MagicMock()
    created = mock.MagicMock()
    created.info.run_id = "run-scheduled"
    mock_client.search_runs.return_value = [created]
    mock_client.get_run.return_value.info.status = "RUNNING"

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job._notify_run_completed") as notify,
    ):
        end_cancelled_detection_run(_job("scheduled_issue_detection", experiment_id="exp-1"))

    assert mock_client.search_runs.call_args.kwargs["experiment_ids"] == ["exp-1"]
    assert "job-1" in mock_client.search_runs.call_args.kwargs["filter_string"]
    mock_client.set_terminated.assert_called_once_with(
        "run-scheduled", RunStatus.to_string(RunStatus.KILLED)
    )
    notify.assert_not_called()


@pytest.mark.usefixtures("backend_store")
def test_cancelling_a_scheduled_job_that_had_not_started_ends_nothing():
    mock_client = mock.MagicMock()
    mock_client.search_runs.return_value = []

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job._notify_run_completed") as notify,
    ):
        end_cancelled_detection_run(_job("scheduled_issue_detection", experiment_id="exp-1"))

    mock_client.set_terminated.assert_not_called()
    notify.assert_not_called()


@pytest.mark.usefixtures("backend_store")
@pytest.mark.parametrize("status", ["FINISHED", "FAILED", "KILLED"])
def test_cancelling_a_job_whose_run_already_ended_leaves_the_run_alone(status):
    mock_client = mock.MagicMock()
    mock_client.get_run.return_value.info.status = status

    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client),
        mock.patch("mlflow.genai.discovery.job._notify_run_completed") as notify,
    ):
        end_cancelled_detection_run(_job(run_id="run-123", experiment_id="exp-1"))

    mock_client.set_terminated.assert_not_called()
    if status == "KILLED":
        notify.assert_not_called()
    else:
        notify.assert_called_once_with(mock_client, "run-123", wait=False)


@pytest.mark.usefixtures("backend_store")
@pytest.mark.parametrize(
    "job",
    [
        _job("invoke_scorer", run_id="run-123"),
        _job(status=JobStatus.SUCCEEDED, run_id="run-123"),
    ],
    ids=["another kind of job", "a job that was not cancelled"],
)
def test_only_a_cancelled_detection_job_ends_its_run(job):
    with mock.patch("mlflow.genai.discovery.job.MlflowClient") as client:
        end_cancelled_detection_run(job)

    client.assert_not_called()


def test_without_the_backend_store_a_cancellation_ends_no_run(monkeypatch):
    monkeypatch.delenv(BACKEND_STORE_URI_ENV_VAR, raising=False)

    with mock.patch("mlflow.genai.discovery.job.MlflowClient") as client:
        end_cancelled_detection_run(_job(run_id="run-123"))

    client.assert_not_called()


@pytest.mark.usefixtures("backend_store")
def test_a_cancellation_whose_run_cannot_be_ended_does_not_raise():
    mock_client = mock.MagicMock()
    mock_client.get_run.side_effect = MlflowException("store unavailable")

    with mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client):
        end_cancelled_detection_run(_job(run_id="run-123"))

    mock_client.get_run.assert_called_once_with("run-123")
    mock_client.set_terminated.assert_not_called()


@pytest.mark.parametrize("trigger", ["ad hoc", "scheduled"])
def test_cancel_job_ends_the_detection_run(db_uri, monkeypatch, trigger):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    experiment_id = client.create_experiment("support-agent")
    job_store = SqlAlchemyJobStore(db_uri)
    tags = {MLFLOW_RUN_TYPE: MLFLOW_RUN_TYPE_ISSUE_DETECTION, "total_traces": "4"}
    if trigger == "ad hoc":
        run_id = client.create_run(experiment_id, tags=tags).info.run_id
        job = job_store.create_job(
            "invoke_issue_detection", json.dumps({"run_id": run_id, "experiment_id": experiment_id})
        )
    else:
        job = job_store.create_job(
            "scheduled_issue_detection", json.dumps({"experiment_id": experiment_id})
        )
        tags |= {
            MLFLOW_ISSUE_DETECTION_JOB_ID: job.job_id,
            MLFLOW_ISSUE_DETECTION_TRIGGER: MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
        }
        run_id = client.create_run(experiment_id, tags=tags).info.run_id
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=job_store),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
        ) as deliver,
    ):
        assert cancel_job(job.job_id).status == JobStatus.CANCELED

    assert client.get_run(run_id).info.status == "KILLED"
    deliver.assert_not_called()


@pytest.mark.parametrize("engine", ["huey", "executor"])
@pytest.mark.parametrize("trigger", ["ad hoc", "scheduled"])
@pytest.mark.parametrize("outcome", ["canceled", "finished during cancel", "timeout", "failed"])
def test_runner_finalizes_detection_only_after_the_worker_stops(
    db_uri, monkeypatch, engine, trigger, outcome
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    experiment_id = client.create_experiment("local-detection")
    run_ids = []
    params = {"experiment_id": experiment_id}
    if trigger == "ad hoc":
        run_ids.append(client.create_run(experiment_id).info.run_id)
        params["run_id"] = run_ids[0]
    job_name = "invoke_issue_detection" if trigger == "ad hoc" else "scheduled_issue_detection"
    function_name = (
        "invoke_issue_detection_job" if trigger == "ad hoc" else "run_scheduled_issue_detection_job"
    )
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map, job_name, f"mlflow.genai.discovery.job.{function_name}"
    )
    store = SqlAlchemyJobStore(db_uri)
    submitted = store.create_job(job_name, json.dumps(params))
    worker_stopped = []
    deliveries = []

    def finish_worker(*args, **kwargs):
        if "cancel" in outcome:
            cancel_job(submitted.job_id)
            # A running worker still owns its run at this point.
            if run_ids:
                assert client.get_run(run_ids[0]).info.status == "RUNNING"
            assert deliveries == []
        if not run_ids:
            # Scheduled workers can create a run after the cancellation request has returned.
            run_ids.append(
                client.create_run(
                    experiment_id, tags={MLFLOW_ISSUE_DETECTION_JOB_ID: submitted.job_id}
                ).info.run_id
            )
        if outcome == "finished during cancel":
            client.set_tag(run_ids[0], "total_traces", "2")
            client.set_terminated(run_ids[0], "FINISHED")
        worker_stopped.append(True)
        if engine == "executor":
            return JobResult(
                status=JobStatus.TIMEOUT if outcome == "timeout" else JobStatus.FAILED,
                error_message="synthetic worker failure",
            )
        if outcome == "timeout":
            store.mark_job_timed_out(submitted.job_id)
            return None
        if "cancel" in outcome:
            return None
        return _SubprocessJobResult.from_error(RuntimeError("synthetic worker failure"))

    def capture_delivery(payload, **kwargs):
        deliveries.append((payload, list(worker_stopped)))

    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.handlers._get_job_store", return_value=store),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook",
            side_effect=capture_delivery,
        ),
    ):
        if engine == "huey":
            with mock.patch("mlflow.server.jobs.utils._exec_job_in_subproc", finish_worker):
                _exec_job(submitted.job_id, None, job_name, params, None)
        else:
            store.start_job(submitted.job_id)
            executor = mock.Mock()
            executor.wait_for_job.side_effect = finish_worker
            _execute_claimed_job(store, executor, submitted)

    expected_status = (
        "FINISHED"
        if outcome == "finished during cancel"
        else ("KILLED" if outcome == "canceled" else "FAILED")
    )
    assert client.get_run(run_ids[0]).info.status == expected_status
    if expected_status == "KILLED":
        assert deliveries == []
        return
    assert len(deliveries) == 1
    payload, stopped_at_delivery = deliveries[0]
    assert stopped_at_delivery == [True]
    assert payload["run_id"] == run_ids[0]
    assert payload["outcome"] == {"FINISHED": "COMPLETED", "FAILED": "FAILED"}[expected_status]


@pytest.mark.parametrize("summary_store_fails", [False, True])
@pytest.mark.parametrize("canceled", [False, True])
@pytest.mark.parametrize("issue_count", [2, 20])
def test_worker_hands_issue_summaries_to_the_runner_without_delivering(
    db_uri, monkeypatch, summary_store_fails, canceled, issue_count
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    experiment_id = client.create_experiment("local-completion")
    run_id = client.create_run(experiment_id, tags={"total_traces": "1"}).info.run_id
    store = SqlAlchemyJobStore(db_uri)
    submitted = store.create_job(
        "invoke_issue_detection", json.dumps({"experiment_id": experiment_id, "run_id": run_id})
    )
    store.start_job(submitted.job_id)
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map,
        submitted.job_name,
        "mlflow.genai.discovery.job.invoke_issue_detection_job",
    )
    issues = [
        Issue(
            issue_id=f"iss-local-{i}",
            experiment_id=experiment_id,
            name=f"Synthetic issue {i} " + "x" * 450,
            description="Private synthetic trace content",
            status=IssueStatus.PENDING,
            severity=IssueSeverity.LOW,
            created_timestamp=1,
            last_updated_timestamp=1,
        )
        for i in range(issue_count)
    ]
    issues.extend(
        Issue(
            issue_id=f"iss-filtered-{i}",
            experiment_id=experiment_id,
            name="Not actionable",
            description="Excluded from updates",
            status=status,
            severity=severity,
            created_timestamp=1,
            last_updated_timestamp=1,
        )
        for i, (status, severity) in enumerate([
            (IssueStatus.REJECTED, IssueSeverity.HIGH),
            (IssueStatus.PENDING, IssueSeverity.NOT_AN_ISSUE),
        ])
    )
    result = DiscoverIssuesResult(
        issues=issues,
        triage_run_id=run_id,
        summary="Found issues",
        total_traces_analyzed=1,
        total_cost_usd=0.1,
        new_issue_count=1,
        new_issue_ids=["iss-local-0"],
    )

    def run_worker(*args):
        if canceled:
            cancel_job(submitted.job_id)
        with monkeypatch.context() as worker_env:
            worker_env.setenv("_MLFLOW_SERVER_JOB_ID", submitted.job_id)
            _set_job_tracker(JobTracker(submitted.job_id))
            try:
                _invoke(client, result, experiment_id=experiment_id, run_id=run_id)
            finally:
                _set_job_tracker(None)
        deliver.assert_not_called()
        return JobResult(status=JobStatus.SUCCEEDED, result="{}")

    executor = mock.Mock()
    executor.wait_for_job.side_effect = run_worker
    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
        mock.patch("mlflow.server.handlers._get_job_store", return_value=store),
        mock.patch.object(client, "link_traces_to_run"),
        mock.patch.object(client._tracing_client, "batch_get_traces", return_value=[]),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
        ) as deliver,
    ):
        if summary_store_fails:
            with mock.patch.object(client, "log_batch", side_effect=RuntimeError("local")) as save:
                _execute_claimed_job(store, executor, submitted)
            save.assert_called_once()
        else:
            _execute_claimed_job(store, executor, submitted)

    assert client.get_run(run_id).info.status == "FINISHED"
    assert store.get_job(submitted.job_id).status == (
        JobStatus.CANCELED if canceled else JobStatus.SUCCEEDED
    )
    deliver.assert_called_once()
    payload = deliver.call_args.args[0]
    assert payload["outcome"] == "COMPLETED"
    assert payload["analyzed_trace_count"] == 1
    assert payload["total_cost_usd"] == 0.1
    expected = [
        {
            "issue_id": f"iss-local-{i}",
            "title": f"Synthetic issue {i} " + "x" * 450,
            "short_summary": "Private synthetic trace content",
            "severity": "low",
            "categories": [],
        }
        for i in range(issue_count)
    ]
    assert payload["new_issues"] == ([] if summary_store_fails else expected[:1])
    assert payload["updated_issues"] == ([] if summary_store_fails else expected[1:])


@pytest.mark.parametrize("workspaces_enabled", [False, True])
def test_executor_submission_failure_ends_the_detection_run(
    db_uri, monkeypatch, workspaces_enabled
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None
    store_class = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_class(db_uri)
    with ServerWorkspaceContext(workspace):
        client = MlflowClient(tracking_uri=db_uri)
        experiment_id = client.create_experiment("local-submission-failure")
        run_id = client.create_run(experiment_id).info.run_id
        submitted = store.create_job(
            "invoke_issue_detection", json.dumps({"experiment_id": experiment_id, "run_id": run_id})
        )
        store.start_job(submitted.job_id)
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map,
        submitted.job_name,
        "mlflow.genai.discovery.job.invoke_issue_detection_job",
    )
    executor = mock.Mock(config=JobExecutorConfig(default_timeout=60.0))
    executor.submit_job.side_effect = RuntimeError("synthetic setup failure")
    scheduler = _JobScheduler(store, executor, lease_duration=60.0)

    with mock.patch(
        "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
    ) as deliver:
        assert scheduler._start_worker(submitted, workspace, threading.Semaphore(), None, executor)
        scheduler.join(timeout=10)

    with ServerWorkspaceContext(workspace):
        assert store.get_job(submitted.job_id).status == JobStatus.FAILED
        assert client.get_run(run_id).info.status == "FAILED"
    executor.submit_job.assert_called_once()
    executor.wait_for_job.assert_not_called()
    deliver.assert_called_once()
    assert deliver.call_args.args[0]["run_id"] == run_id
    assert deliver.call_args.args[0]["outcome"] == "FAILED"
    assert deliver.call_args.args[0]["experiment_name"] == "local-submission-failure"


@pytest.mark.parametrize("stage", ["summaries", "checkpoint"])
@pytest.mark.parametrize("job_status", [JobStatus.CANCELED, JobStatus.TIMEOUT])
def test_interrupted_completion_preserves_an_active_run_until_reconciliation(
    db_uri, monkeypatch, make_trace, stage, job_status
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    trace = make_trace()
    experiment_id = trace.info.experiment_id
    run_id = client.create_run(experiment_id, tags={"total_traces": "1"}).info.run_id
    checkpoint = []

    def interrupt(*args, **kwargs):
        assert client.get_run(run_id).info.status == "RUNNING"
        raise KeyboardInterrupt("worker stopped")

    def save_checkpoint():
        if stage == "checkpoint":
            interrupt()
        checkpoint.append("saved")

    # Keep the pipeline and run store real; only the judge's evaluation and verdict are stubbed.
    with (
        mock.patch.object(client, "link_traces_to_run"),
        mock.patch.object(client._tracing_client, "batch_get_traces", return_value=[trace]),
        mock.patch("mlflow.genai.discovery.pipeline.verify_scorer"),
        mock.patch("mlflow.genai.discovery.pipeline.mlflow.genai.evaluate") as evaluate,
        mock.patch(
            "mlflow.genai.discovery.pipeline.extract_failing_traces",
            return_value=_TriageResult([], {}, {}),
        ),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
        ) as deliver,
    ):
        evaluate.return_value.run_id = run_id
        with monkeypatch.context() as worker:
            worker.setenv("_MLFLOW_SERVER_JOB_ID", "job-1")
            if stage == "summaries":
                worker.setattr(client, "log_batch", interrupt)
            with pytest.raises(KeyboardInterrupt, match="worker stopped"):
                _detect_issues_into_run(
                    client,
                    experiment_id,
                    [trace.info.trace_id],
                    ["correctness"],
                    run_id,
                    "openai:/gpt-5-mini",
                    on_success=save_checkpoint,
                )
        assert client.get_run(run_id).info.status == "RUNNING"
        assert checkpoint == []
        deliver.assert_not_called()

        finalize_detection_job(_job(status=job_status, run_id=run_id, experiment_id=experiment_id))

    expected_status = "KILLED" if job_status == JobStatus.CANCELED else "FAILED"
    assert client.get_run(run_id).info.status == expected_status
    if job_status == JobStatus.CANCELED:
        deliver.assert_not_called()
        return
    deliver.assert_called_once()
    assert deliver.call_args.args[0]["outcome"] == "FAILED"


@pytest.mark.parametrize("workspaces_enabled", [False, True])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("recovery_response", ["confirmed", "reattach", "missing", "error"])
def test_canceled_recovery_job_is_reconciled_only_after_backend_shutdown(
    db_uri, monkeypatch, workspaces_enabled, restart, recovery_response
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None
    store_class = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_class(db_uri)
    with ServerWorkspaceContext(workspace):
        client = MlflowClient(tracking_uri=db_uri)
        experiment_id = client.create_experiment("canceled-recovery")
        run_id = client.create_run(experiment_id).info.run_id
        submitted = store.create_job(
            "invoke_issue_detection", json.dumps({"experiment_id": experiment_id, "run_id": run_id})
        )
        monkeypatch.setitem(
            _job_name_to_fn_fullname_map,
            submitted.job_name,
            "mlflow.genai.discovery.job.invoke_issue_detection_job",
        )
        executor = mock.Mock()
        executor.wait_for_job.side_effect = RuntimeError("monitoring lost")
        scheduler = _JobScheduler(store, executor, lease_duration=None)
        with (
            mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
            mock.patch("mlflow.server.handlers._get_job_store", return_value=store),
            mock.patch(
                "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
            ) as deliver,
        ):
            assert scheduler.tick() == 1
            scheduler.join(timeout=10)
            assert store.get_job(submitted.job_id).status == JobStatus.NEEDS_RECOVERY
            cancel_job(submitted.job_id)
            assert client.get_run(run_id).info.status == "RUNNING"
            deliver.assert_not_called()
            stopped = []
            shutdown_confirmed = recovery_response == "confirmed"

            def recover(job_ids):
                assert job_ids == [submitted.job_id]
                assert client.get_run(run_id).info.status == "RUNNING"
                if not shutdown_confirmed:
                    if recovery_response == "error":
                        raise RuntimeError("backend unavailable")
                    if recovery_response == "missing":
                        return []
                    return [JobRecoveryResult(submitted.job_id, "reattach")]
                stopped.append(True)
                return [JobRecoveryResult(submitted.job_id, "requeue")]

            executor.recover_jobs.side_effect = recover
            monkeypatch.setenv("_MLFLOW_SERVER_UP_TIME", str(submitted.creation_time + 1))

            if restart:
                scheduler = _JobScheduler(store, executor, lease_duration=None)
                _recover_orphaned_executor_jobs(store, executor, scheduler=scheduler)

            def reconcile():
                scheduler.tick()

            reconcile()
            if not shutdown_confirmed:
                assert client.get_run(run_id).info.status == "RUNNING"
                assert stopped == []
                deliver.assert_not_called()
                scheduler.join(timeout=0.01)
                scheduler.mark_orphans_for_recovery()
                assert store.get_job(submitted.job_id).status == JobStatus.CANCELED
                shutdown_confirmed = True
                reconcile()

            assert stopped == [True]
            assert store.get_job(submitted.job_id).status == JobStatus.CANCELED
            assert client.get_run(run_id).info.status == "KILLED"
            deliver.assert_not_called()
            # A later tick or restart leaves the terminal run alone.
            reconcile()
            deliver.assert_not_called()


@pytest.mark.parametrize("workspaces_enabled", [False, True])
@pytest.mark.parametrize("receipt_write_fails", [False, True])
def test_pending_delivery_and_receipt_retries_do_not_repeat_notifications(
    db_uri, monkeypatch, workspaces_enabled, receipt_write_fails
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_LOGGING", "true")
    workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None
    future = Future()
    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store"),
        mock.patch(
            "mlflow.webhooks.delivery._deliver_webhook_impl", return_value=[future]
        ) as deliver,
    ):
        with ServerWorkspaceContext(workspace):
            client = MlflowClient(tracking_uri=db_uri)
            tracking_store = client._tracking_client.store
            experiment_id = client.create_experiment("notification-receipt")
            run_id = client.create_run(experiment_id).info.run_id
            client.set_terminated(run_id, "FINISHED")
            job = _job(run_id=run_id, experiment_id=experiment_id)

            assert not _notify_run_completed(client, run_id, wait=False)
            assert not finalize_detection_job(job, only_active=True)
            assert detection_job_needs_reconciliation(job)
            assert "mlflow.issueDetection.completionWebhookDispatched" not in (
                client.get_run(run_id).data.tags
            )
            deliver.assert_called_once()

        with (
            mock.patch.object(client, "set_tag", wraps=client.set_tag) as write_receipt,
            # The receipt must persist even when the optional async logging queue is unavailable.
            mock.patch.object(
                tracking_store,
                "set_tag_async",
                side_effect=RuntimeError("async logging unavailable"),
            ),
        ):
            if receipt_write_fails:
                write_receipt.side_effect = RuntimeError("receipt store unavailable")
            # Delivery callbacks run outside the runner's workspace context.
            worker = threading.Thread(
                target=future.set_result, args=(None,), name="webhook-test-completion"
            )
            worker.start()
            worker.join(timeout=10)
            assert not worker.is_alive()
            write_receipt.assert_called_once()

        with ServerWorkspaceContext(workspace):
            assert detection_job_needs_reconciliation(job) == receipt_write_fails
            assert finalize_detection_job(job, only_active=True)
            assert not detection_job_needs_reconciliation(job)
            assert (
                client.get_run(run_id).data.tags[
                    "mlflow.issueDetection.completionWebhookDispatched"
                ]
                == "true"
            )
            deliver.assert_called_once()


def test_failed_notification_queueing_remains_recoverable(db_uri, monkeypatch):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    client = MlflowClient(tracking_uri=db_uri)
    experiment_id = client.create_experiment("notification-queue-retry")
    run_id = client.create_run(experiment_id).info.run_id
    client.set_terminated(run_id, "FAILED")
    job = _job(run_id=run_id, experiment_id=experiment_id)
    with (
        mock.patch("mlflow.server.handlers._get_model_registry_store"),
        mock.patch(
            "mlflow.webhooks.delivery._deliver_webhook_impl",
            side_effect=[RuntimeError("delivery queue unavailable"), []],
        ) as deliver,
    ):
        assert not finalize_detection_job(job, only_active=True)
        assert detection_job_needs_reconciliation(job)
        assert finalize_detection_job(job, only_active=True)
        assert not detection_job_needs_reconciliation(job)
        assert deliver.call_count == 2
    assert client.get_run(run_id).info.status == "FAILED"


@pytest.mark.parametrize("workspaces_enabled", [False, True])
@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("run_status", ["FINISHED", "FAILED"])
def test_canceled_recovery_announces_terminal_runs_once(
    db_uri, monkeypatch, workspaces_enabled, restart, run_status
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None
    store_class = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_class(db_uri)
    with ServerWorkspaceContext(workspace):
        client = MlflowClient(tracking_uri=db_uri)
        experiment_id = client.create_experiment("terminal-cancellation-recovery")
        run_id = client.create_run(experiment_id).info.run_id
        submitted = store.create_job(
            "invoke_issue_detection", json.dumps({"experiment_id": experiment_id, "run_id": run_id})
        )
        monkeypatch.setitem(
            _job_name_to_fn_fullname_map,
            submitted.job_name,
            "mlflow.genai.discovery.job.invoke_issue_detection_job",
        )
        executor = mock.Mock()
        executor.wait_for_job.side_effect = RuntimeError("monitoring lost")
        executor.recover_jobs.return_value = [JobRecoveryResult(submitted.job_id, "requeue")]
        scheduler = _JobScheduler(store, executor, lease_duration=None)
        with (
            mock.patch("mlflow.server.jobs._get_job_store", return_value=store),
            mock.patch("mlflow.server.handlers._get_job_store", return_value=store),
            mock.patch(
                "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook",
                return_value=[],
            ) as deliver,
        ):
            assert scheduler.tick() == 1
            scheduler.join(timeout=10)
            assert store.get_job(submitted.job_id).status == JobStatus.NEEDS_RECOVERY
            cancel_job(submitted.job_id)
            with monkeypatch.context() as worker:
                worker.setenv("_MLFLOW_SERVER_JOB_ID", submitted.job_id)
                client.set_terminated(run_id, run_status)
                _notify_run_completed(client, run_id)
            deliver.assert_not_called()
            monkeypatch.setenv("_MLFLOW_SERVER_UP_TIME", str(submitted.creation_time + 1))
            if restart:
                scheduler = _JobScheduler(store, executor, lease_duration=None)
                _recover_orphaned_executor_jobs(store, executor, scheduler=scheduler)

            scheduler.tick()

            deliver.assert_called_once()
            assert deliver.call_args.args[0]["run_id"] == run_id
            assert deliver.call_args.args[0]["outcome"] == (
                "COMPLETED" if run_status == "FINISHED" else "FAILED"
            )
            run = client.get_run(run_id)
            assert run.info.status == run_status
            assert run.data.tags["mlflow.issueDetection.completionWebhookDispatched"] == "true"
            assert store.get_job(submitted.job_id).status == JobStatus.CANCELED

            scheduler.tick()
            scheduler = _JobScheduler(store, executor, lease_duration=None)
            _recover_orphaned_executor_jobs(store, executor, scheduler=scheduler)
            scheduler.tick()
            deliver.assert_called_once()


@pytest.mark.parametrize("workspaces_enabled", [False, True])
@pytest.mark.parametrize("recovered", [False, True])
def test_scheduled_exclusivity_cancellation_ends_a_previous_attempts_run(
    db_uri, monkeypatch, workspaces_enabled, recovered
):
    monkeypatch.setenv(BACKEND_STORE_URI_ENV_VAR, db_uri)
    monkeypatch.setenv("MLFLOW_ENABLE_WORKSPACES", str(workspaces_enabled).lower())
    workspace = DEFAULT_WORKSPACE_NAME if workspaces_enabled else None
    store_class = WorkspaceAwareSqlAlchemyJobStore if workspaces_enabled else SqlAlchemyJobStore
    store = store_class(db_uri)
    monkeypatch.setitem(
        _job_name_to_fn_fullname_map,
        "scheduled_issue_detection",
        "mlflow.genai.discovery.job.run_scheduled_issue_detection_job",
    )
    executor = mock.Mock(config=JobExecutorConfig(default_timeout=60.0))
    with (
        ServerWorkspaceContext(workspace),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
        ) as deliver,
    ):
        client = MlflowClient(tracking_uri=db_uri)
        experiment_id = client.create_experiment("scheduled-exclusivity")
        params = json.dumps({"experiment_id": experiment_id})
        submitted = store.create_job("scheduled_issue_detection", params, timeout=60.0)
        run_id = None
        if recovered:
            store.start_job(submitted.job_id)
            run_id = client.create_run(
                experiment_id, tags={MLFLOW_ISSUE_DETECTION_JOB_ID: submitted.job_id}
            ).info.run_id
            executor.recover_jobs.return_value = [JobRecoveryResult(submitted.job_id, "requeue")]
            monkeypatch.setenv("_MLFLOW_SERVER_UP_TIME", str(submitted.creation_time + 1))
            _recover_orphaned_executor_jobs(store, executor)
            assert store.get_job(submitted.job_id).status == JobStatus.PENDING
            assert client.get_run(run_id).info.status == "RUNNING"

        holder = store.create_job("scheduled_issue_detection", params, timeout=60.0)
        store.start_job(holder.job_id)
        scheduler = _JobScheduler(store, executor, lease_duration=60.0)
        lock_key = scheduler._exclusive_lock_key(holder, workspace)
        lock = scheduler._lock_manager.acquire_exclusive_lock(lock_key, holder.job_id)
        assert lock is not None
        try:
            assert scheduler.tick() == 0
            assert store.get_job(submitted.job_id).status == JobStatus.CANCELED
            assert store.get_job(holder.job_id).status == JobStatus.RUNNING
            if recovered:
                assert client.get_run(run_id).info.status == "KILLED"
                executor.recover_jobs.assert_called_once_with([submitted.job_id])
            else:
                assert client.search_runs([experiment_id]) == []
            executor.submit_job.assert_not_called()
            executor.wait_for_job.assert_not_called()
            deliver.assert_not_called()
        finally:
            scheduler._release_lock(lock)
