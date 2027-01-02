import os
from unittest import mock

import httpx
import pytest

from mlflow.entities.run_status import RunStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import MAX_SCHEDULED_SESSION_SAMPLE_SIZE
from mlflow.genai.discovery.job import (
    _fetch_provider_credentials,
    invoke_issue_detection_job,
)
from mlflow.genai.utils.llm_utils import _call_llm
from mlflow.utils.mlflow_tags import MLFLOW_ISSUE_DETECTION_ERROR
from mlflow.utils.providers import _CORE_PROVIDER_ENV_VARS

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


def test_invoke_issue_detection_job_rejects_a_url_model_from_an_unlisted_provider():
    with (
        mock.patch("mlflow.genai.discovery.job.MlflowClient") as mock_client_class,
        mock.patch("mlflow.genai.discovery.job.discover_issues") as mock_discover,
        pytest.raises(MlflowException, match="must be a model name, not a URL"),
    ):
        invoke_issue_detection_job(
            experiment_id="exp-1",
            trace_ids=["trace-1"],
            categories=["correctness"],
            run_id="run-1",
            model="oobabooga:/http://localhost:1234/v1",
        )

    mock_discover.assert_not_called()
    mock_client_class.return_value.set_terminated.assert_called_once_with(
        "run-1", RunStatus.to_string(RunStatus.FAILED)
    )


@pytest.mark.parametrize("provider", _CORE_PROVIDER_ENV_VARS)
def test_a_listed_provider_never_calls_a_url_in_the_model_name(provider, monkeypatch):
    pytest.importorskip("litellm")
    for config in _CORE_PROVIDER_ENV_VARS.values():
        for env_var in config.values() if isinstance(config, dict) else [config]:
            monkeypatch.setenv(env_var, "fake")
    monkeypatch.setenv("AZURE_API_BASE", "https://azure.example.com")
    monkeypatch.delenv("OPENAI_API_BASE")
    monkeypatch.setenv("AWS_REGION_NAME", "us-east-1")
    hosts = []

    def refuse(self, request):
        hosts.append(request.url.host)
        raise httpx.ConnectError("blocked", request=request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)

    # "https" in the path matters: some LiteLLM versions only look for that substring.
    with pytest.raises(Exception, match=r".+"):
        _call_llm(
            f"{provider}:/http://model-url.example.com/https",
            [{"role": "user", "content": "hi"}],
            num_retries=0,
        )

    assert "model-url.example.com" not in hosts
    # LiteLLM refuses these before sending anything.
    assert hosts or provider in {"togetherai", "typesafe", "bedrock"}
