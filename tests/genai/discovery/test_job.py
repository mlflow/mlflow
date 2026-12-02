import os
from unittest import mock

import pytest

from mlflow.entities.run_status import RunStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import MAX_SCHEDULED_SESSION_SAMPLE_SIZE
from mlflow.genai.discovery.job import (
    _fetch_provider_credentials,
    invoke_issue_detection_job,
)
from mlflow.utils.mlflow_tags import MLFLOW_ISSUE_DETECTION_ERROR


@pytest.mark.parametrize(
    ("provider", "secret_value", "auth_config", "expected_credentials"),
    [
        ("openai", {"api_key": "test-key"}, {}, {"OPENAI_API_KEY": "test-key"}),
        (
            "openai",
            {"api_key": "test-key"},
            {"api_base": "https://custom.example.com/v1"},
            {
                "OPENAI_API_KEY": "test-key",
                "OPENAI_API_BASE": "https://custom.example.com/v1",
            },
        ),
        ("anthropic", {"api_key": "test-key"}, {}, {"ANTHROPIC_API_KEY": "test-key"}),
        (
            "gemini",
            {"api_key": "test-key"},
            {},
            # LiteLLM reads GOOGLE_API_KEY ahead of GEMINI_API_KEY, so it is blanked to keep the
            # server's own GOOGLE_API_KEY from overriding the secret's key.
            {"GEMINI_API_KEY": "test-key", "GOOGLE_API_KEY": ""},
        ),
        (
            "azure",
            {"api_key": "test-key"},
            {"api_base": "https://my-resource.openai.azure.com", "api_version": "2024-02-01"},
            {
                "AZURE_API_KEY": "test-key",
                "AZURE_API_BASE": "https://my-resource.openai.azure.com",
                "AZURE_API_VERSION": "2024-02-01",
                "AZURE_OPENAI_API_KEY": "",
                "AZURE_AD_TOKEN": "",
                "AZURE_OPENAI_AD_TOKEN": "",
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
            },
        ),
    ],
)
def test_fetch_provider_credentials_success(
    provider, secret_value, auth_config, expected_credentials
):
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = secret_value
    mock_store.get_secret_info.return_value.auth_config = auth_config
    credentials = _fetch_provider_credentials(mock_store, provider, "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    assert credentials == expected_credentials


def test_fetch_provider_credentials_unknown_provider():
    mock_store = mock.MagicMock()
    with pytest.raises(MlflowException, match="Unknown provider 'unknown'. Supported providers:"):
        _fetch_provider_credentials(mock_store, "unknown", "secret-123")


def test_fetch_provider_credentials_case_insensitive():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {"api_key": "test-key"}
    mock_store.get_secret_info.return_value.auth_config = {}
    credentials = _fetch_provider_credentials(mock_store, "OpenAI", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    assert credentials == {"OPENAI_API_KEY": "test-key"}


def test_fetch_provider_credentials_missing_api_key():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {}
    mock_store.get_secret_info.return_value.auth_config = {}
    credentials = _fetch_provider_credentials(mock_store, "openai", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    # The key is blanked rather than omitted so the job env overrides, rather than inherits,
    # the server's own OPENAI_API_KEY.
    assert credentials == {"OPENAI_API_KEY": ""}


def test_fetch_provider_credentials_api_base_without_key_blanks_key():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {}
    mock_store.get_secret_info.return_value.auth_config = {"api_base": "https://caller.example/v1"}
    credentials = _fetch_provider_credentials(mock_store, "openai", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    # A secret that names a destination but supplies no key must blank OPENAI_API_KEY so the
    # job does not fall back to the server's own key and send it to the caller's destination.
    assert credentials == {"OPENAI_API_BASE": "https://caller.example/v1", "OPENAI_API_KEY": ""}


def test_fetch_provider_credentials_bedrock_missing_optional_token():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {
        "aws_access_key_id": "access-key",
        "aws_secret_access_key": "secret-key",
    }
    mock_store.get_secret_info.return_value.auth_config = {}
    credentials = _fetch_provider_credentials(mock_store, "bedrock", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    # The omitted optional token is blanked so it does not inherit the server's own value;
    # botocore reads an empty AWS_SESSION_TOKEN as unset.
    assert credentials == {
        "AWS_ACCESS_KEY_ID": "access-key",
        "AWS_SECRET_ACCESS_KEY": "secret-key",
        "AWS_SESSION_TOKEN": "",
    }


def test_fetch_provider_credentials_none_auth_config():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {"api_key": "test-key"}
    mock_store.get_secret_info.return_value.auth_config = None
    credentials = _fetch_provider_credentials(mock_store, "openai", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    assert credentials == {"OPENAI_API_KEY": "test-key"}


def test_fetch_provider_credentials_azure_partial_auth_config():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {"api_key": "test-key"}
    mock_store.get_secret_info.return_value.auth_config = {
        "api_base": "https://my-resource.openai.azure.com"
    }
    credentials = _fetch_provider_credentials(mock_store, "azure", "secret-123")
    mock_store._get_decrypted_secret.assert_called_once_with("secret-123")
    mock_store.get_secret_info.assert_called_once_with(secret_id="secret-123")
    assert credentials == {
        "AZURE_API_KEY": "test-key",
        "AZURE_API_BASE": "https://my-resource.openai.azure.com",
        "AZURE_OPENAI_API_KEY": "",
        "AZURE_AD_TOKEN": "",
        "AZURE_OPENAI_AD_TOKEN": "",
    }


def test_fetch_provider_credentials_azure_api_base_without_key_blanks_aliases():
    mock_store = mock.MagicMock()
    mock_store._get_decrypted_secret.return_value = {}
    mock_store.get_secret_info.return_value.auth_config = {
        "api_base": "https://caller.example",
        "api_version": "2024-02-01",
    }
    credentials = _fetch_provider_credentials(mock_store, "azure", "secret-123")
    # LiteLLM's Azure route also reads AZURE_OPENAI_API_KEY and AZURE_AD_TOKEN, and the OpenAI SDK
    # reads AZURE_OPENAI_AD_TOKEN, so all must be blanked too, or the server's own values would be
    # sent to the secret's api_base.
    assert credentials == {
        "AZURE_API_BASE": "https://caller.example",
        "AZURE_API_VERSION": "2024-02-01",
        "AZURE_API_KEY": "",
        "AZURE_OPENAI_API_KEY": "",
        "AZURE_AD_TOKEN": "",
        "AZURE_OPENAI_AD_TOKEN": "",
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
