import json
import os
from unittest import mock

import pytest

from mlflow import MlflowClient
from mlflow.entities._job_status import JobStatus
from mlflow.entities.run_status import RunStatus
from mlflow.exceptions import MlflowException
from mlflow.genai.discovery.checkpoint import MAX_SCHEDULED_SESSION_SAMPLE_SIZE
from mlflow.genai.discovery.job import (
    _fetch_provider_credentials,
    end_cancelled_detection_run,
    invoke_issue_detection_job,
)
from mlflow.server.constants import BACKEND_STORE_URI_ENV_VAR
from mlflow.server.jobs import cancel_job
from mlflow.store.jobs.sqlalchemy_store import SqlAlchemyJobStore
from mlflow.utils.mlflow_tags import (
    MLFLOW_ISSUE_DETECTION_ERROR,
    MLFLOW_ISSUE_DETECTION_JOB_ID,
    MLFLOW_ISSUE_DETECTION_TRIGGER,
    MLFLOW_ISSUE_DETECTION_TRIGGER_SCHEDULE,
    MLFLOW_RUN_TYPE,
    MLFLOW_RUN_TYPE_ISSUE_DETECTION,
)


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
        ("gemini", {"api_key": "test-key"}, {}, {"GEMINI_API_KEY": "test-key"}),
        (
            "azure",
            {"api_key": "test-key"},
            {"api_base": "https://my-resource.openai.azure.com", "api_version": "2024-02-01"},
            {
                "AZURE_API_KEY": "test-key",
                "AZURE_API_BASE": "https://my-resource.openai.azure.com",
                "AZURE_API_VERSION": "2024-02-01",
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
    assert credentials == {}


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
    assert credentials == {
        "AWS_ACCESS_KEY_ID": "access-key",
        "AWS_SECRET_ACCESS_KEY": "secret-key",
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
def job_notifies(monkeypatch):
    # A job the server runs is handed the backend store's URI; that is what makes it notify.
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


@pytest.mark.usefixtures("job_notifies")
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


@pytest.mark.usefixtures("job_notifies", "build_payload", "deliver")
def test_a_finished_run_is_announced_after_its_counts_are_recorded():
    # The payload reads the run's tags, so it has to be read once the job has written them.
    mock_client = mock.MagicMock()

    _invoke(mock_client)

    calls = [call[0] for call in mock_client.mock_calls]
    assert calls.index("get_run") > max(
        index for index, name in enumerate(calls) if name in ("set_tag", "set_terminated")
    )


@pytest.mark.usefixtures("build_payload")
def test_a_job_without_the_backend_store_does_not_announce_the_run(monkeypatch, deliver):
    # A job in a job container writes through the server's HTTP API and has no store to read
    # webhooks from.
    monkeypatch.delenv(BACKEND_STORE_URI_ENV_VAR, raising=False)
    mock_client = mock.MagicMock()

    _invoke(mock_client)

    deliver.assert_not_called()
    mock_client.get_run.assert_not_called()


@pytest.mark.usefixtures("job_notifies", "build_payload")
def test_a_run_whose_announcement_fails_still_finishes(deliver):
    deliver.side_effect = RuntimeError("webhook store unreachable")
    mock_client = mock.MagicMock()
    mock_result = _detection_result()

    result = _invoke(mock_client, mock_result)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    assert result["summary"] == mock_result.summary


@pytest.mark.usefixtures("job_notifies")
def test_a_run_is_announced_without_its_experiment_name_when_that_cannot_be_read(
    build_payload, deliver
):
    mock_client = mock.MagicMock()
    mock_client.get_experiment.side_effect = MlflowException("experiment deleted")

    _invoke(mock_client)

    assert build_payload.call_args.kwargs["experiment_name"] is None
    deliver.assert_called_once()


@pytest.mark.usefixtures("job_notifies")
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


@pytest.mark.usefixtures("job_notifies", "build_payload")
def test_a_run_whose_filter_matches_no_traces_is_announced(deliver):
    mock_client = mock.MagicMock()

    with mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]):
        result = _invoke(mock_client, trace_ids=None, filter_string="tags.env = 'nowhere'")

    assert result == {"total_traces_analyzed": 0, "total_cost_usd": 0.0}
    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )
    deliver.assert_called_once()


@pytest.mark.usefixtures("job_notifies", "build_payload")
def test_a_run_whose_announcement_fails_after_sampling_nothing_still_finishes(deliver):
    deliver.side_effect = RuntimeError("webhook store unreachable")
    mock_client = mock.MagicMock()

    with mock.patch("mlflow.genai.discovery.job.sample_traces", return_value=[]):
        _invoke(mock_client, trace_ids=None)

    mock_client.set_terminated.assert_called_once_with(
        "run-123", RunStatus.to_string(RunStatus.FINISHED)
    )


@pytest.mark.usefixtures("job_notifies", "build_payload")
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


@pytest.mark.usefixtures("job_notifies")
def test_cancelling_an_ad_hoc_job_ends_its_run_and_announces_it():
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
    notify.assert_called_once_with(mock_client, "run-123", wait=False)


@pytest.mark.usefixtures("job_notifies")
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
    notify.assert_called_once_with(mock_client, "run-scheduled", wait=False)


@pytest.mark.usefixtures("job_notifies")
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


@pytest.mark.usefixtures("job_notifies")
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
    notify.assert_not_called()


@pytest.mark.usefixtures("job_notifies")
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


@pytest.mark.usefixtures("job_notifies")
def test_a_cancellation_whose_run_cannot_be_ended_does_not_raise():
    mock_client = mock.MagicMock()
    mock_client.get_run.side_effect = MlflowException("store unavailable")

    with mock.patch("mlflow.genai.discovery.job.MlflowClient", return_value=mock_client):
        end_cancelled_detection_run(_job(run_id="run-123"))


@pytest.mark.parametrize("trigger", ["ad hoc", "scheduled"])
def test_cancel_job_ends_the_detection_run_and_sends_a_cancelled_event(
    tmp_path, monkeypatch, trigger
):
    db_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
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
    job_store.start_job(job.job_id)

    with (
        mock.patch("mlflow.server.jobs._get_job_store", return_value=job_store),
        mock.patch(
            "mlflow.genai.discovery.job.deliver_issue_detection_run_completed_webhook"
        ) as deliver,
    ):
        assert cancel_job(job.job_id).status == JobStatus.CANCELED

    assert client.get_run(run_id).info.status == "KILLED"
    payload = deliver.call_args.args[0]
    assert payload["run_id"] == run_id
    assert payload["outcome"] == "CANCELED"
    assert payload["trigger"] == ("SCHEDULED" if trigger == "scheduled" else "ON_DEMAND")
    assert payload["experiment_name"] == "support-agent"
    assert deliver.call_args.kwargs == {"wait": False}
