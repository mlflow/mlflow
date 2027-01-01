import time
import weakref
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from unittest import mock

import pytest

from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.telemetry.client import (
    TelemetryClient,
    _fetch_server_info,
    get_telemetry_client,
    set_telemetry_client,
)
from mlflow.telemetry.events import CreateLoggedModelEvent, Event
from mlflow.telemetry.schemas import Status
from mlflow.telemetry.track import (
    _is_telemetry_disabled_for_event,
    _record_event,
    record_usage_event,
)
from mlflow.telemetry.utils import is_telemetry_disabled
from mlflow.tracking._tracking_service.utils import _use_tracking_uri
from mlflow.version import VERSION


class TestEvent(Event):
    name = "test_event"


class ResultParsingEvent(Event):
    name = "result_parsing_event"

    @classmethod
    def parse_result(cls, result):
        # Like genai_evaluate, this can't handle the missing result of a failed call.
        _, telemetry_data = result
        return telemetry_data


class DatabricksOnlyEvent(Event):
    name = "databricks_only_event"
    databricks_only = True


def test_record_usage_event(mock_requests, mock_telemetry_client: TelemetryClient):
    @record_usage_event(TestEvent)
    def succeed_func():
        # sleep to make sure duration_ms > 0
        time.sleep(0.01)
        return True

    @record_usage_event(TestEvent)
    def fail_func():
        time.sleep(0.01)
        raise ValueError("test")

    with mock.patch(
        "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
    ):
        succeed_func()
        with pytest.raises(ValueError, match="test"):
            fail_func()

    mock_telemetry_client.flush()

    records = [
        record["data"] for record in mock_requests if record["data"]["event_name"] == TestEvent.name
    ]
    assert len(records) == 2
    succeed_record = records[0]
    assert succeed_record["schema_version"] == 2
    assert succeed_record["event_name"] == TestEvent.name
    assert succeed_record["status"] == Status.SUCCESS.value
    assert succeed_record["params"] is None
    assert succeed_record["duration_ms"] > 0

    fail_record = records[1]
    assert fail_record["schema_version"] == 2
    assert fail_record["event_name"] == TestEvent.name
    assert fail_record["status"] == Status.FAILURE.value
    assert fail_record["params"] is None
    assert fail_record["duration_ms"] > 0

    telemetry_info = mock_telemetry_client.info
    assert telemetry_info.items() <= succeed_record.items()
    assert telemetry_info.items() <= fail_record.items()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (KeyboardInterrupt, Status.CANCELED),
        (AsyncCancelledError, Status.CANCELED),
        (FutureCancelledError, Status.CANCELED),
        (SystemExit, Status.FAILURE),
        (GeneratorExit, Status.FAILURE),
    ],
)
def test_record_usage_event_interruption_propagates(
    error, status, mock_requests, mock_telemetry_client
):
    @record_usage_event(TestEvent)
    def cancel_func():
        raise error("canceled")

    with (
        mock.patch(
            "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
        ) as mock_get_client,
        pytest.raises(error, match="canceled"),
    ):
        cancel_func()
    mock_get_client.assert_called()

    mock_telemetry_client.flush()
    records = [
        record["data"] for record in mock_requests if record["data"]["event_name"] == TestEvent.name
    ]
    assert len(records) == 1
    assert records[0]["status"] == status.value


@pytest.mark.parametrize(
    ("status", "success", "expected"),
    [
        (None, True, Status.SUCCESS),
        (None, False, Status.FAILURE),
        (Status.CANCELED, True, Status.CANCELED),
    ],
)
def test_record_event_status(status, success, expected, mock_requests, mock_telemetry_client):
    with mock.patch(
        "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
    ) as get_client:
        _record_event(TestEvent, {}, status=status, success=success, duration_ms=None)
    get_client.assert_called()
    mock_telemetry_client.flush()
    records = [
        record["data"] for record in mock_requests if record["data"]["event_name"] == TestEvent.name
    ]
    assert len(records) == 1
    assert records[0]["status"] == expected.value
    assert records[0]["duration_ms"] is None


def test_backend_store_info(tmp_path, mock_telemetry_client: TelemetryClient, monkeypatch):
    sqlite_uri = f"sqlite:///{tmp_path.joinpath('test.db')}"
    with _use_tracking_uri(sqlite_uri):
        mock_telemetry_client._update_backend_store()
    assert mock_telemetry_client.info["tracking_uri_scheme"] == "sqlite"

    with _use_tracking_uri(tmp_path):
        mock_telemetry_client._update_backend_store()
    assert mock_telemetry_client.info["tracking_uri_scheme"] == "file"

    # Verify ws_enabled reflects MLFLOW_WORKSPACE env var
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    mock_telemetry_client._update_backend_store()
    assert mock_telemetry_client.info["ws_enabled"] is False

    monkeypatch.setenv("MLFLOW_WORKSPACE", "my-workspace")
    mock_telemetry_client._update_backend_store()
    assert mock_telemetry_client.info["ws_enabled"] is True


@pytest.mark.parametrize(
    ("scheme", "store_type", "expected_scheme"),
    [
        ("http", "FileStore", "http-file"),
        ("http", "SqlStore", "http-sql"),
        ("https", "FileStore", "https-file"),
        ("https", "SqlStore", "https-sql"),
        ("http", None, "http"),
        ("https", None, "https"),
    ],
)
def test_backend_store_info_http_scheme_enrichment(
    mock_telemetry_client: TelemetryClient,
    scheme: str,
    store_type: str | None,
    expected_scheme: str,
):
    server_info = {"store_type": store_type} if store_type else None
    with (
        mock.patch(
            "mlflow.telemetry.client._get_tracking_uri_info",
            return_value=(scheme, True),
        ) as mock_uri_info,
        mock.patch(
            "mlflow.telemetry.client._fetch_server_info",
            return_value=server_info,
        ) as mock_fetch,
    ):
        mock_telemetry_client._update_backend_store()

    assert mock_telemetry_client.info["tracking_uri_scheme"] == expected_scheme
    mock_uri_info.assert_called_once()
    mock_fetch.assert_called_once()


def test_backend_store_info_http_scheme_enrichment_cached(
    mock_telemetry_client: TelemetryClient,
):
    mock_response = mock.Mock(
        status_code=200, json=mock.Mock(return_value={"store_type": "SqlStore"})
    )
    with (
        mock.patch(
            "mlflow.telemetry.client._get_tracking_uri_info",
            return_value=("http", True),
        ) as mock_uri_info,
        mock.patch(
            "mlflow.utils.server_info.http_request",
            return_value=mock_response,
        ) as mock_req,
    ):
        mock_telemetry_client._update_backend_store()
        mock_telemetry_client._update_backend_store()

    assert mock_telemetry_client.info["tracking_uri_scheme"] == "http-sql"
    assert mock_uri_info.call_count == 2
    # Successful responses are shared through the centralized server-info cache.
    mock_req.assert_called_once()


def test_backend_store_info_http_scheme_enrichment_per_uri(
    mock_telemetry_client: TelemetryClient,
):
    uri_to_server_info = {
        "http://server-a:5000": {"store_type": "FileStore"},
        "http://server-b:5000": {"store_type": "SqlStore"},
    }

    with (
        mock.patch(
            "mlflow.telemetry.client._get_tracking_uri_info",
            return_value=("http", True),
        ) as mock_uri_info,
        mock.patch(
            "mlflow.telemetry.client._fetch_server_info",
            side_effect=uri_to_server_info.get,
        ) as mock_fetch,
    ):
        with _use_tracking_uri("http://server-a:5000"):
            mock_telemetry_client._update_backend_store()
        assert mock_telemetry_client.info["tracking_uri_scheme"] == "http-file"

        with _use_tracking_uri("http://server-b:5000"):
            mock_telemetry_client._update_backend_store()
        assert mock_telemetry_client.info["tracking_uri_scheme"] == "http-sql"

    assert mock_uri_info.call_count == 2
    assert mock_fetch.call_count == 2


@pytest.mark.parametrize(
    ("status_code", "json_body", "expected"),
    [
        (200, {"store_type": "FileStore"}, {"store_type": "FileStore"}),
        (200, {"store_type": "SqlStore"}, {"store_type": "SqlStore"}),
        (200, {}, {}),
        (404, None, None),
    ],
)
def test_fetch_server_info(
    status_code: int,
    json_body: dict[str, str | None] | None,
    expected: dict[str, str | None] | None,
):
    mock_response = mock.Mock(status_code=status_code)
    if json_body is not None:
        mock_response.json.return_value = json_body

    with mock.patch(
        "mlflow.utils.server_info.http_request",
        return_value=mock_response,
    ) as mock_req:
        result = _fetch_server_info("http://localhost:5000")

    assert result == expected
    mock_req.assert_called_once()


def test_fetch_server_info_connection_error():
    with mock.patch(
        "mlflow.utils.server_info.http_request",
        side_effect=ConnectionError,
    ) as mock_req:
        assert _fetch_server_info("http://localhost:5000") is None
        assert _fetch_server_info("http://localhost:5000") is None

    mock_req.assert_called_once()


def test_fetch_server_info_caches_non_200_response():
    mock_response = mock.Mock(status_code=404)

    with mock.patch(
        "mlflow.utils.server_info.http_request",
        return_value=mock_response,
    ) as mock_req:
        assert _fetch_server_info("http://localhost:5000") is None
        assert _fetch_server_info("http://localhost:5000") is None

    mock_req.assert_called_once()


def test_fetch_server_info_caches_invalid_json_failure():
    mock_response = mock.Mock(status_code=200)
    mock_response.json.side_effect = ValueError("bad json")

    with mock.patch(
        "mlflow.utils.server_info.http_request",
        return_value=mock_response,
    ) as mock_req:
        assert _fetch_server_info("http://localhost:5000") is None
        assert _fetch_server_info("http://localhost:5000") is None

    mock_req.assert_called_once()


def test_fetch_server_info_caches_successful_responses():
    mock_response = mock.Mock(status_code=200)
    mock_response.json.return_value = {"store_type": "SqlStore"}

    with mock.patch(
        "mlflow.utils.server_info.http_request",
        return_value=mock_response,
    ) as mock_req:
        assert _fetch_server_info("http://localhost:5000") == {"store_type": "SqlStore"}
        assert _fetch_server_info("http://localhost:5000") == {"store_type": "SqlStore"}

    mock_req.assert_called_once()


def test_fetch_server_info_keeps_distinct_effective_uris_separate():
    mock_response = mock.Mock(status_code=200)
    mock_response.json.return_value = {"store_type": "SqlStore"}

    with mock.patch(
        "mlflow.utils.server_info.http_request",
        return_value=mock_response,
    ) as mock_req:
        _fetch_server_info("http://localhost:5000")
        _fetch_server_info("http://localhost:5000/mlflow")

    assert mock_req.call_count == 2


@pytest.mark.parametrize(
    ("env_var", "value", "expected_result"),
    [
        (MLFLOW_DISABLE_TELEMETRY.name, "true", None),
        (MLFLOW_DISABLE_TELEMETRY.name, "false", TelemetryClient),
        ("DO_NOT_TRACK", "true", None),
        ("DO_NOT_TRACK", "1", None),
        ("DO_NOT_TRACK", "false", TelemetryClient),
        ("DO_NOT_TRACK", "0", TelemetryClient),
    ],
)
def test_record_usage_event_respect_env_var(
    monkeypatch, env_var, value, expected_result, bypass_env_check
):
    monkeypatch.setenv(env_var, value)
    # mimic the behavior of `import mlflow`
    set_telemetry_client()
    telemetry_client = get_telemetry_client()
    if expected_result is None:
        assert is_telemetry_disabled() is True
        assert telemetry_client is None
    else:
        assert isinstance(telemetry_client, expected_result)
        telemetry_client._clean_up()


def test_record_usage_event_update_env_var_after_import(
    monkeypatch, mock_requests, mock_telemetry_client
):
    assert isinstance(mock_telemetry_client, TelemetryClient)

    @record_usage_event(TestEvent)
    def test_func():
        pass

    with mock.patch(
        "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
    ):
        test_func()

        mock_telemetry_client.flush()
        events = {record["data"]["event_name"] for record in mock_requests}
        assert TestEvent.name in events
        mock_requests.clear()

        monkeypatch.setenv("MLFLOW_DISABLE_TELEMETRY", "true")
        test_func()
        # no new record should be added
        assert len(mock_requests) == 0


@pytest.mark.no_mock_requests_get
def test_is_telemetry_disabled_for_event():
    def mock_requests_get(*args, **kwargs):
        time.sleep(1)
        return mock.Mock(
            status_code=200,
            json=mock.Mock(
                return_value={
                    "mlflow_version": VERSION,
                    "disable_telemetry": False,
                    "ingestion_url": "http://localhost:9999",
                    "rollout_percentage": 100,
                    "disable_events": ["test_event"],
                }
            ),
        )

    with mock.patch("mlflow.telemetry.client.requests.get", side_effect=mock_requests_get):
        client = TelemetryClient()
        assert client is not None
        client.activate()
        assert client.config is None
        with mock.patch("mlflow.telemetry.track.get_telemetry_client", return_value=client):
            # do not skip when config is not fetched yet
            assert _is_telemetry_disabled_for_event(TestEvent) is False
            assert _is_telemetry_disabled_for_event(TestEvent) is False
            time.sleep(2)
            assert client._is_config_fetched is True
            assert client.config is not None
            # event not in disable_events, do not skip
            assert _is_telemetry_disabled_for_event(CreateLoggedModelEvent) is False
            # event in disable_events, skip
            assert _is_telemetry_disabled_for_event(TestEvent) is True
        # clean up
        client._clean_up()

    # test telemetry disabled after config is fetched
    def mock_requests_get(*args, **kwargs):
        time.sleep(1)
        return mock.Mock(status_code=403)

    with mock.patch("mlflow.telemetry.client.requests.get", side_effect=mock_requests_get):
        client = TelemetryClient()
        assert client is not None
        client.activate()
        assert client.config is None
        with (
            mock.patch("mlflow.telemetry.track.get_telemetry_client", return_value=client),
            mock.patch(
                "mlflow.telemetry.client._set_telemetry_client"
            ) as mock_set_telemetry_client,
        ):
            # do not skip when config is not fetched yet
            assert _is_telemetry_disabled_for_event(CreateLoggedModelEvent) is False
            assert _is_telemetry_disabled_for_event(TestEvent) is False
            time.sleep(2)
            assert client._is_config_fetched is True
            assert client.config is None
            # global telemetry client is set to None when telemetry is disabled
            mock_set_telemetry_client.assert_called_once_with(None)
        # clean up
        client._clean_up()


def test_record_usage_event_keeps_failure_when_result_parsing_needs_a_result(
    mock_requests, mock_telemetry_client
):
    @record_usage_event(ResultParsingEvent)
    def succeed_func():
        return None, {"count": 1}

    @record_usage_event(ResultParsingEvent)
    def fail_func():
        raise ValueError("test")

    with mock.patch(
        "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
    ):
        succeed_func()
        with pytest.raises(ValueError, match="test"):
            fail_func()

    mock_telemetry_client.flush()
    records = [
        record["data"]
        for record in mock_requests
        if record["data"]["event_name"] == ResultParsingEvent.name
    ]
    assert [(r["status"], r["params"]) for r in records] == [
        (Status.SUCCESS.value, '{"count": 1}'),
        (Status.FAILURE.value, None),
    ]


@pytest.fixture
def forwarding_to_databricks():
    with mock.patch("mlflow.telemetry.track._is_forwarding_to_databricks", return_value=True):
        yield


def test_record_usage_event_classifies_failures(mock_telemetry_client, forwarding_to_databricks):
    @record_usage_event(DatabricksOnlyEvent)
    def succeed_func():
        return True

    @record_usage_event(DatabricksOnlyEvent)
    def fail_func():
        raise MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)

    with (
        mock.patch(
            "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
        ),
        mock.patch.object(mock_telemetry_client, "add_record") as add_record,
    ):
        succeed_func()
        with pytest.raises(MlflowException, match="not found"):
            fail_func()

    succeed_record, fail_record = (call.args[0] for call in add_record.call_args_list)
    assert succeed_record.databricks_only
    assert succeed_record.error_info is None
    assert fail_record.databricks_only
    assert fail_record.error_info == {
        "exception_type": "MLFLOW_EXCEPTION",
        "error_code": "RESOURCE_DOES_NOT_EXIST",
        "sqlstate": "KAM00",
        "error_class": "RESOURCE_NOT_FOUND",
    }


def test_record_event_sets_databricks_only(mock_telemetry_client, forwarding_to_databricks):
    with (
        mock.patch(
            "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
        ),
        mock.patch.object(mock_telemetry_client, "add_record") as add_record,
    ):
        _record_event(DatabricksOnlyEvent, {})
        _record_event(TestEvent, {})

    assert [call.args[0].databricks_only for call in add_record.call_args_list] == [True, False]


@pytest.mark.parametrize(
    ("tracking_uri", "recorded"), [("databricks", True), ("sqlite:///x.db", False)]
)
def test_databricks_only_events_are_only_recorded_when_forwarding(
    tracking_uri, recorded, mock_telemetry_client
):
    @record_usage_event(DatabricksOnlyEvent)
    def tracked_func():
        return True

    with (
        _use_tracking_uri(tracking_uri),
        mock.patch(
            "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
        ),
        mock.patch.object(mock_telemetry_client, "add_record") as add_record,
    ):
        tracked_func()
        _record_event(DatabricksOnlyEvent, {})

    assert add_record.call_count == (2 if recorded else 0)


def test_record_usage_event_releases_the_failed_call_frame(mock_telemetry_client):
    class Payload:
        pass

    payload_ref = None

    @record_usage_event(TestEvent)
    def fail_func():
        nonlocal payload_ref
        payload = Payload()
        payload_ref = weakref.ref(payload)
        raise ValueError("test")

    with mock.patch(
        "mlflow.telemetry.track.get_telemetry_client", return_value=mock_telemetry_client
    ):
        try:
            fail_func()
        except ValueError:
            pass

    assert payload_ref() is None
