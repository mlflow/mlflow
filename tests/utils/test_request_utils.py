import socket
import subprocess
import sys
from unittest import mock

import pytest
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from mlflow.utils import request_utils
from mlflow.utils.request_utils import (
    TCPKeepAliveHTTPAdapter,
    _build_socket_options,
)


def test_request_utils_does_not_import_mlflow(tmp_path):
    file_content = f"""
import importlib.util
import os
import sys

file_path = r"{request_utils.__file__}"
module_name = "mlflow.utils.request_utils"

spec = importlib.util.spec_from_file_location(module_name, file_path)
module = importlib.util.module_from_spec(spec)
sys.modules[module_name] = module
spec.loader.exec_module(module)

assert "mlflow" not in sys.modules
assert "mlflow.utils.request_utils" in sys.modules
"""
    test_file = tmp_path.joinpath("test_request_utils_does_not_import_mlflow.py")
    test_file.write_text(file_content)

    subprocess.check_call([sys.executable, str(test_file)])


class IncompleteResponse:
    def __init__(self):
        self.headers = {"Content-Length": "100"}
        raw = mock.MagicMock()
        raw.tell.return_value = 50
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def test_download_chunk_incomplete_read(tmp_path):
    with mock.patch.object(
        request_utils, "cloud_storage_http_request", return_value=IncompleteResponse()
    ):
        download_path = tmp_path / "chunk"
        download_path.touch()
        with pytest.raises(IOError, match="Incomplete read"):
            request_utils.download_chunk(
                range_start=0,
                range_end=999,
                headers={},
                download_path=download_path,
                http_uri="https://example.com",
            )


@pytest.mark.parametrize("verify", [True, False, None])
def test_download_chunk_verify(tmp_path, verify):
    mock_response = mock.MagicMock()
    mock_response.headers = {}
    mock_response.content = b"chunk_data"
    with (
        mock.patch.object(
            request_utils,
            "cloud_storage_http_request",
            return_value=mock.MagicMock(__enter__=mock.MagicMock(return_value=mock_response)),
        ) as mock_http_request,
        mock.patch.object(request_utils, "augmented_raise_for_status"),
    ):
        download_path = tmp_path / "chunk"
        download_path.touch()
        kwargs = {}
        if verify is not None:
            kwargs["verify"] = verify
        request_utils.download_chunk(
            range_start=0,
            range_end=9,
            headers={},
            download_path=download_path,
            http_uri="https://example.com",
            **kwargs,
        )
        if verify is not None:
            assert mock_http_request.call_args.kwargs.get("verify") is verify
        else:
            assert "verify" not in mock_http_request.call_args.kwargs


def _mock_chunk_response(content):
    response = mock.MagicMock()
    response.headers = {"Content-Length": str(len(content))}
    response.raw.tell.return_value = len(content)
    response.content = content
    return mock.MagicMock(__enter__=mock.MagicMock(return_value=response))


@pytest.mark.parametrize(
    ("content", "kwargs"),
    [
        # Server ignored Range and returned the whole object
        (b"0123456789abcdef", {}),
        # Short body whose transport length is complete
        (b"89ab", {}),
        (b"89ab", {"allow_ignored_range": True}),
    ],
)
def test_download_chunk_rejects_length_mismatch(tmp_path, content, kwargs):
    download_path = tmp_path / "chunk"
    download_path.write_bytes(b"01234567\0\0\0\0\0\0\0\0")
    with (
        mock.patch.object(
            request_utils, "cloud_storage_http_request", return_value=_mock_chunk_response(content)
        ) as mock_http_request,
        pytest.raises(IOError, match=r"Received \d+ bytes for range bytes=8-15, expected 8"),
    ):
        request_utils.download_chunk(
            range_start=8,
            range_end=15,
            headers={},
            download_path=download_path,
            http_uri="https://example.com",
            **kwargs,
        )
    mock_http_request.assert_called_once()
    assert download_path.read_bytes() == b"01234567\0\0\0\0\0\0\0\0"


def test_download_chunk_writes_requested_range(tmp_path):
    download_path = tmp_path / "chunk"
    download_path.write_bytes(b"01234567\0\0\0\0\0\0\0\0")
    with mock.patch.object(
        request_utils, "cloud_storage_http_request", return_value=_mock_chunk_response(b"89abcdef")
    ) as mock_http_request:
        request_utils.download_chunk(
            range_start=8,
            range_end=15,
            headers={},
            download_path=download_path,
            http_uri="https://example.com",
        )
    mock_http_request.assert_called_once()
    assert download_path.read_bytes() == b"0123456789abcdef"


def test_download_chunk_allow_ignored_range_accepts_whole_object(tmp_path):
    download_path = tmp_path / "chunk"
    download_path.touch()
    with mock.patch.object(
        request_utils,
        "cloud_storage_http_request",
        return_value=_mock_chunk_response(b"0123456789abcdef"),
    ) as mock_http_request:
        request_utils.download_chunk(
            range_start=0,
            range_end=7,
            headers={},
            download_path=download_path,
            http_uri="https://example.com",
            allow_ignored_range=True,
        )
    mock_http_request.assert_called_once()
    assert download_path.read_bytes() == b"0123456789abcdef"


@pytest.mark.parametrize("env_value", ["0", "false", "False", "FALSE"])
def test_redirects_disabled_if_env_var_set(monkeypatch, env_value):
    monkeypatch.setenv("MLFLOW_ALLOW_HTTP_REDIRECTS", env_value)

    with mock.patch("requests.Session.request") as mock_request:
        mock_request.return_value.status_code = 302
        mock_request.return_value.text = "mock response"

        response = request_utils.cloud_storage_http_request("GET", "http://localhost:5000")

        assert response.text == "mock response"
        mock_request.assert_called_once_with(
            "GET",
            "http://localhost:5000",
            allow_redirects=False,
            timeout=None,
        )


@pytest.mark.parametrize("env_value", ["1", "true", "True", "TRUE"])
def test_redirects_enabled_if_env_var_set(monkeypatch, env_value):
    monkeypatch.setenv("MLFLOW_ALLOW_HTTP_REDIRECTS", env_value)

    with mock.patch("requests.Session.request") as mock_request:
        mock_request.return_value.status_code = 302
        mock_request.return_value.text = "mock response"

        response = request_utils.cloud_storage_http_request(
            "GET",
            "http://localhost:5000",
        )

        assert response.text == "mock response"
        mock_request.assert_called_once_with(
            "GET",
            "http://localhost:5000",
            allow_redirects=True,
            timeout=None,
        )


@pytest.mark.parametrize("env_value", ["0", "false", "False", "FALSE"])
def test_redirect_kwarg_overrides_env_value_false(monkeypatch, env_value):
    monkeypatch.setenv("MLFLOW_ALLOW_HTTP_REDIRECTS", env_value)

    with mock.patch("requests.Session.request") as mock_request:
        mock_request.return_value.status_code = 302
        mock_request.return_value.text = "mock response"

        response = request_utils.cloud_storage_http_request(
            "GET", "http://localhost:5000", allow_redirects=True
        )

        assert response.text == "mock response"
        mock_request.assert_called_once_with(
            "GET",
            "http://localhost:5000",
            allow_redirects=True,
            timeout=None,
        )


@pytest.mark.parametrize("env_value", ["1", "true", "True", "TRUE"])
def test_redirect_kwarg_overrides_env_value_true(monkeypatch, env_value):
    monkeypatch.setenv("MLFLOW_ALLOW_HTTP_REDIRECTS", env_value)

    with mock.patch("requests.Session.request") as mock_request:
        mock_request.return_value.status_code = 302
        mock_request.return_value.text = "mock response"

        response = request_utils.cloud_storage_http_request(
            "GET", "http://localhost:5000", allow_redirects=False
        )

        assert response.text == "mock response"
        mock_request.assert_called_once_with(
            "GET",
            "http://localhost:5000",
            allow_redirects=False,
            timeout=None,
        )


def test_redirects_enabled_by_default():
    with mock.patch("requests.Session.request") as mock_request:
        mock_request.return_value.status_code = 302
        mock_request.return_value.text = "mock response"

        response = request_utils.cloud_storage_http_request(
            "GET",
            "http://localhost:5000",
        )

        assert response.text == "mock response"
        mock_request.assert_called_once_with(
            "GET",
            "http://localhost:5000",
            allow_redirects=True,
            timeout=None,
        )


# --- TCP Keepalive tests ---


def test_build_socket_options_includes_keepalive():
    options = _build_socket_options()
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options


def test_build_socket_options_platform_specific():
    options = _build_socket_options()
    if hasattr(socket, "TCP_KEEPIDLE"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30) in options
    elif hasattr(socket, "TCP_KEEPALIVE"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 30) in options
    if hasattr(socket, "TCP_KEEPINTVL"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10) in options
    if hasattr(socket, "TCP_KEEPCNT"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3) in options


def test_build_socket_options_disabled_via_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_TCP_KEEPALIVE", "false")
    options = _build_socket_options()
    assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) not in options


def test_build_socket_options_custom_values_via_env(monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_TCP_KEEPALIVE_IDLE", "60")
    monkeypatch.setenv("MLFLOW_HTTP_TCP_KEEPALIVE_INTERVAL", "20")
    monkeypatch.setenv("MLFLOW_HTTP_TCP_KEEPALIVE_COUNT", "5")
    options = _build_socket_options()
    if hasattr(socket, "TCP_KEEPIDLE"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60) in options
    elif hasattr(socket, "TCP_KEEPALIVE"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 60) in options
    if hasattr(socket, "TCP_KEEPINTVL"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 20) in options
    if hasattr(socket, "TCP_KEEPCNT"):
        assert (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5) in options


def test_tcp_keepalive_adapter_init_poolmanager():
    adapter = TCPKeepAliveHTTPAdapter()
    with mock.patch.object(HTTPAdapter, "init_poolmanager") as mock_init:
        adapter.init_poolmanager(1, 1)
        mock_init.assert_called_once()
        _, kwargs = mock_init.call_args
        assert "socket_options" in kwargs
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in kwargs["socket_options"]


def test_tcp_keepalive_adapter_proxy_manager_for():
    adapter = TCPKeepAliveHTTPAdapter()
    with mock.patch.object(HTTPAdapter, "proxy_manager_for") as mock_proxy:
        adapter.proxy_manager_for("http://proxy:8080")
        mock_proxy.assert_called_once()
        _, kwargs = mock_proxy.call_args
        assert "socket_options" in kwargs
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in kwargs["socket_options"]


def test_tcp_keepalive_adapter_proxy_respects_explicit_options():
    adapter = TCPKeepAliveHTTPAdapter()
    custom_options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 0)]
    with mock.patch.object(HTTPAdapter, "proxy_manager_for") as mock_proxy:
        adapter.proxy_manager_for("http://proxy:8080", socket_options=custom_options)
        _, kwargs = mock_proxy.call_args
        assert kwargs["socket_options"] == custom_options


def test_session_uses_tcp_keepalive_adapter():
    request_utils._cached_get_request_session.cache_clear()
    session = request_utils._get_request_session(
        max_retries=3,
        backoff_factor=1,
        backoff_jitter=0.5,
        retry_codes=(500,),
        raise_on_status=True,
        respect_retry_after_header=True,
    )
    assert isinstance(session.get_adapter("https://example.com"), TCPKeepAliveHTTPAdapter)
    assert isinstance(session.get_adapter("http://example.com"), TCPKeepAliveHTTPAdapter)
    request_utils._cached_get_request_session.cache_clear()


def _get_session_retry(**kwargs):
    request_utils._cached_get_request_session.cache_clear()
    session = request_utils._get_request_session(
        max_retries=3,
        backoff_factor=1,
        backoff_jitter=0.5,
        retry_codes=(500,),
        raise_on_status=True,
        respect_retry_after_header=True,
        **kwargs,
    )
    request_utils._cached_get_request_session.cache_clear()
    return session.get_adapter("https://example.com").max_retries


def test_session_retries_errors_after_sending_by_default():
    retry = _get_session_retry()
    assert retry.read == 3
    assert retry.connect == 3
    assert retry.RETRY_AFTER_STATUS_CODES == Retry.RETRY_AFTER_STATUS_CODES


def test_session_without_read_error_retries_still_retries_connection_errors():
    retry = _get_session_retry(retry_read_errors=False)
    assert retry.read is False
    assert retry.connect == 3


def test_session_without_retry_on_retry_after_keeps_waiting_for_retried_statuses():
    retry = _get_session_retry(retry_on_retry_after=False)
    assert retry.RETRY_AFTER_STATUS_CODES == frozenset()
    assert retry.respect_retry_after_header is True
    # `Retry.new()` builds each retry attempt, so the setting must survive it.
    assert retry.new().RETRY_AFTER_STATUS_CODES == frozenset()
