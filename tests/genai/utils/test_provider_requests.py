import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

import pytest
import requests

from mlflow.exceptions import MlflowException
from mlflow.genai.judges.adapters.utils import send_chat_request
from mlflow.genai.utils.llm_utils import _call_llm
from mlflow.genai.utils.provider_requests import post_to_provider
from mlflow.metrics.genai.model_utils import _send_request
from mlflow.webhooks.ssrf import SSRFProtectedHTTPAdapter, _assert_public_peer


class _Server:
    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        self.requests: list[tuple[str, str]] = []
        server = self

        class Handler(handler):
            def parse_request(self):
                if parsed := super().parse_request():
                    server.requests.append((self.command, self.path))
                return parsed

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(
            target=self.httpd.serve_forever, name=f"test-server-{handler.__name__}", daemon=True
        ).start()


@pytest.fixture
def internal() -> Iterator[_Server]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_GET

    server = _Server(Handler)
    yield server
    server.httpd.shutdown()


@pytest.fixture
def redirecting(internal: _Server) -> Iterator[_Server]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status = self.path.rsplit("/", 1)[-1]
            self.send_response(int(status) if status.isdigit() else 307)
            self.send_header("Location", f"{internal.url}/internal")
            self.send_header("Content-Length", "0")
            self.end_headers()

    server = _Server(Handler)
    yield server
    server.httpd.shutdown()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")


@pytest.fixture
def protection(monkeypatch):
    monkeypatch.setenv("_MLFLOW_PROVIDER_API_BASE_SSRF_PROTECTION", "true")
    monkeypatch.delenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", raising=False)


@pytest.fixture
def public_loopback():
    # The servers listen on loopback, so treat it as public to reach the redirect.
    with mock.patch("mlflow.webhooks.ssrf._is_public_ip", return_value=True) as is_public:
        yield
    is_public.assert_called()


def test_post_to_provider_follows_redirects_without_protection(redirecting, internal):
    response = post_to_provider(f"{redirecting.url}/v1/307", json={})
    assert response.status_code == 500
    assert internal.requests == [("POST", "/internal")]


@pytest.mark.usefixtures("protection")
def test_post_to_provider_refuses_non_public_address(redirecting, internal):
    with pytest.raises(MlflowException, match="not at a public IP address"):
        post_to_provider(f"{redirecting.url}/v1/307", json={})
    assert redirecting.requests == []
    assert internal.requests == []


@pytest.mark.usefixtures("protection")
def test_post_to_provider_ignores_webhook_private_ip_setting(monkeypatch, redirecting):
    monkeypatch.setenv("MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS", "true")
    with pytest.raises(MlflowException, match="not at a public IP address"):
        post_to_provider(f"{redirecting.url}/v1/307", json={})
    assert redirecting.requests == []


@pytest.mark.usefixtures("protection")
def test_post_to_provider_checks_provider_address_instead_of_proxy(
    monkeypatch, redirecting, internal
):
    monkeypatch.setenv("NO_PROXY", "")
    monkeypatch.setenv("no_proxy", "")
    monkeypatch.setenv("HTTP_PROXY", redirecting.url)
    monkeypatch.setenv("http_proxy", redirecting.url)
    proxy_port = redirecting.httpd.server_port

    # Treat only the proxy as public: a request sent through it would pass the check.
    def assert_public_peer(sock):
        if sock.getpeername()[1] != proxy_port:
            _assert_public_peer(sock)

    with (
        mock.patch(
            "mlflow.webhooks.ssrf._assert_public_peer", side_effect=assert_public_peer
        ) as mock_assert_public_peer,
        pytest.raises(MlflowException, match="not at a public IP address"),
    ):
        post_to_provider(f"{internal.url}/v1", json={})
    mock_assert_public_peer.assert_called_once()
    assert redirecting.requests == []
    assert internal.requests == []


@pytest.mark.usefixtures("protection")
@pytest.mark.parametrize("name", ["REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"])
def test_post_to_provider_uses_ca_bundle_from_environment(monkeypatch, tmp_path, name):
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    bundle = str(tmp_path / "ca.pem")
    monkeypatch.setenv(name, bundle)
    with mock.patch.object(
        SSRFProtectedHTTPAdapter, "send", side_effect=requests.ConnectionError("stop")
    ) as mock_send:
        with pytest.raises(requests.ConnectionError, match="stop"):
            post_to_provider("https://example.com/v1", json={})
    mock_send.assert_called_once()
    assert mock_send.call_args.kwargs["verify"] == bundle


@pytest.mark.usefixtures("protection")
def test_post_to_provider_allows_private_address_when_configured(monkeypatch, internal):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    response = post_to_provider(f"{internal.url}/v1", json={})
    assert response.status_code == 500
    assert internal.requests == [("POST", "/v1")]


@pytest.mark.usefixtures("protection")
def test_post_to_provider_refuses_redirects_when_private_address_allowed(
    monkeypatch, redirecting, internal
):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    with pytest.raises(MlflowException, match=r"redirect \(HTTP 307\)"):
        post_to_provider(f"{redirecting.url}/v1/307", json={})
    assert redirecting.requests == [("POST", "/v1/307")]
    assert internal.requests == []


@pytest.mark.usefixtures("protection", "public_loopback")
@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_post_to_provider_refuses_redirects(redirecting, internal, status):
    with pytest.raises(MlflowException, match=f"redirect \\(HTTP {status}\\)"):
        post_to_provider(f"{redirecting.url}/v1/{status}", json={})
    assert redirecting.requests == [("POST", f"/v1/{status}")]
    assert internal.requests == []


@pytest.mark.usefixtures("protection", "public_loopback")
def test_send_chat_request_does_not_follow_redirects(redirecting, internal):
    with pytest.raises(MlflowException, match="redirect"):
        send_chat_request(f"{redirecting.url}/v1/303", headers={}, payload={}, num_retries=0)
    assert internal.requests == []


@pytest.mark.usefixtures("protection", "public_loopback")
def test_send_request_does_not_follow_redirects(redirecting, internal):
    with pytest.raises(MlflowException, match="redirect"):
        _send_request(f"{redirecting.url}/v1/307", headers={}, payload={})
    assert internal.requests == []


@pytest.fixture(params=["openai", "azure"])
def model(request, monkeypatch, redirecting) -> str:
    prefix = request.param.upper()
    monkeypatch.setenv(f"{prefix}_API_KEY", "key")
    monkeypatch.setenv(f"{prefix}_API_BASE", f"{redirecting.url}/v1")
    monkeypatch.setenv(f"{prefix}_BASE_URL", f"{redirecting.url}/v1")
    monkeypatch.setenv("AZURE_API_VERSION", "2024-02-01")
    return f"{request.param}:/gpt-5-mini"


def _assert_call_llm_refused(model: str, match: str) -> None:
    with (
        mock.patch(
            "mlflow.genai.utils.llm_utils._is_litellm_available", return_value=True
        ) as mock_available,
        mock.patch("mlflow.genai.utils.llm_utils.time.sleep") as mock_sleep,
        pytest.raises(MlflowException, match=match),
    ):
        _call_llm(model, [{"role": "user", "content": "hi"}])
    mock_available.assert_called_once()
    # A refused request is not retried.
    mock_sleep.assert_not_called()


@pytest.mark.usefixtures("protection")
def test_call_llm_refuses_non_public_address_with_litellm_available(model, redirecting):
    _assert_call_llm_refused(model, "not at a public IP address")
    assert redirecting.requests == []


@pytest.mark.usefixtures("protection", "public_loopback")
def test_call_llm_does_not_follow_redirects_with_litellm_available(model, redirecting, internal):
    _assert_call_llm_refused(model, "redirect")
    assert len(redirecting.requests) == 1
    assert internal.requests == []


@pytest.mark.usefixtures("protection")
def test_call_llm_does_not_follow_redirects_when_private_address_allowed(
    monkeypatch, model, redirecting, internal
):
    monkeypatch.setenv("MLFLOW_GATEWAY_API_BASE_ALLOW_PRIVATE_IPS", "true")
    _assert_call_llm_refused(model, "redirect")
    assert len(redirecting.requests) == 1
    assert internal.requests == []
