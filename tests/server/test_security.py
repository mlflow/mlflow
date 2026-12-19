import logging

import pytest
from fastapi import FastAPI
from flask import Flask
from starlette.testclient import TestClient
from werkzeug.test import Client

from mlflow.server import security
from mlflow.server.fastapi_security import init_fastapi_security
from mlflow.server.security_utils import (
    get_cors_origin_patterns,
    is_allowed_host_header,
    is_api_endpoint,
    is_health_endpoint,
    is_notebook_trace_renderer_asset,
    should_block_cors_request,
)


def test_default_allowed_hosts():
    hosts = security.get_allowed_hosts()
    assert "localhost" in hosts
    assert "127.0.0.1" in hosts
    assert "[::1]" in hosts
    assert "localhost:*" in hosts
    assert "127.0.0.1:*" in hosts
    assert "[[]::1]:*" in hosts
    assert "192.168.*" in hosts
    assert "10.*" in hosts


def test_custom_allowed_hosts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "example.com,app.example.com")
    hosts = security.get_allowed_hosts()
    assert "example.com" in hosts
    assert "app.example.com" in hosts


@pytest.mark.parametrize(
    ("host_header", "expected_status", "expected_error"),
    [
        ("localhost", 200, None),
        ("127.0.0.1", 200, None),
        ("evil.attacker.com", 403, b"Invalid Host header"),
    ],
)
def test_dns_rebinding_protection(
    test_app, host_header, expected_status, expected_error, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "localhost,127.0.0.1")
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.get("/test", headers={"Host": host_header})
    assert response.status_code == expected_status
    if expected_error:
        assert expected_error in response.data


@pytest.mark.parametrize(
    ("method", "origin", "expected_status", "expected_cors_header"),
    [
        ("POST", "http://localhost:3000", 200, "http://localhost:3000"),
        ("POST", "http://evil.com", 403, None),
        ("POST", None, 200, None),
        ("GET", "http://evil.com", 200, None),
    ],
)
def test_cors_protection(
    test_app, method, origin, expected_status, expected_cors_header, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(
        "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "http://localhost:3000,https://app.example.com"
    )
    security.init_security_middleware(test_app)
    client = Client(test_app)

    headers = {"Origin": origin} if origin else {}
    response = getattr(client, method.lower())("/api/2.0/mlflow/experiments/list", headers=headers)
    assert response.status_code == expected_status

    if expected_cors_header:
        assert response.headers.get("Access-Control-Allow-Origin") == expected_cors_header


def test_wildcard_cors_disables_credentials(
    test_app, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "*")
    # The "mlflow" logger sets propagate=False, so caplog's root handler does not
    # see records. Attach caplog's handler directly to the security logger.
    security_logger = logging.getLogger("mlflow.server.security")
    security_logger.addHandler(caplog.handler)
    try:
        with caplog.at_level("WARNING", logger="mlflow.server.security"):
            security.init_security_middleware(test_app)
    finally:
        security_logger.removeHandler(caplog.handler)
    assert any("disabling credentialed CORS" in record.message for record in caplog.records)

    client = Client(test_app)
    response = client.post(
        "/api/2.0/mlflow/experiments/list", headers={"Origin": "http://evil.com"}
    )
    assert response.status_code == 200
    # The load-bearing security guarantee: no Access-Control-Allow-Credentials: true.
    # Without that header, browsers strip cookies/Authorization on cross-origin
    # requests, so an attacker page cannot ride the victim's authenticated session.
    assert response.headers.get("Access-Control-Allow-Credentials") != "true"


@pytest.mark.parametrize(
    ("origin", "expected_cors_header"),
    [
        ("http://localhost:3000", "http://localhost:3000"),
        ("http://evil.com", None),
    ],
)
def test_preflight_options_request(
    test_app, origin, expected_cors_header, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "http://localhost:3000")
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.options(
        "/api/2.0/mlflow/experiments/list",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert response.status_code == 204

    if expected_cors_header:
        assert response.headers.get("Access-Control-Allow-Origin") == expected_cors_header


def test_security_headers(test_app):
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.get("/test")
    assert response.headers.get("X-Content-Type-Options") == "nosniff"
    assert response.headers.get("X-Frame-Options") == "SAMEORIGIN"


def test_disable_security_middleware(test_app, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLFLOW_SERVER_DISABLE_SECURITY_MIDDLEWARE", "true")
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.get("/test")
    assert "X-Content-Type-Options" not in response.headers
    assert "X-Frame-Options" not in response.headers

    response = client.get("/test", headers={"Host": "evil.com"})
    assert response.status_code == 200


def test_x_frame_options_configuration(monkeypatch: pytest.MonkeyPatch):
    app = Flask(__name__)

    @app.route("/test")
    def test():
        return "OK"

    monkeypatch.setenv("MLFLOW_SERVER_X_FRAME_OPTIONS", "DENY")
    security.init_security_middleware(app)
    client = Client(app)
    response = client.get("/test")
    assert response.headers.get("X-Frame-Options") == "DENY"

    app2 = Flask(__name__)

    @app2.route("/test")
    def test2():
        return "OK"

    # Reset for the second app
    monkeypatch.setenv("MLFLOW_SERVER_X_FRAME_OPTIONS", "NONE")
    security.init_security_middleware(app2)
    client = Client(app2)
    response = client.get("/test")
    assert "X-Frame-Options" not in response.headers


def test_notebook_trace_renderer_skips_x_frame_options(monkeypatch: pytest.MonkeyPatch):
    from mlflow.tracing.constant import TRACE_RENDERER_ASSET_PATH

    app = Flask(__name__)

    @app.route(f"{TRACE_RENDERER_ASSET_PATH}/index.html")
    def notebook_renderer():
        return "<html>trace renderer</html>"

    @app.route(f"{TRACE_RENDERER_ASSET_PATH}/js/main.js")
    def notebook_renderer_js():
        return "console.log('trace renderer');"

    @app.route("/static-files/other-page.html")
    def other_page():
        return "<html>other page</html>"

    # Set X-Frame-Options to DENY to test that it's skipped for notebook renderer
    monkeypatch.setenv("MLFLOW_SERVER_X_FRAME_OPTIONS", "DENY")
    security.init_security_middleware(app)
    client = Client(app)

    response = client.get(f"{TRACE_RENDERER_ASSET_PATH}/index.html")
    assert response.status_code == 200
    assert "X-Frame-Options" not in response.headers

    response = client.get(f"{TRACE_RENDERER_ASSET_PATH}/js/main.js")
    assert response.status_code == 200
    assert "X-Frame-Options" not in response.headers

    response = client.get("/static-files/other-page.html")
    assert response.status_code == 200
    assert response.headers.get("X-Frame-Options") == "DENY"


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/static-files/lib/notebook-trace-renderer/index.html", True),
        ("/static-files/lib/notebook-trace-renderer/js/main.abc123.js", True),
        ("/static-files/lib/notebook-trace-renderer", False),
        ("/static-files/lib/notebook-trace-renderer/", False),
        ("/static-files/lib/notebook-trace-renderer-other/index.html", False),
        ("/static-files/index.html", False),
        ("/static-files/lib/notebook-trace-renderer/../../index.html", False),
        ("/static-files/lib/notebook-trace-renderer/./index.html", False),
        ("/static-files/lib/notebook-trace-renderer//index.html", False),
        ("/static-files/lib/notebook-trace-renderer/..", False),
        ("/static-files/lib/notebook-trace-renderer/%2e%2e/%2e%2e/index.html", False),
        ("/static-files/lib/notebook-trace-renderer/..%2f..%2findex.html", False),
        ("/static-files/lib/notebook-trace-renderer/..\\..\\index.html", False),
        ("/prefix/static-files/lib/notebook-trace-renderer/index.html", False),
    ],
)
def test_is_notebook_trace_renderer_asset(path, expected):
    assert is_notebook_trace_renderer_asset(path) == expected


# Request paths as sent on the wire. The server decodes them once before the security
# middleware sees them, so encoded separators and dot segments turn into traversal.
_RENDERER_FRAMING_CASES = [
    ("/static-files/lib/notebook-trace-renderer/index.html", False),
    ("/static-files/lib/notebook-trace-renderer/js/main.js", False),
    ("/static-files/index.html", True),
    ("/static-files%2flib%2fnotebook-trace-renderer%2f..%2f..%2findex.html", True),
    ("/static-files%2Flib%2Fnotebook-trace-renderer%2F..%2F..%2Findex.html", True),
    ("/static-files/lib/notebook-trace-renderer/..%2f..%2findex.html", True),
    ("/static-files/lib/notebook-trace-renderer/%2e%2e/%2e%2e/index.html", True),
    ("/static-files/lib/notebook-trace-renderer/%252e%252e%252findex.html", True),
    ("/static-files/lib/notebook-trace-renderer/..%5c..%5cindex.html", True),
    ("/static-files/lib/notebook-trace-renderer/%2f%2findex.html", True),
    ("/static-files/lib/notebook-trace-renderer-other%2f..%2f..%2findex.html", True),
]


@pytest.mark.parametrize(("request_path", "expect_header"), _RENDERER_FRAMING_CASES)
def test_flask_x_frame_options_exemption_requires_canonical_renderer_path(
    request_path, expect_header, monkeypatch: pytest.MonkeyPatch
):
    app = Flask(__name__)

    @app.route("/static-files/<path:path>")
    def static_files(path):
        return "OK"

    monkeypatch.setenv("MLFLOW_SERVER_X_FRAME_OPTIONS", "DENY")
    security.init_security_middleware(app)

    response = Client(app).get(request_path)
    assert response.status_code == 200
    assert response.headers.get("X-Frame-Options") == ("DENY" if expect_header else None)


@pytest.mark.parametrize(("request_path", "expect_header"), _RENDERER_FRAMING_CASES)
def test_fastapi_x_frame_options_exemption_requires_canonical_renderer_path(
    request_path, expect_header, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_X_FRAME_OPTIONS", "DENY")
    app = FastAPI()

    @app.get("/{path:path}")
    async def catch_all(path: str):
        return {"ok": True}

    init_fastapi_security(app)

    response = TestClient(app, raise_server_exceptions=False).get(
        request_path, headers={"Host": "localhost"}
    )
    assert response.status_code == 200
    assert response.headers.get("X-Frame-Options") == ("DENY" if expect_header else None)


@pytest.mark.parametrize(
    ("allowed_hosts", "host_header", "expected_status"),
    [
        ("*", "any.domain.com", 200),
        ("*.example.com", "app.example.com", 200),
        ("*.example.com", "sub.app.example.com", 200),
        ("*.example.com", "evil.com", 403),
    ],
)
def test_wildcard_hosts(
    test_app, allowed_hosts, host_header, expected_status, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", allowed_hosts)
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.get("/test", headers={"Host": host_header})
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("allowed_origins", "origin", "expected_status"),
    [
        ("*", "http://any.domain.com", 200),
        ("http://*.example.com", "http://app.example.com", 200),
        ("http://*.example.com", "http://sub.app.example.com", 200),
        ("http://*.example.com", "http://evil.com", 403),
        ("http://*.EXAMPLE.COM", "http://app.example.com", 200),
        ("http://App.Example.com", "http://app.example.com", 200),
        ("http://*.EXAMPLE.COM", "http://evil.com", 403),
        ("http://[fd00::1]:*", "http://[fd00::1]:3000", 200),
        ("http://[fd00::1]*", "http://[fd00::1]:3000", 200),
        ("http://[fd00::1]:*", "http://1:3000", 403),
        ("http://[fd00::1]*", "http://frontend.attacker.com", 403),
        ("https://*.*.example.com:*", "https://a.b.example.com:8443", 200),
        ("https://*.*.example.com:*", "https://a.b.example.com.evil.org:8443", 403),
        ("https://*-*.example.com", "https://app-dev.example.com", 200),
        ("https://*-*.example.com", "https://app.example.com", 403),
    ],
)
def test_wildcard_origins(
    test_app, allowed_origins, origin, expected_status, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", allowed_origins)
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.post("/api/2.0/mlflow/experiments/list", headers={"Origin": origin})
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("allowed_origins", "origin", "expected_cors_header"),
    [
        ("https://*.example.com", "https://app.example.com", "https://app.example.com"),
        ("https://*.example.com", "https://sub.app.example.com", "https://sub.app.example.com"),
        ("https://*.example.com", "https://xexample.com", None),
        ("https://*.example.com", "https://xexample.com.other.com", None),
        ("https://*.example.com", "https://app.example.com.other.com", None),
        ("https://*.example.com", "https://app.example.com:8443", None),
        ("https://*.example.com", "http://app.example.com", None),
        ("https://*.example.com", "https://other.com", None),
        ("https://*.EXAMPLE.COM", "https://app.example.com", "https://app.example.com"),
        (
            "https://app.example.com:*",
            "https://app.example.com:8443",
            "https://app.example.com:8443",
        ),
        ("https://app.example.com:*", "https://app.example.com.other.com:8443", None),
        ("http://[fd00::1]:3000", "http://[fd00::1]:3000", "http://[fd00::1]:3000"),
        ("http://[fd00::1]:3000", "http://1:3000", None),
        ("https://app.example.com", "https://app.example.com", "https://app.example.com"),
        ("https://app.example.com", "https://app.example.com.other.com", None),
        ("http://[fd00::1]:*", "http://[fd00::1]:3000", "http://[fd00::1]:3000"),
        ("http://[fd00::1]:*", "http://1:3000", None),
        ("http://[fd00::1]*", "http://frontend.attacker.com", None),
    ],
)
@pytest.mark.parametrize("method", ["GET", "OPTIONS"])
def test_wildcard_origins_cors_headers(
    test_app, allowed_origins, origin, expected_cors_header, method, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", allowed_origins)
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.open(
        "/api/2.0/mlflow/experiments/list",
        method=method,
        headers={"Origin": origin, "Access-Control-Request-Method": "GET"},
    )
    assert response.headers.get("Access-Control-Allow-Origin") == expected_cors_header


@pytest.mark.timeout(5)
def test_multi_wildcard_origin_rejection_does_not_backtrack():
    allowed_origins = ["https://*.*.*.example.com"]
    origin = "https://" + "." * 10_000

    # A regex with chained `.*` takes tens of minutes to reject this origin.
    assert should_block_cors_request(origin, "POST", allowed_origins)
    [pattern] = get_cors_origin_patterns(allowed_origins)
    assert pattern.match(origin) is None


@pytest.mark.parametrize(
    ("endpoint", "host_header", "expected_status"),
    [
        ("/health", "evil.com", 200),
        ("/test", "evil.com", 403),
    ],
)
def test_endpoint_security_bypass(
    test_app, endpoint, host_header, expected_status, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "localhost")
    security.init_security_middleware(test_app)
    client = Client(test_app)

    response = client.get(endpoint, headers={"Host": host_header})
    assert response.status_code == expected_status


@pytest.mark.parametrize("endpoint", ["/health", "/version"])
def test_is_health_endpoint_handles_static_prefix(endpoint, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("_MLFLOW_STATIC_PREFIX", raising=False)
    assert is_health_endpoint(endpoint)
    assert not is_health_endpoint(f"/myprefix{endpoint}")

    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    # Only the registered (prefixed) route is exempt: the bare path has no route
    # behind it under a prefix, so it must not waive host validation.
    assert is_health_endpoint(f"/myprefix{endpoint}")
    assert not is_health_endpoint(endpoint)
    assert not is_health_endpoint(f"/otherprefix{endpoint}")
    assert not is_health_endpoint(f"/myprefix{endpoint}z")


@pytest.mark.parametrize(
    ("endpoint", "expected_status"),
    [
        ("/myprefix/health", 200),
        ("/myprefix/version", 200),
        ("/myprefix/test", 403),
        # No route exists here under a prefix, so it must not skip host validation.
        ("/health", 403),
    ],
)
def test_flask_health_exempt_from_host_validation_with_static_prefix(
    endpoint, expected_status, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "localhost")

    app = Flask(__name__)
    for route in ("/myprefix/health", "/myprefix/version", "/myprefix/test"):
        app.add_url_rule(route, route, lambda: "OK")
    security.init_security_middleware(app)

    response = Client(app).get(endpoint, headers={"Host": "evil.com"})
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("endpoint", "expected_status"),
    [
        ("/myprefix/health", 200),
        ("/myprefix/version", 200),
        ("/myprefix/api/2.0/mlflow/experiments/list", 403),
        ("/health", 403),
    ],
)
def test_fastapi_health_exempt_from_host_validation_with_static_prefix(
    endpoint, expected_status, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    monkeypatch.setenv("MLFLOW_SERVER_ALLOWED_HOSTS", "localhost")

    app = FastAPI()

    @app.get("/myprefix/health")
    @app.get("/myprefix/version")
    @app.get("/myprefix/api/2.0/mlflow/experiments/list")
    async def endpoints():
        return {"ok": True}

    init_fastapi_security(app)

    response = TestClient(app, raise_server_exceptions=False).get(
        endpoint, headers={"Host": "evil.com"}
    )
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("hostname", "expected_valid"),
    [
        ("192.168.1.1", True),
        ("10.0.0.1", True),
        ("172.16.0.1", True),
        ("127.0.0.1", True),
        ("localhost", True),
        ("[::1]", True),
        ("192.168.1.1:8080", True),
        ("10.0.0.5:5000", True),
        ("172.31.255.255:443", True),
        ("[::1]:8080", True),
        ("evil.com", False),
        ("172.15.0.1", False),
        ("172.32.0.1", False),
        ("10.example.com", False),
        ("10.example.com:5000", False),
        ("192.168.example.com", False),
        ("172.16.example.com:8080", False),
        ("172.31.foo.bar", False),
        ("10.1", False),
        ("10.0.0.1.", False),
        ("fc00::1", True),
        ("fd00:abcd::5", True),
        ("fc00:evil.com", False),
        ("fd00:evil.com:5000", False),
        ("fc00::1%evil.com", False),
        ("mlflow-mlflow.mlflow.svc.cluster.local", True),
        ("mlflow-mlflow.mlflow.svc.cluster.local:5000", True),
        ("MLFLOW.DEFAULT.SVC.CLUSTER.LOCAL:443", True),
        ("a.b.svc.cluster.local", True),
        ("pod-0.mlflow.ns.svc.cluster.local", True),
        ("pod-0.mlflow.ns.svc.cluster.local:5000", True),
        ("svc.cluster.local", False),
        (".svc.cluster.local", False),
        ("mlflow..ns.svc.cluster.local", False),
        ("mlflow.ns.svc.cluster.local:evil.com", False),
        ("mlflow.ns.svc.cluster.local:", False),
        ("mlflow.ns.svc.cluster.local.evil.com", False),
        ("mlflow.ns.svc.cluster.local.", False),
        ("-mlflow.ns.svc.cluster.local", False),
        ("mlflow.-ns.svc.cluster.local", False),
    ],
)
def test_host_validation(hostname, expected_valid):
    hosts = security.get_allowed_hosts()
    assert is_allowed_host_header(hosts, hostname) == expected_valid


@pytest.mark.parametrize(
    ("host_header", "expected_valid"),
    [
        ("192.168.1.5", True),
        ("192.168.1.5:8080", True),
        ("192.168.example.com", False),
        ("192.168.example.com:8080", False),
        ("team.company.com", True),
        ("mlflow.internal:5000", True),
        ("mlflow.internal:5001", False),
    ],
)
def test_host_validation_with_configured_patterns(host_header, expected_valid):
    allowed_hosts = ["192.168.*", "*.company.com", "mlflow.internal:5000"]
    assert is_allowed_host_header(allowed_hosts, host_header) == expected_valid


@pytest.mark.parametrize(
    ("pattern", "host_header", "expected_valid"),
    [
        ("10.0.0.*:5000", "10.0.0.5:5000", True),
        ("10.0.0.*:5000", "10.0.0.example.com:5000", False),
        ("192.168.*:*", "192.168.1.1:8080", True),
        ("192.168.*:*", "192.168.example.com:8080", False),
        ("192.168.*.*", "192.168.1.1", True),
        ("192.168.*.*", "192.168.example.com", False),
        ("192.168.*.nip.io", "192.168.1.5.nip.io", True),
        ("10.*.svc.cluster.local", "10.mlflow.svc.cluster.local", True),
        ("db:*", "db:5000", True),
    ],
)
def test_host_validation_ip_shaped_patterns(pattern, host_header, expected_valid):
    assert is_allowed_host_header([pattern], host_header) == expected_valid


@pytest.mark.parametrize(
    ("host_header", "expected_status"),
    [
        ("10.0.0.5:5000", 200),
        ("10.example.com:5000", 403),
        ("192.168.example.com", 403),
        ("mlflow-mlflow.mlflow.svc.cluster.local:5000", 200),
        ("mlflow-mlflow.mlflow.svc.cluster.local.evil.com", 403),
    ],
)
def test_flask_default_hosts_match_private_ranges_by_ip(test_app, host_header, expected_status):
    security.init_security_middleware(test_app)

    response = Client(test_app).get("/test", headers={"Host": host_header})
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("host_header", "expected_status"),
    [
        ("10.0.0.5:5000", 200),
        ("10.example.com:5000", 403),
        ("192.168.example.com", 403),
        ("fc00:evil.com", 403),
        ("mlflow-mlflow.mlflow.svc.cluster.local:5000", 200),
        ("mlflow-mlflow.mlflow.svc.cluster.local:evil.com", 403),
    ],
)
def test_fastapi_default_hosts_match_private_ranges_by_ip(host_header, expected_status):
    app = FastAPI()

    @app.get("/test")
    async def endpoint():
        return {"ok": True}

    init_fastapi_security(app)

    response = TestClient(app).get("/test", headers={"Host": host_header})
    assert response.status_code == expected_status


@pytest.mark.parametrize(
    ("env_var", "env_value", "expected_result"),
    [
        (
            "MLFLOW_SERVER_CORS_ALLOWED_ORIGINS",
            "http://app1.com,http://app2.com",
            ["http://app1.com", "http://app2.com"],
        ),
        ("MLFLOW_SERVER_ALLOWED_HOSTS", "app1.com,app2.com:8080", ["app1.com", "app2.com:8080"]),
    ],
)
def test_environment_variable_configuration(
    env_var, env_value, expected_result, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv(env_var, env_value)
    if "ORIGINS" in env_var:
        result = security.get_allowed_origins()
        for expected in expected_result:
            assert expected in result
    else:
        result = security.get_allowed_hosts()
        for expected in expected_result:
            assert expected in result


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/api/2.0/mlflow/experiments/list", True),
        ("/ajax-api/2.0/mlflow/experiments/list", True),
        ("/ajax-api/3.0/mlflow/runs/search", True),
        ("/gateway/my-endpoint/mlflow/invocations", True),
        ("/gateway/mlflow/v1/chat/completions", True),
        ("/gateway/proxy/my-endpoint/v1/files", True),
        ("/gatewayx/foo", False),
        ("/api/test", False),
        ("/test", False),
        ("/health", False),
        ("/static/index.html", False),
    ],
)
def test_is_api_endpoint(path, expected):
    assert is_api_endpoint(path) == expected


def test_is_api_endpoint_handles_static_prefix(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("_MLFLOW_STATIC_PREFIX", raising=False)
    assert not is_api_endpoint("/myprefix/api/2.0/mlflow/experiments/list")
    assert not is_api_endpoint("/myprefix/ajax-api/3.0/jobs/search")

    monkeypatch.setenv("_MLFLOW_STATIC_PREFIX", "/myprefix")
    assert is_api_endpoint("/myprefix/api/2.0/mlflow/experiments/list")
    assert is_api_endpoint("/myprefix/ajax-api/3.0/jobs/search")
    assert is_api_endpoint("/myprefix/gateway/my-endpoint/mlflow/invocations")
    # The prefixed path replaces the unprefixed one, which no longer matches.
    assert not is_api_endpoint("/api/2.0/mlflow/experiments/list")
    assert not is_api_endpoint("/myprefix/health")
    # artifact_router stays unprefixed, so its routes must still be recognized.
    assert is_api_endpoint("/api/2.0/mlflow-artifacts/artifacts/x")
    assert is_api_endpoint("/ajax-api/2.0/mlflow-artifacts/artifacts/x")


@pytest.mark.parametrize(
    ("origin", "expect_cors_header"),
    [
        ("http://localhost:3000", True),
        ("http://127.0.0.1:5000", True),
        ("http://[::1]:8080", True),
        ("http://evil.com", False),
    ],
)
def test_fastapi_cors_allows_localhost_origins(fastapi_client, origin, expect_cors_header):
    response = fastapi_client.get(
        "/api/2.0/mlflow/experiments/list", headers={"Host": "localhost", "Origin": origin}
    )
    if expect_cors_header:
        assert response.headers.get("access-control-allow-origin") == origin
    else:
        assert response.headers.get("access-control-allow-origin") is None


def test_fastapi_wildcard_cors_disables_credentials(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "*")
    # The "mlflow" logger sets propagate=False, so caplog's root handler does not
    # see records. Attach caplog's handler directly to the security logger.
    security_logger = logging.getLogger("mlflow.server.fastapi_security")
    security_logger.addHandler(caplog.handler)

    app = FastAPI()

    @app.api_route("/api/2.0/mlflow/experiments/list", methods=["GET", "POST", "OPTIONS"])
    async def api_endpoint():
        return {"ok": True}

    try:
        with caplog.at_level("WARNING", logger="mlflow.server.fastapi_security"):
            init_fastapi_security(app)
    finally:
        security_logger.removeHandler(caplog.handler)
    assert any("disabling credentialed CORS" in record.message for record in caplog.records)

    client = TestClient(app, raise_server_exceptions=False)
    response = client.post(
        "/api/2.0/mlflow/experiments/list",
        headers={"Host": "localhost", "Origin": "http://evil.com"},
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-credentials") != "true"

    # Browsers read Access-Control-Allow-Credentials from the preflight (OPTIONS)
    # response before deciding whether to send a credentialed request. Verify the
    # preflight does not advertise credential support either.
    preflight = client.options(
        "/api/2.0/mlflow/experiments/list",
        headers={
            "Host": "localhost",
            "Origin": "http://evil.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert preflight.headers.get("access-control-allow-credentials") != "true"


def test_fastapi_cors_allows_configured_origin(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", "https://trusted.com")

    app = FastAPI()

    @app.api_route("/api/2.0/mlflow/experiments/list", methods=["GET", "POST", "OPTIONS"])
    async def api_endpoint():
        return {"ok": True}

    init_fastapi_security(app)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get(
        "/api/2.0/mlflow/experiments/list",
        headers={"Host": "localhost", "Origin": "https://trusted.com"},
    )
    assert response.headers.get("access-control-allow-origin") == "https://trusted.com"

    response = client.get(
        "/api/2.0/mlflow/experiments/list",
        headers={"Host": "localhost", "Origin": "http://evil.com"},
    )
    assert response.headers.get("access-control-allow-origin") is None


@pytest.mark.parametrize(
    ("allowed_origins", "origin", "expected_cors_header"),
    [
        ("https://*.example.com", "https://app.example.com", "https://app.example.com"),
        ("https://*.example.com", "https://APP.example.com", "https://APP.example.com"),
        ("https://*.example.com", "https://sub.app.example.com", "https://sub.app.example.com"),
        ("https://*.example.com", "https://xexample.com.other.com", None),
        ("https://*.example.com", "https://app.example.com.other.com", None),
        ("https://*.example.com", "http://app.example.com", None),
        (
            "https://app.example.com:*",
            "https://app.example.com:8443",
            "https://app.example.com:8443",
        ),
        ("https://app.example.com:*", "https://app.example.com.other.com:8443", None),
        ("http://[fd00::1]:3000", "http://[fd00::1]:3000", "http://[fd00::1]:3000"),
        ("http://[fd00::1]:3000", "http://1:3000", None),
        ("https://app.example.com", "https://app.example.com", "https://app.example.com"),
        ("https://app.example.com", "https://app.example.com.other.com", None),
        ("http://[fd00::1]:*", "http://[fd00::1]:3000", "http://[fd00::1]:3000"),
        ("http://[fd00::1]:*", "http://1:3000", None),
        ("http://[fd00::1]*", "http://frontend.attacker.com", None),
        ("https://*.example.com", "http://localhost:3000", "http://localhost:3000"),
        ("https://App.Example.com", "https://app.example.com", "https://app.example.com"),
        (
            "https://*.*.example.com:*",
            "https://a.b.example.com:8443",
            "https://a.b.example.com:8443",
        ),
        ("https://*.*.example.com:*", "https://a.b.example.com.evil.org:8443", None),
    ],
)
def test_fastapi_wildcard_origins_cors_headers(
    allowed_origins, origin, expected_cors_header, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("MLFLOW_SERVER_CORS_ALLOWED_ORIGINS", allowed_origins)

    app = FastAPI()

    @app.api_route("/api/2.0/mlflow/experiments/list", methods=["GET", "POST", "OPTIONS"])
    async def api_endpoint():
        return {"ok": True}

    init_fastapi_security(app)
    client = TestClient(app, raise_server_exceptions=False)

    response = client.get(
        "/api/2.0/mlflow/experiments/list",
        headers={"Host": "localhost", "Origin": origin},
    )
    assert response.headers.get("access-control-allow-origin") == expected_cors_header

    preflight = client.options(
        "/api/2.0/mlflow/experiments/list",
        headers={
            "Host": "localhost",
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.headers.get("access-control-allow-origin") == expected_cors_header
    assert (preflight.status_code < 400) == (expected_cors_header is not None)


@pytest.mark.parametrize("root_path", ["", "/proxy", "/proxy/"])
@pytest.mark.parametrize(
    ("origin", "expected_status"),
    [
        ("http://evil.com", 403),
        ("http://localhost:3000", 200),
        (None, 200),
    ],
)
def test_fastapi_blocks_cross_origin_gateway_requests(root_path, origin, expected_status):
    app = FastAPI()

    @app.post("/gateway/{endpoint_name}/mlflow/invocations")
    async def invocations(endpoint_name: str):
        return {"ok": True}

    init_fastapi_security(app)
    client = TestClient(app, root_path=root_path, raise_server_exceptions=False)

    headers = {"Host": "localhost", "Content-Type": "text/plain"}
    if origin:
        headers["Origin"] = origin
    response = client.post(
        f"{root_path}/gateway/my-endpoint/mlflow/invocations",
        headers=headers,
        content='{"messages": []}',
    )
    assert response.status_code == expected_status
