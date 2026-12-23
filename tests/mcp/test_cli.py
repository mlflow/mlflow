import sys
from types import ModuleType
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from packaging.version import Version

import mlflow
from mlflow.environment_variables import _MLFLOW_DATABRICKS_TRAFFIC_ID
from mlflow.mcp.cli import cli
from mlflow.mcp.client import _tracking_http_client, list_tracking_tools
from mlflow.utils.rest_utils import MlflowHostCreds, http_request
from mlflow.utils.server_info import ServerInfoResponse
from mlflow.utils.workspace_context import ServerWorkspaceContext


@pytest.mark.asyncio
async def test_cli():
    transport = StdioTransport(
        command=sys.executable,
        args=[
            "-m",
            "mlflow",
            "mcp",
            "run",
        ],
        env={
            "MLFLOW_TRACKING_URI": mlflow.get_tracking_uri(),
            "MLFLOW_MCP_TOOLS": "traces,scorers",
        },
    )
    async with Client(transport) as client:
        tools = await client.list_tools()
        assert len(tools) > 0


def test_list_tools_sends_same_tracking_headers_as_rest(monkeypatch):
    creds = MlflowHostCreds("https://mlflow.example.org", token="test-token", workspace_id="42")
    monkeypatch.setenv(_MLFLOW_DATABRICKS_TRAFFIC_ID.name, "test-traffic")
    with (
        ServerWorkspaceContext("team-a"),
        patch("requests.Session.request", return_value=Mock(status_code=200)) as send,
        patch("mlflow.mcp.client.get_default_host_creds", return_value=creds) as get_creds,
        patch("mlflow.mcp.client.discover_mcp_tools", return_value=[]) as discover,
    ):
        http_request(creds, "/api/2.0/mlflow/experiments/search", "POST")
        list_tracking_tools(creds.host)

    get_creds.assert_called_once_with(creds.host)
    send.assert_called_once()
    discover.assert_called_once()
    headers = discover.call_args.kwargs["headers"]
    assert headers == send.call_args.kwargs["headers"]
    assert headers["Authorization"] == "Bearer test-token"
    assert headers["X-MLFLOW-WORKSPACE"] == "team-a"
    assert headers["x-databricks-traffic-id"] == "test-traffic"
    assert headers["x-databricks-org-id"] == "42"


@pytest.mark.parametrize(
    ("creds_options", "verify_kwargs"),
    [
        ({"use_databricks_sdk": True}, {}),
        ({"ignore_tls_verification": True}, {"verify": False}),
        ({"server_cert_path": "ca.pem"}, {"verify": "ca.pem"}),
    ],
)
def test_tracking_http_client_tls_verification(creds_options, verify_kwargs):
    creds = MlflowHostCreds("https://mlflow.example.org", **creds_options)
    with (
        patch("mlflow.mcp.client.get_installed_version", return_value=Version("1.24.0")),
        patch("httpx.AsyncClient") as client,
    ):
        _tracking_http_client(creds, signer=None)
    client.assert_called_once_with(
        follow_redirects=False, cert=None, event_hooks=None, **verify_kwargs
    )


def test_tracking_http_client_uses_httpx2_on_mcp_2(monkeypatch):
    httpx2 = ModuleType("httpx2")
    httpx2.AsyncClient = Mock()
    monkeypatch.setitem(sys.modules, "httpx2", httpx2)
    monkeypatch.setattr("mlflow.mcp.client.get_installed_version", lambda name: Version("2.3.0"))
    creds = MlflowHostCreds("https://mlflow.example.org")
    timeout = object()

    _tracking_http_client(creds, signer=None, timeout=timeout)

    httpx2.AsyncClient.assert_called_once_with(
        timeout=timeout, follow_redirects=False, verify=True, cert=None, event_hooks=None
    )


@pytest.mark.parametrize(
    ("response", "exit_code", "message"),
    [
        (ServerInfoResponse(200, {"features_enabled": {"tracking_mcp": True}}), 0, "MCP: enabled"),
        (
            ServerInfoResponse(200, {"features_enabled": {"tracking_mcp": False}}),
            0,
            "MCP: disabled",
        ),
        (ServerInfoResponse(200, {"features_enabled": {}}), 0, "MCP: not reported"),
        (ServerInfoResponse(404), 0, "MCP: not reported\n"),
        (ServerInfoResponse(401), 1, "Access denied"),
        (ServerInfoResponse(403), 1, "Access denied"),
        (ServerInfoResponse(503), 1, "Could not check MCP status."),
        (
            ServerInfoResponse(200, {"features_enabled": {"tracking_mcp": "false"}}),
            1,
            "The server returned an invalid MCP status.",
        ),
        (
            ServerInfoResponse(200, {"features_enabled": []}),
            1,
            "The server returned an invalid MCP status.",
        ),
    ],
)
@pytest.mark.notrackingurimock
def test_status_reads_server_capability(monkeypatch, response, exit_code, message):
    uri = "https://mlflow.example.org/prefix"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    # Earlier tests may leave the global tracking URI set, which takes precedence over the env var
    monkeypatch.setattr("mlflow.tracking._tracking_service.utils._tracking_uri", None)
    with patch("mlflow.mcp.cli.fetch_server_info", return_value=response) as fetch:
        result = CliRunner().invoke(cli, ["status"])
    fetch.assert_called_once()
    assert fetch.call_args.args[0].host == uri
    assert result.exit_code == exit_code
    assert message in result.output


def test_status_hint_does_not_require_mcp_extra(monkeypatch):
    uri = "https://mlflow.example.org/prefix"
    monkeypatch.setitem(sys.modules, "fastmcp", None)
    enabled = ServerInfoResponse(200, {"features_enabled": {"tracking_mcp": True}})
    with patch("mlflow.mcp.cli.fetch_server_info", return_value=enabled) as fetch:
        result = CliRunner().invoke(cli, ["status", "--tracking-uri", f"{uri}/"])
    fetch.assert_called_once()
    assert result.exit_code == 0
    assert f"Endpoint: {uri}/mcp" in result.output
    assert f"mlflow mcp list-tools --tracking-uri {uri}" in result.output
    discovery = CliRunner().invoke(cli, ["list-tools", "--tracking-uri", uri])
    assert discovery.exit_code == 1
    assert "pip install 'mlflow[mcp]'" in discovery.output


@pytest.mark.parametrize("command", ["status", "list-tools"])
def test_discovery_rejects_credentials_in_uri(command):
    result = CliRunner().invoke(
        cli, [command, "--tracking-uri", "https://alice:sensitive@example.org"]
    )
    assert result.exit_code == 2
    assert "sensitive" not in result.output
