import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest import mock

from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport

from mlflow.environment_variables import MLFLOW_DISABLE_TELEMETRY
from mlflow.utils import get_installed_version


def _httpx_for_installed_mcp():
    # FastMCP 4 passes httpx2 auth and timeout objects. A plain httpx client rejects them.
    if (version := get_installed_version("mcp")) is not None and version.major >= 2:
        import httpx2 as httpx_module
    else:
        import httpx as httpx_module
    return httpx_module


def mcp_basic_auth(username: str, password: str):
    return _httpx_for_installed_mcp().BasicAuth(username, password)


def stdio_client(
    tracking_uri: str, tools: str = "genai", *, env: dict[str, str] | None = None
) -> Client:
    return Client(
        StdioTransport(
            command=sys.executable,
            args=["-m", "mlflow", "mcp", "run"],
            env={
                "MLFLOW_TRACKING_URI": tracking_uri,
                "MLFLOW_MCP_TOOLS": tools,
                MLFLOW_DISABLE_TELEMETRY.name: "true",
                **(env or {}),
            },
        )
    )


@asynccontextmanager
async def http_client(app, url: str = "http://localhost/mcp") -> AsyncIterator[Client]:
    # The MCP session manager is started by the server lifespan, so run it around the client.
    # Docker lookup is disabled to keep the unrelated sandbox cleanup out of these tests.
    with mock.patch("mlflow.server.fastapi_app.shutil.which", return_value=None) as which_mock:
        async with app.router.lifespan_context(app):
            httpx_module = _httpx_for_installed_mcp()
            transport = StreamableHttpTransport(
                url,
                httpx_client_factory=lambda **kwargs: httpx_module.AsyncClient(
                    transport=httpx_module.ASGITransport(app=app), **kwargs
                ),
            )
            async with Client(transport) as client:
                yield client
        which_mock.assert_any_call("docker")
