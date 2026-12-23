from functools import partial

import requests

from mlflow.genai.mcp_tool_discovery import discover_mcp_tools
from mlflow.utils import get_installed_version
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.rest_utils import _resolve_http_request_headers_and_auth


def list_tracking_tools(uri: str):
    creds = get_default_host_creds(uri)
    headers, signer = _resolve_http_request_headers_and_auth(creds, "/mcp")

    return discover_mcp_tools(
        f"{uri}/mcp",
        headers=headers,
        httpx_client_factory=partial(_tracking_http_client, creds, signer),
    )


def _tracking_http_client(creds, signer, **kwargs):
    # FastMCP 4 passes an httpx2 timeout. A plain httpx client rejects that object.
    mcp_version = get_installed_version("mcp")
    if mcp_version is not None and mcp_version.major >= 2:
        from httpx2 import AsyncClient
    else:
        from httpx import AsyncClient

    async def sign(request):
        # Tracking plugins sign Requests objects, while the MCP SDK uses HTTPX.
        prepared = requests.Request(
            request.method,
            str(request.url),
            headers=dict(request.headers),
            data=await request.aread(),
            auth=signer,
        ).prepare()
        request.headers.update(prepared.headers)

    # Never forward tracking credentials or plugin headers to a redirected endpoint.
    kwargs["follow_redirects"] = False
    if (verify := creds.verify) is not None:
        kwargs["verify"] = verify
    return AsyncClient(
        **kwargs,
        cert=creds.client_cert_path,
        event_hooks={"request": [sign]} if signer else None,
    )
