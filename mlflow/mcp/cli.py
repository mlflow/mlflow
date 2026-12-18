import shlex
from urllib.parse import urlsplit

import click

from mlflow.exceptions import MlflowException
from mlflow.telemetry.events import McpRunEvent
from mlflow.telemetry.track import record_usage_event
from mlflow.tracking._tracking_service.utils import _resolve_tracking_uri
from mlflow.utils.credentials import get_default_host_creds
from mlflow.utils.server_info import (
    SERVER_INFO_FEATURES_ENABLED,
    ServerInfoRequestError,
    fetch_server_info,
)


@click.group(
    "mcp",
    help=(
        "Model Context Protocol (MCP) server for MLflow. "
        "MCP enables LLM applications to interact with MLflow traces programmatically."
    ),
)
def cli():
    """
    Model Context Protocol (MCP) server for MLflow.

    MCP enables LLM applications and coding assistants to interact with MLflow traces
    programmatically. Use this to expose MLflow trace data to AI tools.
    """


@cli.command(
    help=(
        "Run the MLflow MCP server. "
        "This starts a server that exposes MLflow trace operations to MCP-compatible clients "
        "like Claude Desktop or other AI assistants."
    )
)
@record_usage_event(McpRunEvent)
def run():
    from mlflow.mcp.server import run_server

    run_server()


_tracking_uri_option = click.option(
    "--tracking-uri", help="Tracking server base URL. Defaults to the configured tracking URI."
)


def _server_uri(tracking_uri: str | None) -> str:
    uri = _resolve_tracking_uri(tracking_uri)
    parts = urlsplit(uri)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise click.UsageError(
            "Specify an HTTP(S) tracking server with --tracking-uri or MLFLOW_TRACKING_URI."
        )
    if parts.username is not None or parts.query or parts.fragment:
        raise click.UsageError(
            "Use a tracking server base URL without credentials, query, or fragment."
        )
    return uri.rstrip("/")


@cli.command()
@_tracking_uri_option
def status(tracking_uri: str | None):
    """Report whether the tracking server advertises its HTTP MCP endpoint."""
    uri = _server_uri(tracking_uri)
    try:
        response = fetch_server_info(get_default_host_creds(uri))
    except ServerInfoRequestError as exc:
        raise click.ClickException(f"Could not check MCP status: {exc}") from exc

    if response.status_code == 404:
        click.echo("MCP: not reported")
    elif response.status_code in (401, 403):
        raise click.ClickException(
            "Access denied. Check your tracking credentials and permissions."
        )
    elif response.status_code != 200:
        raise click.ClickException("Could not check MCP status.")
    else:
        match (response.data or {}).get(SERVER_INFO_FEATURES_ENABLED, {}):
            case {"tracking_mcp": True}:
                click.echo("MCP: enabled")
                click.echo(f"Endpoint: {uri}/mcp")
                click.echo(f"List tools: mlflow mcp list-tools --tracking-uri {shlex.quote(uri)}")
            case {"tracking_mcp": False}:
                click.echo("MCP: disabled")
            case dict() as features if "tracking_mcp" not in features:
                click.echo("MCP: not reported")
            case _:
                raise click.ClickException("The server returned an invalid MCP status.")


@cli.command()
@_tracking_uri_option
def list_tools(tracking_uri: str | None):
    """List the tools advertised by the live HTTP MCP endpoint. Requires mlflow[mcp]."""
    from mlflow.mcp.client import list_tracking_tools

    uri = _server_uri(tracking_uri)
    try:
        tools = list_tracking_tools(uri)
    except MlflowException as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"{len(tools)} tools at {uri}/mcp")
    for tool in sorted(tools, key=lambda t: t.name):
        description = " ".join((tool.description or "").split())
        click.echo(f"{tool.name}  {description}".rstrip())
