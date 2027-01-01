import contextlib
import functools
import inspect
import io
import os
import threading
from collections.abc import Awaitable, Set
from typing import TYPE_CHECKING, Annotated, Any, Callable

import anyio
import click
from click.types import FLOAT, INT, STRING, UUID
from google.protobuf.message import Message
from pydantic import Field

import mlflow.deployments.cli as deployments_cli
import mlflow.experiments
import mlflow.models.cli as models_cli
import mlflow.runs
from mlflow.ai_commands.ai_command_utils import get_command_body, list_commands
from mlflow.cli.scorers import commands as scorers_cli
from mlflow.cli.traces import commands as traces_cli
from mlflow.mcp.decorator import get_mcp_tool_name
from mlflow.mcp.request_context import (
    stdio_supports_workspaces,
    stdio_tool_context,
    stdio_trace_archival_enabled,
)
from mlflow.mcp.tools import SHARED_TOOLS, SharedTool, ToolCapability
from mlflow.mcp.tools._proto import response_schema
from mlflow.utils.proto_json_utils import message_to_dict

# Environment variable to control which tool categories are enabled
# Supported values:
#   - "genai": traces, scorers, experiments, and runs tools (default)
#   - "ml": experiments, runs, models and deployments tools
#   - "all": all available tools
#   - Comma-separated list: "traces,scorers,experiments,runs,models,deployments"
MLFLOW_MCP_TOOLS = os.environ.get("MLFLOW_MCP_TOOLS", "genai")

# Tool category mappings
_GENAI_TOOLS = {"traces", "scorers", "experiments", "runs"}
_ML_TOOLS = {"models", "deployments", "experiments", "runs"}
_ALL_TOOLS = _GENAI_TOOLS | _ML_TOOLS

if TYPE_CHECKING:
    from fastmcp import FastMCP
    from fastmcp.tools import FunctionTool

_SHARED_TOOL_NAMES = frozenset(tool.name for tool in SHARED_TOOLS)

# Only the stdio-only tools that still run a CLI command capture its printed output.
# ``contextlib.redirect_stdout`` swaps the process-wide ``sys.stdout``, so concurrent calls of
# those tools would capture each other's output.
_OUTPUT_CAPTURE_LOCK = threading.Lock()


def param_type_to_json_schema_type(pt: click.ParamType) -> str:
    """
    Converts a Click ParamType to a JSON schema type.
    """
    if pt is STRING:
        return "string"
    # In click >= 8.3, flag options get their own `BoolParamType` instance instead of `BOOL`
    if isinstance(pt, click.types.BoolParamType):
        return "boolean"
    if pt is INT:
        return "integer"
    if pt is FLOAT:
        return "number"
    if pt is UUID:
        return "string"
    return "string"


def get_input_schema(params: list[click.Parameter]) -> dict[str, Any]:
    """
    Converts click params to JSON schema
    """
    properties: dict[str, Any] = {}
    required: list[str] = []
    for p in params:
        is_array_param = p.multiple or p.nargs == -1
        item_schema = {"type": param_type_to_json_schema_type(p.type)}
        if isinstance(p.type, click.Choice):
            item_schema["enum"] = [str(choice) for choice in p.type.choices]

        schema = {"type": "array", "items": item_schema} if is_array_param else item_schema
        if (
            p.default is not None
            and (
                # In click >= 8.3.0, the default value is set to `Sentinel.UNSET` when no default is
                # provided. Skip setting the default in this case.
                # See https://github.com/pallets/click/pull/3030 for more details.
                not isinstance(p.default, str) and repr(p.default) != "Sentinel.UNSET"
            )
            and not (is_array_param and p.required)
        ):
            schema["default"] = list(p.default) if is_array_param else p.default
        if isinstance(p, click.Option):
            schema["description"] = (p.help or "").strip()
        if p.required:
            required.append(p.name)
            if is_array_param:
                schema["minItems"] = 1
        properties[p.name] = schema

    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


def fn_wrapper(command: click.Command) -> Callable[..., str]:
    def wrapper(**kwargs: Any) -> str:
        click_unset = getattr(click.core, "UNSET", object())

        # Capture stdout and stderr
        stdout_io = io.StringIO()
        stderr_io = io.StringIO()
        with (
            _OUTPUT_CAPTURE_LOCK,
            contextlib.redirect_stdout(stdout_io),
            contextlib.redirect_stderr(stderr_io),
        ):
            # Fill in defaults for missing optional arguments
            for param in command.params:
                if param.name not in kwargs:
                    if param.multiple or param.nargs == -1:
                        if param.default in (None, click_unset):
                            kwargs[param.name] = ()
                        else:
                            kwargs[param.name] = tuple(param.default)
                    elif param.default is click_unset:
                        kwargs[param.name] = None
                    else:
                        kwargs[param.name] = param.default

            # Convert array parameters to the types expected by each command's callback
            for param in command.params:
                if (
                    param.name in kwargs
                    and (param.multiple or param.nargs == -1)
                    and isinstance(kwargs[param.name], list)
                ):
                    kwargs[param.name] = tuple(
                        param.type.convert(value, param, None) for value in kwargs[param.name]
                    )
                # MCP clients may send booleans as strings such as "false", which are truthy
                elif (
                    isinstance(param.type, click.types.BoolParamType)
                    and kwargs.get(param.name) is not None
                ):
                    kwargs[param.name] = param.type.convert(kwargs[param.name], param, None)

            command.callback(**kwargs)  # type: ignore[misc]
        return stdout_io.getvalue().strip() or stderr_io.getvalue().strip()

    return wrapper


def cmd_to_function_tool(cmd: click.Command) -> "FunctionTool | None":
    """
    Convert a stdio-only CLI command to a FunctionTool.

    Args:
        cmd: The Click command to convert.

    Returns:
        FunctionTool if the command has been decorated with @mlflow_mcp,
        None if the command is not exposed or already has a shared tool implementation.
    """
    from fastmcp.tools import FunctionTool

    tool_name = get_mcp_tool_name(cmd)
    if tool_name is None or tool_name in _SHARED_TOOL_NAMES:
        return None

    return FunctionTool(
        fn=fn_wrapper(cmd),
        name=tool_name,
        description=(cmd.help or "").strip(),
        parameters=get_input_schema(cmd.params),
    )


def register_prompts(mcp: "FastMCP") -> None:
    """Register AI commands as MCP prompts."""
    from mlflow.telemetry.events import AiCommandRunEvent
    from mlflow.telemetry.track import _record_event

    for command in list_commands():
        # Convert slash-separated keys to underscores for MCP names
        mcp_name = command["key"].replace("/", "_")

        # Create a closure to capture the command key
        def make_prompt(cmd_key: str):
            @mcp.prompt(name=mcp_name, description=command["description"])
            def ai_command_prompt() -> str:
                """Execute an MLflow AI command prompt."""
                _record_event(AiCommandRunEvent, {"command_key": cmd_key, "context": "mcp"})
                return get_command_body(cmd_key)

            return ai_command_prompt

        # Register the prompt
        make_prompt(command["key"])


def _is_tool_enabled(category: str) -> bool:
    """Check if a tool category is enabled based on MLFLOW_MCP_TOOLS env var."""
    tools_config = MLFLOW_MCP_TOOLS.lower().strip()

    # Handle preset categories
    if tools_config == "all":
        return True
    if tools_config == "genai":
        return category.lower() in _GENAI_TOOLS
    if tools_config == "ml":
        return category.lower() in _ML_TOOLS

    # Handle comma-separated list of individual tools
    enabled_tools = {t.strip().lower() for t in tools_config.split(",")}
    return category.lower() in enabled_tools


async def _call_stdio_tool(fn, workspace, arguments):
    def run():
        with stdio_tool_context(workspace) as ctx:
            return fn(ctx, **arguments)

    return await anyio.to_thread.run_sync(run)


def shared_function_tools(tools, *, workspaces_enabled, capabilities, call_tool):
    return [
        _shared_function_tool(
            tool,
            workspaces_enabled=workspaces_enabled,
            capabilities=capabilities,
            call_tool=call_tool,
        )
        for tool in tools
        if tool.required_capability is None or tool.required_capability in capabilities
    ]


def _shared_function_tool(
    tool: SharedTool,
    *,
    workspaces_enabled: bool,
    capabilities: Set[ToolCapability],
    call_tool: Callable[[Callable[..., Any], str | None, dict[str, Any]], Awaitable[Any]],
) -> "FunctionTool":
    from fastmcp.tools import FunctionTool
    from mcp.types import ToolAnnotations

    @functools.wraps(tool.fn)
    async def entry(**kwargs):
        workspace = kwargs.pop("workspace", None) if workspaces_enabled else None
        result = await call_tool(tool.fn, workspace, kwargs)
        return message_to_dict(result) if isinstance(result, Message) else result

    # FastMCP uses the callable signature for both validation and tools/list.
    # ctx gives the tool its tracking and tracing clients. The transport supplies it,
    # so it isn't an argument the MCP caller can set.
    signature = inspect.signature(tool.fn)
    parameters = dict(signature.parameters)
    del parameters["ctx"]
    for name, capability in tool.parameter_capabilities.items():
        if capability not in capabilities:
            del parameters[name]
    if workspaces_enabled:
        annotation = Annotated[
            str | None,
            Field(
                description=(
                    "Workspace name to use for this call only. If omitted, the call uses "
                    "the client's configured workspace, or the tracking server's default "
                    "if the client has no workspace set."
                )
            ),
        ]
        parameters["workspace"] = inspect.Parameter(
            "workspace", inspect.Parameter.KEYWORD_ONLY, default=None, annotation=annotation
        )
    return_type = signature.return_annotation
    schema_kwargs = {}
    if inspect.isclass(return_type) and issubclass(return_type, Message):
        # FastMCP sees a JSON object; its fields come from the REST response descriptor.
        schema_kwargs["output_schema"] = response_schema(return_type.DESCRIPTOR)
        return_type = dict[str, Any]
    entry.__signature__ = signature.replace(
        parameters=parameters.values(), return_annotation=return_type
    )
    entry.__annotations__ = {
        **{name: param.annotation for name, param in parameters.items()},
        "return": return_type,
    }
    return FunctionTool.from_function(
        entry,
        name=tool.name,
        **schema_kwargs,
        annotations=ToolAnnotations(
            readOnlyHint=tool.read_only,
            destructiveHint=None if tool.read_only else tool.destructive,
            openWorldHint=False,
        ),
    )


def create_mcp() -> "FastMCP":
    from fastmcp import FastMCP

    shared_tools = [tool for tool in SHARED_TOOLS if _is_tool_enabled(tool.category)]
    workspaces_enabled = bool(shared_tools) and stdio_supports_workspaces()
    tools = shared_function_tools(
        shared_tools,
        workspaces_enabled=workspaces_enabled,
        capabilities={"trace_archival"}
        if _is_tool_enabled("experiments") and stdio_trace_archival_enabled()
        else set(),
        call_tool=_call_stdio_tool,
    )

    for category, commands in {
        "traces": traces_cli.commands,
        "scorers": scorers_cli.commands,
        "experiments": mlflow.experiments.commands.commands,
        "runs": mlflow.runs.commands.commands,
        "models": models_cli.commands.commands,
        "deployments": deployments_cli.commands.commands,
    }.items():
        if _is_tool_enabled(category):
            tools.extend(
                tool for cmd in commands.values() if (tool := cmd_to_function_tool(cmd)) is not None
            )

    mcp = FastMCP(name="Mlflow MCP", tools=tools)
    register_prompts(mcp)
    return mcp


def run_server() -> None:
    mcp = create_mcp()
    mcp.run(show_banner=False)


if __name__ == "__main__":
    run_server()
