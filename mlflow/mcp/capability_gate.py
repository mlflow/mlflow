import functools
from collections.abc import Callable, Collection

import anyio
from fastmcp.exceptions import ToolError
from fastmcp.server.middleware import Middleware
from fastmcp.tools import FunctionTool

from mlflow.mcp.server import shared_function_tools
from mlflow.mcp.tools import SharedTool, ToolCapability


class CapabilityGate(Middleware):
    def __init__(
        self,
        tools: Collection[SharedTool],
        *,
        enabled_capabilities: Callable[[], frozenset[ToolCapability]],
        workspaces_enabled: bool,
        call_tool,
    ):
        self._enabled_capabilities = enabled_capabilities
        self._gated = {
            tool.name: tool
            for tool in tools
            if tool.required_capability or tool.parameter_capabilities
        }
        self._all_capabilities = frozenset(
            capability
            for tool in self._gated.values()
            for capability in (tool.required_capability, *tool.parameter_capabilities.values())
            if capability is not None
        )

        @functools.cache
        def build_tools_for_capabilities(
            enabled: frozenset[ToolCapability],
        ) -> dict[str, FunctionTool]:
            return {
                tool.name: tool
                for tool in shared_function_tools(
                    tools,
                    workspaces_enabled=workspaces_enabled,
                    capabilities=enabled,
                    call_tool=call_tool,
                )
            }

        self._build_tools_for_capabilities = build_tools_for_capabilities

    @property
    def registered_tools(self) -> list[FunctionTool]:
        # Register every supported signature so a capability can be enabled after startup.
        return list(self._build_tools_for_capabilities(self._all_capabilities).values())

    async def on_list_tools(self, context, call_next):
        listed = await call_next(context)
        if not self._gated:
            return listed
        enabled_capabilities = await anyio.to_thread.run_sync(self._enabled_capabilities)
        available_tools_by_name = self._build_tools_for_capabilities(enabled_capabilities)
        result = []
        for tool in listed:
            if tool.name not in self._gated:
                result.append(tool)
            elif tool.name in available_tools_by_name:
                result.append(available_tools_by_name[tool.name])
        return result

    def _required_capabilities_for_call(
        self, tool_name: str, argument_names: Collection[str]
    ) -> set[ToolCapability]:
        tool = self._gated.get(tool_name)
        if tool is None:
            return set()
        required = {
            cap for name, cap in tool.parameter_capabilities.items() if name in argument_names
        }
        if tool.required_capability is not None:
            required.add(tool.required_capability)
        return required

    async def on_call_tool(self, context, call_next):
        required = self._required_capabilities_for_call(
            context.message.name, context.message.arguments or {}
        )
        if required:
            enabled = await anyio.to_thread.run_sync(self._enabled_capabilities)
            if missing := required - enabled:
                raise ToolError(f"Disabled server capabilities: {', '.join(sorted(missing))}")
        return await call_next(context)
