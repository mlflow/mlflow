import { createMLflowRoutePath, generatePath } from '../../RoutingUtils';
import type { ModelTraceSpanMcpServer, ModelTraceSpanNode } from '../ModelTrace.types';

export type McpServerReference = Pick<ModelTraceSpanMcpServer, 'name' | 'version'>;

// Mirrors MCPRegistryRoutes.getMCPServerDetailRoute, which web-shared cannot import.
export const getMcpServerRoute = ({ name, version }: McpServerReference): string => {
  const route = generatePath(createMLflowRoutePath('/mcp-registry/:serverName'), {
    serverName: encodeURIComponent(name),
  });
  return version ? `${route}?version=${encodeURIComponent(version)}` : route;
};

export const collectMcpServerNames = (nodes: ModelTraceSpanNode[]): string[] => {
  const names = new Set<string>();
  const stack = [...nodes];
  while (stack.length > 0) {
    const node = stack.pop() as ModelTraceSpanNode;
    if (node.mcpServer) {
      names.add(node.mcpServer.name);
    }
    // Pushed one by one: spreading a span's children into the call overflows the stack for very wide spans.
    for (const child of node.children ?? []) {
      stack.push(child);
    }
  }
  return [...names].sort((a, b) => a.localeCompare(b));
};
