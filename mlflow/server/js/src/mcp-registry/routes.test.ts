import { describe, expect, it } from '@jest/globals';
import { getMcpServerRoute } from '@databricks/web-shared/model-trace-explorer/v2/mcp-servers/utils';
import MCPRegistryRoutes from './routes';

describe('MCPRegistryRoutes.getMCPServerDetailRoute', () => {
  // The trace drawer links to MCP servers with its own copy of this route, since web-shared can't import it.
  it.each([{ version: undefined }, { version: '1.0.0-beta+1' }])(
    'gives the same path as the trace drawer for a name with a slash and version $version',
    ({ version }) => {
      const name = 'com.example/weather';
      expect(MCPRegistryRoutes.getMCPServerDetailRoute(name, version)).toBe(getMcpServerRoute({ name, version }));
    },
  );
});
