import { describe, expect, it } from '@jest/globals';
import { buildMCPServerTraceFilter } from './traceFilter';

describe('buildMCPServerTraceFilter', () => {
  it.each([
    { versions: undefined, expected: "mcp_server = 'com.example/weather'" },
    { versions: ['1.0.0'], expected: "mcp_server = 'com.example/weather' AND mcp_server.version = '1.0.0'" },
    {
      versions: ['2.0.0', '1.0.0'],
      expected: "mcp_server = 'com.example/weather' AND mcp_server.version IN ('2.0.0', '1.0.0')",
    },
  ])('filters by the server and the versions $versions', ({ versions, expected }) => {
    expect(buildMCPServerTraceFilter({ serverName: 'com.example/weather', versions })).toBe(expected);
  });

  it('wraps a value with a single quote in double quotes, since the backend takes no escapes', () => {
    expect(buildMCPServerTraceFilter({ serverName: "o'reilly/mcp", versions: ["1.0'beta", '2.0.0'] })).toBe(
      `mcp_server = "o'reilly/mcp" AND mcp_server.version IN ("1.0'beta", '2.0.0')`,
    );
  });
});
