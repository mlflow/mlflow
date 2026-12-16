import { describe, expect, it } from '@jest/globals';

import { getMcpServerRoute } from './utils';

describe('getMcpServerRoute', () => {
  it('links to the version page when the version is known', () => {
    expect(getMcpServerRoute({ name: 'com.example/weather', version: '1.0.0+build' })).toBe(
      '/mcp-registry/com.example%2Fweather?version=1.0.0%2Bbuild',
    );
  });
});
