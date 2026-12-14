import { describe, it, test, expect } from '@jest/globals';
import {
  generateCopyName,
  getEndpointUsageTrackingMode,
  getUsageTrackingFlags,
  hasMixedTypeSafeProviders,
} from './gatewayUtils';

describe('gatewayUtils', () => {
  describe('hasMixedTypeSafeProviders', () => {
    it.each<[string[], boolean]>([
      [[], false],
      [['typesafe'], false],
      [['typesafe', 'typesafe'], false],
      [['typesafe', ''], false],
      [['openai', 'anthropic'], false],
      [['typesafe', 'openai'], true],
      [['anthropic', 'typesafe'], true],
    ])('checks provider compatibility for %j', (providers, expected) => {
      expect(hasMixedTypeSafeProviders(providers.map((provider) => ({ provider })))).toBe(expected);
    });
  });

  describe('generateCopyName', () => {
    it('generates a basic copy name', () => {
      expect(generateCopyName('my-endpoint', [])).toBe('my-endpoint-copy-1');
    });

    it('avoids conflicts with existing names', () => {
      expect(generateCopyName('my-endpoint', ['my-endpoint-copy-1'])).toBe('my-endpoint-copy-2');
    });

    it('skips multiple conflicting names', () => {
      const existing = ['my-endpoint-copy-1', 'my-endpoint-copy-2', 'my-endpoint-copy-3'];
      expect(generateCopyName('my-endpoint', existing)).toBe('my-endpoint-copy-4');
    });

    it('does not conflict with unrelated names', () => {
      expect(generateCopyName('my-endpoint', ['other-endpoint', 'another-copy-1'])).toBe('my-endpoint-copy-1');
    });

    it('handles the original name being in the list', () => {
      expect(generateCopyName('my-endpoint', ['my-endpoint'])).toBe('my-endpoint-copy-1');
    });
  });
});

describe('getEndpointUsageTrackingMode', () => {
  test.each([
    [false, false, 'off'],
    [false, true, 'off'],
    [true, true, 'metadata_only'],
    [true, false, 'full'],
    [undefined, undefined, 'off'],
  ] as const)('usage_tracking=%s exclude_content=%s -> %s', (usageTracking, excludeContent, expected) => {
    expect(getEndpointUsageTrackingMode({ usage_tracking: usageTracking, exclude_content: excludeContent })).toBe(
      expected,
    );
  });
});

describe('getUsageTrackingFlags', () => {
  test.each(['off', 'metadata_only', 'full'] as const)('round-trips %s', (mode) => {
    const { usageTracking, excludeContent } = getUsageTrackingFlags(mode);
    expect(getEndpointUsageTrackingMode({ usage_tracking: usageTracking, exclude_content: excludeContent })).toBe(mode);
  });

  test('never enables exclude_content without usage tracking', () => {
    expect(getUsageTrackingFlags('off')).toEqual({ usageTracking: false, excludeContent: false });
  });
});
