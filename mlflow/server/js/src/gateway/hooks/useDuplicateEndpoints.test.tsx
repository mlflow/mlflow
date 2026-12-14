import { describe, afterEach, test, jest, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import React from 'react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { useDuplicateEndpoints } from './useDuplicateEndpoints';
import { GatewayApi } from '../api';
import type { Endpoint } from '../types';

function createWrapper() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

const makeEndpoint = (overrides: Partial<Endpoint>): Endpoint =>
  ({
    endpoint_id: 'ep-1',
    name: 'my-endpoint',
    model_mappings: [{ mapping_id: 'm-1', endpoint_id: 'ep-1', model_definition_id: 'md-1', weight: 1, created_at: 0 }],
    created_at: 0,
    last_updated_at: 0,
    ...overrides,
  }) as Endpoint;

describe('useDuplicateEndpoints', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test.each([
    [true, true, true, true],
    [true, false, true, false],
    [false, false, false, false],
    // A row from before exclude_content required usage tracking is copied as "off"
    [false, true, false, false],
    // Missing flags are copied as the UI shows them: off
    [undefined, undefined, false, false],
  ])(
    'copies the tracing mode (usage_tracking=%s, exclude_content=%s)',
    async (usageTracking, excludeContent, expectedUsageTracking, expectedExcludeContent) => {
      const createEndpoint = jest
        .spyOn(GatewayApi, 'createEndpoint')
        .mockResolvedValue({ endpoint: makeEndpoint({ endpoint_id: 'ep-2', name: 'my-endpoint-copy' }) } as any);
      const { result } = renderHook(() => useDuplicateEndpoints(), { wrapper: createWrapper() });

      await act(() =>
        result.current.duplicateEndpoints(
          [makeEndpoint({ usage_tracking: usageTracking, exclude_content: excludeContent })],
          ['my-endpoint'],
        ),
      );

      const payload = createEndpoint.mock.calls[0][0];
      expect(payload.usage_tracking).toBe(expectedUsageTracking);
      if (expectedExcludeContent) {
        expect(payload.exclude_content).toBe(true);
      } else {
        expect(payload).not.toHaveProperty('exclude_content');
      }
    },
  );
});
