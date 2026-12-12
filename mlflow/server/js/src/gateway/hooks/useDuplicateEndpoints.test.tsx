import { describe, afterEach, test, jest, expect, beforeEach } from '@jest/globals';
import { renderHook, cleanup, act } from '@testing-library/react';
import React from 'react';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { useDuplicateEndpoints } from './useDuplicateEndpoints';
import { GatewayApi } from '../api';
import type { Endpoint } from '../types';

function createWrapper() {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: { retry: false },
      mutations: { retry: false },
    },
  });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

describe('useDuplicateEndpoints', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  afterEach(() => {
    cleanup();
  });

  test('preserves rate_limit_config when duplicating an endpoint', async () => {
    const rateLimitConfig = {
      rate_limits: [{ key: 'SERVICE' as const, renewal_period: 'MINUTE' as const, requests: 120 }],
    };
    const source: Endpoint = {
      endpoint_id: 'ep-1',
      name: 'prod-chat',
      created_at: 1700000000000,
      last_updated_at: 1700000000000,
      model_mappings: [
        {
          mapping_id: 'm-1',
          endpoint_id: 'ep-1',
          model_definition_id: 'd-1',
          weight: 1,
          linkage_type: 'PRIMARY',
          created_at: 1700000000000,
        },
      ],
      rate_limit_config: rateLimitConfig,
    };

    const createSpy = jest.spyOn(GatewayApi, 'createEndpoint').mockResolvedValue({
      endpoint: { ...source, endpoint_id: 'ep-2', name: 'prod-chat-copy-1' },
    });

    const { result } = renderHook(() => useDuplicateEndpoints(), { wrapper: createWrapper() });

    await act(async () => {
      await result.current.duplicateEndpoints([source], ['prod-chat']);
    });

    expect(createSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'prod-chat-copy-1',
        rate_limit_config: rateLimitConfig,
      }),
    );
  });
});
