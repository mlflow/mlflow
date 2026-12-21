import { describe, beforeEach, test, jest, expect } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import React from 'react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { useEndpointHasTracesQuery } from './useEndpointHasTracesQuery';

jest.mock('@databricks/web-shared/genai-traces-table', () => ({
  ...jest.requireActual<typeof import('@databricks/web-shared/genai-traces-table')>(
    '@databricks/web-shared/genai-traces-table',
  ),
  searchMlflowTracesQueryFn: jest.fn(),
}));

function createWrapper() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
}

describe('useEndpointHasTracesQuery', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  test('searches the endpoint experiment for a trace linked to the endpoint', async () => {
    jest.mocked(searchMlflowTracesQueryFn).mockResolvedValue([{ trace_id: 'tr-1' } as any]);

    const { result } = renderHook(() => useEndpointHasTracesQuery('ep-1', 'exp-1'), { wrapper: createWrapper() });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(result.current.data).toBe(true);
    expect(searchMlflowTracesQueryFn).toHaveBeenCalledWith(
      expect.objectContaining({
        locations: [{ type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } }],
        filter: "metadata.`mlflow.gateway.endpointId` = 'ep-1'",
        pageSize: 1,
        limit: 1,
      }),
    );
  });

  test('returns false when no trace is linked to the endpoint', async () => {
    jest.mocked(searchMlflowTracesQueryFn).mockResolvedValue([]);

    const { result } = renderHook(() => useEndpointHasTracesQuery('ep-1', 'exp-1'), { wrapper: createWrapper() });

    await waitFor(() => expect(result.current.isSuccess).toBe(true));
    expect(result.current.data).toBe(false);
  });

  test('does not search when manually refreshed without an experiment', async () => {
    const { result } = renderHook(() => useEndpointHasTracesQuery('ep-1', undefined), { wrapper: createWrapper() });

    await act(async () => {
      await result.current.refetch();
    });

    expect(searchMlflowTracesQueryFn).not.toHaveBeenCalled();
  });

  test('does not search when the endpoint has no experiment', () => {
    renderHook(() => useEndpointHasTracesQuery('ep-1', undefined), { wrapper: createWrapper() });

    expect(searchMlflowTracesQueryFn).not.toHaveBeenCalled();
  });
});
