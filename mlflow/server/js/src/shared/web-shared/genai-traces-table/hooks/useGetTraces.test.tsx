import { describe, expect, jest, test } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import React from 'react';

import type { ModelTrace, ModelTraceInfoV3 } from '../../model-trace-explorer/ModelTrace.types';
import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';

import { useGetTraces, type GetTraceFunction } from './useGetTraces';

const makeTraceInfo = (traceId: string): ModelTraceInfoV3 => ({
  trace_id: traceId,
  trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } },
  request_time: '1625247600000',
  state: 'OK',
  trace_metadata: {},
  tags: {},
});

describe('useGetTraces', () => {
  test('refetches cached traces within the fetch window on mount', async () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );
    const traceInfo = makeTraceInfo('trace-a');
    queryClient.setQueryData(['getTrace', 'trace-a'], { info: traceInfo, data: { spans: [] } });
    const getTrace = jest.fn<GetTraceFunction>().mockResolvedValue({ info: traceInfo, data: { spans: [] } });

    renderHook(() => useGetTraces(getTrace, [traceInfo], { maxConcurrentFetches: 1 }), { wrapper });

    await waitFor(() => expect(getTrace).toHaveBeenCalledWith('trace-a', traceInfo));
  });

  test('starts the next trace only after a fetch slot becomes available', async () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    );
    const resolvers = new Map<string, (trace: ModelTrace) => void>();
    const getTrace = jest.fn<GetTraceFunction>(
      (traceId, traceInfo) =>
        new Promise<ModelTrace | undefined>((resolve) => {
          resolvers.set(traceId ?? '', resolve);
        }),
    );
    const traceInfos = ['trace-a', 'trace-b', 'trace-c'].map(makeTraceInfo);

    renderHook(() => useGetTraces(getTrace, traceInfos, { maxConcurrentFetches: 1 }), { wrapper });

    await waitFor(() => expect(getTrace).toHaveBeenCalledTimes(1));
    expect(getTrace).toHaveBeenLastCalledWith('trace-a', traceInfos[0]);

    await act(async () => resolvers.get('trace-a')?.({ info: traceInfos[0], data: { spans: [] } }));

    await waitFor(() => expect(getTrace).toHaveBeenCalledTimes(2));
    expect(getTrace).toHaveBeenLastCalledWith('trace-b', traceInfos[1]);
  });
});
