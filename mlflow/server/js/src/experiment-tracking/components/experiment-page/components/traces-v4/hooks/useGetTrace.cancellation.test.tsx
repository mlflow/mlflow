import React from 'react';
import { afterEach, describe, expect, it, jest } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';

import { QueryClient, QueryClientProvider } from '../../../../../../common/utils/reactQueryHooks';
import { getTrace } from '../../../../../utils/TraceUtils';
import { getTraceSpanOutline } from '@databricks/web-shared/model-trace-explorer/api';
import { DRAWER_TRACE_OUTLINE_QUERY_KEY, useGetTrace, useGetTraceOutline } from './useGetTrace';

jest.mock('../../../../../utils/TraceUtils', () => ({ getTrace: jest.fn() }));
jest.mock('@databricks/web-shared/model-trace-explorer/api', () => ({
  ...jest.requireActual<any>('@databricks/web-shared/model-trace-explorer/api'),
  getTraceSpanOutline: jest.fn(),
}));
jest.mock('@databricks/web-shared/genai-traces-table', () => ({
  ...jest.requireActual<any>('@databricks/web-shared/genai-traces-table'),
  shouldUseTracesV4API: () => false,
  useFetchTraceV4LazyQuery: () => undefined,
}));

describe('drawer trace request cancellation', () => {
  afterEach(() => {
    jest.clearAllMocks();
  });
  it('aborts the old transport when the selected trace changes', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    jest.mocked(getTrace).mockImplementation(() => new Promise(() => {}));
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    const { rerender, unmount } = renderHook(({ id }) => useGetTrace(id), {
      initialProps: { id: 'tr-first' },
      wrapper,
    });
    try {
      await waitFor(() => expect(getTrace).toHaveBeenCalledTimes(1));
      expect(jest.mocked(getTrace).mock.calls[0][3]?.compactPayloads).toBe(true);
      const first = jest.mocked(getTrace).mock.calls[0][3]?.signal;
      expect(first).toBeInstanceOf(AbortSignal);
      expect(first?.aborted).toBe(false);
      rerender({ id: 'tr-second' });
      await waitFor(() => expect(getTrace).toHaveBeenCalledTimes(2));
      expect(first?.aborted).toBe(true);
      const second = jest.mocked(getTrace).mock.calls[1][3]?.signal;
      expect(second?.aborted).toBe(false);
      unmount();
      expect(second?.aborted).toBe(true);
    } finally {
      unmount();
      await act(async () => client.clear());
      jest.clearAllMocks();
    }
  });
});

describe('drawer span outline cache', () => {
  const outline = [
    {
      trace_id: 'tr-first',
      span_id: '0000000000000001',
      trace_state: '',
      parent_span_id: null,
      name: 'root',
      start_time_unix_nano: '0',
      end_time_unix_nano: '1',
      status: { code: 'STATUS_CODE_OK' as const },
      attributes: {},
    },
  ];

  it.each(['fresh', 'expired', 'invalidated'] as const)('reopens a trace with a %s outline', async (state) => {
    const client = new QueryClient();
    const key = [DRAWER_TRACE_OUTLINE_QUERY_KEY, 'tr-first'];
    const wrapper = ({ children }: { children: React.ReactNode }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    );
    jest.mocked(getTraceSpanOutline).mockResolvedValue(outline);
    const open = () => renderHook(() => useGetTraceOutline('tr-first', true), { wrapper });
    const first = open();
    let reopened: ReturnType<typeof open> | undefined;

    try {
      await waitFor(() => expect(first.result.current.spans).toEqual(outline));
      first.unmount();
      expect(client.getQueryData(key)).toEqual(outline);

      if (state === 'expired') {
        client.setQueryData(key, outline, { updatedAt: Date.now() - 301_000 });
      } else if (state === 'invalidated') {
        await client.invalidateQueries({ queryKey: key });
      }

      reopened = open();
      expect(reopened.result.current.spans).toEqual(state === 'fresh' ? outline : undefined);
      await waitFor(() => expect(reopened?.result.current.spans).toEqual(outline));
      expect(getTraceSpanOutline).toHaveBeenCalledTimes(state === 'fresh' ? 1 : 2);
    } finally {
      first.unmount();
      reopened?.unmount();
      client.clear();
      jest.clearAllMocks();
    }
  });
});
