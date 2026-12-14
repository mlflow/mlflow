import { describe, test, expect, jest, beforeEach, afterEach } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import React from 'react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { GatewayApi } from '../api';
import { getBudgetWindowsRefetchInterval, useBudgetWindowsQuery } from './useBudgetWindowsQuery';

const NOW = Date.parse('2026-03-01T08:00:00Z');

const windowsEndingAt = (...windowEnds: number[]) => ({
  windows: windowEnds.map((windowEnd, i) => ({
    budget_policy_id: `bp-${i}`,
    window_start_ms: NOW - 60_000,
    window_end_ms: windowEnd,
    current_spend: 0,
  })),
});

describe('getBudgetWindowsRefetchInterval', () => {
  test('does not refetch when there are no windows', () => {
    expect(getBudgetWindowsRefetchInterval(undefined, false, NOW)).toBe(false);
    expect(getBudgetWindowsRefetchInterval({ windows: [] }, false, NOW)).toBe(false);
  });

  test('refetches 1 second after the earliest window ends', () => {
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW + 3_600_000, NOW + 30_000), false, NOW)).toBe(31_000);
  });

  test('waits at least 5 seconds, also for a window that has already ended', () => {
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW + 1_000), false, NOW)).toBe(5_000);
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW - 60_000), false, NOW)).toBe(5_000);
  });

  test('refetches at least every 5 minutes, so spend does not go stale while every window is long', () => {
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW + 30 * 86_400_000), false, NOW)).toBe(300_000);
  });

  test('waits 30 seconds between attempts while the request fails', () => {
    // The windows look ended only because no fresh data arrives, so the 5 s minimum would poll a down server.
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW - 60_000), true, NOW)).toBe(30_000);
    expect(getBudgetWindowsRefetchInterval(windowsEndingAt(NOW + 3_600_000), true, NOW)).toBe(30_000);
  });

  test('keeps retrying every 30 seconds when the request fails before any windows arrived', () => {
    expect(getBudgetWindowsRefetchInterval(undefined, true, NOW)).toBe(30_000);
    expect(getBudgetWindowsRefetchInterval({ windows: [] }, true, NOW)).toBe(30_000);
  });
});

describe('useBudgetWindowsQuery', () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    jest.useFakeTimers();
    jest.setSystemTime(NOW);
    queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  });

  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
    queryClient.clear();
  });

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  test('shows the windows once the server recovers from a failed first request', async () => {
    const window = {
      budget_policy_id: 'bp-1',
      window_start_ms: NOW - 60_000,
      window_end_ms: NOW + 3_600_000,
      current_spend: 0.75,
    };
    const getBudgetWindows = jest
      .spyOn(GatewayApi, 'getBudgetWindows')
      .mockRejectedValueOnce(new Error('Service unavailable'))
      .mockResolvedValue({ windows: [window] });

    const { result } = renderHook(() => useBudgetWindowsQuery(), { wrapper });

    await waitFor(() => {
      expect(result.current.error?.message).toBe('Service unavailable');
    });
    expect(result.current.data).toEqual({});

    await act(async () => {
      jest.advanceTimersByTime(30_000);
    });

    await waitFor(() => {
      expect(result.current.data).toEqual({ 'bp-1': window });
    });
    expect(result.current.error).toBeUndefined();
    expect(getBudgetWindows).toHaveBeenCalledTimes(2);
  });
});
