import { afterEach, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { renderHook } from '@testing-library/react';

import { AggregationType, TIME_BUCKET_DIMENSION_KEY } from '@databricks/web-shared/model-trace-explorer';
import { GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS, useGenAIOverviewTraceState } from './useGenAIOverviewState';
import { alignToTimeBucketStart } from '../utils/chartUtils';

const mockQuery = jest.fn<(options: { enabled: boolean; timeIntervalSeconds: number }) => Record<string, unknown>>();
const mockHistory = jest.fn<(options: { experimentId: string; enabled: boolean }) => Record<string, unknown>>();

jest.mock('./useTraceMetricsQuery', () => ({
  useTraceMetricsQuery: (options: Parameters<typeof mockQuery>[0]) => mockQuery(options),
}));
jest.mock('../../../components/traces/hooks/useExperimentContainsTraces', () => ({
  useExperimentContainsTraces: (options: Parameters<typeof mockHistory>[0]) => mockHistory(options),
}));

const chartDate = Date.UTC(2026, 11, 19);
const yearBucket = alignToTimeBucketStart(Date.UTC(2026, 6, 1), GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS);

const traceCount = (timeMs: number, count: number) => ({
  data_points: [
    {
      dimensions: { [TIME_BUCKET_DIMENSION_KEY]: new Date(timeMs).toISOString() },
      values: { [AggregationType.COUNT]: count },
    },
  ],
});

const emptyQuery = { data: { data_points: [] }, isLoading: false };

describe('useGenAIOverviewTraceState', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    jest.setSystemTime(chartDate);
    mockQuery.mockReset().mockReturnValue(emptyQuery);
    mockHistory.mockReset().mockReturnValue({ containsTraces: false, isLoading: false });
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  test('keeps the 30-day trace chart and skips historical lookups when it has data', () => {
    mockQuery.mockImplementation(({ enabled }) => (enabled ? { data: traceCount(chartDate, 3) } : emptyQuery));

    const { result } = renderHook(() => useGenAIOverviewTraceState('123'));

    expect(result.current.state).toMatchObject({ status: 'ready', totalCount: 3 });
    expect(mockHistory).toHaveBeenLastCalledWith({ experimentId: '123', enabled: false });
    expect(mockQuery).toHaveBeenLastCalledWith(expect.objectContaining({ enabled: false }));
  });

  test('waits for trace history before querying the last year', () => {
    mockHistory.mockReturnValue({ containsTraces: false, isLoading: true });
    const { result, rerender } = renderHook(() => useGenAIOverviewTraceState('123'));

    expect(result.current.state).toEqual({ status: 'loading' });
    expect(mockQuery).toHaveBeenLastCalledWith(expect.objectContaining({ enabled: false }));

    mockHistory.mockReturnValue({ containsTraces: true, isLoading: false });
    mockQuery.mockImplementation(({ timeIntervalSeconds }) =>
      timeIntervalSeconds === GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS ? { data: traceCount(yearBucket, 11) } : emptyQuery,
    );
    rerender();

    expect(result.current.state).toMatchObject({
      status: 'ready',
      totalCount: 11,
      yearRange: { startTimeMs: Date.UTC(2025, 11, 19), endTimeMs: chartDate },
    });
    expect(mockQuery).toHaveBeenLastCalledWith(
      expect.objectContaining({
        enabled: true,
        timeIntervalSeconds: GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS,
      }),
    );
  });

  test('distinguishes older-only activity, an empty experiment, and a failing history query', () => {
    mockQuery.mockImplementation(({ timeIntervalSeconds }) =>
      timeIntervalSeconds === GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS
        ? emptyQuery
        : { ...emptyQuery, isRefetchError: true, error: new Error('background poll failed') },
    );
    mockHistory.mockReturnValue({ containsTraces: true, isLoading: false });
    const { result, rerender } = renderHook(() => useGenAIOverviewTraceState('123'));

    expect(result.current.state).toMatchObject({ status: 'empty', hasOlderTraces: true });

    mockHistory.mockReturnValue({ containsTraces: false, isLoading: false });
    rerender();
    expect(result.current.state).toMatchObject({ status: 'empty' });
    expect(result.current.state).not.toHaveProperty('hasOlderTraces');

    const retry = jest.fn();
    mockHistory.mockReturnValue({ isLoading: false, error: new Error('query failed'), refetch: retry });
    rerender();
    expect(result.current.state).toEqual({ status: 'error' });
    result.current.retry();
    expect(retry).toHaveBeenCalledTimes(1);
  });

  test('retries a failed year query and leaves first-trace onboarding hidden', () => {
    const retry = jest.fn();
    mockHistory.mockReturnValue({ containsTraces: true, isLoading: false });
    mockQuery.mockImplementation(({ timeIntervalSeconds }) =>
      timeIntervalSeconds === GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS
        ? { error: new Error('query failed'), refetch: retry }
        : emptyQuery,
    );

    const { result } = renderHook(() => useGenAIOverviewTraceState('123'));

    expect(result.current.state).toEqual({ status: 'error' });
    result.current.retry();
    expect(retry).toHaveBeenCalledTimes(1);
  });
});
