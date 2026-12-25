import { describe, it, expect, beforeEach } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { rest } from 'msw';
import { QueryClient, QueryClientProvider, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { setupServer } from '../../common/utils/setup-msw';
import { OverviewChartProvider } from '../../experiment-tracking/pages/experiment-overview/OverviewChartContext';
import { OTHER_CALLERS } from '../utils/gatewayFeatures';
import { useTraceRequestsChartData } from '../../experiment-tracking/pages/experiment-overview/hooks/useTraceRequestsChartData';
import { useTraceErrorsChartData } from '../../experiment-tracking/pages/experiment-overview/hooks/useTraceErrorsChartData';
import { TRACE_METRICS_QUERY_KEY } from '../../experiment-tracking/pages/experiment-overview/hooks/useTraceMetricsQuery';
import { useGatewayFeatureRequestsChartData } from './useGatewayFeatureRequestsChartData';

const FIRST_BUCKET = '2026-11-13T10:00:00Z';
const SECOND_BUCKET = '2026-11-13T11:00:00Z';

type CountsByBucket = Record<string, Record<string, number>>;

describe('useGatewayFeatureRequestsChartData', () => {
  const server = setupServer();
  let capturedRequests: any[] = [];

  // Requests per caller in each bucket, and each bucket's total, which can include traces that have no caller.
  const respondWith = (byCaller: CountsByBucket, totals: Record<string, number>) => {
    server.use(
      rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/metrics'), async (req, res, ctx) => {
        const body = await req.json();
        capturedRequests.push(body);
        const dataPoints = body.dimensions.includes('gateway_caller')
          ? Object.entries(byCaller).flatMap(([bucket, counts]) =>
              Object.entries(counts).map(([caller, count]) => ({
                metric_name: 'trace_count',
                dimensions: { time_bucket: bucket, gateway_caller: caller },
                values: { COUNT: count },
              })),
            )
          : Object.entries(totals).map(([bucket, count]) => ({
              metric_name: 'trace_count',
              dimensions: { time_bucket: bucket, trace_status: 'OK' },
              values: { COUNT: count },
            }));
        return res(ctx.json({ data_points: dataPoints.slice(0, body.max_results ?? 1000) }));
      }),
    );
  };

  const createWrapper =
    (timeBuckets = [new Date(FIRST_BUCKET).getTime(), new Date(SECOND_BUCKET).getTime()]) =>
    ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <OverviewChartProvider
          experimentIds={['exp-1']}
          startTimeMs={timeBuckets[0]}
          endTimeMs={timeBuckets[timeBuckets.length - 1]}
          timeIntervalSeconds={3600}
          timeBuckets={timeBuckets}
          filters={['trace.status = "OK"']}
        >
          {children}
        </OverviewChartProvider>
      </QueryClientProvider>
    );
  const wrapper = createWrapper();

  beforeEach(() => {
    capturedRequests = [];
  });

  it('breaks each time bucket down by MLflow feature, with the rest of its requests as other', async () => {
    respondWith(
      {
        [FIRST_BUCKET]: { judge: 2, simulator: 1, OpenAI: 1 },
        [SECOND_BUCKET]: { judge: 1 },
      },
      // The first bucket has 2 traces without a caller on top of the 4 grouped above.
      { [FIRST_BUCKET]: 6, [SECOND_BUCKET]: 1 },
    );

    const { result } = renderHook(() => useGatewayFeatureRequestsChartData(), { wrapper });
    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(result.current.series).toEqual(['judge', 'simulator', OTHER_CALLERS]);
    expect(result.current.chartData.map(({ timestampMs, values }) => ({ timestampMs, values }))).toEqual([
      {
        timestampMs: new Date(FIRST_BUCKET).getTime(),
        values: { judge: 2, simulator: 1, issue_detection: 0, prompt_optimization: 0, [OTHER_CALLERS]: 3 },
      },
      {
        timestampMs: new Date(SECOND_BUCKET).getTime(),
        values: { judge: 1, simulator: 0, issue_detection: 0, prompt_optimization: 0, [OTHER_CALLERS]: 0 },
      },
    ]);
    expect(result.current.hasData).toBe(true);
    expect(result.current.hasIncompleteBuckets).toBe(false);
  });

  it.each([
    { query: 'callers', bucketCount: 720, callersPerBucket: 2, completeBuckets: 500 },
    { query: 'callers with a partial final bucket', bucketCount: 340, callersPerBucket: 3, completeBuckets: 333 },
    { query: 'totals', bucketCount: 1100, callersPerBucket: 0, completeBuckets: 1000 },
  ])(
    'leaves incomplete buckets unknown when $query reach the result limit',
    async ({ bucketCount, callersPerBucket, completeBuckets }) => {
      const timeBuckets = Array.from(
        { length: bucketCount },
        (_, index) => new Date(FIRST_BUCKET).getTime() + index * 3600 * 1000,
      );
      const byCaller = Object.fromEntries(
        timeBuckets.map((timestampMs) => [
          new Date(timestampMs).toISOString(),
          Object.fromEntries(
            ['judge', 'simulator', 'prompt_optimization'].slice(0, callersPerBucket).map((caller) => [caller, 1]),
          ),
        ]),
      );
      const totals = Object.fromEntries(
        timeBuckets.map((timestampMs) => [new Date(timestampMs).toISOString(), Math.max(callersPerBucket, 1)]),
      );
      respondWith(byCaller, totals);

      const { result } = renderHook(() => useGatewayFeatureRequestsChartData(), {
        wrapper: createWrapper(timeBuckets),
      });
      await waitFor(() => expect(result.current.isLoading).toBe(false));

      expect(result.current.hasIncompleteBuckets).toBe(true);
      expect(
        result.current.chartData
          .slice(0, completeBuckets)
          .every(
            ({ values }) =>
              values.judge === (callersPerBucket ? 1 : 0) && values[OTHER_CALLERS] === (callersPerBucket ? 0 : 1),
          ),
      ).toBe(true);
      expect(result.current.chartData.slice(completeBuckets)).toHaveLength(bucketCount - completeBuckets);
      for (const { values } of result.current.chartData.slice(completeBuckets)) {
        expect(values).toEqual({
          judge: null,
          simulator: null,
          issue_detection: null,
          prompt_optimization: null,
          [OTHER_CALLERS]: null,
        });
      }
      expect(result.current.series).toEqual(
        callersPerBucket === 0
          ? [OTHER_CALLERS]
          : callersPerBucket === 2
            ? ['judge', 'simulator']
            : ['judge', 'simulator', 'prompt_optimization'],
      );
    },
  );

  it.each([
    { bucketCount: 500, callersPerBucket: 2 },
    { bucketCount: 1000, callersPerBucket: 0 },
  ])(
    'keeps all complete buckets for exactly 1000 groups ($callersPerBucket callers per bucket)',
    async ({ bucketCount, callersPerBucket }) => {
      const timeBuckets = Array.from(
        { length: bucketCount },
        (_, index) => new Date(FIRST_BUCKET).getTime() + index * 3600 * 1000,
      );
      const callers: Record<string, number> = callersPerBucket ? { judge: 1, simulator: 1 } : {};
      respondWith(
        Object.fromEntries(timeBuckets.map((timestampMs) => [new Date(timestampMs).toISOString(), callers])),
        Object.fromEntries(
          timeBuckets.map((timestampMs) => [new Date(timestampMs).toISOString(), Math.max(callersPerBucket, 1)]),
        ),
      );

      const { result } = renderHook(() => useGatewayFeatureRequestsChartData(), {
        wrapper: createWrapper(timeBuckets),
      });
      await waitFor(() => expect(result.current.isLoading).toBe(false));

      expect(result.current.hasIncompleteBuckets).toBe(false);
      expect(result.current.chartData).toHaveLength(bucketCount);
      expect(result.current.chartData[bucketCount - 1].values).toEqual({
        judge: callersPerBucket ? 1 : 0,
        simulator: callersPerBucket ? 1 : 0,
        issue_detection: 0,
        prompt_optimization: 0,
        [OTHER_CALLERS]: callersPerBucket ? 0 : 1,
      });
    },
  );

  it('clears populated charts when refreshed metrics omit data points', async () => {
    respondWith({ [FIRST_BUCKET]: { judge: 2 } }, { [FIRST_BUCKET]: 3 });
    const { result } = renderHook(
      () => ({
        queryClient: useQueryClient(),
        features: useGatewayFeatureRequestsChartData(),
        requests: useTraceRequestsChartData(),
        errors: useTraceErrorsChartData(),
      }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.requests.totalRequests).toBe(3));
    server.use(rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/metrics'), (_req, res, ctx) => res(ctx.json({}))));
    await act(async () => {
      await result.current.queryClient.invalidateQueries({ queryKey: [TRACE_METRICS_QUERY_KEY] });
    });
    expect(result.current.features.isSuccess).toBe(true);

    expect(result.current.features.hasData).toBe(false);
    expect(result.current.requests.hasData).toBe(false);
    expect(result.current.requests.totalRequests).toBe(0);
    expect(result.current.requests.chartData.map(({ count }) => count)).toEqual([0, 0]);
    expect(result.current.errors.hasData).toBe(false);
    expect(result.current.errors.totalErrors).toBe(0);
    expect(result.current.errors.chartData.map(({ errorCount, errorRate }) => ({ errorCount, errorRate }))).toEqual([
      { errorCount: 0, errorRate: 0 },
      { errorCount: 0, errorRate: 0 },
    ]);
  });

  it('shares its bucket totals with the Requests and Errors charts', async () => {
    respondWith({ [FIRST_BUCKET]: { judge: 2 } }, { [FIRST_BUCKET]: 3 });
    const { result } = renderHook(
      () => ({
        features: useGatewayFeatureRequestsChartData(),
        requests: useTraceRequestsChartData(),
        errors: useTraceErrorsChartData(),
      }),
      { wrapper },
    );
    await waitFor(() => expect(result.current.features.isLoading).toBe(false));
    await waitFor(() => expect(result.current.requests.isLoading).toBe(false));
    await waitFor(() => expect(result.current.errors.isLoading).toBe(false));

    expect(result.current.requests.totalRequests).toBe(3);
    expect(capturedRequests.filter(({ dimensions }) => dimensions.includes('trace_status'))).toHaveLength(1);
    expect(capturedRequests).toHaveLength(2);
  });

  it('queries requests per caller and per bucket within the chart filters', async () => {
    respondWith({}, {});

    const { result } = renderHook(() => useGatewayFeatureRequestsChartData(), { wrapper });
    await waitFor(() => expect(result.current.isLoading).toBe(false));

    expect(
      capturedRequests.map(({ metric_name, dimensions, time_interval_seconds, filters, max_results }) => ({
        metric_name,
        dimensions,
        time_interval_seconds,
        filters,
        max_results,
      })),
    ).toEqual(
      expect.arrayContaining([
        {
          metric_name: 'trace_count',
          dimensions: ['gateway_caller'],
          time_interval_seconds: 3600,
          max_results: 1001,
          filters: ['trace.status = "OK"'],
        },
        {
          metric_name: 'trace_count',
          dimensions: ['trace_status'],
          time_interval_seconds: 3600,
          max_results: 1001,
          filters: ['trace.status = "OK"'],
        },
      ]),
    );
    expect(result.current.series).toEqual([]);
    expect(result.current.hasData).toBe(false);
  });
});
