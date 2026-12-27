import { describe, it, expect } from '@jest/globals';
import { renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { rest } from 'msw';
import {
  AggregationType,
  AssessmentDimensionKey,
  AssessmentMetricKey,
} from '@databricks/web-shared/model-trace-explorer';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { setupServer } from '../../../../common/utils/setup-msw';
import { OverviewChartProvider } from '../OverviewChartContext';
import { useAssessmentChartsSectionData } from './useAssessmentChartsSectionData';

describe('useAssessmentChartsSectionData', () => {
  const server = setupServer();
  const assessmentName = 'synthetic-rating';

  it.each([
    {
      description: 'fractional and text feedback',
      values: ['0.5', '"not rated"'],
      expectedBars: [
        { name: '"not rated"', count: 1 },
        { name: '0.5', count: 1 },
      ],
    },
    {
      description: 'dense integer and text feedback',
      values: ['1', '2', '3', '4', '5', '6', '"not rated"'],
      expectedBars: ['"not rated"', '1', '2', '3', '4', '5', '6'].map((name) => ({ name, count: 1 })),
    },
    {
      description: 'fractional and boolean feedback',
      values: ['0.5', 'true'],
      expectedBars: [
        { name: '0.5', count: 1 },
        { name: 'true', count: 1 },
      ],
    },
    {
      description: 'text feedback only',
      values: ['"not rated"'],
      expectedBars: [{ name: '"not rated"', count: 1 }],
    },
    {
      description: 'fractional feedback only',
      values: ['0.5'],
      expectedBars: [{ name: '0.50', count: 1 }],
    },
    {
      description: 'sparse integer and text feedback',
      values: ['1', '"not rated"'],
      expectedBars: [
        { name: '"not rated"', count: 1 },
        { name: '1', count: 1 },
      ],
    },
    {
      description: 'dense integer feedback only',
      values: ['1', '2', '3', '4', '5', '6'],
      expectedBars: [
        { name: '1.00-2.00', count: 1 },
        { name: '2.00-3.00', count: 1 },
        { name: '3.00-4.00', count: 1 },
        { name: '4.00-5.00', count: 1 },
        { name: '5.00-6.00', count: 2 },
      ],
    },
  ])('preserves all counts for $description', async ({ values, expectedBars }) => {
    const dataPoints = values.map((value) => ({
      metric_name: AssessmentMetricKey.ASSESSMENT_COUNT,
      dimensions: {
        [AssessmentDimensionKey.ASSESSMENT_NAME]: assessmentName,
        [AssessmentDimensionKey.ASSESSMENT_VALUE]: value,
      },
      values: { [AggregationType.COUNT]: 1 },
    }));
    server.use(
      rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/metrics'), async (req, res, ctx) => {
        const body = await req.json();
        const isDistribution =
          body.metric_name === AssessmentMetricKey.ASSESSMENT_COUNT ||
          body.metric_names?.includes(AssessmentMetricKey.ASSESSMENT_COUNT);
        return res(ctx.json({ data_points: isDistribution ? dataPoints : [] }));
      }),
    );

    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const wrapper = ({ children }: { children: ReactNode }) => (
      <QueryClientProvider client={queryClient}>
        <OverviewChartProvider experimentIds={['synthetic-experiment']} timeIntervalSeconds={3600} timeBuckets={[]}>
          {children}
        </OverviewChartProvider>
      </QueryClientProvider>
    );
    const { result } = renderHook(() => useAssessmentChartsSectionData(), { wrapper });

    await waitFor(() => expect(result.current.isLoading).toBe(false));

    const bars = result.current.distributionChartDataByName.get(assessmentName);
    expect(bars).toEqual(expectedBars);
    expect(result.current.countsByName.get(assessmentName)).toBe(values.length);
    expect(bars?.reduce((total, bar) => total + bar.count, 0)).toBe(result.current.countsByName.get(assessmentName));
  });
});
