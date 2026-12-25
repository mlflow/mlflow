import { describe, expect, it, jest } from '@jest/globals';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { renderWithIntl } from '../../common/utils/TestUtils.react18';
import { TestRouter, testRoute } from '../../common/utils/RoutingTestUtils';
import { GatewayChartsPanel } from './GatewayChartsPanel';
import { QueryClient, QueryClientProvider } from '../../common/utils/reactQueryHooks';

const mockBucketCounts: number[] = [];

// The chart leaves fetch unrelated metrics; keep the panel, controls and chart context under test.
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceRequestsChart', () => ({
  LazyTraceRequestsChart: () => {
    const { useOverviewChartContext } = jest.requireActual<
      typeof import('../../experiment-tracking/pages/experiment-overview/OverviewChartContext')
    >('../../experiment-tracking/pages/experiment-overview/OverviewChartContext');
    const { timeIntervalSeconds, timeBuckets } = useOverviewChartContext();
    mockBucketCounts.push(timeBuckets.length);
    return <div data-testid="chart-interval">{timeIntervalSeconds}</div>;
  },
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceLatencyChart', () => ({
  LazyTraceLatencyChart: () => null,
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceErrorsChart', () => ({
  LazyTraceErrorsChart: () => null,
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceTokenUsageChart', () => ({
  LazyTraceTokenUsageChart: () => null,
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceTokenStatsChart', () => ({
  LazyTraceTokenStatsChart: () => null,
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceCostBreakdownChart', () => ({
  LazyTraceCostBreakdownChart: () => null,
}));
jest.mock('../../experiment-tracking/pages/experiment-overview/components/LazyTraceCostOverTimeChart', () => ({
  LazyTraceCostOverTimeChart: () => null,
}));
jest.mock('./LazyGatewayFeatureRequestsChart', () => ({ LazyGatewayFeatureRequestsChart: () => null }));
jest.mock('./GatewayFeatureUsageSummary', () => ({ GatewayFeatureUsageSummary: () => null }));

describe('GatewayChartsPanel', () => {
  it('falls back to the automatic unit before generating buckets when the selected unit becomes invalid', async () => {
    mockBucketCounts.length = 0;
    renderWithIntl(
      <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
        <DesignSystemProvider>
          <TestRouter
            routes={[testRoute(<GatewayChartsPanel experimentIds={['exp-1']} />, '/')]}
            initialEntries={['/?startTimeLabel=CUSTOM&startTime=2026-11-13T10:00:00Z&endTime=2026-11-13T12:00:00Z']}
          />
        </DesignSystemProvider>
      </QueryClientProvider>,
    );

    await userEvent.click(screen.getByTestId('time-unit-select-dropdown'));
    await userEvent.click(screen.getByText('Minute'));
    await userEvent.keyboard('{Escape}');
    expect(screen.getByTestId('chart-interval')).toHaveTextContent(/^60$/);

    await userEvent.click(screen.getByTestId('time-range-select-dropdown'));
    await userEvent.click(screen.getByText('Last 7 days'));
    await userEvent.keyboard('{Escape}');

    expect(screen.getByTestId('time-unit-select-dropdown')).toHaveTextContent('Day');
    expect(screen.getByTestId('chart-interval')).toHaveTextContent(/^86400$/);
    expect(mockBucketCounts.every((count) => count <= 1000)).toBe(true);
  });
});
