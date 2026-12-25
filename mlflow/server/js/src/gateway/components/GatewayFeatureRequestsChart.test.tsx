import { describe, it, expect } from '@jest/globals';
import { screen, waitFor } from '@testing-library/react';
import userEventGlobal, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { rest } from 'msw';
import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { renderWithIntl } from '../../common/utils/TestUtils.react18';
import { setupServer } from '../../common/utils/setup-msw';
import { OverviewChartProvider } from '../../experiment-tracking/pages/experiment-overview/OverviewChartContext';
import { GatewayFeatureRequestsChart } from './GatewayFeatureRequestsChart';
import { LazyGatewayFeatureRequestsChart } from './LazyGatewayFeatureRequestsChart';

const userEvent = userEventGlobal.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });

const BUCKET = '2026-11-13T10:00:00Z';

describe('GatewayFeatureRequestsChart', () => {
  const server = setupServer();

  const respondWith = (
    byCaller: Record<string, number>,
    total: number,
    options: { pendingResponse?: { dimension: string; response: Promise<void> }; errorDimension?: string } = {},
  ) => {
    server.use(
      rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/metrics'), async (req, res, ctx) => {
        const body = await req.json();
        if (options.pendingResponse && body.dimensions.includes(options.pendingResponse.dimension)) {
          await options.pendingResponse.response;
        }
        if (options.errorDimension && body.dimensions.includes(options.errorDimension)) {
          return res(ctx.status(500), ctx.json({ error_code: 'INTERNAL_ERROR', message: 'Unable to load metrics' }));
        }
        const dataPoints = body.dimensions.includes('gateway_caller')
          ? Object.entries(byCaller).map(([caller, count]) => ({
              metric_name: 'trace_count',
              dimensions: { time_bucket: BUCKET, gateway_caller: caller },
              values: { COUNT: count },
            }))
          : [{ metric_name: 'trace_count', dimensions: { time_bucket: BUCKET }, values: { COUNT: total } }];
        return res(ctx.json({ data_points: dataPoints.slice(0, body.max_results ?? 1000) }));
      }),
    );
  };

  const renderComponent = (chart = <GatewayFeatureRequestsChart />) => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    const element = (filters?: string[]) => (
      <QueryClientProvider client={client}>
        <DesignSystemProvider>
          <OverviewChartProvider
            experimentIds={['exp-1']}
            startTimeMs={new Date(BUCKET).getTime()}
            endTimeMs={new Date(BUCKET).getTime() + 3600 * 1000}
            timeIntervalSeconds={3600}
            timeBuckets={[new Date(BUCKET).getTime()]}
            filters={filters}
          >
            {chart}
          </OverviewChartProvider>
        </DesignSystemProvider>
      </QueryClientProvider>
    );
    const rendered = renderWithIntl(element());
    return { ...rendered, applyFilters: (filters: string[]) => rendered.rerender(element(filters)) };
  };

  it('stacks a bar for each MLflow feature that made requests, and one for other requests', async () => {
    respondWith({ judge: 3, issue_detection: 2, OpenAI: 1 }, 7);

    renderComponent();

    expect(await screen.findByText('Requests by Feature')).toBeInTheDocument();
    expect(screen.getByTestId('bar-Judges')).toBeInTheDocument();
    expect(screen.getByTestId('bar-Issue detection')).toBeInTheDocument();
    expect(screen.getByTestId('bar-Other')).toBeInTheDocument();
    expect(screen.queryByTestId('bar-Conversation simulator')).not.toBeInTheDocument();
    expect(screen.getByText('All features')).toBeInTheDocument();
  });

  it('hides the features deselected in the selector', async () => {
    respondWith({ judge: 3, issue_detection: 2 }, 5);

    renderComponent();

    await userEvent.click(await screen.findByTestId('gateway-feature-selector'));
    await userEvent.click(screen.getByRole('checkbox', { name: 'Judges' }));

    await waitFor(() => expect(screen.queryByTestId('bar-Judges')).not.toBeInTheDocument());
    expect(screen.getByTestId('bar-Issue detection')).toBeInTheDocument();
    expect(screen.getByText('1 selected')).toBeInTheDocument();
  });

  it('shows the empty state when the gateway has no requests', async () => {
    respondWith({}, 0);

    renderComponent();

    expect(await screen.findByText('No data available for the selected time range')).toBeInTheDocument();
    expect(screen.queryByTestId('gateway-feature-selector')).not.toBeInTheDocument();
  });

  it('shows selection guidance when all features are hidden', async () => {
    respondWith({ judge: 3, simulator: 2 }, 5);
    renderComponent();

    await userEvent.click(await screen.findByTestId('gateway-feature-selector'));
    await userEvent.click(screen.getByRole('checkbox', { name: 'Select All' }));
    await userEvent.keyboard('{Escape}');

    expect(screen.queryByTestId('bar-chart')).not.toBeInTheDocument();
    expect(screen.getAllByText('No features selected')).toHaveLength(2);
    expect(screen.queryByText('No data available for the selected time range')).not.toBeInTheDocument();
  });

  it('resets the selection when filters change the available features', async () => {
    respondWith({ judge: 3, simulator: 2, OpenAI: 1 }, 6);
    const { applyFilters } = renderComponent();

    await userEvent.click(await screen.findByTestId('gateway-feature-selector'));
    await userEvent.click(screen.getByRole('checkbox', { name: 'Other' }));
    await userEvent.keyboard('{Escape}');

    respondWith({ judge: 3 }, 3);
    applyFilters(['trace.status = "OK"']);
    await waitFor(() => {
      expect(screen.getByTestId('bar-Judges')).toBeInTheDocument();
      expect(screen.queryByTestId('bar-Conversation simulator')).not.toBeInTheDocument();
    });
    expect(screen.getByText('All features')).toBeInTheDocument();
    await userEvent.click(screen.getByTestId('gateway-feature-selector'));
    await userEvent.click(screen.getByRole('checkbox', { name: 'Judges' }));
    await userEvent.keyboard('{Escape}');

    expect(screen.queryByTestId('bar-Judges')).not.toBeInTheDocument();
    expect(screen.getAllByText('No features selected')).toHaveLength(2);
  });

  it.each(['gateway_caller', 'trace_status'])(
    'preserves hidden features while %s results are loading',
    async (dimension) => {
      respondWith({ judge: 3, OpenAI: 2 }, 5);
      const { applyFilters } = renderComponent();
      await userEvent.click(await screen.findByTestId('gateway-feature-selector'));
      await userEvent.click(screen.getByRole('checkbox', { name: 'Other' }));
      await userEvent.keyboard('{Escape}');

      let finishResponse: () => void = () => {};
      const response = new Promise<void>((resolve) => {
        finishResponse = resolve;
      });
      respondWith({ judge: 3, OpenAI: 2 }, 5, { pendingResponse: { dimension, response } });
      applyFilters(['trace.status = "OK"']);
      await waitFor(() => expect(screen.queryByTestId('gateway-feature-selector')).not.toBeInTheDocument());
      finishResponse();

      expect(await screen.findByTestId('gateway-feature-selector')).toBeInTheDocument();
      expect(screen.getByTestId('bar-Judges')).toBeInTheDocument();
      expect(screen.queryByTestId('bar-Other')).not.toBeInTheDocument();
      expect(screen.getByText('1 selected')).toBeInTheDocument();
    },
  );

  it.each(['gateway_caller', 'trace_status'])(
    'preserves hidden features after %s results fail and recover',
    async (errorDimension) => {
      respondWith({ judge: 3, OpenAI: 2 }, 5);
      const { applyFilters } = renderComponent();
      await userEvent.click(await screen.findByTestId('gateway-feature-selector'));
      await userEvent.click(screen.getByRole('checkbox', { name: 'Other' }));
      await userEvent.keyboard('{Escape}');

      respondWith({ judge: 3, OpenAI: 2 }, 5, { errorDimension });
      applyFilters(['trace.status = "OK"']);
      await screen.findByText('Failed to load chart data');
      respondWith({ judge: 3, OpenAI: 2 }, 5);
      applyFilters(['trace.status = "ERROR"']);

      expect(await screen.findByTestId('gateway-feature-selector')).toBeInTheDocument();
      expect(screen.getByTestId('bar-Judges')).toBeInTheDocument();
      expect(screen.queryByTestId('bar-Other')).not.toBeInTheDocument();
      expect(screen.getByText('1 selected')).toBeInTheDocument();
    },
  );

  it('explains when the result limit prevents attributing any complete bucket', async () => {
    respondWith(Object.fromEntries(Array.from({ length: 1001 }, (_, index) => [`caller-${index}`, 1])), 1001);
    renderComponent();

    expect(
      await screen.findByText(
        'Some time buckets may be incomplete. Choose a shorter time range or a coarser time unit to show all requests.',
      ),
    ).toBeInTheDocument();
    expect(screen.queryByTestId('bar-Other')).not.toBeInTheDocument();
    expect(screen.queryByText('No data available for the selected time range')).not.toBeInTheDocument();
  });

  it('renders the chart after loading its lazy entry point', async () => {
    respondWith({ judge: 3 }, 3);
    renderComponent(<LazyGatewayFeatureRequestsChart />);

    expect(await screen.findByText('Requests by Feature')).toBeInTheDocument();
    expect(screen.getByTestId('bar-Judges')).toBeInTheDocument();
  });
});
