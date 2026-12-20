import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { IntlProvider } from '@databricks/i18n';
import { DesignSystemProvider } from '@databricks/design-system';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { rest } from 'msw';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { setupServer } from '../../../common/utils/setup-msw';
import { WeeklyScorerEstimate } from './WeeklyScorerEstimate';

jest.mock('@databricks/web-shared/genai-traces-table', () => ({
  searchMlflowTracesQueryFn: jest.fn(),
  shouldUseTracesV4API: () => false,
}));

const server = setupServer();

test('applies the sample rate, then reports a lower bound when filtered trace search reaches its cap', async () => {
  server.use(
    rest.post('ajax-api/3.0/mlflow/traces/metrics', async (req, res, ctx) => {
      const body = await req.json();
      expect(body.metric_name).toBe('trace_count');
      expect(body.end_time_ms - body.start_time_ms).toBe(7 * 24 * 60 * 60 * 1000);
      return res(ctx.json({ data_points: [{ values: { COUNT: 40 } }] }));
    }),
  );
  jest
    .mocked(searchMlflowTracesQueryFn)
    .mockImplementation(async ({ limit }) =>
      Array.from({ length: limit ?? 0 }, () => ({}) as Awaited<ReturnType<typeof searchMlflowTracesQueryFn>>[number]),
    );

  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const renderEstimate = (filter?: string) => (
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={queryClient}>
          <WeeklyScorerEstimate experimentId="exp-1" sampleRate={25} filter={filter} />
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>
  );

  const { rerender } = render(renderEstimate());
  expect(await screen.findByText('Estimated weekly judge runs: 10')).toBeInTheDocument();

  rerender(renderEstimate("status = 'OK'"));
  expect(await screen.findByText('Estimated weekly judge runs: at least 125')).toBeInTheDocument();
  expect(searchMlflowTracesQueryFn).toHaveBeenCalledWith(
    expect.objectContaining({
      filter: expect.stringMatching(/timestamp_ms >= \d+ AND timestamp_ms < \d+ AND status = 'OK'/),
      limit: 500,
    }),
  );
});
