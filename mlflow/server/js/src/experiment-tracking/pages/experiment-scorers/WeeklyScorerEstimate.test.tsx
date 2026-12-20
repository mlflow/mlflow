import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { IntlProvider } from '@databricks/i18n';
import { DesignSystemProvider } from '@databricks/design-system';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { WeeklyScorerEstimate } from './WeeklyScorerEstimate';

jest.mock('@databricks/web-shared/genai-traces-table', () => ({
  searchMlflowTracesQueryFn: jest.fn(),
}));

test('excludes evaluation runs with and without a filter and reports a lower bound at the search cap', async () => {
  jest.mocked(searchMlflowTracesQueryFn).mockImplementation(async ({ filter, limit }) => {
    const bounds = filter?.match(/timestamp_ms >= (\d+) AND timestamp_ms < (\d+)/);
    expect(Number(bounds?.[2]) - Number(bounds?.[1])).toBe(7 * 24 * 60 * 60 * 1000);
    expect(filter).toContain('metadata.`mlflow.sourceRun` IS NULL');
    const count = filter?.includes("status = 'OK'") ? (limit ?? 0) : 40;
    return Array.from({ length: count }, () => ({}) as Awaited<ReturnType<typeof searchMlflowTracesQueryFn>>[number]);
  });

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
      filter: expect.stringContaining("metadata.`mlflow.sourceRun` IS NULL AND status = 'OK'"),
      limit: 500,
    }),
  );
});
