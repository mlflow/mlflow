import { expect, jest, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { rest } from 'msw';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { setupServer } from '../../../common/utils/setup-msw';
import { TestRouter, testRoute } from '../../../common/utils/RoutingTestUtils';
import ExperimentScorersContentContainer from './ExperimentScorersContentContainer';

jest.mock('./hooks/useGetScheduledScorers', () => ({
  useGetScheduledScorers: () => ({ data: { scheduledScorers: [{ name: 'quality' }, { name: 'tone' }] } }),
}));
jest.mock('./ScorerCardContainer', () => {
  const { ScorerFeedbackCount } = jest.requireActual<typeof import('./ScorerFeedbackCount')>('./ScorerFeedbackCount');
  return {
    __esModule: true,
    default: ({ feedbackCount }: { feedbackCount?: number }) =>
      feedbackCount === undefined ? null : <ScorerFeedbackCount count={feedbackCount} />,
  };
});
jest.mock('./ScorerModalRenderer', () => ({ __esModule: true, default: () => null }));

const server = setupServer();

test('displays 24-hour feedback counts by judge name from one experiment query', async () => {
  let requestCount = 0;
  server.use(
    rest.post('ajax-api/3.0/mlflow/traces/metrics', async (req, res, ctx) => {
      requestCount += 1;
      const body = await req.json();
      expect(body).toMatchObject({
        experiment_ids: ['exp-1'],
        metric_name: 'assessment_count',
        dimensions: ['assessment_name'],
        filters: ['assessment.type = "feedback"'],
      });
      expect(body.end_time_ms - body.start_time_ms).toBe(24 * 60 * 60 * 1000);
      return res(ctx.json({ data_points: [{ dimensions: { assessment_name: 'quality' }, values: { COUNT: 3 } }] }));
    }),
  );

  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={queryClient}>
          <TestRouter
            initialEntries={['/experiments/exp-1/judges']}
            routes={[
              testRoute(
                <ExperimentScorersContentContainer experimentId="exp-1" />,
                '/experiments/:experimentId/judges',
              ),
            ]}
          />
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

  expect(await screen.findByText('3 feedback entries on traces from the last 24 hours')).toBeInTheDocument();
  expect(screen.getByText('0 feedback entries on traces from the last 24 hours')).toBeInTheDocument();
  expect(requestCount).toBe(1);
});
