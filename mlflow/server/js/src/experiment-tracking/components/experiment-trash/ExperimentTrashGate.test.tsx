import { DesignSystemProvider } from '@databricks/design-system';
import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { graphql, rest } from 'msw';
import { IntlProvider } from 'react-intl';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { setupServer } from '../../../common/utils/setup-msw';
import { TestApolloProvider } from '../../../common/utils/TestApolloProvider';
import { ExperimentTrashGate } from './ExperimentTrashGate';

const server = setupServer();

const mockExperiment = (lifecycleStage: 'active' | 'deleted' | null) =>
  graphql.query('MlflowGetExperimentQuery', (_request, response, ctx) =>
    response(
      ctx.data({
        mlflowGetExperiment: {
          apiError: null,
          experiment: lifecycleStage
            ? {
                __typename: 'MlflowExperiment',
                experimentId: '42',
                lifecycleStage,
                name: 'Demand forecast archive',
                artifactLocation: null,
                creationTime: null,
                effectiveTraceArchivalRetention: null,
                lastUpdateTime: null,
                tags: [],
              }
            : null,
        },
      }),
    ),
  );

const renderGate = () =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={new QueryClient()}>
          <TestApolloProvider>
            <ExperimentTrashGate experimentId="42">
              <p>Experiment details</p>
            </ExperimentTrashGate>
          </TestApolloProvider>
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

describe('ExperimentTrashGate', () => {
  it.each(['active', null] as const)('preserves the existing page for lifecycle stage %s', async (stage) => {
    server.use(mockExperiment(stage));
    renderGate();

    expect(await screen.findByText('Experiment details')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Restore' })).not.toBeInTheDocument();
  });

  it('opens the detail after restoring a deleted experiment', async () => {
    let restoredId: string | undefined;
    server.use(
      mockExperiment('deleted'),
      rest.post('/ajax-api/2.0/mlflow/experiments/restore', async (request, response, ctx) => {
        restoredId = (await request.json()).experiment_id;
        server.use(mockExperiment('active'));
        return response(ctx.json({}));
      }),
    );
    renderGate();

    expect(await screen.findByText('Experiment in the trash')).toBeInTheDocument();
    expect(screen.queryByText('Experiment details')).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole('button', { name: 'Restore' }));

    expect(await screen.findByText('Experiment details')).toBeInTheDocument();
    expect(restoredId).toBe('42');
  });

  it('opens the detail when another user has already restored the experiment', async () => {
    server.use(
      mockExperiment('deleted'),
      rest.post('/ajax-api/2.0/mlflow/experiments/restore', (_request, response, ctx) => {
        server.use(mockExperiment('active'));
        return response(ctx.status(404), ctx.json({ error_code: 'RESOURCE_DOES_NOT_EXIST' }));
      }),
    );
    renderGate();

    await userEvent.click(await screen.findByRole('button', { name: 'Restore' }));

    expect(await screen.findByText('Experiment details')).toBeInTheDocument();
  });

  it('keeps the deleted state and allows another attempt when restore fails', async () => {
    server.use(
      mockExperiment('deleted'),
      rest.post('/ajax-api/2.0/mlflow/experiments/restore', (_request, response, ctx) =>
        response(ctx.status(403), ctx.json({ error_code: 'PERMISSION_DENIED', message: 'Permission denied' })),
      ),
    );
    renderGate();

    await userEvent.click(await screen.findByRole('button', { name: 'Restore' }));

    expect(await screen.findByText('Permission denied')).toBeInTheDocument();
    expect(screen.getByText('Experiment in the trash')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Restore' })).toBeEnabled();
  });
});
