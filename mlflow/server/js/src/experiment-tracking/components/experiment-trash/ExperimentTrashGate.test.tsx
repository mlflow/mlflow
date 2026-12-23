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
  graphql.query('MlflowGetExperimentQuery', (request, response, ctx) =>
    response(
      ctx.data({
        mlflowGetExperiment: {
          apiError: null,
          experiment: lifecycleStage
            ? {
                __typename: 'MlflowExperiment',
                experimentId: request.variables['input'].experimentId,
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

const renderGate = (initialExperimentId = '42') => {
  const client = new QueryClient();
  const gate = (experimentId: string) => (
    <ExperimentTrashGate experimentId={experimentId}>
      <p>Experiment details</p>
    </ExperimentTrashGate>
  );
  const { rerender } = render(gate(initialExperimentId), {
    wrapper: ({ children }) => (
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={client}>
            <TestApolloProvider>{children}</TestApolloProvider>
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>
    ),
  });
  return (experimentId: string) => rerender(gate(experimentId));
};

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

  it('clears the restore error when switching to a cached deleted experiment', async () => {
    let attemptedExperimentId: string | undefined;
    server.use(
      mockExperiment('deleted'),
      rest.post('/ajax-api/2.0/mlflow/experiments/restore', async (request, response, ctx) => {
        attemptedExperimentId = (await request.json()).experiment_id;
        return response(ctx.status(403), ctx.json({ error_code: 'PERMISSION_DENIED', message: 'Permission denied' }));
      }),
    );
    const switchExperiment = renderGate('43');
    await screen.findByRole('button', { name: 'Restore' });

    switchExperiment('42');
    await userEvent.click(await screen.findByRole('button', { name: 'Restore' }));
    expect(await screen.findByText('Permission denied')).toBeInTheDocument();
    expect(attemptedExperimentId).toBe('42');

    switchExperiment('43');
    expect(screen.getByRole('button', { name: 'Restore' })).toBeEnabled();
    expect(screen.queryByText('Permission denied')).not.toBeInTheDocument();
  });
});
