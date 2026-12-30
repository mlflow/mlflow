import { jest, describe, test, expect } from '@jest/globals';
import type { ComponentProps } from 'react';
import { render, screen, waitFor, within } from '../../../common/utils/TestUtils.react18';
import { ExperimentLoggedModelDetailsOverview } from './ExperimentLoggedModelDetailsOverview';
import { ExperimentKind } from '../../constants';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { MockedProvider } from '@mlflow/mlflow/src/common/utils/graphQLHooks';
import { testRoute, TestRouter } from '../../../common/utils/RoutingTestUtils';

jest.mock('../../hooks/logged-models/useRelatedRunsDataForLoggedModels', () => ({
  useRelatedRunsDataForLoggedModels: () => ({
    data: [],
    loading: false,
    error: null,
  }),
}));

describe('ExperimentLoggedModelDetailsOverview', () => {
  const renderTestComponent = (props: Partial<ComponentProps<typeof ExperimentLoggedModelDetailsOverview>> = {}) => {
    render(
      <ExperimentLoggedModelDetailsOverview
        onDataUpdated={jest.fn<() => void>()}
        loggedModel={{ data: {}, info: { name: 'TestModel', model_id: 'm-123456' } }}
        {...props}
      />,
      {
        wrapper: ({ children }) => (
          <TestRouter
            routes={[
              testRoute(
                <DesignSystemProvider>
                  <IntlProvider locale="en">
                    <MockedProvider>
                      <QueryClientProvider client={new QueryClient()}>{children}</QueryClientProvider>
                    </MockedProvider>
                  </IntlProvider>
                </DesignSystemProvider>,
                '*',
              ),
            ]}
          />
        ),
      },
    );
  };

  test('Logged model overview contains linked prompts when experiment is of GenAI type', async () => {
    renderTestComponent({ experimentKind: ExperimentKind.GENAI_DEVELOPMENT });

    await waitFor(() => {
      expect(screen.getByRole('heading', { name: 'Prompts' })).toBeInTheDocument();
    });
  });

  test('Logged model overview skips linked prompts box when experiment is not of GenAI type', async () => {
    renderTestComponent({ experimentKind: ExperimentKind.CUSTOM_MODEL_DEVELOPMENT });

    await waitFor(() => {
      expect(screen.getByText('m-123456')).toBeInTheDocument();
    });

    expect(screen.queryByRole('heading', { name: 'Prompts' })).not.toBeInTheDocument();
  });

  test('Metrics table shows the step of each entry in the metric history', async () => {
    renderTestComponent({
      loggedModel: {
        data: {
          metrics: [0.1, 0.2, 0.7].map((value, step) => ({
            key: 'accuracy',
            value,
            step,
            timestamp: 1000 + step,
            run_id: 'run-1',
          })),
        },
        info: { name: 'TestModel', model_id: 'm-123456' },
      },
    });

    const table = await screen.findByTestId('logged-model-details-metrics-table');
    const [header, ...rows] = within(table).getAllByRole('row');
    expect(within(header).getByText('Step')).toBeInTheDocument();
    expect(
      rows.map((row) =>
        within(row)
          .getAllByRole('cell')
          .slice(-2)
          .map((cell) => cell.textContent),
      ),
    ).toEqual([
      ['0', '0.1'],
      ['1', '0.2'],
      ['2', '0.7'],
    ]);
  });
});
