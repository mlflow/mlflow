import React from 'react';
import { afterEach, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { act, renderWithDesignSystem, screen, waitFor } from '../../common/utils/TestUtils.react18';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { MemoryRouter, Route, Routes } from '../../common/utils/RoutingUtils';
import { GatewayApi } from '../api';
import type { Endpoint } from '../types';
import EndpointPage from './EndpointPage';

// Keep unrelated configuration panels and the trace table from making additional requests.
jest.mock('../components/edit-endpoint/TrafficSplitConfigurator', () => ({ TrafficSplitConfigurator: () => null }));
jest.mock('../components/edit-endpoint/FallbackModelsConfigurator', () => ({ FallbackModelsConfigurator: () => null }));
jest.mock('../components/edit-endpoint/StarterCodeCard', () => ({ StarterCodeCard: () => null }));
jest.mock('../components/edit-endpoint/GatewayUsageSection', () => ({ GatewayUsageSection: () => null }));
jest.mock('../components/guardrails/GuardrailsTabContent', () => ({ GuardrailsTabContent: () => null }));
jest.mock('../../common/components/long-form/LongFormSummary', () => ({
  LongFormSummary: ({ children }: { children: React.ReactNode }) => children,
}));
jest.mock('../../experiment-tracking/components/experiment-page/components/traces-v3/TracesV3Logs', () => ({
  TracesV3Logs: () => null,
}));
// The trace search is the network boundary; keep its query and page consumers real.
jest.mock('@databricks/web-shared/genai-traces-table', () => ({
  ...jest.requireActual<typeof import('@databricks/web-shared/genai-traces-table')>(
    '@databricks/web-shared/genai-traces-table',
  ),
  searchMlflowTracesQueryFn: jest.fn(),
}));

const endpoint: Endpoint = {
  endpoint_id: 'ep-1',
  name: 'my-endpoint',
  experiment_id: 'exp-1',
  created_at: 1735689600000,
  last_updated_at: 1735689600000,
  model_mappings: [],
};

const renderPage = (tab = 'overview') => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false, cacheTime: 0 } } });
  return renderWithDesignSystem(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={[`/gateway/ep-1?tab=${tab}`]}>
        <Routes>
          <Route path="/gateway/:endpointId" element={<EndpointPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  );
};

const traces = [{ trace_id: 'tr-1' }] as Awaited<ReturnType<typeof searchMlflowTracesQueryFn>>;

describe('EndpointPage rename availability', () => {
  beforeEach(() => {
    jest.spyOn(GatewayApi, 'getEndpoint').mockResolvedValue({ endpoint });
    jest.spyOn(GatewayApi, 'listEndpoints').mockResolvedValue({ endpoints: [endpoint] });
    jest.mocked(searchMlflowTracesQueryFn).mockReset();
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  test.each([false, true])(
    'waits for the initial trace check before allowing rename (has traces: %s)',
    async (hasTraces) => {
      let resolveSearch!: (result: typeof traces) => void;
      jest.mocked(searchMlflowTracesQueryFn).mockReturnValue(
        new Promise((resolve) => {
          resolveSearch = resolve;
        }),
      );
      renderPage();

      const editButton = await screen.findByRole('button', { name: 'Edit endpoint name' });
      expect(editButton).toBeDisabled();
      await userEvent.hover(editButton.parentElement as HTMLElement);
      expect(await screen.findByRole('tooltip')).toHaveTextContent('Checking whether this endpoint can be renamed.');
      await userEvent.click(editButton);
      expect(screen.queryByRole('dialog')).not.toBeInTheDocument();

      await act(async () => resolveSearch(hasTraces ? traces : []));
      if (hasTraces) {
        await userEvent.unhover(editButton.parentElement as HTMLElement);
        await userEvent.hover(editButton.parentElement as HTMLElement);
        await waitFor(() => expect(screen.getByRole('tooltip')).toHaveTextContent('This endpoint has logged traces'));
        expect(editButton).toBeDisabled();
      } else {
        await waitFor(() => expect(editButton).toBeEnabled());
      }
    },
  );

  test('allows rename without waiting for a disabled trace check when no experiment exists', async () => {
    jest.spyOn(GatewayApi, 'getEndpoint').mockResolvedValue({ endpoint: { ...endpoint, experiment_id: undefined } });
    renderPage();

    expect(await screen.findByRole('button', { name: 'Edit endpoint name' })).toBeEnabled();
    expect(searchMlflowTracesQueryFn).not.toHaveBeenCalled();
  });

  test('Logs refresh supersedes a pending trace check and ignores its stale response', async () => {
    let resolveStaleSearch!: (result: typeof traces) => void;
    const staleSearch = new Promise<typeof traces>((resolve) => {
      resolveStaleSearch = resolve;
    });
    jest.mocked(searchMlflowTracesQueryFn).mockReturnValueOnce(staleSearch).mockResolvedValue(traces);
    const { container } = renderPage('traces');
    const editButton = await screen.findByRole('button', { name: 'Edit endpoint name' });
    await waitFor(() => expect(searchMlflowTracesQueryFn).toHaveBeenCalled());
    const staleSignal = jest.mocked(searchMlflowTracesQueryFn).mock.calls[0][0].signal;
    const refreshButton = container.querySelector<HTMLElement>(
      '[data-component-id="mlflow.experiment-evaluation-monitoring.refresh-button"]',
    );

    await userEvent.click(refreshButton as HTMLElement);
    await userEvent.hover(editButton.parentElement as HTMLElement);
    await waitFor(() => expect(screen.getByRole('tooltip')).toHaveTextContent('This endpoint has logged traces'));
    expect(staleSignal?.aborted).toBe(true);

    await act(async () => {
      resolveStaleSearch([]);
      await staleSearch;
    });
    expect(editButton).toBeDisabled();
    expect(screen.getByRole('tooltip')).toHaveTextContent('This endpoint has logged traces');
  });

  test('disables rename after refreshing Logs discovers the first trace', async () => {
    jest.mocked(searchMlflowTracesQueryFn).mockResolvedValueOnce([]).mockResolvedValue(traces);
    const { container } = renderPage('traces');
    const editButton = await screen.findByRole('button', { name: 'Edit endpoint name' });
    await waitFor(() => expect(editButton).toBeEnabled());

    const refreshButton = container.querySelector<HTMLElement>(
      '[data-component-id="mlflow.experiment-evaluation-monitoring.refresh-button"]',
    );
    expect(refreshButton).toBeInTheDocument();
    await userEvent.click(refreshButton as HTMLElement);

    await waitFor(() => expect(editButton).toBeDisabled());
    await userEvent.hover(editButton.parentElement as HTMLElement);
    expect(await screen.findByRole('tooltip')).toHaveTextContent('This endpoint has logged traces');
  });
});
