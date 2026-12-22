import { jest, describe, beforeEach, afterEach, it, expect } from '@jest/globals';
import { fireEvent, render, screen } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';

import { ModelTraceExplorerOSSNotebookRenderer } from './ModelTraceExplorerOSSNotebookRenderer';
import { getTraceArtifact } from './mlflow-fetch-utils';
import { MOCK_TRACE } from '../ModelTraceExplorer.test-utils';

// This test renders the full ModelTraceExplorer, which is a heavy component. The configured
// React Testing Library asyncUtilTimeout (10s) exceeds Jest's default 5s per-test timeout, so on
// slow CI workers the findBy* polls get killed by Jest before they can resolve. Raise the timeout
// to match the sibling ModelTraceExplorer.test.tsx convention.
// eslint-disable-next-line no-restricted-syntax -- TODO(FEINF-4392)
jest.setTimeout(30000);

jest.mock('./mlflow-fetch-utils', () => ({
  getTraceArtifact: jest.fn(),
}));

jest.mock('../hooks/useGetModelTraceInfo', () => ({
  useGetModelTraceInfo: jest.fn().mockReturnValue({
    refetch: jest.fn(),
  }),
}));

describe('ModelTraceExplorerOSSNotebookRenderer', () => {
  beforeEach(() => {
    // eslint-disable-next-line @databricks/no-mock-location -- TODO(FEINF-4390)
    Object.defineProperty(window, 'location', {
      configurable: true,
      writable: true,
      value: new URL('http://localhost:5000/?trace_id=1&trace_id=2&experiment_id=1&experiment_id=1'),
    });

    jest.mocked(getTraceArtifact).mockResolvedValue(MOCK_TRACE);
  });

  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('renders without crashing', async () => {
    const queryClient = new QueryClient();

    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={queryClient}>
            <ModelTraceExplorerOSSNotebookRenderer />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );

    expect(await screen.findByText('MLflow Trace UI')).toBeInTheDocument();
    expect(await screen.findByText('document-qa-chain')).toBeInTheDocument();
  });
  it('builds the "View in MLflow UI" link with both selectedEvaluationId and traceId', async () => {
    const queryClient = new QueryClient();

    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={queryClient}>
            <ModelTraceExplorerOSSNotebookRenderer />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );

    const link = await screen.findByRole('link', { name: /View in MLflow UI/ });
    const href = link.getAttribute('href') ?? '';

    // The traces page selects a trace via the `traceId` query param; without it the link
    // falls back to the full trace list. `selectedEvaluationId` is kept for the legacy table.
    expect(href).toContain('selectedEvaluationId=1');
    expect(href).toContain('traceId=1');
  });

  it('clears the previous trace when fetching the next page fails', async () => {
    jest.mocked(getTraceArtifact).mockResolvedValueOnce(MOCK_TRACE).mockResolvedValueOnce('Synthetic artifact missing');
    const queryClient = new QueryClient();

    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={queryClient}>
            <ModelTraceExplorerOSSNotebookRenderer />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );

    expect(await screen.findByText('document-qa-chain')).toBeInTheDocument();
    fireEvent.click(screen.getByTitle('2'));

    expect(await screen.findByText('Synthetic artifact missing')).toBeInTheDocument();
    expect(getTraceArtifact).toHaveBeenLastCalledWith('2');
    expect(screen.getByText(/An error occurred while attempting to fetch trace data \(ID: 2\)/)).toBeInTheDocument();
    expect(screen.queryByText('document-qa-chain')).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'View in MLflow UI' })).not.toBeInTheDocument();
  });
});
