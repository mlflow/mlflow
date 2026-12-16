import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { render, screen, waitFor } from '@testing-library/react';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { searchIssueIdsByStatus } from '@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery';

import { MemoryRouter } from 'react-router-dom';

import { IssuesCell } from './IssuesCell';
import { ModelTraceExplorerContextProvider } from '../../model-trace-explorer/ModelTraceExplorerContext';
import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';

jest.mock('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery', () => ({
  ...jest.requireActual<
    typeof import('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery')
  >('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery'),
  searchIssueIdsByStatus: jest.fn(),
}));

const mockSearchIssueIdsByStatus = jest.mocked(searchIssueIdsByStatus);

/** Answers the experiment's dismissed-issue lookup. */
const givenDismissedIssueIds = (issueIds: string[]) => mockSearchIssueIdsByStatus.mockResolvedValue(issueIds);

type CellIssue = { id: string; name: string };

/** The host names the experiment whose dismissed issues the column filters by. */
const renderCells = (cells: React.ReactNode) =>
  render(
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
          <ModelTraceExplorerContextProvider experimentId="experiment-1">
            {/* The tags navigate to the Issues tab on click, which is what needs the router. */}
            <MemoryRouter>{cells}</MemoryRouter>
          </ModelTraceExplorerContextProvider>
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>,
  );

const renderRows = (rows: CellIssue[][]) =>
  renderCells(
    <>
      {rows.map((issues, index) => (
        <IssuesCell key={index} issues={issues} otherIssues={undefined} isComparing={false} />
      ))}
    </>,
  );

const renderCell = (issues: CellIssue[]) => renderRows([issues]);

describe('IssuesCell', () => {
  beforeEach(() => {
    mockSearchIssueIdsByStatus.mockReset();
  });

  it('drops an issue dismissed as not an issue and keeps the rest', async () => {
    givenDismissedIssueIds(['iss-dismissed']);
    renderCell([
      { id: 'iss-dismissed', name: 'Not really a bug' },
      { id: 'iss-open', name: 'Genuinely slow' },
      { id: 'iss-resolved', name: 'Fixed since' },
    ]);

    // Shown until the lookup answers, so the dismissed one is waited out.
    await waitFor(() => expect(screen.queryByText('Not really a bug')).not.toBeInTheDocument());
    expect(screen.getByText('Genuinely slow')).toBeInTheDocument();
    // Only the first survivor is tagged; the rest sit behind the overflow trigger, which is
    // unopened here. So the resolved issue shows up as the count rather than by name: two left.
    expect(screen.getByText('+1')).toBeInTheDocument();
  });

  it('keeps an issue that was resolved rather than dismissed', async () => {
    // Sole survivor here, so its name is in the cell rather than behind the overflow trigger.
    givenDismissedIssueIds(['iss-dismissed']);
    renderCell([
      { id: 'iss-dismissed', name: 'Not really a bug' },
      { id: 'iss-resolved', name: 'Fixed since' },
    ]);

    await waitFor(() => expect(screen.queryByText('Not really a bug')).not.toBeInTheDocument());
    expect(screen.getByText('Fixed since')).toBeInTheDocument();
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledWith('experiment-1', 'rejected', expect.any(AbortSignal));
  });

  it('falls back to the empty cell when every issue was dismissed', async () => {
    givenDismissedIssueIds(['iss-dismissed']);
    renderCell([{ id: 'iss-dismissed', name: 'Not really a bug' }]);

    await waitFor(() => expect(screen.queryByText('Not really a bug')).not.toBeInTheDocument());
  });

  it('keeps every issue when the lookup fails', async () => {
    mockSearchIssueIdsByStatus.mockRejectedValue(new Error('issues API unavailable'));
    renderCell([{ id: 'iss-open', name: 'Genuinely slow' }]);

    await waitFor(() => expect(mockSearchIssueIdsByStatus).toHaveBeenCalled());
    expect(screen.getByText('Genuinely slow')).toBeInTheDocument();
  });

  it('looks the experiment up once for a whole page of rows', async () => {
    givenDismissedIssueIds([]);
    // Four issues between three rows, under one cache: one request, not one per distinct issue.
    renderRows([
      [{ id: 'iss-open', name: 'Genuinely slow' }],
      [{ id: 'iss-other', name: 'Something else' }],
      [
        { id: 'iss-third', name: 'Third' },
        { id: 'iss-fourth', name: 'Fourth' },
      ],
    ]);

    await waitFor(() => expect(mockSearchIssueIdsByStatus).toHaveBeenCalled());
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledTimes(1);
  });

  it('asks for nothing when no row names an issue', () => {
    givenDismissedIssueIds([]);
    renderRows([[], []]);

    expect(mockSearchIssueIdsByStatus).not.toHaveBeenCalled();
  });

  it("hides in each row the issues dismissed in that row's own experiment", async () => {
    const dismissedByExperiment = new Map([
      ['experiment-4', ['iss-dismissed-in-4']],
      ['experiment-7', ['iss-dismissed-in-7']],
    ]);
    mockSearchIssueIdsByStatus.mockImplementation(
      async (experimentId) => dismissedByExperiment.get(experimentId) ?? [],
    );
    const rowIssues = (experiment: string) => [
      { id: `iss-dismissed-in-${experiment}`, name: `Dismissed in ${experiment}` },
      { id: `iss-open-in-${experiment}`, name: `Open in ${experiment}` },
    ];
    renderCells(
      <>
        {['4', '7', '4', '7'].map((experiment, index) => (
          <div key={index} data-testid={`row-${index}`}>
            <IssuesCell
              issues={rowIssues(experiment)}
              otherIssues={undefined}
              isComparing={false}
              experimentId={`experiment-${experiment}`}
            />
          </div>
        ))}
      </>,
    );

    await waitFor(() => expect(screen.queryByText('Dismissed in 4')).not.toBeInTheDocument());
    await waitFor(() => expect(screen.queryByText('Dismissed in 7')).not.toBeInTheDocument());
    expect(screen.getAllByText('Open in 4')).toHaveLength(2);
    expect(screen.getAllByText('Open in 7')).toHaveLength(2);
    // One lookup per experiment, not per row, and none for the host's.
    expect(mockSearchIssueIdsByStatus.mock.calls.map(([experimentId]) => experimentId).sort()).toEqual([
      'experiment-4',
      'experiment-7',
    ]);
  });

  it('looks the experiment up once across both compared columns', async () => {
    givenDismissedIssueIds([]);
    renderCells(
      <IssuesCell
        issues={[{ id: 'iss-open', name: 'Genuinely slow' }]}
        otherIssues={[{ id: 'iss-other', name: 'Something else' }]}
        isComparing
      />,
    );

    await waitFor(() => expect(mockSearchIssueIdsByStatus).toHaveBeenCalled());
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledTimes(1);
  });
});
