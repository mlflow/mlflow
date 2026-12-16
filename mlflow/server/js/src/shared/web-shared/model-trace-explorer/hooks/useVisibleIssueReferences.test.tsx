import { beforeEach, describe, expect, it, jest } from '@jest/globals';
import { renderHook, waitFor } from '@testing-library/react';
import type { ReactNode } from 'react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import { searchIssueIdsByStatus } from '@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery';

import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';
import { ModelTraceExplorerContextProvider } from '../ModelTraceExplorerContext';
import { useVisibleIssueIds } from './useVisibleIssueReferences';

jest.mock('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery', () => ({
  ...jest.requireActual<
    typeof import('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery')
  >('@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useSearchIssuesQuery'),
  searchIssueIdsByStatus: jest.fn(),
}));

const mockSearchIssueIdsByStatus = jest.mocked(searchIssueIdsByStatus);

// Each experiment dismissed a different issue, so the issue left out says which experiment was read.
const DISMISSED_BY_EXPERIMENT = new Map([
  ['experiment-trace', ['iss-trace']],
  ['experiment-host', ['iss-host']],
  ['experiment-route', ['iss-route']],
]);
const ISSUE_IDS = ['iss-trace', 'iss-host', 'iss-route', 'iss-open'];

const renderVisibleIssueIds = ({
  traceExperimentId,
  hostExperimentId,
  path = '/',
}: {
  traceExperimentId?: string;
  hostExperimentId?: string;
  path?: string;
}) => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={queryClient}>
      <ModelTraceExplorerContextProvider experimentId={hostExperimentId}>
        <MemoryRouter initialEntries={[path]}>
          <Routes>
            <Route path="/experiments/:experimentId/*" element={children} />
            <Route path="*" element={children} />
          </Routes>
        </MemoryRouter>
      </ModelTraceExplorerContextProvider>
    </QueryClientProvider>
  );
  return renderHook(() => useVisibleIssueIds(ISSUE_IDS, traceExperimentId), { wrapper });
};

describe('useVisibleIssueIds', () => {
  beforeEach(() => {
    mockSearchIssueIdsByStatus.mockReset();
    mockSearchIssueIdsByStatus.mockImplementation(
      async (experimentId) => DISMISSED_BY_EXPERIMENT.get(experimentId) ?? [],
    );
  });

  it("hides the dismissed issues of the trace's experiment over the host's and the route's", async () => {
    const { result } = renderVisibleIssueIds({
      traceExperimentId: 'experiment-trace',
      hostExperimentId: 'experiment-host',
      path: '/experiments/experiment-route/traces',
    });

    await waitFor(() => expect(result.current.has('iss-trace')).toBe(false));
    expect([...result.current]).toEqual(['iss-host', 'iss-route', 'iss-open']);
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledTimes(1);
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledWith('experiment-trace', 'rejected', expect.any(AbortSignal));
  });

  it("uses the host's experiment when the caller names none", async () => {
    const { result } = renderVisibleIssueIds({
      hostExperimentId: 'experiment-host',
      path: '/experiments/experiment-route/traces',
    });

    await waitFor(() => expect(result.current.has('iss-host')).toBe(false));
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledWith('experiment-host', 'rejected', expect.any(AbortSignal));
  });

  it("uses the route's experiment when neither the caller nor the host names one", async () => {
    const { result } = renderVisibleIssueIds({ path: '/experiments/experiment-route/traces' });

    await waitFor(() => expect(result.current.has('iss-route')).toBe(false));
    expect(mockSearchIssueIdsByStatus).toHaveBeenCalledWith('experiment-route', 'rejected', expect.any(AbortSignal));
  });

  it.each([
    { name: 'no experiment', hostExperimentId: undefined },
    // A host listing traces from many experiments with no trace open passes an empty id.
    { name: 'an empty experiment', hostExperimentId: '' },
  ])('asks for nothing and hides nothing when the host has $name', ({ hostExperimentId }) => {
    const { result } = renderVisibleIssueIds({ hostExperimentId });

    expect([...result.current]).toEqual(ISSUE_IDS);
    expect(mockSearchIssueIdsByStatus).not.toHaveBeenCalled();
  });
});
