import { afterEach, describe, test, expect, jest, beforeEach } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { NotFoundError } from '@databricks/web-shared/errors';
import { act, renderWithDesignSystem, screen, waitFor } from '../../../../../common/utils/TestUtils.react18';
import {
  clearSubmittedIssueDetectionJob,
  getSubmittedIssueDetectionJob,
  getSubmittedIssueDetectionJobs,
  IssueDetectionJobNotifications,
  ISSUE_DETECTION_RUNS_OBSERVED_EVENT,
  recordSubmittedIssueDetectionJob,
  type SubmittedIssueDetectionJob,
} from './IssueDetectionJobNotifications';
import { JobStatus, useFetchJobStatus, type UseFetchJobStatusResult } from '../../../run-page/hooks/useFetchJobStatus';
import { useNavigate, useSearchParams } from '../../../../../common/utils/RoutingUtils';
import { setActiveWorkspace } from '../../../../../workspaces/utils/WorkspaceUtils';
import { useIssueDetectionRunStatus } from '../../../../pages/experiment-issues/useIssueDetectionRunStatus';

jest.mock('../../../../pages/experiment-issues/useIssueDetectionRunStatus', () => ({
  ...jest.requireActual<typeof import('../../../../pages/experiment-issues/useIssueDetectionRunStatus')>(
    '../../../../pages/experiment-issues/useIssueDetectionRunStatus',
  ),
  useIssueDetectionRunStatus: jest.fn(),
}));

jest.mock('../../../run-page/hooks/useFetchJobStatus', () => ({
  ...jest.requireActual<typeof import('../../../run-page/hooks/useFetchJobStatus')>(
    '../../../run-page/hooks/useFetchJobStatus',
  ),
  useFetchJobStatus: jest.fn(),
}));
jest.mock('../../../../../common/utils/RoutingUtils', () => ({
  ...jest.requireActual<typeof import('../../../../../common/utils/RoutingUtils')>(
    '../../../../../common/utils/RoutingUtils',
  ),
  useNavigate: jest.fn(),
  useSearchParams: jest.fn(),
}));

const submittedJob: SubmittedIssueDetectionJob = {
  experimentId: 'exp-1',
  jobId: 'job-1',
  runId: 'run-1',
  traceCount: 48,
  submittedAtMs: Date.now(),
};

const secondSubmittedJob: SubmittedIssueDetectionJob = {
  experimentId: 'exp-1',
  jobId: 'job-2',
  runId: 'run-2',
  traceCount: 12,
  submittedAtMs: Date.now(),
};

const ONE_HOUR_MS = 60 * 60 * 1000;

const createMockJobStatus = (
  status?: JobStatus,
  stage?: string,
  result?: unknown,
  error: Error | null = null,
): UseFetchJobStatusResult => ({
  status,
  result,
  status_details: stage ? { stage } : undefined,
  isLoading: false,
  isFetching: false,
  refetch: jest.fn(),
  error,
});

let mockJobStatuses: Record<string, UseFetchJobStatusResult>;

const mockUseFetchJobStatus = () => {
  jest
    .mocked(useFetchJobStatus)
    .mockImplementation(({ jobId }) =>
      jobId ? (mockJobStatuses[jobId] ?? createMockJobStatus(undefined)) : createMockJobStatus(undefined),
    );
};

const mockJobStatus = (status?: JobStatus, stage?: string, result?: unknown, jobId = submittedJob.jobId) => {
  mockJobStatuses[jobId] = createMockJobStatus(status, stage, result);
  mockUseFetchJobStatus();
};

const mockJobError = (error: Error, jobId = submittedJob.jobId) => {
  mockJobStatuses[jobId] = createMockJobStatus(undefined, undefined, undefined, error);
  mockUseFetchJobStatus();
};

describe('IssueDetectionJobNotifications', () => {
  let mockNavigate: jest.Mock;

  beforeEach(() => {
    jest.clearAllMocks();
    mockJobStatuses = {};
    clearSubmittedIssueDetectionJob();
    mockNavigate = jest.fn();
    jest.mocked(useNavigate).mockReturnValue(mockNavigate);
    jest.mocked(useSearchParams).mockReturnValue([new URLSearchParams(), jest.fn()] as any);
    jest.mocked(useFetchJobStatus).mockImplementation(() => createMockJobStatus(undefined));
  });

  afterEach(() => {
    setActiveWorkspace(null);
  });

  const observe = (workspace: string) => {
    act(() => {
      window.dispatchEvent(
        new CustomEvent(ISSUE_DETECTION_RUNS_OBSERVED_EVENT, {
          detail: [{ experimentId: 'exp-1', runId: 'external-run', workspace }],
        }),
      );
    });
  };

  const observedRunStatus = (status: 'running' | 'succeeded', error: Error | null = null) => {
    jest.mocked(useIssueDetectionRunStatus).mockReturnValue({
      data: { status, start_time: '1760000000000' },
      error,
    } as ReturnType<typeof useIssueDetectionRunStatus>);
  };

  test('notifies once after a transient status error and links to the run workspace', async () => {
    setActiveWorkspace('original');
    jest
      .mocked(useSearchParams)
      .mockReturnValue([new URLSearchParams('startTimeLabel=LAST_24_HOURS&workspace=current'), jest.fn()] as any);
    observedRunStatus('running');
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);
    observe('original');
    expect(screen.queryByText('Issue detection started')).not.toBeInTheDocument();

    observedRunStatus('running', new Error('Connection lost'));
    rerender(<IssueDetectionJobNotifications />);

    observedRunStatus('succeeded');
    rerender(<IssueDetectionJobNotifications />);
    await screen.findByText('Issue detection completed');
    expect(screen.getByText(/^Started /)).toBeInTheDocument();
    observe('original');
    expect(screen.getAllByText('Issue detection completed')).toHaveLength(1);

    await userEvent.click(screen.getByText('View issues'));
    expect(mockNavigate).toHaveBeenCalledWith(
      '/experiments/exp-1/issues?startTimeLabel=LAST_24_HOURS&workspace=original',
    );
  });

  test('does not notify for a stale active row whose status is already terminal', () => {
    setActiveWorkspace('original');
    observedRunStatus('succeeded');
    renderWithDesignSystem(<IssueDetectionJobNotifications />);
    observe('original');

    expect(useIssueDetectionRunStatus).toHaveBeenCalledWith('external-run', { pollOnTransientError: true });
    expect(screen.queryByText('Issue detection completed')).not.toBeInTheDocument();
  });

  test('pauses an observed run in another workspace and reports completion after returning', async () => {
    setActiveWorkspace('original');
    observedRunStatus('running');
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);
    observe('original');

    act(() => setActiveWorkspace('other'));
    expect(useIssueDetectionRunStatus).toHaveBeenLastCalledWith(undefined, { pollOnTransientError: true });
    observedRunStatus('succeeded');
    rerender(<IssueDetectionJobNotifications />);
    expect(screen.queryByText('Issue detection completed')).not.toBeInTheDocument();

    act(() => setActiveWorkspace('original'));
    expect(await screen.findByText('Issue detection completed')).toBeInTheDocument();
  });

  test('keeps the notification and destination when an open dialog blocks navigation', async () => {
    mockJobStatus(JobStatus.SUCCEEDED, undefined, { issues: 2, total_traces_analyzed: 10 });
    renderWithDesignSystem(
      <>
        <div role="dialog" aria-label="Settings draft" style={{ visibility: 'visible' }} />
        <IssueDetectionJobNotifications />
      </>,
    );
    const dialog = screen.getByRole('dialog', { name: 'Settings draft' });
    const rects = jest.spyOn(dialog, 'getClientRects').mockReturnValue({ length: 1 } as DOMRectList);
    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });

    await userEvent.click(await screen.findByText('View issues'));
    expect(screen.getByText('Close the open dialog before continuing.')).toBeInTheDocument();
    expect(screen.getByText('Issue detection completed')).toBeInTheDocument();
    expect(mockNavigate).not.toHaveBeenCalled();

    rects.mockReturnValue({ length: 0 } as DOMRectList);
    await userEvent.click(screen.getByText('View issues'));
    expect(mockNavigate).toHaveBeenCalledWith('/experiments/exp-1/issues');
  });

  test('renders no visible UI', () => {
    mockJobStatus(JobStatus.RUNNING);
    const { container } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    expect(container.querySelectorAll('button').length).toBe(0);
  });

  test('shows started notification when a job is submitted from this session', async () => {
    mockJobStatus(JobStatus.PENDING);

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });

    expect(await screen.findByText('Issue detection started')).toBeInTheDocument();
    expect(screen.getByText(/Analyzing 48 traces/)).toBeInTheDocument();
    expect(screen.getByText('View progress')).toBeInTheDocument();
  });

  test('preserves experiment query params in notification links', async () => {
    jest
      .mocked(useSearchParams)
      .mockReturnValue([
        new URLSearchParams('selectedTraceId=trace-123&startTimeLabel=LAST_24_HOURS&workspace=default'),
        jest.fn(),
      ] as any);
    mockJobStatus(JobStatus.PENDING);

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });

    await userEvent.click(await screen.findByText('View progress'));

    const [route] = mockNavigate.mock.calls[0];
    expect(route).toContain('?startTimeLabel=LAST_24_HOURS&workspace=default');
    expect(route).not.toContain('selectedTraceId');
  });

  test('shows completion notification with issues link when job succeeds', async () => {
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.SUCCEEDED, undefined, { issues: 4, total_traces_analyzed: 48 });
    rerender(<IssueDetectionJobNotifications />);

    expect(await screen.findByText('Issue detection completed')).toBeInTheDocument();
    expect(screen.getByText('Found 4 issues across 48 traces.')).toBeInTheDocument();

    await userEvent.click(screen.getByText('View issues'));
    // The Issues tab, and asserted exactly: the run history route begins with the same path, so a
    // `stringContaining` here would pass for either destination.
    expect(mockNavigate).toHaveBeenCalledWith('/experiments/exp-1/issues');
  });

  test('the started notification links to the run history, where the run in flight has a row', async () => {
    // Not the Issues tab: a run that has only just been submitted has nothing for it to list, and
    // the thing the user asked to see is how the run itself is getting on.
    mockJobStatus(JobStatus.PENDING);
    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });
    await userEvent.click(await screen.findByText('View progress'));

    expect(mockNavigate).toHaveBeenCalledWith('/experiments/exp-1/issues/runs');
  });

  test('the failure notification links to the run history, which carries the reason', async () => {
    // The Issues tab has nothing to show for a run that broke. The history page has its row, and
    // the exception the run recorded underneath it.
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.FAILED, undefined, 'boom');
    rerender(<IssueDetectionJobNotifications />);
    await screen.findByText('Issue detection failed');
    await userEvent.click(screen.getByText('View details'));

    expect(mockNavigate).toHaveBeenCalledWith('/experiments/exp-1/issues/runs');
  });

  test('tracks concurrent submitted jobs from the current session', async () => {
    mockJobStatus(JobStatus.RUNNING, undefined, undefined, submittedJob.jobId);
    mockJobStatus(JobStatus.RUNNING, undefined, undefined, secondSubmittedJob.jobId);

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
      recordSubmittedIssueDetectionJob(secondSubmittedJob);
    });

    await waitFor(() => {
      expect(screen.getAllByText('Issue detection started')).toHaveLength(2);
    });
    expect(screen.getByText(/Analyzing 48 traces/)).toBeInTheDocument();
    expect(screen.getByText(/Analyzing 12 traces/)).toBeInTheDocument();
    await waitFor(() => {
      expect(useFetchJobStatus).toHaveBeenCalledWith({ jobId: 'job-1', enabled: true });
      expect(useFetchJobStatus).toHaveBeenCalledWith({ jobId: 'job-2', enabled: true });
    });
    expect(getSubmittedIssueDetectionJobs()).toEqual([submittedJob, secondSubmittedJob]);
  });

  test('recovers a submitted job from session storage after reload', async () => {
    recordSubmittedIssueDetectionJob(submittedJob);
    mockJobStatus(JobStatus.RUNNING);

    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    expect(screen.queryByText('Issue detection started')).not.toBeInTheDocument();

    mockJobStatus(JobStatus.SUCCEEDED, undefined, { issues: 2, total_traces_analyzed: 10 });
    rerender(<IssueDetectionJobNotifications />);

    expect(await screen.findByText('Issue detection completed')).toBeInTheDocument();
    expect(screen.getByText('Found 2 issues across 10 traces.')).toBeInTheDocument();
  });

  test('removes stale submitted jobs from session storage', () => {
    recordSubmittedIssueDetectionJob({
      ...submittedJob,
      submittedAtMs: Date.now() - ONE_HOUR_MS - 1,
    });

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    expect(getSubmittedIssueDetectionJob()).toBeNull();
    expect(useFetchJobStatus).not.toHaveBeenCalled();
  });

  test('removes missing jobs from session storage without notifying', async () => {
    recordSubmittedIssueDetectionJob(submittedJob);
    mockJobError(new NotFoundError({}));

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    await waitFor(() => {
      expect(getSubmittedIssueDetectionJob()).toBeNull();
    });
    expect(screen.queryByText('Issue detection completed')).not.toBeInTheDocument();
    expect(screen.queryByText('Issue detection failed')).not.toBeInTheDocument();
  });

  test('removes only the completed job from session storage', async () => {
    recordSubmittedIssueDetectionJob(submittedJob);
    recordSubmittedIssueDetectionJob(secondSubmittedJob);
    mockJobStatus(JobStatus.RUNNING, undefined, undefined, submittedJob.jobId);
    mockJobStatus(JobStatus.SUCCEEDED, undefined, { issues: 3, total_traces_analyzed: 12 }, secondSubmittedJob.jobId);

    renderWithDesignSystem(<IssueDetectionJobNotifications />);

    expect(await screen.findByText('Issue detection completed')).toBeInTheDocument();
    await waitFor(() => {
      expect(getSubmittedIssueDetectionJobs()).toEqual([submittedJob]);
    });
  });

  test('low-result completion links to details instead of issues', async () => {
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob({ ...submittedJob, traceCount: 5 });
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.SUCCEEDED, undefined, { issues: 0, total_traces_analyzed: 5 });
    rerender(<IssueDetectionJobNotifications />);

    expect(await screen.findByText('Found no issues across 5 traces.')).toBeInTheDocument();
    expect(screen.getByText('View details')).toBeInTheDocument();
    expect(screen.queryByText('View issues')).not.toBeInTheDocument();
  });

  test.each([
    [
      'tells new findings apart from re-found ones',
      { issues: 5, new_issue_count: 2, total_traces_analyzed: 48 },
      'Found 2 new issues and refreshed 3 existing issues across 48 traces.',
    ],
    [
      'says so when nothing found was new',
      { issues: 3, new_issue_count: 0, total_traces_analyzed: 48 },
      'Found no new issues and refreshed 3 existing issues across 48 traces.',
    ],
    [
      'drops the refreshed clause when every finding was new',
      { issues: 2, new_issue_count: 2, total_traces_analyzed: 48 },
      'Found 2 new issues across 48 traces.',
    ],
    [
      'reads in the singular for one of each',
      { issues: 2, new_issue_count: 1, total_traces_analyzed: 1 },
      'Found 1 new issue and refreshed 1 existing issue across 1 trace.',
    ],
    [
      'reports a clean scan as no issues rather than no new ones',
      { issues: 0, new_issue_count: 0, total_traces_analyzed: 48 },
      'Found no issues across 48 traces.',
    ],
    [
      // An older server sends no count, so the total-only wording is kept.
      'keeps the total-only wording when the server sends no breakdown',
      { issues: 5, total_traces_analyzed: 48 },
      'Found 5 issues across 48 traces.',
    ],
    [
      // The payload is read through a type assertion, so a count that is not a number is
      // reachable without the type system noticing.
      'falls back when the count is null rather than absent',
      { issues: 5, new_issue_count: null, total_traces_analyzed: 48 },
      'Found 5 issues across 48 traces.',
    ],
    [
      'falls back when the count is not a number at all',
      { issues: 5, new_issue_count: NaN, total_traces_analyzed: 48 },
      'Found 5 issues across 48 traces.',
    ],
    [
      'falls back when the count arrives as a string',
      { issues: 5, new_issue_count: '2', total_traces_analyzed: 48 },
      'Found 5 issues across 48 traces.',
    ],
    [
      // Only a server contradicting itself gets here; the wording still has to add up.
      'holds a new count larger than the total inside it',
      { issues: 3, new_issue_count: 5, total_traces_analyzed: 48 },
      'Found 3 new issues across 48 traces.',
    ],
    [
      'treats a negative new count as none of them being new',
      { issues: 3, new_issue_count: -2, total_traces_analyzed: 48 },
      'Found no new issues and refreshed 3 existing issues across 48 traces.',
    ],
  ])('%s', async (_name, jobResult, expected) => {
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob(submittedJob);
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.SUCCEEDED, undefined, jobResult);
    rerender(<IssueDetectionJobNotifications />);

    expect(await screen.findByText(expected)).toBeInTheDocument();
  });

  test('shows failure notification when job fails', async () => {
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob({ ...submittedJob, traceCount: 5 });
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.FAILED, undefined, 'boom');
    rerender(<IssueDetectionJobNotifications />);

    expect(await screen.findByText('Issue detection failed')).toBeInTheDocument();
  });

  test('does not show any notification for canceled jobs', async () => {
    mockJobStatus(JobStatus.RUNNING);
    const { rerender } = renderWithDesignSystem(<IssueDetectionJobNotifications />);

    act(() => {
      recordSubmittedIssueDetectionJob({ ...submittedJob, traceCount: 5 });
    });
    await screen.findByText('Issue detection started');

    mockJobStatus(JobStatus.CANCELED);
    rerender(<IssueDetectionJobNotifications />);

    await waitFor(() => {
      expect(getSubmittedIssueDetectionJob()).toBeNull();
    });
    expect(screen.queryByText('Issue detection completed')).not.toBeInTheDocument();
    expect(screen.queryByText('Issue detection failed')).not.toBeInTheDocument();
  });
});
