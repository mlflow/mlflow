import { BadRequestError, NotFoundError, PermissionError, UnauthorizedError } from '@databricks/web-shared/errors';
import { useQuery } from '@databricks/web-shared/query-client';

import { fetchAPI, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { RUNNING_POLL_INTERVAL_MS } from './detectionRunHistory';

interface IssueDetectionRun {
  status: 'running' | 'succeeded' | 'failed' | 'canceled';
  start_time?: string | number;
  error_message?: string;
}

export const isPermanentIssueDetectionRunStatusError = (error: unknown) =>
  error instanceof BadRequestError ||
  error instanceof NotFoundError ||
  error instanceof PermissionError ||
  error instanceof UnauthorizedError;

export const useIssueDetectionRunStatus = (
  runId: string | undefined,
  { pollOnTransientError = false }: { pollOnTransientError?: boolean } = {},
) => {
  const workspace = useActiveWorkspace();
  return useQuery<IssueDetectionRun, Error>({
    queryKey: ['ISSUE_DETECTION_RUN_STATUS', workspace, runId],
    queryFn: async ({ signal }) => {
      const response: { issue_detection_run: IssueDetectionRun } = await fetchAPI(
        getAjaxUrl(`ajax-api/3.0/mlflow/issues/detection-runs/${encodeURIComponent(runId ?? '')}`),
        { signal },
      );
      return response.issue_detection_run;
    },
    enabled: Boolean(runId),
    retry: (failureCount, error) => failureCount < 3 && !isPermanentIssueDetectionRunStatusError(error),
    refetchInterval: (run, { state: { error } }) => {
      const shouldPoll = error
        ? pollOnTransientError && !isPermanentIssueDetectionRunStatusError(error)
        : run?.status === 'running';
      return shouldPoll ? RUNNING_POLL_INTERVAL_MS : false;
    },
  });
};
