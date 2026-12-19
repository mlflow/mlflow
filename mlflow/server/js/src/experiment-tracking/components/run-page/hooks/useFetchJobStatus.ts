import { useQuery } from '@databricks/web-shared/query-client';
import { BadRequestError, NotFoundError, PermissionError, UnauthorizedError } from '@databricks/web-shared/errors';
import { fetchAPI, getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';

export const FETCH_JOB_STATUS_QUERY_KEY = 'FETCH_JOB_STATUS';

export enum JobStatus {
  PENDING = 'PENDING',
  RUNNING = 'RUNNING',
  SUCCEEDED = 'SUCCEEDED',
  FAILED = 'FAILED',
  TIMEOUT = 'TIMEOUT',
  CANCELED = 'CANCELED',
}

export interface FetchJobStatusResponse {
  status: JobStatus;
  last_update_time?: number;
  server_time_ms?: number;
  result?: unknown;
  error_message?: string;
  status_details?: {
    stage?: string;
  };
}

interface TimedJobStatusResponse extends FetchJobStatusResponse {
  receivedAtMs: number;
}

const POLLING_INTERVAL_MS = 3000;
// Five retries span 75 seconds of waits: start at the status cadence and cap at React Query's 30s default.
const MAX_TRANSIENT_RETRIES = 5;
const MAX_RETRY_DELAY_MS = 30_000;

export const isJobStatusErrorPermanent = (error: Error | null) =>
  error instanceof BadRequestError ||
  error instanceof NotFoundError ||
  error instanceof PermissionError ||
  error instanceof UnauthorizedError;

export const isJobComplete = (status: JobStatus | undefined): boolean => {
  return (
    status === JobStatus.SUCCEEDED ||
    status === JobStatus.FAILED ||
    status === JobStatus.TIMEOUT ||
    status === JobStatus.CANCELED
  );
};

export interface UseFetchJobStatusResult {
  status: JobStatus | undefined;
  lastUpdateTimeMs?: number;
  serverTimeMs?: number;
  receivedAtMs?: number;
  result: unknown;
  errorMessage?: string;
  status_details?: {
    stage?: string;
  };
  isLoading: boolean;
  isFetching: boolean;
  refetch: () => void;
  error: Error | null;
}

export const useFetchJobStatus = ({
  jobId,
  enabled = true,
}: {
  jobId: string | undefined;
  enabled?: boolean;
}): UseFetchJobStatusResult => {
  const { data, isLoading, isFetching, refetch, error } = useQuery<TimedJobStatusResponse, Error>({
    queryKey: [FETCH_JOB_STATUS_QUERY_KEY, jobId],
    queryFn: async () => {
      if (!jobId) {
        throw new Error('jobId is required');
      }
      const response = (await fetchAPI(getAjaxUrl(`ajax-api/3.0/mlflow/jobs/${jobId}`))) as FetchJobStatusResponse;
      // Cache the receive time with this response; a later observer must not re-age cached data.
      return { ...response, receivedAtMs: Date.now() };
    },
    cacheTime: 0,
    refetchOnWindowFocus: false,
    retry: (failureCount, error) => !isJobStatusErrorPermanent(error) && failureCount < MAX_TRANSIENT_RETRIES,
    retryDelay: (failureCount) => Math.min(POLLING_INTERVAL_MS * 2 ** failureCount, MAX_RETRY_DELAY_MS),
    enabled: enabled && Boolean(jobId),
    refetchInterval: (data, query) => {
      // An error is final only after the retry sequence gives up; stop automatic polling there.
      if (isJobComplete(data?.status) || query.state.error) {
        return false;
      }
      return POLLING_INTERVAL_MS;
    },
  });

  return {
    status: data?.status,
    lastUpdateTimeMs: data?.last_update_time,
    serverTimeMs: data?.server_time_ms,
    receivedAtMs: data?.receivedAtMs,
    result: data?.result,
    errorMessage: data?.error_message,
    status_details: data?.status_details,
    isLoading,
    isFetching,
    refetch,
    error,
  };
};
