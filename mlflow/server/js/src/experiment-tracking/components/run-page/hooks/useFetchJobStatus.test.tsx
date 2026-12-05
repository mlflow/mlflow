import { jest, describe, beforeEach, test, expect } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { ServiceUnavailableError } from '@databricks/web-shared/errors';
import { useFetchJobStatus, JobStatus } from './useFetchJobStatus';
import { fetchAPI } from '@mlflow/mlflow/src/common/utils/FetchUtils';

jest.mock('@mlflow/mlflow/src/common/utils/FetchUtils', () => ({
  fetchAPI: jest.fn(),
  getAjaxUrl: (url: string) => url,
}));

describe('useFetchJobStatus', () => {
  let queryClient: QueryClient;

  beforeEach(() => {
    queryClient = new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });
    jest.clearAllMocks();
  });

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  describe('useFetchJobStatus hook', () => {
    test('does not fetch when jobId is undefined', () => {
      const { result } = renderHook(() => useFetchJobStatus({ jobId: undefined }), { wrapper });

      expect(result.current.status).toBeUndefined();
      expect(result.current.result).toBeUndefined();
      expect(fetchAPI).not.toHaveBeenCalled();
    });

    test('fetches job status successfully with object result', async () => {
      const mockResponse = {
        status: JobStatus.SUCCEEDED,
        last_update_time: 12345,
        server_time_ms: 12350,
        result: { issues: 5, summary: 'Test summary' },
      };
      jest.mocked(fetchAPI).mockResolvedValue(mockResponse);

      const { result, rerender } = renderHook(() => useFetchJobStatus({ jobId: 'job-123' }), { wrapper });

      await waitFor(() => {
        expect(result.current.status).toBe(JobStatus.SUCCEEDED);
        expect(result.current.lastUpdateTimeMs).toBe(12345);
        expect(result.current.serverTimeMs).toBe(12350);
        expect(result.current.receivedAtMs).toEqual(expect.any(Number));
        expect(result.current.result).toEqual({ issues: 5, summary: 'Test summary' });
        expect(result.current.isLoading).toBe(false);
      });

      expect(fetchAPI).toHaveBeenCalledWith('ajax-api/3.0/mlflow/jobs/job-123');
      const receivedAtMs = result.current.receivedAtMs;
      const clock = jest.spyOn(Date, 'now').mockReturnValue(Date.now() + 5000);
      try {
        rerender();
        expect(result.current.receivedAtMs).toBe(receivedAtMs);
        expect(fetchAPI).toHaveBeenCalledTimes(1);
      } finally {
        clock.mockRestore();
      }
    });

    test('fetches job status with string result (error message)', async () => {
      const mockResponse = {
        status: JobStatus.FAILED,
        result: 'Job failed due to error',
        error_message: 'Provider unavailable',
      };
      jest.mocked(fetchAPI).mockResolvedValue(mockResponse);

      const { result } = renderHook(() => useFetchJobStatus({ jobId: 'job-456' }), { wrapper });

      await waitFor(() => {
        expect(result.current.status).toBe(JobStatus.FAILED);
        expect(result.current.result).toBe('Job failed due to error');
        expect(result.current.errorMessage).toBe('Provider unavailable');
        expect(result.current.isLoading).toBe(false);
      });
    });

    test('keeps polling after a transient fetch error', async () => {
      jest.useFakeTimers();
      const mockError = new ServiceUnavailableError({ status: 503 });
      jest
        .mocked(fetchAPI)
        .mockRejectedValueOnce(mockError)
        .mockResolvedValue({ status: JobStatus.SUCCEEDED, result: { issues: 2 } });

      const { result, unmount } = renderHook(() => useFetchJobStatus({ jobId: 'job-error' }), { wrapper });

      try {
        await waitFor(() => {
          expect(result.current.error).toEqual(mockError);
          expect(result.current.isLoading).toBe(false);
        });
        await act(async () => {
          jest.advanceTimersByTime(3000);
        });
        await waitFor(() => expect(result.current.status).toBe(JobStatus.SUCCEEDED));
        expect(fetchAPI).toHaveBeenCalledTimes(2);
      } finally {
        unmount();
        jest.useRealTimers();
      }
    });

    test('does not fetch when enabled is false', () => {
      renderHook(() => useFetchJobStatus({ jobId: 'job-123', enabled: false }), { wrapper });

      expect(fetchAPI).not.toHaveBeenCalled();
    });

    test('refetches when refetch is called', async () => {
      const mockResponse = {
        status: JobStatus.RUNNING,
        result: null,
      };
      jest.mocked(fetchAPI).mockResolvedValue(mockResponse);

      const { result } = renderHook(() => useFetchJobStatus({ jobId: 'job-123' }), { wrapper });

      await waitFor(() => {
        expect(result.current.status).toBe(JobStatus.RUNNING);
      });

      expect(fetchAPI).toHaveBeenCalledTimes(1);

      const updatedResponse = {
        status: JobStatus.SUCCEEDED,
        result: { issues: 3 },
      };
      jest.mocked(fetchAPI).mockResolvedValue(updatedResponse);

      result.current.refetch();

      await waitFor(() => {
        expect(result.current.status).toBe(JobStatus.SUCCEEDED);
        expect(result.current.result).toEqual({ issues: 3 });
      });

      expect(fetchAPI).toHaveBeenCalledTimes(2);
    });
  });
});
