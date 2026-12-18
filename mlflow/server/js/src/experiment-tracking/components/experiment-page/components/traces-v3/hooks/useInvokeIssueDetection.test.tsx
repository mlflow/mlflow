import { jest, describe, beforeEach, expect, test } from '@jest/globals';
import React from 'react';
import { renderHook, waitFor } from '@testing-library/react';
import { BadRequestError, InternalServerError } from '@databricks/web-shared/errors';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { fetchAPI } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { useInvokeIssueDetection } from './useInvokeIssueDetection';
import { LATEST_ISSUE_DETECTION_QUERY_KEY } from '../../../../../pages/experiment-issues/useIssueDetection';

jest.mock('@mlflow/mlflow/src/common/utils/FetchUtils', () => ({
  fetchAPI: jest.fn(),
  getAjaxUrl: (url: string) => url,
}));

const mockFetchAPI = jest.mocked(fetchAPI);

/** Answers DetectIssues with `runId`, then the run lookup with `tags`. */
const givenStartedRun = (runId: string | undefined, tags: { key: string; value: string }[] = []) => {
  mockFetchAPI.mockImplementation(((url: string) =>
    Promise.resolve(
      url.startsWith('ajax-api/3.0/mlflow/issues/detect')
        ? { issue_detection_run: runId ? { run_id: runId, status: 'running' } : undefined }
        : { run: { data: { tags } } },
    )) as unknown as typeof fetchAPI);
};

const DETECT_URL = 'ajax-api/3.0/mlflow/issues/detect';

/** The idempotency token each DetectIssues request was sent with, in order. */
const sentTokens = () =>
  mockFetchAPI.mock.calls
    .filter(([url]) => url === DETECT_URL)
    .map(([, options]) => (options?.body as { idempotency_token: string }).idempotency_token);

/** Fails the first DetectIssues request with `error`, then answers as `givenStartedRun('run-1')` does. */
const givenFirstDetectFails = (error: Error) => {
  let failed = false;
  mockFetchAPI.mockImplementation(((url: string) => {
    if (url !== DETECT_URL) {
      return Promise.resolve({ run: { data: { tags: [] } } });
    }
    if (!failed) {
      failed = true;
      return Promise.reject(error);
    }
    return Promise.resolve({ issue_detection_run: { run_id: 'run-1', status: 'running' } });
  }) as unknown as typeof fetchAPI);
};

describe('useInvokeIssueDetection', () => {
  let queryClient: QueryClient;

  const render = () =>
    renderHook(() => useInvokeIssueDetection(), {
      wrapper: ({ children }: { children: React.ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      ),
    });

  beforeEach(() => {
    jest.clearAllMocks();
    queryClient = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
  });

  test('starts a direct provider run on the chosen secret through DetectIssues', async () => {
    givenStartedRun('run-1', [{ key: 'mlflow.issueDetection.jobId', value: 'job-1' }]);
    const { result } = render();

    const response = await result.current.mutateAsync({
      experimentId: 'exp-1',
      traceIds: ['tr-1', 'tr-2'],
      provider: 'openai',
      model: 'gpt-5',
      secret_id: 'secret-1',
    });

    expect(response).toEqual({ job_id: 'job-1', run_id: 'run-1' });
    expect(mockFetchAPI).toHaveBeenNthCalledWith(1, 'ajax-api/3.0/mlflow/issues/detect', {
      method: 'POST',
      body: {
        experiment_id: 'exp-1',
        trace_ids: ['tr-1', 'tr-2'],
        model: 'openai:/gpt-5',
        secret_id: 'secret-1',
        idempotency_token: expect.any(String),
      },
    });
    expect(mockFetchAPI).toHaveBeenNthCalledWith(2, 'ajax-api/2.0/mlflow/runs/get?run_id=run-1');
  });

  test('runs a gateway endpoint without a secret', async () => {
    givenStartedRun('run-1', [{ key: 'mlflow.issueDetection.jobId', value: 'job-1' }]);
    const { result } = render();

    await result.current.mutateAsync({
      experimentId: 'exp-1',
      traceIds: ['tr-1'],
      provider: 'openai',
      model: 'gpt-5',
      secret_id: 'secret-1',
      endpoint_name: 'my-endpoint',
    });

    expect(mockFetchAPI.mock.calls[0][1]).toEqual({
      method: 'POST',
      body: {
        experiment_id: 'exp-1',
        trace_ids: ['tr-1'],
        model: 'gateway:/my-endpoint',
        secret_id: undefined,
        idempotency_token: expect.any(String),
      },
    });
  });

  test('a run with no recorded job still resolves and refreshes the latest run', async () => {
    givenStartedRun('run-1');
    const invalidate = jest.spyOn(queryClient, 'invalidateQueries');
    const { result } = render();

    const response = await result.current.mutateAsync({
      experimentId: 'exp-1',
      traceIds: ['tr-1'],
      provider: 'openai',
      model: 'gpt-5',
    });

    expect(response).toEqual({ job_id: undefined, run_id: 'run-1' });
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith([LATEST_ISSUE_DETECTION_QUERY_KEY]));
  });

  test('a failed job lookup still resolves, since the run has already started', async () => {
    mockFetchAPI.mockImplementation(((url: string) =>
      url.startsWith('ajax-api/3.0/mlflow/issues/detect')
        ? Promise.resolve({ issue_detection_run: { run_id: 'run-1', status: 'running' } })
        : Promise.reject(new Error('Network error'))) as unknown as typeof fetchAPI);
    const invalidate = jest.spyOn(queryClient, 'invalidateQueries');
    const { result } = render();

    const response = await result.current.mutateAsync({
      experimentId: 'exp-1',
      traceIds: ['tr-1'],
      provider: 'openai',
      model: 'gpt-5',
    });

    expect(response).toEqual({ job_id: undefined, run_id: 'run-1' });
    expect(mockFetchAPI).toHaveBeenCalledTimes(2);
    await waitFor(() => expect(invalidate).toHaveBeenCalledWith([LATEST_ISSUE_DETECTION_QUERY_KEY]));
  });

  const request = { experimentId: 'exp-1', traceIds: ['tr-1'], provider: 'openai', model: 'gpt-5' };

  test.each([
    ['got no answer', new TypeError('Failed to fetch')],
    ['got a server error', new InternalServerError({ status: 500 })],
  ])(
    'sending again a request that %s reuses its token, so the run it may have started is returned',
    async (_, error) => {
      givenFirstDetectFails(error);
      const { result } = render();

      await expect(result.current.mutateAsync(request)).rejects.toBe(error);
      await expect(result.current.mutateAsync(request)).resolves.toEqual({ job_id: undefined, run_id: 'run-1' });

      const [first, second] = sentTokens();
      expect(first).toEqual(expect.any(String));
      expect(first).not.toBe('');
      expect(second).toBe(first);
    },
  );

  test('a request the server refused does not keep its token, since it started nothing', async () => {
    givenFirstDetectFails(new BadRequestError({ status: 400 }));
    const { result } = render();

    await expect(result.current.mutateAsync(request)).rejects.toThrow();
    await result.current.mutateAsync(request);

    const [first, second] = sentTokens();
    expect(second).not.toBe(first);
  });

  test('a changed request gets its own token, even after one that got no answer', async () => {
    givenFirstDetectFails(new TypeError('Failed to fetch'));
    const { result } = render();

    await expect(result.current.mutateAsync(request)).rejects.toThrow();
    await result.current.mutateAsync({ ...request, traceIds: ['tr-1', 'tr-2'] });

    const [first, second] = sentTokens();
    expect(second).not.toBe(first);
  });

  test('each answered request gets a new token, so running again starts another run', async () => {
    givenStartedRun('run-1');
    const { result } = render();

    await result.current.mutateAsync(request);
    await result.current.mutateAsync(request);

    const [first, second] = sentTokens();
    expect(second).not.toBe(first);
  });

  test('fails when the server returns no run', async () => {
    givenStartedRun(undefined);
    const { result } = render();

    await expect(
      result.current.mutateAsync({ experimentId: 'exp-1', traceIds: ['tr-1'], provider: 'openai', model: 'gpt-5' }),
    ).rejects.toThrow('Issue detection started without returning its run.');
    expect(mockFetchAPI).toHaveBeenCalledTimes(1);
  });
});
