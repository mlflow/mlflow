import { describe, afterEach, test, jest, expect } from '@jest/globals';
import { renderHook, act, waitFor } from '@testing-library/react';
import React from 'react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import {
  useEndpointTracingModeUpdates,
  useUpdateEndpointTracingModeMutation,
} from './useUpdateEndpointTracingModeMutation';
import { GatewayApi } from '../api';
import { GatewayQueryKeys } from './queryKeys';
import type { GetEndpointResponse, UpdateEndpointResponse } from '../types';

const endpointResponse: UpdateEndpointResponse = {
  endpoint: {
    endpoint_id: 'ep-1',
    name: 'ep',
    created_at: 0,
    last_updated_at: 0,
    model_mappings: [],
    usage_tracking: true,
    exclude_content: false,
  },
};

function setup() {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false }, mutations: { retry: false } } });
  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );
  const { result } = renderHook(() => useUpdateEndpointTracingModeMutation('ep-1'), { wrapper });
  return { queryClient, result };
}

describe('useUpdateEndpointTracingModeMutation', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  // exclude_content is only sent when it changes something (or the stored value is unknown),
  // so the other modes keep working against tracking stores without the parameter
  test.each([
    // Never for 'off': disabling tracking clears it on the server
    ['off', undefined, { usage_tracking: false }],
    ['off', false, { usage_tracking: false }],
    ['off', true, { usage_tracking: false }],
    ['full', undefined, { usage_tracking: true, exclude_content: false }],
    ['full', false, { usage_tracking: true }],
    ['full', true, { usage_tracking: true, exclude_content: false }],
    ['metadata_only', false, { usage_tracking: true, exclude_content: true }],
  ] as const)('sends the flags for %s (stored exclude_content=%s)', async (mode, storedExclude, flags) => {
    const updateEndpoint = jest.spyOn(GatewayApi, 'updateEndpoint').mockResolvedValue({
      endpoint: {
        ...endpointResponse.endpoint,
        usage_tracking: mode !== 'off',
        exclude_content: mode === 'metadata_only',
      },
    });
    const { queryClient, result } = setup();
    if (storedExclude !== undefined) {
      queryClient.setQueryData(GatewayQueryKeys.endpoint('ep-1'), {
        endpoint: { endpoint_id: 'ep-1', usage_tracking: true, exclude_content: storedExclude },
      });
    }

    await act(() => result.current.mutateAsync(mode));

    expect(updateEndpoint).toHaveBeenCalledWith({ endpoint_id: 'ep-1', ...flags });
  });

  test.each([false, undefined])('reports unconfirmed server redaction (%s)', async (excludeContent) => {
    const updateEndpoint = jest.spyOn(GatewayApi, 'updateEndpoint').mockResolvedValue({
      endpoint: { ...endpointResponse.endpoint, exclude_content: excludeContent },
    });
    const { queryClient, result } = setup();
    queryClient.setQueryData(GatewayQueryKeys.endpoints, []);

    await act(async () => {
      await expect(result.current.mutateAsync('metadata_only')).rejects.toThrow(
        'did not enable message content redaction',
      );
    });

    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(result.current.error).toEqual(expect.objectContaining({ message: expect.stringContaining('full content') }));
    expect(queryClient.getQueryState(GatewayQueryKeys.endpoints)?.isInvalidated).toBe(true);
    expect(updateEndpoint).toHaveBeenCalledTimes(1);
  });

  test('puts the saved endpoint in the cache instead of refetching it', async () => {
    const saved = {
      endpoint: { endpoint_id: 'ep-1', name: 'ep', created_at: 0, last_updated_at: 0, model_mappings: [] },
    };
    jest.spyOn(GatewayApi, 'updateEndpoint').mockResolvedValue({
      endpoint: { ...saved.endpoint, usage_tracking: true, exclude_content: true },
    } as any);
    const { queryClient, result } = setup();
    queryClient.setQueryData(GatewayQueryKeys.endpoint('ep-1'), {
      endpoint: { ...saved.endpoint, usage_tracking: true, exclude_content: false },
    });
    // react-query swallows refetch failures, so a failed refetch leaves the cache as is
    const invalidateQueries = jest.spyOn(queryClient, 'invalidateQueries').mockResolvedValue();
    const cancelQueries = jest.spyOn(queryClient, 'cancelQueries');

    await act(() => result.current.mutateAsync('metadata_only'));

    // An endpoint fetch already in flight is cancelled so it can't overwrite the saved mode
    expect(cancelQueries).toHaveBeenCalledWith(GatewayQueryKeys.endpoint('ep-1'));
    // The response already has the saved endpoint, so only the list is refetched
    expect(invalidateQueries).not.toHaveBeenCalledWith(GatewayQueryKeys.endpoint('ep-1'));
    expect(invalidateQueries).toHaveBeenCalledWith(GatewayQueryKeys.endpoints);
    expect(queryClient.getQueryData<any>(GatewayQueryKeys.endpoint('ep-1')).endpoint).toMatchObject({
      usage_tracking: true,
      exclude_content: true,
    });
  });

  test('keeps the saved mode when an earlier endpoint fetch finishes', async () => {
    const previous: GetEndpointResponse = {
      endpoint: {
        endpoint_id: 'ep-1',
        name: 'ep',
        created_at: 0,
        last_updated_at: 0,
        model_mappings: [],
        usage_tracking: true,
        exclude_content: false,
      },
    };
    const saved: GetEndpointResponse = { endpoint: { ...previous.endpoint, exclude_content: true } };
    jest.spyOn(GatewayApi, 'updateEndpoint').mockResolvedValue(saved);
    const { queryClient, result } = setup();
    const endpointKey = GatewayQueryKeys.endpoint('ep-1');
    queryClient.setQueryData(endpointKey, previous);
    let finishFetch!: (response: GetEndpointResponse) => void;
    const staleResponse = new Promise<GetEndpointResponse>((resolve) => (finishFetch = resolve));
    const fetch = queryClient.fetchQuery(endpointKey, () => staleResponse).catch(() => undefined);
    expect(queryClient.isFetching(endpointKey)).toBe(1);

    await act(() => result.current.mutateAsync('metadata_only'));

    expect(queryClient.getQueryData(endpointKey)).toEqual(saved);
    await act(async () => {
      finishFetch(previous);
      await fetch;
    });
    expect(queryClient.getQueryData(endpointKey)).toEqual(saved);
  });

  test('clears redaction explicitly when the cached endpoint was stale and the server still redacts', async () => {
    const updateEndpoint = jest
      .spyOn(GatewayApi, 'updateEndpoint')
      .mockResolvedValueOnce({ endpoint: { endpoint_id: 'ep-1', usage_tracking: true, exclude_content: true } } as any)
      .mockResolvedValueOnce({
        endpoint: { endpoint_id: 'ep-1', usage_tracking: true, exclude_content: false },
      } as any);
    const { queryClient, result } = setup();
    // Cached as not redacting, but another client has since enabled redaction
    queryClient.setQueryData(GatewayQueryKeys.endpoint('ep-1'), {
      endpoint: { endpoint_id: 'ep-1', usage_tracking: false, exclude_content: false },
    });
    jest.spyOn(queryClient, 'invalidateQueries').mockResolvedValue();

    await act(() => result.current.mutateAsync('full'));

    expect(updateEndpoint.mock.calls.map(([request]) => request)).toEqual([
      { endpoint_id: 'ep-1', usage_tracking: true },
      { endpoint_id: 'ep-1', usage_tracking: true, exclude_content: false },
    ]);
    expect(queryClient.getQueryData<any>(GatewayQueryKeys.endpoint('ep-1')).endpoint.exclude_content).toBe(false);
  });

  test('stays loading until the update returns the saved endpoint', async () => {
    let finishUpdate!: (response: UpdateEndpointResponse) => void;
    jest.spyOn(GatewayApi, 'updateEndpoint').mockReturnValue(
      new Promise<UpdateEndpointResponse>((resolve) => {
        finishUpdate = resolve;
      }),
    );
    const { queryClient, result } = setup();

    let mutation: Promise<unknown> = Promise.resolve();
    act(() => {
      mutation = result.current.mutateAsync('full');
    });
    await waitFor(() => expect(result.current.isLoading).toBe(true));
    expect(queryClient.getQueryData(GatewayQueryKeys.endpoint('ep-1'))).toBeUndefined();

    await act(async () => {
      finishUpdate(endpointResponse);
      await mutation;
    });
    await waitFor(() => expect(result.current.isLoading).toBe(false));
    expect(queryClient.getQueryData(GatewayQueryKeys.endpoint('ep-1'))).toEqual(endpointResponse);
  });

  test('is tracked per endpoint with a mutation key', () => {
    const { queryClient, result } = setup();
    jest.spyOn(GatewayApi, 'updateEndpoint').mockReturnValue(new Promise(() => {}));
    act(() => {
      result.current.mutate('off');
    });
    expect(queryClient.isMutating({ mutationKey: GatewayQueryKeys.endpointTracingModeUpdate('ep-1') })).toBe(1);
    expect(queryClient.isMutating({ mutationKey: GatewayQueryKeys.endpointTracingModeUpdate('ep-2') })).toBe(0);
  });

  test('reports a failure without waiting for the refetch', async () => {
    jest.spyOn(GatewayApi, 'updateEndpoint').mockRejectedValue(new Error('boom'));
    const { queryClient, result } = setup();
    // A refetch that never completes must not keep the failed mode on screen
    const invalidateQueries = jest.spyOn(queryClient, 'invalidateQueries').mockReturnValue(new Promise<void>(() => {}));

    await act(async () => {
      await expect(result.current.mutateAsync('off')).rejects.toThrow('boom');
    });

    await waitFor(() => expect(result.current.isError).toBe(true));
    expect(result.current.isLoading).toBe(false);
    expect(invalidateQueries).toHaveBeenCalledWith(GatewayQueryKeys.endpoint('ep-1'));
    // Nothing changed on the server, so the endpoints list isn't refetched
    expect(invalidateQueries).not.toHaveBeenCalledWith(GatewayQueryKeys.endpoints);
  });
});

describe('useEndpointTracingModeUpdates', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  const renderUpdates = (queryClient: QueryClient) =>
    renderHook(() => useEndpointTracingModeUpdates('ep-1'), {
      wrapper: ({ children }: { children: React.ReactNode }) => (
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      ),
    });

  test('keeps only the latest finished update, without expiring it', async () => {
    jest
      .spyOn(GatewayApi, 'updateEndpoint')
      .mockRejectedValueOnce(new Error('first'))
      .mockResolvedValueOnce(endpointResponse);
    const queryClient = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
    jest.spyOn(queryClient, 'invalidateQueries').mockResolvedValue();
    const { result } = renderUpdates(queryClient);
    const mutationKey = GatewayQueryKeys.endpointTracingModeUpdate('ep-1');

    await act(() => result.current.updateTracingMode('off').catch(() => {}));
    const [failed] = queryClient.getMutationCache().findAll({ mutationKey });
    expect(failed.options.cacheTime).toBe(Infinity);
    await waitFor(() => expect(result.current.error?.message).toBe('first'));

    await act(() => result.current.updateTracingMode('full'));
    expect(queryClient.getMutationCache().findAll({ mutationKey })).toHaveLength(1);
    await waitFor(() => expect(result.current.error).toBeNull());
  });

  test('reports a running update, its mode, and its error to a newly mounted page', async () => {
    let failUpdate: (error: Error) => void = () => {};
    jest
      .spyOn(GatewayApi, 'updateEndpoint')
      .mockReturnValue(new Promise((_resolve, reject) => (failUpdate = reject)) as any);
    const queryClient = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
    jest.spyOn(queryClient, 'invalidateQueries').mockResolvedValue();
    const first = renderUpdates(queryClient);
    act(() => {
      first.result.current.updateTracingMode('off').catch(() => {});
    });
    await waitFor(() => expect(first.result.current.isUpdating).toBe(true));
    // The page is remounted, e.g. after navigating away from the endpoint and back
    first.unmount();
    const second = renderUpdates(queryClient);

    expect(second.result.current.isUpdating).toBe(true);
    expect(second.result.current.isUpdatingNow()).toBe(true);
    expect(second.result.current.pendingMode).toBe('off');

    await act(async () => {
      failUpdate(new Error('rejected'));
    });
    await waitFor(() => expect(second.result.current.isUpdating).toBe(false));
    expect(second.result.current.pendingMode).toBeUndefined();
    expect(second.result.current.error?.message).toBe('rejected');
  });
});
