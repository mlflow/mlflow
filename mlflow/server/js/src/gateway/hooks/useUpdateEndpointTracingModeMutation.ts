import { useCallback, useMemo } from 'react';
import { useIsMutating, useMutation, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { GatewayApi } from '../api';
import type { GetEndpointResponse, UpdateEndpointResponse } from '../types';
import { getUsageTrackingFlags, type UsageTrackingMode } from '../utils/gatewayUtils';
import { GatewayQueryKeys } from './queryKeys';

/**
 * Saves an endpoint's tracing mode on its own. While it is loading, `variables` holds the
 * mode being saved, so callers can show it before the server confirms. On success the
 * returned endpoint goes straight into the endpoint query; on failure the stored mode shows
 * again right away and the endpoint is refetched. Updates use a per-endpoint mutation key,
 * so `useIsMutating` can tell whether one is still running for an endpoint.
 */
export const useUpdateEndpointTracingModeMutation = (endpointId: string) => {
  const queryClient = useQueryClient();
  const endpointKey = GatewayQueryKeys.endpoint(endpointId);

  const mutationKey = GatewayQueryKeys.endpointTracingModeUpdate(endpointId);

  return useMutation({
    mutationKey,
    // Kept rather than garbage-collected, so a failure stays visible (see
    // useEndpointTracingModeUpdates) even after the page that started it unmounted; onMutate
    // drops the earlier finished ones, so at most the latest is kept per endpoint.
    cacheTime: Infinity,
    onMutate: () => {
      const mutationCache = queryClient.getMutationCache();
      mutationCache.findAll({ mutationKey, fetching: false }).forEach((mutation) => mutationCache.remove(mutation));
    },
    mutationFn: async (mode: UsageTrackingMode) => {
      const { usageTracking, excludeContent } = getUsageTrackingFlags(mode);
      // exclude_content is only sent when it changes something, so the modes other than
      // redacting keep working against tracking stores without the parameter: always when
      // redacting, never for 'off' (disabling tracking clears it on the server), and for
      // 'full' unless the endpoint is known not to redact.
      const stored = queryClient.getQueryData<GetEndpointResponse>(endpointKey)?.endpoint;
      const sendExcludeContent = excludeContent || (usageTracking && stored?.exclude_content !== false);
      const response = await GatewayApi.updateEndpoint({
        endpoint_id: endpointId,
        usage_tracking: usageTracking,
        ...(sendExcludeContent && { exclude_content: excludeContent }),
      });
      if (usageTracking && !excludeContent && !sendExcludeContent && response?.endpoint?.exclude_content) {
        // The cached endpoint was stale and the server still redacts: clear it explicitly.
        return GatewayApi.updateEndpoint({ endpoint_id: endpointId, usage_tracking: true, exclude_content: false });
      }
      return response;
    },
    onSuccess: async (response: UpdateEndpointResponse) => {
      queryClient.invalidateQueries(GatewayQueryKeys.endpoints);
      if (response?.endpoint) {
        // A fetch of the endpoint still in flight (e.g. on window focus) may predate the
        // update, and would overwrite the saved mode with the old one when it resolves.
        await queryClient.cancelQueries(endpointKey);
        queryClient.setQueryData<GetEndpointResponse>(endpointKey, { endpoint: response.endpoint });
      }
    },
    onSettled: (response: UpdateEndpointResponse | undefined, error: unknown) => {
      if (error) {
        // The stored mode shows again; refetch in case the server state changed meanwhile.
        queryClient.invalidateQueries(endpointKey);
        return undefined;
      }
      // Without the endpoint in the response, stay loading (showing the saved mode) until the
      // refetch has it, instead of flicking back to the old mode.
      return response?.endpoint ? undefined : queryClient.invalidateQueries(endpointKey);
    },
  });
};

/**
 * An endpoint's tracing-mode updates: starts them, and reports whether one is running, the
 * mode it saves, and the latest one's error. The state is read from the mutation cache rather
 * than from this hook's mutation observer, so it survives the page remounting (e.g. after
 * navigating away from the endpoint and back while an update still runs).
 */
export const useEndpointTracingModeUpdates = (endpointId: string) => {
  const queryClient = useQueryClient();
  const { mutateAsync: updateTracingMode } = useUpdateEndpointTracingModeMutation(endpointId);
  const mutationKey = useMemo(() => GatewayQueryKeys.endpointTracingModeUpdate(endpointId), [endpointId]);
  // Re-renders whenever an update starts or finishes, which is when the values below change.
  const isUpdating = useIsMutating({ mutationKey }) > 0;
  const updates = queryClient.getMutationCache().findAll({ mutationKey });
  const latest = updates[updates.length - 1];
  // Checked on the client rather than through `isUpdating`, which only updates on the next
  // render, so it also catches a second change made before then.
  const isUpdatingNow = useCallback(() => queryClient.isMutating({ mutationKey }) > 0, [queryClient, mutationKey]);
  return {
    updateTracingMode,
    isUpdating,
    isUpdatingNow,
    pendingMode: isUpdating ? (latest?.state.variables as UsageTrackingMode | undefined) : undefined,
    error: !isUpdating && latest?.state.status === 'error' ? (latest.state.error as Error) : null,
  };
};
