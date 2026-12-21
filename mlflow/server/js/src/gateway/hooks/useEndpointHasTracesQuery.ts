import { useQuery, useQueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { createTraceLocationForExperiment, searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';

// The server rejects renaming an endpoint once any trace carries this metadata for it.
const GATEWAY_ENDPOINT_ID_METADATA_KEY = 'mlflow.gateway.endpointId';

/**
 * Whether the endpoint has logged traces in its current experiment, so the UI can disable
 * renaming up front. The server check also covers traces left in a previous experiment.
 */
export const useEndpointHasTracesQuery = (endpointId: string | undefined, experimentId: string | undefined) => {
  const queryClient = useQueryClient();
  const queryKey = ['gateway_endpoint_has_traces', endpointId, experimentId] as const;
  const query = useQuery(queryKey, {
    queryFn: async ({ signal }) => {
      const traces = await searchMlflowTracesQueryFn({
        signal,
        locations: [createTraceLocationForExperiment(experimentId ?? '')],
        filter: `metadata.\`${GATEWAY_ENDPOINT_ID_METADATA_KEY}\` = '${endpointId}'`,
        pageSize: 1,
        limit: 1,
      });
      return traces.length > 0;
    },
    enabled: Boolean(endpointId && experimentId),
    retry: false,
  });

  return {
    ...query,
    refetch: async () => {
      if (!endpointId || !experimentId) return;
      // A normal refetch can reuse an initial request that started before the refresh.
      await queryClient.cancelQueries({ queryKey, exact: true });
      return query.refetch();
    },
  };
};
