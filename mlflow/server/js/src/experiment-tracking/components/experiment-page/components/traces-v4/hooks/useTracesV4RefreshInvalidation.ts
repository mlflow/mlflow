import { useEffect, useRef } from 'react';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { SEARCH_MLFLOW_TRACES_QUERY_KEY } from '@databricks/web-shared/genai-traces-table';
import { useMonitoringConfig } from '@mlflow/mlflow/src/experiment-tracking/hooks/useMonitoringConfig';

/**
 * Reload button → `monitoringConfig.refresh()` bumps `lastRefreshTime`. For a *relative* range that
 * also moves the time bounds (so the query key changes and refetches on its own), but a *custom*
 * fixed range's bounds are identity-stable — its query key doesn't change, so nothing would refetch.
 * Invalidate the row query on every refresh so the reload always refetches (and, via `isFetching`,
 * shows the skeleton) regardless of range kind. Skip the initial mount so first load isn't
 * double-fetched.
 */
export const useTracesV4RefreshInvalidation = (): void => {
  const queryClient = useQueryClient();
  const { lastRefreshTime } = useMonitoringConfig();
  const initialRefreshTimeRef = useRef(lastRefreshTime);
  useEffect(() => {
    if (lastRefreshTime === initialRefreshTimeRef.current) {
      return;
    }
    void queryClient.invalidateQueries({ queryKey: [SEARCH_MLFLOW_TRACES_QUERY_KEY] });
  }, [lastRefreshTime, queryClient]);
};
