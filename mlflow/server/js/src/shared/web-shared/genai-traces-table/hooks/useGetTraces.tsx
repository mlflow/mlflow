import { compact, isNil } from 'lodash';
import { useCallback, useEffect, useRef, useState } from 'react';

import { isV3ModelTraceInfo } from '../../model-trace-explorer/ModelTraceExplorer.utils';
import type { ModelTrace } from '../../model-trace-explorer/ModelTrace.types';
import { useArrayMemo } from '../../model-trace-explorer/hooks/useArrayMemo';
import { useQueries, useQueryClient, type QueryClient } from '../../query-client/queryClient';

export type GetTraceFunction = (traceId?: string, traceInfo?: ModelTrace['info']) => Promise<ModelTrace | undefined>;

const QUERY_KEY = 'getTrace';

export interface UseGetTracesOptions {
  maxConcurrentFetches?: number;
}

// unfortunately the util from model-trace-explorer
// requires the whole trace object, not just the info
function getModelTraceId(traceInfo: ModelTrace['info']): string {
  return isV3ModelTraceInfo(traceInfo) ? traceInfo.trace_id : (traceInfo.request_id ?? '');
}

const getFetchWindow = (queryClient: QueryClient, traceIds: string[], maxConcurrentFetches: number) => {
  const fetchWindow = new Set<string>();
  const states = traceIds.map((traceId) => queryClient.getQueryState([QUERY_KEY, traceId]));
  traceIds.forEach((traceId, index) => {
    if (states[index]?.fetchStatus === 'fetching') {
      fetchWindow.add(traceId);
    }
  });
  traceIds.forEach((traceId, index) => {
    const state = states[index];
    if (fetchWindow.size < maxConcurrentFetches && (!state || state.status === 'loading' || state.isInvalidated)) {
      fetchWindow.add(traceId);
    }
  });
  return fetchWindow;
};

export function useGetTraces(
  getTrace?: GetTraceFunction,
  traceInfos?: ModelTrace['info'][],
  options?: UseGetTracesOptions,
) {
  const queryClient = useQueryClient();
  const maxConcurrentFetches = options?.maxConcurrentFetches;
  const traceIds = useArrayMemo((traceInfos ?? []).map(getModelTraceId));
  const fetchWindow =
    maxConcurrentFetches === undefined ? undefined : getFetchWindow(queryClient, traceIds, maxConcurrentFetches);
  const [, setInvalidationCount] = useState(0);
  const isWindowed = maxConcurrentFetches !== undefined;
  const initializedTraceIds = useRef(new Set<string>());
  useEffect(() => {
    if (!isWindowed) {
      return undefined;
    }
    return queryClient.getQueryCache().subscribe((event) => {
      if (event.type === 'updated' && event.action.type === 'invalidate' && event.query.queryKey[0] === QUERY_KEY) {
        setInvalidationCount((count) => count + 1);
      }
    });
  }, [isWindowed, queryClient]);
  useEffect(() => {
    if (!isWindowed) {
      return;
    }
    traceIds.forEach((traceId) => {
      if (initializedTraceIds.current.has(traceId)) {
        return;
      }
      initializedTraceIds.current.add(traceId);
      const state = queryClient.getQueryState([QUERY_KEY, traceId]);
      if (state && state.status !== 'loading') {
        queryClient.invalidateQueries({ queryKey: [QUERY_KEY, traceId], exact: true, refetchType: 'none' });
      }
    });
  }, [isWindowed, queryClient, traceIds]);

  const queries = useQueries({
    queries: (traceInfos ?? []).map((traceInfo, index) => {
      const traceId = traceIds[index];

      return {
        queryKey: [QUERY_KEY, traceId],
        queryFn: async () => {
          return getTrace?.(traceId, traceInfo);
        },
        enabled: !isNil(getTrace) && Boolean(traceId) && (!fetchWindow || fetchWindow.has(traceId)),
        refetchOnWindowFocus: false,
        retry: 1,
        keepPreviousData: true,
      };
    }),
  });

  const data = useArrayMemo(compact(queries.map((query) => query.data)));
  const isLoading = queries.some((query) => query.isLoading);
  const error = queries.find((query) => query.error)?.error;
  const pendingTraceIds = useArrayMemo(
    traceIds.filter((_, index) => queries[index]?.data === undefined && !queries[index]?.error),
  );
  const invalidateSingleTraceQuery = useCallback(
    (traceId?: string) => {
      queryClient.invalidateQueries({ queryKey: [QUERY_KEY, traceId] });
    },
    [queryClient],
  );

  return {
    data,
    isLoading,
    error,
    pendingTraceIds,
    invalidateSingleTraceQuery,
  };
}
