import { useCallback, useMemo } from 'react';
import { type Query, type QueryClient, useQuery } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { getTrace as getTraceV3 } from '@mlflow/mlflow/src/experiment-tracking/utils/TraceUtils';
import {
  shouldUseTracesV4API,
  useFetchTraceV4LazyQuery,
  createTraceLocationForDestinationPath,
} from '@databricks/web-shared/genai-traces-table';
import {
  parseV4TraceId,
  isV4TraceId,
  type ModelTrace,
  type ModelTraceInfoV3,
  type ModelTraceSpanV3,
} from '@databricks/web-shared/model-trace-explorer';
import { getTraceSpanOutline } from '@databricks/web-shared/model-trace-explorer/api';

export const DRAWER_TRACE_OUTLINE_QUERY_KEY = 'traceSpanOutline';
const MAX_CACHED_TRACE_CHARS = 64 * 1024 * 1024;
const TRACE_STALE_TIME = 5 * 60 * 1000;
const TRACE_CACHE_TIME = 10 * 60 * 1000;
type DrawerTraceData = ModelTrace['data'] | ModelTraceSpanV3[];
const traceStringChars = new WeakMap<DrawerTraceData, number>();
const traceAccessOrder = new WeakMap<Query, number>();
let nextTraceAccessOrder = 0;

// Shared getTrace hooks use two-part keys; the drawer's warehouse slot makes its key exactly three parts.
const isDrawerTraceQuery = ({ queryKey }: Pick<Query, 'queryKey'>): boolean =>
  (queryKey.length === 3 && queryKey[0] === 'getTrace') || queryKey[0] === DRAWER_TRACE_OUTLINE_QUERY_KEY;

const getDrawerTraceQueries = (queryClient: QueryClient): Query[] =>
  queryClient.getQueryCache().findAll({ predicate: isDrawerTraceQuery });

const countTraceStringChars = (data: DrawerTraceData): number => {
  const cached = traceStringChars.get(data);
  if (cached !== undefined) return cached;
  let chars = 0;
  const values: unknown[] = [data];
  while (values.length > 0 && chars <= MAX_CACHED_TRACE_CHARS) {
    const value = values.pop();
    if (typeof value === 'string') {
      chars += value.length;
    } else if (Array.isArray(value)) {
      for (const item of value) values.push(item);
    } else if (value && typeof value === 'object') {
      for (const item of Object.values(value)) values.push(item);
    }
  }
  traceStringChars.set(data, chars);
  return chars;
};

export const pruneTraceCache = (queryClient: QueryClient): void => {
  const traces = getDrawerTraceQueries(queryClient).flatMap((query) => {
    const trace = query.state.data as ModelTrace | ModelTraceSpanV3[] | undefined;
    const data = Array.isArray(trace) ? trace : trace?.data;
    return data
      ? [
          {
            queryKey: query.queryKey,
            chars: countTraceStringChars(data),
            complete: !Array.isArray(data),
            accessOrder: traceAccessOrder.get(query) ?? 0,
            updatedAt: query.state.dataUpdatedAt,
            active: query.getObserversCount() > 0,
          },
        ]
      : [];
  });
  const cachedTraces = traces
    .filter((trace) => !trace.active)
    .sort(
      (left, right) =>
        Number(left.complete) - Number(right.complete) ||
        left.accessOrder - right.accessOrder ||
        left.updatedAt - right.updatedAt,
    );
  // Active traces count toward the budget but cannot be removed, so discard inactive payloads around them first.
  let totalChars = traces.reduce((total, trace) => total + trace.chars, 0);
  while (totalChars > MAX_CACHED_TRACE_CHARS) {
    const oldest = cachedTraces.shift();
    if (!oldest) break;
    queryClient.removeQueries({ queryKey: oldest.queryKey, exact: true });
    totalChars -= oldest.chars;
  }
};

export const subscribeToTraceCachePruning = (queryClient: QueryClient): (() => void) => {
  for (const query of getDrawerTraceQueries(queryClient).sort(
    (left, right) => left.state.dataUpdatedAt - right.state.dataUpdatedAt,
  )) {
    if (!traceAccessOrder.has(query)) traceAccessOrder.set(query, ++nextTraceAccessOrder);
  }

  const unsubscribe = queryClient.getQueryCache().subscribe((event) => {
    if (!isDrawerTraceQuery(event.query)) return;

    if (event.type === 'observerAdded' || event.type === 'observerRemoved') {
      traceAccessOrder.set(event.query, ++nextTraceAccessOrder);
    } else if (event.type === 'updated' && event.action.type === 'success') {
      if (!traceAccessOrder.has(event.query)) traceAccessOrder.set(event.query, ++nextTraceAccessOrder);
      pruneTraceCache(queryClient);
    }
  });
  return () => {
    unsubscribe();
    pruneTraceCache(queryClient);
  };
};

export function useGetTraceOutline(traceId: string | undefined, enabled: boolean) {
  const result = useQuery({
    queryKey: [DRAWER_TRACE_OUTLINE_QUERY_KEY, traceId],
    queryFn: ({ signal }) => getTraceSpanOutline(traceId ?? '', signal),
    enabled,
    staleTime: TRACE_STALE_TIME,
    cacheTime: TRACE_CACHE_TIME,
    refetchOnWindowFocus: false,
    retry: false,
  });
  // Wait for a fresh outline when a stale or invalidated entry is being refreshed.
  return { spans: result.isFetching || result.isError ? undefined : result.data, failed: result.isError };
}

/**
 * Fetches a single trace's body for the V4 drawer. Parses the `trace:/…` long id itself, so it also
 * serves deep-links whose row isn't on the current page. `shouldUseTracesV4API()` is `false` in OSS,
 * so this always resolves via the V3 tracking-store path (`getTraceV3`); the V4-API branch is kept
 * so a future backend can enable it without a code change.
 *
 * Inlined in the V4 dir because OSS has no shared/app-tree equivalent; the V4 drawer is its only
 * consumer here.
 */
export const getDrawerTraceQueryKey = (traceId: string, warehouseId?: string) =>
  ['getTrace', traceId, warehouseId] as const;

export function useGetTrace(
  traceId: string,
  selectedSqlWarehouseId?: string,
  rowTraceInfo?: ModelTraceInfoV3,
  fetchFullTrace = true,
) {
  // V4 format is "trace:/catalog.schema/trace_id"; V3 is the bare id.
  const parsedTrace = useMemo(() => {
    if (!traceId) return null;
    if (isV4TraceId(traceId)) {
      return parseV4TraceId(traceId);
    }
    return { trace_id: traceId, trace_location: null };
  }, [traceId]);

  // OSS's `useFetchTraceV4LazyQuery` takes no params (the `selectedSqlWarehouseId` arg is
  // Databricks-only). The V4-API branch below is unreachable in OSS (`shouldUseTracesV4API()` is
  // false), so this is only ever constructed, not called.
  const getTraceV4 = useFetchTraceV4LazyQuery(undefined as never);

  const fetchTrace = useCallback(
    async ({ signal }: { signal?: AbortSignal }): Promise<ModelTrace | undefined> => {
      if (!parsedTrace) return undefined;

      if (shouldUseTracesV4API() && parsedTrace.trace_location && selectedSqlWarehouseId) {
        const location = createTraceLocationForDestinationPath(parsedTrace.trace_location);
        // Spread `rowTraceInfo` first so the parsed id and recomputed location win; the row contributes
        // only timing (`request_time`/`execution_duration`), which `getTraceV4` uses to derive time hints.
        return getTraceV4({ ...rowTraceInfo, ...parsedTrace, trace_location: location } as ModelTraceInfoV3);
      }

      // Forward the row's trace info so OSS's `getTrace` can read its spans-location tag and take the
      // tracking-store `get-trace` path (rather than falling through to the artifact route).
      // Only the drawer consumes payloads as parsed JSON; evaluation callers retain raw strings.
      return getTraceV3(parsedTrace.trace_id, rowTraceInfo, selectedSqlWarehouseId, { signal, compactPayloads: true });
    },
    [parsedTrace, getTraceV4, selectedSqlWarehouseId, rowTraceInfo],
  );

  const enabled = Boolean(traceId) && fetchFullTrace;
  const result = useQuery({
    queryKey: getDrawerTraceQueryKey(traceId, selectedSqlWarehouseId),
    queryFn: fetchTrace,
    enabled,
    staleTime: TRACE_STALE_TIME,
    cacheTime: TRACE_CACHE_TIME,
    retry: 3,
    refetchOnWindowFocus: false,
  });

  return {
    ...result,
    // Re-derive isLoading with the enabled guard so a disabled query doesn't report a misleading load.
    isLoading: result.isLoading && enabled,
  };
}
