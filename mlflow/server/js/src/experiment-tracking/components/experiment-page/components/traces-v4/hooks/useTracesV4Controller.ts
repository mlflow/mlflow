import { useEffect, useMemo } from 'react';
import { SESSION_ID_METADATA_KEY, type ModelTraceSearchLocation } from '@databricks/web-shared/model-trace-explorer';
import { useBulkTraceSelection } from '@databricks/web-shared/traces-table';
import { useTracesV4Search, type UseTracesV4SearchResult } from './useTracesV4Search';
import { useTracesV4TraceCount } from './useTracesV4TraceCount';
import { isExactTraceIdSearch } from '../utils/buildTracesV4SearchParams';

export { GROUPED_TRACES_LIMIT } from './useTracesV4Search';

interface UseTracesV4ControllerParams {
  experimentId: string;
}

export interface UseTracesV4ControllerResult extends UseTracesV4SearchResult {
  /**
   * "{n} of {total}" footer count — current page rows out of the experiment total, plus the page's
   * sessions out of the session total when grouped by session.
   */
  traceCount: ReturnType<typeof useTracesV4TraceCount>;
  bulk: ReturnType<typeof useBulkTraceSelection>;
}

/**
 * Orchestrates the traces-v4 data layer: the shared search (URL state, the paginated server query + token
 * cache, column persistence, debounced search, and the filter model) plus the experiment's trace count and
 * bulk selection. Owned here (not in the page component) so the data lifecycle has a single testable seam
 * and the page stays a thin render layer.
 */
export const useTracesV4Controller = ({ experimentId }: UseTracesV4ControllerParams): UseTracesV4ControllerResult => {
  // OSS traces live under an MLflow experiment (the `SearchTracesV3` handler reads only
  // `location.mlflow_experiment.experiment_id` and ignores UC-schema locations), so we always
  // search the experiment location. The Databricks build instead searches a UC schema.
  const locations = useMemo<ModelTraceSearchLocation[]>(
    () => [{ type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: experimentId } }],
    [experimentId],
  );

  const search = useTracesV4Search({ persistenceKey: experimentId, scope: { locations } });
  const { url, page, filterModel, timeRange, isGroupedBySession, isResultsPending } = search;

  // Grouped mode also counts the page's distinct sessions (standalone traces carry no session, so they
  // aren't counted), matching the `session_count` metric used for the session total.
  const pageSessionCount = useMemo(
    () =>
      isGroupedBySession
        ? new Set(page.traces.map((trace) => trace.trace_metadata?.[SESSION_ID_METADATA_KEY]).filter(Boolean)).size
        : undefined,
    [isGroupedBySession, page.traces],
  );
  const traceCount = useTracesV4TraceCount(experimentId, page.traces.length, timeRange, {
    isExactTraceIdSearch: isExactTraceIdSearch(url.search),
    // The page's row count is the exact-id result only once the row query has settled on the current
    // filter. `isPreviousData` covers the tick where `url.search` has committed the trace-id but the
    // row query is still serving the prior page's rows and hasn't flipped `isFetching` yet.
    isResultLoading: page.isLoading || isResultsPending,
    pageSessionCount,
  });

  const bulk = useBulkTraceSelection(page.traces);

  // Clear selection when the filter set changes (search / time / filter model / sort). Selected
  // traces that no longer match wouldn't be meaningfully selectable, and a stale carry-over would
  // invite accidental deletion. Selection intentionally persists across pagination and page-size.
  const { clear: clearBulk } = bulk;
  useEffect(() => {
    clearBulk();
  }, [url.search, url.sort, url.dir, filterModel, url.tagFilters, timeRange.startTime, timeRange.endTime, clearBulk]);

  return { ...search, traceCount, bulk };
};
