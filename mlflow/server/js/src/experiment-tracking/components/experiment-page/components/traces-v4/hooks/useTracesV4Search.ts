import { useCallback, useEffect, useMemo, useState } from 'react';
import { shouldEnableSessionGrouping } from '@databricks/web-shared/genai-traces-table';
import {
  SESSION_ID_METADATA_KEY,
  type ModelTraceInfoV3,
  type ModelTraceSearchLocation,
} from '@databricks/web-shared/model-trace-explorer';
import {
  EMPTY_FILTER_MODEL,
  countActiveFilters,
  useTracesPageQuery,
  useTraceTokenCache,
  type TraceFilterModel,
  type TracesQueryIdentity,
} from '@databricks/web-shared/traces-table';
import { useServerInfo } from '@mlflow/mlflow/src/experiment-tracking/hooks/useServerInfo';
// Reuse the generic (branding-free) datasets-v2 helpers.
import { useDebouncedSearchInput } from './useDebouncedSearchInput';
import { useTracesV4CustomColumns, type TracesV4CustomColumns } from './useTracesV4CustomColumns';
import { useTracesV4UrlState } from './useTracesV4UrlState';
import { useTracesV4TimeRange } from './useTracesV4TimeRange';
import { useTracesV4Columns } from './useTracesV4Columns';
import { useTracesV4AssessmentColumns } from './useTracesV4AssessmentColumns';
import { useTracesV4ColumnSizing } from './useTracesV4ColumnSizing';
import { useTracesV4ColumnOrder } from './useTracesV4ColumnOrder';
import { useTracesV4RefreshInvalidation } from './useTracesV4RefreshInvalidation';
import { useTracesV4StalePageReset } from './useTracesV4StalePageReset';
import { useTracesV4AllTimeProbe, type TracesV4EmptyStateKind } from './useTracesV4AllTimeProbe';
import { buildFilter, buildOrderBy } from '../utils/buildTracesV4SearchParams';
import { compileFilterModel, compileTagFilters } from '../utils/filterModel';
import { useNumericAssessmentKeys } from './useNumericAssessmentKeys';
import { assessmentColumnId } from '../utils/assessmentColumns';
import { SEARCH_DEBOUNCE_MS } from '../utils/constants';

// Grouped mode fetches sessions in one page so a session isn't split across page boundaries.
// Capped at the OSS `SearchTracesV3` limit (max_results <= 500 in mlflow/server/handlers.py);
// managed allows more, but shared code must respect the stricter OSS ceiling.
export const GROUPED_TRACES_LIMIT = 500;

const NO_TRACES: ModelTraceInfoV3[] = [];

/**
 * Without `locations`, the backend searches every readable experiment of the active workspace. Only a request
 * header names the workspace, so `cacheScope` keeps each workspace's cached results apart.
 */
export type TracesV4SearchScope = { locations: ModelTraceSearchLocation[] } | { cacheScope: string | undefined };

interface UseTracesV4SearchParams {
  persistenceKey: string;
  scope: TracesV4SearchScope;
  /** ANDed in front of the user's filter. Null searches nothing, with no pending or empty state. */
  baseFilter?: string | null;
}

export interface UseTracesV4SearchResult {
  url: ReturnType<typeof useTracesV4UrlState>;
  page: ReturnType<typeof useTracesPageQuery>;
  columns: ReturnType<typeof useTracesV4Columns>;
  assessments: ReturnType<typeof useTracesV4AssessmentColumns>;
  columnSizing: ReturnType<typeof useTracesV4ColumnSizing>;
  customColumns: TracesV4CustomColumns;
  /** Mixed display order across standard + assessment columns (drag/keyboard reorder + persistence). */
  columnOrder: ReturnType<typeof useTracesV4ColumnOrder>;
  searchInput: ReturnType<typeof useDebouncedSearchInput>;
  filterModel: TraceFilterModel;
  setFilterModel: (next: TraceFilterModel) => void;
  activeFilterCount: number;
  /** ISO time range currently applied (drives the search filter + refresh label context). */
  timeRange: { startTime?: string; endTime?: string };
  timeLabel: ReturnType<typeof useTracesV4TimeRange>['timeLabel'];
  setTimeRange: ReturnType<typeof useTracesV4TimeRange>['setTimeRange'];
  emptyStateKind: TracesV4EmptyStateKind;
  /** Navigate to a page, committing any pending typed search first. */
  goToPage: (target: number) => void;
  /** Toggle a URL-persisted click-to-filter tag constraint (from a tag pill in the table). */
  onFilterByTag: (key: string, value: string) => void;
  /** Effective grouped state — the URL flag gated by the session-grouping feature flag. */
  isGroupedBySession: boolean;
  /** True while the current query is fetching or still showing a prior query's rows. */
  isResultsPending: boolean;
  flags: {
    hasActiveSearch: boolean;
    hasNoTracesInRange: boolean;
    hasNoSearchResults: boolean;
    /** An empty page reached beyond page 1 (paged past the last full page) — "No more results". */
    isEmptyPageBeyondFirst: boolean;
  };
}

/**
 * The traces-v4 search shared by the experiment Traces page and the workspace traces view: URL state, the
 * shared paginated server query + token cache, column persistence, debounced search, the filter model and
 * the empty-state flags. Compiling the filter model into a server clause string stays MLflow-side; it feeds
 * the shared `useTracesPageQuery` via `identity`.
 */
export const useTracesV4Search = ({
  persistenceKey,
  scope,
  baseFilter,
}: UseTracesV4SearchParams): UseTracesV4SearchResult => {
  const locations = 'locations' in scope ? scope.locations : null;
  const cacheScope = 'cacheScope' in scope ? scope.cacheScope : undefined;
  const isSearchEnabled = baseFilter !== null;

  const url = useTracesV4UrlState();
  const { timeRangeMs: timeRange, timeLabel, setTimeRange } = useTracesV4TimeRange(persistenceKey);

  const isGroupedBySession = shouldEnableSessionGrouping() && url.isGroupedBySession;

  const [filterModel, setFilterModel] = useState<TraceFilterModel>(EMPTY_FILTER_MODEL);

  const searchInput = useDebouncedSearchInput({
    committedValue: url.search,
    onCommit: url.setSearch,
    debounceMs: SEARCH_DEBOUNCE_MS,
    // The search box commits only on Enter (submit) and on clear, not on every keystroke.
    commitOnChange: false,
  });

  const { numericAssessmentKeys, recordTraces } = useNumericAssessmentKeys(persistenceKey);
  const { data: serverInfo } = useServerInfo();
  const sourceRegexSupported = serverInfo?.trace_search_regex_supported ?? false;
  const filter = useMemo(() => {
    const userFilter = buildFilter({
      searchQuery: url.search,
      timeRange,
      // Popover clauses and URL-backed tag clauses are ANDed together (tag filters are their own
      // URL-persisted concept, kept out of the in-memory popover model).
      extraClauses: [
        ...compileFilterModel(filterModel, numericAssessmentKeys, sourceRegexSupported),
        ...compileTagFilters(url.tagFilters),
      ],
    });
    // Put in front of the user's filter, so even a trace id search stays within the base filter.
    return baseFilter === undefined ? userFilter : [baseFilter, userFilter].filter(Boolean).join(' AND ');
  }, [baseFilter, url.search, timeRange, filterModel, url.tagFilters, numericAssessmentKeys, sourceRegexSupported]);

  const orderBy = useMemo(() => buildOrderBy(url.sort, url.dir), [url.sort, url.dir]);

  const queryPageSize = isGroupedBySession ? GROUPED_TRACES_LIMIT : url.pageSize;
  const identity = useMemo<TracesQueryIdentity>(
    () => ({ locations, filter, orderBy, pageSize: queryPageSize, cacheScope }),
    [locations, filter, orderBy, queryPageSize, cacheScope],
  );

  const tokenCache = useTraceTokenCache();

  const { setPageIndex } = url;
  const queriedPage = useTracesPageQuery({
    identity,
    pageIndex: url.pageIndex,
    tokenCache,
    // Enabled whenever there is something to search (the sync 3.0 endpoint needs no warehouse).
    // Progressive search is a Databricks-only transport (UC V2 tables), so it's left off.
    enabled: isSearchEnabled,
    onPageIndexChange: setPageIndex,
  });
  // A disabled query still serves the last search's rows (`keepPreviousData`); drop them and their pending state.
  const page = isSearchEnabled ? queriedPage : { ...queriedPage, traces: NO_TRACES };
  const isResultsPending = isSearchEnabled && (page.isFetching || page.isPreviousData);
  useEffect(() => recordTraces(page.traces), [page.traces, recordTraces]);

  useTracesV4RefreshInvalidation();

  // Commit any pending typed search before a page transition, so typing then immediately paginating
  // doesn't drop the typed value or let a late commit reset the page back to 1.
  const { submit: submitSearch } = searchInput;
  const { goToPage: pageGoToPage } = page;
  const goToPage = useCallback(
    (target: number) => {
      submitSearch();
      pageGoToPage(target);
    },
    [submitSearch, pageGoToPage],
  );

  useTracesV4StalePageReset({
    pageIndex: url.pageIndex,
    isLoading: page.isLoading,
    tokenCache,
    setPageIndex,
  });

  // Session column defaults on only when the current page carries session-tagged traces (v1-faithful).
  const hasSessionOnPage = useMemo(
    () => page.traces.some((trace) => Boolean(trace.trace_metadata?.[SESSION_ID_METADATA_KEY])),
    [page.traces],
  );
  const columns = useTracesV4Columns(persistenceKey, { hasSessionOnPage });
  const assessments = useTracesV4AssessmentColumns(persistenceKey, page.traces);
  const columnSizing = useTracesV4ColumnSizing(persistenceKey);
  const customColumns = useTracesV4CustomColumns(
    page.traces,
    columns.dynamicVisibilityById,
    columns.setDynamicVisibility,
  );

  // The reorderable order spans the standard columns (their persisted order) and the page's known
  // assessment columns. Kept separate from visibility so reordering never resets a column's on/off.
  const assessmentColumnIds = useMemo(
    () => assessments.candidateNames.map(assessmentColumnId),
    [assessments.candidateNames],
  );
  const columnOrder = useTracesV4ColumnOrder(persistenceKey, columns.columnOrder, assessmentColumnIds);

  // Tag filters count toward the active-filter total alongside the popover clauses, so the empty-state
  // logic distinguishes "no traces at all" from "filters matched nothing" when only a tag is applied.
  const activeFilterCount = countActiveFilters(filterModel) + url.tagFilters.length;
  const hasActiveSearch = url.search.trim().length > 0;
  const hasActiveFilters = hasActiveSearch || activeFilterCount > 0;
  const isSettled = !page.isLoading && !isResultsPending;
  const hasNoResults = isSearchEnabled && isSettled && page.traces.length === 0;
  // An empty result on a page past the first means the user paged one step beyond the last full page
  // (a cursor API can't know page N+1 is empty until it asks). This is distinct from "no traces at
  // all" / "no filter match" — it keeps the pagination bar so the user can step back — so it takes
  // precedence: the initial-empty states are gated to page 1.
  const isEmptyPageBeyondFirst = hasNoResults && url.pageIndex > 1;
  const hasNoTracesInRange = hasNoResults && !hasActiveFilters && !isEmptyPageBeyondFirst;
  const hasNoSearchResults = hasNoResults && hasActiveFilters && !isEmptyPageBeyondFirst;

  // Only check outside the selected time window after an otherwise unfiltered first page is empty. The
  // probe keeps the base filter, to tell a base filter that matches nothing from traces hidden by the range.
  const shouldProbeAllTime = hasNoTracesInRange && timeLabel !== 'ALL' && !page.error;
  const allTimeIdentity = useMemo<TracesQueryIdentity>(
    () => ({ locations, filter: baseFilter ?? undefined, orderBy: ['timestamp DESC'], pageSize: 1, cacheScope }),
    [locations, baseFilter, cacheScope],
  );
  const emptyStateKind = useTracesV4AllTimeProbe({ identity: allTimeIdentity, enabled: shouldProbeAllTime });

  return {
    url,
    page,
    columns,
    assessments,
    columnSizing,
    customColumns,
    columnOrder,
    searchInput,
    filterModel,
    setFilterModel,
    activeFilterCount,
    timeRange,
    timeLabel,
    setTimeRange,
    emptyStateKind,
    goToPage,
    onFilterByTag: url.addTagFilter,
    isGroupedBySession,
    isResultsPending,
    flags: { hasActiveSearch, hasNoTracesInRange, hasNoSearchResults, isEmptyPageBeyondFirst },
  };
};
