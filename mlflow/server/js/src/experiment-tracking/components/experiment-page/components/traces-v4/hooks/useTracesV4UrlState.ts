import { useCallback, useMemo } from 'react';
import { SPAN_ID_PARAM, useTracesV4SearchParams } from './useTracesV4SearchParams';
import { END_TIME_PARAM, START_TIME_LABEL_PARAM, START_TIME_PARAM } from './useTracesV4TimeRange';
import {
  TRACE_DRAWER_SESSION_ID_QUERY_PARAM,
  TRACE_DRAWER_VIEW_MODE_QUERY_PARAM,
} from '@mlflow/mlflow/src/experiment-tracking/constants';
import { shouldEnableNewEvalRunsUi } from '@mlflow/mlflow/src/common/utils/FeatureUtils';
// Reuse the generic (branding-free) number-search-param helper from datasets-v2.
import { useNumberSearchParam } from '@mlflow/mlflow/src/experiment-tracking/pages/experiment-evaluation-datasets-v2/hooks/useNumberSearchParam';
import {
  DEFAULT_PAGE_SIZE,
  DEFAULT_SORT_COLUMN,
  DEFAULT_SORT_DIR,
  PAGE_SIZE_OPTIONS,
  isSortableTraceColumn,
  type PageSize,
  type SortDirection,
  type TraceColumnId,
} from '@databricks/web-shared/traces-table';

const Q_PARAM = 'q';
export const PAGE_PARAM = 'page';
const PAGE_SIZE_PARAM = 'pageSize';
const SORT_PARAM = 'sort';
const DIR_PARAM = 'dir';
export const TRACE_ID_PARAM = 'traceId';
export const BASELINE_TRACE_ID_PARAM = 'baselineTraceId';
export const CANDIDATE_TRACE_ID_PARAM = 'candidateTraceId';
export const PAIRWISE_REVIEW_MODE_PARAM = 'pairwiseReview';
// v3 (and several still-live producers: the `/traces/:traceId` redirect, the issue-detection trace
// picker, regression test-case links) open a trace by writing `?selectedEvaluationId=`. v4 reads
// `traceId`, so honor the legacy param as a fallback and normalize it away on the next write.
const LEGACY_TRACE_ID_PARAM = 'selectedEvaluationId';
// Repeatable param (like v3's `filter`): each value is `encodeURIComponent(key)=encodeURIComponent(value)`.
const TAG_PARAM = 'tag';
// Present only when grouping is on; the single `session` value leaves room for other groupings later.
const GROUP_BY_PARAM = 'groupBy';
const SESSION_GROUP_BY_VALUE = 'session';

export const TRACES_V4_URL_PARAMS: readonly string[] = [
  Q_PARAM,
  PAGE_PARAM,
  PAGE_SIZE_PARAM,
  SORT_PARAM,
  DIR_PARAM,
  TAG_PARAM,
  GROUP_BY_PARAM,
  START_TIME_LABEL_PARAM,
  START_TIME_PARAM,
  END_TIME_PARAM,
  TRACE_ID_PARAM,
  LEGACY_TRACE_ID_PARAM,
  SPAN_ID_PARAM,
  BASELINE_TRACE_ID_PARAM,
  CANDIDATE_TRACE_ID_PARAM,
  PAIRWISE_REVIEW_MODE_PARAM,
  TRACE_DRAWER_VIEW_MODE_QUERY_PARAM,
  TRACE_DRAWER_SESSION_ID_QUERY_PARAM,
];

/** A single click-to-filter tag constraint (`tags.<key> = '<value>'`), persisted in the URL. */
export interface TagFilter {
  key: string;
  value: string;
}

/** Encode a (key, value) as one `tag` param value. Component-encoded so `:`/spaces/`.`/`=` survive. */
const encodeTagFilter = ({ key, value }: TagFilter): string =>
  `${encodeURIComponent(key)}=${encodeURIComponent(value)}`;

/** Parse one `tag` param value back into a filter, or `undefined` if it has no `key=value` shape. */
const decodeTagFilter = (raw: string): TagFilter | undefined => {
  const eq = raw.indexOf('=');
  if (eq < 0) {
    return undefined;
  }
  return { key: decodeURIComponent(raw.slice(0, eq)), value: decodeURIComponent(raw.slice(eq + 1)) };
};

const sameTagFilter = (a: TagFilter, b: TagFilter): boolean => a.key === b.key && a.value === b.value;

const isSortableColumnId = (value: string | null): value is TraceColumnId =>
  value !== null && isSortableTraceColumn(value);

const PAGE_SIZE_SET = new Set<number>(PAGE_SIZE_OPTIONS);
const toValidPageSize = (raw: string | null): PageSize => {
  const parsed = raw === null ? NaN : Number.parseInt(raw, 10);
  return PAGE_SIZE_SET.has(parsed) ? (parsed as PageSize) : DEFAULT_PAGE_SIZE;
};

export interface TracesV4UrlState {
  search: string;
  setSearch: (next: string) => void;
  /** 1-based page index. */
  pageIndex: number;
  setPageIndex: (next: number) => void;
  pageSize: PageSize;
  setPageSize: (next: PageSize) => void;
  /** Active sort column. Only `start_time`/`duration` are honored; anything else → default. */
  sort: TraceColumnId;
  dir: SortDirection;
  setSort: (column: TraceColumnId, direction: SortDirection) => void;
  /** Trace id whose detail drawer is open, or undefined. */
  traceId: string | undefined;
  setTraceId: (next: string | undefined) => void;
  /** Whether traces are grouped into collapsible session rows. */
  isGroupedBySession: boolean;
  setIsGroupedBySession: (next: boolean) => void;
  /** Click-to-filter tag constraints, in URL order. */
  tagFilters: TagFilter[];
  /** Add a tag filter; toggles off if the identical (key, value) is already present. Resets `?page`. */
  addTagFilter: (key: string, value: string) => void;
  /** Replace the whole tag-filter set (deterministic; used for programmatic apply). Resets `?page`. */
  setTagFilters: (filters: TagFilter[]) => void;
  /** Remove a specific tag filter. Resets `?page`. */
  removeTagFilter: (key: string, value: string) => void;
  /** Clear all tag filters. Resets `?page`. */
  clearTagFilters: () => void;
}

/**
 * Owns the traces-v4 URL state: search query, 1-based page, page size, sort column + direction,
 * and the open trace-id.
 *
 * Any change that reframes the result set — search, sort, page size, or a tag filter — resets the
 * page back to 1. Applying a page cursor from the previous query against a re-filtered/re-sorted/
 * re-sized set would land the user on an empty or arbitrary page, so we drop `?page` on every such
 * change (mirrors `useDatasetRecordsUrlState`). Writing a default value removes its param to keep
 * URLs tidy.
 */
export const useTracesV4UrlState = (): TracesV4UrlState => {
  const [searchParams, setSearchParams] = useTracesV4SearchParams();
  const search = searchParams.get(Q_PARAM) ?? '';
  const [pageIndex, setPageIndex] = useNumberSearchParam({ key: PAGE_PARAM, defaultValue: 1, min: 1 });
  const pageSizeRaw = searchParams.get(PAGE_SIZE_PARAM);
  const sortRaw = searchParams.get(SORT_PARAM);
  const dirRaw = searchParams.get(DIR_PARAM);
  const traceId = searchParams.get(TRACE_ID_PARAM) ?? searchParams.get(LEGACY_TRACE_ID_PARAM) ?? undefined;
  const isGroupedBySession = searchParams.get(GROUP_BY_PARAM) === SESSION_GROUP_BY_VALUE;
  // getAll → the repeatable `tag` values. Memoize on the serialized params: `getAll().map().filter()`
  // returns a fresh array every render, and consumers use `tagFilters` as an effect dependency (e.g.
  // the controller's clear-selection effect). Without a stable identity that effect would re-run on
  // every render and, in this case, wipe the bulk selection the instant it's made.
  const tagParamsKey = searchParams.getAll(TAG_PARAM).join('\n');
  const tagFilters = useMemo(
    () =>
      tagParamsKey
        .split('\n')
        .filter((value) => value !== '')
        .map(decodeTagFilter)
        .filter((filter): filter is TagFilter => filter !== undefined),
    [tagParamsKey],
  );

  const pageSize = toValidPageSize(pageSizeRaw);
  const sort: TraceColumnId = isSortableColumnId(sortRaw) ? sortRaw : DEFAULT_SORT_COLUMN;
  const dir: SortDirection = dirRaw === 'asc' ? 'asc' : dirRaw === 'desc' ? 'desc' : DEFAULT_SORT_DIR;

  const setSearch = useCallback(
    (next: string) => {
      setSearchParams((params) => {
        if (next) {
          params.set(Q_PARAM, next);
        } else {
          params.delete(Q_PARAM);
        }
        params.delete(PAGE_PARAM);
        return params;
      });
    },
    [setSearchParams],
  );

  const setPageSize = useCallback(
    (next: PageSize) => {
      setSearchParams((params) => {
        if (next === DEFAULT_PAGE_SIZE) {
          params.delete(PAGE_SIZE_PARAM);
        } else {
          params.set(PAGE_SIZE_PARAM, String(next));
        }
        // Page size changes the slicing entirely — a page cursor from the old size is meaningless.
        params.delete(PAGE_PARAM);
        return params;
      });
    },
    [setSearchParams],
  );

  const setSort = useCallback(
    (column: TraceColumnId, direction: SortDirection) => {
      setSearchParams((params) => {
        if (column === DEFAULT_SORT_COLUMN && direction === DEFAULT_SORT_DIR) {
          params.delete(SORT_PARAM);
          params.delete(DIR_PARAM);
        } else {
          params.set(SORT_PARAM, column);
          params.set(DIR_PARAM, direction);
        }
        params.delete(PAGE_PARAM);
        return params;
      });
    },
    [setSearchParams],
  );

  const setTraceId = useCallback(
    (next: string | undefined) => {
      setSearchParams((params) => {
        // Always drop the legacy alias so it doesn't shadow future canonical writes or linger in the URL.
        params.delete(LEGACY_TRACE_ID_PARAM);
        params.delete('spanId');
        if (next) {
          params.set(TRACE_ID_PARAM, next);
        } else {
          params.delete(TRACE_ID_PARAM);
          // With the new eval runs UI, closing the trace also leaves a trace comparison and its pairwise
          // review. Done in this same update: a second functional update in the same tick would start
          // from the old params and restore them.
          if (shouldEnableNewEvalRunsUi()) {
            params.delete(BASELINE_TRACE_ID_PARAM);
            params.delete(CANDIDATE_TRACE_ID_PARAM);
            params.delete(PAIRWISE_REVIEW_MODE_PARAM);
          }
        }
        return params;
      });
    },
    [setSearchParams],
  );

  const setIsGroupedBySession = useCallback(
    (next: boolean) => {
      setSearchParams((params) => {
        if (next) {
          params.set(GROUP_BY_PARAM, SESSION_GROUP_BY_VALUE);
        } else {
          params.delete(GROUP_BY_PARAM);
        }
        // Grouped mode fetches one big page; a cursor from the paged view is meaningless either way.
        params.delete(PAGE_PARAM);
        return params;
      });
    },
    [setSearchParams],
  );

  // Rewrite the whole `tag` param set from a transform of the current list. Centralizes the
  // delete-all-then-re-append dance (URLSearchParams has no "replace all of key X") and the shared
  // `?page` reset that every tag-filter change needs.
  const rewriteTagFilters = useCallback(
    (transform: (current: TagFilter[]) => TagFilter[]) => {
      setSearchParams((params) => {
        const current = params
          .getAll(TAG_PARAM)
          .map(decodeTagFilter)
          .filter((filter): filter is TagFilter => filter !== undefined);
        params.delete(TAG_PARAM);
        for (const filter of transform(current)) {
          params.append(TAG_PARAM, encodeTagFilter(filter));
        }
        params.delete(PAGE_PARAM);
        return params;
      });
    },
    [setSearchParams],
  );

  const addTagFilter = useCallback(
    (key: string, value: string) => {
      const next: TagFilter = { key, value };
      // Toggle: an identical (key, value) click removes it; otherwise append.
      rewriteTagFilters((current) =>
        current.some((filter) => sameTagFilter(filter, next))
          ? current.filter((filter) => !sameTagFilter(filter, next))
          : [...current, next],
      );
    },
    [rewriteTagFilters],
  );

  const removeTagFilter = useCallback(
    (key: string, value: string) => {
      const target: TagFilter = { key, value };
      rewriteTagFilters((current) => current.filter((filter) => !sameTagFilter(filter, target)));
    },
    [rewriteTagFilters],
  );

  const setTagFilters = useCallback((filters: TagFilter[]) => rewriteTagFilters(() => filters), [rewriteTagFilters]);

  const clearTagFilters = useCallback(() => rewriteTagFilters(() => []), [rewriteTagFilters]);

  return {
    search,
    setSearch,
    pageIndex,
    setPageIndex,
    pageSize,
    setPageSize,
    sort,
    dir,
    setSort,
    traceId,
    setTraceId,
    isGroupedBySession,
    setIsGroupedBySession,
    tagFilters,
    addTagFilter,
    setTagFilters,
    removeTagFilter,
    clearTagFilters,
  };
};
