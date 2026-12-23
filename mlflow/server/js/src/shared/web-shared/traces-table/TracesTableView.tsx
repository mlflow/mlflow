import { type RefObject, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { type InputRef, useDesignSystemTheme } from '@databricks/design-system';
import type { ModelTraceInfoV3 } from '../model-trace-explorer/ModelTrace.types';
import type { ColumnSizingState } from '@tanstack/react-table';
import type {
  SessionHrefGetter,
  SessionSelectionHandler,
  PageSize,
  SortDirection,
  TraceColumnId,
  TraceColumnHeaderAction,
  TraceColumnHeaderSummary,
  TraceComparisonRow,
  TracesComparisonRow,
  TraceHrefGetter,
  TraceSortColumnId,
  TraceTableColumn,
  TracesTableSkeletonAnimation,
} from './types';
import { TracesTable, type TracesTableProps } from './TracesTable';
import { TracesTableToolbar, type TracesTableSearchDraft } from './TracesTableToolbar';
import { TracesPaginationBar } from './TracesPaginationBar';
import {
  type ErrorDescriptionGetter,
  TracesEmptyState,
  TracesErrorState,
  TracesNoMoreResultsState,
  TracesNoResultsState,
} from './TracesTableStates';

/**
 * The single region state the consumer computes and passes in. Kept consumer-computed on purpose —
 * it keeps warehouse/monitoring/data logic out of the shared layer.
 * - `loading`     first load, no prior rows → skeleton
 * - `ready`       rows present (or a background refetch keeping prior rows) → table + pagination
 * - `empty`       no traces at all → empty state
 * - `no-results`  filters/search matched nothing → no-results state (offers clear)
 * - `no-more-results` paged one step past the last page → end state, pagination kept
 * - `error`       first-load error (no prior rows) → error state (offers retry)
 */
export type TracesTableViewState = 'loading' | 'ready' | 'empty' | 'no-results' | 'no-more-results' | 'error';

export interface TracesTableViewProps {
  viewState: TracesTableViewState;

  // Table passthrough (see TracesTableProps).
  traces: ModelTraceInfoV3[];
  comparisonRows?: TracesComparisonRow[];
  /** With trace `comparisonRows`: opens a matched row with at least two traces as a comparison. */
  onComparisonRowSelected?: (row: TraceComparisonRow) => void;
  /** Session comparison groups that are open; with `comparisonRows` grouped by session. */
  expandedComparisonGroups?: ReadonlySet<string>;
  onToggleComparisonGroup?: (comparisonId: string) => void;
  /** Runs whose turns are open within each session comparison group. */
  expandedComparisonRuns?: ReadonlyMap<string, ReadonlySet<string>>;
  onToggleComparisonRun?: (comparisonId: string, runUuid: string) => void;
  visibleColumns: TraceColumnId[];
  extraColumns?: TraceTableColumn[];
  columnOrder?: string[];
  initialColumnSizing: ColumnSizingState;
  onColumnSizingSettled: (sizing: ColumnSizingState) => void;
  isLoading: boolean;
  isFetching: boolean;
  skeletonRowCount: number;
  /** Passthrough: skeleton row loading treatment; defaults to the design-system shimmer. */
  skeletonAnimation?: TracesTableSkeletonAnimation;
  onTraceSelected: (trace: ModelTraceInfoV3) => void;
  selectedTraceId?: string;
  selectedForBulk: ReadonlyMap<string, ModelTraceInfoV3>;
  isAllOnPageSelected: boolean;
  isSomeOnPageSelected: boolean;
  onToggleBulkRow: (trace: ModelTraceInfoV3, selectRange?: boolean) => void;
  /** Toggle-select every trace in a session header row; omit to disable session-level selection. */
  onToggleBulkRows?: (traces: ModelTraceInfoV3[]) => void;
  onToggleBulkAll: () => void;
  sort: TraceSortColumnId;
  dir: SortDirection;
  onSort: (column: TraceColumnId, direction: SortDirection) => void;
  enableSorting?: boolean;
  sortTooltip?: string;
  columnHeaderSummaries?: Readonly<Partial<Record<string, TraceColumnHeaderSummary>>>;
  getTraceHref?: TraceHrefGetter;
  getSessionHref?: SessionHrefGetter;
  /** Handles clicks on a grouped session summary row — forwarded to the table. */
  onSessionSelected?: SessionSelectionHandler;
  onFilterByTag?: (key: string, value: string) => void;
  renderRunName?: (trace: ModelTraceInfoV3) => React.ReactNode;
  /** Hides the column with the given id — forwarded to the table's per-header menu. */
  onHideColumn: (columnId: string) => void;
  getColumnFilterAction?: TracesTableProps['getColumnFilterAction'];
  columnHeaderActions?: Readonly<Partial<Record<string, TraceColumnHeaderAction>>>;
  /** Groups traces with a session id into collapsible session rows — forwarded to the table. */
  isGroupedBySession?: boolean;
  getSessionTreePath?: TracesTableProps['getSessionTreePath'];
  /** Blanks session-level column aggregates when the page may not hold every trace of a session — forwarded to the table. */
  sessionsMayBeIncomplete?: boolean;
  /** Start a replacement search before rendering the table's loading rows. Default false. */
  deferLoadingStart?: boolean;
  /** Maximum lines shown by input and output previews before truncation. Defaults to one line. */
  previewLineClamp?: number;
  /** Control rendered over the bottom edge of the table header row. */
  headerBottomOverlay?: React.ReactNode;
  /** Selection controls that float over the bottom of the table, above pagination. */
  bottomOverlay?: React.ReactNode;
  /** Scrollable clearance beneath the last row when bottomOverlay is visible. */
  bottomInset?: number;
  onReorderColumn?: (activeColumn: string, targetColumn: string) => void;

  // Toolbar passthrough.
  searchValue?: string;
  searchDraft?: TracesTableSearchDraft;
  onSearchChange: (next: string) => void;
  onSearchClear: () => void;
  searchInputRef?: RefObject<InputRef>;
  searchPlaceholder?: string;
  searchSuffix?: React.ReactNode;
  /** Consumer-owned search experience, rendered in place of the standard search input. */
  searchControl?: React.ReactNode;
  /** Let a consumer search containing filter pills fill the available toolbar width. */
  expandSearch?: boolean;
  searchMinimumWidth?: number;
  onSearchSubmit?: () => void;
  /** Shows the built-in search as busy while the consumer's table search is in flight. */
  isSearchPending?: boolean;
  leftControls?: React.ReactNode;
  rightControls?: React.ReactNode;
  /** Rendered between the toolbar and the table region (e.g. a refetch-error alert or status banner). */
  bannerSlot?: React.ReactNode;

  // Pagination passthrough.
  pageIndex: number;
  pageSize: PageSize;
  onPageChange: (pageIndex: number) => void;
  onPageSizeChange: (pageSize: PageSize) => void;
  hasNext: boolean;
  hasPrev: boolean;
  /** Optional "{n} of {total}" footer count (see `TracesPaginationBar`). */
  traceCount?: number;
  traceTotal?: number;
  isTraceCountLoading?: boolean;
  /** Grouped-by-session footer count, shown ahead of the trace count (see `TracesPaginationBar`). */
  sessionCount?: number;
  sessionTotal?: number;
  /** Hide the whole pagination bar — grouped-by-session mode when the one big page holds everything. */
  hidePagination?: boolean;
  /** Hide just the page-size selector — grouped mode fetches one large page, so it's moot. */
  hidePageSizeSelector?: boolean;
  /** Content pinned to the left of the pagination bar (e.g. a result-count label). */
  paginationLeadingContent?: React.ReactNode;

  // State handling.
  /** Clear active search/filters — wired to the no-results state's clear affordance. */
  onClearFilters: () => void;
  onRetry: () => void;
  error?: unknown;
  getErrorDescription?: ErrorDescriptionGetter;
  /**
   * Short-circuit region content, rendered instead of the `viewState` switch when provided. Use for
   * a product-specific pre-query state (e.g. MLflow's "select a SQL warehouse"). The toolbar and
   * `bannerSlot` still render above it.
   */
  customEmptyState?: React.ReactNode;
  /**
   * Optional wrapper around the bottom pagination bar. Load-bearing but optional (like
   * `getSessionHref`): omit it and the bar renders bare. MLflow passes `AssistantAwareActionBar` so
   * the floating Assistant button rises above the pinned bar instead of overlapping its controls.
   * The wrapper must be layout-neutral (render its children as-is); it only measures/reserves space.
   */
  PaginationBarWrapper?: React.ComponentType<{ children: React.ReactNode }>;
}

/**
 * Fully-controlled convenience wrapper composing toolbar + table + pagination + states. It always
 * renders the toolbar (and `bannerSlot`), short-circuits to `customEmptyState` when provided, then
 * `switch`es on the consumer-computed `viewState` to render the table+pagination or the appropriate
 * state. It owns no data, URL, or product logic — every input is a prop.
 */
export const TracesTableView: React.FC<TracesTableViewProps> = (props: TracesTableViewProps) => {
  const { theme } = useDesignSystemTheme();
  const {
    viewState,
    leftControls,
    rightControls,
    bannerSlot,
    customEmptyState,
    searchValue,
    searchDraft,
    onSearchChange,
    onSearchClear,
    searchInputRef,
    searchPlaceholder,
    searchSuffix,
    searchControl,
    expandSearch,
    searchMinimumWidth,
    onSearchSubmit,
    onClearFilters,
    onRetry,
    error,
    getErrorDescription,
    pageIndex,
    pageSize,
    onPageChange,
    onPageSizeChange,
    hasNext,
    hasPrev,
  } = props;

  const { PaginationBarWrapper } = props;
  const paginationBarInner = (
    <TracesPaginationBar
      pageIndex={pageIndex}
      pageSize={pageSize}
      onPageChange={onPageChange}
      onPageSizeChange={onPageSizeChange}
      hasNext={hasNext}
      hasPrev={hasPrev}
      count={props.traceCount}
      total={props.traceTotal}
      isCountLoading={props.isTraceCountLoading}
      sessionCount={props.sessionCount}
      sessionTotal={props.sessionTotal}
      hidePageSizeSelector={props.hidePageSizeSelector}
      leadingContent={props.paginationLeadingContent}
    />
  );
  // Wrap the bar in the consumer's obstruction-aware shell when provided (else render it bare). When
  // `hidePagination` is set (grouped mode with a single big page), drop the bar entirely.
  const paginationBar = props.hidePagination ? null : PaginationBarWrapper ? (
    <PaginationBarWrapper>{paginationBarInner}</PaginationBarWrapper>
  ) : (
    paginationBarInner
  );

  const currentTable = (
    <TracesTable
      traces={props.traces}
      comparisonRows={props.comparisonRows}
      onComparisonRowSelected={props.onComparisonRowSelected}
      expandedComparisonGroups={props.expandedComparisonGroups}
      onToggleComparisonGroup={props.onToggleComparisonGroup}
      expandedComparisonRuns={props.expandedComparisonRuns}
      onToggleComparisonRun={props.onToggleComparisonRun}
      visibleColumns={props.visibleColumns}
      extraColumns={props.extraColumns}
      columnOrder={props.columnOrder}
      initialColumnSizing={props.initialColumnSizing}
      onColumnSizingSettled={props.onColumnSizingSettled}
      isLoading={props.isLoading}
      isFetching={props.isFetching}
      skeletonRowCount={props.skeletonRowCount}
      skeletonAnimation={props.skeletonAnimation}
      onTraceSelected={props.onTraceSelected}
      selectedTraceId={props.selectedTraceId}
      selectedForBulk={props.selectedForBulk}
      isAllOnPageSelected={props.isAllOnPageSelected}
      isSomeOnPageSelected={props.isSomeOnPageSelected}
      onToggleBulkRow={props.onToggleBulkRow}
      onToggleBulkRows={props.onToggleBulkRows}
      onToggleBulkAll={props.onToggleBulkAll}
      sort={props.sort}
      dir={props.dir}
      onSort={props.onSort}
      enableSorting={props.enableSorting}
      sortTooltip={props.sortTooltip}
      columnHeaderSummaries={props.columnHeaderSummaries}
      getTraceHref={props.getTraceHref}
      getSessionHref={props.getSessionHref}
      onSessionSelected={props.onSessionSelected}
      onFilterByTag={props.onFilterByTag}
      renderRunName={props.renderRunName}
      onHideColumn={props.onHideColumn}
      getColumnFilterAction={props.getColumnFilterAction}
      columnHeaderActions={props.columnHeaderActions}
      isGroupedBySession={props.isGroupedBySession}
      getSessionTreePath={props.getSessionTreePath}
      sessionsMayBeIncomplete={props.sessionsMayBeIncomplete}
      previewLineClamp={props.previewLineClamp}
      headerBottomOverlay={props.headerBottomOverlay}
      bottomOverlay={props.bottomOverlay}
      bottomInset={props.bottomInset}
      onReorderColumn={props.onReorderColumn}
    />
  );

  const isLoading = Boolean(props.isLoading);
  const isTableShown = !customEmptyState && (viewState === 'loading' || viewState === 'ready');
  const [tableIsLoading, setTableIsLoading] = useState(isLoading);
  const committedTableRef = useRef<{ element: React.ReactElement; isShown: boolean } | undefined>(undefined);
  const committedTable = committedTableRef.current;
  const keepsCommittedTable = Boolean(
    props.deferLoadingStart && isLoading && !tableIsLoading && isTableShown && committedTable?.isShown,
  );
  if (props.deferLoadingStart && !keepsCommittedTable && tableIsLoading !== isLoading) {
    setTableIsLoading(isLoading);
  }
  const table = keepsCommittedTable && committedTable ? committedTable.element : currentTable;
  useLayoutEffect(() => {
    committedTableRef.current = { element: table, isShown: isTableShown };
  });
  // Keep deferring through urgent fetch notifications; catch up after the request's microtasks run.
  useEffect(() => {
    if (keepsCommittedTable) {
      setTableIsLoading(true);
    }
  }, [keepsCommittedTable]);

  const renderRegion = () => {
    if (customEmptyState) {
      return customEmptyState;
    }
    switch (viewState) {
      case 'empty':
        return <TracesEmptyState />;
      case 'no-results':
        return <TracesNoResultsState onClearFilters={onClearFilters} />;
      case 'error':
        return <TracesErrorState onRetry={onRetry} error={error} getErrorDescription={getErrorDescription} />;
      case 'no-more-results':
        // Keep the pagination bar so the user can step back to the last page with rows.
        return (
          <>
            {props.bottomOverlay ? (
              <div css={{ position: 'relative', flex: 1, paddingBottom: props.bottomInset }}>
                <TracesNoMoreResultsState onPrevious={() => onPageChange(pageIndex - 1)} />
                {props.bottomOverlay}
              </div>
            ) : (
              <TracesNoMoreResultsState onPrevious={() => onPageChange(pageIndex - 1)} />
            )}
            {paginationBar}
          </>
        );
      case 'loading':
      case 'ready':
      default:
        return (
          <>
            {table}
            {paginationBar}
          </>
        );
    }
  };

  return (
    <>
      <TracesTableToolbar
        searchValue={searchValue}
        searchDraft={searchDraft}
        onSearchChange={onSearchChange}
        onSearchClear={onSearchClear}
        searchInputRef={searchInputRef}
        searchPlaceholder={searchPlaceholder}
        searchSuffix={searchSuffix}
        searchControl={searchControl}
        expandSearch={expandSearch}
        searchMinimumWidth={searchMinimumWidth}
        onSearchSubmit={onSearchSubmit}
        isSearchPending={props.isSearchPending}
        leftControls={leftControls}
        rightControls={rightControls}
      />
      {bannerSlot}
      <div
        aria-busy={keepsCommittedTable ? true : undefined}
        css={{
          display: 'flex',
          flexDirection: 'column',
          flex: 1,
          minHeight: 0,
          gap: theme.spacing.sm,
          // Hide the previous result while its replacement loading render is deferred.
          ...(keepsCommittedTable ? { '& [role="row"] ~ [role="row"]': { visibility: 'hidden' } } : undefined),
        }}
      >
        {renderRegion()}
      </div>
    </>
  );
};
