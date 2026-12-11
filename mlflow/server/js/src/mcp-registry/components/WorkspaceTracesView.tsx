import { useCallback, useMemo, useRef, type ReactNode } from 'react';
import { noop } from 'lodash';
import { type InputRef, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from 'react-intl';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
// Not re-exported from the model-trace-explorer barrel — import from its module.
import { getTraceHref } from '@databricks/web-shared/model-trace-explorer/ModelTraceExplorer.utils';
import { MLFLOW_SOURCE_RUN_KEY, RunName } from '@databricks/web-shared/genai-traces-table';
// Not re-exported from the genai-traces-table barrel in OSS — import from its module.
import { getExperimentIdFromTraceLocation } from '@databricks/web-shared/genai-traces-table/utils/TraceUtils';
import {
  EMPTY_FILTER_MODEL,
  isTraceColumnId,
  TracesErrorAlert,
  type SessionHrefGetter,
  type SessionSelectionHandler,
  type TracesTableViewProps,
} from '@databricks/web-shared/traces-table';
import { AssistantAwareActionBar } from '../../common/components/AssistantAwareActionBar';
import { AssistantAwareDrawer } from '../../common/components/AssistantAwareDrawer';
import { useNavigate } from '../../common/utils/RoutingUtils';
import Routes from '../../experiment-tracking/routes';
import { SELECTED_TRACE_ID_QUERY_PARAM } from '../../experiment-tracking/constants';
import { MonitoringConfigProvider } from '../../experiment-tracking/hooks/useMonitoringConfig';
import { useSlashFocusSearch } from '../../experiment-tracking/pages/experiment-evaluation-datasets-v2/hooks/useSlashFocusSearch';
import { TracesV4EmptyState } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4EmptyState';
import { TracesV4PageWrapper } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4PageWrapper';
import { makeTracesV4ErrorDescription } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4States';
import { TracesV4TableSurface } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4TableSurface';
import { useTracesV4ToolbarSlots } from '../../experiment-tracking/components/experiment-page/components/traces-v4/components/TracesV4Toolbar';
import {
  isCustomTraceColumnId,
  useTracesV4CustomColumnHeaderActions,
} from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4CustomColumns';
import { useTracesV4Density } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4Density';
import { useTracesV4UnifiedSearch } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4UnifiedSearch';
import { useTracesV4SelectSpan } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4SearchParams';
import { isAssessmentColumnId } from '../../experiment-tracking/components/experiment-page/components/traces-v4/utils/assessmentColumns';
import { PREVIEW_LINE_CLAMP_BY_DENSITY } from '../../experiment-tracking/components/experiment-page/components/traces-v4/utils/constants';
import { getTracesV4ViewState } from '../../experiment-tracking/components/experiment-page/components/traces-v4/utils/tracesV4ViewState';
import { getTraceUrlId } from '../../experiment-tracking/components/experiment-page/components/traces-v4/utils/traceUrlId';
import { useWorkspaceTracesController } from '../hooks/useWorkspaceTracesController';
import { EXPERIMENT_COLUMN_ID, useWorkspaceTracesExperimentColumn } from '../hooks/useWorkspaceTracesExperimentColumn';

const NO_TRACE_INFOS: ModelTraceInfoV3[] = [];
const NO_SELECTED_TRACES = new Map<string, ModelTraceInfoV3>();

const getTraceRowHref = (trace: ModelTraceInfoV3) => getTraceHref(getTraceUrlId(trace), trace);

// The traces come from many experiments, whose session ids can be the same.
const getSessionGroupKey = (trace: ModelTraceInfoV3, sessionId: string) =>
  JSON.stringify([getExperimentIdFromTraceLocation(trace.trace_location) ?? '', sessionId]);

export interface WorkspaceTracesViewProps {
  /** ANDed in front of the user's filter. Null searches nothing but keeps the toolbar. */
  baseFilter: string | null;
  /** Never an experiment id, so nothing mixes with an experiment's Traces page. The view remounts on change. */
  persistenceId: string;
  /** Usually the active workspace, which the request leaves to a header. */
  cacheScope: string | undefined;
  /** Replaces the experiment quickstart when no trace matches the base filter. */
  noTracesState: ReactNode;
  /** Shown while `baseFilter` is null. */
  nothingSelectedState: ReactNode;
}

const WorkspaceTracesViewImpl = ({
  baseFilter,
  persistenceId,
  cacheScope,
  noTracesState,
  nothingSelectedState,
}: WorkspaceTracesViewProps) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const navigate = useNavigate();
  const searchInputRef = useRef<InputRef>(null);
  useSlashFocusSearch(searchInputRef);

  const controller = useWorkspaceTracesController({ baseFilter, persistenceId, cacheScope });
  const { url, page, columns, assessments, columnSizing, customColumns, columnOrder, searchInput, filterModel } =
    controller;
  const { density, setDensity } = useTracesV4Density(persistenceId);
  const experimentColumn = useWorkspaceTracesExperimentColumn(persistenceId);

  const extraColumns = useMemo(
    () => [
      ...(experimentColumn.isVisible ? [experimentColumn.columnDef] : []),
      ...customColumns.columnDefs,
      ...assessments.columnDefs,
    ],
    [experimentColumn.isVisible, experimentColumn.columnDef, customColumns.columnDefs, assessments.columnDefs],
  );
  // Spliced in after Time: the saved column order holds only standard and assessment columns.
  const tableColumnOrder = useMemo(() => {
    const order = [...columnOrder.columnOrder];
    order.splice(order.indexOf('start_time') + 1, 0, EXPERIMENT_COLUMN_ID);
    return order;
  }, [columnOrder.columnOrder]);

  const resetColumns = useCallback(() => {
    columns.resetToDefaults();
    assessments.reset();
    customColumns.reset();
    columnOrder.reset();
    experimentColumn.reset();
  }, [columns, assessments, customColumns, columnOrder, experimentColumn]);
  const { hide: hideExperimentColumn } = experimentColumn;
  const { toggle: toggleCustomColumn } = customColumns;
  const { toggle: toggleAssessmentColumn } = assessments;
  const { toggleColumn } = columns;
  const handleHideColumn = useCallback(
    (columnId: string) => {
      if (columnId === EXPERIMENT_COLUMN_ID) {
        hideExperimentColumn();
      } else if (isCustomTraceColumnId(columnId)) {
        toggleCustomColumn(columnId);
      } else if (isAssessmentColumnId(columnId)) {
        toggleAssessmentColumn(columnId);
      } else if (isTraceColumnId(columnId)) {
        toggleColumn(columnId);
      }
    },
    [hideExperimentColumn, toggleCustomColumn, toggleAssessmentColumn, toggleColumn],
  );
  const columnHeaderActions = useTracesV4CustomColumnHeaderActions(customColumns);

  const { setTraceId } = url;
  const handleTraceSelected = useCallback((trace: ModelTraceInfoV3) => setTraceId(getTraceUrlId(trace)), [setTraceId]);
  const closeDrawer = useCallback(() => setTraceId(undefined), [setTraceId]);
  const selectSpan = useTracesV4SelectSpan();
  // Each trace lives in its own experiment, so a session opens on that experiment's session page.
  const getSessionHref = useCallback<SessionHrefGetter>(({ trace, sessionId }) => {
    const experimentId = getExperimentIdFromTraceLocation(trace.trace_location);
    if (!experimentId) {
      return undefined;
    }
    const baseUrl = Routes.getExperimentPageTabSingleChatSessionRoute(experimentId, sessionId);
    return trace.trace_id
      ? `${baseUrl}?${new URLSearchParams({ [SELECTED_TRACE_ID_QUERY_PARAM]: trace.trace_id }).toString()}`
      : baseUrl;
  }, []);
  const handleSessionSelected = useCallback<SessionSelectionHandler>(
    (session) => {
      const destination = getSessionHref(session);
      if (destination) {
        navigate(destination);
      }
    },
    [getSessionHref, navigate],
  );
  const renderRunName = useCallback((trace: ModelTraceInfoV3) => {
    const runUuid = trace.trace_metadata?.[MLFLOW_SOURCE_RUN_KEY];
    const experimentId = getExperimentIdFromTraceLocation(trace.trace_location);
    return runUuid && experimentId ? <RunName experimentId={experimentId} runUuid={runUuid} /> : undefined;
  }, []);

  const clearAllFilters = useCallback(() => {
    controller.setFilterModel(EMPTY_FILTER_MODEL);
    url.clearTagFilters();
  }, [controller, url]);
  const clearFilters = useCallback(() => {
    searchInput.clear();
    clearAllFilters();
  }, [searchInput, clearAllFilters]);

  const unifiedSearch = useTracesV4UnifiedSearch({
    filterModel,
    setFilterModel: controller.setFilterModel,
    tagFilters: url.tagFilters,
    setTagFilters: url.setTagFilters,
    searchInput,
  });

  // No actions and no saved views or issue detection: the traces live in many experiments, and this
  // view only reads them.
  const toolbarSlots = useTracesV4ToolbarSlots({
    filterModel: unifiedSearch.searchFilterModel,
    onFilterChange: unifiedSearch.setSearchFilters,
    hideFilterButton: true,
    traces: page.traces,
    onClearFilters: clearAllFilters,
    activeFilterCount: controller.activeFilterCount,
    visibleColumns: columns.visibleColumns,
    onToggleColumn: columns.toggleColumn,
    onResetColumns: resetColumns,
    columnOrder: columnOrder.columnOrder,
    onReorderColumn: columnOrder.reorderColumn,
    assessmentColumns: assessments,
    customColumns,
    extraColumnGroups: [experimentColumn.columnGroup],
    sort: url.sort,
    dir: url.dir,
    onSort: url.setSort,
    density,
    onDensityChange: setDensity,
    selectionCount: 0,
    isRefreshing: controller.isResultsPending && !page.isLoading,
    // Only the key the date picker stores its range under: these traces come from many experiments.
    experimentId: persistenceId,
    selectedTraceInfos: NO_TRACE_INFOS,
    isGroupedBySession: controller.isGroupedBySession,
    onToggleSessionGrouping: url.setIsGroupedBySession,
    showSessionViewSwitch: true,
  });

  const { viewState, showErrorAlert } = getTracesV4ViewState({
    error: page.error,
    hasRows: page.traces.length > 0,
    isResultsPending: controller.isResultsPending,
    isEmptyPageBeyondFirst: controller.flags.isEmptyPageBeyondFirst,
    hasNoTraces: controller.flags.hasNoTracesInRange,
    hasNoSearchResults: controller.flags.hasNoSearchResults,
  });
  const getErrorDescription = useMemo(() => makeTracesV4ErrorDescription(intl), [intl]);

  // For a trace not on this page, the trace explorer reads the experiment from the trace itself.
  const openTrace = page.traces.find((trace) => getTraceUrlId(trace) === url.traceId);
  const openTraceExperimentId = (openTrace && getExperimentIdFromTraceLocation(openTrace.trace_location)) || '';

  const tableViewProps: TracesTableViewProps = {
    viewState,
    traces: page.traces,
    visibleColumns: columns.visibleColumns,
    extraColumns,
    columnHeaderActions,
    columnOrder: tableColumnOrder,
    initialColumnSizing: columnSizing.columnSizing,
    onColumnSizingSettled: columnSizing.setColumnSizing,
    isLoading: controller.isResultsPending,
    isFetching: controller.isResultsPending,
    skeletonRowCount: url.pageSize,
    onTraceSelected: handleTraceSelected,
    getTraceHref: getTraceRowHref,
    selectedTraceId: url.traceId,
    // Nothing on this view acts on selected traces, so the rows have no checkboxes.
    hideBulkSelection: true,
    selectedForBulk: NO_SELECTED_TRACES,
    isAllOnPageSelected: false,
    isSomeOnPageSelected: false,
    onToggleBulkRow: noop,
    onToggleBulkAll: noop,
    sort: url.sort,
    dir: url.dir,
    onSort: url.setSort,
    previewLineClamp: PREVIEW_LINE_CLAMP_BY_DENSITY[density],
    getSessionHref,
    onSessionSelected: handleSessionSelected,
    getSessionGroupKey,
    onFilterByTag: controller.onFilterByTag,
    renderRunName,
    onHideColumn: handleHideColumn,
    isGroupedBySession: controller.isGroupedBySession,
    sessionsMayBeIncomplete: controller.isGroupedBySession && (page.hasNext || page.hasPrev),
    onReorderColumn: columnOrder.reorderColumn,
    searchValue: searchInput.input,
    onSearchChange: searchInput.setInput,
    onSearchClear: searchInput.clear,
    onSearchSubmit: searchInput.submit,
    isSearchPending: controller.isResultsPending,
    searchInputRef,
    expandSearch: true,
    searchMinimumWidth: unifiedSearch.searchMinimumWidth,
    searchControl: unifiedSearch.renderSearchControl({
      renderFilterEditor: toolbarSlots.renderFilterEditor,
      traces: page.traces,
      inputRef: searchInputRef,
      resetKey: persistenceId,
      isSearchPending: controller.isResultsPending,
    }),
    leftControls: toolbarSlots.leftControls,
    rightControls: toolbarSlots.rightControls,
    bannerSlot: showErrorAlert ? (
      <TracesErrorAlert error={page.error} onRetry={page.refetch} getErrorDescription={getErrorDescription} />
    ) : undefined,
    pageIndex: url.pageIndex,
    pageSize: url.pageSize,
    onPageChange: controller.goToPage,
    onPageSizeChange: url.setPageSize,
    hasNext: page.hasNext,
    hasPrev: page.hasPrev,
    hidePageSizeSelector: controller.isGroupedBySession,
    PaginationBarWrapper: AssistantAwareActionBar,
    onClearFilters: clearFilters,
    onRetry: page.refetch,
    error: page.error,
    getErrorDescription,
    customEmptyState:
      baseFilter === null ? (
        nothingSelectedState
      ) : viewState === 'empty' ? (
        controller.emptyStateKind === 'no-traces' ? (
          noTracesState
        ) : (
          <TracesV4EmptyState
            kind={controller.emptyStateKind}
            timeLabel={controller.timeLabel}
            onViewAll={() => controller.setTimeRange({ timeLabel: 'ALL' })}
          />
        )
      ) : undefined,
  };

  return (
    <TracesV4TableSurface
      providerProps={{
        modelTraceExplorer: { experimentId: openTraceExperimentId, DrawerComponent: AssistantAwareDrawer },
        genAITracesTable: { experimentId: openTraceExperimentId, isGroupedBySession: controller.isGroupedBySession },
      }}
      tableViewProps={tableViewProps}
      drawerProps={{
        traceId: url.traceId,
        onClose: closeDrawer,
        experimentId: openTraceExperimentId,
        traces: page.traces,
        onSelectTrace: setTraceId,
        onSelectSpan: selectSpan,
      }}
      layoutProps={{ paddingTop: 0, paddingLeft: theme.spacing.md, marginBottom: 0 }}
    />
  );
};

/** Read-only V4 traces table across every readable experiment of the active workspace. */
export const WorkspaceTracesView = (props: WorkspaceTracesViewProps) => (
  <TracesV4PageWrapper resetKey={props.persistenceId}>
    <MonitoringConfigProvider>
      {/* Keyed so filters, page cursors and preferences never carry over from one key to another. */}
      <WorkspaceTracesViewImpl key={props.persistenceId} {...props} />
    </MonitoringConfigProvider>
  </TracesV4PageWrapper>
);
