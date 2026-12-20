import React, { useCallback, useEffect, useMemo, useState } from 'react';
import type { RowSelectionState } from '@tanstack/react-table';
import { isEmpty as isEmptyFn } from 'lodash';
import {
  Empty,
  ParagraphSkeleton,
  DangerIcon,
  Spacer,
  Drawer,
  DesignSystemEventProviderAnalyticsEventTypes,
  DesignSystemEventProviderComponentTypes,
} from '@databricks/design-system';
import { useLogTelemetryEvent } from '../../../../../telemetry/hooks/useLogTelemetryEvent';
import type {
  TracesTableColumn,
  TraceActions,
  GetTraceFunction,
  TableFilter,
  TraceTablePageSource,
} from '@databricks/web-shared/genai-traces-table';
import {
  shouldUseTracesV4API,
  useUnifiedTraceTagsModal,
  ModelTraceExplorerContextProvider,
  ModelTraceExplorerRunJudgesContextProvider,
  isEvaluatingTracesInDetailsViewEnabled,
  shouldEnableTracesTableStatePersistence,
  shouldEnableModelTraceExplorerCustomTraceView,
  SESSION_ID_METADATA_KEY,
  MetricViewType,
  AggregationType,
  TraceMetricKey,
} from '@databricks/web-shared/model-trace-explorer';
import { useTraceMetricsQuery } from '../../../../pages/experiment-overview/hooks/useTraceMetricsQuery';
import {
  EXECUTION_DURATION_COLUMN_ID,
  GenAiTracesMarkdownConverterProvider,
  GenAITracesTableBodyContainer,
  GenAITracesTableToolbar,
  REQUEST_TIME_COLUMN_ID,
  STATE_COLUMN_ID,
  RESPONSE_COLUMN_ID,
  SESSION_COLUMN_ID,
  TracesTableColumnType,
  useSearchMlflowTraces,
  useSelectedColumns,
  GenAITracesTableProvider,
  useFilters,
  getTracesTagKeys,
  useTableSort,
  useMlflowTracesTableMetadata,
  TOKENS_COLUMN_ID,
  TRACE_ID_COLUMN_ID,
  invalidateMlflowSearchTracesCache,
  createTraceLocationForExperiment,
  doesTraceSupportV4API,
  GenAITracesTableBodySkeleton,
  SIMULATION_GOAL_COLUMN_ID,
  SIMULATION_PERSONA_COLUMN_ID,
  ISSUES_COLUMN_ID,
  getSimulationColumnsToAdd,
  isSqlWarehouseTimeoutError,
  shouldUseInfinitePaginatedTraces,
} from '@databricks/web-shared/genai-traces-table';
import {
  GenAiTraceTableRowSelectionProvider,
  useIsInsideGenAiTraceTableRowSelectionProvider,
} from '@databricks/web-shared/genai-traces-table';
import { FormattedMessage } from 'react-intl';
import { useMarkdownConverter } from '@mlflow/mlflow/src/common/utils/MarkdownUtils';
import { useSearchParams } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { SharedViewBanner } from '../saved-views/SharedViewBanner';
import {
  TRACE_SHARE_URL_PARAM_KEY,
  TraceLiveViewStateProvider,
  TracePreviewActionsProvider,
  urlHasCapturedTraceViewState,
} from './TracesV3SavedViews';
import { useSavedViewPreview } from './traceSavedViewPreview';
import { useDeleteTracesMutation } from '../../../evaluations/hooks/useDeleteTraces';
import { useEditExperimentTraceTags } from '../../../traces/hooks/useEditExperimentTraceTags';
import { useIntl } from '@databricks/i18n';
import { getTrace as getTraceV3 } from '@mlflow/mlflow/src/experiment-tracking/utils/TraceUtils';
import { TracesV3EmptyState } from './TracesV3EmptyState';
import { useQueryClient } from '@databricks/web-shared/query-client';
import { useSetInitialTimeFilter } from './hooks/useSetInitialTimeFilter';
import { checkColumnContents } from './utils/columnUtils';
import { useGetDeleteTracesAction } from './hooks/useGetDeleteTracesAction';
import { ExportTracesToDatasetModal } from '../../../../pages/experiment-evaluation-datasets/components/ExportTracesToDatasetModal';
import { AddToReviewQueueDropdown } from '../../../../pages/experiment-review-queue/AddToReviewQueueDropdown';
import { useRegisterSelectedIds } from '@mlflow/mlflow/src/assistant';
import { AssistantAwareDrawer } from '@mlflow/mlflow/src/common/components/AssistantAwareDrawer';
import {
  useRunScorerInTracesViewConfiguration,
  useRunJudgesOnTracesConfiguration,
} from '../../../../pages/experiment-scorers/hooks/useRunScorerInTracesViewConfiguration';
import { IssueDetectionModal } from './IssueDetectionModal';
import { useCountInfo } from './hooks/useCountInfo';
import { useAssessmentCountMetrics } from './hooks/useAssessmentCountMetrics';
import { useScorerDescriptions } from '../../../../pages/experiment-scorers/hooks/useScorerDescriptions';
import { useOptionalCustomViewDefinition } from '@databricks/web-shared/model-trace-explorer/custom-view/CustomViewDefinitionContext';

const JudgeContextProvider = ({
  children,
  runJudgeConfiguration,
}: {
  children: React.ReactNode;
  runJudgeConfiguration: ReturnType<typeof useRunScorerInTracesViewConfiguration>;
}) => {
  return (
    <ModelTraceExplorerRunJudgesContextProvider {...runJudgeConfiguration}>
      {children}
    </ModelTraceExplorerRunJudgesContextProvider>
  );
};

const ContextProviders = ({
  children,
  makeHtmlFromMarkdown,
  experimentId,
  runJudgeConfiguration,
}: {
  makeHtmlFromMarkdown: (markdown?: string) => string;
  experimentId?: string;
  children: React.ReactNode;
  runJudgeConfiguration?: ReturnType<typeof useRunScorerInTracesViewConfiguration>;
}) => {
  return (
    <GenAiTracesMarkdownConverterProvider makeHtml={makeHtmlFromMarkdown}>
      {isEvaluatingTracesInDetailsViewEnabled() && runJudgeConfiguration ? (
        <JudgeContextProvider runJudgeConfiguration={runJudgeConfiguration}>{children}</JudgeContextProvider>
      ) : (
        children
      )}
    </GenAiTracesMarkdownConverterProvider>
  );
};

// Custom View pulls in @a2ui (ESM-only) transitively via ExperimentCustomViewProvider.
// Lazy-load it so consumers that don't need Custom View don't pull @a2ui onto their
// static module graph (mirrors the tab's own lazy import in ModelTraceExplorerContent).
const LazyExperimentCustomViewProvider = React.lazy(() =>
  import('./ExperimentCustomViewProvider').then((module) => ({
    default: module.ExperimentCustomViewProvider,
  })),
);

const firedCountTelemetryForExperiments = new Set<string>();

const TracesV3LogsImpl = React.memo(
  // eslint-disable-next-line react-component-name/react-component-name -- TODO(FEINF-4716)
  ({
    experimentIds,
    endpointName = '',
    timeRange,
    isLoadingExperiment,
    loggedModelId,
    forceGroupBySession = false,
    initialGroupBySession = false,
    columnStorageKeyPrefix,
    pageSource = 'experiment-traces',
    additionalFilters,
    disableActions = false,
    customDefaultSelectedColumns,
    columnsOverride,
    enableRowSelection = true,
    toolbarAddons,
    toolbarCornerAddons,
    enableSavedViews = false,
    drawerWidth,
  }: {
    /**
     * Array of experiment IDs to search traces for.
     */
    experimentIds: string[];
    endpointName?: string;
    timeRange?: { startTime: string | undefined; endTime: string | undefined };
    isLoadingExperiment?: boolean;
    loggedModelId?: string;
    forceGroupBySession?: boolean;
    /** Initial state for session grouping. */
    initialGroupBySession?: boolean;
    /**
     * Optional prefix for the localStorage key used to persist column selection.
     * Use this to separate column selection state between different views.
     */
    columnStorageKeyPrefix?: string;
    /**
     * Optional param to differentiate the context of the traces table
     * Currently used to log different componentIds for the detect issues button
     */
    pageSource?: TraceTablePageSource;
    additionalFilters?: TableFilter[];
    disableActions?: boolean;
    customDefaultSelectedColumns?: (column: TracesTableColumn) => boolean;
    /** Replaces the visible column set and uses the supplied order. Other columns remain filterable. */
    columnsOverride?: TracesTableColumn[];
    enableRowSelection?: boolean;
    toolbarAddons?: React.ReactNode;
    // Rendered in the toolbar's top-right corner, above the sampled-count badge, for page-level
    // controls (saved views) that should sit apart from the filter/sort/column cluster. Wrapped in
    // the same live-view-state provider as addons so a "Save" placed here captures live columns/sort.
    toolbarCornerAddons?: React.ReactNode;
    // Whether this mount hosts the saved-views feature (Views/Share menu). Only the Traces tab
    // (TracesV3View) does. Gates the shared-view preview: the `traceViewShareKey` URL param is shared
    // across tabs, so without this flag every other consumer of TracesV3Logs (chat sessions, select-
    // traces modal, gateway pages, ...) would show the "you're viewing a shared view" banner and
    // disable its column controls whenever such a key is in the URL. Defaults to false so those pages
    // opt out by omission.
    enableSavedViews?: boolean;
    drawerWidth?: string | number;
  }) => {
    const existingCustomViewDefinition = useOptionalCustomViewDefinition();
    // When viewing a single experiment, pass its ID to enable experiment-specific
    // features (run name links, logged model links, session links, filter dropdowns).
    // When viewing multiple experiments, pass undefined to disable those features.
    const singleExperimentId = experimentIds.length === 1 ? experimentIds[0] : undefined;
    // Use a deterministic key for filter/column persistence so state doesn't
    // shift when the array order changes (e.g. "all endpoints" in the gateway).
    const persistenceKey = useMemo(
      () => (experimentIds.length > 1 ? [...experimentIds].sort().join(',') : (experimentIds[0] ?? '')),
      [experimentIds],
    );
    const makeHtmlFromMarkdown = useMarkdownConverter();
    const intl = useIntl();
    const enableTraceInsights = false;
    const [isGroupedBySession, setIsGroupedBySession] = useState(initialGroupBySession);
    const [isIssueDetectionModalOpen, setIsIssueDetectionModalOpen] = useState(false);
    const [searchParams, setSearchParams] = useSearchParams();

    // Check if we're already inside a provider (e.g., from SelectTracesModal)
    // If so, we won't create our own provider to avoid shadowing the parent's selection state
    const hasExternalProvider = useIsInsideGenAiTraceTableRowSelectionProvider();

    // Row selection state - lifted to provide shared state via context
    const [rowSelection, setRowSelection] = useState<RowSelectionState>({});
    useRegisterSelectedIds('selectedTraceIds', rowSelection);

    const traceSearchLocations = useMemo(
      () => {
        return experimentIds.map((id) => createTraceLocationForExperiment(id));
      },
      // prettier-ignore
      [
        experimentIds,
      ],
    );

    const isQueryDisabled = false;
    const usesV4APIs = shouldUseTracesV4API();

    const getTrace = getTraceV3;

    // The scorer registry is per-experiment, so multi-experiment views retain the generic tooltip.
    const scorerDescriptionsByName = useScorerDescriptions(singleExperimentId);

    // Get metadata
    const {
      assessmentInfos,
      allColumns: metadataColumns,
      totalCount,
      evaluatedTraces,
      isLoading: isMetadataLoading,
      error: metadataError,
      isEmpty,
      tableFilterOptions,
    } = useMlflowTracesTableMetadata({
      locations: traceSearchLocations,
      timeRange,
      filterByLoggedModelId: loggedModelId,
      disabled: isQueryDisabled,
      scorerDescriptionsByName,
    });

    const allColumns = columnsOverride ?? metadataColumns;
    const filterColumns = useMemo(() => {
      if (!columnsOverride) return metadataColumns;
      const overriddenIds = new Set(columnsOverride.map(({ id }) => id));
      return [...columnsOverride, ...metadataColumns.filter(({ id }) => !overriddenIds.has(id))];
    }, [columnsOverride, metadataColumns]);

    // Setup table states
    const [searchQuery, setSearchQuery] = useState<string>('');
    const [filters, setFilters] = useFilters({
      persist: shouldEnableTracesTableStatePersistence(),
      loadPersistedValues: shouldEnableTracesTableStatePersistence(),
      persistKey: persistenceKey,
    });
    const queryClient = useQueryClient();

    const combinedFilters = useMemo(() => {
      if (!additionalFilters || additionalFilters.length === 0) {
        return filters;
      }
      return [...additionalFilters, ...filters];
    }, [additionalFilters, filters]);

    const defaultSelectedColumns = useCallback(
      (allColumns: TracesTableColumn[]) => {
        if (columnsOverride) return allColumns;
        if (customDefaultSelectedColumns) {
          return allColumns.filter(customDefaultSelectedColumns);
        }
        const { responseHasContent, inputHasContent, tokensHasContent } = checkColumnContents(evaluatedTraces);
        const hasSessionIds = evaluatedTraces.some((t) =>
          Boolean(t.traceInfo?.trace_metadata?.[SESSION_ID_METADATA_KEY]),
        );
        const hasIssues = evaluatedTraces.some((t) => t.issues && t.issues.length > 0);
        return allColumns.filter(
          (col) =>
            col.type === TracesTableColumnType.ASSESSMENT ||
            col.type === TracesTableColumnType.EXPECTATION ||
            (inputHasContent && col.type === TracesTableColumnType.INPUT) ||
            (responseHasContent && col.type === TracesTableColumnType.TRACE_INFO && col.id === RESPONSE_COLUMN_ID) ||
            (tokensHasContent && col.type === TracesTableColumnType.TRACE_INFO && col.id === TOKENS_COLUMN_ID) ||
            (col.type === TracesTableColumnType.TRACE_INFO &&
              [TRACE_ID_COLUMN_ID, EXECUTION_DURATION_COLUMN_ID, REQUEST_TIME_COLUMN_ID, STATE_COLUMN_ID].includes(
                col.id,
              )) ||
            col.type === TracesTableColumnType.INTERNAL_MONITOR_REQUEST_TIME ||
            (hasSessionIds &&
              [SESSION_COLUMN_ID, SIMULATION_GOAL_COLUMN_ID, SIMULATION_PERSONA_COLUMN_ID].includes(col.id)) ||
            (hasIssues && col.id === ISSUES_COLUMN_ID),
        );
      },
      [evaluatedTraces, customDefaultSelectedColumns, columnsOverride],
    );

    const { selectedColumns, toggleColumns, setSelectedColumns } = useSelectedColumns(
      persistenceKey,
      allColumns,
      defaultSelectedColumns,
      undefined, // runUuid
      columnStorageKeyPrefix,
    );

    const onToggleSessionGrouping = useCallback(() => {
      setIsGroupedBySession((prev) => !prev);
    }, []);

    const [tableSort, setTableSort] = useTableSort(selectedColumns, {
      key: REQUEST_TIME_COLUMN_ID,
      type: TracesTableColumnType.TRACE_INFO,
      asc: false,
    });

    // Saved-view preview override: when a shared view is open (its share key + serialized
    // columns/sort ride in the URL), render the view's columns/sort in the table WITHOUT writing to
    // the user's persisted state. Only an explicit "Override my view" adopts the preview; "Discard"
    // drops the share params and returns to the user's own state.
    const rawPreviewColumns = searchParams.get('selectedColumns') ?? undefined;
    const rawPreviewSort = searchParams.get('sort') ?? undefined;
    // Require actual view state to preview, not just the key's presence: a genuine share link always
    // carries some captured state (columns, sort, time range, filter, ...) — see buildTraceViewQuery
    // — whereas a bare or garbage share key carries none. Gating on the state avoids showing the
    // "you're viewing a shared view" banner (and disabling the column controls) for a key that
    // resolves to nothing. Checks the full captured param set (not just columns/sort) so a
    // time-range- or filter-only shared view still previews.
    const previewActive =
      enableSavedViews &&
      Boolean(searchParams.get(TRACE_SHARE_URL_PARAM_KEY)) &&
      urlHasCapturedTraceViewState(searchParams);
    // Leave preview by dropping only the share key — NOT by navigating to the bare route. Override
    // writes columns/sort via the table setters first (which, when table-state persistence is in
    // URL mode, write the selectedColumns/sort params); a bare-route navigation would clobber those
    // writes. A functional setSearchParams updater composes with the setters' writes instead.
    const exitPreview = useCallback(() => {
      setSearchParams(
        (params) => {
          params.delete(TRACE_SHARE_URL_PARAM_KEY);
          return params;
        },
        { replace: true },
      );
    }, [setSearchParams]);
    const preview = useSavedViewPreview({
      active: previewActive,
      rawColumns: rawPreviewColumns,
      rawSort: rawPreviewSort,
      allColumns,
      // The user's OWN selection (not the preview) — snapshotted for the override Undo.
      ownColumns: selectedColumns,
      ownSort: tableSort,
      setSelectedColumns,
      setTableSort,
      exitPreview,
    });

    // Lets the user hide the shared-view banner WITHOUT leaving the view (Override/Discard stay
    // reachable from the Views menu). Ephemeral: keyed on the active share key so opening a different
    // view re-shows its banner, and reset once preview ends. Does NOT touch `preview.active`, so the
    // view stays applied and column controls stay disabled while dismissed.
    const activeShareKey = searchParams.get(TRACE_SHARE_URL_PARAM_KEY);
    const [dismissedShareKey, setDismissedShareKey] = useState<string | null>(null);
    const bannerDismissed = preview.active && dismissedShareKey === activeShareKey;

    // Expose the preview actions to the Views dropdown (rendered as a corner addon), so Override /
    // Discard remain reachable there after the banner is dismissed.
    const previewActions = useMemo(
      () => ({ active: preview.active, override: preview.override, discard: preview.discard }),
      [preview.active, preview.override, preview.discard],
    );

    const effectiveColumns = preview.active && preview.columns ? preview.columns : selectedColumns;
    const effectiveSort = preview.active && preview.sort ? preview.sort : tableSort;

    // While previewing a saved view, feed the toolbar the preview's columns/sort (so its counter,
    // checkboxes and sort indicator match the body) and neutralize its mutating callbacks. This
    // DIVERGES from the runs shared-view, where the toolbar edits the live state freely during a
    // preview. Runs can allow that because it loads the shared view INTO the one live uiState, so
    // an edit is both visible and safely discardable (persistence is paused, not the state frozen).
    // Traces has two decoupled stores — the body renders preview columns decoded from the URL, while
    // the toolbar's setters write the user's own selection to local storage — so a mid-preview edit
    // would be invisible (wrong store shown) and, for select-all-in-group, mis-based (diff built from
    // the preview count but written against the user's real selection). Editing resumes on Override
    // (adopt the preview) or Discard (drop it). The controls also render disabled during preview
    // (columnControlsDisabled below) so the inert state is visible; the no-ops are a safety net in
    // case any path fires a setter while disabled.
    const noopColumns = useCallback<typeof setSelectedColumns>(() => {}, []);
    const noopSort = useCallback<typeof setTableSort>(() => {}, []);
    const toolbarSelectedColumns = preview.active ? effectiveColumns : selectedColumns;
    const toolbarTableSort = effectiveSort;
    const toolbarToggleColumns = preview.active ? noopColumns : toggleColumns;
    const toolbarSetSelectedColumns = preview.active ? noopColumns : setSelectedColumns;
    const toolbarSetTableSort = preview.active ? noopSort : setTableSort;

    // Expose the user's live column/sort selection to the saved-views "Save" action, which renders
    // inside this tree via toolbarAddons. Capture the user's OWN state (selectedColumns/tableSort),
    // NOT the preview override, so re-saving while previewing a shared view snapshots the user's
    // current selection rather than the previewed one. The traces table persists these to local
    // storage (not the URL) with URL persistence off, so without this the save would capture nothing.
    const liveSavedViewState = useMemo(
      () => ({ selectedColumnIds: selectedColumns.map((col) => col.id), tableSort }),
      [selectedColumns, tableSort],
    );

    // Set the initial time filter when there are no traces
    const { isInitialTimeFilterLoading } = useSetInitialTimeFilter({
      locations: traceSearchLocations,
      isTracesEmpty: isEmpty,
      isTraceMetadataLoading: isMetadataLoading,
      disabled: isQueryDisabled || usesV4APIs,
    });

    // Get traces data
    const {
      data: traceInfos,
      isLoading: traceInfosLoading,
      isFetching: traceInfosFetching,
      error: traceInfosError,
      fetchNextPage,
      hasNextPage,
      isFetchingNextPage,
    } = useSearchMlflowTraces({
      locations: traceSearchLocations,
      currentRunDisplayName: endpointName,
      searchQuery,
      filters: combinedFilters,
      timeRange,
      filterByLoggedModelId: loggedModelId,
      // Use the preview sort when a saved view is open so the fetched row order matches the sort
      // indicator the table body shows (which also renders effectiveSort); otherwise the header
      // would show the preview's sort while rows stayed ordered by the user's own sort.
      tableSort: effectiveSort,
      disabled: isQueryDisabled,
    });

    useEffect(() => {
      if (searchParams.get('detectIssues') !== 'true' || disableActions || traceInfosLoading) {
        return;
      }
      setIsIssueDetectionModalOpen(true);
      setSearchParams(
        (params) => {
          const next = new URLSearchParams(params);
          next.delete('detectIssues');
          return next;
        },
        { replace: true },
      );
    }, [searchParams, setSearchParams, disableActions, traceInfosLoading]);

    const deleteTracesMutation = useDeleteTracesMutation();

    // Local, legacy version of trace tag editing modal
    const { showEditTagsModalForTrace, EditTagsModal } = useEditExperimentTraceTags({
      onSuccess: () => invalidateMlflowSearchTracesCache({ queryClient }),
      existingTagKeys: getTracesTagKeys(traceInfos || []),
    });

    // Unified version of trace tag editing modal using shared components
    const { showTagAssignmentModal: showEditTagsModalForTraceUnified, TagAssignmentModal: EditTagsModalUnified } =
      useUnifiedTraceTagsModal({
        componentIdPrefix: 'mlflow.experiment-traces',
        onSuccess: () => invalidateMlflowSearchTracesCache({ queryClient }),
      });

    const deleteTracesAction = useGetDeleteTracesAction({ traceSearchLocations });

    const renderCustomExportTracesToDatasetsModal = ExportTracesToDatasetModal;
    const renderCustomAddToReviewQueueDropdown = AddToReviewQueueDropdown;

    const runJudgeConfiguration = useRunScorerInTracesViewConfiguration();

    const { showRunJudgesModal, RunJudgesModal, JudgesStatusBanner } = useRunJudgesOnTracesConfiguration(
      runJudgeConfiguration.evaluateTraces,
      runJudgeConfiguration.allEvaluations,
      runJudgeConfiguration.subscribeToScorerFinished,
    );

    const traceActions: TraceActions = useMemo(() => {
      return {
        deleteTracesAction,
        exportToEvals: true,
        addToReviewQueue: true,
        // Enable unified tags modal if V4 APIs is enabled
        editTags: shouldUseTracesV4API()
          ? {
              showEditTagsModalForTrace: showEditTagsModalForTraceUnified,
              EditTagsModal: EditTagsModalUnified,
            }
          : {
              showEditTagsModalForTrace,
              EditTagsModal,
            },
        ...(isEvaluatingTracesInDetailsViewEnabled() && {
          runJudgesAction: {
            showRunJudgesModal,
            RunJudgesModal,
          },
        }),
      };
    }, [
      deleteTracesAction,
      showEditTagsModalForTraceUnified,
      EditTagsModalUnified,
      showEditTagsModalForTrace,
      EditTagsModal,
      showRunJudgesModal,
      RunJudgesModal,
    ]);

    const countInfo = useCountInfo({
      experimentIds,
      timeRange,
      loggedModelId,
      traceInfos,
      metadataTraceInfos: evaluatedTraces
        .map((trace) => trace.traceInfo)
        .filter((traceInfo): traceInfo is NonNullable<(typeof evaluatedTraces)[number]['traceInfo']> =>
          Boolean(traceInfo),
        ),
      traceInfosLoading,
      metadataTotalCount: totalCount,
      disabled: isQueryDisabled,
      countSessions: forceGroupBySession,
    });

    const logTelemetryEvent = useLogTelemetryEvent();

    const { data: allTimeTraceCountMetrics, isLoading: allTimeTraceCountLoading } = useTraceMetricsQuery({
      experimentIds: singleExperimentId ? [singleExperimentId] : [],
      viewType: MetricViewType.TRACES,
      metricName: TraceMetricKey.TRACE_COUNT,
      aggregations: [{ aggregation_type: AggregationType.COUNT }],
      enabled:
        shouldUseInfinitePaginatedTraces() &&
        !isQueryDisabled &&
        !!singleExperimentId &&
        !firedCountTelemetryForExperiments.has(singleExperimentId),
    });
    const allTimeTotalCount = allTimeTraceCountMetrics?.data_points?.[0]?.values?.[AggregationType.COUNT];

    useEffect(() => {
      if (
        !allTimeTraceCountLoading &&
        singleExperimentId &&
        !firedCountTelemetryForExperiments.has(singleExperimentId)
      ) {
        firedCountTelemetryForExperiments.add(singleExperimentId);
        logTelemetryEvent({
          componentId: 'mlflow.traces-tab.trace-count',
          componentType: DesignSystemEventProviderComponentTypes.Card,
          componentViewId: singleExperimentId,
          eventType: DesignSystemEventProviderAnalyticsEventTypes.OnView,
          value: JSON.stringify({
            totalTraces: allTimeTotalCount,
          }),
        });
      }
    }, [allTimeTraceCountLoading, allTimeTotalCount, singleExperimentId, logTelemetryEvent]);

    const assessmentCountMetrics = useAssessmentCountMetrics({
      experimentIds,
      timeRange,
      loggedModelId,
      disabled: isQueryDisabled,
    });

    // Loading state:
    // - Show skeleton only during initial metadata loading (or initial time filter loading for empty check)
    // - Once metadata is loaded, keep the table mounted and use loading overlay for subsequent fetches
    const showInitialSkeleton = isMetadataLoading || isInitialTimeFilterLoading;

    // Show loading overlay when fetching new data (but not during initial load)

    const tableError = traceInfosError || metadataError;
    const isTableEmpty = isEmpty && !showInitialSkeleton && !traceInfosLoading && !traceInfosFetching && !tableError;
    // When fetching the next page of infinite results, keep the existing rows visible
    // and preserve scroll position instead of showing the loading skeleton.
    const isTableLoading = !showInitialSkeleton && (traceInfosLoading || (traceInfosFetching && !isFetchingNextPage));

    // Helper function to render the main content based on current state
    const renderMainContent = () => {
      if (!enableTraceInsights && isTableEmpty) {
        return (
          <div css={{ flex: 1, overflowY: 'auto', minHeight: 0 }}>
            <TracesV3EmptyState
              experimentIds={experimentIds}
              loggedModelId={loggedModelId}
              traceSearchLocations={traceSearchLocations}
              isCallDisabled={isQueryDisabled}
            />
            {/* still render the table body container so the trace drawer can open even when
             table is empty (e.g., when navigating directly to a trace via URL parameter) */}
            <div css={{ display: 'none' }}>
              <GenAITracesTableBodyContainer
                experimentId={singleExperimentId}
                allColumns={allColumns}
                currentTraceInfoV3={traceInfos || []}
                currentRunDisplayName={endpointName}
                getTrace={getTrace}
                assessmentInfos={assessmentInfos}
                setFilters={setFilters}
                filters={filters}
                selectedColumns={effectiveColumns}
                preserveColumnOrder={Boolean(columnsOverride)}
                enableRowSelection={enableRowSelection}
                tableSort={effectiveSort}
                onTraceTagsEdit={showEditTagsModalForTrace}
                isTableLoading={isTableLoading}
                isGroupedBySession={forceGroupBySession || isGroupedBySession}
                searchQuery={searchQuery}
                fetchNextPage={fetchNextPage}
                hasNextPage={hasNextPage}
                isFetchingNextPage={isFetchingNextPage}
                assessmentCountMetrics={assessmentCountMetrics}
              />
            </div>
          </div>
        );
      }
      // Default traces view
      return (
        <div
          css={{
            display: 'flex',
            flex: 1,
            overflow: 'hidden',
          }}
        >
          <div
            css={{
              display: 'flex',
              flex: 1,
              overflow: 'hidden',
            }}
          >
            {showInitialSkeleton ? (
              <GenAITracesTableBodySkeleton />
            ) : tableError ? (
              <div
                css={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  width: '100%',
                  height: '100%',
                }}
              >
                <Empty
                  image={<DangerIcon />}
                  title={intl.formatMessage({
                    defaultMessage: 'Fetching traces failed',
                    description: 'Evaluation review > evaluations list > error state title',
                  })}
                  description={
                    isSqlWarehouseTimeoutError(tableError)
                      ? intl.formatMessage({
                          defaultMessage:
                            'The SQL query timed out. Please retry, and if the problem persists, try selecting a larger SQL warehouse.',
                          description:
                            'Evaluation review > evaluations list > SQL warehouse timeout error description with CTA to select larger warehouse',
                        })
                      : tableError.message
                  }
                />
              </div>
            ) : (
              <ContextProviders
                makeHtmlFromMarkdown={makeHtmlFromMarkdown}
                experimentId={singleExperimentId}
                runJudgeConfiguration={runJudgeConfiguration}
              >
                <GenAITracesTableBodyContainer
                  experimentId={singleExperimentId}
                  allColumns={allColumns}
                  currentTraceInfoV3={traceInfos || []}
                  currentRunDisplayName={endpointName}
                  getTrace={getTrace}
                  assessmentInfos={assessmentInfos}
                  setFilters={setFilters}
                  filters={filters}
                  selectedColumns={effectiveColumns}
                  preserveColumnOrder={Boolean(columnsOverride)}
                  enableRowSelection={enableRowSelection}
                  tableSort={effectiveSort}
                  onTraceTagsEdit={showEditTagsModalForTrace}
                  isTableLoading={isTableLoading}
                  isGroupedBySession={forceGroupBySession || isGroupedBySession}
                  searchQuery={searchQuery}
                  fetchNextPage={fetchNextPage}
                  hasNextPage={hasNextPage}
                  isFetchingNextPage={isFetchingNextPage}
                  assessmentCountMetrics={assessmentCountMetrics}
                />
              </ContextProviders>
            )}
          </div>
        </div>
      );
    };

    // Single unified layout with toolbar and content
    const tableContent = (
      <ModelTraceExplorerContextProvider
        renderExportTracesToDatasetsModal={renderCustomExportTracesToDatasetsModal}
        renderAddToReviewQueueDropdown={renderCustomAddToReviewQueueDropdown}
        DrawerComponent={AssistantAwareDrawer}
        drawerWidth={drawerWidth}
        experimentId={singleExperimentId}
      >
        <GenAITracesTableProvider
          experimentId={singleExperimentId}
          getTrace={getTrace}
          isGroupedBySession={forceGroupBySession || isGroupedBySession}
        >
          <div
            css={{
              overflow: 'hidden',
              height: '100%',
              display: 'flex',
              flexDirection: 'column',
            }}
          >
            {preview.active && !bannerDismissed && (
              <SharedViewBanner
                componentId="mlflow.traces.shared_view"
                message={
                  <FormattedMessage
                    defaultMessage="You're viewing a shared view. Your changes won't be saved unless you override your own view."
                    description="Traces page > shared view banner explaining that changes are not persisted while previewing"
                  />
                }
                overrideLabel={
                  <FormattedMessage
                    defaultMessage="Override my view"
                    description="Traces shared view banner > button that adopts the shared view into the user's own view"
                  />
                }
                onOverride={preview.override}
                onDiscard={preview.discard}
                onDismiss={() => setDismissedShareKey(activeShareKey)}
              />
            )}
            <GenAITracesTableToolbar
              pageSource={pageSource}
              experimentId={singleExperimentId}
              searchQuery={searchQuery}
              setSearchQuery={setSearchQuery}
              filters={filters}
              setFilters={setFilters}
              assessmentInfos={assessmentInfos}
              traceInfos={traceInfos}
              tableFilterOptions={tableFilterOptions}
              countInfo={countInfo}
              traceActions={enableRowSelection ? traceActions : undefined}
              tableSort={toolbarTableSort}
              setTableSort={toolbarSetTableSort}
              allColumns={allColumns}
              filterColumns={filterColumns}
              preserveColumnOrder={Boolean(columnsOverride)}
              selectedColumns={toolbarSelectedColumns}
              toggleColumns={toolbarToggleColumns}
              setSelectedColumns={toolbarSetSelectedColumns}
              columnControlsDisabled={preview.active}
              isMetadataLoading={isMetadataLoading}
              metadataError={metadataError}
              usesV4APIs={usesV4APIs}
              addons={
                toolbarAddons ? (
                  <TraceLiveViewStateProvider value={liveSavedViewState}>{toolbarAddons}</TraceLiveViewStateProvider>
                ) : (
                  toolbarAddons
                )
              }
              cornerAddons={
                toolbarCornerAddons ? (
                  <TracePreviewActionsProvider value={previewActions}>
                    <TraceLiveViewStateProvider value={liveSavedViewState}>
                      {toolbarCornerAddons}
                    </TraceLiveViewStateProvider>
                  </TracePreviewActionsProvider>
                ) : (
                  toolbarCornerAddons
                )
              }
              isGroupedBySession={forceGroupBySession || isGroupedBySession}
              forceGroupBySession={forceGroupBySession}
              onToggleSessionGrouping={columnsOverride ? undefined : onToggleSessionGrouping}
              onDetectIssues={disableActions ? undefined : () => setIsIssueDetectionModalOpen(true)}
            />
            {JudgesStatusBanner}
            {renderMainContent()}
          </div>
          {!disableActions && isIssueDetectionModalOpen && (
            <IssueDetectionModal
              key={singleExperimentId}
              onClose={() => setIsIssueDetectionModalOpen(false)}
              experimentId={singleExperimentId}
              initialSelectedTraceIds={Object.entries(rowSelection)
                .filter(([, isSelected]) => isSelected)
                .map(([traceId]) => traceId)}
              availableTraceIds={traceInfos?.map((trace) => trace.trace_id) ?? []}
              defaultGroupBySession={forceGroupBySession || isGroupedBySession}
            />
          )}
        </GenAITracesTableProvider>
      </ModelTraceExplorerContextProvider>
    );

    let content = tableContent;
    if (
      shouldEnableModelTraceExplorerCustomTraceView() &&
      singleExperimentId &&
      existingCustomViewDefinition === undefined
    ) {
      content = (
        <React.Suspense fallback={tableContent}>
          <LazyExperimentCustomViewProvider key={singleExperimentId} experimentId={singleExperimentId}>
            {tableContent}
          </LazyExperimentCustomViewProvider>
        </React.Suspense>
      );
    }

    // If we're already inside an external provider (e.g., from SelectTracesModal),
    // don't create a new provider to avoid shadowing the parent's selection state
    if (hasExternalProvider) {
      return content;
    }

    return (
      <GenAiTraceTableRowSelectionProvider rowSelection={rowSelection} setRowSelection={setRowSelection}>
        {content}
      </GenAiTraceTableRowSelectionProvider>
    );
  },
);

export const TracesV3Logs = TracesV3LogsImpl;
