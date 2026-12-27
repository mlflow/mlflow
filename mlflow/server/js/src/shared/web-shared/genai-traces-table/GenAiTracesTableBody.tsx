import type { RowSelectionState, OnChangeFn, ColumnDef, Row } from '@tanstack/react-table';
import { getCoreRowModel, getSortedRowModel } from '@tanstack/react-table';
import { useVirtualizer } from '@tanstack/react-virtual';
import { isNil } from 'lodash';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Empty, SearchIcon, Table, TableSkeletonRows, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';
import { isV4TraceId } from '../model-trace-explorer/ModelTraceExplorer.utils';
import { shouldUseUnifiedModelTraceComparisonUI } from '../model-trace-explorer/FeatureUtils';
import type { ModelTraceInfoV3 } from '../model-trace-explorer/ModelTrace.types';
import { useReactTable_unverifiedWithReact18 as useReactTable } from '../react-table/useReactTable';

import { GenAITracesTableBodySkeleton } from './GenAITracesTableBodySkeleton';
import { GenAITracesTableContext } from './GenAITracesTableContext';
import { sortColumns, sortGroupedColumns } from './GenAiTracesTable.utils';
import { getColumnConfig } from './GenAiTracesTableBody.utils';
import { MemoizedGenAiTracesTableBodyRows } from './GenAiTracesTableBodyRows';
import { MemoizedGenAiTracesTableSessionGroupedRows } from './GenAiTracesTableSessionGroupedRows';
import { GenAiTracesTableHeader } from './GenAiTracesTableHeader';
import { groupTracesBySessionForTable } from './utils/SessionGroupingUtils';
import { HeaderCellRenderer } from './cellRenderers/HeaderCellRenderer';
import type { GetTraceFunction } from './hooks/useGetTrace';
import {
  createAssessmentColumnId,
  EXECUTION_DURATION_COLUMN_ID,
  INPUTS_COLUMN_ID,
  REQUEST_TIME_COLUMN_ID,
  RESPONSE_COLUMN_ID,
  SESSION_COLUMN_ID,
  SERVER_SORTABLE_INFO_COLUMNS,
  TRACE_ID_COLUMN_ID,
} from './hooks/useTableColumns';
import {
  type RunEvaluationTracesDataEntry,
  type EvaluationsOverviewTableSort,
  TracesTableColumnType,
  type AssessmentAggregates,
  type AssessmentCountMetrics,
  type AssessmentFilter,
  type AssessmentInfo,
  type AssessmentValueType,
  type EvalTraceComparisonEntry,
  type SaveAssessmentsQuery,
  type TracesTableColumn,
  TracesTableColumnGroup,
} from './types';
import { getAssessmentAggregates, buildAggregatesFromCountMetrics } from './utils/AggregationUtils';
import { escapeCssSpecialCharacters } from './utils/DisplayUtils';
import { getExperimentIdFromTraceLocation, getRowIdFromEvaluation, RESULT_ASSESSMENT_NAME } from './utils/TraceUtils';
import { TestCaseDetail } from './TestCaseDetail';

const GenAITraceComparisonModal = React.lazy(() =>
  import('./components/GenAITraceComparisonModal').then((m) => ({ default: m.GenAITraceComparisonModal })),
);
const GenAiEvaluationTracesReviewModal = React.lazy(() =>
  import('./components/GenAiEvaluationTracesReviewModal').then((m) => ({
    default: m.GenAiEvaluationTracesReviewModal,
  })),
);

export const GenAiTracesTableBody = React.memo(
  // eslint-disable-next-line react-component-name/react-component-name -- TODO(FEINF-4716)
  ({
    experimentId,
    selectedColumns,
    evaluations,
    selectedEvaluationId,
    selectedAssessmentInfos,
    assessmentInfos,
    assessmentFilters,
    tableSort,
    onChangeEvaluationId,
    getRunColor,
    runUuid,
    runDisplayName,
    compareToRunUuid,
    compareToRunDisplayName,
    rowSelection,
    setRowSelection,
    exportToEvalsInstanceEnabled = false,
    getTrace,
    toggleAssessmentFilter,
    saveAssessmentsQuery,
    disableAssessmentTooltips,
    onTraceTagsEdit,
    enableRowSelection,
    enableGrouping = false,
    preserveColumnOrder = false,
    allColumns,
    isTableLoading,
    isGroupedBySession,
    searchQuery,
    fetchNextPage,
    hasNextPage,
    isFetchingNextPage,
    assessmentCountMetrics,
    compareAssessmentCountMetrics,
    regressionTestMode = false,
  }: {
    experimentId?: string;
    selectedColumns: TracesTableColumn[];
    evaluations: EvalTraceComparisonEntry[];
    selectedEvaluationId: string | undefined;
    selectedAssessmentInfos: AssessmentInfo[];
    assessmentInfos: AssessmentInfo[];
    assessmentFilters: AssessmentFilter[];
    tableSort: EvaluationsOverviewTableSort | undefined;
    onChangeEvaluationId: (evaluationId: string | undefined, traceInfo?: ModelTraceInfoV3) => void;
    getRunColor?: (runUuid: string) => string;
    // Current run
    runUuid?: string;
    runDisplayName?: string;
    // Other run
    compareToRunUuid?: string;
    compareToRunDisplayName?: string;
    rowSelection?: RowSelectionState;
    setRowSelection?: OnChangeFn<RowSelectionState>;
    exportToEvalsInstanceEnabled?: boolean;
    getTrace?: GetTraceFunction;
    toggleAssessmentFilter: (
      assessmentName: string,
      filterValue: AssessmentValueType,
      run: string,
      filterType?: AssessmentFilter['filterType'],
    ) => void;
    saveAssessmentsQuery?: SaveAssessmentsQuery;
    disableAssessmentTooltips?: boolean;
    onTraceTagsEdit?: (trace: ModelTraceInfoV3) => void;
    enableRowSelection?: boolean;
    enableGrouping?: boolean;
    preserveColumnOrder?: boolean;
    allColumns: TracesTableColumn[];
    isTableLoading?: boolean;
    isGroupedBySession?: boolean;
    /** When set, matching text in the Request column is highlighted. */
    searchQuery?: string;
    // Infinite scroll props (active when shouldUseInfinitePaginatedTraces is true)
    fetchNextPage?: () => void;
    hasNextPage?: boolean;
    isFetchingNextPage?: boolean;
    // Server-side assessment count data (active when shouldUseInfinitePaginatedTraces is true)
    assessmentCountMetrics?: AssessmentCountMetrics;
    compareAssessmentCountMetrics?: AssessmentCountMetrics;
    // Regression-test mode: open the test-case detail drawer instead of the
    // trace review. Defaults to false so ordinary evaluation runs are unaffected.
    regressionTestMode?: boolean;
  }) => {
    const intl = useIntl();
    const { theme } = useDesignSystemTheme();
    const [collapsedHeader, setCollapsedHeader] = useState(false);
    const lastSelectedRowIdRef = useRef<string | null>(null);
    const lastSelectedSessionIdRef = useRef<string | null>(null);
    // Track which sessions are expanded (collapsed by default)
    const [expandedSessions, setExpandedSessions] = useState<Set<string>>(new Set());

    const toggleSessionExpanded = React.useCallback((sessionId: string) => {
      setExpandedSessions((prev) => {
        const next = new Set(prev);
        if (next.has(sessionId)) {
          next.delete(sessionId);
        } else {
          next.add(sessionId);
        }
        return next;
      });
    }, []);

    const isComparing = !isNil(compareToRunUuid);

    const evaluationInputs = useMemo(
      () => selectedColumns.filter((col) => col.type === TracesTableColumnType.INPUT),
      [selectedColumns],
    );

    const sortedGroupedColumns = useMemo(
      () =>
        preserveColumnOrder ? selectedColumns : sortGroupedColumns(selectedColumns, isComparing, isGroupedBySession),
      [selectedColumns, isComparing, isGroupedBySession, preserveColumnOrder],
    );

    const { columns } = useMemo(() => {
      if (!enableGrouping) {
        // Return flat columns without grouping
        const columnsList = selectedColumns.map((col) =>
          getColumnConfig(col, {
            evaluationInputs,
            isComparing,
            theme,
            intl,
            experimentId,
            onChangeEvaluationId,
            onTraceTagsEdit,
            regressionTestMode,
          }),
        );

        if (regressionTestMode) {
          const typeById = new Map(selectedColumns.map((col) => [String(col.id), col.type]));
          // Render order only (which columns are visible by default is decided
          // separately by the caller). Lead columns first, then unhidden metadata,
          // then "Result" as the left-most assessment, then any other assessments.
          const resultColumnId = createAssessmentColumnId(RESULT_ASSESSMENT_NAME);
          const columnRank = (col: ColumnDef<EvalTraceComparisonEntry>) => {
            const id = String(col.id);
            if (id === TRACE_ID_COLUMN_ID) return 0;
            if (typeById.get(id) === TracesTableColumnType.INPUT || id === INPUTS_COLUMN_ID) return 1;
            if (id === RESPONSE_COLUMN_ID) return 2;
            if (id === EXECUTION_DURATION_COLUMN_ID) return 3;
            if (id === resultColumnId) return 5;
            if (typeById.get(id) === TracesTableColumnType.ASSESSMENT) return 6;
            return 4;
          };
          return {
            columns: columnsList.sort((a, b) => columnRank(a) - columnRank(b)),
          };
        }

        return { columns: preserveColumnOrder ? columnsList : sortColumns(columnsList, selectedColumns) };
      }

      // Create a map of group IDs to their column arrays
      const groupColumns = new Map<TracesTableColumnGroup, ColumnDef<EvalTraceComparisonEntry>[]>();

      sortedGroupedColumns.forEach((col) => {
        // Get the group for this column, defaulting to 'Info' if not specified
        const groupId = col.group || TracesTableColumnGroup.INFO;

        // Initialize the group's columns array if it doesn't exist
        if (!groupColumns.has(groupId)) {
          groupColumns.set(groupId, []);
        }

        // or branch of this should never get hit
        (groupColumns.get(groupId) || []).push(
          getColumnConfig(col, {
            evaluationInputs,
            isComparing,
            theme,
            intl,
            experimentId,
            onChangeEvaluationId,
            onTraceTagsEdit,
            regressionTestMode,
          }),
        );
      });

      // Convert the map to an array of column groups and sort columns within each group
      const topLevelColumns: ColumnDef<EvalTraceComparisonEntry>[] = Array.from(groupColumns.entries()).map(
        ([groupId, columns]) => ({
          header: HeaderCellRenderer,
          meta: {
            groupId,
            visibleCount: columns.length,
            totalCount: allColumns.filter((col) => col.group === groupId).length,
            enableGrouping,
          },
          id: `${groupId}-group`,
          columns,
        }),
      );

      return { columns: topLevelColumns };
    }, [
      sortedGroupedColumns,
      preserveColumnOrder,
      selectedColumns,
      evaluationInputs,
      isComparing,
      onChangeEvaluationId,
      theme,
      intl,
      experimentId,
      onTraceTagsEdit,
      enableGrouping,
      allColumns,
      regressionTestMode,
    ]);

    const { setTable, setSelectedRowIds } = React.useContext(GenAITracesTableContext);

    // Compute grouped rows when session grouping is enabled
    const { groupedRows, traceIdToTurnMap } = useMemo(
      () =>
        isGroupedBySession
          ? groupTracesBySessionForTable(evaluations, expandedSessions, isComparing)
          : { groupedRows: [], traceIdToTurnMap: {} },
      [isGroupedBySession, evaluations, expandedSessions, isComparing],
    );

    const table = useReactTable<EvalTraceComparisonEntry & { multiline?: boolean }>(
      'js/packages/web-shared/src/genai-traces-table/GenAiTracesTableBody.tsx',
      {
        data: evaluations,
        columns,
        getCoreRowModel: getCoreRowModel(),
        getSortedRowModel: getSortedRowModel(),
        enableColumnResizing: true,
        columnResizeMode: 'onChange',
        enableRowSelection,
        enableMultiSort: true,
        state: {
          rowSelection,
        },
        meta: {
          getRunColor,
          traceIdToTurnMap,
          searchQuery,
        },
        onRowSelectionChange: setRowSelection,
        getRowId: (row) => getRowIdFromEvaluation(row.currentRunValue),
      },
    );

    const rowSelectionChangeHandler = useCallback(
      (row: Row<EvalTraceComparisonEntry>, event: unknown) => {
        const defaultHandler = row.getToggleSelectedHandler();
        const eventWithShiftKey = event as KeyboardEvent & MouseEvent;
        const isShiftPressed = Boolean(eventWithShiftKey?.shiftKey);
        const currentSelectionState = table.getState().rowSelection ?? {};
        const isDeselecting = row.getIsSelected();
        const isOnlySelectedRow =
          isDeselecting && Object.keys(currentSelectionState).length === 1 && currentSelectionState[row.id];

        if (!isShiftPressed || !lastSelectedRowIdRef.current) {
          defaultHandler(event);
          lastSelectedRowIdRef.current = isOnlySelectedRow ? null : row.id;
          return;
        }

        const allRows = table.getRowModel().rows;
        const anchorIndex = allRows.findIndex((tableRow) => tableRow.id === lastSelectedRowIdRef.current);
        const currentIndex = allRows.findIndex((tableRow) => tableRow.id === row.id);

        if (anchorIndex === -1 || currentIndex === -1) {
          defaultHandler(event);
          lastSelectedRowIdRef.current = isOnlySelectedRow ? null : row.id;
          return;
        }

        const [start, end] = anchorIndex <= currentIndex ? [anchorIndex, currentIndex] : [currentIndex, anchorIndex];
        const updatedSelection: RowSelectionState = { ...currentSelectionState };

        for (let index = start; index <= end; index += 1) {
          const targetRow = allRows[index];

          if (!targetRow.getCanSelect()) {
            continue;
          }

          if (isDeselecting) {
            delete updatedSelection[targetRow.id];
          } else {
            updatedSelection[targetRow.id] = true;
          }
        }

        table.setRowSelection(updatedSelection);
        lastSelectedRowIdRef.current = Object.keys(updatedSelection).length === 0 ? null : row.id;
      },
      [table],
    );

    const onToggleSessionSelection = useCallback(
      (sessionId: string, traces: ModelTraceInfoV3[], event: unknown) => {
        const traceIds = traces.map((t) => t.trace_id);
        const currentSelection = table.getState().rowSelection ?? {};
        const isDeselecting = traceIds.every((id) => currentSelection[id]);

        // Support shift+click to select a range of sessions
        const eventWithShiftKey = event as KeyboardEvent & MouseEvent;
        const isShiftPressed = Boolean(eventWithShiftKey?.shiftKey);

        if (isShiftPressed && lastSelectedSessionIdRef.current) {
          // Find session headers in groupedRows for range selection
          const sessionHeaders = groupedRows.filter(
            (r): r is (typeof groupedRows)[number] & { type: 'sessionHeader' } => r.type === 'sessionHeader',
          );
          const anchorIndex = sessionHeaders.findIndex((h) => h.sessionId === lastSelectedSessionIdRef.current);
          const currentIndex = sessionHeaders.findIndex((h) => h.sessionId === sessionId);

          if (anchorIndex !== -1 && currentIndex !== -1) {
            const [start, end] =
              anchorIndex <= currentIndex ? [anchorIndex, currentIndex] : [currentIndex, anchorIndex];
            const updatedSelection: RowSelectionState = { ...currentSelection };

            for (let index = start; index <= end; index += 1) {
              const header = sessionHeaders[index];
              header.traces.forEach((t) => {
                if (isDeselecting) {
                  delete updatedSelection[t.trace_id];
                } else {
                  updatedSelection[t.trace_id] = true;
                }
              });
            }

            table.setRowSelection(updatedSelection);
            lastSelectedSessionIdRef.current = Object.keys(updatedSelection).length === 0 ? null : sessionId;
            return;
          }
        }

        // Default: toggle single session
        const updatedSelection: RowSelectionState = { ...currentSelection };
        traceIds.forEach((id) => {
          if (isDeselecting) {
            delete updatedSelection[id];
          } else {
            updatedSelection[id] = true;
          }
        });

        table.setRowSelection(updatedSelection);

        // Update anchor: clear if nothing is selected after deselecting
        const hasSelectionAfter = Object.keys(updatedSelection).length > 0;
        lastSelectedSessionIdRef.current = hasSelectionAfter ? sessionId : null;
      },
      [table, groupedRows],
    );

    // Need to check if rowSelection is undefined, otherwise getIsAllRowsSelected throws an error
    const allRowSelected = rowSelection !== undefined && table.getIsAllRowsSelected();
    const someRowSelected = table.getIsSomeRowsSelected();

    useEffect(() => {
      setTable(table);

      return () => setTable(undefined);
    }, [table, setTable]);

    useEffect(() => {
      if (enableRowSelection) {
        setSelectedRowIds(table.getSelectedRowModel().rows.map((r) => r.id));
      }
    }, [table, rowSelection, setSelectedRowIds, enableRowSelection]);

    useEffect(() => {
      if (!enableRowSelection) {
        lastSelectedRowIdRef.current = null;
        lastSelectedSessionIdRef.current = null;
        return;
      }

      if (!rowSelection || Object.keys(rowSelection).length === 0) {
        lastSelectedRowIdRef.current = null;
        lastSelectedSessionIdRef.current = null;
      }
    }, [rowSelection, enableRowSelection]);

    // When the table is empty.
    const emptyDescription = intl.formatMessage({
      defaultMessage: ' No traces found. Try clearing your active filters to see more traces.',
      description: 'Text displayed when no traces are found in the trace review page',
    });

    const emptyComponent = <Empty description={emptyDescription} image={<SearchIcon />} />;
    const isEmpty = (): boolean => table.getRowModel().rows.length === 0;

    // Updating sorting when the prop changes.
    useEffect(() => {
      // Only do client-side sorting for columns that are not supported by the server.
      if (!tableSort || SERVER_SORTABLE_INFO_COLUMNS.includes(tableSort.key)) {
        table.setSorting([]);
        return;
      }

      if (tableSort.key === SESSION_COLUMN_ID) {
        table.setSorting([
          {
            id: tableSort.key,
            desc: !tableSort.asc,
          },
          {
            id: REQUEST_TIME_COLUMN_ID,
            desc: false,
          },
        ]);
      } else {
        table.setSorting([
          {
            id: tableSort.key,
            desc: !tableSort.asc,
          },
        ]);
      }
    }, [tableSort, table]);

    const { rows } = table.getRowModel();

    // The virtualizer needs to know the scrollable container element
    const tableContainerRef = React.useRef<HTMLDivElement>(null);

    // Use grouped rows count when session grouping is enabled, otherwise use regular rows
    const virtualizerRowCount = isGroupedBySession ? groupedRows.length : rows.length;

    const rowVirtualizer = useVirtualizer({
      count: virtualizerRowCount,
      estimateSize: () => 120, // estimate row height for accurate scrollbar dragging
      getScrollElement: () => tableContainerRef.current,
      measureElement:
        typeof window !== 'undefined' && navigator.userAgent.indexOf('Firefox') === -1
          ? (element) => element?.getBoundingClientRect().height
          : undefined,
      overscan: 10,
    });

    const virtualItems = rowVirtualizer.getVirtualItems();
    const virtualizerTotalSize = rowVirtualizer.getTotalSize();
    const tableHeaderGroups = table.getHeaderGroups();
    const columnSizingInfo = table.getState().columnSizingInfo;

    const columnSizeInfo = table.getState().columnSizingInfo;

    /**
     * Instead of calling `column.getSize()` on every render for every header
     * and especially every data cell (very expensive),
     * we will calculate all column sizes at once at the root table level in a useMemo
     * and pass the column sizes down as CSS variables to the <table> element.
     */
    const { columnSizeVars, tableWidth } = useMemo(() => {
      const colSizes: { [key: string]: string } = {};
      tableHeaderGroups.forEach((headerGroup) => {
        headerGroup.headers.forEach((header) => {
          colSizes[`--header-${escapeCssSpecialCharacters(header.column.id)}-size`] = header.getSize() + 'px';
        });
      });

      // Calculate the total width of the table by adding up the width of all columns.
      let tableWidth = 0;
      if (rows.length > 0) {
        const row = rows[0] as Row<EvalTraceComparisonEntry>;
        const cells = row.getVisibleCells();
        cells.forEach((cell) => {
          colSizes[`--col-${escapeCssSpecialCharacters(cell.column.id)}-size`] = cell.column.getSize() + 'px';
          tableWidth += cell.column.getSize();
        });
      }

      return { columnSizeVars: colSizes, tableWidth: tableWidth + 'px' };
      // columnSizingInfo is not directly referenced but is needed to trigger recalculation
      // when columns are resized, since getSize() reads from this state internally.
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [tableHeaderGroups, rows, columnSizingInfo]);

    // Compute assessment aggregates.
    // When server-side assessment count metrics are available (infinite pagination),
    // use them for categorical assessments to get accurate counts across all traces.
    const assessmentNameToAggregates = useMemo(() => {
      const result: Record<string, AssessmentAggregates> = {};
      const currentData = !assessmentCountMetrics?.isLoading ? assessmentCountMetrics?.data : undefined;
      const otherData = !compareAssessmentCountMetrics?.isLoading ? compareAssessmentCountMetrics?.data : undefined;
      for (const assessmentInfo of selectedAssessmentInfos) {
        // The synthetic "Result" assessment exists only on the loaded traces (no
        // server-side count metric), so always aggregate it from the traces;
        // metric-based counts would be empty (0%).
        if (currentData && assessmentInfo.dtype !== 'unknown' && assessmentInfo.name !== RESULT_ASSESSMENT_NAME) {
          result[assessmentInfo.name] = buildAggregatesFromCountMetrics(
            assessmentInfo,
            currentData,
            assessmentFilters,
            otherData,
          );
        } else {
          result[assessmentInfo.name] = getAssessmentAggregates(assessmentInfo, evaluations, assessmentFilters);
        }
      }
      return result;
    }, [
      selectedAssessmentInfos,
      evaluations,
      assessmentFilters,
      assessmentCountMetrics,
      compareAssessmentCountMetrics,
    ]);

    const evalEntryMatchesEvaluationId = useCallback((evaluationId: string, entry?: RunEvaluationTracesDataEntry) => {
      if (isV4TraceId(evaluationId) && entry?.fullTraceId === evaluationId) {
        return true;
      }
      return entry?.evaluationId === evaluationId;
    }, []);

    // Find the selected evaluation entry to derive experimentId and comparison trace IDs.
    const selectedEvaluation = useMemo(() => {
      if (!selectedEvaluationId) {
        return undefined;
      }
      return evaluations.find(
        (entry) =>
          evalEntryMatchesEvaluationId(selectedEvaluationId, entry.currentRunValue) ||
          evalEntryMatchesEvaluationId(selectedEvaluationId, entry.otherRunValue),
      );
    }, [selectedEvaluationId, evaluations, evalEntryMatchesEvaluationId]);

    // Derive experimentId from the selected evaluation's trace_location, falling back to the prop
    const selectedEvaluationExperimentId = useMemo(
      () =>
        getExperimentIdFromTraceLocation(selectedEvaluation?.currentRunValue?.traceInfo?.trace_location) ??
        getExperimentIdFromTraceLocation(selectedEvaluation?.otherRunValue?.traceInfo?.trace_location) ??
        experimentId,
      [selectedEvaluation, experimentId],
    );

    // Get the trace IDs for the comparison modal.
    // TODO: after the new comparison modal is rolled out, we can remove the comparison capabilities from <GenAiEvaluationTracesReviewModal>
    const comparedTraceIds = useMemo(() => {
      if (!shouldUseUnifiedModelTraceComparisonUI()) {
        return null;
      }

      if (selectedEvaluation?.otherRunValue?.fullTraceId && selectedEvaluation?.currentRunValue?.fullTraceId) {
        return [selectedEvaluation.currentRunValue.fullTraceId, selectedEvaluation.otherRunValue.fullTraceId];
      }
      return null;
    }, [selectedEvaluation]);

    const handleScrollForInfiniteFetch = useCallback(
      (e: React.UIEvent<HTMLDivElement>) => {
        if (!fetchNextPage || !hasNextPage || isFetchingNextPage) return;
        const { scrollHeight, scrollTop, clientHeight } = e.currentTarget;
        if (scrollHeight - scrollTop - clientHeight < 200) {
          fetchNextPage();
        }
      },
      [fetchNextPage, hasNextPage, isFetchingNextPage],
    );

    // Auto-fetch next page while the container isn't tall enough to scroll
    useEffect(() => {
      const container = tableContainerRef.current;
      if (!container || !fetchNextPage || !hasNextPage || isFetchingNextPage) return;
      if (container.scrollHeight <= container.clientHeight) {
        fetchNextPage();
      }
    }, [fetchNextPage, hasNextPage, isFetchingNextPage, virtualizerTotalSize]);

    return (
      <>
        <div
          className="container"
          ref={tableContainerRef}
          onScroll={handleScrollForInfiniteFetch}
          css={{
            height: '100%',
            position: 'relative',
            overflowY: 'auto',
            overflowX: 'auto',
          }}
        >
          <Table
            css={{
              width: tableWidth,
              minWidth: '100%',
              ...columnSizeVars, // Define column sizes on the <table> element
            }}
            empty={isEmpty() && !isTableLoading ? emptyComponent : undefined}
            someRowsSelected={enableRowSelection ? someRowSelected || allRowSelected : undefined}
          >
            <GenAiTracesTableHeader
              headerGroups={table.getHeaderGroups()}
              enableRowSelection={enableRowSelection}
              enableGrouping={enableGrouping}
              selectedAssessmentInfos={selectedAssessmentInfos}
              assessmentNameToAggregates={assessmentNameToAggregates}
              assessmentFilters={assessmentFilters}
              toggleAssessmentFilter={toggleAssessmentFilter}
              runDisplayName={runDisplayName}
              compareToRunUuid={compareToRunUuid}
              compareToRunDisplayName={compareToRunDisplayName}
              disableAssessmentTooltips={disableAssessmentTooltips}
              collapsedHeader={collapsedHeader}
              setCollapsedHeader={setCollapsedHeader}
              isComparing={isComparing}
              allRowSelected={allRowSelected}
              someRowSelected={someRowSelected}
              toggleAllRowsSelectedHandler={table.getToggleAllRowsSelectedHandler}
            />
            {isTableLoading ? (
              <GenAITracesTableBodySkeleton table={table} />
            ) : isGroupedBySession ? (
              <MemoizedGenAiTracesTableSessionGroupedRows
                rows={rows}
                groupedRows={groupedRows}
                isComparing={isComparing}
                enableRowSelection={enableRowSelection}
                virtualItems={virtualItems}
                virtualizerTotalSize={virtualizerTotalSize}
                virtualizerMeasureElement={rowVirtualizer.measureElement}
                rowSelectionState={rowSelection}
                selectedColumns={sortedGroupedColumns}
                expandedSessions={expandedSessions}
                toggleSessionExpanded={toggleSessionExpanded}
                onToggleSessionSelection={onToggleSessionSelection}
                experimentId={experimentId}
                getRunColor={getRunColor}
                runUuid={runUuid}
                compareToRunUuid={compareToRunUuid}
                rowSelectionChangeHandler={rowSelectionChangeHandler}
                searchQuery={searchQuery}
              />
            ) : (
              <MemoizedGenAiTracesTableBodyRows
                rows={rows}
                isComparing={isComparing}
                enableRowSelection={enableRowSelection}
                virtualItems={virtualItems}
                virtualizerTotalSize={virtualizerTotalSize}
                virtualizerMeasureElement={rowVirtualizer.measureElement}
                rowSelectionState={rowSelection}
                selectedColumns={selectedColumns}
                rowSelectionChangeHandler={rowSelectionChangeHandler}
              />
            )}
            {isFetchingNextPage && <TableSkeletonRows table={table} />}
          </Table>
        </div>
        <React.Suspense fallback={null}>
          {/* Regression-test mode takes priority: it shows the single test-case
              drawer and doesn't support trace comparison. */}
          {regressionTestMode ? (
            selectedEvaluationId &&
            selectedEvaluation &&
            (() => {
              // Walk the rows to wire prev/next through the test cases.
              const curId = selectedEvaluation.currentRunValue?.evaluationId;
              const idx = rows.findIndex((row) => row.original?.currentRunValue?.evaluationId === curId);
              const evalIdAt = (j: number) => rows[j]?.original?.currentRunValue?.evaluationId;
              return (
                <TestCaseDetail
                  evaluation={selectedEvaluation}
                  experimentId={selectedEvaluationExperimentId ?? experimentId}
                  assessmentInfos={assessmentInfos}
                  onClose={() => onChangeEvaluationId(undefined)}
                  onPrev={idx > 0 ? () => onChangeEvaluationId(evalIdAt(idx - 1)) : undefined}
                  onNext={idx >= 0 && idx < rows.length - 1 ? () => onChangeEvaluationId(evalIdAt(idx + 1)) : undefined}
                />
              );
            })()
          ) : comparedTraceIds && shouldUseUnifiedModelTraceComparisonUI() ? (
            <GenAITraceComparisonModal
              traceIds={comparedTraceIds}
              onClose={() => onChangeEvaluationId(undefined)}
              // prettier-ignore
            />
          ) : (
            selectedEvaluationId &&
            selectedEvaluationExperimentId && (
              <GenAiEvaluationTracesReviewModal
                experimentId={selectedEvaluationExperimentId}
                runUuid={runUuid}
                runDisplayName={runDisplayName}
                otherRunDisplayName={compareToRunDisplayName}
                evaluations={rows.map((row) => row.original)}
                selectedEvaluationId={selectedEvaluationId}
                onChangeEvaluationId={onChangeEvaluationId}
                exportToEvalsInstanceEnabled={exportToEvalsInstanceEnabled}
                assessmentInfos={assessmentInfos}
                getTrace={getTrace}
                saveAssessmentsQuery={saveAssessmentsQuery}
              />
            )
          )}
        </React.Suspense>
      </>
    );
  },
);
