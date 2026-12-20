import React, { forwardRef, useCallback, useEffect, useImperativeHandle, useMemo, useRef, useState } from 'react';
import type { RunInfoEntity } from '@mlflow/mlflow/src/experiment-tracking/types';
import type { ScrollParams } from 'react-virtualized';
import { AutoSizer, Grid } from 'react-virtualized';
import { Link } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import Routes from '@mlflow/mlflow/src/experiment-tracking/routes';
import Utils from '@mlflow/mlflow/src/common/utils/Utils';
import { Tooltip, useDesignSystemTheme } from '@databricks/design-system';

export type CompareRunMetricTableRef = {
  setScrollLeft: (scrollLeft: number) => void;
};

export type CompareRunMetricTableProps = {
  colWidth: number;
  experimentIds: string[];
  runInfos: RunInfoEntity[];
  metricRows: {
    key: string;
    highlightDiff: boolean;
    values: number[];
  }[];
  onScroll: (params: ScrollParams) => unknown;
};

export const CompareRunMetricTable = forwardRef<CompareRunMetricTableRef, CompareRunMetricTableProps>(
  function CompareRunMetricTable(props, ref) {
    const rowHeight = 45;
    const tableMaxHeight = 300;
    const headerRef = useRef<Grid | null>(null);
    const bodyRef = useRef<Grid | null>(null);
    const [hoveredSet, setHoveredSet] = useState<{ row: number; column: number }[]>([]);

    const { tableHeight, columnCount } = useMemo(
      () => ({
        tableHeight: Math.min(rowHeight * props.metricRows.length, tableMaxHeight),
        columnCount: Math.max(...props.metricRows.map((e) => e.values.length)),
      }),
      [rowHeight, tableMaxHeight, props.metricRows],
    );

    const isHovered = useCallback(
      (row?: number, column?: number) => {
        return hoveredSet.some(
          (e) => (row === undefined || e.row === row) && (column === undefined || e.column === column),
        );
      },
      [hoveredSet],
    );

    const addHoveredEntry = useCallback((row: number, column: number) => {
      setHoveredSet((previous) =>
        previous.some((entry) => entry.row === row && entry.column === column)
          ? previous
          : [...previous, { row, column }],
      );
    }, []);

    const removeHoveredEntry = useCallback((row: number, column: number) => {
      setHoveredSet((previous) => previous.filter((entry) => entry.row !== row || entry.column !== column));
    }, []);

    const synchronize = useCallback(() => {
      if (headerRef.current && bodyRef.current) {
        headerRef.current.scrollToPosition({
          scrollTop: bodyRef.current.state.scrollTop,
          scrollLeft: 0,
        });
      }
    }, []);

    const onScroll = useCallback(
      (params: ScrollParams) => {
        synchronize();
        props.onScroll(params);
      },
      [props, synchronize],
    );

    useImperativeHandle(
      ref,
      () => ({
        setScrollLeft: (scrollLeft: number) => {
          if (bodyRef.current && bodyRef.current.state.scrollLeft !== scrollLeft) {
            bodyRef.current?.scrollToPosition({
              scrollLeft,
              scrollTop: bodyRef.current.state.scrollTop,
            });
          }
        },
      }),
      [],
    );

    const headerCellRenderer = useCallback(
      ({ rowIndex, key, style }: { rowIndex: number; key: string; style: React.CSSProperties }) => (
        <CompareRunMetricTableHeaderCell
          key={key}
          style={style}
          rowIndex={rowIndex}
          onMouseEnter={addHoveredEntry}
          onMouseLeave={removeHoveredEntry}
          highlightDiff={props.metricRows[rowIndex].highlightDiff}
          metricRowKey={props.metricRows[rowIndex].key}
          metricPageRoute={Routes.getMetricPageRoute(
            props.runInfos
              .map((info) => info.runUuid)
              .filter((_uuid, idx) => props.metricRows[rowIndex].values[idx] !== undefined),
            props.metricRows[rowIndex].key,
            props.experimentIds,
          )}
        />
      ),
      [addHoveredEntry, removeHoveredEntry, props],
    );

    const bodyCellRenderer = useCallback(
      ({
        columnIndex,
        rowIndex,
        key,
        style,
      }: {
        columnIndex: number;
        rowIndex: number;
        key: string;
        style: React.CSSProperties;
      }) => (
        <CompareRunMetricTableBodyCell
          key={key}
          style={style}
          rowIndex={rowIndex}
          columnIndex={columnIndex}
          onMouseEnter={addHoveredEntry}
          onMouseLeave={removeHoveredEntry}
          formattedMetric={Utils.formatMetric(props.metricRows[rowIndex].values[columnIndex])}
          highlightDiff={props.metricRows[rowIndex].highlightDiff}
          rowHovered={isHovered(rowIndex, undefined)}
        />
      ),
      [addHoveredEntry, removeHoveredEntry, isHovered, props],
    );

    return (
      <div
        css={{
          display: 'flex',
          flexDirection: 'row',
        }}
      >
        <div
          css={{
            width: `${props.colWidth}px`,
            display: 'flex',
          }}
        >
          <Grid
            ref={headerRef}
            style={{ overflow: 'hidden' }}
            width={props.colWidth}
            height={tableHeight}
            rowCount={props.metricRows.length}
            rowHeight={rowHeight}
            columnCount={1}
            columnWidth={props.colWidth}
            cellRenderer={headerCellRenderer}
          />
        </div>
        <div
          css={{
            flex: '1',
            display: 'flex',
          }}
        >
          <AutoSizer>
            {({ width }) => (
              <Grid
                ref={bodyRef}
                onScroll={onScroll}
                width={width}
                height={tableHeight}
                rowCount={props.metricRows.length}
                rowHeight={rowHeight}
                columnCount={columnCount}
                columnWidth={props.colWidth}
                cellRenderer={bodyCellRenderer}
              />
            )}
          </AutoSizer>
        </div>
      </div>
    );
  },
);

interface CompareRunMetricTableHeaderCellProps {
  rowIndex: number;
  style: React.CSSProperties;
  highlightDiff: boolean;
  metricRowKey: string;
  metricPageRoute: string;
  onMouseEnter: (row: number, column: number) => void;
  onMouseLeave: (row: number, column: number) => void;
}

// react-virtualized clones cached cells while scrolling; memo preserves unchanged cells.
const CompareRunMetricTableHeaderCell = React.memo(function CompareRunMetricTableHeaderCell({
  rowIndex,
  style,
  highlightDiff,
  metricRowKey,
  metricPageRoute,
  onMouseEnter,
  onMouseLeave,
}: CompareRunMetricTableHeaderCellProps) {
  const { theme } = useDesignSystemTheme();
  return (
    <div
      style={style}
      onMouseEnter={() => onMouseEnter(rowIndex, 0)}
      onMouseLeave={() => onMouseLeave(rowIndex, 0)}
      css={{
        overflow: 'hidden',
        overflowWrap: 'break-word',
        padding: '12px 8px',
        borderBottom: `1px solid ${theme.colors.border}`,
        color: highlightDiff ? theme.colors.textSecondary : theme.colors.textPrimary,
        fontWeight: 500,
        backgroundColor: highlightDiff ? theme.colors.backgroundWarning : theme.colors.backgroundSecondary,
        textAlign: 'left',
      }}
    >
      <Link
        componentId="mlflow.experiment_tracking.compare_runs.metric_chart_link"
        to={metricPageRoute}
        title="Plot chart"
      >
        {metricRowKey}
        <i className="fa fa-chart-line" css={{ paddingLeft: '6px' }} />
      </Link>
    </div>
  );
});

interface CompareRunMetricTableBodyCellProps {
  rowIndex: number;
  columnIndex: number;
  style: React.CSSProperties;
  formattedMetric: string;
  highlightDiff: boolean;
  rowHovered: boolean;
  onMouseEnter: (row: number, column: number) => void;
  onMouseLeave: (row: number, column: number) => void;
}

// react-virtualized clones cached cells while scrolling; memo preserves unchanged cells.
const CompareRunMetricTableBodyCell = React.memo(function CompareRunMetricTableBodyCell({
  rowIndex,
  columnIndex,
  style,
  formattedMetric,
  highlightDiff,
  rowHovered,
  onMouseEnter,
  onMouseLeave,
}: CompareRunMetricTableBodyCellProps) {
  const { theme } = useDesignSystemTheme();
  return (
    <div
      style={style}
      onMouseEnter={() => onMouseEnter(rowIndex, columnIndex + 1)}
      onMouseLeave={() => onMouseLeave(rowIndex, columnIndex + 1)}
      css={{
        overflow: 'hidden',
        textOverflow: 'ellipsis',
        padding: '12px 8px',
        color: highlightDiff ? theme.colors.textSecondary : undefined,
        borderBottom: `1px solid ${theme.colors.border}`,
        backgroundColor: highlightDiff
          ? theme.colors.backgroundWarning
          : rowHovered
            ? theme.colors.backgroundSecondary
            : undefined,
      }}
    >
      <Tooltip
        componentId="mlflow.compare_runs.metric_table.cell"
        content={formattedMetric}
        side="top"
        align="start"
        maxWidth={400}
      >
        <span>{formattedMetric}</span>
      </Tooltip>
    </div>
  );
});
