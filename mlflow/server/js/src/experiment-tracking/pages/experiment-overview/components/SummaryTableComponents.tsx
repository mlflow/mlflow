import React, { useState, useCallback } from 'react';
import { Typography, SortAscendingIcon, SortDescendingIcon } from '@databricks/design-system';

export type SortDirection = 'asc' | 'desc';

/**
 * Hook for managing table sort state.
 * Returns current sort state and a handler to toggle sorting.
 *
 * @param defaultColumn - Initial column to sort by
 * @param defaultDirection - Initial sort direction (default: 'desc')
 */
export function useSortState<T extends string>(defaultColumn: T, defaultDirection: SortDirection = 'desc') {
  const [sortColumn, setSortColumn] = useState<T>(defaultColumn);
  const [sortDirection, setSortDirection] = useState<SortDirection>(defaultDirection);

  const handleSort = useCallback(
    (column: T) => {
      if (sortColumn === column) {
        setSortDirection(sortDirection === 'asc' ? 'desc' : 'asc');
      } else {
        setSortColumn(column);
        setSortDirection('desc');
      }
    },
    [sortColumn, sortDirection],
  );

  return { sortColumn, sortDirection, handleSort };
}

interface SortableHeaderProps<T extends string> {
  /** Column identifier for sorting */
  column: T;
  /** Current sorted column */
  sortColumn: T;
  /** Current sort direction */
  sortDirection: SortDirection;
  /** Handler called when header is clicked */
  onSort: (column: T) => void;
  /** Header content */
  children: React.ReactNode;
  /** Whether to center the content */
  centered?: boolean;
}

/**
 * Sortable header cell component for summary tables.
 * Shows sort indicator when this column is the active sort column.
 */
export function SortableHeader<T extends string>({
  column,
  sortColumn,
  sortDirection,
  onSort,
  children,
  centered,
}: SortableHeaderProps<T>) {
  return (
    <div
      role="button"
      tabIndex={0}
      onClick={() => onSort(column)}
      onKeyDown={(e) => e.key === 'Enter' && onSort(column)}
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: 'var(--db-space-1)',
        cursor: 'pointer',
        justifyContent: centered ? 'center' : 'flex-start',
        color: 'var(--db-text-subtle)',
        fontSize: 'var(--db-font-size-sm)',
        fontWeight: 'var(--db-font-weight-semibold)',
        '&:hover': { color: 'var(--db-text-base)' },
      }}
    >
      {children}
      {sortColumn === column && (sortDirection === 'asc' ? <SortAscendingIcon /> : <SortDescendingIcon />)}
    </div>
  );
}

/**
 * Hook that returns common table styles for summary tables.
 *
 * @param gridColumns - CSS grid-template-columns value (e.g., 'minmax(80px, 2fr) 1fr 1fr')
 */
export function useSummaryTableStyles(gridColumns: string) {
  const rowStyle = {
    display: 'grid',
    gridTemplateColumns: gridColumns,
    gap: 'var(--db-space-6)',
    borderBottom: '1px solid var(--db-border-base)',
  } as const;

  const headerRowStyle = {
    ...rowStyle,
    padding: 'var(--db-space-2) var(--db-space-6) var(--db-space-2) 0',
  } as const;

  const bodyRowStyle = {
    ...rowStyle,
    padding: 'var(--db-space-4) var(--db-space-6) var(--db-space-4) 0',
    alignItems: 'center',
    '&:last-child': { borderBottom: 'none' },
  } as const;

  const cellStyle = { textAlign: 'center' } as const;

  return { rowStyle, headerRowStyle, bodyRowStyle, cellStyle };
}

interface LinkableNameCellProps {
  /** Name to display */
  name: string;
  /** Color for the indicator dot */
  color: string;
  /** ID of the element to scroll to when clicked */
  scrollToElementId: string;
}

/**
 * Table cell displaying a clickable name with a colored indicator dot.
 * Clicking scrolls to the specified element. Used for linking summary table rows to their charts.
 */
export const LinkableNameCell: React.FC<LinkableNameCellProps> = ({ name, color, scrollToElementId }) => {
  const handleClick = () => {
    const element = document.getElementById(scrollToElementId);
    if (element) {
      element.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <div
      role="button"
      tabIndex={0}
      onClick={handleClick}
      onKeyDown={(e) => e.key === 'Enter' && handleClick()}
      css={{
        display: 'flex',
        alignItems: 'center',
        gap: 'var(--db-space-2)',
        cursor: 'pointer',
        '&:hover': { textDecoration: 'underline' },
      }}
    >
      <div
        css={{
          width: 'var(--db-size-2)',
          height: 'var(--db-size-2)',
          borderRadius: '50%',
          backgroundColor: color,
          flexShrink: 0,
        }}
      />
      <Typography.Text
        css={{
          fontFamily: 'var(--db-mono-font-family)',
          overflow: 'hidden',
          textOverflow: 'ellipsis',
          whiteSpace: 'nowrap',
          color: 'var(--db-accent-text)',
        }}
      >
        {name}
      </Typography.Text>
    </div>
  );
};
