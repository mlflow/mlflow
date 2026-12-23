/* eslint-disable jsx-a11y/no-noninteractive-tabindex -- Keyboard users need to focus the scrollable JSON viewport. */
import { ChevronDownIcon, ChevronRightIcon, useDesignSystemTheme } from '@databricks/design-system';
import { useIntl } from '@databricks/i18n';
import { css, type SerializedStyles } from '@emotion/react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { size } from 'lodash';
import React, { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react';

import { isLongJsonString, JsonStringToggle } from '../JsonStringExpansion';
import {
  getJsonColors,
  getJsonContainerPreview,
  renderPrimitiveValue,
  type JsonColors,
} from './ModelTraceExplorerJsonRendering.utils';
import { getJsonRows, type JsonRow } from './ModelTraceExplorerJsonRows.utils';

const ESTIMATED_ROW_HEIGHT = 24;
const VIRTUAL_VIEWPORT_MAX_HEIGHT = '70vh';
const EMPTY_TOGGLED: ReadonlySet<WeakKey> = new Set();
const EMPTY_EXPANDED_STRINGS: ReadonlySet<number> = new Set();

type Theme = ReturnType<typeof useDesignSystemTheme>['theme'];
interface JsonRowStyles {
  colors: JsonColors;
  indentSize: number;
  line: SerializedStyles;
  lineNumber: SerializedStyles;
  primitive: SerializedStyles;
  header: SerializedStyles;
  chevron: SerializedStyles;
  chevronIcon: SerializedStyles;
  key: SerializedStyles;
  colon: SerializedStyles;
  punctuation: SerializedStyles;
  ellipsis: SerializedStyles;
  preview: SerializedStyles;
  closing: SerializedStyles;
  maxDepth: SerializedStyles;
}

// Built once per theme and shared by every row, instead of serializing styles per line.
const getJsonRowStyles = (theme: Theme): JsonRowStyles => {
  const colors = getJsonColors(theme.isDarkMode, theme.colors.textPrimary, theme.colors.textSecondary);
  const mono = {
    fontFamily: 'monospace',
    fontSize: theme.typography.fontSizeSm,
    lineHeight: theme.typography.lineHeightBase,
  };
  return {
    colors,
    indentSize: theme.spacing.md,
    line: css({ display: 'flex', paddingTop: 2, paddingBottom: 2 }),
    lineNumber: css({
      minWidth: 40,
      paddingRight: theme.spacing.sm,
      textAlign: 'right',
      color: theme.colors.textSecondary,
      userSelect: 'none',
      flexShrink: 0,
      ...mono,
    }),
    primitive: css({ display: 'flex', alignItems: 'flex-start', minWidth: 0, ...mono }),
    header: css({
      display: 'flex',
      alignItems: 'center',
      borderRadius: theme.borders.borderRadiusSm,
      marginLeft: -theme.spacing.xs,
      marginRight: -theme.spacing.xs,
      paddingRight: theme.spacing.xs,
      ...mono,
    }),
    chevron: css({
      marginRight: 4,
      marginLeft: theme.spacing.xs,
      display: 'flex',
      alignItems: 'center',
      color: theme.colors.textSecondary,
    }),
    chevronIcon: css({ fontSize: theme.spacing.mid }),
    key: css({ color: colors.key }),
    colon: css({ color: colors.punctuation, marginLeft: 2, marginRight: theme.spacing.xs }),
    punctuation: css({ color: colors.punctuation }),
    ellipsis: css({ color: colors.punctuation, marginLeft: 2 }),
    preview: css({ color: theme.colors.textSecondary, marginLeft: theme.spacing.xs, fontStyle: 'italic', ...mono }),
    closing: css({ color: colors.punctuation, ...mono }),
    maxDepth: css({ color: theme.colors.textSecondary, fontStyle: 'italic', ...mono }),
  };
};

const JsonRowKey = ({ nodeKey, styles }: { nodeKey?: string; styles: JsonRowStyles }) =>
  nodeKey === undefined ? null : (
    <>
      <span css={styles.key}>"{nodeKey}"</span>
      <span css={styles.colon}>:</span>
    </>
  );

const JsonRowView = React.memo(function JsonRowView({
  row,
  styles,
  onToggle,
  onToggleString,
}: {
  row: JsonRow;
  styles: JsonRowStyles;
  onToggle: (container: WeakKey) => void;
  onToggleString: (line: number, restoreFocus?: boolean) => void;
}) {
  const intl = useIntl();
  const indent = { paddingLeft: row.depth * styles.indentSize };
  const lineNumber = <span css={styles.lineNumber}>{row.line}</span>;

  switch (row.kind) {
    case 'maxDepth':
      return (
        <div css={styles.line}>
          {lineNumber}
          <div css={styles.maxDepth} style={indent}>
            [Max depth reached]
          </div>
        </div>
      );
    case 'primitive':
    case 'stringChunk': {
      const expanded = row.kind === 'stringChunk';
      const first = !expanded || row.start === 0;
      const last = !expanded || row.end === row.value.length;
      const value = row.value;
      const length = !expanded && isLongJsonString(value) ? size(value) : undefined;
      const toggle = () => onToggleString(row.line);
      return (
        <div css={styles.line}>
          {first ? (
            lineNumber
          ) : (
            <span css={styles.lineNumber} aria-hidden>
              {'\u00A0'}
            </span>
          )}
          <div css={styles.primitive} style={indent}>
            {first && <JsonRowKey nodeKey={row.nodeKey} styles={styles} />}
            {expanded || length !== undefined ? (
              <span css={{ minWidth: 0, overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>
                {first && <JsonStringToggle chevron expanded={expanded} onToggle={toggle} fieldName={row.nodeKey} />}
                {expanded ? (
                  <span css={{ color: styles.colors.string }}>
                    {first && '"'}
                    {row.value.slice(row.start, row.end)}
                    {last && '"'}
                  </span>
                ) : (
                  renderPrimitiveValue(value, styles.colors)
                )}
                {last && !row.isLast && <span css={styles.punctuation}>,</span>}
                {last && (
                  <JsonStringToggle
                    expanded={expanded}
                    onToggle={() => onToggleString(row.line, true)}
                    length={length}
                  />
                )}
              </span>
            ) : (
              <>
                {renderPrimitiveValue(value, styles.colors)}
                {!row.isLast && <span css={styles.punctuation}>,</span>}
              </>
            )}
          </div>
        </div>
      );
    }
    case 'close':
      return (
        <div css={styles.line}>
          {lineNumber}
          <div css={styles.closing} style={indent}>
            {row.isArray ? ']' : '}'}
            {!row.isLast && ','}
          </div>
        </div>
      );
    case 'open': {
      const close = row.isArray ? ']' : '}';
      return (
        <div css={styles.line}>
          {lineNumber}
          <div
            css={styles.header}
            style={{ ...indent, cursor: 'pointer' }}
            role="button"
            tabIndex={0}
            aria-expanded={!row.collapsed}
            aria-label={
              row.nodeKey ??
              intl.formatMessage({
                defaultMessage: 'JSON container',
                description: 'Accessible label for an unnamed container in the expanded trace JSON viewer',
              })
            }
            onKeyDown={(event) => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                onToggle(row.container);
              }
            }}
            onClick={() => onToggle(row.container)}
          >
            <span css={styles.chevron}>
              {row.collapsed ? (
                <ChevronRightIcon css={styles.chevronIcon} />
              ) : (
                <ChevronDownIcon css={styles.chevronIcon} />
              )}
            </span>
            <JsonRowKey nodeKey={row.nodeKey} styles={styles} />
            <span css={styles.punctuation}>{row.isArray ? '[' : '{'}</span>
            {row.collapsed ? (
              <>
                <span css={styles.ellipsis}>...</span>
                <span css={styles.punctuation}>{close}</span>
                <span css={styles.preview}>{getJsonContainerPreview(row.isArray, row.entryCount)}</span>
              </>
            ) : (
              row.entryCount === 0 && (
                <>
                  <span css={styles.punctuation}>{close}</span>
                  {!row.isLast && <span css={styles.punctuation}>,</span>}
                </>
              )
            )}
          </div>
        </div>
      );
    }
  }
});

/**
 * Virtualizes the rows of expanded JSON containers.
 */
export function ModelTraceExplorerJsonRowsViewer({
  value,
  expandDepth,
}: {
  value: WeakKey;
  /** Containers at or above this depth start expanded; the root is depth 0. */
  expandDepth: number;
}): JSX.Element {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const styles = useMemo(() => getJsonRowStyles(theme), [theme]);
  // Containers the user flipped from their default state; dropped when the value changes.
  const [toggleState, setToggleState] = useState<{ value: WeakKey; toggled: ReadonlySet<WeakKey> }>({
    value,
    toggled: EMPTY_TOGGLED,
  });
  const toggled = toggleState.value === value ? toggleState.toggled : EMPTY_TOGGLED;
  const [stringState, setStringState] = useState<{ value: WeakKey; expanded: ReadonlySet<number> }>({
    value,
    expanded: EMPTY_EXPANDED_STRINGS,
  });
  const expandedStrings = stringState.value === value ? stringState.expanded : EMPTY_EXPANDED_STRINGS;
  const pendingFocusLine = useRef<number>();
  const onToggleString = useCallback(
    (line: number, restoreFocus = false) => {
      pendingFocusLine.current = restoreFocus ? line : undefined;
      setStringState((previous) => {
        const next = new Set(previous.value === value ? previous.expanded : EMPTY_EXPANDED_STRINGS);
        if (!next.delete(line)) next.add(line);
        return { value, expanded: next };
      });
    },
    [value],
  );
  const onToggle = useCallback(
    (container: WeakKey) =>
      setToggleState((previous) => {
        const next = new Set(previous.value === value ? previous.toggled : EMPTY_TOGGLED);
        if (!next.delete(container)) {
          next.add(container);
        }
        return { value, toggled: next };
      }),
    [value],
  );
  const rows = useMemo(
    () =>
      getJsonRows(
        value,
        (container, depth) => {
          const expandedByDefault = depth <= expandDepth;
          return expandedByDefault !== toggled.has(container);
        },
        expandedStrings,
      ),
    [value, expandDepth, toggled, expandedStrings],
  );

  const scrollRef = useRef<HTMLDivElement>(null);
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ESTIMATED_ROW_HEIGHT,
    getItemKey: (index) => {
      const row = rows[index];
      if (row.kind === 'stringChunk') {
        return row.start === 0 ? `primitive:${row.line}` : `stringChunk:${row.line}:${row.start}`;
      }
      return `${row.kind}:${row.kind === 'open' ? row.startLine : row.line}`;
    },
    overscan: 20,
  });
  const virtualItems = virtualizer.getVirtualItems();

  useLayoutEffect(() => {
    const line = pendingFocusLine.current;
    if (line === undefined) return;

    const index = rows.findIndex(
      (row) => (row.kind === 'primitive' || row.kind === 'stringChunk') && row.line === line,
    );
    if (index === -1) {
      pendingFocusLine.current = undefined;
      return;
    }

    const chevron = scrollRef.current?.querySelector<HTMLButtonElement>(
      `[data-index="${index}"] [data-component-id="shared.model-trace-explorer.json-field-chevron"]`,
    );
    const item = virtualItems.find((virtualItem) => virtualItem.index === index);
    const offset = virtualizer.scrollOffset ?? 0;
    const viewportEnd = offset + (virtualizer.scrollRect?.height ?? 0);
    if (!chevron || !item || item.start < offset || item.start >= viewportEnd) {
      virtualizer.scrollToIndex(index, { align: 'start' });
    }
    // Collapsing from the last chunk can put the first row outside the mounted range.
    if (chevron) {
      pendingFocusLine.current = undefined;
      chevron.focus({ preventScroll: true });
    }
  }, [rows, virtualItems, virtualizer]);

  return (
    <div
      css={{
        backgroundColor: theme.colors.backgroundSecondary,
        padding: theme.spacing.sm,
        position: 'relative',
        borderRadius: theme.borders.borderRadiusSm,
      }}
    >
      <div
        ref={scrollRef}
        role="region"
        aria-label={intl.formatMessage({
          defaultMessage: 'JSON',
          description: 'Accessible label for the scrollable expanded trace JSON viewer',
        })}
        tabIndex={0}
        onKeyDown={(event) => {
          if (event.target !== event.currentTarget || (event.key !== 'Home' && event.key !== 'End')) {
            return;
          }
          event.preventDefault();
          const atStart = event.key === 'Home';
          virtualizer.scrollToIndex(atStart ? 0 : rows.length - 1, { align: atStart ? 'start' : 'end' });
        }}
        css={{ maxHeight: VIRTUAL_VIEWPORT_MAX_HEIGHT, overflow: 'auto' }}
      >
        <div
          css={{ position: 'relative', paddingRight: theme.spacing.md * 2 }}
          style={{ height: virtualizer.getTotalSize() }}
        >
          {virtualItems.map((item) => (
            <div
              key={item.key}
              data-index={item.index}
              ref={virtualizer.measureElement}
              css={{ position: 'absolute', top: 0, left: 0, width: '100%' }}
              style={{ transform: `translateY(${item.start}px)` }}
            >
              <JsonRowView row={rows[item.index]} styles={styles} onToggle={onToggle} onToggleString={onToggleString} />
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
