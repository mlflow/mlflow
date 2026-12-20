import { useVirtualizer } from '@tanstack/react-virtual';
import { useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';

import { Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { getLargeTextRows, getLargeTextSearchRows } from './largeTextRows';
import { TraceSearchContext, virtualTraceSearchRegions } from './ModelTraceExplorerSearchHighlights';
import { ACTIVE_HIGHLIGHT_COLOR, INACTIVE_HIGHLIGHT_COLOR } from '../constants';
import { SnippetCopyAction } from '../../snippet/actions/SnippetCopyAction';

export const LARGE_TRACE_TEXT_LIMIT = 100_000;
const VIEWPORT_HEIGHT = 400;
const ROW_HEIGHT = 20;
const MAX_ROW_HIGHLIGHTS = 40;

export function ModelTraceExplorerLargeText({
  text,
  copyText,
  searchFilter: explicitSearchFilter = '',
  activeMatchIndex: explicitMatchIndex,
  searchWithinField = false,
}: {
  text: string;
  copyText: string;
  searchFilter?: string;
  activeMatchIndex?: number;
  searchWithinField?: boolean;
}) {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const scrollRef = useRef<HTMLDivElement>(null);
  const fieldSearch = useContext(TraceSearchContext);
  const [fieldMatchIndex, setFieldMatchIndex] = useState<number>();
  const searchFilter = searchWithinField ? (fieldSearch?.query ?? '') : explicitSearchFilter;
  const activeMatchIndex = searchWithinField ? fieldMatchIndex : explicitMatchIndex;
  const rows = useMemo(() => getLargeTextRows(text), [text]);
  const search = useMemo(() => getLargeTextSearchRows(text, rows, searchFilter), [text, rows, searchFilter]);
  const registerFieldSearch = useCallback(
    (node: HTMLDivElement | null) => {
      if (!node) return;
      if (searchWithinField && search.matchCount > 0) {
        virtualTraceSearchRegions.set(node, { count: search.matchCount, select: setFieldMatchIndex });
      } else {
        virtualTraceSearchRegions.delete(node);
      }
    },
    [search.matchCount, searchWithinField],
  );
  const activeRow = useMemo(
    () =>
      activeMatchIndex === undefined
        ? -1
        : search.matches.findIndex(
            (match) => match && match.firstIndex <= activeMatchIndex && activeMatchIndex <= match.lastIndex,
          ),
    [activeMatchIndex, search],
  );
  // Mount rows after the scroll region is measured so row resize observers can attach.
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 10,
  });

  useEffect(() => {
    const region = scrollRef.current;
    if (!region || activeRow < 0) return;

    let remainingFrames = 60;
    let wasVisible = false;
    const reveal = () => {
      const mark = region.querySelector<HTMLElement>('[aria-current="true"]');
      const line = mark?.getClientRects()[0];
      const bounds = region.getBoundingClientRect();
      const visible = Boolean(line && line.top >= bounds.top - 1 && line.bottom <= bounds.bottom + 1);
      if (visible && wasVisible) return;
      if (mark && line) {
        const block = mark.getBoundingClientRect().height > bounds.height ? 'start' : 'nearest';
        mark.scrollIntoView({ block, inline: 'nearest' });
      } else {
        virtualizer.scrollToIndex(activeRow, { align: 'start' });
      }
      wasVisible = visible;
      // A wrapped row changes the estimated offset after it mounts and is measured.
      if (--remainingFrames > 0) frame = requestAnimationFrame(reveal);
    };
    let frame = requestAnimationFrame(reveal);
    return () => cancelAnimationFrame(frame);
  }, [activeMatchIndex, activeRow, search, virtualizer]);

  const renderRow = (index: number) => {
    const row = rows[index];
    const matches = search.matches[index];
    if (!matches) return text.slice(row.start, row.end);

    // Include hits that cross either end of this row without rescanning the full payload.
    const data = text.slice(matches.firstOffset, row.end + searchFilter.trim().length - 1);
    const parts: React.ReactNode[] = [];
    let cursor = row.start;
    let matchIndex = matches.firstIndex;
    let highlights = 0;
    for (const match of data.matchAll(new RegExp(search.pattern, 'gi'))) {
      const offset = matches.firstOffset + match.index;
      if (offset >= row.end) break;
      const isActive = matchIndex === activeMatchIndex;
      matchIndex++;
      if (!isActive && highlights >= MAX_ROW_HIGHLIGHTS) continue;

      const start = Math.max(row.start, offset);
      const end = Math.min(row.end, offset + match[0].length);
      const reveal = isActive && index === activeRow;
      parts.push(
        text.slice(cursor, start),
        <mark
          key={offset}
          aria-current={reveal ? true : undefined}
          css={{
            color: theme.colors.grey800,
            backgroundColor: theme.colors[isActive ? ACTIVE_HIGHLIGHT_COLOR : INACTIVE_HIGHLIGHT_COLOR],
          }}
        >
          {text.slice(start, end)}
        </mark>,
      );
      cursor = end;
      if (!isActive) highlights++;
    }
    parts.push(text.slice(cursor, row.end));
    return parts;
  };

  return (
    <div
      ref={registerFieldSearch}
      data-trace-search-skip={searchFilter ? true : undefined}
      data-trace-search-virtual-active={!searchWithinField && activeRow >= 0 ? true : undefined}
    >
      <div css={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: theme.spacing.sm }}>
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Large content is displayed as plain text."
            description="Explains why large trace payloads are rendered without Markdown or syntax highlighting"
          />
        </Typography.Text>
        <SnippetCopyAction componentId="shared.model-trace-explorer.copy-snippet" copyText={copyText} size="small" />
      </div>
      <div
        ref={scrollRef}
        role="region"
        // eslint-disable-next-line jsx-a11y/no-noninteractive-tabindex -- Keyboard users must be able to scroll this region.
        tabIndex={0}
        aria-label={intl.formatMessage({
          defaultMessage: 'Trace text',
          description: 'Scrollable large trace text region',
        })}
        css={{ maxHeight: VIEWPORT_HEIGHT, overflow: 'auto', backgroundColor: theme.colors.backgroundSecondary }}
      >
        <div style={{ height: virtualizer.getTotalSize(), position: 'relative' }}>
          {virtualizer.getVirtualItems().map(({ index, key, start }) => (
            <div
              key={key}
              data-index={index}
              ref={virtualizer.measureElement}
              style={{ position: 'absolute', top: start, width: '100%' }}
              css={{
                minHeight: ROW_HEIGHT,
                lineHeight: `${ROW_HEIGHT}px`,
                fontFamily: 'monospace',
                whiteSpace: 'pre-wrap',
                overflowWrap: 'anywhere',
              }}
            >
              {renderRow(index)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
