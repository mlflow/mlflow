import { useVirtualizer } from '@tanstack/react-virtual';
import { useMemo, useRef } from 'react';

import { Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';

import { getLargeTextRows } from './largeTextRows';
import { SnippetCopyAction } from '../../snippet/actions/SnippetCopyAction';

export const LARGE_TRACE_TEXT_LIMIT = 100_000;
const VIEWPORT_HEIGHT = 400;
const ROW_HEIGHT = 20;

export function ModelTraceExplorerLargeText({ text, copyText }: { text: string; copyText: string }) {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const scrollRef = useRef<HTMLDivElement>(null);
  const rows = useMemo(() => getLargeTextRows(text), [text]);
  const virtualizer = useVirtualizer({
    count: rows.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 10,
    initialRect: { width: 0, height: VIEWPORT_HEIGHT },
  });

  return (
    <div>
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
              {text.slice(rows[index].start, rows[index].end)}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
