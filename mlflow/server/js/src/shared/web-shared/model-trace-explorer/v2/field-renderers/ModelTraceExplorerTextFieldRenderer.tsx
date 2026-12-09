import { escapeRegExp } from 'lodash';
import { useEffect, useRef, useState } from 'react';

import { Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { GenAIMarkdownRenderer } from '../../../genai-markdown-renderer/GenAIMarkdownRenderer';
import { CopyActionButton } from '../../../copy/CopyActionButton';
import type { SearchMatch } from '../ModelTrace.types';
import { ACTIVE_HIGHLIGHT_COLOR, INACTIVE_HIGHLIGHT_COLOR } from '../../constants';

const STRING_TRUNCATION_LIMIT = 400;
let nextHighlightId = 0;

export const ModelTraceExplorerTextFieldRenderer = ({
  title,
  value,
  searchFilter,
  activeMatch,
  containsActiveMatch,
}: {
  title: string;
  value: string;
  searchFilter?: string;
  activeMatch?: SearchMatch | null;
  containsActiveMatch?: boolean;
}): React.ReactElement | null => {
  const { theme } = useDesignSystemTheme();
  const [expanded, setExpanded] = useState(false);
  const contentRef = useRef<HTMLDivElement>(null);
  const [highlightName] = useState(() => `mlflow-trace-text-${nextHighlightId++}`);
  const activeHighlightName = `${highlightName}-active`;

  const isExpandable = value.length > STRING_TRUNCATION_LIMIT;
  const displayValue =
    !expanded && value.length > STRING_TRUNCATION_LIMIT ? value.slice(0, STRING_TRUNCATION_LIMIT) + '...' : value;

  useEffect(() => {
    const filter = searchFilter?.trim();
    if (containsActiveMatch && filter && value.toLowerCase().includes(filter.toLowerCase())) {
      setExpanded(true);
    }
  }, [activeMatch, containsActiveMatch, searchFilter, value]);

  useEffect(() => {
    const root = contentRef.current;
    const filter = searchFilter?.trim();
    if (!root || !filter || !activeMatch || typeof CSS === 'undefined' || !('highlights' in CSS)) {
      return undefined;
    }

    const ranges: Range[] = [];
    const pattern = new RegExp(escapeRegExp(filter), 'gi');
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    // shortcut: matches within one rendered text node only; join adjacent nodes if inline-markup matches are needed.
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      if (node.parentElement?.closest('button, a')) continue;
      const text = node.nodeValue ?? '';
      pattern.lastIndex = 0;
      for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
        const range = document.createRange();
        range.setStart(node, match.index);
        range.setEnd(node, match.index + match[0].length);
        ranges.push(range);
      }
    }

    const activeRange = containsActiveMatch ? ranges[activeMatch.matchIndex] : undefined;
    CSS.highlights.set(highlightName, new Highlight(...ranges.filter((range) => range !== activeRange)));
    CSS.highlights.set(activeHighlightName, new Highlight(...(activeRange ? [activeRange] : [])));
    return () => {
      CSS.highlights.delete(highlightName);
      CSS.highlights.delete(activeHighlightName);
    };
  }, [activeHighlightName, activeMatch, containsActiveMatch, displayValue, highlightName, searchFilter]);

  return (
    <div
      css={{
        borderRadius: theme.borders.borderRadiusSm,
        position: 'relative',
      }}
    >
      {title && (
        <div
          css={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            paddingInline: 0,
            paddingRight: theme.spacing.lg,
            marginBottom: theme.spacing.xs,
          }}
        >
          <Typography.Text bold color="secondary" size="sm">
            {title}
          </Typography.Text>
        </div>
      )}
      <div
        ref={contentRef}
        css={{
          display: 'flex',
          flexDirection: 'column',
          gap: theme.spacing.sm,
          marginInline: 0,
          paddingLeft: 0,
          paddingRight: theme.spacing.lg,
          paddingBlock: theme.spacing.sm,
          border: 'none',
          borderRadius: 0,
          // get rid of last margin in markdown renderer
          '& > div:last-of-type': {
            marginBottom: 0,
          },
          [`&::highlight(${highlightName}), & ::highlight(${highlightName})`]: {
            backgroundColor: theme.colors[INACTIVE_HIGHLIGHT_COLOR],
          },
          [`&::highlight(${activeHighlightName}), & ::highlight(${activeHighlightName})`]: {
            backgroundColor: theme.colors[ACTIVE_HIGHLIGHT_COLOR],
          },
        }}
      >
        <GenAIMarkdownRenderer>{displayValue}</GenAIMarkdownRenderer>
        {isExpandable && (
          <Typography.Link
            onClick={() => setExpanded(!expanded)}
            componentId="shared.model-trace-explorer.text-field-see-more-link"
          >
            {expanded ? (
              <FormattedMessage
                defaultMessage="See less"
                description="Button to collapse a long text field in the trace explorer summary field renderer"
              />
            ) : (
              <FormattedMessage
                defaultMessage="See more"
                description="Button to expand a long text field in the trace explorer summary field renderer"
              />
            )}
          </Typography.Link>
        )}
      </div>
      <CopyActionButton
        componentId="shared.model-trace-explorer.copy-scalar"
        copyText={value}
        buttonProps={{
          style: {
            position: 'absolute',
            top: title ? 0 : theme.spacing.xs,
            right: 0,
          },
        }}
      />
    </div>
  );
};
