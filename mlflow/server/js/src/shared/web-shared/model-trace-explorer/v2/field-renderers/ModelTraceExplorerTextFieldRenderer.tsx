import { escapeRegExp } from 'lodash';
import { useEffect, useState } from 'react';

import { Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { GenAIMarkdownRenderer } from '../../../genai-markdown-renderer/GenAIMarkdownRenderer';
import { CopyActionButton } from '../../../copy/CopyActionButton';
import type { SearchMatch } from '../ModelTrace.types';
import { ACTIVE_HIGHLIGHT_COLOR, INACTIVE_HIGHLIGHT_COLOR } from '../../constants';

const STRING_TRUNCATION_LIMIT = 400;

interface MarkdownNode {
  type: string;
  value?: string;
  tagName?: string;
  properties?: Record<string, unknown>;
  children?: MarkdownNode[];
}

const highlightMarkdownMatches = (filter: string, activeMatchIndex: number, containsActiveMatch: boolean) => () => {
  return (tree: MarkdownNode) => {
    let matchIndex = 0;
    const pattern = new RegExp(escapeRegExp(filter), 'gi');

    const visit = (node: MarkdownNode) => {
      if (!node.children || node.tagName === 'a' || node.tagName === 'pre') return;

      node.children = node.children.flatMap((child): MarkdownNode[] => {
        if (child.type !== 'text' || !child.value) {
          visit(child);
          return [child];
        }

        const parts: MarkdownNode[] = [];
        let offset = 0;
        pattern.lastIndex = 0;
        for (let match = pattern.exec(child.value); match; match = pattern.exec(child.value)) {
          if (match.index > offset) parts.push({ type: 'text', value: child.value.slice(offset, match.index) });
          const active = containsActiveMatch && matchIndex === activeMatchIndex;
          parts.push({
            type: 'element',
            tagName: 'mark',
            properties: { className: active ? ['mlflow-trace-text-active-match'] : ['mlflow-trace-text-match'] },
            children: [{ type: 'text', value: match[0] }],
          });
          matchIndex += 1;
          offset = match.index + match[0].length;
        }
        if (offset < child.value.length) parts.push({ type: 'text', value: child.value.slice(offset) });
        return parts.length ? parts : [child];
      });
    };

    visit(tree);
  };
};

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

  const isExpandable = value.length > STRING_TRUNCATION_LIMIT;
  const displayValue =
    !expanded && value.length > STRING_TRUNCATION_LIMIT ? value.slice(0, STRING_TRUNCATION_LIMIT) + '...' : value;

  useEffect(() => {
    const filter = searchFilter?.trim();
    if (containsActiveMatch && filter && value.toLowerCase().includes(filter.toLowerCase())) {
      setExpanded(true);
    }
  }, [activeMatch, containsActiveMatch, searchFilter, value]);

  const filter = searchFilter?.trim();
  const rehypePlugins =
    filter && activeMatch
      ? [highlightMarkdownMatches(filter, activeMatch.matchIndex, Boolean(containsActiveMatch))]
      : [];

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
          '& mark.mlflow-trace-text-match': {
            backgroundColor: theme.colors[INACTIVE_HIGHLIGHT_COLOR],
            color: 'inherit',
          },
          '& mark.mlflow-trace-text-active-match': {
            backgroundColor: theme.colors[ACTIVE_HIGHLIGHT_COLOR],
            color: 'inherit',
          },
        }}
      >
        <GenAIMarkdownRenderer rehypePlugins={rehypePlugins}>{displayValue}</GenAIMarkdownRenderer>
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
