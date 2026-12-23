import { isNil, isString } from 'lodash';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Button, ChevronDownIcon, ChevronUpIcon, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

import type { SearchMatch } from './ModelTrace.types';
import { CodeSnippetRenderMode } from './ModelTrace.types';
import { useModelTraceExplorerExpandableContent } from './ModelTraceExplorerContentExpansionContext';
import { getTextPreview } from './ModelTraceExplorerCodeSnippet.utils';
import { CollapsibleJsonViewer } from './CollapsibleJsonViewer';
import { JsonStringExpansionContext } from './JsonStringExpansion';
import { ModelTraceExplorerHighlightedCodeSnippet } from './ModelTraceExplorerHighlightedCodeSnippet';
import { GenAIMarkdownRenderer } from '../genai-markdown-renderer/GenAIMarkdownRenderer';
import { CodeSnippet } from '../snippet/CodeSnippet';
import { SnippetCopyAction } from '../snippet/actions/SnippetCopyAction';

const MAX_LINES_FOR_PREVIEW = 4;
// the `isContentLong` check does not work for
// markdown rendering, since the content is wrapped
const MAX_CHARS_FOR_PREVIEW = 300;
const JSON_PREVIEW_HEIGHT = 110;
const TABLE_PREVIEW_HEIGHT = 130;

export function ModelTraceExplorerCodeSnippetBody({
  data,
  searchFilter = '',
  activeMatch = null,
  containsActiveMatch = false,
  renderMode = CodeSnippetRenderMode.JSON,
  initialExpanded = false,
}: {
  data: string;
  searchFilter?: string;
  activeMatch?: SearchMatch | null;
  containsActiveMatch?: boolean;
  renderMode?: CodeSnippetRenderMode;
  initialExpanded?: boolean;
}) {
  const containsMatches = Boolean(searchFilter) && !isNil(activeMatch) && data.toLowerCase().includes(searchFilter);
  const { theme } = useDesignSystemTheme();
  const [isContentLong, setIsContentLong] = useState(false);
  const snippetRef = useRef<HTMLPreElement>(null);
  // if the data is rendered in text / markdown mode, then
  // we need to parse it so that the newlines are unescaped
  const dataToTruncate: string = useMemo(() => {
    if (renderMode === 'json' || renderMode === 'table') {
      return data;
    }

    const parsedData = JSON.parse(data);
    if (isString(parsedData)) {
      return parsedData;
    }

    return data;
  }, [data, renderMode]);

  const expandable =
    isContentLong ||
    dataToTruncate.length > MAX_CHARS_FOR_PREVIEW ||
    dataToTruncate.split('\n').length > MAX_LINES_FOR_PREVIEW;

  const [expanded, setExpanded] = useModelTraceExplorerExpandableContent(
    expandable && !containsMatches,
    initialExpanded || containsMatches,
  );
  const jsonStringExpansion = useMemo(() => ({ onExpand: () => setExpanded(true) }), [setExpanded]);

  // Truncate to the preview limits while collapsed.
  const displayedData = useMemo(() => {
    if (expandable && !expanded) {
      return getTextPreview(dataToTruncate, MAX_LINES_FOR_PREVIEW, MAX_CHARS_FOR_PREVIEW);
    }

    return dataToTruncate;
  }, [dataToTruncate, expandable, expanded]);

  useEffect(() => {
    if (snippetRef.current) {
      setIsContentLong(snippetRef.current.scrollWidth > snippetRef.current.clientWidth);
    }
  }, [renderMode, data]);

  // add a ref to the <pre> component within <CodeSnippet>.
  // we use the ref to check whether the <pre>'s content is overflowing
  const PreWithRef = useCallback((preProps: any) => <pre {...preProps} ref={snippetRef} />, []);

  if (containsMatches) {
    return (
      // if the snippet contains matches, render the search-highlighted version
      <ModelTraceExplorerHighlightedCodeSnippet
        data={data}
        searchFilter={searchFilter}
        activeMatch={activeMatch}
        containsActiveMatch={!activeMatch.isKeyMatch && containsActiveMatch}
      />
    );
  }

  if (renderMode === 'json' || renderMode === 'table') {
    return (
      <div css={{ position: 'relative' }}>
        <SnippetCopyAction
          key="copy-snippet"
          componentId="shared.model-trace-explorer.copy-snippet"
          copyText={data}
          size="small"
          css={{ position: 'absolute', top: theme.spacing.xs, right: theme.spacing.xs, zIndex: 1 }}
        />
        <div
          css={{
            maxHeight:
              expandable && !expanded ? (renderMode === 'json' ? JSON_PREVIEW_HEIGHT : TABLE_PREVIEW_HEIGHT) : 'none',
            overflow: expandable && !expanded ? 'hidden' : 'visible',
            position: 'relative',
          }}
        >
          <JsonStringExpansionContext.Provider value={jsonStringExpansion}>
            <CollapsibleJsonViewer data={data} initialExpanded renderMode={renderMode} />
          </JsonStringExpansionContext.Provider>
          {expandable && !expanded && (
            <div
              css={{
                position: 'absolute',
                bottom: 0,
                left: 0,
                right: 0,
                height: '40px',
                pointerEvents: 'none',
              }}
            />
          )}
        </div>
        {expandable && (
          <div
            css={{ backgroundColor: theme.colors.backgroundSecondary, borderTop: `1px solid ${theme.colors.border}` }}
          >
            <Button
              css={{
                width: '100%',
                padding: 0,
              }}
              componentId={
                expanded
                  ? 'shared.model-trace-explorer.snippet-see-less'
                  : 'shared.model-trace-explorer.snippet-see-more'
              }
              icon={expanded ? <ChevronUpIcon /> : <ChevronDownIcon />}
              type="tertiary"
              onClick={() => setExpanded(!expanded)}
            >
              {expanded ? (
                <FormattedMessage
                  defaultMessage="See less"
                  description="Model trace explorer > selected span > code snippet > see less button"
                />
              ) : (
                <FormattedMessage
                  defaultMessage="See more"
                  description="Model trace explorer > selected span > code snippet > see more button"
                />
              )}
            </Button>
          </div>
        )}
      </div>
    );
  }

  return (
    <div css={{ position: 'relative' }}>
      {renderMode === 'markdown' ? (
        <div
          css={{
            position: 'relative',
            padding: theme.spacing.md,
            backgroundColor: theme.colors.backgroundSecondary,
            marginBottom: -theme.spacing.md,
          }}
        >
          <SnippetCopyAction
            key="copy-snippet"
            componentId="shared.model-trace-explorer.copy-snippet-markdown"
            copyText={dataToTruncate}
            size="small"
            css={{ position: 'absolute', top: theme.spacing.xs, right: theme.spacing.xs, zIndex: 1 }}
          />
          <GenAIMarkdownRenderer>{displayedData}</GenAIMarkdownRenderer>
        </div>
      ) : (
        <>
          <SnippetCopyAction
            key="copy-snippet"
            componentId="shared.model-trace-explorer.copy-snippet"
            copyText={data}
            size="small"
            css={{ position: 'absolute', top: theme.spacing.xs, right: theme.spacing.xs, zIndex: 1 }}
          />
          {}
          <CodeSnippet
            PreTag={PreWithRef}
            showLineNumbers
            language={renderMode}
            lineProps={{ style: { wordBreak: 'break-word', whiteSpace: 'pre-wrap' } }}
            wrapLines={expanded}
            theme={theme.isDarkMode ? 'duotoneDark' : 'light'}
            style={{
              backgroundColor: theme.colors.backgroundSecondary,
              padding: theme.spacing.sm,
              paddingBottom: expandable ? 0 : theme.spacing.sm,
              paddingRight: theme.spacing.md * 2,
              overflow: expanded ? 'auto' : 'hidden',
              textOverflow: 'ellipsis',
              fontSize: theme.typography.fontSizeSm,
              lineHeight: theme.typography.lineHeightBase,
            }}
          >
            {displayedData}
          </CodeSnippet>
        </>
      )}
      {expandable && (
        <div css={{ backgroundColor: theme.colors.backgroundSecondary }}>
          <Button
            css={{ width: '100%', padding: 0 }}
            componentId={
              expanded ? 'shared.model-trace-explorer.snippet-see-less' : 'shared.model-trace-explorer.snippet-see-more'
            }
            icon={expanded ? <ChevronUpIcon /> : <ChevronDownIcon />}
            type="tertiary"
            onClick={() => setExpanded(!expanded)}
          >
            {expanded ? (
              <FormattedMessage
                defaultMessage="See less"
                description="Model trace explorer > selected span > code snippet > see less button"
              />
            ) : (
              <FormattedMessage
                defaultMessage="See more"
                description="Model trace explorer > selected span > code snippet > see more button"
              />
            )}
          </Button>
        </div>
      )}
    </div>
  );
}
