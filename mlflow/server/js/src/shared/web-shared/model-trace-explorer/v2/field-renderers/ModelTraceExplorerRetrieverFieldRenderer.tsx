import { useMemo } from 'react';

import { Typography, useDesignSystemTheme } from '@databricks/design-system';

import type { Assessment, FeedbackAssessment, RetrieverDocument } from '../ModelTrace.types';
import { buildDocumentRelevanceAssessmentMap } from '../ModelTraceExplorer.utils';
import { getRetrieverDocumentSearchMatch } from './getRetrieverDocumentSearchMatch';
import { ModelTraceExplorerRetrieverDocument } from '../right-pane/ModelTraceExplorerRetrieverDocument';

export const ModelTraceExplorerRetrieverFieldRenderer = ({
  title,
  documents,
  assessments,
  searchFilter,
  searchData,
  activeMatchIndex,
}: {
  title: string;
  documents: RetrieverDocument[];
  assessments?: Assessment[];
  searchFilter?: string;
  searchData?: string;
  activeMatchIndex?: number;
}): React.ReactElement | null => {
  const { theme } = useDesignSystemTheme();

  // Build a map from document index to relevance assessment
  const documentRelevanceMap = useMemo(() => buildDocumentRelevanceAssessmentMap(assessments ?? []), [assessments]);

  const activeDocumentMatch = useMemo(
    () =>
      searchData && searchFilter && activeMatchIndex !== undefined
        ? getRetrieverDocumentSearchMatch(searchData, documents, searchFilter, activeMatchIndex)
        : undefined,
    [activeMatchIndex, documents, searchData, searchFilter],
  );

  return (
    <div
      data-testid="model-trace-explorer-retriever-field-renderer"
      css={{
        backgroundColor: theme.colors.backgroundPrimary,
        borderRadius: 0,
        border: 'none',
        marginInline: 0,
      }}
    >
      {title && (
        <div
          css={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            padding: `${theme.spacing.xs}px 0`,
            borderBottom: 'none',
          }}
        >
          <Typography.Text bold>{title}</Typography.Text>
        </div>
      )}
      {documents.map((document, idx) => (
        <div
          key={idx}
          css={{
            borderBottom: '',
          }}
        >
          <ModelTraceExplorerRetrieverDocument
            key={idx}
            text={document.page_content}
            metadata={document.metadata}
            searchFilter={activeDocumentMatch?.documentIndex === idx ? searchFilter : undefined}
            activeMatchIndex={activeDocumentMatch?.documentIndex === idx ? activeDocumentMatch.matchIndex : undefined}
            relevanceAssessment={documentRelevanceMap.get(idx) as FeedbackAssessment | undefined}
          />
        </div>
      ))}
    </div>
  );
};
