import { useState } from 'react';

import { Alert, Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

import { useModelTraceExplorerRunJudgesContext } from '../contexts/RunJudgesContext';
import { CodeSnippetRenderMode, type AssessmentError, type FeedbackAssessment } from '../ModelTrace.types';
import { ModelTraceExplorerCodeSnippet } from '../ModelTraceExplorerCodeSnippet';
import { useModelTraceExplorerViewState } from '../ModelTraceExplorerViewStateContext';
import { useModelTraceExplorerViewState as useV2ModelTraceExplorerViewState } from '../v2/ModelTraceExplorerViewStateContext';

export const FeedbackErrorItem = ({
  error,
  assessment,
}: {
  error: AssessmentError;
  assessment?: FeedbackAssessment;
}) => {
  const { theme } = useDesignSystemTheme();
  const [isModalVisible, setIsModalVisible] = useState(false);
  const { formatErrorMessage, renderRerunScorerButton } = useModelTraceExplorerRunJudgesContext();
  const { rootNode: legacyRootNode } = useModelTraceExplorerViewState();
  const { rootNode: v2RootNode } = useV2ModelTraceExplorerViewState();
  // Both drawers render this shared error card.
  const rootNode = v2RootNode ?? legacyRootNode;
  const rootSpanId = rootNode ? String(rootNode.key) : undefined;

  // Prefer a feature-provided, user-facing message (e.g. "rewrite without {{ trace }}") over the
  // raw backend detail. The raw text and stack trace remain available via "View stack trace".
  const friendlyMessage = error.error_message ? formatErrorMessage?.(error.error_message) : null;

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
      <Alert
        type="error"
        closable={false}
        message={error.error_code}
        componentId="shared.model-trace-explorer.feedback-error-item"
        description={
          <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, overflowWrap: 'anywhere' }}>
            <span>{friendlyMessage ?? error.error_message}</span>
            {error.stack_trace && (
              <Typography.Link
                componentId="shared.model-trace-explorer.feedback-error-item-stack-trace-link"
                onClick={() => setIsModalVisible(true)}
              >
                <FormattedMessage
                  defaultMessage="View stack trace"
                  description="Link to view the stack trace for an assessment error"
                />
              </Typography.Link>
            )}
            {assessment && renderRerunScorerButton?.({ assessment, rootSpanId })}
          </div>
        }
      />
      {error.stack_trace && (
        <Modal
          title={
            <FormattedMessage
              defaultMessage="Error stack trace"
              description="Title of the assessment error stack trace modal"
            />
          }
          visible={isModalVisible}
          componentId="shared.model-trace-explorer.feedback-error-stack-trace-modal"
          size="wide"
          footer={null}
          onCancel={() => setIsModalVisible(false)}
        >
          <ModelTraceExplorerCodeSnippet
            data={JSON.stringify(error.stack_trace)}
            title=""
            initialRenderMode={CodeSnippetRenderMode.TEXT}
            initialExpanded
          />
        </Modal>
      )}
    </div>
  );
};
