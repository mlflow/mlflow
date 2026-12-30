import { getTraceSchemaAnswers } from '@mlflow/mlflow/src/experiment-tracking/components/label-schemas/traceSchemaAnswers';
import {
  TraceAssessmentSchemaSections,
  useTraceAssessmentSchemas,
} from '@mlflow/mlflow/src/experiment-tracking/components/label-schemas/TraceAssessmentSchemaSections';
import { uniqBy } from 'lodash';
import { useMemo, type ReactNode } from 'react';

import { Button, CloseIcon, Spacer, Tooltip, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

import { ASSESSMENT_PANE_MIN_WIDTH } from '../../assessments-pane/AssessmentsPane.utils';
import { isEvaluatingTracesInDetailsViewEnabled, shouldUseTracesV4API } from '../../FeatureUtils';
import type { Assessment, ExpectationAssessment, FeedbackAssessment } from '../ModelTrace.types';
import { useModelTraceExplorerContext } from '../ModelTraceExplorerContext';
import { useModelTraceExplorerViewControls } from '../ModelTraceExplorerViewStateContext';
import { useTraceCachedActions } from '../../hooks/useTraceCachedActions';
import { AssessmentsPaneExpectationsSection } from '../../assessments-pane/AssessmentsPaneExpectationsSection';
import { AssessmentsPaneFeedbackSection } from './AssessmentsPaneFeedbackSection';
import { AssessmentsPaneNotesSection } from './AssessmentsPaneNotesSection';
import { useModelTraceExplorerRunJudgesContext } from '../../contexts/RunJudgesContext';

export const AssessmentsPane = ({
  assessments,
  traceId,
  sessionId,
  activeSpanId,
  className,
  assessmentsTitleOverride,
  disableCloseButton,
  enableRunScorer = true,
  traceAnalysis,
}: {
  assessments: Assessment[];
  traceId: string;
  sessionId?: string;
  activeSpanId?: string;
  className?: string;
  assessmentsTitleOverride?: (count?: number) => JSX.Element;
  disableCloseButton?: boolean;
  enableRunScorer?: boolean;
  traceAnalysis?: ReactNode;
}): JSX.Element => {
  const reconstructAssessments = useTraceCachedActions((state) => state.reconstructAssessments);
  const cachedActions = useTraceCachedActions((state) => state.assessmentActions[traceId]);

  // Combine the initial assessments with the cached actions (additions and deletions)
  const allAssessments = useMemo(() => {
    // Caching actions is enabled only with Traces V4 feature
    if (!shouldUseTracesV4API()) {
      return assessments;
    }
    const reconstructed = reconstructAssessments(assessments, cachedActions);
    return uniqBy(reconstructed, ({ assessment_id }) => assessment_id);
  }, [assessments, reconstructAssessments, cachedActions]);

  const { theme } = useDesignSystemTheme();
  const { setAssessmentsPaneExpanded } = useModelTraceExplorerViewControls();

  const { experimentId } = useModelTraceExplorerContext();
  const schemaState = useTraceAssessmentSchemas(activeSpanId || sessionId ? undefined : experimentId);
  const { answers, feedbacks, expectations } = useMemo(() => {
    const answers = getTraceSchemaAnswers(
      traceId,
      schemaState.selected,
      allAssessments,
      schemaState.sourceId,
      schemaState.noAuth,
    );
    const answerIds = new Set(Array.from(answers.values(), ({ assessment_id }) => assessment_id));
    const feedbacks: FeedbackAssessment[] = [];
    const expectations: ExpectationAssessment[] = [];
    for (const assessment of allAssessments) {
      if (answerIds.has(assessment.assessment_id)) {
        continue;
      }
      if ('feedback' in assessment) {
        feedbacks.push(assessment);
      } else if ('expectation' in assessment) {
        expectations.push(assessment);
      }
    }
    return { answers, feedbacks, expectations };
  }, [traceId, schemaState.selected, schemaState.sourceId, schemaState.noAuth, allAssessments]);
  const runJudgeConfiguration = useModelTraceExplorerRunJudgesContext();

  return (
    <div
      data-testid="assessments-pane"
      css={{
        display: 'flex',
        flexDirection: 'column',
        padding: theme.spacing.md,
        paddingTop: theme.spacing.sm,
        height: '100%',
        borderLeft: `1px solid ${theme.colors.border}`,
        overflowY: 'auto',
        minWidth: ASSESSMENT_PANE_MIN_WIDTH,
        width: '100%',
        boxSizing: 'border-box',
      }}
      className={className}
    >
      <div css={{ display: 'flex', flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
        {assessmentsTitleOverride ? (
          assessmentsTitleOverride()
        ) : (
          <Typography.Title level={4}>
            <FormattedMessage defaultMessage="Assessments" description="Title for the assessments pane" />
          </Typography.Title>
        )}
        {!disableCloseButton && (
          <Tooltip
            componentId="shared.model-trace-explorer.close-assessments-pane-tooltip"
            content={
              <FormattedMessage
                defaultMessage="Hide assessments"
                description="Tooltip for a button that closes the assessments pane"
              />
            }
          >
            <Button
              data-testid="close-assessments-pane-button"
              componentId="shared.model-trace-explorer.close-assessments-pane"
              size="small"
              icon={<CloseIcon />}
              onClick={() => setAssessmentsPaneExpanded(false)}
            />
          </Tooltip>
        )}
      </div>
      <hr css={{ border: 'none', borderTop: `1px solid ${theme.colors.border}`, margin: `${theme.spacing.xs}px 0` }} />
      {traceAnalysis && (
        <>
          {traceAnalysis}
          <Spacer size="sm" shrinks={false} />
        </>
      )}
      <TraceAssessmentSchemaSections state={schemaState} answers={answers} traceId={traceId} />
      <AssessmentsPaneFeedbackSection
        enableRunScorer={
          enableRunScorer &&
          isEvaluatingTracesInDetailsViewEnabled() &&
          Boolean(runJudgeConfiguration.renderRunJudgeModal)
        }
        feedbacks={feedbacks}
        activeSpanId={activeSpanId}
        traceId={traceId}
        sessionId={sessionId}
      />
      <Spacer size="sm" shrinks={false} />
      <AssessmentsPaneExpectationsSection
        expectations={expectations}
        activeSpanId={activeSpanId}
        traceId={traceId}
        sessionId={sessionId}
      />
      <AssessmentsPaneNotesSection key={traceId} traceId={traceId} feedbacks={feedbacks} />
    </div>
  );
};
