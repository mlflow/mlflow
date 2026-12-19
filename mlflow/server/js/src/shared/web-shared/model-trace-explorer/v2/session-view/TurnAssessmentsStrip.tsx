import { first, groupBy, orderBy } from 'lodash';
import { useMemo, useState } from 'react';

import { HoverCard, Tag, useDesignSystemTheme } from '@databricks/design-system';

import { AssessmentDisplayValue } from '../../assessments-pane/AssessmentDisplayValue';
import { TraceAssessmentHoverContent } from '../../assessments-pane/TraceAssessmentHoverContent';
import { getAssessmentValue, isExpectationAssessment } from '../../assessments-pane/utils';
import { isSessionLevelAssessment, isV3ModelTraceInfo } from '../ModelTraceExplorer.utils';
import type { Assessment, ModelTrace } from '../ModelTrace.types';

const MAX_VISIBLE_ASSESSMENTS = 5;

export type AssessmentVerdict = 'pass' | 'fail' | 'neutral';

export const classifyAssessmentVerdict = (assessment: Assessment): AssessmentVerdict => {
  if (isExpectationAssessment(assessment)) {
    return 'neutral';
  }
  if ('feedback' in assessment && assessment.feedback?.error) {
    return 'fail';
  }
  const value = String(getAssessmentValue(assessment) ?? '')
    .trim()
    .toLowerCase();
  if (['pass', 'yes', 'true', 'thumbs_up', 'none'].includes(value)) {
    return 'pass';
  }
  if (['fail', 'no', 'false', 'thumbs_down', 'unresolved'].includes(value)) {
    return 'fail';
  }
  return 'neutral';
};

export const TurnAssessmentsStrip = ({ trace }: { trace: ModelTrace }) => {
  const { theme } = useDesignSystemTheme();
  const [showAll, setShowAll] = useState(false);
  const assessments = isV3ModelTraceInfo(trace.info) ? trace.info.assessments : undefined;

  const items = useMemo(() => {
    const valid = (assessments ?? []).filter(
      (a) => a.valid !== false && !isSessionLevelAssessment(a) && !('issue' in a),
    );
    const latest = Object.values(groupBy(valid, (a) => a.assessment_name))
      .map((list) => first(orderBy(list, ['create_time'], ['desc'])))
      .filter((a): a is Assessment => Boolean(a))
      .filter((a) => getAssessmentValue(a) != null && getAssessmentValue(a) !== '')
      .map((assessment) => ({ assessment, verdict: classifyAssessmentVerdict(assessment) }));
    // Failures first so they are not lost behind the "+N" overflow.
    return orderBy(latest, (item) => (item.verdict === 'fail' ? 0 : 1));
  }, [assessments]);

  if (items.length === 0) {
    return null;
  }
  const visible = showAll ? items : items.slice(0, MAX_VISIBLE_ASSESSMENTS);
  const hiddenCount = items.length - visible.length;

  return (
    <div css={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: theme.spacing.xs }}>
      {visible.map(({ assessment, verdict }) => (
        <HoverCard
          key={assessment.assessment_id}
          maxWidth={360}
          trigger={
            <span css={{ display: 'inline-flex', maxWidth: 220 }} data-verdict={verdict}>
              <AssessmentDisplayValue
                prefix={<span css={{ marginRight: theme.spacing.xs }}>{assessment.assessment_name}:</span>}
                jsonValue={getAssessmentValue(assessment)?.toString() ?? ''}
                assessmentName={assessment.assessment_name}
                skipIcons={isExpectationAssessment(assessment)}
                overrideColor={isExpectationAssessment(assessment) ? 'default' : undefined}
                disableTooltip
              />
            </span>
          }
          content={<TraceAssessmentHoverContent assessment={assessment} />}
        />
      ))}
      {hiddenCount > 0 && (
        <Tag
          componentId="mlflow.traces-v4.session-trajectory.show-more-assessments"
          color="default"
          onClick={() => setShowAll(true)}
        >
          +{hiddenCount}
        </Tag>
      )}
    </div>
  );
};
