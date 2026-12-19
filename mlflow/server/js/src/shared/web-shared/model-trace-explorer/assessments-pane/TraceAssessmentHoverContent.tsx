import { Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, FormattedRelativeTime } from '@databricks/i18n';

import { AssessmentDisplayValue } from './AssessmentDisplayValue';
import { AssessmentSourceAvatar } from './AssessmentSourceAvatar';
import { AssessmentSourceName } from './AssessmentSourceName';
import { getAssessmentValue } from './utils';
import { GenAIMarkdownRenderer } from '../../genai-markdown-renderer/GenAIMarkdownRenderer';
import type { Assessment } from '../ModelTrace.types';

/** Hover-card body for an assessment: value, rationale (markdown), source and last-updated time. */
export const TraceAssessmentHoverContent = ({ assessment }: { assessment: Assessment }): JSX.Element => {
  const { theme } = useDesignSystemTheme();
  const value = getAssessmentValue(assessment);
  return (
    <div
      onClick={(event) => event.stopPropagation()}
      css={{
        display: 'flex',
        flexDirection: 'column',
        gap: theme.spacing.sm,
        whiteSpace: 'pre-wrap',
        overflowWrap: 'anywhere',
      }}
    >
      <AssessmentDisplayValue jsonValue={value?.toString() ?? ''} assessmentName={assessment.assessment_name} />
      {assessment.rationale && (
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
          <Typography.Text size="sm" color="secondary">
            <FormattedMessage
              defaultMessage="Rationale"
              description="Label for the rationale section of an assessment hover card"
            />
          </Typography.Text>
          <div css={{ '& > div:last-of-type': { marginBottom: 0 } }}>
            <GenAIMarkdownRenderer compact>{assessment.rationale}</GenAIMarkdownRenderer>
          </div>
        </div>
      )}
      <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs }}>
        <Typography.Text size="sm" color="secondary">
          <FormattedMessage
            defaultMessage="Source"
            description="Label for the source section of an assessment hover card"
          />
        </Typography.Text>
        <div css={{ display: 'flex', alignItems: 'center' }}>
          <AssessmentSourceAvatar source={assessment.source} />
          <AssessmentSourceName source={assessment.source} />
        </div>
      </div>
      {assessment.last_update_time && (
        <Typography.Text size="sm" color="secondary">
          <FormattedMessage
            defaultMessage="Updated {time}"
            description="Relative last-updated time on an assessment hover card"
            values={{
              time: (
                <FormattedRelativeTime
                  value={(new Date(assessment.last_update_time).getTime() - Date.now()) / 1000}
                  numeric="auto"
                  updateIntervalInSeconds={60}
                />
              ),
            }}
          />
        </Typography.Text>
      )}
    </div>
  );
};
