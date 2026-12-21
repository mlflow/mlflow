import { Typography } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';

export function ScorerFeedbackCount({ count }: { count: number }) {
  return (
    <Typography.Hint>
      <FormattedMessage
        defaultMessage="{count, plural, one {# feedback entry} other {# feedback entries}} on traces from the last 24 hours"
        description="Count of feedback entries with the judge's name on traces started during the past 24 hours"
        values={{ count }}
      />
    </Typography.Hint>
  );
}
