import { NewWindowIcon, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from '@databricks/i18n';
import { parseRegisteredScorerReference, parseScorerVersion } from '../assessmentScorerMetadata';
import type { Assessment } from '../ModelTrace.types';
import { Link, useParams } from '../RoutingUtils';
import { getRegisteredScorerRoute } from '../routes';

export const AssessmentScorerDetails = ({ assessment }: { assessment: Assessment }) => {
  const { theme } = useDesignSystemTheme();
  const { experimentId } = useParams();
  const sourceType = assessment.source.source_type;
  if (!('feedback' in assessment) || (sourceType !== 'LLM_JUDGE' && sourceType !== 'CODE')) {
    return null;
  }

  const reference = parseRegisteredScorerReference(assessment.metadata);
  const version = reference ? reference.scorerVersion : parseScorerVersion(assessment.metadata);
  const scorerExperimentId = reference?.experimentId ?? experimentId;
  if (!reference && version === undefined) {
    return null;
  }

  const name = reference?.scorerName ?? assessment.assessment_name;
  const nameText = (
    <span css={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }} title={name}>
      {name}
    </span>
  );
  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, minWidth: 0 }}>
      <Typography.Text size="sm" color="secondary">
        <FormattedMessage defaultMessage="Scorer" description="Label for the scorer that produced an assessment" />
      </Typography.Text>
      <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs, minWidth: 0 }}>
        {reference && scorerExperimentId ? (
          <Link
            componentId="mlflow.model_trace_explorer.assessment_scorer_link"
            to={getRegisteredScorerRoute(scorerExperimentId, reference.scorerName, reference.scorerVersion)}
            target="_blank"
            rel="noreferrer"
            onClick={(event) => event.stopPropagation()}
            css={{ display: 'inline-flex', alignItems: 'center', gap: theme.spacing.xs, minWidth: 0 }}
          >
            {nameText}
            <NewWindowIcon aria-hidden="true" css={{ flexShrink: 0 }} />
          </Link>
        ) : (
          nameText
        )}
        {version !== undefined && (
          <Typography.Text size="sm" color="secondary" css={{ flexShrink: 0 }}>
            <FormattedMessage
              defaultMessage="v{version}"
              description="Recorded version number of the scorer that produced an assessment"
              values={{ version }}
            />
          </Typography.Text>
        )}
      </div>
    </div>
  );
};
