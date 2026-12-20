import { Alert, ParagraphSkeleton, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from '@databricks/i18n';
import { useQuery } from '@databricks/web-shared/query-client';
import ScorerCardContainer from './ScorerCardContainer';
import { getRegisteredScorer } from './api';
import { convertMLflowScorerToConfig, transformScorerConfig } from './utils/scorerTransformUtils';

export const LinkedScorerVersion = ({
  experimentId,
  name,
  version,
}: {
  experimentId: string;
  name: string;
  version: number;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const query = useQuery({
    queryKey: ['mlflow', 'registered-scorer', experimentId, name, version],
    queryFn: async () => {
      const { scorer } = await getRegisteredScorer(experimentId, name, version);
      return transformScorerConfig(convertMLflowScorerToConfig(scorer));
    },
    retry: false,
  });

  return (
    <div css={{ padding: theme.spacing.sm }}>
      {query.isLoading ? (
        <ParagraphSkeleton
          label={intl.formatMessage({
            defaultMessage: 'Loading judge version…',
            description: 'Loading state for the judge version linked from an evaluation run',
          })}
        />
      ) : query.data ? (
        <ScorerCardContainer
          key={JSON.stringify([experimentId, name, version])}
          scorer={query.data}
          experimentId={experimentId}
          initiallyExpanded
          readOnly
        />
      ) : (
        <Alert
          componentId="mlflow.experiment-scorers.linked-version-unavailable"
          type="info"
          closable={false}
          message={
            <FormattedMessage
              defaultMessage="Couldn't load version {version} of judge “{name}”."
              description="Shown when a linked judge version could not be loaded"
              values={{ name, version }}
            />
          }
        />
      )}
    </div>
  );
};
