import { useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import type { KeyValueEntity } from '../../../common/types';
import ArtifactPage from '../ArtifactPage';
import { ArtifactBrowser, type ArtifactBrowserSource } from '../ArtifactBrowser';
import { ArtifactViewBrowserSkeleton } from '../artifact-view-components/ArtifactViewSkeleton';
import { useMediaQuery } from '@databricks/web-shared/hooks';
import { compact, uniq } from 'lodash';
import { useQueries } from '../../../common/utils/reactQueryHooks';
import { getLoggedModelQueryOptions } from '../../hooks/logged-models/useGetLoggedModelQuery';
import type { UseGetRunQueryResponseInputs, UseGetRunQueryResponseOutputs } from './hooks/useGetRunQuery';

/** A run page tab containing the artifact browser. */
export const RunViewArtifactTab = ({
  runTags,
  experimentId,
  runName,
  runInputs,
  runOutputs,
  artifactUri,
  runUuid,
}: {
  runUuid: string;
  runName?: string | null;
  experimentId: string;
  artifactUri?: string;
  runInputs?: UseGetRunQueryResponseInputs;
  runOutputs?: UseGetRunQueryResponseOutputs;
  runTags: Record<string, KeyValueEntity>;
}) => {
  const { theme } = useDesignSystemTheme();
  const useAutoHeight = useMediaQuery(`(min-width: ${theme.responsive.breakpoints.sm}px)`);
  const modelIds = uniq(
    compact([...(runInputs?.modelInputs ?? []), ...(runOutputs?.modelOutputs ?? [])].map(({ modelId }) => modelId)),
  );
  const modelQueries = useQueries({ queries: modelIds.map(getLoggedModelQueryOptions) });
  const isLoading = modelQueries.some((query) => query.isLoading);
  const runPageProps = {
    runUuid,
    runTags,
    artifactRootUri: artifactUri,
    experimentId,
    entityTags: Object.values(runTags),
  };
  const modelSources: ArtifactBrowserSource[] = modelQueries.flatMap(({ data }) => {
    const info = data?.model?.info;
    if (!info?.model_id) return [];
    return [
      {
        id: info.model_id,
        name: info.name || info.model_id,
        artifactPageProps: {
          isLoggedModelsMode: true,
          loggedModelId: info.model_id,
          experimentId: info.experiment_id ?? experimentId,
          artifactRootUri: info.artifact_uri ?? undefined,
          entityTags: info.tags,
        },
      },
    ];
  });

  return (
    <div css={{ flex: 1, overflow: 'hidden', display: 'flex', paddingBottom: theme.spacing.md, position: 'relative' }}>
      {isLoading ? (
        <ArtifactViewBrowserSkeleton />
      ) : modelSources.length > 0 ? (
        <ArtifactBrowser
          key={runUuid}
          initialSourceId={runUuid}
          useAutoHeight={useAutoHeight}
          sections={[
            {
              heading: (
                <FormattedMessage defaultMessage="Run artifacts" description="Artifact browser section for the run" />
              ),
              sources: [{ id: runUuid, name: runName || runUuid, artifactPageProps: runPageProps }],
            },
            {
              heading: (
                <FormattedMessage
                  defaultMessage="Logged model artifacts"
                  description="Artifact browser section for models related to a run"
                />
              ),
              sources: modelSources,
            },
          ]}
        />
      ) : (
        <ArtifactPage {...runPageProps} runOutputs={runOutputs} useAutoHeight={useAutoHeight} />
      )}
    </div>
  );
};
