import { useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { useSelector } from 'react-redux';
import type { ReduxState } from '../../../redux-types';
import { getArtifacts } from '../../reducers/Reducers';
import { ArtifactNode } from '../../utils/ArtifactUtils';
import type { LoggedModelProto } from '../../types';
import type { KeyValueEntity } from '../../../common/types';
import { ArtifactBrowser, SingleSourceArtifactBrowser, type ArtifactBrowserSource } from '../ArtifactBrowser';
import { useMediaQuery } from '@databricks/web-shared/hooks';
import { compact, countBy, keyBy, uniq } from 'lodash';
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
  getArtifactLink,
  loggedModels,
  isLoadingLoggedModels,
}: {
  runUuid: string;
  runName?: string | null;
  experimentId: string;
  artifactUri?: string;
  runInputs?: UseGetRunQueryResponseInputs;
  runOutputs?: UseGetRunQueryResponseOutputs;
  runTags: Record<string, KeyValueEntity>;
  getArtifactLink?: (sourceId: string, path: string) => string;
  loggedModels?: LoggedModelProto[];
  isLoadingLoggedModels?: boolean;
}) => {
  const { theme } = useDesignSystemTheme();
  const useAutoHeight = useMediaQuery(`(min-width: ${theme.responsive.breakpoints.sm}px)`);
  const modelIds = uniq(
    compact([...(runInputs?.modelInputs ?? []), ...(runOutputs?.modelOutputs ?? [])].map(({ modelId }) => modelId)),
  );
  const modelsById = keyBy(loggedModels, ({ info }) => info?.model_id ?? '');
  const missingModelIds = isLoadingLoggedModels ? [] : modelIds.filter((id) => !modelsById[id]);
  const modelQueries = useQueries({ queries: missingModelIds.map(getLoggedModelQueryOptions) });
  const queriesById = new Map(missingModelIds.map((id, index) => [id, modelQueries[index]]));
  const runPageProps = {
    runUuid,
    runTags,
    artifactRootUri: artifactUri,
    experimentId,
    entityTags: Object.values(runTags),
  };
  const modelSources: ArtifactBrowserSource[] = modelIds.flatMap((id) => {
    const query = queriesById.get(id);
    const info = modelsById[id]?.info ?? query?.data?.model?.info;
    if (!info?.model_id && !query?.isError) return [];
    return [
      {
        id,
        name: info?.name || id,
        artifactPageProps: {
          isLoggedModelsMode: true,
          loggedModelId: id,
          experimentId: info?.experiment_id ?? experimentId,
          artifactRootUri: info?.artifact_uri ?? undefined,
          entityTags: info?.tags,
        },
      },
    ];
  });

  const steps = new Map(runOutputs?.modelOutputs?.map(({ modelId, step }) => [modelId, step]));
  const names = countBy(modelSources, 'name');
  const checkpoints = countBy(modelSources, ({ id, name }) => JSON.stringify([name, steps.get(id)]));
  const labeledModelSources = modelSources.map((source) => {
    const { id, name } = source;
    if (names[name] < 2) return source;
    const step = steps.get(id);
    const label = step != null && checkpoints[JSON.stringify([name, step])] === 1 ? `#${step}` : id;
    return { ...source, name: `${label} · ${name}` };
  });

  const rootArtifact = useSelector((state: ReduxState) => getArtifacts(runUuid, state));
  const firstOutputId = runOutputs?.modelOutputs?.[0]?.modelId;
  const defaultModelSource =
    rootArtifact && ArtifactNode.isEmpty(rootArtifact)
      ? modelSources.find(({ id }) => id === firstOutputId)
      : undefined;

  return (
    <div css={{ flex: 1, overflow: 'hidden', display: 'flex', paddingBottom: theme.spacing.md, position: 'relative' }}>
      {modelIds.length > 0 || getArtifactLink ? (
        <ArtifactBrowser
          key={runUuid}
          defaultSourceId={defaultModelSource?.id ?? runUuid}
          useAutoHeight={useAutoHeight}
          getArtifactLink={getArtifactLink}
          sections={[
            {
              id: 'run',
              heading: (
                <FormattedMessage defaultMessage="Run artifacts" description="Artifact browser section for the run" />
              ),
              sources: [{ id: runUuid, name: runName || runUuid, artifactPageProps: runPageProps }],
            },
            ...(modelSources.length
              ? [
                  {
                    id: 'models',
                    heading: (
                      <FormattedMessage
                        defaultMessage="Logged model artifacts"
                        description="Artifact browser section for models related to a run"
                      />
                    ),
                    sources: labeledModelSources,
                  },
                ]
              : []),
          ]}
        />
      ) : (
        <SingleSourceArtifactBrowser key={runUuid} id={runUuid} {...runPageProps} useAutoHeight={useAutoHeight} />
      )}
    </div>
  );
};
