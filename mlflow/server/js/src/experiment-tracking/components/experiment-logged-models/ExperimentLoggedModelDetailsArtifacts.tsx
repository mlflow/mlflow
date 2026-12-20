import { FormattedMessage } from 'react-intl';
import { keyBy } from 'lodash';
import type { LoggedModelProto } from '../../types';
import { ArtifactBrowser, SingleSourceArtifactBrowser, type ArtifactBrowserSource } from '../ArtifactBrowser';
import { useGetRunQuery } from '../run-page/hooks/useGetRunQuery';

const LoggedModelArtifactSources = ({
  modelSource,
  sourceRunId,
}: {
  modelSource: ArtifactBrowserSource;
  sourceRunId: string;
}) => {
  const { data: sourceRun } = useGetRunQuery({ runUuid: sourceRunId });
  const sections = [
    {
      id: 'model',
      heading: (
        <FormattedMessage
          defaultMessage="Logged model artifacts"
          description="Artifact browser section for the current logged model"
        />
      ),
      sources: [modelSource],
    },
  ];

  const runInfo = sourceRun?.info;
  if (runInfo) {
    const runTags = (sourceRun?.data?.tags ?? []).flatMap(({ key, value }) =>
      key === null || value === null ? [] : [{ key, value }],
    );
    sections.push({
      id: 'run',
      heading: (
        <FormattedMessage
          defaultMessage="Source run artifacts"
          description="Artifact browser section for the logged model’s source run"
        />
      ),
      sources: [
        {
          id: sourceRunId,
          name: runInfo.runName || sourceRunId,
          artifactPageProps: {
            runUuid: sourceRunId,
            experimentId: runInfo.experimentId ?? modelSource.artifactPageProps.experimentId,
            artifactRootUri: runInfo.artifactUri ?? undefined,
            runTags: keyBy(runTags, 'key'),
            entityTags: runTags,
          },
        },
      ],
    });
  }

  return <ArtifactBrowser key={modelSource.id} defaultSourceId={modelSource.id} useAutoHeight sections={sections} />;
};

export const ExperimentLoggedModelDetailsArtifacts = ({ loggedModel }: { loggedModel: LoggedModelProto }) => {
  const { info } = loggedModel;
  const modelId = info?.model_id ?? '';
  const modelSource: ArtifactBrowserSource = {
    id: modelId,
    name: info?.name || modelId,
    artifactPageProps: {
      isLoggedModelsMode: true,
      loggedModelId: modelId,
      artifactRootUri: info?.artifact_uri ?? '',
      experimentId: info?.experiment_id ?? '',
      entityTags: info?.tags,
    },
  };
  return (
    <div css={{ height: '100%', overflow: 'hidden', display: 'flex' }}>
      {info?.source_run_id ? (
        <LoggedModelArtifactSources modelSource={modelSource} sourceRunId={info.source_run_id} />
      ) : (
        <SingleSourceArtifactBrowser key={modelId} id={modelId} {...modelSource.artifactPageProps} useAutoHeight />
      )}
    </div>
  );
};
