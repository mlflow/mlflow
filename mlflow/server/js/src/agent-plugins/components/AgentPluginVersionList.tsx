import { useCallback } from 'react';
import { Button, Empty, Tag, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { AliasTag } from '../../common/components/AliasTag';
import { RegistryVersionList } from '../../common/components/RegistryVersionList';
import Utils from '../../common/utils/Utils';
import { formatAgentPluginStatusLabel, STATUS_TAG_COLOR } from '../utils';
import { flexColumnGapStyles, flexRowWrapStyles, tagListStyles } from '../../common/styles/registry-styles';
import type { AgentPluginVersion } from '../types';
import { AgentPluginLatestAliasTag } from './AgentPluginLatestAliasTag';

const AgentPluginVersionSummary = ({ version, isLatest }: { version: AgentPluginVersion; isLatest: boolean }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const aliases = (version.aliases ?? []).filter((alias) => alias !== 'latest');

  return (
    <div css={flexColumnGapStyles(theme)}>
      <div css={flexRowWrapStyles(theme)}>
        <Typography.Text bold>
          <FormattedMessage
            defaultMessage="Version {version}"
            description="Agent Plugin version list item label"
            values={{ version: version.version }}
          />
        </Typography.Text>
        <Tag
          componentId="mlflow.agent_plugin_registry.detail.version_status_tag"
          color={STATUS_TAG_COLOR[version.status]}
        >
          {formatAgentPluginStatusLabel(intl, version.status)}
        </Tag>
        {(isLatest || aliases.length > 0) && (
          <div css={tagListStyles(theme)}>
            {isLatest && <AgentPluginLatestAliasTag />}
            {aliases.map((alias) => (
              <AliasTag value={alias} key={alias} />
            ))}
          </div>
        )}
      </div>
      {version.creation_timestamp && (
        <Typography.Text size="sm" color="secondary">
          {Utils.formatTimestamp(version.creation_timestamp, intl)}
        </Typography.Text>
      )}
    </div>
  );
};

const getVersionKey = (version: AgentPluginVersion) => version.version;

export const AgentPluginVersionList = ({
  versions,
  latestVersion,
  selectedVersion,
  onSelectVersion,
  isLoading,
  onLoadMore,
  isFetching,
  hasRefreshError,
}: {
  versions?: AgentPluginVersion[];
  latestVersion?: string | null;
  selectedVersion?: string;
  onSelectVersion: (version: string) => void;
  isLoading?: boolean;
  onLoadMore?: () => void;
  isFetching?: boolean;
  hasRefreshError?: boolean;
}) => {
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const renderVersion = useCallback(
    (version: AgentPluginVersion) => (
      <AgentPluginVersionSummary
        version={version}
        isLatest={latestVersion != null && version.version === latestVersion}
      />
    ),
    [latestVersion],
  );
  return (
    <RegistryVersionList
      versions={versions}
      getVersionKey={getVersionKey}
      renderVersion={renderVersion}
      selectedKey={selectedVersion == null ? undefined : String(selectedVersion)}
      onSelect={(key) => onSelectVersion(key)}
      header={intl.formatMessage({
        defaultMessage: 'Versions',
        description: 'Header for the version column in the Agent Plugin versions table',
      })}
      componentId="mlflow.agent_plugin_registry.detail.versions"
      emptyState={
        <Empty
          title={
            <FormattedMessage
              defaultMessage="No versions"
              description="Empty state when a Agent Plugin has no versions"
            />
          }
          // The list leaves out deleted versions, so it can't tell a new agent plugin from one whose versions were deleted.
          description={null}
        />
      }
      isLoading={isLoading}
      footer={
        (onLoadMore || hasRefreshError) && (
          <div
            css={{ ...flexColumnGapStyles(theme, theme.spacing.xs), alignItems: 'center', padding: theme.spacing.sm }}
          >
            {hasRefreshError && (
              <div role="alert">
                <Typography.Text color="error">
                  <FormattedMessage
                    defaultMessage="Couldn't update the version list."
                    description="Error when refreshing or loading another page of Agent Plugin versions"
                  />
                </Typography.Text>
              </div>
            )}
            {onLoadMore && (
              <Button
                componentId="mlflow.agent_plugin_registry.detail.versions.load_more"
                type="tertiary"
                loading={isFetching}
                onClick={onLoadMore}
              >
                <FormattedMessage
                  defaultMessage="Load more versions"
                  description="Button to load the next page of Agent Plugin versions"
                />
              </Button>
            )}
          </div>
        )
      }
    />
  );
};
