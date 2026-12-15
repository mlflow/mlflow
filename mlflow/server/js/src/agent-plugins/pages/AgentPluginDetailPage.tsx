import {
  Spacer,
  Header,
  Breadcrumb,
  Typography,
  useDesignSystemTheme,
  Alert,
  GenericSkeleton,
  LockIcon,
  TableSkeleton,
  Button,
  DropdownMenu,
  OverflowIcon,
} from '@databricks/design-system';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import { FormattedMessage, useIntl } from 'react-intl';
import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { AgentPluginRegistryEmptyState } from '../components/AgentPluginsEmptyState';
import { Link, useParams } from '../../common/utils/RoutingUtils';
import AgentPluginRegistryRoutes from '../routes';
import type { AgentPlugin } from '../types';
import { RegistryStatusBadge } from '../../common/components/RegistryStatusBadge';
import { flexRowWrapStyles, headerIconStyles } from '../../common/styles/registry-styles';
import { AliasTag } from '../../common/components/AliasTag';
import Utils from '../../common/utils/Utils';
import { AgentPluginIcon } from '../components/AgentPluginIcon';
import { AgentPluginTags } from '../components/AgentPluginTags';
import { AgentPluginStatus } from '../types';
import {
  isAgentPluginDimmed,
  formatAgentPluginIdentity,
  formatAgentPluginStatusLabel,
  parseAgentPluginRouteParams,
  STATUS_TAG_COLOR,
} from '../utils';
import { ExpandableDescription } from '../../common/components/registry/ExpandableDescription';
import { isPermissionDeniedError, isNotFoundError } from '../../skill-registry/utils';
import { useAgentPluginQuery } from '../hooks/useAgentPluginQuery';
import { useAgentPluginVersionSelection } from '../hooks/useAgentPluginVersionSelection';
import { AgentPluginVersionList } from '../components/AgentPluginVersionList';
import { AgentPluginVersionDetail } from '../components/AgentPluginVersionDetail';

const breadcrumbs = (
  <Breadcrumb>
    <Breadcrumb.Item>
      <Link
        componentId="mlflow.agent_plugin_registry.detail.breadcrumb_back"
        to={AgentPluginRegistryRoutes.catalogRoute}
      >
        <FormattedMessage
          defaultMessage="Agent Plugins"
          description="Breadcrumb link back to the Agent Plugin Registry catalog"
        />
      </Link>
    </Breadcrumb.Item>
  </Breadcrumb>
);

const AgentPluginDetailHeader = ({
  plugin,
  canUpdate,
  onCreateVersion,
  onEdit,
  onDelete,
}: {
  plugin: AgentPlugin;
  canUpdate: boolean;
  onCreateVersion: () => void;
  onEdit: () => void;
  onDelete?: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const isDimmed = isAgentPluginDimmed(plugin);
  const aliases = plugin.aliases.filter(({ alias }) => alias !== 'latest');
  const rowStyles = { ...flexRowWrapStyles(theme), marginTop: theme.spacing.xs };

  return (
    <>
      <Header
        breadcrumbs={breadcrumbs}
        allowTitleWrap={false}
        buttons={
          <>
            {(canUpdate || onDelete) && (
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <Button
                    componentId="mlflow.skill_registry.detail.actions"
                    icon={<OverflowIcon />}
                    aria-label={intl.formatMessage({
                      defaultMessage: 'More actions',
                      description: 'Aria label for skill detail actions menu',
                    })}
                  />
                </DropdownMenu.Trigger>
                <DropdownMenu.Content>
                  {canUpdate && (
                    <DropdownMenu.Item componentId="mlflow.skill_registry.detail.actions.edit" onClick={onEdit}>
                      <FormattedMessage
                        defaultMessage="Edit"
                        description="Skill detail action that edits description and icons"
                      />
                    </DropdownMenu.Item>
                  )}
                  {onDelete && (
                    <DropdownMenu.Item componentId="mlflow.skill_registry.detail.actions.delete" onClick={onDelete}>
                      <FormattedMessage
                        defaultMessage="Delete"
                        description="Skill detail action that deletes the skill"
                      />
                    </DropdownMenu.Item>
                  )}
                </DropdownMenu.Content>
              </DropdownMenu.Root>
            )}
            {canUpdate && (
              <Button componentId="mlflow.skill_registry.create_version" type="primary" onClick={onCreateVersion}>
                <FormattedMessage
                  defaultMessage="Create skill version"
                  description="Button that adds an external-source version to this skill"
                />
              </Button>
            )}
          </>
        }
        title={
          <span css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <span css={headerIconStyles(theme)}>
              <AgentPluginIcon icons={plugin.icons} name={plugin.name} />
            </span>
            <span css={{ overflowWrap: 'anywhere' }}>
              {formatAgentPluginIdentity(plugin.name, plugin.organization)}
            </span>
            {isDimmed && (
              <RegistryStatusBadge
                componentId="mlflow.agent_plugin_registry.detail.status"
                status={
                  plugin.status && plugin.status !== AgentPluginStatus.DELETED && plugin.latest_version != null
                    ? {
                        label: formatAgentPluginStatusLabel(intl, plugin.status),
                        color: STATUS_TAG_COLOR[plugin.status],
                        version: plugin.latest_version,
                      }
                    : undefined
                }
              />
            )}
          </span>
        }
      />
      {plugin.description && (
        <ExpandableDescription
          key={plugin.description}
          text={plugin.description}
          componentId="mlflow.agent_plugin_registry.detail.description_toggle"
        />
      )}
      {Object.keys(plugin.tags).length > 0 && (
        <div css={rowStyles}>
          <AgentPluginTags tags={plugin.tags} wrap />
        </div>
      )}
    </>
  );
};

const AgentPluginDetailPage = () => {
  const { theme } = useDesignSystemTheme();
  const params = useParams<{ agentPluginKey?: string; organization?: string; agentPluginName?: string }>();
  const { name, organization } = parseAgentPluginRouteParams(params);
  const {
    data: plugin,
    isLoading: pluginLoading,
    error: pluginError,
    refetch,
  } = useAgentPluginQuery(name, organization);
  const {
    versionsQuery,
    selectedVersion,
    setSelectedVersion,
    currentVersion,
    isLoading: isVersionDetailLoading,
    isMissing: selectedVersionMissing,
    error: selectedVersionError,
  } = useAgentPluginVersionSelection(name, organization, plugin);

  // The agent plugin query is disabled without a name, and a disabled query still reports isLoading.
  if (pluginLoading && name) {
    return (
      <ScrollablePageWrapper>
        <Spacer shrinks={false} />
        <Header
          breadcrumbs={breadcrumbs}
          title={<GenericSkeleton css={{ height: theme.general.heightBase, width: 200 }} />}
        />
        <Spacer shrinks={false} />
        <div css={{ display: 'flex', gap: theme.spacing.lg }}>
          <div css={{ flex: '0 0 320px' }}>
            <TableSkeleton lines={6} />
          </div>
          <div css={{ flex: 1 }}>
            <TableSkeleton lines={4} />
          </div>
        </div>
      </ScrollablePageWrapper>
    );
  }

  if (isPermissionDeniedError(pluginError)) {
    return (
      <ScrollablePageWrapper>
        <Spacer shrinks={false} />
        <Header breadcrumbs={breadcrumbs} title="" />
        <AgentPluginRegistryEmptyState
          image={<LockIcon />}
          title={
            <FormattedMessage
              defaultMessage="Permission denied"
              description="Title for Agent Plugin detail permission-denied state"
            />
          }
          description={
            pluginError?.message || (
              <FormattedMessage
                defaultMessage="You do not have permission to view this agent plugin."
                description="Description for Agent Plugin detail permission-denied state"
              />
            )
          }
        />
      </ScrollablePageWrapper>
    );
  }

  if (pluginError || !plugin) {
    const missing = isNotFoundError(pluginError) || !pluginError;
    return (
      <ScrollablePageWrapper>
        <Spacer shrinks={false} />
        <Header breadcrumbs={breadcrumbs} title="" />
        {missing ? (
          <AgentPluginRegistryEmptyState
            title={
              <FormattedMessage
                defaultMessage="Agent Plugin not found"
                description="Title when an Agent Plugin cannot be loaded"
              />
            }
            description={
              pluginError?.message || (
                <FormattedMessage
                  defaultMessage="This agent plugin may have been deleted or the URL may be incorrect."
                  description="Description when an Agent Plugin cannot be loaded"
                />
              )
            }
          />
        ) : (
          <Alert
            componentId="mlflow.agent_plugin_registry.detail.error"
            type="error"
            message={
              <FormattedMessage
                defaultMessage="Failed to load agent plugin"
                description="Agent Plugin detail page error title"
              />
            }
            description={pluginError?.message}
            closable={false}
            actions={[
              {
                componentId: 'mlflow.agent_plugin_registry.detail.error.retry',
                children: (
                  <FormattedMessage
                    defaultMessage="Retry"
                    description="Retry button for Agent Plugin detail load error"
                  />
                ),
                onClick: () => refetch(),
              },
            ]}
          />
        )}
      </ScrollablePageWrapper>
    );
  }

  return (
    <ScrollablePageWrapper css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
      <Spacer shrinks={false} />
      <AgentPluginDetailHeader
        canUpdate
        plugin={plugin}
        onEdit={() => {}}
        onDelete={() => {}}
        onCreateVersion={() => {}}
      />
      <Spacer shrinks={false} />
      <div css={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        <div css={{ flex: '0 0 320px', display: 'flex', flexDirection: 'column' }}>
          {versionsQuery.isLoadingError ? (
            <Alert
              componentId="mlflow.agent_plugin_registry.detail.versions_error"
              type="error"
              message={versionsQuery.error.message}
              closable={false}
            />
          ) : (
            <AgentPluginVersionList
              versions={versionsQuery.versions}
              latestVersion={plugin.latest_version}
              selectedVersion={selectedVersion}
              onSelectVersion={setSelectedVersion}
              isLoading={versionsQuery.isLoading}
              onLoadMore={versionsQuery.hasNextPage ? () => void versionsQuery.fetchNextPage() : undefined}
              isFetching={versionsQuery.isFetching}
              hasRefreshError={versionsQuery.isRefetchError}
            />
          )}
        </div>
        <div
          css={{
            flex: 1,
            display: 'flex',
            flexDirection: 'column',
            minWidth: 0,
            borderLeft: `1px solid ${theme.colors.border}`,
            overflow: 'hidden',
          }}
        >
          <AgentPluginVersionDetail
            plugin={plugin}
            version={currentVersion}
            isLoading={isVersionDetailLoading}
            isMissing={selectedVersionMissing}
            error={selectedVersionError}
          />
        </div>
      </div>
    </ScrollablePageWrapper>
  );
};

export default withErrorBoundary(ErrorUtils.mlflowServices.AGENT_PLUGIN_REGISTRY, AgentPluginDetailPage);
