import {
  Spacer,
  Header,
  Breadcrumb,
  Button,
  DropdownMenu,
  OverflowIcon,
  Typography,
  useDesignSystemTheme,
  Alert,
  GenericSkeleton,
  LockIcon,
  TableSkeleton,
} from '@databricks/design-system';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import { FormattedMessage, useIntl } from 'react-intl';
import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { AgentPluginRegistryEmptyState } from '../components/AgentPluginsEmptyState';
import { Link, useNavigate, useParams } from '../../common/utils/RoutingUtils';
import AgentPluginRegistryRoutes from '../routes';
import type { AgentPlugin } from '../types';
import { RegistryStatusBadge } from '../../common/components/RegistryStatusBadge';
import { headerIconStyles } from '../../mcp-registry/styles';
import { AgentPluginIcon } from '../components/AgentPluginIcon';
import { SkillPencilButton as AgentPluginPencilButton } from '../../skill-registry/components/SkillPencilButton';
import { AgentPluginTags } from '../components/AgentPluginTags';
import { AgentPluginStatus } from '../types';
import {
  isAgentPluginDimmed,
  formatAgentPluginOrganization,
  formatAgentPluginStatusLabel,
  parseAgentPluginRouteParams,
  STATUS_TAG_COLOR,
  getAgentPluginPermissions,
} from '../utils';
import { ExpandableDescription } from '../../common/components/registry/ExpandableDescription';
import { useState, useMemo } from 'react';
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
  onEditTags,
  onDelete,
}: {
  plugin: AgentPlugin;
  canUpdate: boolean;
  onCreateVersion: () => void;
  onEdit: () => void;
  onEditTags: () => void;
  onDelete?: () => void;
}) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const isDimmed = isAgentPluginDimmed(plugin);
  const organizationLabel = formatAgentPluginOrganization(plugin.organization);
  const hasTags = Object.keys(plugin.tags || {}).length > 0;

  return (
    <>
      <Header
        breadcrumbs={breadcrumbs}
        // A long name wraps within the title instead of pushing the actions onto their own line.
        allowTitleWrap={false}
        title={
          <span css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <span css={headerIconStyles(theme)}>
              <AgentPluginIcon icons={plugin.icons} name={plugin.name} />
            </span>
            {plugin.name}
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
        buttons={
          <>
            {(canUpdate || onDelete) && (
              <DropdownMenu.Root>
                <DropdownMenu.Trigger asChild>
                  <Button
                    componentId="mlflow.agent_plugin_registry.detail.actions"
                    icon={<OverflowIcon />}
                    aria-label={intl.formatMessage({
                      defaultMessage: 'More actions',
                      description: 'Aria label for agent plugin detail actions menu',
                    })}
                  />
                </DropdownMenu.Trigger>
                <DropdownMenu.Content>
                  {onDelete && (
                    <DropdownMenu.Item
                      componentId="mlflow.agent_plugin_registry.detail.actions.delete"
                      onClick={onDelete}
                    >
                      <FormattedMessage
                        defaultMessage="Delete"
                        description="Agent Plugin detail action that deletes the agent plugin"
                      />
                    </DropdownMenu.Item>
                  )}
                </DropdownMenu.Content>
              </DropdownMenu.Root>
            )}
          </>
        }
      />
      {organizationLabel && (
        <Typography.Text color="secondary" css={{ marginTop: theme.spacing.xs }}>
          {organizationLabel}
        </Typography.Text>
      )}
      {plugin.description && (
        <ExpandableDescription
          key={plugin.description}
          text={plugin.description}
          componentId="mlflow.agent_plugin_registry.detail.description_toggle"
        />
      )}
      {(hasTags || canUpdate) && (
        <div
          css={{
            marginTop: theme.spacing.xs,
            display: 'flex',
            flexWrap: 'wrap',
            alignItems: 'center',
            gap: theme.spacing.xs,
          }}
        >
          {hasTags && <AgentPluginTags tags={plugin.tags} wrap />}
          {canUpdate && (
            <AgentPluginPencilButton
              componentId="mlflow.agent_plugin_registry.detail.tags.edit"
              label={intl.formatMessage({
                defaultMessage: 'Edit tags',
                description: 'Aria label for editing agent plugin parent tags',
              })}
              onClick={onEditTags}
            />
          )}
        </div>
      )}
    </>
  );
};

const AgentPluginDetailPage = () => {
  const { theme } = useDesignSystemTheme();
  const params = useParams<{ agentPluginKey?: string; organization?: string; agentPluginName?: string }>();
  const { name, organization } = parseAgentPluginRouteParams(params);
  const [createVersionOpen, setCreateVersionOpen] = useState(false);
  const {
    data: plugin,
    isLoading: pluginLoading,
    error: pluginError,
    refetch,
  } = useAgentPluginQuery(name, organization);
  const {
    versionsQuery: { data: versions, hasMoreVersions, isLoading: versionsLoading, error: versionsError },
    selectedVersion,
    setSelectedVersion,
    currentVersion,
    isLoading: isVersionDetailLoading,
    isMissing: selectedVersionMissing,
    error: selectedVersionError,
  } = useAgentPluginVersionSelection(name, organization, plugin);

  const permissions = getAgentPluginPermissions(plugin);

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
        plugin={plugin}
        canUpdate={permissions.canUpdate}
        onCreateVersion={() => setCreateVersionOpen(true)}
        onEdit={() => {}}
        onEditTags={() => {}}
        onDelete={permissions.canDelete ? undefined : undefined}
      />
      <Spacer shrinks={false} />
      <div css={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        <div css={{ flex: '0 0 320px', display: 'flex', flexDirection: 'column' }}>
          {versionsError ? (
            <Alert
              componentId="mlflow.agent_plugin_registry.detail.versions_error"
              type="error"
              message={versionsError.message}
              closable={false}
            />
          ) : (
            <AgentPluginVersionList
              versions={versions}
              latestVersion={plugin.latest_version}
              selectedVersion={selectedVersion}
              onSelectVersion={setSelectedVersion}
              isLoading={versionsLoading}
              hasMoreVersions={hasMoreVersions}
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
