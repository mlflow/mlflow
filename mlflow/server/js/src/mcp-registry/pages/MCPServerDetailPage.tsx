import { useCallback, useMemo } from 'react';
import {
  Alert,
  Breadcrumb,
  Button,
  ColumnsIcon,
  DropdownMenu,
  ForkHorizontalIcon,
  GenericSkeleton,
  Header,
  OverflowIcon,
  SegmentedControlButton,
  SegmentedControlGroup,
  Spacer,
  TableSkeleton,
  Tag,
  Tooltip,
  Typography,
  WarningIcon,
  ZoomMarqueeSelection,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';

import { RegistryStatusBadge } from '../../common/components/RegistryStatusBadge';
import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import { Link, useNavigate, useParams } from '../../common/utils/RoutingUtils';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { useEditAliasesModal } from '../../common/hooks/useEditAliasesModal';
import MCPRegistryRoutes from '../routes';
import {
  useMCPServerQuery,
  useMCPServerVersionsQuery,
  useLatestMCPServerVersionQuery,
  useMCPAccessEndpointsQuery,
} from '../hooks/useMCPServerDetailQuery';
import { useUpdateMCPServerVersion } from '../hooks/useMCPServerVersionMutations';
import { useCreateMCPServerVersionModal } from '../hooks/useCreateMCPServerVersionModal';
import { useUpdateMCPServerVersionMetadataModal } from '../hooks/useUpdateMCPServerVersionMetadataModal';
import { useDeleteServerModal } from '../hooks/useDeleteServerModal';
import { useEditServerModal } from '../hooks/useEditServerModal';
import { MCPServerVersionList } from '../components/MCPServerVersionList';
import { MCPServerVersionDetail } from '../components/MCPServerVersionDetail';
import { MCPServerVersionCompare } from '../components/MCPServerVersionCompare';
import { MCPServerTracesView } from '../components/MCPServerTracesView';
import { MCPServerTagsBox } from '../components/MCPServerTagsBox';
import { MCPRegistryEmptyState } from '../components/MCPRegistryEmptyState';
import { MCPServerDetailViewMode, MCPStatus } from '../types';
import { useMCPServerDetailViewState } from '../hooks/useMCPServerDetailViewState';
import { useMCPServerTracedVersions } from '../hooks/useMCPServerTracedVersions';
import { useSelectedMCPServerVersion } from '../hooks/useSelectedMCPServerVersion';
import { formatStatusLabel, LATEST_ALIAS, resolveDisplayName, STATUS_TAG_COLOR } from '../utils';
import { lineClampStyles } from '../styles';
import { useServerState } from '../hooks/useServerState';
import { MCPServerIcon } from '../components/MCPServerIcon';

const getAliasesModalTitle = (version: string) => (
  <FormattedMessage
    defaultMessage="Add/edit alias for MCP server version {version}"
    description="Title for the edit aliases modal on the MCP server detail page"
    values={{ version }}
  />
);

const MCPServerVersionsErrorState = ({ error, onRetry }: { error: Error; onRetry: () => void }) => (
  <MCPRegistryEmptyState
    fullHeight
    image={<WarningIcon />}
    title={
      <FormattedMessage
        defaultMessage="Couldn't load the versions"
        description="Title of the error state shown in place of the traces in the traces mode of the MCP server details page, when the versions in the URL can't be checked because the versions list failed to load"
      />
    }
    description={error.message}
    button={
      <Button componentId="mlflow.mcp_registry.detail.traces.versions_error.retry" onClick={() => onRetry()}>
        <FormattedMessage
          defaultMessage="Retry"
          description="Button of the error state of the traces mode of the MCP server details page that loads the versions list again"
        />
      </Button>
    }
  />
);

const MCPServerDetailPage = () => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const navigate = useNavigate();
  const params = useParams<{ serverName: string }>();
  const serverName = decodeURIComponent(params.serverName ?? '');
  const [selectedVersion, setSelectedVersion] = useSelectedMCPServerVersion();
  const updateVersionMutation = useUpdateMCPServerVersion(serverName);
  const { DeleteServerModal, openDeleteModal } = useDeleteServerModal({
    serverName,
    onDeleted: () => navigate(MCPRegistryRoutes.mcpRegistryPageRoute),
  });
  const { EditServerModal, openEditServer } = useEditServerModal({ serverName });
  const { data: server, isLoading: serverLoading, error: serverError } = useMCPServerQuery(serverName);
  const {
    data: versions,
    isLoading: versionsLoading,
    error: versionsError,
    refetch: refetchVersions,
    hasMoreVersions,
  } = useMCPServerVersionsQuery(serverName);
  const { data: latestVersion } = useLatestMCPServerVersionQuery(serverName);
  const { data: endpoints } = useMCPAccessEndpointsQuery(serverName);

  const { canUpdate, canDelete, isDimmed } = useServerState(server);

  const { viewState, setPreviewMode, setCompareMode, setTracesMode, setComparedVersion, switchSides } =
    useMCPServerDetailViewState(versions, selectedVersion, setSelectedVersion);

  const { showAllTraces, tracedVersions, tickedVersions, toggleTracedVersion, setShowAllTraces } =
    useMCPServerTracedVersions(versions);

  const currentVersion = versions?.find((v) => v.version === selectedVersion);

  const comparedVersionEntity = useMemo(
    () => versions?.find((v) => v.version === viewState.comparedVersion),
    [versions, viewState.comparedVersion],
  );

  const resolvedLatestVersion = latestVersion?.version;

  const aliasesByVersion = useMemo(() => {
    const result: Record<string, string[]> = {};
    server?.aliases?.forEach(({ alias, version }) => {
      if (!result[version]) {
        result[version] = [];
      }
      result[version].push(alias);
    });
    if (resolvedLatestVersion) {
      if (!result[resolvedLatestVersion]) {
        result[resolvedLatestVersion] = [];
      }
      if (!result[resolvedLatestVersion].includes(LATEST_ALIAS)) {
        result[resolvedLatestVersion].unshift(LATEST_ALIAS);
      }
    }
    return result;
  }, [server?.aliases, resolvedLatestVersion]);

  const filterEndpointsForVersion = useCallback(
    (version?: string) => {
      if (!endpoints || !version) return undefined;
      const versionAliases = aliasesByVersion[version] ?? [];
      return endpoints.filter((b) => {
        if (b.server_version === version) return true;
        if (b.resolved_version?.version === version) return true;
        if (b.server_alias && versionAliases.includes(b.server_alias)) return true;
        return false;
      });
    },
    [endpoints, aliasesByVersion],
  );

  const versionEndpoints = useMemo(
    () => filterEndpointsForVersion(selectedVersion) ?? endpoints,
    [filterEndpointsForVersion, selectedVersion, endpoints],
  );

  const comparedEndpoints = useMemo(
    () => filterEndpointsForVersion(viewState.comparedVersion),
    [filterEndpointsForVersion, viewState.comparedVersion],
  );

  const { CreateMCPServerVersionModal, openModal: openCreateVersionModal } = useCreateMCPServerVersionModal({
    serverName: serverName,
    server,
    latestVersion,
    onSuccess: ({ version }) => {
      setSelectedVersion(version);
    },
  });

  const { EditAliasesModal, showEditAliasesModal } = useEditAliasesModal({
    aliases: server?.aliases ?? [],
    getTitle: getAliasesModalTitle,
    onSave: async (version: string, existingAliases: string[], draftAliases: string[]) => {
      const add = draftAliases.filter((a) => !existingAliases.includes(a));
      const remove = existingAliases.filter((a) => !draftAliases.includes(a));
      await updateVersionMutation.mutateAsync({ version, aliases: { add, remove } });
    },
    description: (
      <FormattedMessage
        defaultMessage="Aliases allow you to assign a mutable, named reference to a particular MCP server version."
        description="Description for the edit aliases modal on the MCP server detail page"
      />
    ),
  });

  const { EditMCPServerVersionMetadataModal, showEditMetadataModal } = useUpdateMCPServerVersionMetadataModal({
    serverName: serverName,
  });

  const breadcrumbs = (
    <Breadcrumb>
      <Breadcrumb.Item>
        <Link componentId="mlflow.mcp_registry.detail.breadcrumb_back" to={MCPRegistryRoutes.mcpRegistryPageRoute}>
          <FormattedMessage defaultMessage="MCP" description="MCP Registry breadcrumb link" />
        </Link>
      </Breadcrumb.Item>
    </Breadcrumb>
  );

  if (serverLoading) {
    return (
      <ScrollablePageWrapper>
        <Spacer shrinks={false} />
        <Header
          breadcrumbs={breadcrumbs}
          title={<GenericSkeleton css={{ height: theme.general.heightBase, width: 200 }} />}
          buttons={<GenericSkeleton css={{ height: theme.general.heightBase, width: 120 }} />}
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

  if (serverError || !server) {
    return (
      <ScrollablePageWrapper>
        <Spacer shrinks={false} />
        <Header breadcrumbs={breadcrumbs} title="" />
        <Alert
          componentId="mlflow.mcp_registry.detail.error"
          type="error"
          message={
            <FormattedMessage
              defaultMessage="Failed to load MCP server"
              description="MCP server detail page error title"
            />
          }
          description={serverError?.message}
          closable={false}
        />
      </ScrollablePageWrapper>
    );
  }

  const displayName = resolveDisplayName(server);

  return (
    <ScrollablePageWrapper css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
      <Spacer shrinks={false} />
      <Header
        breadcrumbs={breadcrumbs}
        title={
          <span css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <MCPServerIcon
              icons={server?.icons}
              fallbackIcons={latestVersion?.server_json?.icons}
              name={serverName}
              css={{ width: 24, height: 24 }}
            />
            {displayName}
            {isDimmed && server && (
              <RegistryStatusBadge
                componentId="mlflow.mcp_registry.detail.status"
                status={
                  server.status && server.status !== MCPStatus.DELETED && server.latest_version
                    ? {
                        label: formatStatusLabel(server.status),
                        color: STATUS_TAG_COLOR[server.status],
                        version: server.latest_version,
                      }
                    : undefined
                }
              />
            )}
          </span>
        }
        buttons={
          canUpdate || canDelete ? (
            <>
              {(canUpdate || canDelete) && (
                <DropdownMenu.Root>
                  <DropdownMenu.Trigger asChild>
                    <Button
                      componentId="mlflow.mcp_registry.detail.actions"
                      icon={<OverflowIcon />}
                      aria-label={intl.formatMessage({
                        defaultMessage: 'More actions',
                        description: 'Aria label for MCP server detail actions overflow menu',
                      })}
                    />
                  </DropdownMenu.Trigger>
                  <DropdownMenu.Content>
                    {canUpdate && (
                      <DropdownMenu.Item
                        componentId="mlflow.mcp_registry.detail.actions.edit"
                        onClick={() => openEditServer(server, latestVersion?.server_json?.icons)}
                      >
                        <FormattedMessage defaultMessage="Edit" description="MCP server detail edit server action" />
                      </DropdownMenu.Item>
                    )}
                    {canDelete && (
                      <DropdownMenu.Item
                        componentId="mlflow.mcp_registry.detail.actions.delete"
                        onClick={openDeleteModal}
                      >
                        <FormattedMessage
                          defaultMessage="Delete"
                          description="MCP server detail delete server action"
                        />
                      </DropdownMenu.Item>
                    )}
                  </DropdownMenu.Content>
                </DropdownMenu.Root>
              )}
              {canUpdate && (
                <Button
                  componentId="mlflow.mcp_registry.detail.create_version"
                  type="primary"
                  onClick={openCreateVersionModal}
                >
                  <FormattedMessage
                    defaultMessage="Create new version"
                    description="MCP server detail create version button"
                  />
                </Button>
              )}
            </>
          ) : undefined
        }
      />
      {server.description && (
        <Typography.Text color="secondary" css={{ marginTop: theme.spacing.xs, ...lineClampStyles(1) }}>
          {server.description}
        </Typography.Text>
      )}
      <MCPServerTagsBox server={server} />
      <Spacer shrinks={false} />
      <div css={{ flex: 1, display: 'flex', overflow: 'hidden' }}>
        <div css={{ flex: '0 0 320px', display: 'flex', flexDirection: 'column' }}>
          <div css={{ display: 'flex', gap: theme.spacing.sm }}>
            <SegmentedControlGroup
              name="mcp-server-detail-view"
              value={viewState.mode}
              componentId="mlflow.mcp_registry.detail.view_toggle"
            >
              <SegmentedControlButton value={MCPServerDetailViewMode.PREVIEW} onClick={setPreviewMode}>
                <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
                  <ZoomMarqueeSelection />
                  <FormattedMessage defaultMessage="Preview" description="MCP server detail preview tab" />
                </div>
              </SegmentedControlButton>
              <SegmentedControlButton
                value={MCPServerDetailViewMode.COMPARE}
                onClick={setCompareMode}
                disabled={!versions?.length || versions.length < 2}
              >
                <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
                  <ColumnsIcon />
                  <FormattedMessage defaultMessage="Compare" description="MCP server detail compare tab" />
                </div>
              </SegmentedControlButton>
              <SegmentedControlButton value={MCPServerDetailViewMode.TRACES} onClick={setTracesMode}>
                <div css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.xs }}>
                  <ForkHorizontalIcon />
                  <FormattedMessage defaultMessage="Traces" description="MCP server detail traces tab" />
                </div>
              </SegmentedControlButton>
            </SegmentedControlGroup>
          </div>
          <Spacer shrinks={false} size="sm" />
          {versionsError ? (
            <Alert
              componentId="mlflow.mcp_registry.detail.versions_error"
              type="error"
              message={versionsError.message}
              closable={false}
            />
          ) : (
            <MCPServerVersionList
              versions={versions}
              selectedVersion={selectedVersion}
              comparedVersion={viewState.comparedVersion}
              mode={viewState.mode}
              onSelectVersion={setSelectedVersion}
              onSelectComparedVersion={setComparedVersion}
              tracesSelection={{
                tickedVersions,
                onToggleVersion: toggleTracedVersion,
                showAllTraces,
                onShowAllTracesChange: setShowAllTraces,
              }}
              isLoading={versionsLoading}
              serverDisplayName={displayName}
              aliasesByVersion={aliasesByVersion}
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
          {viewState.mode === MCPServerDetailViewMode.COMPARE ? (
            <MCPServerVersionCompare
              baselineVersion={currentVersion}
              comparedVersion={comparedVersionEntity}
              aliasesByVersion={aliasesByVersion}
              baselineEndpoints={versionEndpoints}
              comparedEndpoints={comparedEndpoints}
              onSwitchSides={switchSides}
            />
          ) : viewState.mode === MCPServerDetailViewMode.TRACES ? (
            // Versions in the URL count only once the list confirms them, so their traces wait for it.
            versionsError && !showAllTraces ? (
              <MCPServerVersionsErrorState error={versionsError} onRetry={refetchVersions} />
            ) : (
              <MCPServerTracesView
                serverName={serverName}
                versions={tracedVersions}
                isLoadingVersions={versionsLoading}
              />
            )
          ) : (
            <MCPServerVersionDetail
              server={server}
              version={currentVersion}
              aliasesByVersion={aliasesByVersion}
              showEditAliasesModal={showEditAliasesModal}
              onEditMetadata={canUpdate ? showEditMetadataModal : undefined}
              endpoints={versionEndpoints}
            />
          )}
        </div>
      </div>
      {EditAliasesModal}
      {EditMCPServerVersionMetadataModal}
      {CreateMCPServerVersionModal}
      {EditServerModal}
      {DeleteServerModal}
    </ScrollablePageWrapper>
  );
};

export default withErrorBoundary(ErrorUtils.mlflowServices.MCP_REGISTRY, MCPServerDetailPage);
