import { useEffect, useRef, useState } from 'react';
import {
  Alert,
  Button,
  Empty,
  Header,
  LockIcon,
  PlugIcon,
  PlusIcon,
  Spacer,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { PermissionError } from '@databricks/web-shared/errors';
import { useDebounce } from 'use-debounce';

import { ScrollablePageWrapper } from '../../common/components/ScrollablePageWrapper';
import { useNavigate } from '../../common/utils/RoutingUtils';
import { withErrorBoundary } from '../../common/utils/withErrorBoundary';
import ErrorUtils from '../../common/utils/ErrorUtils';
import { type AgentPluginCatalogFilters, hasAgentPluginCatalogFilters, parseAgentPluginIdentityKey } from '../utils';
import type { AgentPluginStatus, AgentPluginSourceType } from '../types';
import { useAgentPluginListQuery } from '../hooks/useAgentPluginListQuery';
import { headerIconStyles, flexColumnContainerStyles } from '../../mcp-registry/styles';
import { AgentPluginListFilters } from '../components/AgentPluginListFilters';
import { AgentPluginBetaTag } from '../components/AgentPluginRegistryBetaTag';
import { AgentPluginListTable } from '../components/AgentPluginListTable';

const isPermissionDeniedError = (error: Error | undefined) =>
  error instanceof PermissionError || error?.name === 'PermissionError';

const AgentPluginPage = () => {
  const { theme } = useDesignSystemTheme();
  const navigate = useNavigate();
  const [registerOpen, setRegisterOpen] = useState(false);
  const [searchFilter, setSearchFilter] = useState('');
  const [status, setStatus] = useState<AgentPluginStatus | undefined>(undefined);
  const [memberName, setMemberName] = useState('');
  const [mcpMemberName, setMcpMemberName] = useState('');
  const [mcpServerName, setMcpServerName] = useState('');
  const [tagKey, setTagKey] = useState('');
  const [tagValue, setTagValue] = useState('');
  const [organization, setOrganization] = useState('');
  const [sourceType, setSourceType] = useState<AgentPluginSourceType | undefined>(undefined);
  const [debouncedSearchFilter] = useDebounce(searchFilter, 500);
  const seenOrganizations = useRef(new Set<string>());
  const [organizations, setOrganizations] = useState<string[]>([]);

  const hasTagFilter = Boolean(tagKey.trim() && tagValue.trim());

  const catalogFilters: AgentPluginCatalogFilters = {
    searchText: debouncedSearchFilter,
    status,
    sourceType,
    organization: organization.trim() || undefined,
    memberName: memberName.trim() || undefined,
    mcpMemberName: mcpMemberName.trim() || undefined,
    mcpServerName: mcpServerName.trim() || undefined,
    tagKey: hasTagFilter ? tagKey.trim() : undefined,
    tagValue: hasTagFilter ? tagValue.trim() : undefined,
  };

  const {
    data: plugins,
    isLoading,
    error,
    hasNextPage,
    hasPreviousPage,
    onNextPage,
    onPreviousPage,
    pageSizeSelect,
    refetch,
  } = useAgentPluginListQuery(catalogFilters);

  const hasActiveFilters = hasAgentPluginCatalogFilters(catalogFilters);
  const isPermissionDenied = isPermissionDeniedError(error);
  const isPageEmpty = !isLoading && !error && !plugins?.length && !hasPreviousPage;
  const {
    data: unfilteredAgentPlugins,
    isLoading: unfilteredLoading,
    error: unfilteredError,
  } = useAgentPluginListQuery({
    enabled: isPageEmpty,
  });
  const isCheckingCatalog = isPageEmpty && unfilteredLoading;
  const isCatalogEmpty =
    isPageEmpty && !isCheckingCatalog && (!hasActiveFilters || (!unfilteredError && !unfilteredAgentPlugins?.length));
  const showHeaderCreate =
    Boolean(error) ||
    hasActiveFilters ||
    hasPreviousPage ||
    Boolean(plugins?.length) ||
    Boolean(unfilteredAgentPlugins?.length) ||
    Boolean(unfilteredError);
  const openRegister = () => setRegisterOpen(true);

  useEffect(() => {
    let added = false;
    for (const plugin of plugins ?? []) {
      if (plugin.organization && !seenOrganizations.current.has(plugin.organization)) {
        seenOrganizations.current.add(plugin.organization);
        added = true;
      }
    }
    if (added) {
      setOrganizations(Array.from(seenOrganizations.current).sort((left, right) => left.localeCompare(right)));
    }
  }, [plugins]);

  return (
    <ScrollablePageWrapper css={{ overflow: 'hidden', display: 'flex', flexDirection: 'column', flex: 1 }}>
      <Spacer shrinks={false} />
      <Header
        title={
          <span css={{ display: 'flex', alignItems: 'center', gap: theme.spacing.sm }}>
            <span css={headerIconStyles(theme)}>
              <PlugIcon />
            </span>
            <FormattedMessage defaultMessage="Agent Plugins" description="Agent Plugin Registry page title" />
            <AgentPluginBetaTag />
          </span>
        }
        buttons={
          showHeaderCreate ? (
            <Button
              componentId="mlflow.agent_plugin_registry.create"
              type="primary"
              icon={<PlusIcon />}
              onClick={openRegister}
            >
              <FormattedMessage
                defaultMessage="Create agent plugin"
                description="Button that opens agent plugin registration"
              />
            </Button>
          ) : undefined
        }
      />
      <Spacer shrinks={false} />
      <div css={flexColumnContainerStyles}>
        <div css={{ flexShrink: 0, width: '100%' }}>
          <AgentPluginListFilters
            searchFilter={searchFilter}
            onSearchFilterChange={setSearchFilter}
            status={status}
            onStatusChange={setStatus}
            organization={organization}
            onOrganizationChange={setOrganization}
            organizations={organizations}
            sourceType={sourceType}
            onSourceTypeChange={setSourceType}
            tagKey={tagKey}
            onTagKeyChange={setTagKey}
            tagValue={tagValue}
            onTagValueChange={setTagValue}
          />
        </div>
        {isPermissionDenied ? (
          <div
            css={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              minHeight: 400,
              width: '100%',
            }}
          >
            <Empty
              image={<LockIcon />}
              title={
                <FormattedMessage
                  defaultMessage="Permission denied"
                  description="Title for Agent Plugin Registry permission-denied state"
                />
              }
              description={
                error?.message || (
                  <FormattedMessage
                    defaultMessage="You do not have permission to view agent plugins."
                    description="Description for Agent Plugin Registry permission-denied state"
                  />
                )
              }
            />
          </div>
        ) : (
          <>
            {error?.message && (
              <Alert
                type="error"
                message={error.message}
                componentId="mlflow.agent_plugin_registry.error"
                closable={false}
                css={{ marginTop: theme.spacing.sm, flexShrink: 0 }}
                actions={[
                  {
                    componentId: 'mlflow.agent_plugin_registry.error.retry',
                    children: (
                      <FormattedMessage
                        defaultMessage="Retry"
                        description="Retry button for Agent Plugin Registry catalog error"
                      />
                    ),
                    onClick: () => refetch(),
                  },
                ]}
              />
            )}
            {!error && (
              <AgentPluginListTable
                agentPlugins={plugins}
                hasNextPage={hasNextPage}
                hasPreviousPage={hasPreviousPage}
                isLoading={isLoading || isCheckingCatalog}
                isFiltered={hasActiveFilters && !isCatalogEmpty}
                onCreateAgentPlugin={isCatalogEmpty ? openRegister : undefined}
                onNextPage={onNextPage}
                onPreviousPage={onPreviousPage}
                pageSizeSelect={pageSizeSelect}
              />
            )}
          </>
        )}
      </div>
    </ScrollablePageWrapper>
  );
};

export default withErrorBoundary(ErrorUtils.mlflowServices.AGENT_PLUGIN_REGISTRY, AgentPluginPage);
