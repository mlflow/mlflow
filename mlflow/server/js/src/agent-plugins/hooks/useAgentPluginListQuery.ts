import { useCursorPaginatedQuery } from '../../common/hooks/useCursorPaginatedQuery';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { AgentPluginApi } from '../api';
import type { AgentPlugin, SearchAgentPluginsResponse } from '../types';
import type { AgentPluginCatalogFilters } from '../utils';
import { AGENT_PLUGIN_QUERY_KEYS, buildAgentPluginCatalogFilterString } from '../utils';

export const useAgentPluginListQuery = ({
  searchText,
  status,
  organization,
  tagKey,
  tagValue,
  sourceType,
  memberName,
  mcpMemberName,
  mcpServerName,
  enabled = true,
}: AgentPluginCatalogFilters & { enabled?: boolean } = {}) => {
  const activeWorkspace = useActiveWorkspace();

  return useCursorPaginatedQuery<SearchAgentPluginsResponse, AgentPlugin[]>({
    queryKeyPrefix: AGENT_PLUGIN_QUERY_KEYS.AGENT_PLUGINS_LIST,
    searchFilter: searchText,
    extraQueryKeys: {
      status,
      organization,
      tagKey,
      tagValue,
      sourceType,
      activeWorkspace,
      memberName,
      mcpMemberName,
      mcpServerName,
    },
    storageKey: 'agent_plugin_registry.page_size',
    queryFn: ({ searchFilter, pageToken, pageSize }) => {
      return AgentPluginApi.searchPlugins({
        filter_string: buildAgentPluginCatalogFilterString({
          searchText: searchFilter,
          status,
          organization,
          tagKey,
          tagValue,
          sourceType,
          memberName,
          mcpMemberName,
          mcpServerName,
        }),
        page_token: pageToken,
        max_results: pageSize,
      });
    },
    extractData: (response) => response.agent_plugins,
    enabled,
    keepPreviousData: false,
  });
};
