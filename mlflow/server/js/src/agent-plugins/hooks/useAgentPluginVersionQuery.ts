import { useMemo } from 'react';
import { useQuery } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import type { AgentPluginVersion, SearchAgentPluginVersionsResponse } from '../types';
import { AGENT_PLUGIN_QUERY_KEYS, visibleAgentPluginVersions } from '../utils';
import { AgentPluginApi } from '../api';

const AGENT_PLUGIN_VERSION_LIST_LIMIT = 100;

export const useAgentPluginVersionsQuery = (name: string, organization = '') => {
  const activeWorkspace = useActiveWorkspace();
  const queryResult = useQuery<SearchAgentPluginVersionsResponse, Error>(
    [AGENT_PLUGIN_QUERY_KEYS.AGENT_PLUGIN_VERSIONS, name, organization, activeWorkspace],
    {
      queryFn: () =>
        AgentPluginApi.searchPluginVersions(
          name,
          { order_by: ['version DESC'], max_results: AGENT_PLUGIN_VERSION_LIST_LIMIT },
          organization,
        ),
      retry: false,
      enabled: Boolean(name),
    },
  );

  const returned = queryResult.data?.agent_plugin_versions;
  const data = useMemo(() => visibleAgentPluginVersions(returned), [returned]);

  return {
    ...queryResult,
    data,
    hasMoreVersions: Boolean(queryResult.data?.next_page_token),
  };
};

export const useAgentPluginVersionQuery = (name: string, organization = '', version?: string, enabled = true) => {
  const activeWorkspace = useActiveWorkspace();

  return useQuery<AgentPluginVersion, Error>(
    [AGENT_PLUGIN_QUERY_KEYS.AGENT_PLUGIN_VERSION, name, organization, version, activeWorkspace],
    {
      queryFn: () => {
        if (version == null) {
          throw new Error('Agent plugin version is required');
        }
        return AgentPluginApi.getPluginVersion(name, version, organization);
      },
      retry: false,
      enabled: Boolean(name) && version != null && enabled,
    },
  );
};
