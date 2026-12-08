import { useQuery } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { AGENT_PLUGIN_QUERY_KEYS } from '../utils';
import { AgentPluginApi } from '../api';
import type { AgentPlugin } from '../types';

export const useAgentPluginQuery = (name: string, organization = '') => {
  const activeWorkspace = useActiveWorkspace();

  return useQuery<AgentPlugin, Error>([AGENT_PLUGIN_QUERY_KEYS.AGENT_PLUGIN, name, organization, activeWorkspace], {
    queryFn: () => AgentPluginApi.getPlugin(name, organization),
    retry: false,
    enabled: Boolean(name),
  });
};
