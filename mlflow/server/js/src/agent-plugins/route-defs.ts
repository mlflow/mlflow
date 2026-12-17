import { createLazyRouteElement, type DocumentTitleHandle } from '../common/utils/RoutingUtils';
import { AgentPluginRegistryPageId, AgentPluginRegistryRoutePaths } from './routes';
import { formatAgentPluginIdentity, parseAgentPluginRouteParams } from './utils';

const detailTitle: DocumentTitleHandle['getPageTitle'] = (params) => {
  const { name, organization } = parseAgentPluginRouteParams(params);
  return `Agent Plugin: ${formatAgentPluginIdentity(name, organization)}`;
};

export const getAgentPluginRegistryRouteDefs = () => [
  {
    path: AgentPluginRegistryRoutePaths.catalog,
    element: createLazyRouteElement(() => import('./pages/AgentPluginPage')),
    pageId: AgentPluginRegistryPageId.catalog,
    handle: { getPageTitle: () => 'Agent Plugins' } satisfies DocumentTitleHandle,
  },
  ...[AgentPluginRegistryRoutePaths.detailWithOrganization, AgentPluginRegistryRoutePaths.detail].map((path) => ({
    path,
    element: createLazyRouteElement(() => import('./pages/AgentPluginDetailPage')),
    pageId: AgentPluginRegistryPageId.detail,
    handle: { getPageTitle: detailTitle } satisfies DocumentTitleHandle,
  })),
];
