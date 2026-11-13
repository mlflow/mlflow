import { useQuery } from '../../common/utils/reactQueryHooks';
import { SkillRegistryApi } from '../../skill-registry/api';
import type { Skill } from '../../skill-registry/types';
import { formatSkillIdentity } from '../../skill-registry/utils';
import { MCPRegistryApi } from '../../mcp-registry/api';
import { useActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';

const EMPTY_NAMES: string[] = [];
type SkillIdentity = Pick<Skill, 'name' | 'organization'>;
const EMPTY_SKILLS: SkillIdentity[] = [];
const MAX_RESULTS = 1000; // Arbitrary max results value

type NamePage = {
  names: string[];
  nextPageToken?: string | null;
};

const fetchAllNames = async (fetchPage: (pageToken?: string) => Promise<NamePage>): Promise<string[]> => {
  const names = new Set<string>();
  let pageToken: string | undefined;

  do {
    const page = await fetchPage(pageToken);
    for (const name of page.names) {
      names.add(name);
    }
    pageToken = page.nextPageToken || undefined;
  } while (pageToken);

  return [...names];
};

export const useAgentPluginMembers = (enabled: boolean) => {
  const workspace = useActiveWorkspace();

  const skills = useQuery({
    queryKey: ['agent-plugin-members', 'skill-identities', workspace],
    queryFn: async (): Promise<SkillIdentity[]> => {
      // walks skill list, formats skill name to @org/skill-name, and sets its value as { name, organization }
      const identities = new Map<string, SkillIdentity>();
      let pageToken: string | undefined;

      do {
        const response = await SkillRegistryApi.searchSkills({
          max_results: MAX_RESULTS,
          order_by: ['name ASC'],
          page_token: pageToken,
        });

        for (const { name, organization } of response.skills) {
          identities.set(formatSkillIdentity(name, organization), { name, organization });
        }

        pageToken = response.next_page_token || undefined;
      } while (pageToken);

      return [...identities.values()];
    },
    enabled,
    retry: false,
    staleTime: Infinity,
  });

  const mcpServers = useQuery({
    queryKey: ['agent-plugin-members', 'mcp-servers', workspace],
    queryFn: () =>
      fetchAllNames(async (pageToken) => {
        const response = await MCPRegistryApi.searchMCPServers({
          max_results: MAX_RESULTS,
          order_by: ['name ASC'],
          page_token: pageToken,
        });

        return {
          names: response.mcp_servers.map(({ name }) => name),
          nextPageToken: response.next_page_token,
        };
      }),
    enabled,
    retry: false,
    staleTime: Infinity,
  });

  return {
    skills: skills.data ?? EMPTY_SKILLS,
    mcpServerNames: mcpServers.data ?? EMPTY_NAMES,
    isFetching: skills.isFetching || mcpServers.isFetching,
    error: skills.error ?? mcpServers.error,
  };
};
