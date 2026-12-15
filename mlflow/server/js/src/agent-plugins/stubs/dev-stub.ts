import { parsePinnedSkillUri } from '../../skill-registry/utils';
import { agentPluginDevEntries, type AgentPluginDevEntry } from './dev-stub-data';
import { getAgentPluginFixtureResponse, mcpEndpointFixtures } from '../test-utils';

type FilterClause = { field: string; operator: string; value: string };

const parseFilter = (filter: string): FilterClause[] => {
  const clauses: FilterClause[] = [];
  const pattern =
    /(search_text|name|description|organization|status|source_type|member_name|mcp_member_name|mcp_server_name|tags\.(?:`[^`]+`|[A-Za-z_]\w*))\s*(=|ILIKE|LIKE)\s*('(?:''|[^'])*'|"(?:""|[^"])*")/gi;
  let end = 0;
  for (const match of filter.matchAll(pattern)) {
    const separator = filter.slice(end, match.index);
    if (clauses.length ? !/^\s+AND\s+$/i.test(separator) : separator.trim()) {
      throw new Error('Unsupported dev-stub filter syntax');
    }
    const quote = match[3][0];
    clauses.push({
      field: match[1],
      operator: match[2].toUpperCase(),
      value: match[3]
        .slice(1, -1)
        .split(quote + quote)
        .join(quote),
    });
    end = match.index + match[0].length;
  }
  if (filter.slice(end).trim()) throw new Error('Unsupported dev-stub filter syntax');
  return clauses;
};

const matchesValue = (value: string | null | undefined, clause: FilterClause): boolean => {
  if (value == null) return false;
  if (clause.operator === '=') return value === clause.value;
  let pattern = '';
  for (let index = 0; index < clause.value.length; index++) {
    const character = clause.value[index];
    if (character === '\\' && index + 1 < clause.value.length) {
      pattern += clause.value[++index].replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    } else {
      pattern += character === '%' ? '.*' : character === '_' ? '.' : character.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    }
  }
  return new RegExp(`^${pattern}$`, clause.operator === 'ILIKE' ? 'is' : 's').test(value);
};

const matchesEntry = ({ plugin, versions }: AgentPluginDevEntry, clauses: FilterClause[]): boolean => {
  const latest = versions.find(({ version }) => version === plugin.latest_version);
  const searchText = [
    plugin.name,
    plugin.description,
    plugin.organization,
    latest?.plugin_json.description,
    ...(latest?.plugin_json.keywords ?? []),
    latest?.plugin_json.author?.['name'],
  ]
    .filter(Boolean)
    .join(' ');
  const mcpClauses = clauses.filter(({ field }) => field === 'mcp_member_name' || field === 'mcp_server_name');
  if (
    mcpClauses.length &&
    !versions.some(({ mcp_servers }) =>
      Object.entries(mcp_servers).some(([name, reference]) =>
        mcpClauses.every((clause) =>
          matchesValue(
            clause.field === 'mcp_member_name'
              ? name
              : Object.values(mcpEndpointFixtures).find(({ endpoint_id }) => endpoint_id === reference.endpoint_id)
                  ?.server_name,
            clause,
          ),
        ),
      ),
    )
  ) {
    return false;
  }
  return clauses.every((clause) => {
    switch (clause.field) {
      case 'search_text':
        return matchesValue(searchText, clause);
      case 'name':
      case 'description':
      case 'organization':
      case 'status':
      case 'source_type':
        return matchesValue(plugin[clause.field], clause);
      case 'member_name':
        return versions.some(({ skills }) =>
          skills.some((uri) => matchesValue(parsePinnedSkillUri(uri)?.name, clause)),
        );
      case 'mcp_member_name':
      case 'mcp_server_name':
        return true;
      default:
        if (clause.field.startsWith('tags.')) {
          return matchesValue(plugin.tags[clause.field.slice(5).replace(/^`|`$/g, '')], clause);
        }
        throw new Error(`Unsupported dev-stub filter field: ${clause.field}`);
    }
  });
};

const getPage = <T>(url: URL, items: T[]) => {
  const pageSize = Number(url.searchParams.get('max_results') ?? 25);
  const token = url.searchParams.get('page_token');
  if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > 1000 || (token && !/^stub:\d+$/.test(token))) {
    throw new Error('Invalid dev-stub pagination parameters');
  }
  const offset = token ? Number(token.slice(5)) : 0;
  return {
    items: items.slice(offset, offset + pageSize),
    next_page_token: offset + pageSize < items.length ? `stub:${offset + pageSize}` : null,
  };
};

const getCatalogResponse = (url: URL) => {
  const clauses = parseFilter(url.searchParams.get('filter_string') ?? '');
  const entries = agentPluginDevEntries.filter((entry) => matchesEntry(entry, clauses));
  const { items, next_page_token } = getPage(url, entries);
  return {
    status: 200,
    body: {
      agent_plugins: items.map(({ plugin }) => plugin),
      next_page_token,
    },
  };
};

const getDevResponse = (url: URL) => {
  if (!/\/ajax-api\/3\.0\/mlflow\/agent-plugins(?:\/.*)?$/.test(url.pathname)) return undefined;
  const scenario =
    new URLSearchParams(window.location.search).get('agentPluginsStub') ??
    new URLSearchParams(window.location.hash.split('?')[1]).get('agentPluginsStub');
  if (scenario === 'error' || scenario === 'forbidden') {
    return {
      status: scenario === 'error' ? 500 : 403,
      body: {
        error_code: scenario === 'error' ? 'INTERNAL_ERROR' : 'PERMISSION_DENIED',
        message:
          scenario === 'error'
            ? 'Agent plugin registry is temporarily unavailable'
            : 'Not allowed to search agent plugins',
      },
    };
  }
  if (url.pathname.endsWith('/agent-plugins')) {
    return scenario === 'empty'
      ? { status: 200, body: { agent_plugins: [], next_page_token: null } }
      : getCatalogResponse(url);
  }
  for (const { plugin, versions } of agentPluginDevEntries) {
    const response = getAgentPluginFixtureResponse(url, plugin, versions);
    if (response?.status === 200 && 'agent_plugin_versions' in response.body) {
      const { items, next_page_token } = getPage(url, versions);
      return { status: 200, body: { agent_plugin_versions: items, next_page_token } };
    }
    if (response?.status !== 404) return response;
  }
  return { status: 404, body: { error_code: 'RESOURCE_DOES_NOT_EXIST', message: 'Agent plugin not found' } };
};

export const startAgentPluginDevStub = (): (() => void) => {
  if (process.env['NODE_ENV'] !== 'development' || process.env['REACT_APP_AGENT_PLUGINS_STUB'] !== 'true') {
    return () => {};
  }
  const originalFetch = window.fetch;
  const stubFetch: typeof window.fetch = async (input, init) => {
    const request = input instanceof Request ? input : undefined;
    const url = new URL(request?.url ?? String(input), window.location.href);
    const method = (init?.method ?? request?.method ?? 'GET').toUpperCase();
    if (url.origin !== window.location.origin || method !== 'GET') {
      return originalFetch.call(window, input, init);
    }
    let response;
    try {
      response = getDevResponse(url);
    } catch (error) {
      response = { status: 400, body: { error_code: 'INVALID_PARAMETER_VALUE', message: (error as Error).message } };
    }
    if (!response) return originalFetch.call(window, input, init);
    if ((init?.signal ?? request?.signal)?.aborted) {
      throw new DOMException('The operation was aborted.', 'AbortError');
    }
    return new Response(JSON.stringify(response.body), {
      status: response.status,
      headers: { 'Content-Type': 'application/json' },
    });
  };
  window.fetch = stubFetch;
  return () => {
    if (window.fetch === stubFetch) window.fetch = originalFetch;
  };
};
