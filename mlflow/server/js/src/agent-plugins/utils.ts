import type { TagProps } from '@databricks/design-system';
import { buildSearchFilterClause } from '../common/utils/SearchUtils';
import type { AgentPlugin, AgentPluginStoredSourceType, AgentPluginVersion } from './types';
import { AgentPluginAction, AgentPluginStatus } from './types';
import { AgentPluginSourceType } from './types';
import type { IntlShape, MessageDescriptor } from 'react-intl';
import { defineMessages } from 'react-intl';
import { NotFoundError } from '../shared/web-shared/errors';

export const STATUS_TAG_COLOR: Record<AgentPluginStatus, TagProps['color']> = {
  [AgentPluginStatus.DRAFT]: 'charcoal',
  [AgentPluginStatus.ACTIVE]: 'lime',
  [AgentPluginStatus.DEPRECATED]: 'lemon',
  [AgentPluginStatus.DELETED]: 'coral',
};

export const AGENT_PLUGIN_QUERY_KEYS = {
  AGENT_PLUGINS_LIST: 'agent_plugins_list',
  AGENT_PLUGIN: 'agent_plugins',
  AGENT_PLUGIN_VERSIONS: 'agent_plugins_versions',
  AGENT_PLUGIN_VERSION: 'agent_plugins_version',
  AGENT_PLUGIN_VERSION_FILES: 'agent_plugins_version_files',
  AGENT_PLUGIN_FILE_CONTENT: 'agent_plugins_file_content',
};

type AgentPluginIdentity = {
  name: string;
  organization: string;
};

type AgentPluginReference = AgentPluginIdentity & {
  version?: string;
  alias?: string;
};

export const formatAgentPluginIdentity = (name: string, organization = ''): string =>
  organization ? `@${organization}/${name}` : name;

export const formatAgentPluginOrganization = (organization = ''): string => (organization ? `@${organization}` : '');

export const formatAgentPluginSourceLabel = (sourceType?: AgentPluginStoredSourceType | null): string => {
  switch (sourceType) {
    case AgentPluginSourceType.Git:
      return 'Git';
    case AgentPluginSourceType.OCI:
      return 'OCI image';
    case AgentPluginSourceType.Zip:
      return 'ZIP archive';
    case AgentPluginSourceType.MLflow:
      return 'MLflow artifacts';
    case AgentPluginSourceType.Assembled:
      return 'Assembled';
    default:
      return '';
  }
};

const AGENT_PLUGIN_STATUS_MESSAGES: Record<AgentPluginStatus, MessageDescriptor> = defineMessages({
  draft: { defaultMessage: 'Draft', description: 'Agent Plugin version status: draft' },
  active: { defaultMessage: 'Active', description: 'Agent Plugin version status: active' },
  deprecated: { defaultMessage: 'Deprecated', description: 'Agent Plugin version status: deprecated' },
  deleted: { defaultMessage: 'Deleted', description: 'Agent Plugin version status: deleted' },
});

export const formatAgentPluginStatusLabel = (intl: IntlShape, status: AgentPluginStatus): string =>
  intl.formatMessage(AGENT_PLUGIN_STATUS_MESSAGES[status]);

const safeDecode = (value: string): string => {
  try {
    return decodeURIComponent(value);
  } catch {
    return value;
  }
};

export const parseAgentPluginIdentityKey = (identity: string): AgentPluginIdentity => {
  const decoded = safeDecode(identity);
  if (!decoded.startsWith('@')) {
    return { name: decoded, organization: '' };
  }
  const slash = decoded.indexOf('/');
  if (slash === -1) {
    return { name: '', organization: decoded.slice(1) };
  }
  return { name: decoded.slice(slash + 1), organization: decoded.slice(1, slash) };
};

export const parseAgentPluginRouteParams = (params: {
  agentPluginKey?: string;
  organization?: string;
  agentPluginName?: string;
}): AgentPluginIdentity => {
  if (params.agentPluginKey) {
    return parseAgentPluginIdentityKey(params.agentPluginKey);
  }
  return {
    name: safeDecode(params.agentPluginName ?? ''),
    organization: safeDecode(params.organization ?? '').replace(/^@/, ''),
  };
};

const SEMVER =
  /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$/;

const parseSemVer = (version: string) => {
  const match = SEMVER.exec(version);
  const prerelease = match?.[4]?.split('.') ?? [];
  if (version.length > 128 || !match || match[0] !== version || prerelease.some((part) => /^0\d+$/.test(part))) {
    throw new Error(`Invalid agent plugin version: ${version}`);
  }
  return { core: [match[1], match[2], match[3]], prerelease };
};

// Safe version parser that does not throw errors
export const parseAgentPluginVersion = (version: string | null) => {
  if (!version) return undefined;
  try {
    parseSemVer(version);
    return version;
  } catch {
    return undefined;
  }
};

export const resolveDefaultAgentPluginVersion = (
  plugin?: Pick<AgentPlugin, 'latest_version'> | null,
  versions?: AgentPluginVersion[],
): string | undefined => {
  if (plugin?.latest_version != null) {
    return plugin.latest_version;
  }
  return visibleAgentPluginVersions(versions)[0]?.version;
};

const compareText = (left: string, right: string): number => (left === right ? 0 : left < right ? -1 : 1);

const compareNumericIdentifiers = (left: string, right: string): number =>
  left.length - right.length || compareText(left, right);

export const compareAgentPluginVersionStrings = (left: string, right: string): number => {
  const a = parseSemVer(left);
  const b = parseSemVer(right);
  for (let index = 0; index < 3; index++) {
    const result = compareNumericIdentifiers(a.core[index], b.core[index]);
    if (result !== 0) return result;
  }
  if (!a.prerelease.length || !b.prerelease.length) {
    return Number(!a.prerelease.length) - Number(!b.prerelease.length);
  }
  for (let index = 0; index < Math.min(a.prerelease.length, b.prerelease.length); index++) {
    const first = a.prerelease[index];
    const second = b.prerelease[index];
    const firstNumeric = /^\d+$/.test(first);
    const secondNumeric = /^\d+$/.test(second);
    const result =
      firstNumeric && secondNumeric
        ? compareNumericIdentifiers(first, second)
        : firstNumeric !== secondNumeric
          ? firstNumeric
            ? -1
            : 1
          : compareText(first, second);
    if (result !== 0) return result;
  }
  return a.prerelease.length - b.prerelease.length;
};

export const orderAgentPluginVersions = (versions: readonly AgentPluginVersion[]): AgentPluginVersion[] =>
  [...versions].sort(
    (left, right) =>
      compareAgentPluginVersionStrings(right.version, left.version) ||
      (right.creation_timestamp ?? 0) - (left.creation_timestamp ?? 0),
  );

const validateAlias = (alias: string): string => {
  if (!alias || alias.length > 256 || /[/\\@#?\s%]/.test(alias)) {
    throw new Error(`Invalid agent plugin URI alias: ${alias}`);
  }
  return alias;
};

export const formatAgentPluginUri = (
  name: string,
  organization = '',
  selector: { version?: string; alias?: string } = {},
): string => {
  if (selector.version !== undefined && selector.alias !== undefined) {
    throw new Error('Specify a version or alias, not both');
  }
  const identity = formatAgentPluginIdentity(name, organization);
  if (selector.version !== undefined) {
    parseSemVer(selector.version);
    return `agent-plugins:/${identity}/${selector.version}`;
  }
  return selector.alias === undefined
    ? `agent-plugins:/${identity}`
    : `agent-plugins:/${identity}@${validateAlias(selector.alias)}`;
};

export const parseAgentPluginUri = (uri: string): AgentPluginReference => {
  const match = /^agent-plugins:\/(?:@([^/]+)\/)?([^/@]+)(?:\/([^/@]+)|@([^/@]+))?$/.exec(uri);
  if (!match) throw new Error(`Invalid agent plugin URI: ${uri}`);
  const [, organization = '', name, version, alias] = match;
  formatAgentPluginIdentity(name, organization);
  if (version !== undefined) {
    parseSemVer(version);
    return { name, organization, version };
  }
  return alias === undefined ? { name, organization } : { name, organization, alias: validateAlias(alias) };
};

export type AgentPluginCatalogFilters = {
  searchText?: string;
  status?: AgentPluginStatus;
  organization?: string;
  tagKey?: string;
  tagValue?: string;
  sourceType?: AgentPluginStoredSourceType;
  memberName?: string;
  mcpMemberName?: string;
  mcpServerName?: string;
};

const equalsClause = (field: string, value: string | undefined): string | undefined =>
  value === undefined ? undefined : `${field} = '${value.replace(/'/g, "''")}'`;

const tagIdentifier = (key: string): string => {
  if (!key || key.includes('`') || [...key].some((character) => character.charCodeAt(0) < 32)) {
    throw new Error('Unsupported tag key in filter');
  }
  return /^[A-Za-z_][A-Za-z0-9_]*$/.test(key) ? `tags.${key}` : `tags.\`${key}\``;
};

export const buildAgentPluginCatalogFilterString = (filters: AgentPluginCatalogFilters = {}): string | undefined => {
  let tagClause: string | undefined;
  if (filters.tagKey !== undefined) {
    if (filters.tagValue === undefined) throw new Error('Tag filters require both key and value');
    tagClause = equalsClause(tagIdentifier(filters.tagKey), filters.tagValue);
  } else if (filters.tagValue !== undefined) {
    throw new Error('Tag filters require both key and value');
  }
  const clauses = [
    buildSearchFilterClause(filters.searchText?.trim(), 'search_text', { allowQuotedFirstSegment: true }),
    equalsClause('status', filters.status),
    equalsClause('organization', filters.organization),
    tagClause,
    equalsClause('source_type', filters.sourceType),
    equalsClause('member_name', filters.memberName),
    equalsClause('mcp_member_name', filters.mcpMemberName),
    equalsClause('mcp_server_name', filters.mcpServerName),
  ].filter((clause): clause is string => clause !== undefined);
  return clauses.length ? clauses.join(' AND ') : undefined;
};

export const hasAgentPluginCatalogFilters = ({
  searchText,
  status,
  organization,
  tagKey,
  tagValue,
  sourceType,
  memberName,
  mcpMemberName,
  mcpServerName,
}: AgentPluginCatalogFilters = {}): boolean =>
  Boolean(
    searchText?.trim() ||
    status ||
    organization?.trim() ||
    (tagKey !== undefined && tagValue !== undefined) ||
    sourceType ||
    memberName?.trim() ||
    mcpMemberName?.trim() ||
    mcpServerName?.trim(),
  );

export const isAgentPluginDimmed = (plugin: AgentPlugin): boolean => plugin.status !== AgentPluginStatus.ACTIVE;

export const visibleAgentPluginVersions = (versions: AgentPluginVersion[] | undefined): AgentPluginVersion[] =>
  (versions ?? []).filter((version) => version.status !== AgentPluginStatus.DELETED);

export const isNotFoundError = (error: Error | null | undefined) =>
  error instanceof NotFoundError || error?.name === 'NotFoundError';

const hasAction = (actions: AgentPluginAction[] | undefined, action: AgentPluginAction) =>
  actions === undefined || actions.includes(action);

export const getAgentPluginPermissions = (plugin?: Pick<AgentPlugin, 'allowed_actions'>) => {
  if (!plugin) {
    return { canUpdate: false, canDelete: false };
  }
  const actions = plugin.allowed_actions;
  return {
    canUpdate: hasAction(actions, AgentPluginAction.UPDATE),
    canDelete: hasAction(actions, AgentPluginAction.DELETE),
  };
};
