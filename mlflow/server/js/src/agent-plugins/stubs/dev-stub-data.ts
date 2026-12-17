import { agentPluginFixtures, createMockAgentPlugin, createMockAgentPluginVersion } from '../test-utils';
import { AgentPluginStatus, type AgentPlugin, type AgentPluginVersion } from '../types';

export type AgentPluginDevEntry = {
  plugin: AgentPlugin;
  versions: AgentPluginVersion[];
};

const createEntry = (
  pluginOverrides: Partial<AgentPlugin>,
  versionOverrides: Partial<AgentPluginVersion> = {},
): AgentPluginDevEntry => {
  const version = createMockAgentPluginVersion({
    name: pluginOverrides.name ?? 'pr-workflow',
    organization: pluginOverrides.organization ?? 'acme',
    ...versionOverrides,
  });
  return {
    plugin: createMockAgentPlugin({
      latest_version: version.version,
      status: version.status,
      source_type: version.source_type,
      asset_counts: { skills: version.skills.length, mcp_servers: Object.keys(version.mcp_servers).length },
      aliases: version.aliases.map((alias) => ({ alias, version: version.version })),
      ...pluginOverrides,
    }),
    versions: [version],
  };
};

export const agentPluginDevEntries: AgentPluginDevEntry[] = [
  {
    plugin: agentPluginFixtures.plugin,
    versions: [agentPluginFixtures.assembled, agentPluginFixtures.packaged, agentPluginFixtures.zeroMember],
  },
  createEntry(
    { name: 'pr-workflow', organization: 'research', description: 'Research review tools', tags: { team: 'research' } },
    { source_type: 'oci', source: 'ghcr.io/research/pr-workflow:1.0.0' },
  ),
  createEntry(
    { name: 'local-tools', organization: '', description: 'Tools without an organization', tags: { team: 'platform' } },
    { source_type: 'mlflow', source: 'mlflow-artifacts:/agent-plugins/local-tools/dev-upload' },
  ),
  createEntry(
    { name: 'experimental-review', description: 'Unpublished review tools', tags: { team: 'platform', owner: '' } },
    {
      version: '1.0.0-beta.2+build.7',
      status: AgentPluginStatus.DRAFT,
      status_reason: 'Awaiting security review',
      source_type: 'git',
      source: 'https://github.com/acme/plugins.git',
      ref: 'main',
      subpath: 'experimental-review',
    },
  ),
  createEntry(
    { name: 'legacy-tools', organization: 'platform', description: null },
    {
      status: AgentPluginStatus.DEPRECATED,
      status_reason: 'Use incident-response instead',
      source_type: 'zip',
      source: 'https://example.com/plugins/legacy-tools.zip',
    },
  ),
  createEntry(
    {
      name: 'incident-response',
      organization: 'platform',
      description:
        'Investigate production incidents, correlate application logs with deployment history, identify affected services, and prepare a detailed incident report with remediation steps and follow-up actions.',
      tags: { team: 'platform', approved: 'true', 'owner/team': 'reliability' },
    },
    {
      version: '10.2.0',
      skills: ['skills:/@platform/triage/1', 'skills:/@platform/incident-report/3'],
      plugin_json: {
        $schema: 'https://agent-plugins.org/schemas/1.0.0/plugin.schema.json',
        name: 'incident-response',
        version: '10.2.0',
        description: 'Production diagnostics',
        keywords: ['observability', 'on-call'],
        author: { name: 'Site Reliability' },
      },
    },
  ),
  {
    plugin: createMockAgentPlugin({
      name: 'not-published',
      description: null,
      latest_version: null,
      status: null,
      source_type: null,
      asset_counts: { skills: 0, mcp_servers: 0 },
      aliases: [],
    }),
    versions: [],
  },
  ...Array.from({ length: 26 }, (_, index) =>
    createEntry({
      name: `team-tools-${String(index + 1).padStart(2, '0')}`,
      organization: index % 2 === 0 ? 'acme' : 'platform',
      description: `Team automation tools ${index + 1}`,
      tags: { team: index % 2 === 0 ? 'engineering' : 'platform' },
      icons: [{ src: 'https://github.com/mlflow.png', mimeType: 'image/png' }],
    }),
  ),
];
