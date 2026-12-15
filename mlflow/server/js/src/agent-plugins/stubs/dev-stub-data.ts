import { agentPluginFixtures, createMockAgentPlugin, createMockAgentPluginVersion } from '../test-utils';
import { AgentPluginStatus, type AgentPlugin, type AgentPluginVersion } from '../types';

export type AgentPluginDevEntry = {
  plugin: AgentPlugin;
  versions: AgentPluginVersion[];
};

const LONG_DESCRIPTION =
  'That Sam-I-am! That Sam-I-am! I do not like that Sam-I-am! Do you like green eggs and ham? I do not like them, Sam-I-am. I do not like green eggs and ham. Would you like them here or there? I would not like them here or there. I would not like them anywhere. I do not like green eggs and ham. I do not like them, Sam-I-am. Would you like them in a house? Would you like them with a mouse? | | I do not like them in a house. I do not like them with a mouse. I do not like them here or there. I do not like them anywhere. 1 do not like green eggs and ham. I do not like them, Sam-I-am. Would you eat them | in a box? Would you eat them with a fox? Not in a box, Not with a fox. E d Not in a house. ^i jen Not with a mouse. I would not eat them here or there. ela diio e hee I would not eat green eggs and ham, I do not like them, Sam-I-am. Would you? Could you? Ina car? Eat them! Eat them! Here they are. I would not, could not, You may like them. | You will see. | You may like them in a tree! 1 would not, could not in a tree. Not in a car! You let me be. I do not like them in a box. 1 do not like them with a fox. I do not like them in a house. I do not like them with a mouse. I do not like them here or there. I do not like them anywhere. I do not like green eggs and ham. I do not like them, Sam-I-am. A train! A train! an A train! A train! N Could you, would you, on a train? Not on a train! Not in a treel Not in a car! Sam! Let me be! I would not, could not, in a box. I could not, would not, with a fox. 1 will not eat them with a mouse. I will not eat them in a house. I will not eat them here or there. 1 will not eat them anywhere. I do not eat green eggs and ham. 1 do not like them, Sam-I-am. PS Say! In the dark? Here in the dark! I would not, could not, Would you, could you, in the dark? in the dark. 317. Would you, could you, 2 I would not, could not, in the rain. in the rain? ^ ES Not in the dark. Not on a train. Not in a car. Not in a tree. I do not like them, Sam, you see. Not in a house. Not in a box. Not with a mouse. Not with a fox. I will not eat them here or there. I do not like them anywhere! ia I do not like them, Sam-I-am. You do not like green eggs and ham? I would not, could not, Could you, would you, a with a goat! with a goat? NS i v N no Would you, could you, on a boat? I could not, would not, on a boat. I will not, will not, with a goat. T will not eat them in the rain. I will not eat them on a train. Not in the dark! Not in a tree! Not in a car! You let me be! I do not like them in a box. I do not like them with a fox. T will not eat them in a house. I do not like them with a mouse. I do not like them here or there. I do not like them ANYWHERE! 1 do not like them, 3 Sam-I-am. You do not like them. - So you say. Try them! Try them! And you may. Try them and you may, I say. Sam! If you will let me be, I will try them. You will see. Say! I like green eggs and ham! 1 do! Ilike them, Sam-I-am! And I would eat them in a boat. And I would eat them with a goat... And I will eat them in the rain. And in the dark. And on a train. And in a car. And in a tree. They are so good, so good, you see! So I will eat them in a box. And 1 will eat them with a fox. And 1 will eat them in a house. And 1 will eat them with a mouse. And I will eat them here and there. Say! I will eat them ANYWHERE! I do so like green eggs and ham! Thank you! Thank you, Sam-I-am!';

const createEntry = (
  pluginOverrides: Partial<AgentPlugin>,
  ...versionOverrides: Partial<AgentPluginVersion>[]
): AgentPluginDevEntry => {
  const versions = (versionOverrides.length ? versionOverrides : [{}]).map((overrides, index) =>
    createMockAgentPluginVersion({
      name: pluginOverrides.name ?? 'pr-workflow',
      organization: pluginOverrides.organization ?? 'acme',
      creation_timestamp: Date.UTC(2026, 10, 20 - index),
      last_updated_timestamp: Date.UTC(2026, 10, 20 - index),
      ...overrides,
    }),
  );
  const version = versions.find(({ version }) => version === pluginOverrides.latest_version) ?? versions[0];
  return {
    plugin: createMockAgentPlugin({
      latest_version: version.version,
      status: version.status,
      source_type: version.source_type,
      asset_counts: { skills: version.skills.length, mcp_servers: Object.keys(version.mcp_servers).length },
      aliases: versions.flatMap(({ aliases, version }) => aliases.map((alias) => ({ alias, version }))),
      ...pluginOverrides,
    }),
    versions,
  };
};

export const agentPluginDevEntries: AgentPluginDevEntry[] = [
  {
    plugin: agentPluginFixtures.plugin,
    versions: [agentPluginFixtures.assembled, agentPluginFixtures.packaged, agentPluginFixtures.zeroMember],
  },
  createEntry(
    { name: 'pr-workflow', organization: 'research', description: LONG_DESCRIPTION, tags: { team: 'research' } },
    {
      version: '2.1.0',
      source_type: 'oci',
      source: 'ghcr.io/research/pr-workflow:2.1.0',
      aliases: ['stable'],
      tags: { release: 'stable', team: 'research' },
    },
    {
      version: '2.0.0',
      status: AgentPluginStatus.DEPRECATED,
      status_reason: 'Use 2.1.0 for the updated review workflow',
      source_type: 'oci',
      source: 'ghcr.io/research/pr-workflow:2.0.0',
      tags: { release: 'previous' },
    },
    {
      version: '1.0.0',
      status: AgentPluginStatus.DEPRECATED,
      status_reason: 'Legacy research workflow',
      source_type: 'oci',
      source: 'ghcr.io/research/pr-workflow:1.0.0',
    },
  ),
  createEntry(
    { name: 'local-tools', organization: '', description: 'Tools without an organization', tags: { team: 'platform' } },
    {
      version: '1.2.0',
      source_type: 'mlflow',
      source: 'mlflow-artifacts:/agent-plugins/local-tools/dev-upload-1-2-0',
      aliases: ['desktop'],
      tags: { distribution: 'internal' },
    },
    {
      version: '1.1.0',
      status: AgentPluginStatus.DEPRECATED,
      source_type: 'mlflow',
      source: 'mlflow-artifacts:/agent-plugins/local-tools/dev-upload-1-1-0',
      created_by: 'bob@example.com',
    },
    {
      version: '1.0.0',
      status: AgentPluginStatus.DEPRECATED,
      source_type: 'mlflow',
      source: 'mlflow-artifacts:/agent-plugins/local-tools/dev-upload',
      created_by: null,
    },
  ),
  createEntry(
    { name: 'experimental-review', description: 'Unpublished review tools', tags: { team: 'platform', owner: '' } },
    {
      version: '1.0.0-beta.10+build.12',
      status: AgentPluginStatus.DRAFT,
      status_reason: 'Testing the next review pipeline',
      source_type: 'git',
      source: 'https://github.com/acme/plugins.git',
      ref: 'review-v2',
      subpath: 'experimental-review',
      aliases: ['preview'],
      tags: { pipeline: 'v2' },
    },
    {
      version: '1.0.0-beta.2+build.7',
      status: AgentPluginStatus.DRAFT,
      status_reason: 'Awaiting security review',
      source_type: 'git',
      source: 'https://github.com/acme/plugins.git',
      ref: 'main',
      subpath: 'experimental-review',
    },
    {
      version: '1.0.0-beta.1',
      status: AgentPluginStatus.DRAFT,
      source_type: 'git',
      source: 'https://github.com/acme/plugins.git',
      ref: 'initial-preview',
      subpath: 'experimental-review',
      tags: { pipeline: 'v1' },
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
      latest_version: '10.2.0',
      description:
        'Investigate production incidents, correlate application logs with deployment history, identify affected services, and prepare a detailed incident report with remediation steps and follow-up actions.',
      tags: { team: 'platform', approved: 'true', 'owner/team': 'reliability' },
    },
    {
      version: '11.0.0-rc.1',
      status: AgentPluginStatus.DRAFT,
      status_reason: 'Validating the new triage playbook',
      aliases: ['next'],
      skills: ['skills:/@platform/triage/2', 'skills:/@platform/incident-report/4'],
      tags: { playbook: 'v11' },
    },
    {
      version: '10.2.0',
      aliases: ['production'],
      tags: { playbook: 'v10' },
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
    {
      version: '2.9.0',
      status: AgentPluginStatus.DEPRECATED,
      status_reason: 'Replaced by the v10 playbook',
      skills: ['skills:/@platform/triage/1'],
      tags: { playbook: 'v2' },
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
  createEntry(
    {
      name: 'long-version-list',
      organization: 'acme',
      description: 'Long version list',
      tags: { team: 'whatever', type: 'long' },
      icons: [{ src: 'https://github.com/mlflow.png', mimeType: 'image/png' }],
    },
    ...Array.from({ length: 120 }, (_, index) => ({ version: `1.0.${120 - index}` })),
  ),
];
