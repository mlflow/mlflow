import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { AgentPluginApi } from '../../api';
import { startAgentPluginDevStub } from '../dev-stub';
import { agentPluginDevEntries } from '../dev-stub-data';
import { agentPluginFixtures } from '../../test-utils';
import { AgentPluginStatus } from '../../types';

const setBrowserUrl = (url: string) => {
  // eslint-disable-next-line no-restricted-properties -- Exercise browser-URL scenarios without mounting a router.
  window.history.replaceState({}, '', url);
};

describe('agent plugin dev stub', () => {
  const originalEnv = process.env;
  const originalUrl = window.location.href;
  let stop: (() => void) | undefined;
  let fetchMock: jest.SpiedFunction<typeof window.fetch>;

  beforeEach(() => {
    process.env = {
      ...originalEnv,
      NODE_ENV: 'development',
      REACT_APP_AGENT_PLUGINS_STUB: 'true',
    };
    fetchMock = jest.spyOn(window, 'fetch').mockResolvedValue(new Response('{}'));
  });

  afterEach(() => {
    stop?.();
    stop = undefined;
    process.env = originalEnv;
    setBrowserUrl(originalUrl);
    jest.restoreAllMocks();
  });

  it.each([
    { NODE_ENV: 'production', REACT_APP_AGENT_PLUGINS_STUB: 'true' },
    { NODE_ENV: 'test', REACT_APP_AGENT_PLUGINS_STUB: 'true' },
    { NODE_ENV: 'development', REACT_APP_AGENT_PLUGINS_STUB: 'false' },
  ])('requires opt-in development mode: %j', (environment) => {
    process.env = { ...process.env, ...environment };
    stop = startAgentPluginDevStub();
    expect(window.fetch).toBe(fetchMock);
  });

  it('serves catalog, details, versions, and aliases without a backend', async () => {
    stop = startAgentPluginDevStub();
    expect(await AgentPluginApi.searchPlugins({ max_results: 100 })).toEqual({
      agent_plugins: agentPluginDevEntries.map(({ plugin }) => plugin),
      next_page_token: null,
    });
    expect(await AgentPluginApi.getPlugin('pr-workflow', 'acme')).toEqual({
      ...agentPluginFixtures.plugin,
      status: AgentPluginStatus.ACTIVE,
      source_type: 'assembled',
      asset_counts: { skills: 1, mcp_servers: 2 },
    });
    expect(await AgentPluginApi.getPluginVersion('pr-workflow', '2.0.0', 'acme')).toEqual(
      agentPluginFixtures.assembled,
    );
    expect(await AgentPluginApi.resolvePluginAlias('pr-workflow', 'production', 'acme')).toEqual(
      agentPluginFixtures.assembled,
    );
    const result = await AgentPluginApi.searchPluginVersions('pr-workflow', {}, 'acme');
    expect(result.agent_plugin_versions).toContainEqual(agentPluginFixtures.zeroMember);
    expect(result.agent_plugin_versions).not.toContainEqual(agentPluginFixtures.withdrawn);
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('paginates the expanded catalog without repeating entries', async () => {
    stop = startAgentPluginDevStub();

    const first = await AgentPluginApi.searchPlugins({});
    expect(first.agent_plugins).toHaveLength(25);
    expect(first.next_page_token).not.toBeNull();

    const second = await AgentPluginApi.searchPlugins({ page_token: first.next_page_token ?? undefined });
    expect(second.next_page_token).toBeNull();
    expect([...first.agent_plugins, ...second.agent_plugins]).toEqual(
      agentPluginDevEntries.map(({ plugin }) => plugin),
    );
  });

  it.each([
    ['pr-workflow', 'research', ['2.1.0', '2.0.0', '1.0.0']],
    ['local-tools', '', ['1.2.0', '1.1.0', '1.0.0']],
    ['experimental-review', 'acme', ['1.0.0-beta.10+build.12', '1.0.0-beta.2+build.7', '1.0.0-beta.1']],
    ['incident-response', 'platform', ['11.0.0-rc.1', '10.2.0', '2.9.0']],
  ])('serves multiple versions of %s in organization %s', async (name, organization, expectedVersions) => {
    stop = startAgentPluginDevStub();

    const result = await AgentPluginApi.searchPluginVersions(name, { order_by: ['version DESC'] }, organization);
    expect(result.agent_plugin_versions.map(({ version }) => version)).toEqual(expectedVersions);
    for (const version of result.agent_plugin_versions) {
      expect(version.plugin_json).toMatchObject({ name, version: version.version });
      expect(await AgentPluginApi.getPluginVersion(name, version.version, organization)).toEqual(version);
    }
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it('paginates a long version list and serves a version beyond the first page directly', async () => {
    stop = startAgentPluginDevStub();

    const name = 'long-version-list';
    const organization = 'acme';
    const params = { max_results: 100, order_by: ['version DESC'] };
    const first = await AgentPluginApi.searchPluginVersions(name, params, organization);
    expect(first.agent_plugin_versions).toHaveLength(100);
    expect(first.next_page_token).toBeTruthy();
    expect(await AgentPluginApi.getPluginVersion(name, '1.0.1', organization)).toMatchObject({ version: '1.0.1' });

    const second = await AgentPluginApi.searchPluginVersions(
      name,
      { ...params, page_token: first.next_page_token ?? undefined },
      organization,
    );
    expect(second.next_page_token).toBeNull();
    expect([...first.agent_plugin_versions, ...second.agent_plugin_versions].map(({ version }) => version)).toEqual(
      Array.from({ length: 120 }, (_, index) => `1.0.${120 - index}`),
    );
  });

  it('keeps the latest active version separate from a newer draft and resolves aliases across versions', async () => {
    stop = startAgentPluginDevStub();

    const plugin = await AgentPluginApi.getPlugin('incident-response', 'platform');
    expect(plugin).toMatchObject({
      latest_version: '10.2.0',
      status: AgentPluginStatus.ACTIVE,
      asset_counts: { skills: 2, mcp_servers: 0 },
      aliases: [
        { alias: 'next', version: '11.0.0-rc.1' },
        { alias: 'production', version: '10.2.0' },
      ],
    });
    expect(await AgentPluginApi.resolvePluginAlias('incident-response', 'next', 'platform')).toMatchObject({
      version: '11.0.0-rc.1',
      status: AgentPluginStatus.DRAFT,
      tags: { playbook: 'v11' },
    });
    expect(await AgentPluginApi.resolvePluginAlias('incident-response', 'production', 'platform')).toMatchObject({
      version: '10.2.0',
      status: AgentPluginStatus.ACTIVE,
      tags: { playbook: 'v10' },
    });
  });

  it.each([
    ["organization = ''", 'local-tools', ''],
    ["organization = 'research' AND name = 'pr-workflow'", 'pr-workflow', 'research'],
    ["status = 'draft' AND source_type = 'git'", 'experimental-review', 'acme'],
    ["status = 'deprecated' AND source_type = 'zip'", 'legacy-tools', 'platform'],
    ["tags.owner = ''", 'experimental-review', 'acme'],
    ['tags.`owner/team` = "reliability"', 'incident-response', 'platform'],
    ["search_text ILIKE '%observability%'", 'incident-response', 'platform'],
    ["member_name = 'code-review'", 'pr-workflow', 'acme'],
    ["mcp_member_name = 'search' AND mcp_server_name = 'com.acme/search'", 'pr-workflow', 'acme'],
  ])('filters catalog with %s', async (filter_string, name, organization) => {
    stop = startAgentPluginDevStub();

    const result = await AgentPluginApi.searchPlugins({ filter_string });

    expect(result.agent_plugins).toHaveLength(1);
    expect(result.agent_plugins[0]).toMatchObject({ name, organization });
    const latest = agentPluginDevEntries
      .find(({ plugin }) => plugin.name === name && plugin.organization === organization)
      ?.versions.find(({ version }) => version === result.agent_plugins[0].latest_version);
    expect(result.agent_plugins[0]).toMatchObject({
      status: latest?.status,
      source_type: latest?.source_type,
      asset_counts: {
        skills: latest?.skills.length,
        mcp_servers: Object.keys(latest?.mcp_servers ?? {}).length,
      },
    });
  });

  it('matches MCP predicates on the same member and allows an empty search result', async () => {
    stop = startAgentPluginDevStub();

    expect(
      await AgentPluginApi.searchPlugins({
        filter_string: "mcp_member_name = 'custom' AND mcp_server_name = 'com.acme/search'",
      }),
    ).toEqual({ agent_plugins: [], next_page_token: null });
  });

  it('serves versionless and unscoped plugin details', async () => {
    stop = startAgentPluginDevStub();

    expect(await AgentPluginApi.getPlugin('not-published', 'acme')).toMatchObject({
      latest_version: null,
      status: null,
      source_type: null,
      asset_counts: { skills: 0, mcp_servers: 0 },
    });
    expect(await AgentPluginApi.getPlugin('local-tools')).toMatchObject({ organization: '' });
    expect(await AgentPluginApi.searchPluginVersions('not-published', {}, 'acme')).toEqual({
      agent_plugin_versions: [],
      next_page_token: null,
    });
  });

  it('offers an empty-catalog scenario through the browser URL', async () => {
    setBrowserUrl('/?agentPluginsStub=empty#/agent-plugins');
    stop = startAgentPluginDevStub();

    expect(await AgentPluginApi.searchPlugins({})).toEqual({ agent_plugins: [], next_page_token: null });
  });

  it.each([
    ['error', 'Agent plugin registry is temporarily unavailable'],
    ['forbidden', 'Not allowed to search agent plugins'],
  ])('offers a recoverable %s scenario through the hash route', async (scenario, message) => {
    setBrowserUrl(`/#/agent-plugins?agentPluginsStub=${scenario}`);
    stop = startAgentPluginDevStub();

    await expect(AgentPluginApi.searchPlugins({})).rejects.toThrow(message);

    setBrowserUrl('/#/agent-plugins');
    expect((await AgentPluginApi.searchPlugins({})).agent_plugins).not.toHaveLength(0);
  });

  it('does not intercept mutations, unrelated paths, or other origins', async () => {
    stop = startAgentPluginDevStub();
    await AgentPluginApi.createPlugin({ name: 'new-plugin' });
    await window.fetch('/ajax-api/3.0/mlflow/skills');
    await window.fetch('https://example.com/ajax-api/3.0/mlflow/agent-plugins');
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
