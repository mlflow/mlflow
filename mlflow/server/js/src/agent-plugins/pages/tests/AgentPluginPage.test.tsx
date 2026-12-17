import { afterEach, beforeEach, describe, expect, it } from '@jest/globals';
import { act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from 'react-intl';
import { rest } from 'msw';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import { getAjaxUrl } from '../../../common/utils/FetchUtils';
import { testRoute, TestRouter } from '../../../common/utils/RoutingTestUtils';
import { setupServer } from '../../../common/utils/setup-msw';
import { setActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import { createMockSkill } from '../../../skill-registry/test-utils';
import { createMockMCPServer, getMockedSearchMCPServersResponse } from '../../../mcp-registry/test-utils';
import { createMockAgentPlugin } from '../../test-utils';
import { AgentPluginStatus } from '../../types';
import AgentPluginPage from '../AgentPluginPage';

const BASE_URL = 'ajax-api/3.0/mlflow/agent-plugins';

describe('AgentPluginPage', () => {
  const server = setupServer(
    rest.get(getAjaxUrl(BASE_URL), (_req, res, ctx) =>
      res(ctx.json({ agent_plugins: [createMockAgentPlugin()], next_page_token: null })),
    ),
  );

  beforeEach(() => {
    localStorage.clear();
    setActiveWorkspace(null);
  });

  afterEach(() => {
    act(() => setActiveWorkspace(null));
  });

  const renderPage = () =>
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
            <TestRouter
              routes={[
                testRoute(<AgentPluginPage />, '/agent-plugins'),
                testRoute(<div>Agent plugin detail</div>, '/agent-plugins/:organization/:agentPluginName'),
              ]}
              initialEntries={['/agent-plugins']}
            />
          </QueryClientProvider>
        </DesignSystemProvider>
      </IntlProvider>,
    );

  it('renders the catalog and navigates from a plugin to its detail route', async () => {
    renderPage();

    const link = await screen.findByRole('link', { name: 'pr-workflow' });
    expect(screen.getByText('Agent Plugins')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /create agent plugin/i })).not.toBeInTheDocument();
    expect(link).toHaveAttribute('href', '/agent-plugins/@acme/pr-workflow');

    await userEvent.click(link);
    expect(await screen.findByText('Agent plugin detail')).toBeInTheDocument();
  });

  it('shows the empty registry without offering to create a plugin', async () => {
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (_req, res, ctx) => res(ctx.json({ agent_plugins: [], next_page_token: null }))),
    );
    renderPage();

    expect(await screen.findByText('No agent plugins yet')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /create agent plugin/i })).not.toBeInTheDocument();
  });

  it('does not mistake an empty search result for an empty registry', async () => {
    const capturedFilters: (string | null)[] = [];
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        const filter = req.url.searchParams.get('filter_string');
        capturedFilters.push(filter);
        const plugins = filter?.includes('missing') ? [] : [createMockAgentPlugin()];
        return res(ctx.json({ agent_plugins: plugins, next_page_token: null }));
      }),
    );
    renderPage();
    await screen.findByRole('link', { name: 'pr-workflow' });

    await userEvent.type(screen.getByPlaceholderText('Search Agent Plugins'), 'missing');

    expect(await screen.findByText(/no agent plugins found/i)).toBeInTheDocument();
    expect(capturedFilters).toContain("search_text ILIKE '%missing%' AND status = 'active'");
    expect(screen.queryByRole('button', { name: /create agent plugin/i })).not.toBeInTheDocument();
    expect(screen.queryByText('No agent plugins yet')).not.toBeInTheDocument();
  });

  it('combines catalog filters and replaces the selected member kind', async () => {
    const capturedFilters: (string | null)[] = [];
    server.use(
      rest.get(getAjaxUrl('ajax-api/3.0/mlflow/skills'), (req, res, ctx) => {
        const secondPage = req.url.searchParams.get('page_token') === 'page-2';
        const skills = secondPage
          ? [
              createMockSkill({ name: 'code-review', organization: 'research' }),
              createMockSkill({ name: 'local-review', organization: '' }),
            ]
          : [createMockSkill({ name: 'code-review', organization: 'engineering' })];
        return res(ctx.json({ skills, next_page_token: secondPage ? null : 'page-2' }));
      }),
      getMockedSearchMCPServersResponse([createMockMCPServer({ name: 'com.acme/search' })]),
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        capturedFilters.push(req.url.searchParams.get('filter_string'));
        return res(ctx.json({ agent_plugins: [createMockAgentPlugin()], next_page_token: null }));
      }),
    );
    renderPage();
    await screen.findByRole('link', { name: 'pr-workflow' });

    await userEvent.type(screen.getByPlaceholderText('Search Agent Plugins'), 'review');
    await userEvent.click(screen.getByPlaceholderText('All organizations'));
    await userEvent.click(await screen.findByRole('option', { name: '@acme' }));
    await userEvent.click(screen.getByRole('combobox', { name: 'Source' }));
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual([
      'All sources',
      'Git',
      'OCI image',
      'ZIP archive',
      'MLflow artifacts',
      'Assembled',
    ]);
    await userEvent.click(await screen.findByRole('option', { name: 'Assembled' }));
    const memberInput = screen.getByRole('textbox', { name: 'Any member' });

    await userEvent.click(memberInput);
    await screen.findByRole('option', { name: 'local-review' });
    await screen.findByRole('option', { name: 'com.acme/search' });
    expect(screen.getAllByRole('option').map((option) => option.textContent)).toEqual([
      'code-review',
      'local-review',
      'com.acme/search',
    ]);

    await userEvent.click(screen.getByRole('option', { name: 'code-review' }));
    expect(memberInput).toHaveValue('code-review');

    const baseFilter = "search_text ILIKE '%review%' AND status = 'active' AND organization = 'acme'";
    const sourceFilter = `${baseFilter} AND source_type = 'assembled'`;

    await waitFor(() => {
      expect(capturedFilters[capturedFilters.length - 1]).toBe(`${sourceFilter} AND member_name = 'code-review'`);
    });

    await userEvent.clear(memberInput);
    await userEvent.type(memberInput, 'com.acme/search');
    await userEvent.click(await screen.findByRole('option', { name: 'com.acme/search' }));

    await waitFor(() => {
      expect(capturedFilters[capturedFilters.length - 1]).toBe(
        `${sourceFilter} AND mcp_server_name = 'com.acme/search'`,
      );
    });

    await userEvent.click(screen.getByRole('combobox', { name: 'Source' }));
    await userEvent.click(await screen.findByRole('option', { name: 'Git' }));

    await waitFor(() => {
      expect(capturedFilters[capturedFilters.length - 1]).toBe(
        `${baseFilter} AND source_type = 'git' AND mcp_server_name = 'com.acme/search'`,
      );
    });

    await userEvent.click(screen.getByRole('combobox', { name: 'Source' }));
    await userEvent.click(await screen.findByRole('option', { name: 'All sources' }));

    await waitFor(() => {
      expect(capturedFilters[capturedFilters.length - 1]).toBe(`${baseFilter} AND mcp_server_name = 'com.acme/search'`);
    });
  });

  it('passes structured status, tag, and skill/MCP membership predicates unchanged and clears them', async () => {
    const filter =
      "status = 'draft' AND tags.team = 'platform' AND member_name = 'code-review' AND mcp_member_name = 'search' AND mcp_server_name = 'com.acme/search'";
    const capturedFilters: (string | null)[] = [];
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        capturedFilters.push(req.url.searchParams.get('filter_string'));
        return res(
          ctx.json({
            agent_plugins: [createMockAgentPlugin({ status: AgentPluginStatus.DRAFT })],
            next_page_token: null,
          }),
        );
      }),
    );
    renderPage();
    await screen.findByRole('link', { name: 'pr-workflow' });
    await userEvent.click(screen.getByRole('button', { name: 'Filter by active status' }));
    const search = screen.getByPlaceholderText('Search Agent Plugins');

    await userEvent.click(search);
    await userEvent.paste(filter);
    await waitFor(() => expect(capturedFilters).toContain(filter));

    await userEvent.clear(search);
    await waitFor(() => expect(capturedFilters[capturedFilters.length - 1]).toBeNull());
    expect(screen.queryByText('Tag filters require both key and value')).not.toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'pr-workflow' })).toBeInTheDocument();
  });

  it('recovers from a failed catalog request when Retry is clicked', async () => {
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (_req, res, ctx) =>
        res(ctx.status(500), ctx.json({ error_code: 'INTERNAL_ERROR', message: 'Registry unavailable' })),
      ),
    );
    renderPage();
    expect(await screen.findByText('Registry unavailable')).toBeInTheDocument();

    server.use(
      rest.get(getAjaxUrl(BASE_URL), (_req, res, ctx) =>
        res(ctx.json({ agent_plugins: [createMockAgentPlugin()], next_page_token: null })),
      ),
    );
    await userEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByRole('link', { name: 'pr-workflow' })).toBeInTheDocument();
    expect(screen.queryByText('Registry unavailable')).not.toBeInTheDocument();
  });

  it('shows permission denial without offering a retry or exposing rows', async () => {
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (_req, res, ctx) =>
        res(
          ctx.status(403),
          ctx.json({ error_code: 'PERMISSION_DENIED', message: 'Not allowed to search agent plugins' }),
        ),
      ),
    );
    renderPage();

    expect(await screen.findByText('Permission denied')).toBeInTheDocument();
    expect(screen.getByText('Not allowed to search agent plugins')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'pr-workflow' })).not.toBeInTheDocument();
  });

  it('uses server cursors to navigate forward and back', async () => {
    const capturedTokens: (string | null)[] = [];
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        const token = req.url.searchParams.get('page_token');
        capturedTokens.push(token);
        return res(
          ctx.json({
            agent_plugins: [createMockAgentPlugin({ name: token === 'page-2' ? 'page-two' : 'page-one' })],
            next_page_token: token === 'page-2' ? null : 'page-2',
          }),
        );
      }),
    );
    renderPage();
    await screen.findByRole('link', { name: 'page-one' });

    await userEvent.click(screen.getByText('Next'));
    expect(await screen.findByRole('link', { name: 'page-two' })).toBeInTheDocument();
    expect(capturedTokens).toContain('page-2');

    await userEvent.click(screen.getByText('Previous'));
    expect(await screen.findByRole('link', { name: 'page-one' })).toBeInTheDocument();
  });
});
