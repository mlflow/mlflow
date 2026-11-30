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
    expect(link).toHaveAttribute('href', '/agent-plugins/@acme/pr-workflow');

    await userEvent.click(link);
    expect(await screen.findByText('Agent plugin detail')).toBeInTheDocument();
  });

  it('does not mistake an empty search result for an empty registry', async () => {
    const capturedFilters: (string | null)[] = [];
    server.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        const filter = req.url.searchParams.get('filter_string');
        capturedFilters.push(filter);
        return res(ctx.json({ agent_plugins: filter ? [] : [createMockAgentPlugin()], next_page_token: null }));
      }),
    );
    renderPage();
    await screen.findByRole('link', { name: 'pr-workflow' });

    await userEvent.type(screen.getByPlaceholderText('Search Agent Plugins'), 'missing');

    expect(await screen.findByText(/no agent plugins found/i)).toBeInTheDocument();
    expect(capturedFilters).toContain("search_text ILIKE '%missing%'");
    expect(screen.getByRole('button', { name: /create agent plugin/i })).toBeInTheDocument();
    expect(screen.queryByText(/register and catalog agent plugins/i)).not.toBeInTheDocument();
  });

  it('combines free text, organization, and the resolved-version source-type filter', async () => {
    const capturedFilters: (string | null)[] = [];
    server.use(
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
    await userEvent.click(await screen.findByRole('option', { name: 'Assembled' }));

    await waitFor(() => {
      expect(capturedFilters).toContain(
        "search_text ILIKE '%review%' AND organization = 'acme' AND source_type = 'assembled'",
      );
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
    const search = screen.getByPlaceholderText('Search Agent Plugins');

    await userEvent.type(search, filter);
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

  it('scopes rows and cursor history to the active workspace', async () => {
    const requests: { workspace: string | null; token: string | null }[] = [];
    const unblockRequests: (() => void)[] = [];
    server.use(
      rest.get(getAjaxUrl(BASE_URL), async (req, res, ctx) => {
        const workspace = req.headers.get('X-MLFLOW-WORKSPACE');
        const token = req.url.searchParams.get('page_token');
        requests.push({ workspace, token });
        if (workspace === 'team-b') {
          await new Promise<void>((resolve) => unblockRequests.push(resolve));
          return res(
            ctx.json({ agent_plugins: [createMockAgentPlugin({ name: 'team-b-plugin' })], next_page_token: null }),
          );
        }
        return res(
          ctx.json({
            agent_plugins: [createMockAgentPlugin({ name: token ? 'team-a-page-two' : 'team-a-page-one' })],
            next_page_token: token ? null : 'team-a-page-2',
          }),
        );
      }),
    );
    act(() => setActiveWorkspace('team-a'));
    renderPage();

    try {
      await screen.findByRole('link', { name: 'team-a-page-one' });
      await userEvent.click(screen.getByText('Next'));
      await screen.findByRole('link', { name: 'team-a-page-two' });

      act(() => setActiveWorkspace('team-b'));
      await waitFor(() => expect(requests.some(({ workspace }) => workspace === 'team-b')).toBe(true));

      expect(requests.filter(({ workspace }) => workspace === 'team-b')).toEqual([
        { workspace: 'team-b', token: null },
      ]);
      expect(screen.queryByRole('link', { name: /^team-a-/ })).not.toBeInTheDocument();

      unblockRequests.forEach((unblock) => unblock());
      expect(await screen.findByRole('link', { name: 'team-b-plugin' })).toBeInTheDocument();
    } finally {
      unblockRequests.forEach((unblock) => unblock());
    }
  });
});
