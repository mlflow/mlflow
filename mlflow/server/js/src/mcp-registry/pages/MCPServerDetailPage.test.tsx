import { describe, it, expect, jest, beforeEach } from '@jest/globals';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { testRoute, TestRouter } from '../../common/utils/RoutingTestUtils';
import { useLocation, useNavigate } from '../../common/utils/RoutingUtils';
import { rest } from 'msw';
import { setupServer } from '../../common/utils/setup-msw';
import MCPServerDetailPage from './MCPServerDetailPage';
import { TransportType, MCPStatus, MCPServerAction } from '../types';
import {
  createMockMCPServer,
  createMockMCPServerVersion,
  createMockAccessEndpoint,
  getMockedGetMCPServerResponse,
  getMockedGetMCPServerErrorResponse,
  getMockedSearchMCPServerVersionsResponse,
  getMockedSearchMCPServerVersionsErrorResponse,
  getMockedDeleteMCPServerVersionResponse,
  getMockedDeleteMCPServerResponse,
  getMockedGetLatestMCPServerVersionResponse,
  getMockedUpdateMCPServerResponse,
  getMockedUpdateMCPServerVersionResponse,
  getMockedSetMCPServerTagResponse,
  getMockedDeleteMCPServerTagResponse,
  getMockedCurrentUserResponse,
  getMockedSearchAccessEndpointsResponse,
} from '../test-utils';
import { makeTrace } from '../../experiment-tracking/components/experiment-page/components/traces-v4/test-utils/mockTraces';

// Monaco does not render in jsdom; stand the editor in with a labelled textarea.
jest.mock('../../experiment-tracking/pages/experiment-evaluation-datasets-v2/components/LazyJsonRecordEditor', () => ({
  LazyJsonRecordEditor: ({
    ariaLabel,
    value,
    onChange,
  }: {
    ariaLabel: string;
    value: string;
    onChange: (next: string) => void;
  }) => <textarea aria-label={ariaLabel} value={value} onChange={(e) => onChange(e.target.value)} />,
}));

// Each row search answers with one trace whose input is its filter, so a test reads the filter on screen.
let traceSearchCount = 0;
// Every search, the one-trace check for an empty state included.
let traceSearchFilters: string[] = [];
const traceSearchHandler = rest.post('*/ajax-api/3.0/mlflow/traces/search', async (req, res, ctx) => {
  const { filter = '', max_results: maxResults } = (await req.json()) as { filter?: string; max_results?: number };
  traceSearchFilters.push(filter);
  if (maxResults === 1) {
    return res(ctx.json({ traces: [] }));
  }
  traceSearchCount += 1;
  return res(ctx.json({ traces: [makeTrace(`tr-${traceSearchCount}`, { request_preview: filter })] }));
});

const NavigationControls = () => {
  const { search } = useLocation();
  const navigate = useNavigate();
  return (
    <>
      <output data-testid="url-search">{search}</output>
      <button onClick={() => navigate(-1)}>Back</button>
      <button onClick={() => navigate(1)}>Forward</button>
      <button onClick={() => navigate('/experiments/1/traces')}>Leave the page</button>
    </>
  );
};
const urlParams = () => new URLSearchParams(screen.getByTestId('url-search').textContent ?? '');

const findTracesView = () => screen.findByPlaceholderText('Add a filter');
const queryTracesView = () => screen.queryByPlaceholderText('Add a filter');
const searchBox = () => screen.getByRole('combobox', { name: 'Type something to use full text search' });

const expectTracesFilteredBy = async (serverAndVersionFilter: string) => {
  expect(
    await screen.findByText((text) => text.startsWith(`${serverAndVersionFilter} AND attributes.timestamp_ms`)),
  ).toBeInTheDocument();
};

const mockServer = createMockMCPServer({
  name: 'dev.mainline/mcp',
  display_name: 'Mainline',
  description: 'A test server',
});
const mockVersion = createMockMCPServerVersion({
  name: 'dev.mainline/mcp',
  version: '1',
  status: MCPStatus.ACTIVE,
  server_json: {
    name: 'dev.mainline/mcp',
    version: '1.0.0',
    title: 'Mainline',
    description: 'Gives your AI agent your story map.',
    packages: [
      {
        registryType: 'npm',
        identifier: '@mainline/mcp-server',
        version: '1.0.0',
        runtimeHint: 'npx',
        transport: { type: TransportType.STDIO },
        environmentVariables: [
          { name: 'API_KEY', description: 'API key for authentication', isRequired: true, isSecret: true },
          { name: 'LOG_LEVEL', description: 'Logging verbosity' },
        ],
      },
      {
        registryType: 'pypi',
        identifier: 'mainline-mcp-server',
        transport: { type: TransportType.STDIO },
      },
    ],
    remotes: [{ type: TransportType.STREAMABLE_HTTP, url: 'https://api.mainline.dev/mcp' }],
  },
});

const defaultHandlers = [
  getMockedGetLatestMCPServerVersionResponse(mockVersion),
  getMockedGetMCPServerResponse(mockServer),
  getMockedSearchMCPServerVersionsResponse([mockVersion]),
  getMockedSearchAccessEndpointsResponse([]),
  getMockedDeleteMCPServerVersionResponse(),
  getMockedDeleteMCPServerResponse(),
  getMockedCurrentUserResponse({ isAdmin: true }),
  traceSearchHandler,
  rest.get('*/ajax-api/3.0/mlflow/server-info', (_req, res, ctx) => res(ctx.json({ store_type: 'SqlStore' }))),
];

describe('MCPServerDetailPage', () => {
  const server = setupServer(...defaultHandlers);

  beforeEach(() => {
    traceSearchCount = 0;
    traceSearchFilters = [];
  });

  const renderPage = (initialEntries = ['/mcp-registry/dev.mainline%2Fmcp']) => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    render(<MCPServerDetailPage />, {
      wrapper: ({ children }) => (
        <IntlProvider locale="en">
          <TestRouter
            routes={[
              testRoute(
                <DesignSystemProvider>
                  <QueryClientProvider client={queryClient}>
                    <NavigationControls />
                    {children}
                  </QueryClientProvider>
                </DesignSystemProvider>,
                '/mcp-registry/:serverName',
              ),
              testRoute(<div data-testid="mcp-registry-list" />, '/mcp-registry'),
              testRoute(
                <div data-testid="other-page">
                  <NavigationControls />
                </div>,
                '*',
              ),
            ]}
            initialEntries={initialEntries}
          />
        </IntlProvider>
      ),
    });
  };

  it('renders breadcrumb and server name', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getAllByText('Mainline').length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getAllByText('MCP').length).toBeGreaterThanOrEqual(1);
  });

  it('renders version list with status badge', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('1')).toBeInTheDocument();
    });
    expect(screen.getAllByText('active').length).toBeGreaterThanOrEqual(1);
  });

  it('renders version detail metadata', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });
    expect(screen.getAllByText('dev.mainline/mcp').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('Gives your AI agent your story map.')).toBeInTheDocument();
  });

  it('renders error state when server not found', async () => {
    server.use(getMockedGetMCPServerErrorResponse(404, 'Server not found'));
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Failed to load MCP server')).toBeInTheDocument();
    });
  });

  it('shows packages in version detail', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('Run locally')).toBeInTheDocument();
    });
    expect(screen.getByText('npm')).toBeInTheDocument();
    expect(screen.getByText('pypi')).toBeInTheDocument();
  });

  it('shows remotes in version detail', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('Official endpoints')).toBeInTheDocument();
    });
    expect(screen.getByText('streamable-http')).toBeInTheDocument();
    expect(screen.getByText('https://api.mainline.dev/mcp')).toBeInTheDocument();
  });

  it('expands a package row to show environment variables', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('npm')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByRole('button', { name: /Expand package @mainline\/mcp-server/ }));
    await waitFor(() => {
      expect(screen.getByText('View details')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText('View details'));
    await waitFor(() => {
      expect(screen.getByText('Environment Variables (2)')).toBeInTheDocument();
    });
    expect(screen.getByText('API_KEY')).toBeInTheDocument();
    expect(screen.getByText('required')).toBeInTheDocument();
    expect(screen.getByText('secret')).toBeInTheDocument();
    expect(screen.getByText('API key for authentication')).toBeInTheDocument();
    expect(screen.getByText('LOG_LEVEL')).toBeInTheDocument();
  });

  it('toggles raw server.json view', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('View raw server.json')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText('View raw server.json'));
    await waitFor(() => {
      expect(screen.getByText(/"name": "dev.mainline\/mcp"/)).toBeInTheDocument();
    });
    expect(screen.getByText('Hide raw server.json')).toBeInTheDocument();

    await userEvent.click(screen.getByText('Hide raw server.json'));
    await waitFor(() => {
      expect(screen.queryByText(/"name": "dev.mainline\/mcp"/)).not.toBeInTheDocument();
    });
  });

  it('updates version status from an inline selector after clicking the status edit button', async () => {
    const updatedVersion = createMockMCPServerVersion({
      ...mockVersion,
      status: MCPStatus.DEPRECATED,
    });
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    server.use(
      getMockedUpdateMCPServerVersionResponse(updatedVersion),
      getMockedGetLatestMCPServerVersionResponse(updatedVersion),
      getMockedSearchMCPServerVersionsResponse([updatedVersion]),
    );

    expect(screen.getAllByText(MCPStatus.ACTIVE).length).toBeGreaterThanOrEqual(1);
    await userEvent.click(screen.getByLabelText('Edit version status'));

    const statusSelect = screen.getByRole('combobox', { name: 'Version status' });
    expect(statusSelect).toHaveTextContent('Active');
    await userEvent.click(await screen.findByRole('option', { name: 'Deprecated' }));

    await waitFor(() => {
      expect(screen.queryByRole('combobox', { name: 'Version status' })).not.toBeInTheDocument();
      expect(screen.getAllByText(MCPStatus.DEPRECATED).length).toBeGreaterThanOrEqual(1);
    });
    expect(screen.getByLabelText('Edit version status')).toBeInTheDocument();
  });

  it('selects different version when multiple exist', async () => {
    const version2 = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '2',
      status: MCPStatus.DRAFT,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '2.0.0',
        title: 'Mainline v2',
        description: 'Updated version.',
      },
    });
    server.use(getMockedSearchMCPServerVersionsResponse([mockVersion, version2]));

    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText('2'));
    await waitFor(() => {
      expect(screen.getByText('Viewing version 2')).toBeInTheDocument();
    });
  });

  it('opens delete version confirmation modal', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByRole('button', { name: /Delete version/ }));
    await waitFor(() => {
      expect(screen.getByText(/Are you sure you want to delete version/)).toBeInTheDocument();
    });
  });

  it('opens delete server confirmation modal from overflow menu', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getAllByText('Mainline').length).toBeGreaterThanOrEqual(1);
    });

    await userEvent.click(screen.getByRole('button', { name: 'More actions' }));
    const menuItems = await screen.findAllByRole('menuitem');
    const deleteItem = menuItems.find((item) => item.textContent === 'Delete');
    expect(deleteItem).toBeDefined();
    await userEvent.click(deleteItem!);
    await waitFor(() => {
      expect(screen.getByText(/Are you sure you want to delete this MCP server/)).toBeInTheDocument();
    });
  });

  it('selects first version by default when multiple exist', async () => {
    const version2 = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '2',
      status: MCPStatus.DRAFT,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '2.0.0',
        title: 'Mainline v2',
        description: 'Updated version.',
      },
    });
    server.use(getMockedSearchMCPServerVersionsResponse([mockVersion, version2]));

    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });
  });

  it('does not rewrite URL when version param is not in loaded page', async () => {
    renderPage(['/mcp-registry/dev.mainline%2Fmcp?version=nonexistent']);
    await waitFor(() => {
      expect(screen.getByText('Select a version to view details.')).toBeInTheDocument();
    });
  });

  it('persists selected version across clicks', async () => {
    const version2 = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '2',
      status: MCPStatus.DRAFT,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '2.0.0',
        title: 'Mainline v2',
        description: 'Updated version.',
      },
    });
    server.use(getMockedSearchMCPServerVersionsResponse([mockVersion, version2]));

    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText('2'));
    await waitFor(() => {
      expect(screen.getByText('Viewing version 2')).toBeInTheDocument();
    });
  });

  it('disables all status transitions for deleted version', async () => {
    const deletedVersion = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '1',
      status: MCPStatus.DELETED,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '1.0.0',
        title: 'Mainline',
        description: 'Deleted version.',
      },
    });
    server.use(getMockedSearchMCPServerVersionsResponse([deletedVersion]));
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByLabelText('Edit version status'));

    const statusSelect = screen.getByRole('combobox', { name: 'Version status' });
    expect(statusSelect).toHaveTextContent('Deleted');

    const options = within(await screen.findByRole('listbox')).getAllByRole('option');
    expect(
      options.every(
        (option) =>
          option.textContent === 'Deleted' ||
          option.getAttribute('aria-disabled') === 'true' ||
          option.hasAttribute('data-disabled') ||
          option.hasAttribute('disabled'),
      ),
    ).toBe(true);
  });

  it('displays server description as read-only', async () => {
    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Gives your AI agent your story map.')).toBeInTheDocument();
    });

    expect(
      document.querySelector('[data-component-id="mlflow.mcp_registry.detail.version.edit_description"]'),
    ).not.toBeInTheDocument();
  });

  describe('server display name editing', () => {
    it('opens edit display name modal from overflow menu', async () => {
      server.use(getMockedUpdateMCPServerResponse());
      renderPage();
      await waitFor(() => {
        expect(screen.getAllByText('Mainline').length).toBeGreaterThanOrEqual(1);
      });

      await userEvent.click(screen.getByRole('button', { name: 'More actions' }));
      const menuItems = await screen.findAllByRole('menuitem');
      const editItem = menuItems.find((item) => item.textContent === 'Edit');
      expect(editItem).toBeDefined();
      await userEvent.click(editItem!);
      await waitFor(() => {
        expect(screen.getByText('Edit server details')).toBeInTheDocument();
      });
    });
  });

  describe('server tags', () => {
    it('shows "Add tags" button when server has no tags', async () => {
      server.use(getMockedSetMCPServerTagResponse(), getMockedDeleteMCPServerTagResponse());
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
      });

      expect(screen.getByText('Add tags')).toBeInTheDocument();
    });

    it('shows tags when server has tags', async () => {
      const taggedServer = createMockMCPServer({
        name: 'dev.mainline/mcp',
        display_name: 'Mainline',
        description: 'A test server',
        tags: { env: 'production', team: 'platform' },
      });
      server.use(
        getMockedGetMCPServerResponse(taggedServer),
        getMockedSetMCPServerTagResponse(),
        getMockedDeleteMCPServerTagResponse(),
      );
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('env')).toBeInTheDocument();
        expect(screen.getByText('team')).toBeInTheDocument();
      });
    });
  });

  describe('permission gating via allowed_actions', () => {
    const setupWithPermissions = (allowed_actions?: MCPServerAction[]) => {
      const permServer = createMockMCPServer({
        name: 'dev.mainline/mcp',
        display_name: 'Mainline',
        description: 'A test server',
        allowed_actions,
      });
      server.use(getMockedGetMCPServerResponse(permServer), getMockedCurrentUserResponse({ isAdmin: false }));
    };

    it('hides all action buttons for READ-only user', async () => {
      setupWithPermissions([]);
      renderPage();
      await waitFor(() => {
        expect(screen.getAllByText('Mainline').length).toBeGreaterThanOrEqual(1);
      });
      expect(screen.queryByText('Create new version')).not.toBeInTheDocument();
      expect(screen.queryByText('Edit')).not.toBeInTheDocument();
      expect(screen.queryByText('Delete version')).not.toBeInTheDocument();
      expect(screen.queryByLabelText('More actions')).not.toBeInTheDocument();
    });

    it('shows edit buttons for EDIT user', async () => {
      setupWithPermissions([MCPServerAction.USE, MCPServerAction.UPDATE]);
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('Create new version')).toBeInTheDocument();
      });
      expect(screen.getByLabelText('Edit version status')).toBeInTheDocument();
      expect(screen.getByLabelText('More actions')).toBeInTheDocument();
      expect(screen.queryByText('Delete version')).not.toBeInTheDocument();
    });

    it('shows all buttons for MANAGE user', async () => {
      setupWithPermissions([
        MCPServerAction.USE,
        MCPServerAction.UPDATE,
        MCPServerAction.DELETE,
        MCPServerAction.MANAGE,
      ]);
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('Create new version')).toBeInTheDocument();
      });
      expect(screen.getByLabelText('Edit version status')).toBeInTheDocument();
      expect(screen.getByText('Delete version')).toBeInTheDocument();
      expect(screen.getByLabelText('More actions')).toBeInTheDocument();
    });

    it('shows all buttons when allowed_actions is undefined (no auth)', async () => {
      setupWithPermissions(undefined);
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('Create new version')).toBeInTheDocument();
      });
      expect(screen.getByLabelText('Edit version status')).toBeInTheDocument();
      expect(screen.getByText('Delete version')).toBeInTheDocument();
    });

    it('shows Unavailable tag when auth is available and server has no endpoints', async () => {
      setupWithPermissions([]);
      renderPage();
      await waitFor(() => {
        expect(screen.getByText('Unavailable')).toBeInTheDocument();
      });
    });
  });

  it('shows a deprecated-only server as deprecated, since it still resolves', async () => {
    server.use(
      getMockedGetMCPServerResponse(
        createMockMCPServer({
          name: 'dev.mainline/mcp',
          display_name: 'Mainline',
          status: MCPStatus.DEPRECATED,
          latest_version: '1',
        }),
      ),
    );
    renderPage();

    expect(await screen.findByText('Deprecated')).toBeInTheDocument();
    expect(screen.queryByText('Unavailable')).not.toBeInTheDocument();
  });

  it('switches to compare view when Compare button is clicked', async () => {
    const version2 = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '2',
      status: MCPStatus.DRAFT,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '2.0.0',
        title: 'Mainline v2',
        description: 'Updated version.',
      },
    });
    server.use(getMockedSearchMCPServerVersionsResponse([mockVersion, version2]));

    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await userEvent.click(screen.getByText('Compare'));
    await waitFor(() => {
      expect(screen.getByText(/Comparing version/)).toBeInTheDocument();
    });
  });

  it('offers a Traces mode next to Preview and Compare, starting in Preview', async () => {
    renderPage();
    expect(await screen.findByText('Viewing version 1')).toBeInTheDocument();

    expect(screen.getByRole('radio', { name: 'Preview' })).toBeChecked();
    expect(screen.getByRole('radio', { name: 'Traces' })).toBeEnabled();
    expect(screen.getByRole('radio', { name: 'Traces' })).not.toBeChecked();
    expect(queryTracesView()).not.toBeInTheDocument();
    expect(traceSearchCount).toBe(0);
  });

  it('offers Traces mode for a server without versions, showing every trace linked to it', async () => {
    server.use(getMockedSearchMCPServerVersionsResponse([]));
    renderPage();

    await waitFor(() => {
      expect(screen.getAllByText('Mainline').length).toBeGreaterThanOrEqual(1);
    });
    await userEvent.click(screen.getByRole('radio', { name: 'Traces' }));

    expect(await findTracesView()).toBeInTheDocument();
    await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp'");
    expect(screen.getByRole('button', { name: 'All traces' })).toHaveAttribute('aria-pressed', 'true');
  });

  describe('Traces mode', () => {
    const version2 = createMockMCPServerVersion({
      name: 'dev.mainline/mcp',
      version: '2',
      status: MCPStatus.DRAFT,
      server_json: {
        name: 'dev.mainline/mcp',
        version: '2.0.0',
        title: 'Mainline v2',
        description: 'Updated version.',
      },
    });
    const version3 = createMockMCPServerVersion({ name: 'dev.mainline/mcp', version: '3', status: MCPStatus.DRAFT });

    const allTraces = () => screen.getByRole('button', { name: 'All traces' });
    const versionCheckbox = (version: string) => screen.getByRole('checkbox', { name: `Select version ${version}` });

    const openTraces = async (initialEntries?: string[]) => {
      server.use(getMockedSearchMCPServerVersionsResponse([version3, version2, mockVersion]));
      renderPage(initialEntries);
      expect(await screen.findByText(/Viewing version/)).toBeInTheDocument();
      await userEvent.click(screen.getByRole('radio', { name: 'Traces' }));
      expect(await findTracesView()).toBeInTheDocument();
      expect(screen.queryByText(/Viewing version/)).not.toBeInTheDocument();
    };

    it('turns All traces off when a version is unticked, keeping the other versions ticked', async () => {
      await openTraces();
      expect(allTraces()).toHaveAttribute('aria-pressed', 'true');
      ['1', '2', '3'].forEach((version) => expect(versionCheckbox(version)).toBeChecked());
      expect(screen.getAllByRole('row', { selected: true })).toHaveLength(3);
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp'");

      await userEvent.click(versionCheckbox('2'));

      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version IN ('3', '1')");
      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');
      expect(versionCheckbox('1')).toBeChecked();
      expect(versionCheckbox('2')).not.toBeChecked();
      expect(versionCheckbox('3')).toBeChecked();
      expect(screen.getAllByRole('row', { selected: true })).toHaveLength(2);

      // Ticking every version again is not the same as All traces, which also shows traces without a version.
      await userEvent.click(versionCheckbox('2'));
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version IN ('3', '2', '1')");
      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');

      await userEvent.click(allTraces());
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp'");
      expect(allTraces()).toHaveAttribute('aria-pressed', 'true');
      ['1', '2', '3'].forEach((version) => expect(versionCheckbox(version)).toBeChecked());
    });

    it('shows no traces while no version is ticked, keeping the search box and the filters', async () => {
      await openTraces();
      // Typing key by key re-renders the whole table per key, so set the query in one change.
      fireEvent.change(searchBox(), { target: { value: "state = 'ERROR'" } });
      // rc-select reads the legacy keyCode for Enter.
      fireEvent.keyDown(searchBox(), { key: 'Enter', code: 'Enter', keyCode: 13, which: 13 });
      expect(await screen.findByRole('button', { name: "Edit filter state = 'ERROR'" })).toBeInTheDocument();
      expect(
        await screen.findByText((text) =>
          text.startsWith("mcp_server = 'dev.mainline/mcp' AND attributes.timestamp_ms"),
        ),
      ).toHaveTextContent("AND attributes.status = 'ERROR'");
      const searchesBefore = traceSearchCount;

      await userEvent.click(allTraces());
      expect(await screen.findByText('No version selected')).toBeInTheDocument();
      expect(screen.getByText('Select one or more versions, or All traces, to view traces.')).toBeInTheDocument();
      expect(queryTracesView()).toBeInTheDocument();
      expect(screen.queryByText((text) => text.startsWith('mcp_server ='))).not.toBeInTheDocument();
      expect(traceSearchCount).toBe(searchesBefore);
      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');
      ['1', '2', '3'].forEach((version) => expect(versionCheckbox(version)).not.toBeChecked());

      await userEvent.click(versionCheckbox('2'));

      expect(
        await screen.findByText((text) =>
          text.startsWith("mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '2' AND attributes.timestamp_ms"),
        ),
      ).toHaveTextContent("AND attributes.status = 'ERROR'");
      expect(screen.getByRole('button', { name: "Edit filter state = 'ERROR'" })).toBeInTheDocument();
      expect(screen.queryByText('No version selected')).not.toBeInTheDocument();
    });

    it('offers a retry instead of searching, keeping the URL versions, when the versions fail to load', async () => {
      server.use(getMockedSearchMCPServerVersionsErrorResponse(500, 'Versions are unavailable'));
      renderPage(['/mcp-registry/dev.mainline%2Fmcp?view=traces&mcpVersion=1']);

      expect(await screen.findByText("Couldn't load the versions")).toBeInTheDocument();
      // Once in the alert that replaces the version list, once in the traces pane.
      expect(screen.getAllByText('Versions are unavailable')).toHaveLength(2);
      expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
      expect(queryTracesView()).not.toBeInTheDocument();
      expect(traceSearchFilters).toEqual([]);
      expect(urlParams().getAll('mcpVersion')).toEqual(['1']);
    });

    it('searches the URL versions once a retry loads the versions', async () => {
      server.use(getMockedSearchMCPServerVersionsErrorResponse(500, 'Versions are unavailable'));
      renderPage(['/mcp-registry/dev.mainline%2Fmcp?view=traces&mcpVersion=2']);
      expect(await screen.findByText("Couldn't load the versions")).toBeInTheDocument();

      server.use(getMockedSearchMCPServerVersionsResponse([version3, version2, mockVersion]));
      await userEvent.click(screen.getByRole('button', { name: 'Retry' }));

      expect(await findTracesView()).toBeInTheDocument();
      const versionFilter = "mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '2'";
      await expectTracesFilteredBy(versionFilter);
      expect(versionCheckbox('1')).not.toBeChecked();
      expect(versionCheckbox('2')).toBeChecked();
      expect(versionCheckbox('3')).not.toBeChecked();
      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');
      expect(traceSearchCount).toBe(1);
      expect(traceSearchFilters.filter((filter) => !filter.startsWith(versionFilter))).toEqual([]);
      expect(screen.queryByText('Versions are unavailable')).not.toBeInTheDocument();
      expect(urlParams().getAll('mcpVersion')).toEqual(['2']);
    });

    it('shows every trace when the versions fail to load while All traces is on', async () => {
      server.use(getMockedSearchMCPServerVersionsErrorResponse(500, 'Versions are unavailable'));
      renderPage(['/mcp-registry/dev.mainline%2Fmcp?view=traces']);

      expect(await findTracesView()).toBeInTheDocument();
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp'");
      expect(traceSearchFilters.filter((filter) => filter.includes('mcp_server.version'))).toEqual([]);
      expect(screen.getByText('Versions are unavailable')).toBeInTheDocument();
      expect(screen.queryByText("Couldn't load the versions")).not.toBeInTheDocument();
      expect(urlParams().has('mcpVersion')).toBe(false);
    });

    it('shows the checkboxes only in Traces mode and keeps the ticks while the mode changes', async () => {
      await openTraces();
      await userEvent.click(allTraces());
      await userEvent.click(versionCheckbox('1'));
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '1'");

      await userEvent.click(screen.getByRole('radio', { name: 'Compare' }));
      expect(await screen.findByText(/Comparing version/)).toBeInTheDocument();
      expect(screen.queryAllByRole('checkbox')).toHaveLength(0);

      await userEvent.click(screen.getByRole('radio', { name: 'Preview' }));
      expect(await screen.findByText(/Viewing version/)).toBeInTheDocument();
      expect(screen.queryAllByRole('checkbox')).toHaveLength(0);
      expect(screen.getByRole('row', { selected: true })).toBeInTheDocument();

      await userEvent.click(screen.getByRole('radio', { name: 'Traces' }));
      expect(await findTracesView()).toBeInTheDocument();
      expect(versionCheckbox('1')).toBeChecked();
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '1'");
    });

    it('keeps the mode and the ticks in the URL, so Back brings them back after leaving the page', async () => {
      await openTraces();
      await userEvent.click(versionCheckbox('2'));
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version IN ('3', '1')");
      expect(urlParams().get('view')).toBe('traces');
      expect(urlParams().getAll('mcpVersion')).toEqual(['3', '1']);

      await userEvent.click(screen.getByRole('button', { name: 'Leave the page' }));
      expect(await screen.findByTestId('other-page')).toBeInTheDocument();
      await userEvent.click(screen.getByRole('button', { name: 'Back' }));

      expect(await findTracesView()).toBeInTheDocument();
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version IN ('3', '1')");
      expect(versionCheckbox('1')).toBeChecked();
      expect(versionCheckbox('2')).not.toBeChecked();
      expect(versionCheckbox('3')).toBeChecked();
    });

    it('adds a history entry when the mode changes, but not when a version is ticked', async () => {
      await openTraces();
      await userEvent.click(versionCheckbox('2'));
      await userEvent.click(versionCheckbox('1'));
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '3'");

      await userEvent.click(screen.getByRole('button', { name: 'Back' }));

      expect(await screen.findByText(/Viewing version/)).toBeInTheDocument();
      expect(urlParams().has('view')).toBe(false);
      expect(urlParams().has('mcpVersion')).toBe(false);

      await userEvent.click(screen.getByRole('button', { name: 'Forward' }));

      expect(await findTracesView()).toBeInTheDocument();
      await expectTracesFilteredBy("mcp_server = 'dev.mainline/mcp' AND mcp_server.version = '3'");
    });

    it('opens Traces with nothing ticked when no version in the URL is listed', async () => {
      server.use(getMockedSearchMCPServerVersionsResponse([version3, version2, mockVersion]));
      renderPage(['/mcp-registry/dev.mainline%2Fmcp?view=traces&mcpVersion=9']);

      expect(await screen.findByText('No version selected')).toBeInTheDocument();
      expect(allTraces()).toHaveAttribute('aria-pressed', 'false');
      expect(traceSearchCount).toBe(0);
    });
  });

  it('renders AccessEndpointsSubsection when endpoints data is present', async () => {
    const endpoint = createMockAccessEndpoint({
      server_name: 'dev.mainline/mcp',
      url: 'https://api.mainline.dev/mcp',
      transport_type: TransportType.STREAMABLE_HTTP,
    });
    server.use(getMockedSearchAccessEndpointsResponse([endpoint]));

    renderPage();
    await waitFor(() => {
      expect(screen.getByText('Viewing version 1')).toBeInTheDocument();
    });

    await waitFor(() => {
      expect(screen.getByText('Access endpoints')).toBeInTheDocument();
    });
    expect(screen.getByText('https://api.mainline.dev/mcp')).toBeInTheDocument();
  });
});
