import { afterEach, beforeEach, describe, expect, it, jest } from '@jest/globals';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { useState } from 'react';
import { escapeRegExp } from 'lodash';
import { useSearchParams } from '../../common/utils/RoutingUtils';
import { setupServer } from '../../common/utils/setup-msw';
import { useTracesV4SelectSpan } from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4SearchParams';
import { setActiveWorkspace } from '../../workspaces/utils/WorkspaceUtils';
import { MCPServerTracesView } from './MCPServerTracesView';
import {
  createWorkspaceTracesBackend,
  findTraceRow,
  getLastLocationSearch,
  queryTraceRow,
  renderWithTracesProviders,
  traceInExperiment,
} from './WorkspaceTracesView.test-utils';

const mockWorkspaceTracesViewRender = jest.fn();
// Renders the real view, counting its renders.
jest.mock('./WorkspaceTracesView', () => {
  const { createElement } = jest.requireActual<typeof import('react')>('react');
  const actual = jest.requireActual<typeof import('./WorkspaceTracesView')>('./WorkspaceTracesView');
  return {
    ...actual,
    WorkspaceTracesView: (props: Parameters<typeof actual.WorkspaceTracesView>[0]) => {
      mockWorkspaceTracesViewRender();
      return createElement(actual.WorkspaceTracesView, props);
    },
  };
});

const SERVER_NAME = 'com.example/weather';
const PATH = '/mcp-registry/:serverName';
const URL = '/mcp-registry/com.example%2Fweather';

const renderWithProviders = (element: React.ReactElement) =>
  renderWithTracesProviders(element, { path: PATH, initialUrl: URL });

const renderTracesView = ({ versions }: { versions?: string[] } = {}) =>
  renderWithProviders(<MCPServerTracesView serverName={SERVER_NAME} versions={versions} />);

describe('MCPServerTracesView', () => {
  const backend = createWorkspaceTracesBackend();
  setupServer(...backend.handlers);

  beforeEach(() => {
    backend.reset([traceInExperiment('tr-000', '4'), traceInExperiment('tr-001', '7')]);
  });

  afterEach(() => {
    act(() => setActiveWorkspace(null));
    window.localStorage.clear();
    jest.restoreAllMocks();
  });

  it('searches the whole workspace for the traces linked to the server and the given versions', async () => {
    renderTracesView({ versions: ['2.0.0', '1.0.0'] });

    await findTraceRow('tr-000');
    const [call] = backend.rowSearches();
    expect(call).not.toHaveProperty('locations');
    expect(call.filter).toMatch(
      new RegExp(
        `^${escapeRegExp("mcp_server = 'com.example/weather' AND mcp_server.version IN ('2.0.0', '1.0.0')")} AND attributes\\.timestamp_ms > \\d+`,
      ),
    );
  });

  it('asks for a version, searching nothing but keeping the toolbar, when given no version', async () => {
    renderTracesView({ versions: [] });

    expect(await screen.findByText('No version selected')).toBeInTheDocument();
    expect(screen.getByText('Select one or more versions, or All traces, to view traces.')).toBeInTheDocument();
    expect(screen.getByPlaceholderText('Add a filter')).toBeInTheDocument();
    expect(queryTraceRow('tr-000')).not.toBeInTheDocument();
    expect(backend.searchCalls).toHaveLength(0);
  });

  it('waits for the given versions to load before searching', async () => {
    // The list confirms only some of the versions ticked in the URL.
    const VersionsLoader = () => {
      const [isLoadingVersions, setIsLoadingVersions] = useState(true);
      return (
        <>
          <button onClick={() => setIsLoadingVersions(false)}>Load versions</button>
          <MCPServerTracesView
            serverName={SERVER_NAME}
            versions={isLoadingVersions ? ['1.0.0', '9.9.9'] : ['1.0.0']}
            isLoadingVersions={isLoadingVersions}
          />
        </>
      );
    };
    renderWithProviders(<VersionsLoader />);
    expect(screen.getByRole('status')).toHaveAttribute('aria-busy', 'true');
    expect(screen.queryByPlaceholderText('Add a filter')).not.toBeInTheDocument();

    await userEvent.click(screen.getByRole('button', { name: 'Load versions' }));

    await findTraceRow('tr-000');
    expect(backend.rowSearches()).toHaveLength(1);
    expect(backend.rowSearches()[0].filter).toMatch(
      new RegExp(`^${escapeRegExp("mcp_server = 'com.example/weather' AND mcp_server.version = '1.0.0'")} AND `),
    );
  });

  it.each([
    {
      versions: ['1.0.0'],
      message: 'No traces linked to the selected versions were found in the experiments you can access.',
      probeFilter: "mcp_server = 'com.example/weather' AND mcp_server.version = '1.0.0'",
    },
    {
      versions: undefined,
      message: 'No traces linked to this MCP server were found in the experiments you can access.',
      probeFilter: "mcp_server = 'com.example/weather'",
    },
  ])(
    'explains when no trace is linked to the server and versions $versions, without the experiment quickstart',
    async ({ versions, message, probeFilter }) => {
      backend.traces = [];
      renderTracesView({ versions });

      expect(await screen.findByText('No traces found')).toBeInTheDocument();
      expect(screen.getByText(message)).toBeInTheDocument();
      // The check for traces outside the time range keeps the server and version filters.
      expect(backend.searchCalls.find((call) => call.max_results === 1)?.filter).toBe(probeFilter);
    },
  );

  it('searches again when the active workspace changes, showing only that workspace traces', async () => {
    backend.tracesByWorkspace = {
      default: [traceInExperiment('tr-default', '4')],
      'team-b': [traceInExperiment('tr-team-b', '7')],
    };
    act(() => setActiveWorkspace('default'));
    renderTracesView();
    await findTraceRow('tr-default');

    act(() => setActiveWorkspace('team-b'));

    expect(await findTraceRow('tr-team-b')).toBeInTheDocument();
    expect(queryTraceRow('tr-default')).not.toBeInTheDocument();
    expect(backend.rowSearches()).toHaveLength(2);
    expect(backend.rowSearches()[1].filter).toBe(backend.rowSearches()[0].filter);

    act(() => setActiveWorkspace('default'));

    expect(await findTraceRow('tr-default')).toBeInTheDocument();
    expect(queryTraceRow('tr-team-b')).not.toBeInTheDocument();
  });

  it('keeps the table preferences of each server apart', async () => {
    const ServerSwitch = () => {
      const [serverName, setServerName] = useState(SERVER_NAME);
      return (
        <>
          <button onClick={() => setServerName('com.example/calendar')}>Switch server</button>
          <MCPServerTracesView serverName={serverName} />
        </>
      );
    };
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    renderWithProviders(<ServerSwitch />);
    await findTraceRow('tr-000');

    const experimentHeader = screen.getByRole('columnheader', { name: 'Experiment' });
    await user.click(within(experimentHeader).getByRole('button', { name: 'Column options for Experiment' }));
    await user.click(await screen.findByRole('menuitem', { name: 'Hide column' }));
    await waitFor(() => expect(screen.queryByRole('columnheader', { name: 'Experiment' })).not.toBeInTheDocument());

    await user.click(screen.getByRole('button', { name: 'Switch server' }));

    await waitFor(() => expect(backend.lastRowFilter()).toContain("mcp_server = 'com.example/calendar'"));
    await findTraceRow('tr-000');
    expect(screen.getByRole('columnheader', { name: 'Experiment' })).toBeInTheDocument();
  });

  it('does not render the traces again when its page re-renders on a span click in the drawer', async () => {
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    // Like the MCP server page, which re-renders on every change of the URL.
    const ServerPage = () => {
      useSearchParams();
      const selectSpan = useTracesV4SelectSpan();
      return (
        <>
          <button onClick={() => selectSpan('span-1')}>Select span</button>
          <MCPServerTracesView serverName={SERVER_NAME} />
        </>
      );
    };
    renderWithProviders(<ServerPage />);
    await findTraceRow('tr-000');
    const rendersBeforeSpanClick = mockWorkspaceTracesViewRender.mock.calls.length;

    await user.click(screen.getByRole('button', { name: 'Select span' }));

    await waitFor(() => expect(new URLSearchParams(getLastLocationSearch()).get('spanId')).toBe('span-1'));
    expect(mockWorkspaceTracesViewRender).toHaveBeenCalledTimes(rendersBeforeSpanClick);
  });

  it('keeps the table preferences of a server apart from those of its namesake in another workspace', async () => {
    backend.tracesByWorkspace = {
      'team-a': [traceInExperiment('tr-team-a', '4')],
      'team-b': [traceInExperiment('tr-team-b', '7')],
    };
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    act(() => setActiveWorkspace('team-a'));
    renderTracesView();
    await findTraceRow('tr-team-a');

    await user.click(screen.getByLabelText('Display', { selector: 'button' }));
    const menu = await screen.findByRole('menu', { name: 'Display' });
    await user.click(within(menu).getByRole('menuitem', { name: /Columns/ }));
    // Radix submenu items don't respond to userEvent's pointer sequence under jsdom.
    fireEvent.click(await screen.findByRole('menuitemcheckbox', { name: 'Trace ID' }));
    expect(await screen.findByRole('columnheader', { name: 'Trace ID' })).toBeInTheDocument();

    act(() => setActiveWorkspace('team-b'));

    await findTraceRow('tr-team-b');
    expect(screen.queryByRole('columnheader', { name: 'Trace ID' })).not.toBeInTheDocument();

    act(() => setActiveWorkspace('team-a'));

    await findTraceRow('tr-team-a');
    expect(screen.getByRole('columnheader', { name: 'Trace ID' })).toBeInTheDocument();
  });
});
