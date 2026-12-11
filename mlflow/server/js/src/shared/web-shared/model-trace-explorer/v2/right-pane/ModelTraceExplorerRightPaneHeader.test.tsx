import { describe, expect, it } from '@jest/globals';
import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { BrowserRouter } from '../../RoutingUtils';
import { MOCK_TRACE, MOCK_TRACE_INFO_V3 } from '../../ModelTraceExplorer.test-utils';
import { SESSION_ID_METADATA_KEY } from '../../constants';
import type { ModelTrace, ModelTraceComparisonRole, ModelTraceSpanV2 } from '../ModelTrace.types';
import { ModelTraceExplorerRightPaneHeaderActionsProvider } from '../ModelTraceExplorerContext';
import {
  ModelTraceExplorerViewStateProvider,
  useModelTraceExplorerViewState,
} from '../ModelTraceExplorerViewStateContext';
import { ModelTraceExplorerRightPaneHeader } from './ModelTraceExplorerRightPaneHeader';

const mcpAttributes = (name: string, version?: string, tool?: string): Record<string, string> => ({
  'mlflow.mcp.server.name': JSON.stringify(name),
  ...(version ? { 'mlflow.mcp.server.version': JSON.stringify(version) } : {}),
  ...(tool ? { 'mlflow.mcp.tool.name': JSON.stringify(tool) } : {}),
});

const span = (id: string, parent: string | null, attributes: Record<string, string> = {}): ModelTraceSpanV2 => ({
  context: { span_id: id, trace_id: 'mcp-trace' },
  name: id,
  parent_id: parent,
  start_time: 1000000,
  end_time: 2000000,
  attributes: { 'mlflow.spanType': JSON.stringify('TOOL'), ...attributes },
});

const MCP_SPANS = [
  span('root', null),
  span('list_tools', 'root', mcpAttributes('com.example/weather', '1.0.0')),
  span('agent', 'root'),
  span('forecast', 'agent', mcpAttributes('com.example/weather', '2.0.0', 'forecast')),
  span('create_event', 'agent', mcpAttributes('com.example/calendar', '1.1.0', 'create_event')),
  span('fetch_parks', 'agent', mcpAttributes('com.example/weather', '2.0.0', 'read_resource')),
  span('resources', 'root', mcpAttributes('com.example/weather')),
  span('lookup', 'root', mcpAttributes('com.example/weather', undefined, 'read_resource')),
  span('search', 'root', mcpAttributes('com.example/maps', undefined, 'search')),
];

const trace = (spans: ModelTraceSpanV2[]): ModelTrace => ({ ...MOCK_TRACE, data: { spans } });

const SelectedSpanHeader = ({ modelTraceInfo }: { modelTraceInfo?: ModelTrace['info'] }) => {
  const { selectedNode } = useModelTraceExplorerViewState();
  return selectedNode ? (
    <ModelTraceExplorerRightPaneHeader
      activeSpan={selectedNode}
      modelTraceInfo={modelTraceInfo}
      showAssessmentsToggle={false}
    />
  ) : null;
};

const renderHeader = ({
  spans = MCP_SPANS,
  selectedSpanId,
  comparisonRole,
}: {
  spans?: ModelTraceSpanV2[];
  selectedSpanId?: string;
  comparisonRole?: ModelTraceComparisonRole;
} = {}) =>
  render(
    <BrowserRouter>
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <ModelTraceExplorerViewStateProvider
            modelTrace={trace(spans)}
            selectedSpanIdOnRender={selectedSpanId}
            assessmentsPaneEnabled={false}
            comparisonModelTrace={comparisonRole ? trace(spans) : undefined}
            comparisonRole={comparisonRole}
          >
            <SelectedSpanHeader />
          </ModelTraceExplorerViewStateProvider>
        </DesignSystemProvider>
      </IntlProvider>
    </BrowserRouter>,
  );

describe('ModelTraceExplorerRightPaneHeader MCP servers', () => {
  describe('trace-level MCP servers button', () => {
    it('lists the names of every MCP server linked by the trace on the top span', async () => {
      renderHeader();

      await userEvent.click(screen.getByRole('button', { name: '3 linked MCP servers in trace metadata' }));

      expect(screen.getByText('Linked MCP servers')).toBeInTheDocument();
      const rows = screen.getAllByRole('listitem');
      expect(rows.map((row) => row.textContent)).toEqual([
        'com.example/calendar',
        'com.example/maps',
        'com.example/weather',
      ]);
      expect(rows.map((row) => within(row).getByRole('link').getAttribute('href'))).toEqual([
        '/mcp-registry/com.example%2Fcalendar',
        '/mcp-registry/com.example%2Fmaps',
        '/mcp-registry/com.example%2Fweather',
      ]);
    });

    it('is hidden when no span has an MCP server', () => {
      renderHeader({ spans: [span('root', null), span('child', 'root')] });

      expect(screen.queryByRole('button', { name: /MCP server/ })).not.toBeInTheDocument();
    });

    it('is hidden on spans other than the top span, which show no server item without an MCP server', () => {
      renderHeader({ selectedSpanId: 'agent' });

      expect(screen.queryByRole('button', { name: /MCP server/ })).not.toBeInTheDocument();
      expect(screen.queryByRole('link')).not.toBeInTheDocument();
    });

    it.each([
      { name: 'the top span', selectedSpanId: undefined },
      { name: 'a span with an MCP server', selectedSpanId: 'forecast' },
    ])('is hidden in comparison mode, as is the server item, on $name', ({ selectedSpanId }) => {
      renderHeader({ selectedSpanId, comparisonRole: 'baseline' });

      expect(screen.queryByRole('button', { name: /MCP server/ })).not.toBeInTheDocument();
      expect(screen.queryByRole('link')).not.toBeInTheDocument();
    });
  });

  describe('span MCP server item', () => {
    it.each([
      {
        name: 'leaves out a tool named like the span, linking to the version page',
        spanId: 'forecast',
        linkName: 'com.example/weather · 2.0.0',
        href: '/mcp-registry/com.example%2Fweather?version=2.0.0',
        text: /^com\.example\/weather · 2\.0\.0$/,
        tooltip: 'MCP server: com.example/weather, version 2.0.0, tool forecast',
      },
      {
        name: 'shows a tool named differently from the span',
        spanId: 'fetch_parks',
        linkName: 'com.example/weather · 2.0.0',
        href: '/mcp-registry/com.example%2Fweather?version=2.0.0',
        text: /^com\.example\/weather · 2\.0\.0 · read_resource$/,
        tooltip: 'MCP server: com.example/weather, version 2.0.0, tool read_resource',
      },
      {
        name: 'leaves out the tool when the span has none',
        spanId: 'list_tools',
        linkName: 'com.example/weather · 1.0.0',
        href: '/mcp-registry/com.example%2Fweather?version=1.0.0',
        text: /^com\.example\/weather · 1\.0\.0$/,
        tooltip: 'MCP server: com.example/weather, version 1.0.0',
      },
      {
        name: 'leaves out an unknown version, linking to the server page',
        spanId: 'resources',
        linkName: 'com.example/weather',
        href: '/mcp-registry/com.example%2Fweather',
        text: /^com\.example\/weather$/,
        tooltip: 'MCP server: com.example/weather, version unknown',
      },
      {
        name: 'shows a tool named differently from the span when the version is unknown',
        spanId: 'lookup',
        linkName: 'com.example/weather',
        href: '/mcp-registry/com.example%2Fweather',
        text: /^com\.example\/weather · read_resource$/,
        tooltip: 'MCP server: com.example/weather, version unknown, tool read_resource',
      },
    ])('$name', async ({ spanId, linkName, href, text, tooltip }) => {
      renderHeader({ selectedSpanId: spanId });

      const link = screen.getByRole('link', { name: linkName });
      expect(link).toHaveAttribute('href', href);
      expect(link.parentElement).toHaveTextContent(text);

      await userEvent.hover(link);
      expect((await screen.findByRole('tooltip')).textContent).toBe(tooltip);
    });
  });
});

describe('ModelTraceExplorerRightPaneHeader session link', () => {
  const sessionTraceInfo = {
    ...MOCK_TRACE_INFO_V3,
    trace_metadata: { ...MOCK_TRACE_INFO_V3.trace_metadata, [SESSION_ID_METADATA_KEY]: 'session-1' },
  };

  const renderSessionHeader = (experimentId?: string, modelTraceInfo: ModelTrace['info'] = sessionTraceInfo) =>
    render(
      <BrowserRouter>
        <IntlProvider locale="en">
          <DesignSystemProvider>
            <ModelTraceExplorerRightPaneHeaderActionsProvider experimentId={experimentId}>
              <ModelTraceExplorerViewStateProvider
                modelTrace={trace([span('root', null)])}
                assessmentsPaneEnabled={false}
              >
                <SelectedSpanHeader modelTraceInfo={modelTraceInfo} />
              </ModelTraceExplorerViewStateProvider>
            </ModelTraceExplorerRightPaneHeaderActionsProvider>
          </DesignSystemProvider>
        </IntlProvider>
      </BrowserRouter>,
    );

  it.each([
    {
      name: 'the trace was logged to, over the one the host supplies',
      modelTraceInfo: sessionTraceInfo,
      href: '/experiments/3363486573189371/chat-sessions/session-1?selectedTraceId=tr-test-v3',
    },
    {
      name: 'the host supplies, for a trace stored outside an experiment',
      modelTraceInfo: {
        ...sessionTraceInfo,
        trace_location: { type: 'UC_SCHEMA', uc_schema: { catalog_name: 'main', schema_name: 'traces' } },
      } as ModelTrace['info'],
      href: expect.stringMatching(/^\/experiments\/experiment-1\/chat-sessions\/session-1\?/),
    },
  ])('links to the session in the experiment $name', async ({ modelTraceInfo, href }) => {
    renderSessionHeader('experiment-1', modelTraceInfo);

    await userEvent.hover(screen.getByText('session-1'));

    expect(await screen.findByRole('link', { name: 'View session' })).toHaveAttribute('href', href);
  });
});
