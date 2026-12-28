import { afterEach, describe, expect, it, jest } from '@jest/globals';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';
import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';

import { computeWorkflowLayout } from '../graph-view/GraphView.workflow';
import { MOCK_TRACE, MOCK_TRACE_INFO_V3 } from '../ModelTraceExplorer.test-utils';
import { ModelTraceExplorer } from './ModelTraceExplorer';
import type { SelectedSpanRequest } from './ModelTraceExplorerViewStateContext';
import { ModelTraceExplorerPreferencesProvider } from './ModelTraceExplorerPreferencesContext';
import { ModelTraceExplorerContextProvider } from './ModelTraceExplorerContext';

jest.mock('../graph-view/GraphView.workflow', () => {
  const workflow = jest.requireActual<typeof import('../graph-view/GraphView.workflow')>(
    '../graph-view/GraphView.workflow',
  );
  return { ...workflow, computeWorkflowLayout: jest.fn(workflow.computeWorkflowLayout) };
});
jest.mock('../graph-view/GraphViewWorkflowCanvas', () => ({
  GraphViewWorkflowCanvas: ({ selectedNodeId }: { selectedNodeId: string | null }) => (
    <div data-testid="workflow-canvas" data-selected-node-id={selectedNodeId} />
  ),
}));

HTMLElement.prototype.scrollIntoView = jest.fn();

const renderExplorer = (
  enableGraphView = true,
  traceProps: Pick<
    React.ComponentProps<typeof ModelTraceExplorer>,
    'modelTrace' | 'collapseAssessmentPane' | 'isSpanContentLoading'
  > = { modelTrace: MOCK_TRACE },
) => {
  const client = new QueryClient();
  const explorer = (selectedSpanId?: string, selectedSpanRequest?: SelectedSpanRequest) => (
    <IntlProvider locale="en">
      <DesignSystemProvider>
        <QueryClientProvider client={client}>
          <ModelTraceExplorerPreferencesProvider initialRenderMode="default">
            <ModelTraceExplorerContextProvider>
              <ModelTraceExplorer
                {...traceProps}
                enableGraphView={enableGraphView}
                selectedSpanId={selectedSpanId}
                selectedSpanRequest={selectedSpanRequest}
              />
            </ModelTraceExplorerContextProvider>
          </ModelTraceExplorerPreferencesProvider>
        </QueryClientProvider>
      </DesignSystemProvider>
    </IntlProvider>
  );
  const { rerender } = render(explorer());
  return { openEvidence: (spanId: string) => rerender(explorer(spanId, {})) };
};

it('expands the ancestor and reveals an evidence span even when it has no matching excerpt', async () => {
  const scrolledRows = jest.fn();
  const originalScrollIntoView = HTMLElement.prototype.scrollIntoView;
  HTMLElement.prototype.scrollIntoView = function (this: HTMLElement) {
    scrolledRows(this);
  };
  try {
    const { openEvidence } = renderExplorer(false);
    const parentToggle = await screen.findByTestId('toggle-span-expanded-_generate_response');
    const evidenceRowId = 'timeline-tree-node-rephrase_chat_to_queue';
    await userEvent.click(parentToggle);
    expect(screen.queryByTestId(evidenceRowId)).not.toBeInTheDocument();

    openEvidence('rephrase_chat_to_queue');

    const evidenceRow = await screen.findByTestId(evidenceRowId);
    await waitFor(() => expect(scrolledRows).toHaveBeenCalledWith(evidenceRow));
  } finally {
    HTMLElement.prototype.scrollIntoView = originalScrollIntoView;
  }
});

it('keeps saved trace analysis visible after following a citation to a child span', async () => {
  const summary = 'A saved trace summary.';
  renderExplorer(false, {
    modelTrace: {
      ...MOCK_TRACE,
      info: {
        ...MOCK_TRACE_INFO_V3,
        assessments: [
          {
            assessment_id: 'a-trace-analysis',
            assessment_name: 'mlflow.trace_analysis',
            trace_id: MOCK_TRACE_INFO_V3.trace_id,
            source: { source_type: 'LLM_JUDGE', source_id: 'test-endpoint' },
            feedback: { value: summary },
            create_time: '2026-01-01T00:00:00Z',
            last_update_time: '2026-01-01T00:00:00Z',
            metadata: {
              'mlflow.trace_analysis.findings': JSON.stringify([
                { span_id: 'rephrase_chat_to_queue', description: 'Evidence from a child span.' },
              ]),
            },
          },
        ],
      },
    },
    collapseAssessmentPane: 'force-open',
    isSpanContentLoading: () => false,
  });

  const pane = await screen.findByTestId('assessments-pane');
  expect(within(pane).getByText(summary)).toBeVisible();
  await userEvent.click(within(pane).getByRole('button', { name: 'View span: rephrase_chat_to_queue' }));

  expect(await screen.findByText('rephrase_chat_to_queue-input')).toBeVisible();
  expect(within(screen.getByTestId('assessments-pane')).getByText(summary)).toBeVisible();
});

describe('workflow layout work', () => {
  afterEach(() => {
    jest.clearAllMocks();
  });

  it('does not lay out a disabled graph', async () => {
    renderExplorer(false);
    expect(await screen.findByText('Spans')).toBeInTheDocument();
    expect(computeWorkflowLayout).not.toHaveBeenCalled();
  });

  it('waits for the graph toggle before computing the real layout', async () => {
    renderExplorer();
    await userEvent.click(await screen.findByRole('button', { name: 'Trace display settings' }));
    expect(computeWorkflowLayout).not.toHaveBeenCalled();
    await userEvent.click(await screen.findByRole('menuitemcheckbox', { name: 'Show graph' }));
    expect(await screen.findByTestId('workflow-canvas')).toBeInTheDocument();
    expect(computeWorkflowLayout).toHaveBeenCalledTimes(1);
  });

  it('keeps a tree selection linked through showing, hiding and reopening the graph', async () => {
    renderExplorer();
    await userEvent.click(await screen.findByTestId('timeline-tree-node-_generate_response'));
    expect(screen.getByText('_generate_response-input')).toBeInTheDocument();
    expect(computeWorkflowLayout).not.toHaveBeenCalled();

    const toggleGraph = async () => {
      await userEvent.click(screen.getByRole('button', { name: 'Trace display settings' }));
      await userEvent.click(await screen.findByRole('menuitemcheckbox', { name: 'Show graph' }));
      await userEvent.keyboard('{Escape}');
    };
    await toggleGraph();
    const layout = jest.mocked(computeWorkflowLayout).mock.results[0].value as ReturnType<typeof computeWorkflowLayout>;
    const node = layout.nodes.find((workflowNode) =>
      workflowNode.spans.some((span) => span.key === '_generate_response'),
    );
    expect(node).toBeDefined();
    expect(await screen.findByTestId('workflow-canvas')).toHaveAttribute('data-selected-node-id', node?.id);

    await toggleGraph();
    expect(screen.queryByTestId('workflow-canvas')).not.toBeInTheDocument();
    expect(screen.getByText('_generate_response-input')).toBeInTheDocument();
    expect(computeWorkflowLayout).toHaveBeenCalledTimes(1);

    await toggleGraph();
    expect(await screen.findByTestId('workflow-canvas')).toHaveAttribute('data-selected-node-id', node?.id);
    expect(screen.getByText('_generate_response-input')).toBeInTheDocument();
  });
});
