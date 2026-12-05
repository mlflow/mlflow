import { describe, expect, it } from '@jest/globals';
import { fireEvent, render, screen } from '@testing-library/react';

import type { ModelTrace, ModelTraceComparisonRole, ModelTraceSpanV2 } from './ModelTrace.types';
import {
  ModelTraceExplorerViewStateProvider,
  useModelTraceExplorerViewState,
} from './ModelTraceExplorerViewStateContext';
import { MOCK_TRACE } from '../ModelTraceExplorer.test-utils';

const span = (id: string, parent: string | null = null): ModelTraceSpanV2 => ({
  context: { span_id: id, trace_id: 'selection-trace' },
  name: id,
  parent_id: parent,
  start_time: 1000000,
  end_time: 2000000,
  attributes: { 'mlflow.spanInputs': JSON.stringify({ value: id }) },
});
const root = span('root');
const parent = span('parent', 'root');
const leaf = span('leaf', 'parent');
const trace = (spans: ModelTraceSpanV2[]): ModelTrace => ({ ...MOCK_TRACE, data: { spans } });

function Selection() {
  const { selectedNode, setSelectedNode, nodeMap, activeTab, setActiveTab } = useModelTraceExplorerViewState();
  return (
    <>
      <output aria-label="selected span">{selectedNode?.key ?? 'none'}</output>
      <output aria-label="selected title">{selectedNode?.title}</output>
      <output aria-label="active tab">{activeTab}</output>
      {(['attributes', 'events', 'links'] as const).map((tab) => (
        <button key={tab} onClick={() => setActiveTab(tab)}>
          show {tab}
        </button>
      ))}
      {Object.entries(nodeMap).map(([id, node]) => (
        <button key={id} onClick={() => setSelectedNode(node)}>
          select {id}
        </button>
      ))}
    </>
  );
}

const explorer = (spans: ModelTraceSpanV2[], linkedSpan = 'leaf', comparisonSpans?: ModelTraceSpanV2[]) => (
  <ModelTraceExplorerViewStateProvider
    modelTrace={trace(spans)}
    comparisonModelTrace={comparisonSpans ? trace(comparisonSpans) : undefined}
    comparisonRole={comparisonSpans ? 'baseline' : undefined}
    selectedSpanIdOnRender={linkedSpan}
    assessmentsPaneEnabled={false}
  >
    <Selection />
  </ModelTraceExplorerViewStateProvider>
);

describe('trace span selection across content updates', () => {
  it('opens an available deep-linked span', () => {
    render(explorer([root, parent, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
  });

  it.each(['toString', 'constructor', '__proto__'])('ignores a missing inherited key: %s', (id) => {
    render(explorer([root, parent], id));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('root');
  });

  it('adopts a deep-linked span when it arrives in a later trace update', () => {
    const { rerender } = render(explorer([root, parent]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('root');
    rerender(explorer([root, parent, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
  });

  it('preserves the selected span and tab on refresh after the deep link has been adopted', () => {
    const { rerender } = render(explorer([root, parent]));
    rerender(explorer([root, parent, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
    fireEvent.click(screen.getByRole('button', { name: 'select parent' }));
    fireEvent.click(screen.getByRole('button', { name: 'show attributes' }));
    rerender(explorer([root, { ...parent, name: 'updated parent' }, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('parent');
    expect(screen.getByLabelText('selected title')).toHaveTextContent('updated parent');
    expect(screen.getByLabelText('active tab')).toHaveTextContent('attributes');
    fireEvent.click(screen.getByRole('button', { name: 'select leaf' }));
    expect(screen.getByLabelText('active tab')).toHaveTextContent('content');
  });

  it.each([
    { tab: 'events', comparison: false },
    { tab: 'links', comparison: false },
    { tab: 'events', comparison: true },
    { tab: 'links', comparison: true },
  ] as const)('keeps $tab only while available on refresh (comparison: $comparison)', ({ tab, comparison }) => {
    const populated = {
      ...root,
      events: [{ name: 'event' }],
      links: [{ trace_id: 'other-trace', span_id: 'linked-span' }],
    };
    const comparisonSpans = comparison ? [populated] : undefined;
    const { rerender } = render(explorer([populated], 'root', comparisonSpans));
    fireEvent.click(screen.getByRole('button', { name: `show ${tab}` }));
    rerender(explorer([{ ...populated }], 'root', comparisonSpans));
    expect(screen.getByLabelText('active tab')).toHaveTextContent(tab);

    rerender(explorer([root], 'root', comparisonSpans));
    expect(screen.getByLabelText('active tab')).toHaveTextContent(
      comparison && tab === 'events' ? 'events' : 'content',
    );
    rerender(explorer([root], 'root', comparison ? [root] : undefined));
    expect(screen.getByLabelText('active tab')).toHaveTextContent('content');
  });

  it('does not re-adopt a linked span after it disappears and returns', () => {
    const { rerender } = render(explorer([root, parent, leaf]));
    rerender(explorer([root, parent]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('root');
    rerender(explorer([root, parent, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('root');
  });

  it('resolves a deep link among multiple top-level spans', () => {
    render(explorer([root, parent, leaf, span('second-root')]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
  });

  it('adopts a new deep link once without overriding subsequent user selection', () => {
    const { rerender } = render(explorer([root, parent, leaf], 'parent'));
    rerender(explorer([root, parent, leaf], 'leaf'));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
    fireEvent.click(screen.getByRole('button', { name: 'select root' }));
    rerender(explorer([root, parent, { ...leaf, name: 'updated leaf' }], 'leaf'));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('root');
  });

  it('retains a manual selection while the requested span remains absent', () => {
    const { rerender } = render(explorer([root, parent]));
    fireEvent.click(screen.getByRole('button', { name: 'select parent' }));
    rerender(explorer([root, { ...parent, name: 'updated parent' }]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('parent');
    expect(screen.getByLabelText('selected title')).toHaveTextContent('updated parent');
  });

  it('adopts a pending link once even after an interim manual selection', () => {
    const { rerender } = render(explorer([root, parent]));
    fireEvent.click(screen.getByRole('button', { name: 'select parent' }));
    rerender(explorer([root, parent, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('leaf');
    fireEvent.click(screen.getByRole('button', { name: 'select parent' }));
    rerender(explorer([root, { ...parent, name: 'updated parent' }, leaf]));
    expect(screen.getByLabelText('selected span')).toHaveTextContent('parent');
    expect(screen.getByLabelText('selected title')).toHaveTextContent('updated parent');
  });

  it.each<ModelTraceComparisonRole>(['baseline', 'candidate'])(
    'adopts a late comparison source link as its display node (primary: %s)',
    (comparisonRole) => {
      const comparison = (spans: ModelTraceSpanV2[]) => {
        const baseline = trace(spans);
        const candidate = trace(
          spans.map((node) => ({
            ...node,
            context: { ...node.context, span_id: `candidate-${node.context.span_id}` },
            parent_id: node.parent_id ? `candidate-${node.parent_id}` : null,
          })),
        );
        return (
          <ModelTraceExplorerViewStateProvider
            modelTrace={comparisonRole === 'baseline' ? baseline : candidate}
            comparisonModelTrace={comparisonRole === 'baseline' ? candidate : baseline}
            comparisonRole={comparisonRole}
            selectedSpanIdOnRender="candidate-leaf"
            assessmentsPaneEnabled={false}
          >
            <Selection />
          </ModelTraceExplorerViewStateProvider>
        );
      };
      const { rerender } = render(comparison([root, parent]));
      expect(screen.getByLabelText('selected span')).toHaveTextContent(/^root$/);
      rerender(comparison([root, parent, leaf]));
      expect(screen.getByLabelText('selected span')).toHaveTextContent(/^leaf$/);
      fireEvent.click(screen.getByRole('button', { name: 'select parent' }));
      rerender(comparison([root, parent, leaf]));
      expect(screen.getByLabelText('selected span')).toHaveTextContent(/^parent$/);
    },
  );
});
