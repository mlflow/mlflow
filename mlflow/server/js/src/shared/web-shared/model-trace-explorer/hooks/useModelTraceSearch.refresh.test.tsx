import { expect, jest, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';

import { ModelSpanType, type ModelTraceSpanNode } from '../ModelTrace.types';
import { useModelTraceSearch } from './useModelTraceSearch';

const root: ModelTraceSpanNode = {
  key: 'root',
  traceId: 'tr-search',
  title: 'search example',
  attributes: { answer: 'needle needle' },
  start: 0,
  end: 1,
  type: ModelSpanType.CHAIN,
  assessments: [],
};

const renderSearch = () => {
  const setSelectedNode = jest.fn();
  const setSelectedNodeAndTab = jest.fn();
  return renderHook(
    ({ treeNodes }: { treeNodes: ModelTraceSpanNode[] }) =>
      useModelTraceSearch({
        treeNodes,
        selectedNode: root,
        setSelectedNode,
        setSelectedNodeAndTab,
        setExpandedKeys: jest.fn(),
        modelTraceInfo: null,
      }),
    { initialProps: { treeNodes: [root] } },
  );
};

test('retains the active occurrence when refreshed content adds an earlier match', () => {
  const { result, rerender } = renderSearch();
  act(() => result.current.setSearchFilter('needle'));
  act(() => result.current.handleNextSearchMatch());
  expect(result.current.matchData.currentMatchIndex).toBe(1);

  rerender({ treeNodes: [{ ...root, attributes: { note: 'needle', ...root.attributes } }] });
  expect(result.current.matchData).toMatchObject({
    totalMatches: 3,
    currentMatchIndex: 2,
    match: { key: 'answer', matchIndex: 1 },
  });

  rerender({ treeNodes: [{ ...root, attributes: { answer: 'needle' } }] });
  expect(result.current.matchData).toMatchObject({
    totalMatches: 1,
    currentMatchIndex: 0,
    match: { key: 'answer', matchIndex: 0 },
  });
});

test('starts at the first occurrence when a different trace reuses the same span key', () => {
  const { result, rerender } = renderSearch();
  act(() => result.current.setSearchFilter('needle'));
  act(() => result.current.handleNextSearchMatch());

  rerender({ treeNodes: [{ ...root, traceId: 'tr-other' }] });
  expect(result.current.matchData).toMatchObject({
    totalMatches: 2,
    currentMatchIndex: 0,
    match: { span: { traceId: 'tr-other' }, matchIndex: 0 },
  });
});
