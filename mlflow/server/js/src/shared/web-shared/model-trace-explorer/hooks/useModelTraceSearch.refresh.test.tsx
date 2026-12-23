import { afterEach, expect, jest, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import { useState } from 'react';

import { ModelSpanType, type ModelTraceSpanNode } from '../ModelTrace.types';
import { collectModelTraceSearchMatches } from './collectModelTraceSearchMatches';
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

const renderSearch = (initialRoot = root) => {
  const setSelectedNode = jest.fn();
  const setSelectedNodeAndTab = jest.fn();
  const setExpandedKeys = jest.fn();
  const hook = renderHook(
    ({ treeNodes }: { treeNodes: ModelTraceSpanNode[] }) =>
      useModelTraceSearch({
        treeNodes,
        selectedNode: root,
        setSelectedNode,
        setSelectedNodeAndTab,
        setExpandedKeys,
        modelTraceInfo: null,
      }),
    { initialProps: { treeNodes: [initialRoot] } },
  );
  return { ...hook, setSelectedNodeAndTab };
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

afterEach(() => {
  jest.restoreAllMocks();
  jest.useRealTimers();
});

const yieldAfterEachSpan = () => {
  jest.useFakeTimers();
  let clock = 0;
  jest.spyOn(performance, 'now').mockImplementation(() => (clock += 10));
};

test('keeps the displayed query paired with its results while matching the latest query', () => {
  yieldAfterEachSpan();
  const tree = { ...root, children: [{ ...root, key: 'child', attributes: { answer: 'replacement' } }] };
  const { result, rerender } = renderSearch(tree);
  act(() => result.current.setSearchFilter('needle'));
  act(() => jest.runAllTimers());
  expect(result.current.searchFilter).toBe('needle');
  expect(result.current.matchData.totalMatches).toBe(2);

  const needleTree = result.current.filteredTreeNodes;
  act(() => result.current.setSearchFilter('missing'));
  act(() => result.current.setSearchFilter('replacement'));
  rerender({ treeNodes: [{ ...tree, children: [...tree.children, { ...root, key: 'new-span', attributes: {} }] }] });
  expect(result.current.filteredTreeNodes).toBe(needleTree);
  expect(result.current.searchQuery).toBe('replacement');
  expect(result.current.searchFilter).toBe('needle');
  expect(result.current.matchData.totalMatches).toBe(2);
  act(() => jest.runAllTimers());
  expect(result.current.searchFilter).toBe('replacement');
  expect(result.current.matchData).toMatchObject({ totalMatches: 1, match: { span: { key: 'child' } } });

  const completedTree = result.current.filteredTreeNodes;
  const updatedChild = { ...tree.children[0], attributes: { answer: 'replacement replacement' } };
  rerender({ treeNodes: [{ ...tree, children: [updatedChild] }] });
  expect(result.current.searchFilter).toBe('replacement');
  expect(result.current.filteredTreeNodes).toBe(completedTree);
  expect(result.current.matchData).toMatchObject({ totalMatches: 1, match: { span: { key: 'child' } } });
  act(() => jest.runAllTimers());
  expect(result.current.matchData.totalMatches).toBe(2);

  rerender({
    treeNodes: [
      {
        ...tree,
        traceId: 'tr-other',
        children: [{ ...updatedChild, traceId: 'tr-other' }],
      },
    ],
  });
  expect(result.current.searchFilter).toBe('');
  expect(result.current.filteredTreeNodes[0]?.traceId).toBe('tr-other');
  expect(result.current.matchData).toMatchObject({ totalMatches: 0, match: null });
  act(() => jest.runAllTimers());
  expect(result.current.matchData).toMatchObject({ totalMatches: 2, match: { span: { traceId: 'tr-other' } } });
});

test('keeps a manually collapsed branch across a refresh that adds matching spans', () => {
  yieldAfterEachSpan();
  const branch = { ...root, key: 'branch', parentId: 'root' };
  const { result, rerender } = renderHook(
    ({ treeNodes }: { treeNodes: ModelTraceSpanNode[] }) => {
      const [expanded, setExpandedKeys] = useState<Set<string | number>>(new Set());
      const [selectedNode, setSelectedNode] = useState(root);
      const search = useModelTraceSearch({
        treeNodes,
        selectedNode,
        setSelectedNode,
        setSelectedNodeAndTab: setSelectedNode,
        setExpandedKeys,
        modelTraceInfo: null,
      });
      return { search, expanded, setExpandedKeys };
    },
    { initialProps: { treeNodes: [{ ...root, children: [branch] }] } },
  );
  act(() => result.current.search.setSearchFilter('needle'));
  act(() => jest.runAllTimers());
  act(() => result.current.setExpandedKeys(new Set(['root'])));
  const added = { ...branch, key: 'added' };

  rerender({ treeNodes: [{ ...root, children: [{ ...branch }, added] }] });
  expect(result.current.expanded).toEqual(new Set(['root']));
  act(() => jest.runAllTimers());
  expect(result.current.expanded).toEqual(new Set(['root', 'added']));
  expect(result.current.search.matchData.totalMatches).toBe(6);
});

test('cancels a queued span batch before it can commit results', () => {
  yieldAfterEachSpan();
  const complete = jest.fn();
  const cancel = collectModelTraceSearchMatches([root, { ...root, key: 'another' }], 'needle', complete);
  expect(complete).not.toHaveBeenCalled();
  cancel();
  jest.runAllTimers();
  expect(complete).not.toHaveBeenCalled();
});

test('publishes a search while the trace is still growing and catches up to the latest snapshot', () => {
  yieldAfterEachSpan();
  const tree = {
    ...root,
    attributes: {},
    children: [
      { ...root, key: 'a', attributes: { answer: 'needle' } },
      ...['b', 'c'].map((key) => ({ ...root, key, attributes: {} })),
    ],
  };
  const { result, rerender, setSelectedNodeAndTab } = renderSearch(tree);
  act(() => result.current.setSearchFilter('needle'));

  for (const count of [1, 2, 3, 4]) {
    act(() => jest.advanceTimersToNextTimer());
    rerender({
      treeNodes: [
        {
          ...tree,
          children: [
            ...tree.children,
            ...Array.from({ length: count }, (_, index) => ({
              ...root,
              key: `new-${index}`,
              attributes: { answer: 'needle' },
            })),
          ],
        },
      ],
    });
  }

  expect(result.current.searchFilter).toBe('needle');
  expect(result.current.matchData.totalMatches).toBe(1);
  expect(setSelectedNodeAndTab).toHaveBeenCalledWith(expect.objectContaining({ key: 'a' }), 'attributes');
  act(() => jest.runAllTimers());
  expect(result.current.matchData.totalMatches).toBe(5);
});
