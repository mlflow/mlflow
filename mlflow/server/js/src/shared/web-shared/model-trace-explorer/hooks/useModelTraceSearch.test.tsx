import { afterEach, describe, expect, it, jest } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import { useState } from 'react';

import { ModelSpanType, type ModelTraceSpanNode } from '../ModelTrace.types';
import { useModelTraceSearch } from './useModelTraceSearch';

const createNode = (value: string): ModelTraceSpanNode => ({
  key: 'root',
  title: 'root',
  children: [],
  attributes: { value },
  start: 0,
  end: 1,
  type: ModelSpanType.CHAIN,
  assessments: [],
  traceId: 'tr-search-fixture',
});

const renderSearch = (root: ModelTraceSpanNode) => {
  const callbacks = { setExpandedKeys: () => {} };
  return renderHook(
    ({ treeNodes }: { treeNodes: ModelTraceSpanNode[] }) => {
      const [selectedNode, setSelectedNode] = useState(root);
      const search = useModelTraceSearch({
        ...callbacks,
        treeNodes,
        selectedNode,
        setSelectedNode,
        setSelectedNodeAndTab: setSelectedNode,
        modelTraceInfo: null,
      });
      return { ...search, selectedNode };
    },
    { initialProps: { treeNodes: [root] } },
  );
};

describe('useModelTraceSearch content updates', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
  });

  it('keeps the same field occurrence when an earlier field gains a match', () => {
    const { result, rerender } = renderSearch(createNode('needle needle'));
    act(() => result.current.setSearchFilter('needle'));
    act(() => result.current.handleNextSearchMatch());

    const updated = { ...createNode('needle needle'), attributes: { before: 'needle', value: 'needle needle' } };
    rerender({ treeNodes: [updated] });
    expect(result.current.matchData.totalMatches).toBe(3);
    expect(result.current.matchData.currentMatchIndex).toBe(2);
    expect(result.current.matchData.match).toMatchObject({ key: 'value', matchIndex: 1 });
  });

  it('keeps displayed results and highlighting paired until the latest collection completes', () => {
    const child = { ...createNode('needle replacement replacement replacement replacement'), key: 'child' };
    const miss = { ...createNode('nothing'), key: 'miss' };
    const root = { ...createNode('needle needle other'), children: [child, miss] };
    const { result } = renderSearch(root);
    act(() => result.current.setSearchFilter('needle'));
    expect(result.current.matchData.totalMatches).toBe(3);
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));

    act(() => result.current.setSearchFilter('other'));
    act(() => result.current.setSearchFilter('replacement'));
    expect(result.current.searchFilter).toBe('needle');
    expect(result.current.matchData.totalMatches).toBe(3);
    expect(result.current.filteredTreeNodes[0].children?.map((node) => node.key)).toEqual(['child']);
    act(() => jest.runAllTimers());
    expect(result.current.searchFilter).toBe('replacement');
    expect(result.current.matchData.totalMatches).toBe(4);
    expect(result.current.matchData.match?.span).toBe(child);
  });

  it('keeps current spans, selection and filters visible while polling restarts collection', () => {
    const child = { ...createNode('needle'), key: 'hit' };
    const miss = { ...createNode('nothing'), key: 'miss' };
    const root = { ...createNode('needle needle'), children: [child, miss] };
    const { result, rerender } = renderSearch(root);
    act(() => result.current.setSearchFilter('needle'));
    act(() => result.current.handleNextSearchMatch());
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));
    let refreshed = root;

    for (const key of ['new1', 'new2', 'new3']) {
      refreshed = {
        ...root,
        children: [
          ...refreshed.children,
          { ...createNode('no match'), key, title: `needle ${key}`, type: ModelSpanType.TOOL },
        ],
      };
      rerender({ treeNodes: [refreshed] });
      expect(result.current.filteredTreeNodes[0].children?.map((node) => node.key)).toEqual(
        refreshed.children.filter((node) => node.key !== 'miss').map((node) => node.key),
      );
      expect(result.current.matchData.currentMatchIndex).toBe(1);
      expect(result.current.matchData.match?.span).toBe(result.current.filteredTreeNodes[0]);
      expect(result.current.selectedNode).toBe(result.current.filteredTreeNodes[0]);
    }

    act(() =>
      result.current.setSpanFilterState({
        ...result.current.spanFilterState,
        spanTypeDisplayState: { [ModelSpanType.CHAIN]: true, [ModelSpanType.TOOL]: false },
      }),
    );
    expect(result.current.filteredTreeNodes[0].children?.map((node) => node.key)).toEqual(['hit']);
    expect(result.current.searchFilter).toBe('needle');
    expect(result.current.matchData.totalMatches).toBe(3);
    act(() => jest.runAllTimers());
    expect(result.current.matchData.totalMatches).toBe(3);
  });

  it('shows the current trace with only span filters while its payload search is collecting', () => {
    const { result, rerender } = renderSearch(createNode('needle'));
    act(() => result.current.setSearchFilter('needle'));
    expect(result.current.matchData.totalMatches).toBe(1);
    act(() =>
      result.current.setSpanFilterState({
        ...result.current.spanFilterState,
        spanTypeDisplayState: { [ModelSpanType.CHAIN]: true, [ModelSpanType.TOOL]: false },
      }),
    );
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));
    const other = {
      ...createNode('needle'),
      traceId: 'other-trace',
      children: [
        { ...createNode('needle'), key: 'child', traceId: 'other-trace' },
        { ...createNode('needle'), key: 'hidden', type: ModelSpanType.TOOL, traceId: 'other-trace' },
      ],
    };

    rerender({ treeNodes: [other] });
    expect(result.current.matchData.totalMatches).toBe(0);
    expect(result.current.matchData.match).toBeNull();
    expect(result.current.searchFilter).toBe('');
    expect(result.current.filteredTreeNodes).toMatchObject([
      { traceId: 'other-trace', children: [{ key: 'child', traceId: 'other-trace' }] },
    ]);
    expect(result.current.selectedNode.traceId).toBe('other-trace');
    act(() => jest.runAllTimers());
    expect(result.current.matchData.totalMatches).toBe(2);
    expect(result.current.matchData.match?.span.traceId).toBe('other-trace');
  });
});
