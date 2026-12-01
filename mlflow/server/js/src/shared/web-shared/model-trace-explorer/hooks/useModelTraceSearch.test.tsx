import { afterEach, describe, expect, it, jest } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';

import { ModelSpanType, type ModelTrace, type ModelTraceSpanNode } from '../ModelTrace.types';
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
  const callbacks = { setSelectedNode: () => {}, setSelectedNodeAndTab: () => {}, setExpandedKeys: () => {} };
  return renderHook(
    ({ treeNodes, modelTraceInfo }: { treeNodes: ModelTraceSpanNode[]; modelTraceInfo: ModelTrace['info'] | null }) =>
      useModelTraceSearch({ ...callbacks, treeNodes, selectedNode: root, modelTraceInfo }),
    { initialProps: { treeNodes: [root], modelTraceInfo: null as ModelTrace['info'] | null } },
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
    rerender({ treeNodes: [updated], modelTraceInfo: null });
    expect(result.current.matchData.totalMatches).toBe(3);
    expect(result.current.matchData.currentMatchIndex).toBe(2);
    expect(result.current.matchData.match).toMatchObject({ key: 'value', matchIndex: 1 });
  });

  it('keeps displayed results and highlighting paired until the latest collection completes', () => {
    const child = { ...createNode('needle replacement replacement replacement replacement'), key: 'child' };
    const root = { ...createNode('needle needle other'), children: [child] };
    const { result } = renderSearch(root);
    act(() => result.current.setSearchFilter('needle'));
    expect(result.current.matchData.totalMatches).toBe(3);
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));

    act(() => result.current.setSearchFilter('other'));
    expect(result.current.searchFilter).toBe('needle');
    expect(result.current.matchData.totalMatches).toBe(3);
    expect(result.current.matchData.match?.span).toBe(root);
    act(() => result.current.setSearchFilter('replacement'));
    expect(result.current.searchFilter).toBe('needle');
    expect(result.current.matchData.totalMatches).toBe(3);
    act(() => jest.runAllTimers());
    expect(result.current.searchFilter).toBe('replacement');
    expect(result.current.matchData.totalMatches).toBe(4);
    expect(result.current.matchData.match?.span).toBe(child);
  });

  it('does not show another trace while its replacement is collecting', () => {
    const { result, rerender } = renderSearch(createNode('needle'));
    act(() => result.current.setSearchFilter('needle'));
    expect(result.current.matchData.totalMatches).toBe(1);
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));
    const other = {
      ...createNode('needle'),
      traceId: 'other-trace',
      children: [{ ...createNode('needle'), key: 'child', traceId: 'other-trace' }],
    };

    rerender({ treeNodes: [other], modelTraceInfo: null });
    expect(result.current.matchData.totalMatches).toBe(0);
    expect(result.current.filteredTreeNodes).toEqual([]);
    act(() => jest.runAllTimers());
    expect(result.current.matchData.totalMatches).toBe(2);
    expect(result.current.matchData.match?.span.traceId).toBe('other-trace');
  });
});
