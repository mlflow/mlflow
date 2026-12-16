import { describe, it, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import { createElement, useState, type ReactNode } from 'react';
import { MemoryRouter, useLocation, useNavigate } from '../../common/utils/RoutingUtils';
import { MCPServerDetailViewMode } from '../types';
import { useMCPServerDetailViewState } from './useMCPServerDetailViewState';
import { createMockMCPServerVersion } from '../test-utils';

const v1 = createMockMCPServerVersion({ version: '1' });
const v2 = createMockMCPServerVersion({ version: '2' });
const v3 = createMockMCPServerVersion({ version: '3' });

const SERVER_PATH = '/mcp-registry/com.example%2Fweather';

const renderViewState = (
  versions: ReturnType<typeof createMockMCPServerVersion>[],
  initialVersion?: string,
  initialEntries = ['/previous-page', SERVER_PATH],
) =>
  renderHook(
    ({ versions: v, initial }) => {
      const [selectedVersion, setSelectedVersion] = useState<string | undefined>(initial);
      return {
        selectedVersion,
        setSelectedVersion,
        location: useLocation(),
        navigate: useNavigate(),
        ...useMCPServerDetailViewState(v, selectedVersion, setSelectedVersion),
      };
    },
    {
      initialProps: { versions, initial: initialVersion },
      wrapper: ({ children }: { children: ReactNode }) =>
        createElement(MemoryRouter, { initialEntries, initialIndex: initialEntries.length - 1 }, children),
    },
  );

describe('useMCPServerDetailViewState', () => {
  it('starts in preview mode', () => {
    const { result } = renderViewState([v1, v2]);
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.PREVIEW);
  });

  it('auto-selects first version when none is selected', () => {
    const { result } = renderViewState([v1, v2]);
    expect(result.current.selectedVersion).toBe('1');
  });

  it('setPreviewMode clears comparedVersion and sets preview mode', () => {
    const { result } = renderViewState([v1, v2], '1');
    act(() => result.current.setCompareMode());
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.COMPARE);

    act(() => result.current.setPreviewMode());
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.PREVIEW);
    expect(result.current.viewState.comparedVersion).toBeUndefined();
  });

  it('setCompareMode auto-selects baseline and compared versions', () => {
    const { result } = renderViewState([v1, v2, v3], '1');
    act(() => result.current.setCompareMode());

    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.COMPARE);
    expect(result.current.selectedVersion).toBeDefined();
    expect(result.current.viewState.comparedVersion).toBeDefined();
    expect(result.current.selectedVersion).not.toBe(result.current.viewState.comparedVersion);
  });

  it('setTracesMode sets traces mode in a new history entry and keeps the selected version', () => {
    const { result } = renderViewState([v1, v2, v3], '2');
    act(() => result.current.setTracesMode());

    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.TRACES);
    expect(result.current.location.search).toBe('?view=traces');
    expect(result.current.selectedVersion).toBe('2');
    expect(result.current.viewState.comparedVersion).toBeUndefined();

    act(() => result.current.navigate(-1));
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.PREVIEW);
    expect(result.current.location.pathname).toBe(SERVER_PATH);
  });

  it('drops traces table parameters left in the URL when traces mode is set', () => {
    const { result } = renderViewState([v1, v2], '1', [`${SERVER_PATH}?version=1&traceId=tr-1&q=rain`]);
    act(() => result.current.setTracesMode());

    expect(result.current.location.search).toBe('?version=1&view=traces');
  });

  it('opens in traces mode from the URL', () => {
    const { result } = renderViewState([v1, v2], '1', [`${SERVER_PATH}?view=traces`]);
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.TRACES);
  });

  it('does not add a history entry when traces mode is set again', () => {
    const { result } = renderViewState([v1, v2], '1');
    act(() => result.current.setTracesMode());
    act(() => result.current.setTracesMode());

    act(() => result.current.navigate(-1));
    expect(result.current.location.pathname).toBe(SERVER_PATH);
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.PREVIEW);
  });

  it('returns to compare mode, with its compared version, on Back from traces mode', () => {
    const { result } = renderViewState([v1, v2], '1');
    act(() => result.current.setCompareMode());
    const comparedVersion = result.current.viewState.comparedVersion;
    expect(comparedVersion).toBeDefined();

    act(() => result.current.setTracesMode());
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.TRACES);
    expect(result.current.viewState.comparedVersion).toBeUndefined();

    act(() => result.current.navigate(-1));
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.COMPARE);
    expect(result.current.viewState.comparedVersion).toBe(comparedVersion);
  });

  it.each([
    { name: 'preview', leave: 'setPreviewMode', mode: MCPServerDetailViewMode.PREVIEW },
    { name: 'compare', leave: 'setCompareMode', mode: MCPServerDetailViewMode.COMPARE },
  ] as const)(
    'leaves traces mode for $name in a new history entry, dropping the traces table parameters',
    ({ leave, mode }) => {
      const tracesUrl = `${SERVER_PATH}?workspace=team-b&version=1&view=traces&mcpVersion=2&traceId=tr-1&spanId=s-1&q=rain&sort=duration&dir=asc&startTimeLabel=ALL&tag=env%3Dprod`;
      const { result } = renderViewState([v1, v2], '1', [tracesUrl]);

      act(() => result.current[leave]());

      expect(result.current.viewState.mode).toBe(mode);
      expect(result.current.location.search).toBe('?workspace=team-b&version=1&mcpVersion=2');

      act(() => result.current.navigate(-1));
      expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.TRACES);
      expect(new URLSearchParams(result.current.location.search).get('traceId')).toBe('tr-1');
    },
  );

  it('stays in traces mode when fewer than 2 versions remain', () => {
    const { result, rerender } = renderViewState([v1, v2], '1');
    act(() => result.current.setTracesMode());

    rerender({ versions: [v1], initial: result.current.selectedVersion });
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.TRACES);
    expect(result.current.selectedVersion).toBe('1');
  });

  it('switchSides swaps baseline and compared versions', () => {
    const { result } = renderViewState([v1, v2], '1');
    act(() => result.current.setCompareMode());

    const before = {
      selected: result.current.selectedVersion,
      compared: result.current.viewState.comparedVersion,
    };

    act(() => result.current.switchSides());

    expect(result.current.selectedVersion).toBe(before.compared);
    expect(result.current.viewState.comparedVersion).toBe(before.selected);
  });

  it('does not rewrite selectedVersion when it is not in the versions list', () => {
    const { result } = renderViewState([v1, v2], 'nonexistent');
    expect(result.current.selectedVersion).toBe('nonexistent');
  });

  it('exits compare mode when fewer than 2 versions remain', () => {
    const { result, rerender } = renderViewState([v1, v2], '1');
    act(() => result.current.setCompareMode());
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.COMPARE);

    rerender({ versions: [v1], initial: result.current.selectedVersion });
    expect(result.current.viewState.mode).toBe(MCPServerDetailViewMode.PREVIEW);
  });
});
