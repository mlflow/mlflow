import { describe, it, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';
import { createElement, type ReactNode } from 'react';
import { MemoryRouter, useLocation, useNavigate } from '../../common/utils/RoutingUtils';
import { useMCPServerTracedVersions } from './useMCPServerTracedVersions';
import { createMockMCPServerVersion } from '../test-utils';
import type { MCPServerVersion } from '../types';

// Newest first, as the details page lists them.
const versions = ['3', '2', '1'].map((version) => createMockMCPServerVersion({ version }));

const SERVER_PATH = '/mcp-registry/com.example%2Fweather';

const renderTracedVersions = ({
  search = '?view=traces',
  isLoading = false,
}: { search?: string; isLoading?: boolean } = {}) =>
  renderHook(
    ({ listedVersions }) => ({
      ...useMCPServerTracedVersions(listedVersions),
      search: useLocation().search,
      navigate: useNavigate(),
    }),
    {
      initialProps: { listedVersions: isLoading ? undefined : versions } as { listedVersions?: MCPServerVersion[] },
      wrapper: ({ children }: { children: ReactNode }) =>
        createElement(
          MemoryRouter,
          { initialEntries: ['/previous-page', `${SERVER_PATH}${search}`], initialIndex: 1 },
          children,
        ),
    },
  );

const urlVersions = (search: string) => new URLSearchParams(search).getAll('mcpVersion');

describe('useMCPServerTracedVersions', () => {
  it('starts with all traces on: every version shows ticked, but none is filtered by', () => {
    const { result } = renderTracedVersions();
    expect(result.current.showAllTraces).toBe(true);
    expect(result.current.tracedVersions).toBeUndefined();
    expect(result.current.tickedVersions).toEqual(['3', '2', '1']);
  });

  it('reads the ticked versions from the URL, in the order of the list', () => {
    const { result } = renderTracedVersions({ search: '?view=traces&mcpVersion=1&mcpVersion=3' });
    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual(['3', '1']);
    expect(result.current.tickedVersions).toEqual(['3', '1']);
  });

  it('ignores versions in the URL that are not listed', () => {
    const { result } = renderTracedVersions({ search: '?view=traces&mcpVersion=9&mcpVersion=2' });
    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual(['2']);

    act(() => result.current.toggleTracedVersion('1'));
    expect(urlVersions(result.current.search)).toEqual(['2', '1']);
  });

  it('ticks and unticks single versions, writing them to the URL in the order of the list', () => {
    const { result } = renderTracedVersions();
    act(() => result.current.setShowAllTraces(false));

    act(() => result.current.toggleTracedVersion('1'));
    act(() => result.current.toggleTracedVersion('3'));
    expect(result.current.tracedVersions).toEqual(['3', '1']);
    expect(result.current.tickedVersions).toEqual(['3', '1']);
    expect(result.current.search).toBe('?view=traces&mcpVersion=3&mcpVersion=1');

    act(() => result.current.toggleTracedVersion('1'));
    expect(result.current.tracedVersions).toEqual(['3']);
    expect(urlVersions(result.current.search)).toEqual(['3']);
  });

  it('turns all traces off when a version is unticked, keeping the other versions ticked', () => {
    const { result } = renderTracedVersions();

    act(() => result.current.toggleTracedVersion('2'));

    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual(['3', '1']);
    expect(result.current.tickedVersions).toEqual(['3', '1']);
  });

  it('leaves all traces off when every version is ticked by hand, and when the last one is unticked', () => {
    const { result } = renderTracedVersions();
    act(() => result.current.setShowAllTraces(false));

    ['3', '2', '1'].forEach((version) => act(() => result.current.toggleTracedVersion(version)));
    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual(['3', '2', '1']);

    ['3', '2', '1'].forEach((version) => act(() => result.current.toggleTracedVersion(version)));
    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual([]);
    expect(urlVersions(result.current.search)).toEqual(['']);
  });

  it('ticks every version without filtering by them when all traces is turned on, leaving no version in the URL', () => {
    const { result } = renderTracedVersions();
    act(() => result.current.setShowAllTraces(false));
    act(() => result.current.toggleTracedVersion('1'));

    act(() => result.current.setShowAllTraces(true));

    expect(result.current.showAllTraces).toBe(true);
    expect(result.current.tracedVersions).toBeUndefined();
    expect(result.current.tickedVersions).toEqual(['3', '2', '1']);
    expect(result.current.search).toBe('?view=traces');
  });

  it('unticks every version and shows nothing when all traces is turned off', () => {
    const { result } = renderTracedVersions();

    act(() => result.current.setShowAllTraces(false));

    expect(result.current.showAllTraces).toBe(false);
    expect(result.current.tracedVersions).toEqual([]);
    expect(result.current.tickedVersions).toEqual([]);
    expect(result.current.search).toBe('?view=traces&mcpVersion=');
  });

  it.each([
    {
      name: 'a version is ticked',
      search: '?view=traces&mcpVersion=1&page=2&pageSize=25',
      change: (hook: ReturnType<typeof useMCPServerTracedVersions>) => hook.toggleTracedVersion('3'),
      expectedSearch: '?view=traces&pageSize=25&mcpVersion=3&mcpVersion=1',
      showAllTraces: false,
    },
    {
      name: 'all traces is turned on',
      search: '?view=traces&mcpVersion=1&page=2',
      change: (hook: ReturnType<typeof useMCPServerTracedVersions>) => hook.setShowAllTraces(true),
      expectedSearch: '?view=traces',
      showAllTraces: true,
    },
    {
      name: 'all traces is turned off',
      search: '?view=traces&page=2',
      change: (hook: ReturnType<typeof useMCPServerTracedVersions>) => hook.setShowAllTraces(false),
      expectedSearch: '?view=traces&mcpVersion=',
      showAllTraces: false,
    },
  ])('goes back to the first page of traces when $name', ({ search, change, expectedSearch, showAllTraces }) => {
    const { result } = renderTracedVersions({ search });

    act(() => change(result.current));

    expect(result.current.search).toBe(expectedSearch);
    expect(result.current.showAllTraces).toBe(showAllTraces);
  });

  it('replaces the history entry instead of adding one', () => {
    const { result } = renderTracedVersions();
    act(() => result.current.toggleTracedVersion('2'));
    act(() => result.current.toggleTracedVersion('3'));

    act(() => result.current.navigate(-1));

    expect(result.current.search).toBe('');
  });

  it('keeps the same arrays while nothing changes', () => {
    const { result, rerender } = renderTracedVersions();
    act(() => result.current.toggleTracedVersion('2'));
    const traced = result.current.tracedVersions;
    const ticked = result.current.tickedVersions;

    rerender({ listedVersions: versions });

    expect(result.current.tracedVersions).toBe(traced);
    expect(result.current.tickedVersions).toBe(ticked);
  });

  it('drops a ticked version that is no longer listed', () => {
    const { result, rerender } = renderTracedVersions({ search: '?view=traces&mcpVersion=2&mcpVersion=1' });

    rerender({ listedVersions: versions.filter(({ version }) => version !== '2') });

    expect(result.current.tracedVersions).toEqual(['1']);
    expect(result.current.tickedVersions).toEqual(['1']);
  });

  it('has nothing to tick while the versions are loading', () => {
    const { result } = renderTracedVersions({ isLoading: true });

    act(() => result.current.toggleTracedVersion('1'));

    expect(result.current.tracedVersions).toBeUndefined();
    expect(result.current.tickedVersions).toEqual([]);
    expect(result.current.showAllTraces).toBe(true);
    expect(result.current.search).toBe('?view=traces');
  });
});
