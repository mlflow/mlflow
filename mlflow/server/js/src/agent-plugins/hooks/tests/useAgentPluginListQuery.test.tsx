import { describe, it, expect, beforeEach } from '@jest/globals';
import { renderHook, act, waitFor } from '@testing-library/react';
import { rest } from 'msw';
import { IntlProvider } from 'react-intl';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { setupServer } from '../../../common/utils/setup-msw';
import { createMockAgentPlugin } from '../../test-utils';
import { AgentPluginStatus } from '../../types';
import type { AgentPluginCatalogFilters } from '../../utils';
import { useAgentPluginListQuery } from '../useAgentPluginListQuery';

const BASE_URL = 'ajax-api/3.0/mlflow/agent-plugins';

describe('useAgentPluginListQuery', () => {
  beforeEach(() => {
    localStorage.clear();
  });

  const mockServer = setupServer();

  const createWrapper = () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
    return ({ children }: { children: React.ReactNode }) => (
      <IntlProvider locale="en">
        <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
      </IntlProvider>
    );
  };

  it('loads agent plugins with default request parameters and pagination state', async () => {
    const plugin = createMockAgentPlugin();
    let capturedParams: URLSearchParams | undefined;
    mockServer.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        capturedParams = req.url.searchParams;
        return res(ctx.json({ agent_plugins: [plugin], next_page_token: 'page-2-token' }));
      }),
    );

    const { result } = renderHook(() => useAgentPluginListQuery(), { wrapper: createWrapper() });

    await waitFor(() => {
      expect(result.current.data).toEqual([plugin]);
    });

    expect(capturedParams?.has('filter_string')).toBe(false);
    expect(capturedParams?.has('page_token')).toBe(false);
    expect(capturedParams?.get('max_results')).toBe('25');
    expect(result.current.hasNextPage).toBe(true);
    expect(result.current.hasPreviousPage).toBe(false);
  });

  it('navigates to the last page and back using page tokens', async () => {
    const capturedTokens: (string | null)[] = [];
    mockServer.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        const token = req.url.searchParams.get('page_token');
        capturedTokens.push(token);
        return res(
          ctx.json({
            agent_plugins: [createMockAgentPlugin({ name: token === 'page-2-token' ? 'page2' : 'page1' })],
            next_page_token: token === 'page-2-token' ? null : 'page-2-token',
          }),
        );
      }),
    );

    const { result } = renderHook(() => useAgentPluginListQuery(), { wrapper: createWrapper() });

    await waitFor(() => {
      expect(result.current.data?.[0]?.name).toBe('page1');
      expect(result.current.isFetching).toBe(false);
    });

    act(() => {
      result.current.onNextPage();
    });

    await waitFor(() => {
      expect(result.current.data?.[0]?.name).toBe('page2');
      expect(result.current.isFetching).toBe(false);
    });
    expect(capturedTokens).toEqual([null, 'page-2-token']);
    expect(result.current.hasNextPage).toBe(false);
    expect(result.current.hasPreviousPage).toBe(true);

    act(() => {
      result.current.onPreviousPage();
    });

    await waitFor(() => {
      expect(result.current.data?.[0]?.name).toBe('page1');
      expect(result.current.isFetching).toBe(false);
    });
    expect(capturedTokens[capturedTokens.length - 1]).toBeNull();
    expect(result.current.hasNextPage).toBe(true);
    expect(result.current.hasPreviousPage).toBe(false);
  });

  it('sends all catalog filters as a single filter_string', async () => {
    let capturedFilter: string | null = null;
    mockServer.use(
      rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
        capturedFilter = req.url.searchParams.get('filter_string');
        return res(ctx.json({ agent_plugins: [], next_page_token: null }));
      }),
    );

    const { result } = renderHook(
      () =>
        useAgentPluginListQuery({
          searchText: 'review',
          status: AgentPluginStatus.ACTIVE,
          organization: 'acme',
          tagKey: 'team',
          tagValue: 'platform',
          sourceType: 'assembled',
          memberName: 'code-review',
          mcpMemberName: 'search',
          mcpServerName: 'com.acme/search',
        }),
      { wrapper: createWrapper() },
    );

    await waitFor(() => {
      expect(result.current.data).toEqual([]);
    });

    expect(capturedFilter).toBe(
      "search_text ILIKE '%review%' AND status = 'active' AND organization = 'acme' AND tags.team = 'platform' AND source_type = 'assembled' AND member_name = 'code-review' AND mcp_member_name = 'search' AND mcp_server_name = 'com.acme/search'",
    );
  });

  it.each<[string, AgentPluginCatalogFilters, AgentPluginCatalogFilters, string]>([
    ['status', { status: AgentPluginStatus.ACTIVE }, { status: AgentPluginStatus.DRAFT }, "status = 'draft'"],
    ['sourceType', { sourceType: 'assembled' }, { sourceType: 'git' }, "source_type = 'git'"],
    ['memberName', { memberName: 'code-review' }, { memberName: 'security-review' }, "member_name = 'security-review'"],
    ['mcpMemberName', { mcpMemberName: 'search' }, { mcpMemberName: 'docs' }, "mcp_member_name = 'docs'"],
    [
      'mcpServerName',
      { mcpServerName: 'com.acme/search' },
      { mcpServerName: 'com.acme/docs' },
      "mcp_server_name = 'com.acme/docs'",
    ],
  ])(
    'refetches the first page when %s changes',
    async (_filterName, initialFilters, updatedFilters, expectedFilter) => {
      const capturedRequests: { filter: string | null; token: string | null }[] = [];
      mockServer.use(
        rest.get(getAjaxUrl(BASE_URL), (req, res, ctx) => {
          const token = req.url.searchParams.get('page_token');
          capturedRequests.push({ filter: req.url.searchParams.get('filter_string'), token });
          return res(
            ctx.json({
              agent_plugins: [createMockAgentPlugin({ name: token ? 'page2' : 'page1' })],
              next_page_token: token ? null : 'page-2-token',
            }),
          );
        }),
      );

      const { result, rerender } = renderHook(
        ({ filters }: { filters: AgentPluginCatalogFilters }) => useAgentPluginListQuery(filters),
        { wrapper: createWrapper(), initialProps: { filters: initialFilters } },
      );

      await waitFor(() => {
        expect(result.current.data?.[0]?.name).toBe('page1');
        expect(result.current.isFetching).toBe(false);
      });

      act(() => {
        result.current.onNextPage();
      });

      await waitFor(() => {
        expect(result.current.data?.[0]?.name).toBe('page2');
        expect(result.current.isFetching).toBe(false);
      });
      expect(result.current.hasPreviousPage).toBe(true);

      rerender({ filters: updatedFilters });

      await waitFor(() => {
        expect(capturedRequests).toContainEqual({ filter: expectedFilter, token: null });
        expect(result.current.data?.[0]?.name).toBe('page1');
        expect(result.current.isFetching).toBe(false);
      });
      expect(
        capturedRequests.filter(({ filter }) => filter === expectedFilter).every(({ token }) => token === null),
      ).toBe(true);
      expect(result.current.hasPreviousPage).toBe(false);
    },
  );
});
