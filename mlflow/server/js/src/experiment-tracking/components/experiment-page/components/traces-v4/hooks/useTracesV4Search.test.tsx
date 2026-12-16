import { beforeEach, describe, expect, it } from '@jest/globals';
import { act, render, waitFor } from '@testing-library/react';
import { useState } from 'react';
import { rest } from 'msw';
import { IntlProvider } from 'react-intl';
// eslint-disable-next-line no-restricted-imports
import { createMemoryRouter } from 'react-router-dom';
import type { ModelTraceInfoV3, ModelTraceSearchLocation } from '@databricks/web-shared/model-trace-explorer';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { RouterProvider } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { setupServer } from '@mlflow/mlflow/src/common/utils/setup-msw';
import { makeFeedbackAssessment, makeSessionTrace, makeTrace } from '../test-utils/mockTraces';
import { useTracesV4Search, type TracesV4SearchScope, type UseTracesV4SearchResult } from './useTracesV4Search';

interface SearchCall {
  locations?: ModelTraceSearchLocation[];
  filter?: string;
  max_results?: number;
}

const TRACE_ID = 'tr-0123456789abcdef0123456789abcdef';
const TRACE_ID_CLAUSE = `attributes.request_id = '${TRACE_ID}'`;
const BASE_FILTER = "span.attributes.`mlflow.mcp.server.name` = 'com.example/weather'";
const LOCATIONS: ModelTraceSearchLocation[] = [
  { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: '4' } },
];

let searchCalls: SearchCall[] = [];
let traces: ModelTraceInfoV3[] = [];
const rowSearches = () => searchCalls.filter((call) => call.max_results !== 1);

setupServer(
  rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/search'), async (req, res, ctx) => {
    searchCalls.push(await req.json());
    return res(ctx.json({ traces }));
  }),
  rest.get(getAjaxUrl('ajax-api/3.0/mlflow/server-info'), (_req, res, ctx) =>
    res(ctx.json({ store_type: 'SqlStore' })),
  ),
);

const renderSearch = ({
  scope,
  baseFilter,
  initialUrl = '/traces',
}: {
  scope: TracesV4SearchScope;
  baseFilter?: string | null;
  initialUrl?: string;
}) => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const result = { current: undefined as unknown as UseTracesV4SearchResult };
  let setBaseFilter: (next: string | null | undefined) => void = () => {};
  const Search = () => {
    const [currentBaseFilter, setCurrentBaseFilter] = useState(baseFilter);
    setBaseFilter = setCurrentBaseFilter;
    result.current = useTracesV4Search({ persistenceKey: 'search-test', scope, baseFilter: currentBaseFilter });
    return null;
  };
  // A data router, as in the app, so search-param setters read the current location.
  const router = createMemoryRouter([{ path: '/traces', element: <Search /> }], { initialEntries: [initialUrl] });
  render(
    <QueryClientProvider client={queryClient}>
      <IntlProvider locale="en">
        <RouterProvider router={router} />
      </IntlProvider>
    </QueryClientProvider>,
  );
  return { result, setBaseFilter: (next: string | null | undefined) => act(() => setBaseFilter(next)) };
};

describe('useTracesV4Search', () => {
  beforeEach(() => {
    searchCalls = [];
    traces = [makeTrace('tr-1')];
    localStorage.clear();
  });

  it("searches the given locations with the user's filter alone", async () => {
    renderSearch({ scope: { locations: LOCATIONS }, initialUrl: `/traces?q=${TRACE_ID}` });

    await waitFor(() => expect(rowSearches()).toHaveLength(1));
    expect(rowSearches()[0]).toMatchObject({ locations: LOCATIONS, filter: TRACE_ID_CLAUSE });
  });

  it('searches the active workspace with the base filter in front of the user filter', async () => {
    const { result } = renderSearch({
      scope: { cacheScope: 'default' },
      baseFilter: BASE_FILTER,
      initialUrl: `/traces?q=${TRACE_ID}`,
    });

    await waitFor(() => expect(result.current.page.traces).toHaveLength(1));
    expect(rowSearches()).toHaveLength(1);
    expect(rowSearches()[0]).not.toHaveProperty('locations');
    expect(rowSearches()[0].filter).toBe(`${BASE_FILTER} AND ${TRACE_ID_CLAUSE}`);
  });

  it('searches nothing and shows no pending or empty state with a null base filter', async () => {
    const { result } = renderSearch({ scope: { cacheScope: 'default' }, baseFilter: null });

    await act(() => new Promise((resolve) => setTimeout(resolve, 50)));
    expect(searchCalls).toEqual([]);
    expect(result.current.isResultsPending).toBe(false);
    expect(result.current.flags).toEqual({
      hasActiveSearch: false,
      hasNoTracesInRange: false,
      hasNoSearchResults: false,
      isEmptyPageBeyondFirst: false,
    });
  });

  it('drops the last rows from the page, its columns and the pending state once the base filter turns null', async () => {
    traces = [
      {
        ...makeSessionTrace('tr-1', 'chat-1'),
        tags: { team: 'weather' },
        assessments: [makeFeedbackAssessment('relevance', 'yes')],
      },
    ];
    const { result, setBaseFilter } = renderSearch({ scope: { cacheScope: 'default' }, baseFilter: BASE_FILTER });
    await waitFor(() => expect(result.current.page.traces).toHaveLength(1));
    expect(result.current.assessments.candidateNames).toEqual(['relevance']);
    expect(result.current.customColumns.tags.selectorOptions).toHaveLength(1);
    expect(result.current.columns.visibleColumns).toContain('session');

    setBaseFilter(null);

    expect(result.current.page.traces).toEqual([]);
    expect(result.current.assessments.candidateNames).toEqual([]);
    expect(result.current.customColumns.tags.selectorOptions).toEqual([]);
    expect(result.current.columns.visibleColumns).not.toContain('session');
    expect(result.current.page.isPreviousData).toBe(true);
    expect(result.current.isResultsPending).toBe(false);
    expect(rowSearches()).toHaveLength(1);
  });

  it('checks for traces outside the time range with the base filter alone when an unfiltered page is empty', async () => {
    traces = [];
    const { result } = renderSearch({ scope: { cacheScope: 'default' }, baseFilter: BASE_FILTER });

    await waitFor(() => expect(result.current.flags.hasNoTracesInRange).toBe(true));
    await waitFor(() => expect(result.current.emptyStateKind).toBe('no-traces'));
    expect(searchCalls.filter((call) => call.max_results === 1)).toEqual([
      expect.objectContaining({ filter: BASE_FILTER, max_results: 1, order_by: ['timestamp DESC'] }),
    ]);
  });

  it('tells no search results apart from no traces', async () => {
    traces = [];
    const { result } = renderSearch({ scope: { locations: LOCATIONS }, initialUrl: `/traces?q=${TRACE_ID}` });

    await waitFor(() => expect(result.current.flags.hasNoSearchResults).toBe(true));
    expect(result.current.flags.hasNoTracesInRange).toBe(false);
    expect(result.current.flags.hasActiveSearch).toBe(true);
  });

  it('goes back to the first page when the page in the URL has no known cursor', async () => {
    const { result } = renderSearch({ scope: { locations: LOCATIONS }, initialUrl: '/traces?page=3' });

    await waitFor(() => expect(result.current.url.pageIndex).toBe(1));
    expect(result.current.page.traces).toHaveLength(1);
  });

  it('commits the typed search before moving to another page', async () => {
    const { result } = renderSearch({ scope: { locations: LOCATIONS } });
    await waitFor(() => expect(result.current.page.traces).toHaveLength(1));

    act(() => result.current.searchInput.setInput(TRACE_ID));
    expect(result.current.url.search).toBe('');
    act(() => result.current.goToPage(2));

    await waitFor(() => expect(result.current.url.search).toBe(TRACE_ID));
  });
});
