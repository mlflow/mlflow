import { render, screen } from '@testing-library/react';
import { useEffect } from 'react';
import { IntlProvider } from 'react-intl';
import { graphql, rest, type RequestHandler } from 'msw';
import { DesignSystemProvider } from '@databricks/design-system';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { getAjaxUrl } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { testRoute, TestRouter } from '../../common/utils/RoutingTestUtils';
import { useLocation } from '../../common/utils/RoutingUtils';
import { TestApolloProvider } from '../../common/utils/TestApolloProvider';
import { makeTrace } from '../../experiment-tracking/components/experiment-page/components/traces-v4/test-utils/mockTraces';

const EXPERIMENT_NAMES = new Map([
  ['4', 'agent-demo'],
  ['7', 'weather-evals'],
]);

interface SearchCall {
  filter?: string;
  locations?: unknown;
  max_results?: number;
}

export const traceInExperiment = (traceId: string, experimentId: string): ModelTraceInfoV3 =>
  makeTrace(traceId, {
    trace_location: {
      type: 'MLFLOW_EXPERIMENT',
      mlflow_experiment: { experiment_id: experimentId },
    } as ModelTraceInfoV3['trace_location'],
  });

const ROOT_SPAN = {
  trace_id: 'dHJhY2U=',
  span_id: 'cm9vdA==',
  parent_span_id: '',
  trace_state: '',
  name: 'root',
  start_time_unix_nano: '0',
  end_time_unix_nano: '1000000',
  // Inputs and outputs, so the drawer opens on the span's content, where its issue cards are.
  attributes: { 'mlflow.spanType': '"CHAIN"', 'mlflow.spanInputs': '"hello"', 'mlflow.spanOutputs': '"world"' },
  status: { code: 'STATUS_CODE_OK', message: '' },
};

interface WorkspaceTracesBackend {
  searchCalls: SearchCall[];
  traces: ModelTraceInfoV3[];
  /** When set, each search answers with the traces of the workspace named in its request header. */
  tracesByWorkspace?: Record<string, ModelTraceInfoV3[]>;
  /** When set, the one-row check for traces outside the time range answers with these instead. */
  allTimeTraces?: ModelTraceInfoV3[];
  /** Sent with each search's traces, so a full page reads as having a next one. */
  nextPageToken?: string;
  /** Traces no search returns that the drawer can still open by id, as from a link. */
  unlistedTraces: ModelTraceInfoV3[];
  /** Keyed by experiment id. */
  dismissedIssueIds: Record<string, string[]>;
  /** The experiment of each dismissed-issue search. */
  dismissedIssueSearches: string[];
  /** Leaves out the one-row check for traces outside the time range. */
  rowSearches: () => SearchCall[];
  lastRowFilter: () => string;
  reset: (traces: ModelTraceInfoV3[]) => void;
  handlers: RequestHandler[];
}

/** Fakes the trace search and reads, the dismissed issues, and the names of experiments 4 and 7. */
export const createWorkspaceTracesBackend = () => {
  const backend: WorkspaceTracesBackend = {
    searchCalls: [],
    traces: [],
    unlistedTraces: [],
    dismissedIssueIds: {},
    dismissedIssueSearches: [],
    rowSearches: () => backend.searchCalls.filter((call) => call.max_results !== 1),
    lastRowFilter: () => backend.rowSearches()[backend.rowSearches().length - 1]?.filter ?? '',
    reset: (traces: ModelTraceInfoV3[]) => {
      backend.searchCalls = [];
      backend.traces = traces;
      backend.tracesByWorkspace = undefined;
      backend.allTimeTraces = undefined;
      backend.nextPageToken = undefined;
      backend.unlistedTraces = [];
      backend.dismissedIssueIds = {};
      backend.dismissedIssueSearches = [];
    },
    handlers: [
      rest.post(getAjaxUrl('ajax-api/3.0/mlflow/traces/search'), async (req, res, ctx) => {
        const call: SearchCall = await req.json();
        backend.searchCalls.push(call);
        if (call.max_results === 1 && backend.allTimeTraces) {
          return res(ctx.json({ traces: backend.allTimeTraces }));
        }
        const workspace = req.headers.get('X-MLFLOW-WORKSPACE') ?? '';
        return res(
          ctx.json({
            traces: backend.tracesByWorkspace ? (backend.tracesByWorkspace[workspace] ?? []) : backend.traces,
            next_page_token: backend.nextPageToken,
          }),
        );
      }),
      rest.get(getAjaxUrl('ajax-api/3.0/mlflow/server-info'), (_req, res, ctx) =>
        res(ctx.json({ store_type: 'SqlStore' })),
      ),
      rest.get(getAjaxUrl('ajax-api/3.0/mlflow/get-trace-artifact'), (_req, res, ctx) =>
        res(ctx.json({ spans: [ROOT_SPAN] })),
      ),
      rest.get(getAjaxUrl('ajax-api/3.0/mlflow/traces/:traceId'), (req, res, ctx) =>
        res(
          ctx.json({
            trace: {
              trace_info: [...backend.traces, ...backend.unlistedTraces].find(
                (trace) => trace.trace_id === req.params['traceId'],
              ),
              spans: [],
            },
          }),
        ),
      ),
      rest.post(getAjaxUrl('ajax-api/3.0/mlflow/issues/search'), async (req, res, ctx) => {
        const { experiment_id: experimentId } = await req.json();
        backend.dismissedIssueSearches.push(experimentId);
        return res(
          ctx.json({
            issues: (backend.dismissedIssueIds[experimentId] ?? []).map((issueId) => ({ issue_id: issueId })),
          }),
        );
      }),
      graphql.query('MlflowGetExperimentQuery', (req, res, ctx) => {
        const experimentId = (req.variables as { input: { experimentId: string } }).input.experimentId;
        if (!EXPERIMENT_NAMES.has(experimentId)) {
          return res(
            ctx.data({
              mlflowGetExperiment: {
                __typename: 'MlflowGetExperimentResponse',
                apiError: {
                  __typename: 'ApiError',
                  helpUrl: null,
                  code: 'RESOURCE_DOES_NOT_EXIST',
                  message: `No Experiment with id=${experimentId} exists`,
                },
                experiment: null,
              },
            }),
          );
        }
        return res(
          ctx.data({
            mlflowGetExperiment: {
              __typename: 'MlflowGetExperimentResponse',
              apiError: null,
              experiment: {
                __typename: 'MlflowExperiment',
                artifactLocation: null,
                creationTime: null,
                effectiveTraceArchivalRetention: null,
                experimentId,
                lastUpdateTime: null,
                lifecycleStage: 'active',
                name: EXPERIMENT_NAMES.get(experimentId),
                tags: [],
              },
            },
          }),
        );
      }),
    ],
  };
  return backend;
};

let lastLocationSearch = '';
const LocationSpy = () => {
  const { search } = useLocation();
  useEffect(() => {
    lastLocationSearch = search;
  }, [search]);
  return null;
};

/** The query string of the current URL, as of the last render. */
export const getLastLocationSearch = () => lastLocationSearch;

/** Renders the element at `path`, beside an experiment Traces page at `/experiments/:experimentId/traces`. */
export const renderWithTracesProviders = (
  element: React.ReactElement,
  { path, initialUrl }: { path: string; initialUrl: string },
) => {
  lastLocationSearch = '';
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <TestApolloProvider disableCache>
      <QueryClientProvider client={queryClient}>
        <IntlProvider locale="en">
          <DesignSystemProvider>
            <TestRouter
              routes={[
                testRoute(
                  <>
                    <LocationSpy />
                    {element}
                  </>,
                  path,
                ),
                testRoute(
                  <>
                    <LocationSpy />
                    <div data-testid="experiment-traces-page" />
                  </>,
                  '/experiments/:experimentId/traces',
                ),
              ]}
              initialEntries={[initialUrl]}
            />
          </DesignSystemProvider>
        </IntlProvider>
      </QueryClientProvider>
    </TestApolloProvider>,
  );
};

export const findTraceRow = (traceId: string) =>
  screen.findByLabelText(`Open trace ${traceId} — input`, { selector: 'a' });
export const queryTraceRow = (traceId: string) =>
  screen.queryByLabelText(`Open trace ${traceId} — input`, { selector: 'a' });
