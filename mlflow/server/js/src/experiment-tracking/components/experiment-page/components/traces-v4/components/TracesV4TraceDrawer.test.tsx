import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import { useSearchParams } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { rest } from 'msw';
import { setupServer } from '@mlflow/mlflow/src/common/utils/setup-msw';
import { setupTestRouter } from '@mlflow/mlflow/src/common/utils/RoutingTestUtils';
import type { ModelTraceSpan, ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { TracesV4TraceDrawer } from './TracesV4TraceDrawer';
import { getDrawerTraceQueryKey } from '../hooks/useGetTrace';
import type { QueryClient } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { renderTracesV4Page } from '../test-utils/renderTracesV4Page';
import { makeTaggedTrace, makeTrace } from '../test-utils/mockTraces';

const EXPERIMENT_ID = 'exp-1';
const PATH = '/ml/experiments/:experimentId/traces';
const URL = '/ml/experiments/exp-1/traces';

// OSS's `getTrace` (via `useGetTrace`) reads the `mlflow.trace.spansLocation` tag to decide which
// endpoint to use. When it's set to 'TRACKING_STORE', it uses the V3 endpoint; otherwise it falls
// through to the artifact route (which the test doesn't mock → drawer times out).
const TRACE_INFO_V3_ENDPOINT = '/ajax-api/3.0/mlflow/traces/:traceId';

interface ServerState {
  /** Server-side tag state for the open trace; the V3 info fetch reads it. */
  trace: ModelTraceInfoV3;
  spans?: ModelTraceSpan[];
}

let state: ServerState;

const server = setupServer(
  // OSS's `getTrace` uses V3 endpoint when the trace info carries the `mlflow.trace.spansLocation`
  // tag set to `TRACKING_STORE`. This endpoint returns { trace: { trace_info, spans } }.
  rest.get(TRACE_INFO_V3_ENDPOINT, (_req, res, ctx) =>
    res(ctx.json({ trace: { trace_info: state.trace, spans: state.spans ?? [] } })),
  ),
);

const { history } = setupTestRouter();

// On-page trace the drawer navigates within (also the source of the row's `ModelTraceInfoV3`). The
// `makeTaggedTrace` helper adds the `mlflow.trace.spansLocation: TRACKING_STORE` tag so the drawer's
// getTrace takes the V3 path.
const ON_PAGE_TRACE = makeTaggedTrace('tr-000', { env: 'prod' });
const ON_PAGE_LONG_ID = 'trace:/cat.sch/tr-000';

beforeAll(() => {
  process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'] = 'true';
});

beforeEach(() => {
  // Fresh trace per test (makeTaggedTrace returns a new object) so tests don't leak into each other.
  state = { trace: makeTaggedTrace('tr-000', { env: 'prod' }) };
});

afterEach(() => {
  jest.clearAllMocks();
});

afterAll(() => {
  delete process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'];
});

const noop = () => {};
const LocationSpy = () => {
  const [params] = useSearchParams();
  return <output data-testid="drawer-query">{params.toString()}</output>;
};

// The drawer body mounts the heavy shared `ModelTraceExplorer`; the first test to render it pays a
// cold module-load cost (the whole tree sits behind a page-loading Suspense fallback) that can exceed
// the default 1s `findBy` timeout. Give the dialog lookup extra headroom so results don't depend on
// which test runs first.
const findDrawer = () => screen.findByRole('dialog', {}, { timeout: 10000 });

const renderDrawer = ({
  traceId,
  initialUrl = URL,
  trace = ON_PAGE_TRACE,
  queryClient,
}: {
  traceId?: string;
  initialUrl?: string;
  trace?: ModelTraceInfoV3;
  queryClient?: QueryClient;
}) =>
  renderTracesV4Page({
    initialUrl,
    queryClient,
    routes: [
      {
        path: PATH,
        element: (
          <>
            <LocationSpy />
            <TracesV4TraceDrawer
              traceId={traceId}
              onClose={noop}
              experimentId={EXPERIMENT_ID}
              traces={[trace]}
              onSelectTrace={noop}
            />
          </>
        ),
      },
    ],
    history,
    experimentId: EXPERIMENT_ID,
  });

describe('TracesV4TraceDrawer', () => {
  test('shows row previews while spans load and replaces them with the span explorer', async () => {
    let releaseTrace = noop;
    const pendingTrace = new Promise<void>((resolve) => {
      releaseTrace = resolve;
    });
    server.use(
      rest.get(TRACE_INFO_V3_ENDPOINT, async (_req, res, ctx) => {
        await pendingTrace;
        return res(
          ctx.json({
            trace: {
              trace_info: state.trace,
              spans: [
                {
                  name: 'loaded root span',
                  context: { span_id: 'root', trace_id: ON_PAGE_TRACE.trace_id },
                  parent_id: null,
                  start_time: 0,
                  end_time: 10_000_000,
                  status: { status_code: 1, description: 'OK' },
                  attributes: {},
                  events: [],
                },
              ],
            },
          }),
        );
      }),
    );

    renderDrawer({ traceId: ON_PAGE_LONG_ID });
    try {
      const drawer = within(await findDrawer());
      expect(drawer.getByText('Input preview')).toBeVisible();
      expect(drawer.getByText('request for tr-000')).toBeVisible();
      expect(drawer.getByText('Output preview')).toBeVisible();
      expect(drawer.getByText('response for tr-000')).toBeVisible();
      expect(drawer.queryByTestId('timeline-tree-node-root')).not.toBeInTheDocument();
    } finally {
      releaseTrace();
    }

    const drawer = within(await findDrawer());
    expect(await drawer.findByTestId('timeline-tree-node-root')).toBeVisible();
    expect(drawer.queryByText('Output preview')).not.toBeInTheDocument();
  });

  test('waits for fresh data when reopening an invalidated trace', async () => {
    const root: ModelTraceSpan = {
      name: 'cached root',
      context: { span_id: 'root', trace_id: ON_PAGE_TRACE.trace_id },
      parent_id: null,
      start_time: 0,
      end_time: 10_000_000,
      status: { status_code: 1, description: 'OK' },
      attributes: {},
      events: [],
    };
    state.spans = [root];
    const { queryClient, unmount } = renderDrawer({ traceId: ON_PAGE_LONG_ID });
    expect(await within(await findDrawer()).findByTestId('timeline-tree-node-root')).toBeVisible();

    let releaseTrace = noop;
    const pendingTrace = new Promise<void>((resolve) => {
      releaseTrace = resolve;
    });
    server.use(
      rest.get(TRACE_INFO_V3_ENDPOINT, async (_req, res, ctx) => {
        await pendingTrace;
        return res(ctx.json({ trace: { trace_info: state.trace, spans: [{ ...root, name: 'fresh root' }] } }));
      }),
    );
    const queryKey = getDrawerTraceQueryKey(ON_PAGE_LONG_ID);
    void queryClient.invalidateQueries({ queryKey, exact: true });
    unmount();

    renderDrawer({ traceId: ON_PAGE_LONG_ID, queryClient });
    const drawer = within(await findDrawer());
    try {
      expect(drawer.getByText('Input preview')).toBeVisible();
      expect(drawer.queryByTestId('timeline-tree-node-root')).not.toBeInTheDocument();
    } finally {
      releaseTrace();
    }
    const span = await drawer.findByTestId('timeline-tree-node-root', {}, { timeout: 10000 });
    expect(span).toHaveTextContent('fresh root');

    await queryClient.invalidateQueries({ queryKey, exact: true, refetchType: 'none' });
    expect(drawer.getByTestId('timeline-tree-node-root')).toBeVisible();
  }, 30000);

  async function expectPrioritizedSpan(validLink: boolean) {
    const rootSpan = {
      trace_id: ON_PAGE_TRACE.trace_id,
      trace_state: '',
      span_id: '0000000000000001',
      parent_span_id: null,
      name: 'outline root',
      start_time_unix_nano: '1000000',
      end_time_unix_nano: '10000000',
      status: { code: 'STATUS_CODE_OK' as const },
      attributes: {},
    };
    const childSpan = {
      ...rootSpan,
      span_id: '0000000000000002',
      parent_span_id: rootSpan.span_id,
      name: 'outline child',
    };
    let releaseTrace = noop;
    let releaseBackground = noop;
    const contentRequests: string[][] = [];
    const fullTraceRequest = jest.fn();
    const pendingTrace = new Promise<void>((resolve) => {
      releaseTrace = resolve;
    });
    const pendingBackground = new Promise<void>((resolve) => {
      releaseBackground = resolve;
    });
    server.use(
      rest.get('/ajax-api/3.0/mlflow/traces/get', (_req, res, ctx) => {
        fullTraceRequest();
        return res(ctx.json({ trace: { trace_info: state.trace, spans: [rootSpan, childSpan] } }));
      }),
      rest.get('/ajax-api/3.0/mlflow/get-trace-artifact', async (req, res, ctx) => {
        if (req.url.searchParams.get('span_projection') === 'outline') {
          return res(ctx.json({ span_outline: [rootSpan, childSpan] }));
        }
        const ids = req.url.searchParams.getAll('span_id');
        contentRequests.push(ids);
        await (contentRequests.length === 1 ? pendingTrace : pendingBackground);
        return res(
          ctx.json({
            spans: [rootSpan, childSpan]
              .filter(({ span_id }) => ids.includes(span_id))
              .map((span) => ({
                ...span,
                attributes: { 'mlflow.spanOutputs': '"hydrated span response"' },
              })),
          }),
        );
      }),
    );
    renderDrawer({
      traceId: ON_PAGE_LONG_ID,
      initialUrl: `${URL}?traceId=${ON_PAGE_LONG_ID}&spanId=${validLink ? childSpan.span_id : 'ffffffffffffffff'}`,
      trace: { ...ON_PAGE_TRACE, trace_metadata: { 'mlflow.trace.sizeBytes': '2000000' } },
    });
    try {
      const drawer = within(await findDrawer());
      const prioritizedSpan = validLink ? childSpan : rootSpan;
      await waitFor(() => expect(contentRequests[0]).toEqual([prioritizedSpan.span_id]), { timeout: 10000 });
      expect(await drawer.findByText('Loading span details…', {}, { timeout: 10000 })).toBeVisible();
      expect(drawer.queryByText('hydrated span response', { exact: false })).not.toBeInTheDocument();
      releaseTrace();
      expect(await drawer.findByText('hydrated span response', { exact: false }, { timeout: 10000 })).toBeVisible();
      expect(drawer.queryByText('Loading span details…')).not.toBeInTheDocument();
      expect(fullTraceRequest).not.toHaveBeenCalled();
    } finally {
      releaseTrace();
      releaseBackground();
    }
  }

  test('loads the linked span before other span content', () => expectPrioritizedSpan(true), 30000);

  test('loads the root span first for an unknown span link', () => expectPrioritizedSpan(false), 30000);

  test('navigates past duplicate trace IDs in both directions', async () => {
    const nextTrace = makeTaggedTrace('tr-001', {});
    const traces = [ON_PAGE_TRACE, ON_PAGE_TRACE, nextTrace, nextTrace];
    server.use(
      rest.get(TRACE_INFO_V3_ENDPOINT, (req, res, ctx) =>
        res(
          ctx.json({
            trace: { trace_info: traces.find((trace) => trace.trace_id === req.params['traceId']), spans: [] },
          }),
        ),
      ),
    );
    const NavigatingDrawer = () => {
      const [params, setParams] = useSearchParams();
      return (
        <TracesV4TraceDrawer
          traceId={params.get('traceId') ?? ON_PAGE_LONG_ID}
          onClose={noop}
          experimentId={EXPERIMENT_ID}
          traces={traces}
          onSelectTrace={(traceId) => setParams({ traceId })}
        />
      );
    };
    renderTracesV4Page({
      initialUrl: URL,
      routes: [{ path: PATH, element: <NavigatingDrawer /> }],
      history,
      experimentId: EXPERIMENT_ID,
    });
    await findDrawer();
    fireEvent.click(screen.getByRole('button', { name: 'Next trace' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Next trace' })).toBeDisabled());
    fireEvent.click(screen.getByRole('button', { name: 'Previous trace' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Previous trace' })).toBeDisabled());
    expect(screen.getByRole('button', { name: 'Next trace' })).toBeEnabled();
  });

  test('embeddings without a span callback retain read-only span URLs', async () => {
    state.spans = ['root', 'child'].map((name, index) => ({
      name,
      context: { span_id: name, trace_id: ON_PAGE_TRACE.trace_id },
      parent_id: index ? 'root' : null,
      start_time: index * 1_000_000,
      end_time: 10_000_000,
      status: { status_code: 1, description: 'OK' },
      attributes: {
        'mlflow.spanType': JSON.stringify('CHAIN'),
        'mlflow.spanOutputs': JSON.stringify(`${name}-only-output`),
      },
      events: [],
    }));
    renderDrawer({ traceId: ON_PAGE_LONG_ID, initialUrl: `${URL}?traceId=${ON_PAGE_LONG_ID}&spanId=child` });
    const drawer = await findDrawer();
    await within(drawer).findByText('child-only-output', { exact: false }, { timeout: 10000 });
    fireEvent.click(within(drawer).getByTestId('timeline-tree-node-root'));
    expect(await within(drawer).findByText('root-only-output', { exact: false })).toBeVisible();
    expect(new URLSearchParams(screen.getByTestId('drawer-query').textContent ?? '').get('spanId')).toBe('child');
  }, 15000);
  test.each([
    { name: 'selects the linked child', spanId: 'child', expectedSpan: 'child' },
    { name: 'falls back to root for an unknown span', spanId: 'missing-span', expectedSpan: 'root' },
    { name: 'defaults to root without a span parameter', spanId: undefined, expectedSpan: 'root' },
  ])('$name in a trace drawer deep link', async ({ spanId, expectedSpan }) => {
    state.spans = ['root', 'child'].map((name, index) => ({
      name,
      context: { span_id: name, trace_id: ON_PAGE_TRACE.trace_id },
      parent_id: index === 0 ? null : 'root',
      start_time: index * 1_000_000,
      end_time: 10_000_000,
      status: { status_code: 1, description: 'OK' },
      attributes: {
        'mlflow.spanType': JSON.stringify('CHAIN'),
        'mlflow.spanOutputs': JSON.stringify(`${name}-only-output`),
      },
      events: [],
    }));
    renderDrawer({
      traceId: ON_PAGE_LONG_ID,
      initialUrl: `${URL}?traceId=${ON_PAGE_LONG_ID}${spanId ? `&spanId=${spanId}` : ''}`,
    });

    const drawer = await findDrawer();
    expect(
      await within(drawer).findByText(`${expectedSpan}-only-output`, { exact: false }, { timeout: 10000 }),
    ).toBeVisible();
    const otherSpan = expectedSpan === 'child' ? 'root' : 'child';
    expect(within(drawer).queryByText(`${otherSpan}-only-output`, { exact: false })).not.toBeInTheDocument();
  });

  test('opens the redesigned explorer drawer with the trace body for a selected trace', async () => {
    renderDrawer({ traceId: ON_PAGE_LONG_ID });

    const drawer = await findDrawer();
    // The redesigned (v2) header titles the drawer "Trace" and shows the id as a copyable tag (the
    // `tr-` prefix stripped, truncated to 8 chars) — there is no inline tag-edit affordance.
    expect(await within(drawer).findByRole('button', { name: '000' })).toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Edit' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Add tags' })).not.toBeInTheDocument();
  });

  test('does not render the drawer at all when no trace is selected', () => {
    renderDrawer({ traceId: undefined });
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Edit' })).not.toBeInTheDocument();
  });

  test('opens a deep-linked trace whose row is not on the current page', async () => {
    // A deep link whose row isn't on the page carries no `ModelTraceInfoV3` from the row; the drawer
    // still resolves and renders its body via the fetched trace info.
    const { trace_location, ...infoWithoutLocation } = makeTrace('not-on-page');
    server.use(
      rest.get(TRACE_INFO_V3_ENDPOINT, (_req, res, ctx) =>
        res(ctx.json({ trace: { trace_info: infoWithoutLocation, spans: [] } })),
      ),
    );
    renderDrawer({ traceId: 'trace:/cat.sch/not-on-page' });

    const drawer = await screen.findByRole('dialog', {}, { timeout: 10000 });
    // The redesigned header never surfaces inline tag editing regardless of how the trace resolved.
    expect(within(drawer).queryByRole('button', { name: 'Edit' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('button', { name: 'Add tags' })).not.toBeInTheDocument();
    // The full ModelTraceExplorer render is slow under parallel jsdom load; per-test timeout avoids
    // the lint-forbidden global jest.setTimeout.
  }, 15000);
});
