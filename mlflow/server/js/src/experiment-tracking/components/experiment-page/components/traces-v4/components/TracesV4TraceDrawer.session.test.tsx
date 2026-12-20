import { afterAll, afterEach, beforeAll, describe, expect, jest, test } from '@jest/globals';
import { screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';
import { setupServer } from '@mlflow/mlflow/src/common/utils/setup-msw';
import { setupTestRouter } from '@mlflow/mlflow/src/common/utils/RoutingTestUtils';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { TracesV4TraceDrawer, type TracesV4TraceDrawerSession } from './TracesV4TraceDrawer';
import { renderTracesV4Page } from '../test-utils/renderTracesV4Page';
import { makeTrace } from '../test-utils/mockTraces';

const EXPERIMENT_ID = 'exp-1';
const PATH = '/ml/experiments/:experimentId/traces';
const URL = '/ml/experiments/exp-1/traces';
const SESSION_ID = 'session-abc';

// Experiment traces whose spans live in the tracking store, so the drawer reads them from the V3 API.
const makeTurn = (id: string, requestTime: string): ModelTraceInfoV3 =>
  makeTrace(id, {
    trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: EXPERIMENT_ID } },
    request_time: requestTime,
    tags: { 'mlflow.trace.spansLocation': 'TRACKING_STORE' },
    trace_metadata: { 'mlflow.trace.session': SESSION_ID },
  });
const TURNS = [makeTurn('tr-turn-2', '2025-01-01T00:01:00.000Z'), makeTurn('tr-turn-1', '2025-01-01T00:00:00.000Z')];

const OLDER_TURN = makeTurn('tr-older', '2024-11-25T12:00:00.000Z');
const NEWER_TURN = makeTurn('tr-newer', '2025-02-07T12:00:00.000Z');
const ALL_TURNS = [...TURNS, OLDER_TURN];
let sessionTurns = ALL_TURNS;
const searchFilters: string[] = [];
const server = setupServer(
  rest.post('/ajax-api/3.0/mlflow/traces/search', async (req, res, ctx) => {
    const { filter, max_results } = (await req.json()) as { filter: string; max_results: number };
    searchFilters.push(filter);
    const start = Number(filter.match(/timestamp_ms >= (-?\d+)/)?.[1] ?? -Infinity);
    const end = Number(filter.match(/timestamp_ms < (-?\d+)/)?.[1] ?? Infinity);
    return res(
      ctx.json({
        traces: sessionTurns
          .filter(({ request_time }) => Date.parse(request_time) >= start && Date.parse(request_time) < end)
          .slice(0, max_results),
      }),
    );
  }),
  rest.get('/ajax-api/3.0/mlflow/traces/get', (req, res, ctx) => {
    const traceInfo = sessionTurns.find((turn) => turn.trace_id === req.url.searchParams.get('trace_id'));
    return res(ctx.json({ trace: { trace_info: traceInfo, spans: [] } }));
  }),
);

const { history } = setupTestRouter();

beforeAll(() => {
  process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'] = 'true';
  // jsdom has no element scrolling; the drawer scrolls the selected turn into view.
  Element.prototype.scrollTo = jest.fn() as unknown as Element['scrollTo'];
  server.listen();
});

afterEach(() => {
  server.resetHandlers();
  jest.clearAllMocks();
  searchFilters.length = 0;
  sessionTurns = ALL_TURNS;
});

afterAll(() => {
  delete process.env['MLFLOW_USE_ABSOLUTE_AJAX_URLS'];
  server.close();
});

const makeSession = (over: Partial<TracesV4TraceDrawerSession> = {}): TracesV4TraceDrawerSession => ({
  sessionId: SESSION_ID,
  viewMode: 'session',
  onViewTrace: jest.fn(),
  onBackToSession: jest.fn(),
  ...over,
});

const renderDrawer = ({
  traceId,
  session,
  traces = TURNS,
}: {
  traceId?: string;
  session: TracesV4TraceDrawerSession;
  traces?: ModelTraceInfoV3[];
}) =>
  renderTracesV4Page({
    initialUrl: URL,
    routes: [
      {
        path: PATH,
        element: (
          <TracesV4TraceDrawer
            traceId={traceId}
            onClose={jest.fn()}
            experimentId={EXPERIMENT_ID}
            traces={traces}
            onSelectTrace={jest.fn()}
            session={session}
          />
        ),
      },
    ],
    history,
    experimentId: EXPERIMENT_ID,
  });

describe('TracesV4TraceDrawer sessions', () => {
  test('shows the session conversation, its turns in order, and opens a turn’s full trace', async () => {
    sessionTurns = TURNS;
    const session = makeSession();
    renderDrawer({ traceId: 'tr-turn-1', session });

    expect(await screen.findByRole('dialog', {}, { timeout: 10000 })).toBeInTheDocument();
    expect(screen.getByText('Session')).toBeInTheDocument();
    expect(await screen.findByText('2 turns', {}, { timeout: 10000 })).toBeInTheDocument();
    expect(searchFilters[0]).toContain(SESSION_ID);
    expect(screen.queryByRole('button', { name: 'Load older' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Load newer' })).not.toBeInTheDocument();

    // One "View full trace" action per turn, oldest first.
    const viewTraceButtons = await screen.findAllByRole('button', { name: 'View full trace' });
    expect(viewTraceButtons).toHaveLength(2);
    await userEvent.click(viewTraceButtons[0]);
    expect(session.onViewTrace).toHaveBeenLastCalledWith('tr-turn-1');
    await userEvent.click(viewTraceButtons[1]);
    expect(session.onViewTrace).toHaveBeenLastCalledWith('tr-turn-2');
  });

  test('waits for a deep-linked trace before searching for session turns', async () => {
    sessionTurns = TURNS;
    let releaseTrace!: () => void;
    const pendingTrace = new Promise<void>((resolve) => {
      releaseTrace = resolve;
    });
    const requestTrace = jest.fn();
    server.use(
      rest.get('/ajax-api/3.0/mlflow/traces/tr-turn-1', async (_req, res, ctx) => {
        requestTrace();
        await pendingTrace;
        return res(ctx.json({ trace: { trace_info: TURNS[1] } }));
      }),
      rest.get('/ajax-api/3.0/mlflow/get-trace-artifact', (_req, res, ctx) => res(ctx.json({ spans: [] }))),
    );
    renderDrawer({ traceId: 'tr-turn-1', session: makeSession(), traces: [] });
    await waitFor(() => expect(requestTrace).toHaveBeenCalled());
    expect(searchFilters).toHaveLength(0);
    expect(screen.queryByText('No conversation turns found in this session.')).not.toBeInTheDocument();

    releaseTrace();
    expect(await screen.findByText('2 turns')).toBeInTheDocument();
    expect(searchFilters[0]).toContain(`timestamp_ms < ${Date.parse(TURNS[1].request_time) + 1}`);
  });

  test('searches the remaining history when looking for older turns', async () => {
    const session = makeSession();
    renderDrawer({ traceId: 'tr-turn-1', session });

    expect(await screen.findByText('2 turns loaded', {}, { timeout: 10000 })).toBeInTheDocument();
    expect(screen.getByText('Metrics for loaded turns')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Load newer' })).not.toBeInTheDocument();
    expect(searchFilters).toContain(
      `request_metadata."mlflow.trace.session" = '${SESSION_ID}' AND attributes.timestamp_ms >= ${Date.parse('2024-12-02')} AND attributes.timestamp_ms < ${Date.parse('2025-01-01') + 1}`,
    );
    await userEvent.click(await screen.findByRole('button', { name: 'Load older' }));
    expect(await screen.findByText('3 turns')).toBeInTheDocument();
    expect(screen.queryByText('Metrics for loaded turns')).not.toBeInTheDocument();
    const viewTraceButtons = await screen.findAllByRole('button', { name: 'View full trace' });
    await userEvent.click(viewTraceButtons[0]);
    expect(session.onViewTrace).toHaveBeenLastCalledWith('tr-older');
  });

  test.each([
    ['Previous trace', 'tr-turn-1', OLDER_TURN],
    ['Next trace', 'tr-turn-2', NEWER_TURN],
  ] as const)('%s loads and opens the nearest turn beyond the initial window', async (buttonName, traceId, turn) => {
    sessionTurns = [...TURNS, turn];
    const session = makeSession({ viewMode: 'trace' });
    renderDrawer({ traceId, session });

    const arrow = await screen.findByRole('button', { name: buttonName }, { timeout: 10000 });
    await waitFor(() => expect(arrow).toBeEnabled(), { timeout: 10000 });
    await userEvent.click(arrow);
    await waitFor(() => expect(session.onViewTrace).toHaveBeenCalledWith(turn.trace_id));
  });

  test('moves between sessions with the drawer arrows', async () => {
    const session = makeSession({ onNextSession: jest.fn() });
    renderDrawer({ traceId: 'tr-turn-1', session });

    await screen.findByRole('dialog', {}, { timeout: 10000 });
    expect(screen.getByRole('button', { name: /previous/i })).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: /next/i }));
    expect(session.onNextSession).toHaveBeenCalled();
  });

  test('shows a trace from the session with a way back to the conversation', async () => {
    const session = makeSession({ viewMode: 'trace' });
    renderDrawer({ traceId: 'tr-turn-1', session });

    expect(await screen.findByText('Trace from session', {}, { timeout: 10000 })).toBeInTheDocument();
    await userEvent.click(screen.getByRole('link', { name: 'Back to session' }));
    expect(session.onBackToSession).toHaveBeenCalled();
  });
});
