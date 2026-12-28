import { expect, jest, test } from '@jest/globals';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { rest } from 'msw';
import { getServerInfoUrl } from '@mlflow/mlflow/src/experiment-tracking/hooks/useServerInfo';
import { makeSessionTrace } from '@databricks/web-shared/traces-table/test-utils/mockTraces';
import {
  env,
  renderPage,
  SEARCH_ENDPOINT,
  type SearchCall,
  server,
  state,
  URL,
} from '../test-utils/tracesV4PageContentTestBed';

jest.mock('@mlflow/mlflow/src/experiment-tracking/hooks/useExperimentQuery', () => ({
  useGetExperimentQuery: () => ({ data: { tags: [] }, refetch: () => Promise.resolve({}) }),
}));

test('restricts grouped sessions to the chosen level and persists it in the URL', async () => {
  const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
  const sessionHierarchy = JSON.stringify({
    version: 1,
    levels: [{ name: 'Trip' }, { name: 'Topic' }, { name: 'Turn' }],
  });
  state.pages = {
    '': { traces: [makeSessionTrace('turn-1', '["coast","booking","first","request"]')] },
  };
  renderPage({ initialUrl: `${URL}?groupBy=session`, sessionHierarchy });

  await user.click(await screen.findByRole('button', { name: 'Expand session Trip: coast' }));
  await user.click(screen.getByRole('button', { name: 'Expand session Topic: booking' }));
  expect(screen.getByRole('button', { name: 'Expand session Turn: first' })).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Session level: Turn' }));
  fireEvent.click(await screen.findByRole('menuitemradio', { name: 'Trip' }));
  expect(screen.getByRole('button', { name: 'Session level: Trip' })).toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Expand session Topic: booking' })).not.toBeInTheDocument();
  expect(new URLSearchParams(env.lastSearch).get('sessionLevel')).toBe('1');
});

test('opens a hierarchy group with a shareable URL and a bounded group search', async () => {
  const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
  const sessionHierarchy = JSON.stringify({
    version: 1,
    levels: [{ name: 'Trip' }, { name: 'Topic' }, { name: 'Turn' }],
  });
  state.pages = {
    '': { traces: [makeSessionTrace('turn-1', '["coast","booking","first","request"]')] },
  };
  renderPage({ initialUrl: `${URL}?groupBy=session`, sessionHierarchy });

  await user.click(await screen.findByRole('button', { name: 'Trip: coast' }));
  expect(new URLSearchParams(env.lastSearch).get('traceDrawerHierarchyDepth')).toBe('1');
  await waitFor(() => {
    expect(state.searchCalls).toEqual(
      expect.arrayContaining([expect.objectContaining({ filter: expect.stringMatching(/RLIKE.*timestamp_ms/) })]),
    );
  });
});

test.each([false, undefined])(
  'loads only matching session turns when SQLite disables regex (server capability %s)',
  async (supported) => {
    // jsdom does not implement scrolling to the selected turn.
    Element.prototype.scrollTo = jest.fn() as unknown as Element['scrollTo'];
    const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
    const sessionHierarchy = JSON.stringify({
      version: 1,
      levels: [{ name: 'Trip' }, { name: 'Topic' }, { name: 'Turn' }],
    });
    const traces = [
      makeSessionTrace('turn-1', '["coast","booking","first"]'),
      makeSessionTrace('other', '["mountain","hike","first"]'),
      makeSessionTrace('turn-2', '["coast","dining","second"]'),
    ].map((turn) => ({
      ...turn,
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } },
      tags: { 'mlflow.trace.spansLocation': 'TRACKING_STORE' },
    }));
    server.use(
      rest.get('/ajax-api/3.0/mlflow/traces/get', (req, res, ctx) => {
        const traceInfo = traces.find((turn) => turn.trace_id === req.url.searchParams.get('trace_id'));
        return res(ctx.json({ trace: { trace_info: traceInfo, spans: [] } }));
      }),
      rest.get(getServerInfoUrl(), (_req, res, ctx) => res(ctx.json({ trace_search_regex_supported: supported }))),
      rest.post(SEARCH_ENDPOINT, async (req, res, ctx) => {
        const body = (await req.json()) as SearchCall;
        state.searchCalls.push(body);
        if (body.filter?.includes(' RLIKE ')) {
          return res(
            ctx.status(400),
            ctx.json({
              error_code: 'INVALID_PARAMETER_VALUE',
              message: 'RLIKE operator is not supported on SQLite by default.',
            }),
          );
        }
        const outsideWindow = body.filter?.includes(' LIKE ') && !body.filter.includes('timestamp_ms >=');
        return res(ctx.json({ traces: outsideWindow ? [] : traces }));
      }),
    );
    renderPage({ initialUrl: `${URL}?groupBy=session`, sessionHierarchy });
    await user.click(await screen.findByRole('button', { name: 'Trip: coast' }));
    expect(await screen.findByText(/^2 turns( loaded)?$/)).toBeInTheDocument();
    expect(state.searchCalls.some(({ filter }) => filter?.includes(' LIKE '))).toBe(true);
    expect(state.searchCalls.some(({ filter }) => filter?.includes(' RLIKE '))).toBe(supported === undefined);
  },
);

test('navigates between nested groups in table order when their traces are interleaved', async () => {
  const user = userEvent.setup({ pointerEventsCheck: PointerEventsCheckLevel.Never });
  const sessionHierarchy = JSON.stringify({
    version: 1,
    levels: [{ name: 'Trip' }, { name: 'Topic' }, { name: 'Turn' }],
  });
  const booking = '["coast","booking","1"]';
  state.pages = {
    '': {
      traces: [
        makeSessionTrace('dining', '["coast","dining","1"]'),
        makeSessionTrace('hike', '["mountain","hike","1"]'),
        makeSessionTrace('booking', booking),
      ],
    },
  };
  renderPage({ initialUrl: `${URL}?groupBy=session&sessionLevel=2`, sessionHierarchy });

  await user.click(await screen.findByRole('button', { name: 'Expand session Trip: coast' }));
  await user.click(screen.getByRole('button', { name: 'Topic: dining' }));
  await user.click(await screen.findByRole('button', { name: 'Next trace' }));
  expect(new URLSearchParams(env.lastSearch).get('traceDrawerSessionId')).toBe(booking);
});
