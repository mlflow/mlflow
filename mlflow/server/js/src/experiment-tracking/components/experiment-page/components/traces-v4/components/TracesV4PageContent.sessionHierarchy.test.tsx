import { expect, jest, test } from '@jest/globals';
import { fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent, { PointerEventsCheckLevel } from '@testing-library/user-event';
import { makeSessionTrace } from '@databricks/web-shared/traces-table/test-utils/mockTraces';
import { env, renderPage, state, URL } from '../test-utils/tracesV4PageContentTestBed';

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
