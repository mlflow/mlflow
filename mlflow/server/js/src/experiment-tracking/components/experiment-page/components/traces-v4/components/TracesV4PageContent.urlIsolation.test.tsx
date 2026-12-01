import { afterEach, describe, expect, jest, test } from '@jest/globals';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import { rest } from 'msw';
import { useNavigate, useSearchParams } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import type { ModelTraceSpan } from '@databricks/web-shared/model-trace-explorer';
import { TracesV4PageContent } from './TracesV4PageContent';
import { renderTracesV4Page } from '../test-utils/renderTracesV4Page';
import { EXPERIMENT_ID, URL, history, findTraceRow, state, server } from '../test-utils/tracesV4PageContentTestBed';
import { makeTaggedTrace } from '../test-utils/mockTraces';

const Navigation = () => {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  return (
    <>
      <output data-testid="selected-span">{params.get('spanId')}</output>
      <output data-testid="query">{params.toString()}</output>
      <button onClick={() => navigate(-1)}>Back</button>
      <button onClick={() => navigate(1)}>Forward</button>
      <button
        onClick={() =>
          setParams((current) => {
            current.set('traceId', 'trace:/cat.sch/tr-000');
            current.set('spanId', 'child');
            return current;
          })
        }
      >
        Open linked child
      </button>
      <button
        onClick={() =>
          setParams(
            (current) => {
              current.set('latest', 'preserved');
              return current;
            },
            { replace: true },
          )
        }
      >
        Update latest parameter
      </button>
    </>
  );
};

const mountPage = (initialUrl = URL) =>
  renderTracesV4Page({
    initialUrl,
    routes: [
      {
        path: '*',
        element: (
          <>
            <Navigation />
            <TracesV4PageContent experimentId={EXPERIMENT_ID} />
          </>
        ),
      },
    ],
    history,
    dataRouter: true,
  });

afterEach(() => {
  jest.restoreAllMocks();
  server.resetHandlers();
});

describe('trace URL subscriptions', () => {
  test('experiment drawer span clicks replace the URL and preserve table parameters through history', async () => {
    const trace = makeTaggedTrace('tr-000', { env: 'prod' });
    state.pages = { '': { traces: [trace] } };
    const spans: ModelTraceSpan[] = ['root', 'child'].map((name, index) => ({
      name,
      context: { span_id: name, trace_id: trace.trace_id },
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
    server.use(
      rest.get('/ajax-api/3.0/mlflow/traces/:traceId', (_req, res, ctx) =>
        res(ctx.json({ trace: { trace_info: trace, spans } })),
      ),
    );
    mountPage(`${URL}?startTimeLabel=ALL&tag=env%3Dprod&filters=%5B%5D`);
    await findTraceRow('tr-000');
    fireEvent.click(screen.getByText('Open linked child'));
    const drawer = await screen.findByRole('dialog', {}, { timeout: 10000 });
    await within(drawer).findByText('child-only-output', { exact: false }, { timeout: 10000 });
    fireEvent.click(screen.getByText('Update latest parameter'));
    fireEvent.click(within(drawer).getByTestId('timeline-tree-node-root'));
    await waitFor(() => expect(screen.getByTestId('selected-span')).toHaveTextContent('root'));
    const params = new URLSearchParams(screen.getByTestId('query').textContent ?? '');
    expect(params.get('startTimeLabel')).toBe('ALL');
    expect(params.getAll('tag')).toEqual(['env=prod']);
    expect(params.get('filters')).toBe('[]');
    expect(params.get('latest')).toBe('preserved');
    fireEvent.click(screen.getByText('Back', { selector: 'button' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    fireEvent.click(screen.getByText('Forward', { selector: 'button' }));
    await waitFor(() => expect(screen.getByTestId('selected-span')).toHaveTextContent('root'));
    expect(await screen.findByText('root-only-output', { exact: false }, { timeout: 10000 })).toBeVisible();
  }, 15000);
});
