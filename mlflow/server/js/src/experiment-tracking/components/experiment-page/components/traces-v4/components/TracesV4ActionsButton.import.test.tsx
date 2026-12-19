import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { setupTestRouter } from '@mlflow/mlflow/src/common/utils/RoutingTestUtils';
import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { TracesV4ActionsButton } from './TracesV4ActionsButton';
import type { TracesV4TraceActions } from '../hooks/useTracesV4TraceActions';
import { renderTracesV4Page } from '../test-utils/renderTracesV4Page';
import { makeTrace } from '../test-utils/mockTraces';

const EXPERIMENT_ID = 'exp-1';
const { history } = setupTestRouter();

const actions = {
  getTrace: jest.fn(),
  runJudges: { showRunJudgesModal: jest.fn() },
  AddToReviewQueueDropdown: () => null,
  editTags: { showEditTagsModalForTrace: jest.fn(), EditTagsModal: null },
} as unknown as TracesV4TraceActions;

const renderButton = (selected: ModelTraceInfoV3[], onImported?: () => void) =>
  renderTracesV4Page({
    initialUrl: '/ml/experiments/exp-1/traces',
    routes: [
      {
        path: '/ml/experiments/:experimentId/traces',
        element: (
          <TracesV4ActionsButton
            selectionCount={selected.length}
            onDelete={jest.fn()}
            onTrajectoriesImported={onImported}
            experimentId={EXPERIMENT_ID}
            actions={actions}
            selectedTraceInfos={selected}
          />
        ),
      },
    ],
    history,
    experimentId: EXPERIMENT_ID,
  });

const openMenu = () => userEvent.click(screen.getByRole('button', { name: 'Actions for selected traces' }));

const chooseFile = async (name: string, content: string) => {
  const file = new File([content], name);
  // jsdom has no Blob.text(), which the browser provides.
  Object.defineProperty(file, 'text', { value: () => Promise.resolve(content) });
  await userEvent.upload(screen.getByLabelText('Trajectory files'), file);
};

const respond = (status: number, body: unknown) =>
  jest.mocked(global.fetch).mockResolvedValueOnce(new Response(JSON.stringify(body), { status }));

beforeEach(() => {
  jest.mocked(global.fetch).mockReset();
});

describe('TracesV4ActionsButton import', () => {
  test('offers import with no selection and disables the selection actions', async () => {
    renderButton([], jest.fn());

    expect(screen.getByRole('button', { name: 'Actions for selected traces' })).toHaveTextContent(/^Actions$/);
    await openMenu();

    expect(screen.getByRole('menuitem', { name: 'Import trajectories' })).not.toHaveAttribute('aria-disabled', 'true');
    expect(screen.getByRole('menuitem', { name: 'Run scorers' })).toHaveAttribute('aria-disabled', 'true');
    expect(screen.getByRole('menuitem', { name: 'Delete' })).toHaveAttribute('aria-disabled', 'true');
  });

  test('keeps the selection actions enabled when traces are selected', async () => {
    renderButton([makeTrace('tr-000')], jest.fn());

    expect(screen.getByRole('button', { name: 'Actions for selected traces' })).toHaveTextContent('Actions (1)');
    await openMenu();

    expect(screen.getByRole('menuitem', { name: 'Delete' })).not.toHaveAttribute('aria-disabled', 'true');
  });

  test('has no import item without an import handler', async () => {
    renderButton([makeTrace('tr-000')]);
    await openMenu();

    expect(screen.queryByRole('menuitem', { name: 'Import trajectories' })).not.toBeInTheDocument();
  });

  test('imports each file and shows its result, refreshing once a file succeeds', async () => {
    const onImported = jest.fn();
    renderButton([], onImported);
    await openMenu();
    await userEvent.click(screen.getByRole('menuitem', { name: 'Import trajectories' }));

    respond(200, { trace_ids: ['t1', 't2'] });
    await chooseFile('a.atif.jsonl', '{"type":"meta"}');
    await userEvent.click(screen.getByRole('button', { name: 'Import' }));

    expect(await screen.findByText('a.atif.jsonl: 2 traces imported')).toBeInTheDocument();
    expect(onImported).toHaveBeenCalledTimes(1);
    const [url, init] = jest.mocked(global.fetch).mock.calls[0] as [string, RequestInit];
    expect(url).toContain('ajax-api/3.0/mlflow/traces/import-atif');
    expect(JSON.parse(init.body as string)).toEqual({ experiment_id: EXPERIMENT_ID, content: '{"type":"meta"}' });
  });

  test('shows the server error for a file it rejects and does not refresh', async () => {
    const onImported = jest.fn();
    renderButton([], onImported);
    await openMenu();
    await userEvent.click(screen.getByRole('menuitem', { name: 'Import trajectories' }));

    respond(400, { error_code: 'INVALID_PARAMETER_VALUE', message: 'only ATIF-v2.x is supported.' });
    await chooseFile('v1.json', '{}');
    await userEvent.click(screen.getByRole('button', { name: 'Import' }));

    expect(await screen.findByText('v1.json: only ATIF-v2.x is supported.')).toBeInTheDocument();
    expect(onImported).not.toHaveBeenCalled();
  });
});
