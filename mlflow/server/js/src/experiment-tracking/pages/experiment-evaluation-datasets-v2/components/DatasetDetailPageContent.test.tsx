import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { rest } from 'msw';

import { shouldEnableNewEvalRunsUi } from '../../../../common/utils/FeatureUtils';
import { useNavigate } from '../../../../common/utils/RoutingUtils';
import { fetchDatasetTraces } from '../../experiment-evaluation-datasets/hooks/useFetchTraces';
import { RoutePaths } from '../../../routes';
import { setupServer } from '../../../../common/utils/setup-msw';
import type { Dataset } from '../hooks/useDatasetsQueries';
import { renderDatasetsPage } from '../test-utils/renderDatasetsPage';
import { DatasetDetailPageContent } from './DatasetDetailPageContent';

jest.mock('../../../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../../../common/utils/FeatureUtils')>(
    '../../../../common/utils/FeatureUtils',
  ),
  shouldEnableNewEvalRunsUi: jest.fn(() => true),
}));

// The record editor loads monaco, which jest can't resolve; these tests only need the panel around it.
jest.mock('./LazyJsonRecordEditor', () => ({ LazyJsonRecordEditor: () => null }));

jest.mock('../../experiment-evaluation-datasets/hooks/useFetchTraces', () => ({ fetchDatasetTraces: jest.fn() }));
jest.mock('../../../components/SelectTracesModal', () => ({
  SelectTracesModal: ({ onSuccess }: { onSuccess: (traceIds: string[]) => void }) => (
    <button onClick={() => onSuccess(['tr-demo'])}>Import selected trace</button>
  ),
}));

const dataset = { dataset_id: 'ds-1', name: 'Support eval', create_time: '2026-01-01T00:00:00Z' } as Dataset;

const server = setupServer(
  rest.get(/\/ajax-api\/3\.0\/mlflow\/datasets\/ds-1\/records/, (_req, res, ctx) =>
    res(ctx.json({ records: JSON.stringify([{ dataset_record_id: 'r-1', inputs: { question: 'hi' } }]) })),
  ),
  rest.post(/\/ajax-api\/2\.0\/mlflow\/runs\/search$/, (_req, res, ctx) => res(ctx.json({ runs: [] }))),
);

// Stands in for the browser Back button.
const BackButton = () => {
  const navigate = useNavigate();
  return <button onClick={() => navigate(-1)}>Browser back</button>;
};

const renderContent = (initialUrl = '/experiments/exp-1/datasets/ds-1') =>
  renderDatasetsPage({
    initialUrl,
    routes: [
      {
        path: '/experiments/:experimentId/datasets/:datasetId',
        element: (
          <>
            <BackButton />
            <DatasetDetailPageContent experimentId="exp-1" datasetId="ds-1" dataset={dataset} />
          </>
        ),
      },
      {
        path: RoutePaths.experimentPageTabEvaluationRunDetails,
        element: (
          <>
            <BackButton />
            <div>Run details page</div>
          </>
        ),
      },
    ],
    history: {},
  });

describe('DatasetDetailPageContent evaluation runs panel', () => {
  beforeEach(() => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
  });

  test('opens the panel of runs that use the dataset from the toolbar', async () => {
    const user = userEvent.setup();
    renderContent();

    await user.click(await screen.findByRole('button', { name: 'Evaluation Runs' }));

    expect(await screen.findByRole('complementary', { name: 'Evaluation Runs' })).toBeInTheDocument();
    expect(screen.getByText('Runs that use Support eval')).toBeInTheDocument();
    expect(await screen.findByText('No evaluation runs use this dataset yet')).toBeInTheDocument();
  });

  test('restores the panel from the URL', async () => {
    renderContent('/experiments/exp-1/datasets/ds-1?runsPanel=true');

    expect(await screen.findByRole('complementary', { name: 'Evaluation Runs' })).toBeInTheDocument();
  });

  test('reopens the panel on Back after following a run link from it', async () => {
    server.use(
      rest.post(/\/ajax-api\/2\.0\/mlflow\/runs\/search$/, (_req, res, ctx) =>
        res(
          ctx.json({
            runs: [
              {
                info: {
                  experiment_id: 'exp-1',
                  run_uuid: 'run-1',
                  run_name: 'Support quality run',
                  status: 'FINISHED',
                  start_time: 1720000000000,
                },
                data: { metrics: [], params: [], tags: [] },
              },
            ],
          }),
        ),
      ),
    );
    const user = userEvent.setup();
    renderContent();

    await user.click(await screen.findByRole('button', { name: 'Evaluation Runs' }));
    await user.click(await screen.findByRole('link', { name: /Support quality run/ }));
    expect(await screen.findByText('Run details page')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Browser back' }));

    expect(await screen.findByRole('complementary', { name: 'Evaluation Runs' })).toBeInTheDocument();
  });

  test('keeps a new-record draft open when Back restores the panel URL state', async () => {
    const user = userEvent.setup();
    renderContent('/experiments/exp-1/datasets/ds-1?runsPanel=true');
    expect(await screen.findByRole('complementary', { name: 'Evaluation Runs' })).toBeInTheDocument();

    await user.click(await screen.findByRole('button', { name: /Add record/i }));
    await user.click(screen.getByRole('menuitem', { name: 'Manually' }));
    expect(await screen.findByRole('complementary', { name: 'New dataset record' })).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Browser back' }));

    expect(screen.getByRole('complementary', { name: 'New dataset record' })).toBeInTheDocument();
    expect(screen.queryByRole('complementary', { name: 'Evaluation Runs' })).not.toBeInTheDocument();
  });

  test('flag off: shows no panel button and ignores the panel URL state', async () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
    renderContent('/experiments/exp-1/datasets/ds-1?runsPanel=true');

    expect(await screen.findByRole('button', { name: /Add record/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Evaluation Runs' })).not.toBeInTheDocument();
    expect(screen.queryByRole('complementary', { name: 'Evaluation Runs' })).not.toBeInTheDocument();
  });
});

test('shows record selection actions below the table, clears rows, and confirms deletion', async () => {
  let deletedIds: string[] = [];
  server.use(
    rest.delete(/\/ajax-api\/3\.0\/mlflow\/datasets\/ds-1\/records$/, async (req, res, ctx) => {
      const body = await req.json<{ dataset_record_ids: string[] }>();
      deletedIds = body.dataset_record_ids;
      return res(ctx.json({}));
    }),
  );
  const user = userEvent.setup();
  renderContent();

  const row = await screen.findByRole('checkbox', { name: 'Select record r-1' });
  expect(screen.queryByRole('region', { name: 'Selected records' })).not.toBeInTheDocument();
  await user.click(row);
  const bar = screen.getByRole('region', { name: 'Selected records' });
  expect(within(bar).getByText('1 record selected')).toBeInTheDocument();
  await user.click(within(bar).getByRole('button', { name: 'Clear selection' }));
  expect(row).not.toBeChecked();
  expect(bar).not.toBeInTheDocument();

  await user.click(row);
  const selectedRecords = screen.getByRole('region', { name: 'Selected records' });
  await user.click(within(selectedRecords).getByRole('button', { name: 'Delete' }));
  const confirmation = screen.getByRole('dialog', { name: 'Delete records' });
  expect(within(confirmation).getByText(/delete 1 record/)).toBeInTheDocument();
  await user.click(within(confirmation).getByRole('button', { name: 'Delete' }));
  await waitFor(() => expect(deletedIds).toEqual(['r-1']));
  await waitFor(() => expect(selectedRecords).not.toBeInTheDocument());
});

test('adds a trace to an empty dataset and refreshes the records table', async () => {
  let records: unknown[] = [];
  let savedRecords: unknown[] = [];
  jest.mocked(fetchDatasetTraces).mockResolvedValueOnce([
    {
      info: { request_id: 'tr-demo' },
      data: { spans: [{ inputs: { question: 'From a trace' } }] },
    } as Awaited<ReturnType<typeof fetchDatasetTraces>>[number],
  ]);
  server.use(
    rest.get(/\/ajax-api\/3\.0\/mlflow\/datasets\/ds-1\/records/, (_req, res, ctx) =>
      res(ctx.json({ records: JSON.stringify(records) })),
    ),
    rest.post(/\/ajax-api\/3\.0\/mlflow\/datasets\/ds-1\/records$/, async (req, res, ctx) => {
      const body = await req.json<{ records: string }>();
      savedRecords = JSON.parse(body.records);
      records = [{ dataset_record_id: 'r-imported', inputs: { question: 'From a trace' } }];
      return res(ctx.json({ inserted_count: 1, updated_count: 0 }));
    }),
  );
  const user = userEvent.setup();
  renderContent();

  expect(await screen.findByText('Add dataset records')).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Add record' }));
  await user.click(screen.getByRole('menuitem', { name: 'From traces' }));
  await user.click(await screen.findByRole('button', { name: 'Import selected trace' }));

  expect(await screen.findByRole('checkbox', { name: 'Select record r-imported' })).toBeInTheDocument();
  expect(fetchDatasetTraces).toHaveBeenCalledWith(['tr-demo']);
  expect(savedRecords).toEqual([
    {
      inputs: { question: 'From a trace' },
      expectations: {},
      source: { source_type: 'TRACE', source_data: { trace_id: 'tr-demo' } },
    },
  ]);
});
