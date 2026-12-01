import { beforeEach, describe, expect, jest, test } from '@jest/globals';
import { rest } from 'msw';
import userEvent from '@testing-library/user-event';

import { renderWithDesignSystem, screen, waitFor } from '../../../common/utils/TestUtils.react18';
import { setupServer } from '../../../common/utils/setup-msw';
import { QueryClient, QueryClientProvider } from '../../../common/utils/reactQueryHooks';
import {
  MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG,
  MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
} from '../../constants';
import { IssueDetectionSettingsControl } from './IssueDetectionSettingsControl';

import { useExperimentPermission } from '../../hooks/useExperimentPermission';
jest.mock('../../hooks/useExperimentPermission');

interface SavedTag {
  key: string;
  value: string;
}

let experimentTags: SavedTag[];
let written: SavedTag[];
let saveFails: boolean;
/** Set to fail the experiment read, which is how a failed settings load is exercised. */
let loadFails: boolean;

const server = setupServer(
  rest.get('*/ajax-api/2.0/mlflow/experiments/get', (_req, res, ctx) =>
    loadFails
      ? res(ctx.status(500), ctx.json({ message: 'nope' }))
      : res(ctx.json({ experiment: { experiment_id: '1', name: 'exp', tags: experimentTags } })),
  ),
  rest.post('*/ajax-api/2.0/mlflow/experiments/set-experiment-tag', async (req, res, ctx) => {
    if (saveFails) {
      return res(ctx.status(500), ctx.json({ message: 'nope' }));
    }
    const body = (await req.json()) as { key: string; value: string };
    written.push({ key: body.key, value: body.value });
    return res(ctx.json({}));
  }),
);

const render = () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false, cacheTime: 0 } } });
  return renderWithDesignSystem(
    <QueryClientProvider client={client}>
      <IssueDetectionSettingsControl experimentId="1" />
    </QueryClientProvider>,
  );
};

const openSettings = async () => {
  const open = await screen.findByRole('button', { name: 'Issue detection settings' });
  await waitFor(() => expect(open).not.toBeDisabled());
  await userEvent.click(open);
  return screen.findByRole('textbox', { name: /Detection priorities/ });
};

/** The one tag the control writes, parsed. */
const savedSettings = () => JSON.parse(written.at(-1)!.value);

beforeEach(() => {
  jest.mocked(useExperimentPermission).mockReturnValue(true);
  experimentTags = [];
  written = [];
  saveFails = false;
  loadFails = false;
});

describe('IssueDetectionSettingsControl', () => {
  test.each([undefined, null, 7])('a legacy empty equality value %j stays visible in setup', async (value) => {
    experimentTags = [
      {
        key: MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG,
        value: JSON.stringify([{ field: 'tag', operator: '=', key: 'team', value }]),
      },
    ];
    render();
    await openSettings();
    expect(screen.getByRole('button', { name: "Edit filter tag.team = ''" })).toHaveTextContent("tag.team = ''");
    expect(screen.queryByText(/Could not read the saved trace scope/)).not.toBeInTheDocument();
    expect(written).toEqual([]);
  });

  test('users without edit permission cannot change saved settings', async () => {
    jest.mocked(useExperimentPermission).mockReturnValue(false);
    render();
    expect(await screen.findByRole('button', { name: 'Issue detection settings' })).toBeDisabled();
    expect(written).toEqual([]);
  });

  test('invalid saved scope can be explicitly reset without changing priorities, including a failed reset retry', async () => {
    experimentTags = [{ key: MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG, value: 'not-json' }];
    saveFails = true;
    render();
    const reset = await screen.findByRole('button', { name: 'Reset trace scope to all traces' });
    expect(screen.getByText(/Could not read the saved trace scope/)).toBeInTheDocument();
    await userEvent.click(reset);
    await screen.findByText('Could not reset trace scope. Try again.');
    expect(written).toEqual([]);
    saveFails = false;
    await userEvent.click(reset);
    await waitFor(() =>
      expect(written).toEqual([{ key: MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG, value: '' }]),
    );
    await openSettings();
    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('');
  });

  test('a read-only user cannot reset an invalid scope', async () => {
    experimentTags = [{ key: MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG, value: 'not-json' }];
    jest.mocked(useExperimentPermission).mockReturnValue(false);
    render();
    await screen.findByRole('button', { name: /retry loading issue detection settings/i });
    expect(screen.queryByRole('button', { name: 'Reset trace scope to all traces' })).not.toBeInTheDocument();
    expect(written).toEqual([]);
  });

  test('saved settings are shown, not the defaults', async () => {
    experimentTags = [
      {
        key: MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
        value: JSON.stringify({
          instructions: 'Only report high severity.',
          categories: { correctness: true, cost: false },
        }),
      },
    ];
    render();
    await openSettings();

    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('Only report high severity.');
    expect(screen.getByRole('button', { name: 'Cost', pressed: false })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Correctness', pressed: true })).toBeInTheDocument();
  });

  test('priorities and focus areas are saved as one tag', async () => {
    render();
    const priorities = await openSettings();

    await userEvent.type(priorities, 'Treat auth failures as high.');
    await userEvent.click(screen.getByRole('button', { name: 'Cost' }));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(written).toHaveLength(1));
    expect(written[0].key).toBe(MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG);
    expect(savedSettings().instructions).toBe('Treat auth failures as high.');
    expect(savedSettings().categories.cost).toBe(false);
    expect(savedSettings().categories.correctness).toBe(true);
  });

  test('invalid scope leaves priorities and every saved tag unchanged', async () => {
    render();
    const priorities = await openSettings();
    await userEvent.type(priorities, 'New priorities');
    await userEvent.type(screen.getByPlaceholderText('Add a filter'), "can't");
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    await screen.findByText('Single quotes are not supported in trace filter values or text search.');
    expect(written).toEqual([]);
    expect(priorities).toHaveValue('New priorities');
  });

  test('cancelling writes nothing and discards the draft', async () => {
    render();
    const priorities = await openSettings();

    await userEvent.type(priorities, 'Typed then abandoned.');
    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }));

    await waitFor(() =>
      expect(screen.queryByRole('textbox', { name: /Detection priorities/ })).not.toBeInTheDocument(),
    );
    expect(written).toHaveLength(0);

    // Reopening shows what is saved, not the abandoned draft.
    await openSettings();
    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('');
  });

  test('a custom focus area that duplicates an existing one cannot be added', async () => {
    render();
    await openSettings();

    await userEvent.click(screen.getByRole('button', { name: 'Custom category' }));
    await userEvent.type(screen.getByRole('textbox', { name: 'Custom category' }), 'Correctness');

    // Disabled with no message, matching the managed product rather than explaining it.
    await waitFor(() => expect(screen.getByRole('button', { name: 'Add' })).toBeDisabled());
    expect(screen.queryByText(/already exists/)).not.toBeInTheDocument();
  });

  test.each(['latency', 'LATENCY', '  Latency  '])(
    'rejects an omitted built-in custom category %s',
    async (category) => {
      experimentTags = [
        {
          key: MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
          value: JSON.stringify({ instructions: '', categories: { correctness: true } }),
        },
      ];
      render();
      await openSettings();
      await userEvent.click(screen.getByRole('button', { name: 'Custom category' }));
      await userEvent.type(screen.getByRole('textbox', { name: 'Custom category' }), category);
      expect(screen.getByRole('button', { name: 'Add' })).toBeDisabled();
      expect(written).toHaveLength(0);
    },
  );

  test('a focus area name containing a template variable is rejected', async () => {
    // Reported in review: such a name saves fine but then reaches the judge's instructions,
    // where a doubled brace declares a template variable. The server rewrites it rather than
    // failing, so the name it judges against would no longer be the name stored here.
    render();
    await openSettings();

    await userEvent.click(screen.getByRole('button', { name: 'Custom category' }));
    await userEvent.type(screen.getByRole('textbox', { name: 'Custom category' }), 'Unresolved {{ name }}');

    expect(await screen.findByText('A category name cannot contain {{ }}.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Add' })).toBeDisabled();
  });

  test('a custom focus area can be removed again', async () => {
    experimentTags = [
      {
        key: MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
        value: JSON.stringify({ instructions: '', categories: { 'pii leakage': true } }),
      },
    ];
    render();
    await openSettings();

    await userEvent.click(screen.getByRole('button', { name: 'Remove custom category pii leakage' }));
    expect(screen.getByRole('button', { name: 'Save' })).toBeDisabled();
    await userEvent.click(screen.getByRole('button', { name: 'Correctness' }));
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    await waitFor(() => expect(written).toHaveLength(1));
    expect(savedSettings().categories['pii leakage']).toBeUndefined();
  });

  test('a failed save keeps the modal open with the draft intact', async () => {
    saveFails = true;
    render();
    const priorities = await openSettings();

    await userEvent.type(priorities, 'Worth keeping.');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));

    expect(await screen.findByText('Could not save issue detection settings. Try again.')).toBeInTheDocument();
    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('Worth keeping.');
  });

  test('a failed scope write discloses persisted priorities and permits retry or cancel', async () => {
    let scopeFails = true;
    server.use(
      rest.post('*/ajax-api/2.0/mlflow/experiments/set-experiment-tag', async (req, res, ctx) => {
        const body = (await req.json()) as SavedTag;
        if (scopeFails && body.key === MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG) {
          return res(ctx.status(500), ctx.json({ message: 'Scope unavailable' }));
        }
        written.push(body);
        experimentTags = [...experimentTags.filter(({ key }) => key !== body.key), body];
        return res(ctx.json({}));
      }),
    );
    render();
    await userEvent.type(await openSettings(), 'Persisted priorities');
    await userEvent.type(screen.getByPlaceholderText('Add a filter'), 'synthetic');
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    await screen.findByText(
      /Priorities and focus areas were saved, but trace scope was not\. Retry to finish saving, or cancel to keep the saved changes\..*Scope unavailable/,
    );
    expect(written.map(({ key }) => key)).toEqual([MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG]);
    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('Persisted priorities');
    await userEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    await openSettings();
    expect(screen.getByRole('textbox', { name: /Detection priorities/ })).toHaveValue('Persisted priorities');
    expect(screen.getByPlaceholderText('Add a filter')).toHaveValue('');
    await userEvent.type(screen.getByPlaceholderText('Add a filter'), 'synthetic');
    scopeFails = false;
    await userEvent.click(screen.getByRole('button', { name: 'Save' }));
    await waitFor(() => expect(written.at(-1)?.key).toBe(MLFLOW_ISSUE_DETECTION_SCHEDULE_TRACE_FILTER_TAG));
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Save' })).not.toBeInTheDocument());
  });

  test('a failed settings read offers a retry instead of a dead control', async () => {
    loadFails = true;
    render();

    // The error alert lives inside the modal, so a disabled gear with no retry left the settings
    // unreachable until a remount even after the server recovered.
    const retry = await screen.findByRole('button', {
      name: /retry loading issue detection settings/i,
    });
    expect(retry).not.toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Issue detection settings' })).not.toBeInTheDocument();

    loadFails = false;
    experimentTags = [
      {
        key: MLFLOW_ISSUE_DETECTION_PRIORITIES_TAG,
        value: JSON.stringify({ instructions: 'Only report high severity.', categories: {} }),
      },
    ];
    await userEvent.click(retry);

    // Editing is reachable again, and against what is really stored.
    await userEvent.click(await screen.findByRole('button', { name: 'Issue detection settings' }));
    expect(await screen.findByRole('textbox', { name: /Detection priorities/ })).toHaveValue(
      'Only report high severity.',
    );
  });
});
