import { afterEach, describe, expect, jest, test } from '@jest/globals';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { renderWithDesignSystem } from '../../../common/utils/TestUtils.react18';
import { MlflowService } from '../../sdk/MlflowService';
import type { RunEntity } from '../../types';
import { EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY } from './EvalRunQualityCriteria';
import { EvalRunQualityCriteriaModal } from './EvalRunQualityCriteriaModal';

const run: RunEntity = {
  info: {
    artifactUri: '',
    endTime: 0,
    experimentId: 'experiment-1',
    lifecycleStage: 'active',
    runName: 'Example evaluation',
    runUuid: 'run-1',
    startTime: 0,
    status: 'FINISHED',
  },
  data: {
    metrics: [{ key: 'accuracy', value: 0.8, timestamp: 0, step: 0 }],
    params: [],
    tags: [
      {
        key: EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY,
        value: JSON.stringify({
          schemaVersion: 1,
          revision: 'revision-1',
          rules: [{ metricKey: 'accuracy', comparator: 'GTE', threshold: 0.9 }],
        }),
      },
    ],
  },
};

describe('EvalRunQualityCriteriaModal', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  const renderModal = (onClose: () => void) =>
    renderWithDesignSystem(
      <QueryClientProvider client={new QueryClient()}>
        <EvalRunQualityCriteriaModal run={run} onClose={onClose} />
      </QueryClientProvider>,
    );

  test('shows labels associated with the metric and comparator comboboxes', () => {
    renderModal(jest.fn());
    expect(screen.getByText('Metric', { selector: 'label' })).toBeVisible();
    expect(screen.getByRole('combobox', { name: 'Metric' })).toBeVisible();
    expect(screen.getByText('Passes when', { selector: 'label' })).toBeVisible();
    expect(screen.getByRole('combobox', { name: 'Passes when' })).toBeVisible();
  });

  test('validates the threshold and preserves the draft for a retry after a failed save', async () => {
    const setTag = jest
      .spyOn(MlflowService, 'setTag')
      .mockRejectedValueOnce(new Error('Permission denied'))
      .mockResolvedValueOnce({});
    const onClose = jest.fn();
    renderModal(onClose);
    const target = screen.getByRole('spinbutton', { name: 'Target' });
    const save = screen.getByRole('button', { name: 'Save criteria' });

    await userEvent.clear(target);
    expect(save).toBeDisabled();
    await userEvent.type(target, '0.75');
    await userEvent.click(save);
    expect(await screen.findByText('Permission denied')).toBeInTheDocument();
    expect(target).toHaveValue(0.75);
    expect(onClose).not.toHaveBeenCalled();

    await userEvent.click(save);
    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(JSON.parse(setTag.mock.calls[1][0].value).rules).toEqual([
      { metricKey: 'accuracy', comparator: 'GTE', threshold: 0.75 },
    ]);
  });

  test('asks for confirmation before clearing the tag', async () => {
    const deleteTag = jest.spyOn(MlflowService, 'deleteTag').mockResolvedValue({});
    const onClose = jest.fn();
    renderModal(onClose);

    await userEvent.click(screen.getByRole('button', { name: 'Clear criteria' }));
    const confirmation = await screen.findByRole('dialog', { name: 'Clear quality criteria?' });
    expect(deleteTag).not.toHaveBeenCalled();
    await userEvent.click(within(confirmation).getByRole('button', { name: 'Clear criteria' }));

    await waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(deleteTag).toHaveBeenCalledWith({ run_id: 'run-1', key: EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY });
  });
});
