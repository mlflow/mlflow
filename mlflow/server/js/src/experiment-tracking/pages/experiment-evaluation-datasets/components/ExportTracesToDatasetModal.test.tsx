import { describe, expect, jest, test, beforeEach } from '@jest/globals';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import Utils from '@mlflow/mlflow/src/common/utils/Utils';
import { MemoryRouter } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { ExportTracesToDatasetModal } from './ExportTracesToDatasetModal';
import { useFetchTraces } from '../hooks/useFetchTraces';
import { useSearchEvaluationDatasets } from '../hooks/useSearchEvaluationDatasets';
import { useCheckMultiturnDatasets } from '../hooks/useCheckMultiturnDatasets';
import { useUpsertDatasetRecordsMutation } from '../hooks/useUpsertDatasetRecordsMutation';
import type { EvaluationDataset } from '../types';

jest.mock('../hooks/useFetchTraces', () => ({
  useFetchTraces: jest.fn(),
}));

jest.mock('../hooks/useSearchEvaluationDatasets', () => ({
  useSearchEvaluationDatasets: jest.fn(),
}));

jest.mock('../hooks/useCheckMultiturnDatasets', () => ({
  useCheckMultiturnDatasets: jest.fn(),
}));

jest.mock('../hooks/useUpsertDatasetRecordsMutation', () => ({
  useUpsertDatasetRecordsMutation: jest.fn(),
}));

jest.mock('../hooks/useInfiniteScrollFetch', () => ({
  useInfiniteScrollFetch: () => () => {},
}));

jest.mock('./CreateEvaluationDatasetButton', () => ({
  CreateEvaluationDatasetButton: () => null,
}));

jest.mock('../utils/datasetUtils', () => ({
  extractDatasetInfoFromTraces: jest.fn((traces: unknown[]) => traces),
}));

const dataset: EvaluationDataset = {
  dataset_id: 'ds-1',
  name: 'eval',
  created_time: 0,
  last_update_time: 0,
  created_by: 'user',
  last_updated_by: 'user',
  experiment_ids: ['exp-1'],
};

const secondDataset: EvaluationDataset = {
  ...dataset,
  dataset_id: 'ds-2',
  name: 'eval-2',
};

describe('ExportTracesToDatasetModal', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(useSearchEvaluationDatasets).mockReturnValue({
      data: [dataset],
      isLoading: false,
      isFetching: false,
      fetchNextPage: jest.fn(),
      hasNextPage: false,
    } as unknown as ReturnType<typeof useSearchEvaluationDatasets>);
    jest.mocked(useCheckMultiturnDatasets).mockReturnValue({
      data: false,
      isLoading: false,
    } as unknown as ReturnType<typeof useCheckMultiturnDatasets>);
  });

  test('upserts records built from the refetch result, not the cached traces', async () => {
    const user = userEvent.setup();
    const cachedRows = [{ inputs: { q: 'stale' }, expectations: {} }];
    const freshRows = [{ inputs: { q: 'fresh' }, expectations: { length: 50 } }];
    const refetch = jest.fn(async (_options?: { throwOnError?: boolean }) => ({ data: freshRows }));
    const upsertAsync = jest.fn(async (_payload: { datasetId: string; records: string }) => ({
      inserted_count: 1,
      updated_count: 0,
    }));
    const invalidateAfterUpsert = jest.fn();

    jest.mocked(useFetchTraces).mockReturnValue({
      data: cachedRows,
      isLoading: false,
      refetch,
    } as unknown as ReturnType<typeof useFetchTraces>);
    jest.mocked(useUpsertDatasetRecordsMutation).mockReturnValue({
      upsertDatasetRecordsMutationAsync: upsertAsync,
      invalidateAfterUpsert,
      isLoading: false,
    } as unknown as ReturnType<typeof useUpsertDatasetRecordsMutation>);

    renderWithDesignSystem(
      <ExportTracesToDatasetModal
        experimentId="exp-1"
        visible
        setVisible={() => {}}
        selectedTraceInfos={[{ trace_id: 'tr-1', trace_location: {} } as any]}
      />,
    );

    await user.click(screen.getAllByRole('checkbox')[0]);
    await user.click(screen.getByRole('button', { name: 'Add to dataset' }));

    await waitFor(() => {
      expect(refetch).toHaveBeenCalledWith({ throwOnError: true });
      expect(upsertAsync).toHaveBeenCalledWith({
        datasetId: 'ds-1',
        records: JSON.stringify(freshRows),
      });
      expect(invalidateAfterUpsert).toHaveBeenCalledTimes(1);
      expect(invalidateAfterUpsert).toHaveBeenCalledWith(['ds-1']);
    });
  });

  test.each([
    {
      datasets: [dataset],
      rowCheckboxIndexes: [0],
      okButtonName: 'Add to dataset',
      selectedTraceCount: 1,
      upsertResponses: [{ inserted_count: 1, updated_count: 0 }],
      expectedText: 'Added 1 trace to eval.',
    },
    {
      datasets: [dataset, secondDataset],
      rowCheckboxIndexes: [0, 1],
      okButtonName: 'Add to 2 datasets',
      selectedTraceCount: 1,
      upsertResponses: [
        { inserted_count: 1, updated_count: 0 },
        { inserted_count: 1, updated_count: 0 },
      ],
      expectedText: 'Added 1 trace to eval and eval-2.',
    },
    {
      datasets: [dataset],
      rowCheckboxIndexes: [0],
      okButtonName: 'Add to dataset',
      selectedTraceCount: 1,
      upsertResponses: [{ inserted_count: 0, updated_count: 1 }],
      expectedText: 'Saved 1 trace to eval. Existing records with the same inputs were updated instead of duplicated.',
    },
    {
      datasets: [dataset, secondDataset],
      rowCheckboxIndexes: [0, 1],
      okButtonName: 'Add to 2 datasets',
      selectedTraceCount: 1,
      upsertResponses: [
        { inserted_count: 0, updated_count: 1 },
        { inserted_count: 1, updated_count: 0 },
      ],
      expectedText: 'Added or updated 1 trace in eval (updated) and eval-2.',
    },
    {
      datasets: [dataset, secondDataset],
      rowCheckboxIndexes: [0, 1],
      okButtonName: 'Add to 2 datasets',
      selectedTraceCount: 1,
      upsertResponses: [
        { inserted_count: 1, updated_count: 0 },
        { inserted_count: 0, updated_count: 1 },
      ],
      expectedText: 'Added or updated 1 trace in eval and eval-2 (updated).',
    },
    {
      datasets: [dataset, secondDataset],
      rowCheckboxIndexes: [0, 1],
      okButtonName: 'Add to 2 datasets',
      selectedTraceCount: 1,
      upsertResponses: [
        { inserted_count: 0, updated_count: 1 },
        { inserted_count: 0, updated_count: 1 },
      ],
      expectedText:
        'Saved 1 trace to eval (updated) and eval-2 (updated). Existing records with the same inputs were updated instead of duplicated.',
    },
    {
      // Three selected traces but one exported row, so the toast must count what was exported.
      datasets: [dataset],
      rowCheckboxIndexes: [0],
      okButtonName: 'Add to dataset',
      selectedTraceCount: 3,
      upsertResponses: [{ inserted_count: 1, updated_count: 0 }],
      expectedText: 'Added 1 trace to eval. Skipped 2 incomplete or unavailable traces.',
    },
  ])(
    'shows a success toast linking to each dataset: $expectedText',
    async ({ datasets, rowCheckboxIndexes, okButtonName, selectedTraceCount, upsertResponses, expectedText }) => {
      const user = userEvent.setup();
      const setVisible = jest.fn();
      const infoSpy = jest.spyOn(Utils, 'displayGlobalInfoNotification').mockImplementation(() => {});
      const rows = [{ inputs: { q: 'a' }, expectations: {} }];
      const upsertAsync =
        jest.fn<ReturnType<typeof useUpsertDatasetRecordsMutation>['upsertDatasetRecordsMutationAsync']>();
      for (const response of upsertResponses) {
        upsertAsync.mockResolvedValueOnce(response);
      }

      jest.mocked(useSearchEvaluationDatasets).mockReturnValue({
        data: datasets,
        isLoading: false,
        isFetching: false,
        fetchNextPage: jest.fn(),
        hasNextPage: false,
      } as unknown as ReturnType<typeof useSearchEvaluationDatasets>);
      jest.mocked(useFetchTraces).mockReturnValue({
        data: rows,
        isLoading: false,
        refetch: jest.fn(async () => ({ data: rows })),
      } as unknown as ReturnType<typeof useFetchTraces>);
      jest.mocked(useUpsertDatasetRecordsMutation).mockReturnValue({
        upsertDatasetRecordsMutationAsync: upsertAsync,
        invalidateAfterUpsert: jest.fn(),
        isLoading: false,
      } as unknown as ReturnType<typeof useUpsertDatasetRecordsMutation>);

      renderWithDesignSystem(
        <ExportTracesToDatasetModal
          experimentId="exp-1"
          visible
          setVisible={setVisible}
          selectedTraceInfos={Array.from(
            { length: selectedTraceCount },
            (_, index) => ({ trace_id: `tr-${index}`, trace_location: {} }) as any,
          )}
        />,
      );

      const rowCheckboxes = screen.getAllByRole('checkbox');
      for (const index of rowCheckboxIndexes) {
        await user.click(rowCheckboxes[index]);
      }
      await user.click(screen.getByRole('button', { name: okButtonName }));

      await waitFor(() => expect(infoSpy).toHaveBeenCalledTimes(1));
      expect(setVisible).toHaveBeenCalledWith(false);
      const { container: toast } = renderWithDesignSystem(<MemoryRouter>{infoSpy.mock.calls[0][0]}</MemoryRouter>);
      expect(toast.textContent).toBe(expectedText);
      for (const { name, dataset_id } of datasets) {
        expect(within(toast).getByRole('link', { name })).toHaveAttribute(
          'href',
          `/experiments/exp-1/datasets/${dataset_id}`,
        );
      }
      infoSpy.mockRestore();
    },
  );

  test('shows an error instead of upserting when no records can be built from the traces', async () => {
    const user = userEvent.setup();
    const errorSpy = jest.spyOn(Utils, 'displayGlobalErrorNotification').mockImplementation(() => {});
    const infoSpy = jest.spyOn(Utils, 'displayGlobalInfoNotification').mockImplementation(() => {});
    const setVisible = jest.fn();
    const upsertAsync = jest.fn(async (_payload: { datasetId: string; records: string }) => ({
      inserted_count: 0,
      updated_count: 0,
    }));

    // getTrace resolves to undefined for traces it cannot fetch, so the refetch can yield no rows.
    jest.mocked(useFetchTraces).mockReturnValue({
      data: [],
      isLoading: false,
      refetch: jest.fn(async () => ({ data: [undefined] })),
    } as unknown as ReturnType<typeof useFetchTraces>);
    jest.mocked(useUpsertDatasetRecordsMutation).mockReturnValue({
      upsertDatasetRecordsMutationAsync: upsertAsync,
      invalidateAfterUpsert: jest.fn(),
      isLoading: false,
    } as unknown as ReturnType<typeof useUpsertDatasetRecordsMutation>);

    renderWithDesignSystem(
      <ExportTracesToDatasetModal
        experimentId="exp-1"
        visible
        setVisible={setVisible}
        selectedTraceInfos={[{ trace_id: 'tr-1', trace_location: {} } as any]}
      />,
    );

    await user.click(screen.getAllByRole('checkbox')[0]);
    await user.click(screen.getByRole('button', { name: 'Add to dataset' }));

    await waitFor(() =>
      expect(errorSpy).toHaveBeenCalledWith(
        'None of the selected traces could be added because they are incomplete or unavailable.',
      ),
    );
    expect(errorSpy).toHaveBeenCalledTimes(1);
    expect(upsertAsync).not.toHaveBeenCalled();
    expect(infoSpy).not.toHaveBeenCalled();
    expect(setVisible).not.toHaveBeenCalled();
    errorSpy.mockRestore();
    infoSpy.mockRestore();
  });

  test('does not upsert when refetch fails', async () => {
    const user = userEvent.setup();
    const errorSpy = jest.spyOn(Utils, 'displayGlobalErrorNotification').mockImplementation(() => {});
    const setVisible = jest.fn();
    const refetch = jest.fn(async (_options?: { throwOnError?: boolean }) => {
      throw new Error('refetch failed');
    });
    const upsertAsync = jest.fn(async (_payload: { datasetId: string; records: string }) => ({
      inserted_count: 1,
      updated_count: 0,
    }));
    const invalidateAfterUpsert = jest.fn();

    jest.mocked(useFetchTraces).mockReturnValue({
      data: [{ inputs: { q: 'stale' }, expectations: {} }],
      isLoading: false,
      refetch,
    } as unknown as ReturnType<typeof useFetchTraces>);
    jest.mocked(useUpsertDatasetRecordsMutation).mockReturnValue({
      upsertDatasetRecordsMutationAsync: upsertAsync,
      invalidateAfterUpsert,
      isLoading: false,
    } as unknown as ReturnType<typeof useUpsertDatasetRecordsMutation>);

    renderWithDesignSystem(
      <ExportTracesToDatasetModal
        experimentId="exp-1"
        visible
        setVisible={setVisible}
        selectedTraceInfos={[{ trace_id: 'tr-1', trace_location: {} } as any]}
      />,
    );

    await user.click(screen.getAllByRole('checkbox')[0]);
    await user.click(screen.getByRole('button', { name: 'Add to dataset' }));

    await waitFor(() => {
      expect(refetch).toHaveBeenCalledWith({ throwOnError: true });
      expect(errorSpy).toHaveBeenCalledTimes(1);
    });
    expect(upsertAsync).not.toHaveBeenCalled();
    expect(invalidateAfterUpsert).not.toHaveBeenCalled();
    expect(setVisible).not.toHaveBeenCalled();
    errorSpy.mockRestore();
  });

  test('waits for in-flight upserts before showing an error and re-enabling the confirm button', async () => {
    const user = userEvent.setup();
    const errorSpy = jest.spyOn(Utils, 'displayGlobalErrorNotification').mockImplementation(() => {});
    const infoSpy = jest.spyOn(Utils, 'displayGlobalInfoNotification').mockImplementation(() => {});
    let resolveSlowUpsert: (value: { inserted_count: number; updated_count: number }) => void = () => {};
    const slowUpsert = new Promise<{ inserted_count: number; updated_count: number }>((resolve) => {
      resolveSlowUpsert = resolve;
    });
    const invalidateAfterUpsert = jest.fn();
    const upsertAsync = jest.fn(async ({ datasetId }: { datasetId: string; records: string }) => {
      if (datasetId === 'ds-1') {
        throw new Error('first destination failed');
      }
      return slowUpsert;
    });

    jest.mocked(useSearchEvaluationDatasets).mockReturnValue({
      data: [dataset, secondDataset],
      isLoading: false,
      isFetching: false,
      fetchNextPage: jest.fn(),
      hasNextPage: false,
    } as unknown as ReturnType<typeof useSearchEvaluationDatasets>);
    jest.mocked(useFetchTraces).mockReturnValue({
      data: [{ inputs: { q: 'fresh' }, expectations: {} }],
      isLoading: false,
      refetch: jest.fn(async () => ({ data: [{ inputs: { q: 'fresh' }, expectations: {} }] })),
    } as unknown as ReturnType<typeof useFetchTraces>);
    jest.mocked(useUpsertDatasetRecordsMutation).mockReturnValue({
      upsertDatasetRecordsMutationAsync: upsertAsync,
      invalidateAfterUpsert,
      isLoading: false,
    } as unknown as ReturnType<typeof useUpsertDatasetRecordsMutation>);

    renderWithDesignSystem(
      <ExportTracesToDatasetModal
        experimentId="exp-1"
        visible
        setVisible={() => {}}
        selectedTraceInfos={[{ trace_id: 'tr-1', trace_location: {} } as any]}
      />,
    );

    // Select both dataset rows, so the confirm button is pluralized.
    const [firstRowCheckbox, secondRowCheckbox] = screen.getAllByRole('checkbox');
    await user.click(firstRowCheckbox);
    await user.click(secondRowCheckbox);
    await user.click(screen.getByRole('button', { name: 'Add to 2 datasets' }));

    await waitFor(() => {
      expect(upsertAsync).toHaveBeenCalledTimes(2);
    });
    expect(errorSpy).not.toHaveBeenCalled();
    expect(invalidateAfterUpsert).not.toHaveBeenCalled();
    expect(
      document.querySelector('[data-component-id="mlflow.export-traces-to-dataset-modal.footer.ok"]'),
    ).toBeDisabled();

    resolveSlowUpsert({ inserted_count: 1, updated_count: 0 });

    await waitFor(() => {
      expect(errorSpy).toHaveBeenCalledTimes(1);
      expect(invalidateAfterUpsert).toHaveBeenCalledTimes(1);
      expect(invalidateAfterUpsert).toHaveBeenCalledWith(['ds-2']);
    });
    expect(infoSpy).not.toHaveBeenCalled();
    errorSpy.mockRestore();
    infoSpy.mockRestore();
  });
});
