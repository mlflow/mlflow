import { afterEach, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { act, renderHook, waitFor } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import { fetchAPI } from '@mlflow/mlflow/src/common/utils/FetchUtils';
import { useDatasetsPageQuery } from '../../experiment-evaluation-datasets-v2/hooks/useDatasetsPageQuery';
import { useUpsertDatasetRecordsMutation } from './useUpsertDatasetRecordsMutation';

jest.mock('@mlflow/mlflow/src/common/utils/FetchUtils', () => ({
  fetchAPI: jest.fn(),
  getAjaxUrl: (url: string) => url,
}));

describe('useUpsertDatasetRecordsMutation', () => {
  let queryClient: QueryClient;

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
  );

  beforeEach(() => {
    queryClient = new QueryClient({ defaultOptions: { mutations: { retry: false } } });
    jest.clearAllMocks();
  });

  afterEach(() => queryClient.clear());

  test('refreshes the cached v2 Last updated value when returning after a record upsert', async () => {
    const dataset = { dataset_id: 'd-1', name: 'QA examples', last_update_time: 1000 };
    jest
      .mocked(fetchAPI)
      .mockResolvedValueOnce({ datasets: [dataset] })
      .mockResolvedValueOnce({ inserted_count: 1, updated_count: 0 })
      .mockResolvedValueOnce({ datasets: [{ ...dataset, last_update_time: 2000 }] });
    const params = {
      experimentId: 'exp-1',
      nameFilter: '',
      pageSize: 25,
      pageToken: undefined,
    };
    const initialList = renderHook(() => useDatasetsPageQuery(params), { wrapper });
    await waitFor(() =>
      expect(initialList.result.current.data?.datasets?.[0].last_update_time).toBe(new Date(1000).toISOString()),
    );
    initialList.unmount();

    const upsert = renderHook(() => useUpsertDatasetRecordsMutation(), { wrapper });
    await act(async () => {
      await upsert.result.current.upsertDatasetRecordsMutationAsync({
        datasetId: 'd-1',
        records: JSON.stringify([{ inputs: { messages: [{ role: 'user', content: 'Question' }] } }]),
      });
      upsert.result.current.invalidateAfterUpsert(['d-1']);
    });

    const revisitedList = renderHook(() => useDatasetsPageQuery(params), { wrapper });
    await waitFor(() =>
      expect(revisitedList.result.current.data?.datasets?.[0].last_update_time).toBe(new Date(2000).toISOString()),
    );
  });
});
