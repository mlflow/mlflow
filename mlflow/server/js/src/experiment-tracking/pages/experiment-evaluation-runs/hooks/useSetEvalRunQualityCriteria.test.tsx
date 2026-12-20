import { afterEach, describe, expect, jest, test } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import type { PropsWithChildren } from 'react';
import { IntlProvider } from 'react-intl';
import { SEARCH_RUNS_QUERY_KEY } from '../../../components/experiment-page/hooks/useExperimentEvaluationRunsData';
import { MlflowService } from '../../../sdk/MlflowService';
import {
  deserializeEvalRunQualityCriteria,
  EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY,
  EvalRunQualityComparator,
} from '../EvalRunQualityCriteria';
import { EVAL_RUNS_BASELINE_QUERY_KEY } from './useEvalRunsBaseline';
import { useSetEvalRunQualityCriteria } from './useSetEvalRunQualityCriteria';

const criteria = {
  rules: [{ metricKey: 'accuracy', comparator: EvalRunQualityComparator.GREATER_THAN_OR_EQUAL, threshold: 0.8 }],
};

const renderMutation = () => {
  const queryClient = new QueryClient();
  const searches = [SEARCH_RUNS_QUERY_KEY, 'experiment-1', 'filter'];
  const baseline = [EVAL_RUNS_BASELINE_QUERY_KEY, 'run-1'];
  const unrelated = [SEARCH_RUNS_QUERY_KEY, 'experiment-2', 'filter'];
  [searches, baseline, unrelated].forEach((key) => queryClient.setQueryData(key, {}));
  const wrapper = ({ children }: PropsWithChildren<unknown>) => (
    <IntlProvider locale="en">
      <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>
    </IntlProvider>
  );
  const { result } = renderHook(() => useSetEvalRunQualityCriteria('experiment-1', 'run-1'), { wrapper });
  return { result, queryClient, searches, baseline, unrelated };
};

describe('useSetEvalRunQualityCriteria', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  test('saves the versioned tag and invalidates the runs list and pinned baseline', async () => {
    const setTag = jest.spyOn(MlflowService, 'setTag').mockResolvedValue({});
    const { result, queryClient, searches, baseline, unrelated } = renderMutation();

    await act(async () => {
      await result.current.mutateAsync(criteria);
    });

    expect(setTag).toHaveBeenCalledWith({
      run_id: 'run-1',
      key: EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY,
      value: expect.any(String),
    });
    expect(deserializeEvalRunQualityCriteria(setTag.mock.calls[0][0].value)).toEqual(criteria);
    expect(queryClient.getQueryState(searches)?.isInvalidated).toBe(true);
    expect(queryClient.getQueryState(baseline)?.isInvalidated).toBe(true);
    expect(queryClient.getQueryState(unrelated)?.isInvalidated).toBe(false);
  });

  test('deletes only the quality criteria tag when clearing the rules', async () => {
    const deleteTag = jest.spyOn(MlflowService, 'deleteTag').mockResolvedValue({});
    const { result } = renderMutation();

    await act(async () => {
      await result.current.mutateAsync(undefined);
    });

    expect(deleteTag).toHaveBeenCalledWith({ run_id: 'run-1', key: EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY });
  });

  test('rejects oversized criteria before MLflow can truncate the tag', async () => {
    const setTag = jest.spyOn(MlflowService, 'setTag').mockResolvedValue({});
    const { result } = renderMutation();

    await act(async () => {
      await expect(
        result.current.mutateAsync({ rules: [{ ...criteria.rules[0], metricKey: 'x'.repeat(8000) }] }),
      ).rejects.toThrow('These criteria are too long to save');
    });

    expect(setTag).not.toHaveBeenCalled();
  });
});
