import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';
import { useIntl } from 'react-intl';
import { getUUID } from '../../../../common/utils/ActionUtils';
import { SEARCH_RUNS_QUERY_KEY } from '../../../components/experiment-page/hooks/useExperimentEvaluationRunsData';
import { MlflowService } from '../../../sdk/MlflowService';
import {
  EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY,
  serializeEvalRunQualityCriteria,
  type EvalRunQualityCriteria,
} from '../EvalRunQualityCriteria';
import { EVAL_RUNS_BASELINE_QUERY_KEY } from './useEvalRunsBaseline';

// MLflow truncates run tag values above MAX_TAG_VAL_LENGTH, which would corrupt this JSON payload.
const MAX_RUN_TAG_LENGTH = 8000;

export const useSetEvalRunQualityCriteria = (experimentId: string, runId: string) => {
  const queryClient = useQueryClient();
  const intl = useIntl();
  return useMutation<unknown, unknown, EvalRunQualityCriteria | undefined>({
    mutationFn: async (criteria) => {
      const key = EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY;
      if (!criteria) {
        return MlflowService.deleteTag({ run_id: runId, key });
      }

      const value = serializeEvalRunQualityCriteria(criteria, getUUID());
      if (Array.from(value).length > MAX_RUN_TAG_LENGTH) {
        throw new Error(
          intl.formatMessage({
            defaultMessage: 'These criteria are too long to save. Remove some rules and try again.',
            description: 'Error when serialized run quality criteria exceed the MLflow run tag length limit',
          }),
        );
      }
      return MlflowService.setTag({ run_id: runId, key, value });
    },
    onSuccess: async () => {
      await Promise.all([
        queryClient.invalidateQueries([SEARCH_RUNS_QUERY_KEY, experimentId]),
        queryClient.invalidateQueries([EVAL_RUNS_BASELINE_QUERY_KEY, runId]),
      ]);
    },
  });
};
