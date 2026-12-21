import { useSearchParams } from '../../../../common/utils/RoutingUtils';
import { shouldEnableNewEvalRunsUi } from '../../../../common/utils/FeatureUtils';

import {
  SELECTED_SCORER_NAME_QUERY_PARAM_KEY,
  SELECTED_SCORER_VERSION_QUERY_PARAM_KEY,
} from '@databricks/web-shared/model-trace-explorer/routes';
import { parseScorerVersionValue } from '@databricks/web-shared/model-trace-explorer/assessmentScorerMetadata';

/**
 * The scorer a link asked the scorers page to open, such as a scorer listed on an evaluation run. Only read with
 * the new evaluation runs UI, which is the only place that links here with it.
 */
export const useSelectedScorer = () => {
  const [searchParams] = useSearchParams();
  const name = searchParams.get(SELECTED_SCORER_NAME_QUERY_PARAM_KEY);
  if (!shouldEnableNewEvalRunsUi() || !name) {
    return undefined;
  }
  return { name, version: parseScorerVersionValue(searchParams.get(SELECTED_SCORER_VERSION_QUERY_PARAM_KEY)) };
};
