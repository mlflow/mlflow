/**
 * This file contains a subset of mlflow/server/js/src/experiment-tracking/routes.tsx to be used in the model-trace-explorer.
 */
import { createMLflowRoutePath, generatePath } from './RoutingUtils';

// Route path definitions (used in defining route elements)
const createExperimentPageRoutePath = () => createMLflowRoutePath('/experiments/:experimentId');

export const getExperimentPageRoute = (experimentId: string) => {
  return generatePath(createExperimentPageRoutePath(), { experimentId });
};

export const getExperimentPageTracesTabRoute = (experimentId: string) => {
  return `${getExperimentPageRoute(experimentId)}/traces`;
};

export const SELECTED_SCORER_NAME_QUERY_PARAM_KEY = 'selectedScorerName';

export const SELECTED_SCORER_VERSION_QUERY_PARAM_KEY = 'selectedScorerVersion';

export const getRegisteredScorerRoute = (experimentId: string, scorerName: string, scorerVersion?: number) => {
  const searchParams = new URLSearchParams({ [SELECTED_SCORER_NAME_QUERY_PARAM_KEY]: scorerName });
  if (scorerVersion !== undefined) {
    searchParams.set(SELECTED_SCORER_VERSION_QUERY_PARAM_KEY, String(scorerVersion));
  }
  return {
    pathname: getExperimentPageRoute(encodeURIComponent(experimentId)) + '/judges',
    search: searchParams.toString(),
  };
};
