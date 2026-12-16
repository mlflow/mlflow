import { getTraceInfoExperimentId, resolveTraceExperimentId } from '../ModelTraceExplorer.utils';
import { useModelTraceExplorerContext } from '../ModelTraceExplorerContext';
import { useParams } from '../RoutingUtils';
import { useModelTraceExplorerUpdateTraceContext } from '../contexts/UpdateTraceContext';

/**
 * Resolved from the open trace (see `resolveTraceExperimentId`), which stands in for the assessment's trace: a
 * pane shows one trace or one session, and a session's traces share an experiment.
 */
export const useAssessmentExperimentId = (): string | undefined => {
  const { modelTraceInfo } = useModelTraceExplorerUpdateTraceContext();
  const { experimentId: hostExperimentId } = useModelTraceExplorerContext();
  const { experimentId: routeExperimentId } = useParams();
  return resolveTraceExperimentId({
    traceExperimentId: getTraceInfoExperimentId(modelTraceInfo),
    hostExperimentId,
    routeExperimentId,
  });
};
