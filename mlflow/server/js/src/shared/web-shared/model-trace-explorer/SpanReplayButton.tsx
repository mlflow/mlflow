import { FormattedMessage } from '@databricks/i18n';
import { isSpanReplayEnabled } from '../../../common/utils/FeatureUtils';
import { useParams, Link, createMLflowRoutePath } from './RoutingUtils';
import type { ModelTraceSpanNode } from './ModelTrace.types';
import { ModelSpanType } from './ModelTrace.types';
import { PLAYGROUND_REPLAY_SPAN_ID_QUERY_PARAM, PLAYGROUND_REPLAY_TRACE_ID_QUERY_PARAM } from './constants';

export interface SpanReplayButtonProps {
  span: ModelTraceSpanNode;
  experimentId?: string;
}

export const SpanReplayButton = ({ span, experimentId }: SpanReplayButtonProps) => {
  const params = useParams();
  const resolvedExperimentId = experimentId ?? params['experimentId'];
  if (
    !isSpanReplayEnabled() ||
    !resolvedExperimentId ||
    !span.traceId ||
    (span.type !== ModelSpanType.CHAT_MODEL && span.type !== ModelSpanType.LLM)
  ) {
    return null;
  }
  const query = new URLSearchParams({
    [PLAYGROUND_REPLAY_TRACE_ID_QUERY_PARAM]: span.traceId,
    [PLAYGROUND_REPLAY_SPAN_ID_QUERY_PARAM]: String(span.key),
  });
  const path = createMLflowRoutePath(`/experiments/${encodeURIComponent(resolvedExperimentId)}/playground`);
  return (
    <Link to={`${path}?${query}`} componentId="mlflow.span_replay.open">
      <FormattedMessage
        defaultMessage="Replay in Playground"
        description="Open the selected model span request in Playground for replay and comparison"
      />
    </Link>
  );
};
