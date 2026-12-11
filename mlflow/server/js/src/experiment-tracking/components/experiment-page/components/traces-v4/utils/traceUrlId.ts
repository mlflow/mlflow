import { createTraceV4LongIdentifier, type ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { doesTraceSupportV4API } from '@databricks/web-shared/genai-traces-table';

/**
 * The id anything resolving this trace needs — a per-trace read, or the `traceId` or `selectedEvaluationId`
 * param the drawer reopens from. UC-resident traces get the long `trace:/<location>/<id>` identifier, the
 * rest their bare id.
 *
 * Deliberately un-gated on the v4 rollout flag: the flag says which API a page prefers, not what is
 * resolvable, and a bare OTEL id in the URL reopens nothing on a cold load. Gating on
 * `doesTraceSupportV4API` alone also matches `useActiveEvaluation`'s writer, so a row and a card
 * cannot give one trace two URL forms.
 */
export const getTraceUrlId = (trace: ModelTraceInfoV3): string =>
  doesTraceSupportV4API(trace) ? createTraceV4LongIdentifier(trace) : trace.trace_id;
