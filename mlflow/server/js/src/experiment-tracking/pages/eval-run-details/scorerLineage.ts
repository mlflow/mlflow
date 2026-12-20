import type { ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';

import {
  parseRegisteredScorerReference,
  type RegisteredScorerReference,
} from '@databricks/web-shared/model-trace-explorer/assessmentScorerMetadata';

export type { RegisteredScorerReference };

// Written by `mlflow.genai.evaluate` on every scorer's feedback, registered or not.
const SCORER_DIGEST_METADATA_KEY = 'mlflow.assessment.scorerDigest';

/**
 * The registered scorer that produced every assessment named `assessmentName` on these traces. Undefined when
 * any of them has no registered scorer or they disagree, so a link never points at the wrong scorer.
 */
export const getConsistentScorerReference = (
  traces: ModelTraceInfoV3[],
  assessmentName: string,
): RegisteredScorerReference | undefined => {
  const references = traces.flatMap((trace) =>
    (trace.assessments ?? [])
      .filter((assessment) => assessment.assessment_name === assessmentName)
      .map((assessment) => parseRegisteredScorerReference(assessment.metadata)),
  );
  const [firstReference] = references;
  if (!firstReference) {
    return undefined;
  }
  return references.every(
    (reference) =>
      reference?.scorerName === firstReference.scorerName &&
      reference.scorerVersion === firstReference.scorerVersion &&
      reference.experimentId === firstReference.experimentId,
  )
    ? firstReference
    : undefined;
};

/** The scorer definition digest (`sha256:<hex>`), when every assessment named `assessmentName` reports the same one. */
export const getConsistentScorerDigest = (traces: ModelTraceInfoV3[], assessmentName: string): string | undefined => {
  const digests = traces.flatMap((trace) =>
    (trace.assessments ?? [])
      .filter((assessment) => assessment.assessment_name === assessmentName)
      .map((assessment) => assessment.metadata?.[SCORER_DIGEST_METADATA_KEY]),
  );
  const [firstDigest] = digests;
  return typeof firstDigest === 'string' && firstDigest !== '' && digests.every((digest) => digest === firstDigest)
    ? firstDigest
    : undefined;
};
