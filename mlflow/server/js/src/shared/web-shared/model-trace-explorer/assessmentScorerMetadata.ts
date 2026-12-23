// Written by the MLflow SDK on feedback from a registered scorer (AssessmentMetadataKey in
// mlflow/tracing/constant.py); keep these keys in sync with it.
const SCORER_NAME_METADATA_KEY = 'mlflow.assessment.scorerName';
const SCORER_VERSION_METADATA_KEY = 'mlflow.assessment.scorerVersion';

const SCORER_EXPERIMENT_ID_METADATA_KEY = 'mlflow.assessment.scorerExperimentId';

export interface RegisteredScorerReference {
  scorerName: string;
  scorerVersion?: number;
  experimentId?: string;
}

export const parseScorerVersionValue = (value: string | null | undefined): number | undefined => {
  if (!value || !/^[1-9]\d*$/.test(value)) {
    return undefined;
  }
  const version = Number(value);
  return Number.isSafeInteger(version) ? version : undefined;
};

export const parseScorerVersion = (metadata: Record<string, string> | undefined): number | undefined =>
  parseScorerVersionValue(metadata?.[SCORER_VERSION_METADATA_KEY]);

export const parseRegisteredScorerReference = (
  metadata: Record<string, string> | undefined,
): RegisteredScorerReference | undefined => {
  const scorerName = metadata?.[SCORER_NAME_METADATA_KEY];
  if (typeof scorerName !== 'string' || !scorerName) {
    return undefined;
  }
  const experimentId = metadata?.[SCORER_EXPERIMENT_ID_METADATA_KEY];
  return {
    scorerName,
    scorerVersion: parseScorerVersion(metadata),
    ...(experimentId ? { experimentId } : {}),
  };
};
