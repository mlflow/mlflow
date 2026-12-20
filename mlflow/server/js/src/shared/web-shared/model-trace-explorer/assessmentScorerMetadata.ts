// Written by the MLflow SDK on feedback from a registered scorer (AssessmentMetadataKey in
// mlflow/tracing/constant.py); keep these keys in sync with it.
const SCORER_NAME_METADATA_KEY = 'mlflow.assessment.scorerName';
const SCORER_VERSION_METADATA_KEY = 'mlflow.assessment.scorerVersion';

export interface RegisteredScorerReference {
  scorerName: string;
  scorerVersion?: number;
}

export const parseScorerVersion = (metadata: Record<string, string> | undefined): number | undefined => {
  const value = metadata?.[SCORER_VERSION_METADATA_KEY];
  if (value === undefined || !/^[1-9]\d*$/.test(value)) {
    return undefined;
  }
  const version = Number(value);
  return Number.isSafeInteger(version) ? version : undefined;
};

export const parseRegisteredScorerReference = (
  metadata: Record<string, string> | undefined,
): RegisteredScorerReference | undefined => {
  const scorerName = metadata?.[SCORER_NAME_METADATA_KEY];
  if (typeof scorerName !== 'string' || !scorerName) {
    return undefined;
  }
  return { scorerName, scorerVersion: parseScorerVersion(metadata) };
};
