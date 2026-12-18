import { SparkleIcon, UserIcon, CodeIcon } from '@databricks/design-system';

import type { Assessment, ExpectationAssessment, FeedbackAssessment } from '../ModelTrace.types';

/**
 * Reads the text of an expectation's `serialized_value`. A JSON number is returned as a number, so
 * an expectation reads the same whether its number is carried in `value` or in `serialized_value`.
 * Anything else (a list, an object) is returned as the JSON text.
 */
export const getSerializedExpectationValue = (serializedValue: string): string | number => {
  let parsed: unknown;
  try {
    parsed = JSON.parse(serializedValue);
  } catch {
    return serializedValue;
  }
  if (typeof parsed !== 'number' || !Number.isFinite(parsed)) {
    return serializedValue;
  }
  // An integer too large to be exact as a JavaScript number is kept as text rather than rounded
  return Number.isInteger(parsed) && !Number.isSafeInteger(parsed) ? serializedValue : parsed;
};

export const getAssessmentValue = (assessment: Assessment) => {
  if ('feedback' in assessment && assessment.feedback) {
    return assessment.feedback.value;
  }

  if ('expectation' in assessment) {
    if (assessment.expectation && 'value' in assessment.expectation) {
      return assessment.expectation.value;
    }
    return getSerializedExpectationValue(assessment.expectation.serialized_value.value);
  }

  return undefined;
};

export const isFeedbackAssessment = (assessment: Assessment): assessment is FeedbackAssessment => {
  return 'feedback' in assessment && Boolean(assessment.feedback);
};

export const isExpectationAssessment = (assessment: Assessment): assessment is ExpectationAssessment => {
  return 'expectation' in assessment && Boolean(assessment.expectation);
};

export const getSourceIcon = (source: Assessment['source']) => {
  switch (source.source_type) {
    case 'HUMAN':
      return UserIcon;
    case 'LLM_JUDGE':
      return SparkleIcon;
    default:
      return CodeIcon;
  }
};
