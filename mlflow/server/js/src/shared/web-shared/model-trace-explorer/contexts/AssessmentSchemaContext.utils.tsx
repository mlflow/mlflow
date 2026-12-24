import { isNil } from 'lodash';

import type { AssessmentSchema } from './AssessmentSchemaContext';
import { isInternalAssessmentName, NOTES_ASSESSMENT_NAME } from '../constants';
import type { Assessment } from '../ModelTrace.types';
import type { AssessmentFormInputDataType } from '../assessments-pane/AssessmentsPane.utils';
import { getAssessmentValue } from '../assessments-pane/utils';

export const MAX_RECENT_FEEDBACK_NAMES = 5;

export const isRecentHumanFeedback = (assessment: Assessment) =>
  'feedback' in assessment &&
  assessment.valid !== false &&
  assessment.source?.source_type === 'HUMAN' &&
  Boolean(assessment.assessment_name) &&
  !isInternalAssessmentName(assessment.assessment_name) &&
  assessment.assessment_name !== NOTES_ASSESSMENT_NAME;

const assessmentTime = (assessment: Assessment) => {
  const updatedAt = Date.parse(assessment.last_update_time);
  return Number.isNaN(updatedAt) ? Date.parse(assessment.create_time) || 0 : updatedAt;
};

export const getRecentFeedbackNames = (assessments: Assessment[]) =>
  [
    ...new Set(
      assessments
        .filter(isRecentHumanFeedback)
        .sort((a, b) => assessmentTime(b) - assessmentTime(a))
        .map((assessment) => assessment.assessment_name),
    ),
  ].slice(0, MAX_RECENT_FEEDBACK_NAMES);

// this function accepts a flat list of assessments (e.g. the result
// of tracesInfos.flatMap(info => info.assessments)), and returns a
// list of assessment schemas
export const parseAssessmentSchemas = (assessments: Assessment[]): AssessmentSchema[] => {
  // stores all schemas for which we can determine the data type
  const schemaMap: Record<string, AssessmentSchema> = Object.create(null);
  // stores all schemas with null / undefined values.
  // after parsing all values, we will merge the two,
  // keeping the data type from the schemaMap if it exists,
  // and using `boolean` if it does not.
  const nullsSchemaMap: Record<string, AssessmentSchema> = Object.create(null);

  for (const assessment of assessments) {
    if (
      'issue' in assessment ||
      isInternalAssessmentName(assessment.assessment_name) ||
      assessment.assessment_name === NOTES_ASSESSMENT_NAME ||
      schemaMap[assessment.assessment_name]
    ) {
      continue;
    }

    // NOTE: the getAssessmentValue function returns a serialized number as a number.
    // It does not parse other serialized JSON, and just returns it as a string.
    const value = getAssessmentValue(assessment);

    if (isNil(value)) {
      nullsSchemaMap[assessment.assessment_name] = {
        name: assessment.assessment_name,
        assessmentType: 'feedback' in assessment ? 'feedback' : 'expectation',
        dataType: 'boolean',
      };
      continue;
    }

    const isSerializedExpectation = 'expectation' in assessment && 'serialized_value' in assessment.expectation;

    let dataType: AssessmentFormInputDataType;
    switch (typeof value) {
      case 'string':
        dataType = isSerializedExpectation ? 'json' : 'string';
        break;
      case 'boolean':
        dataType = 'boolean';
        break;
      case 'number':
        dataType = 'number';
        break;
      // for unexpected types, just default to boolean
      default:
        dataType = 'boolean';
        break;
    }

    schemaMap[assessment.assessment_name] = {
      name: assessment.assessment_name,
      assessmentType: 'feedback' in assessment ? 'feedback' : 'expectation',
      dataType,
    };
  }

  // combine the two maps, keeping the data type from the schemaMap if it exists,
  for (const [assessmentName, schema] of Object.entries(nullsSchemaMap)) {
    if (!(assessmentName in schemaMap)) {
      schemaMap[assessmentName] = schema;
    }
  }

  return Object.values(schemaMap);
};
