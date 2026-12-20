import { SESSION_ID_METADATA_KEY } from '@databricks/web-shared/model-trace-explorer/constants';
import type { Assessment } from '@databricks/web-shared/model-trace-explorer/v2/ModelTrace.types';

import type { LabelSchema, LabelSchemaInput } from './types';
import type { LabelSchemaValue } from './widgets/LabelSchemaInputRenderer';

export const SCHEMA_ID_METADATA_KEY = 'mlflow.labelSchemaId';

export const isValidTraceSchemaValue = (
  input: LabelSchemaInput,
  value: LabelSchemaValue,
): value is NonNullable<LabelSchemaValue> => {
  if (input.pass_fail) {
    return typeof value === 'boolean';
  }
  if (input.numeric) {
    return (
      typeof value === 'number' &&
      Number.isFinite(value) &&
      value >= (input.numeric.min_value ?? -Infinity) &&
      value <= (input.numeric.max_value ?? Infinity)
    );
  }
  if (input.categorical) {
    const { options, multi_select } = input.categorical;
    return multi_select
      ? Array.isArray(value) && value.length > 0 && value.every((item) => options.includes(item))
      : typeof value === 'string' && options.includes(value);
  }
  return Boolean(
    input.text && typeof value === 'string' && value && value.length <= (input.text.max_length ?? Infinity),
  );
};

export const getTraceSchemaAnswers = (
  traceId: string,
  schemas: LabelSchema[],
  assessments: Assessment[],
  sourceId?: string,
) => {
  const byName = new Map(schemas.map((schema) => [schema.name, schema]));
  const answers = new Map<string, Assessment>();
  if (!sourceId) return answers;
  for (const assessment of assessments) {
    if (
      assessment.trace_id !== traceId ||
      assessment.valid === false ||
      assessment.span_id ||
      assessment.metadata?.[SESSION_ID_METADATA_KEY] ||
      assessment.source.source_type !== 'HUMAN' ||
      assessment.source.source_id !== sourceId
    ) {
      continue;
    }
    const schema = byName.get(assessment.assessment_name);
    if (!schema) {
      continue;
    }
    const schemaId = assessment.metadata?.[SCHEMA_ID_METADATA_KEY];
    const kindMatches =
      schema.type === 'FEEDBACK'
        ? 'feedback' in assessment && !assessment.feedback?.error
        : 'expectation' in assessment;
    if (!kindMatches || (schemaId && schemaId !== schema.schema_id)) {
      continue;
    }
    const current = answers.get(schema.schema_id);
    if (!current || assessment.last_update_time >= current.last_update_time) {
      answers.set(schema.schema_id, assessment);
    }
  }
  return answers;
};
