import { describe, expect, it } from '@jest/globals';
import type {
  ExpectationAssessment,
  FeedbackAssessment,
} from '@databricks/web-shared/model-trace-explorer/v2/ModelTrace.types';

import { getTraceSchemaAnswers, getTraceSchemaValue, isValidTraceSchemaValue } from './traceSchemaAnswers';
import type { LabelSchema } from './types';

const schema: LabelSchema = {
  schema_id: 'schema-1',
  experiment_id: '1',
  name: 'Correct',
  type: 'FEEDBACK',
  input: { pass_fail: { positive_label: 'Yes', negative_label: 'No' } },
};
const answer: FeedbackAssessment = {
  assessment_id: 'a-1',
  assessment_name: schema.name,
  trace_id: 'trace-1',
  source: { source_id: 'reviewer', source_type: 'HUMAN' },
  feedback: { value: false },
  create_time: '2026-02-01T12:00:00Z',
  last_update_time: '2026-02-01T12:00:00Z',
};

describe('trace schema answers', () => {
  it('finds the latest matching human trace answer alongside scorer, span and session assessments', () => {
    const recent = { ...answer, assessment_id: 'recent', last_update_time: '2026-02-02T12:00:00Z' };
    const later = { ...answer, last_update_time: '2026-02-03T12:00:00Z' };
    const answers = getTraceSchemaAnswers(
      'trace-1',
      [schema],
      [
        recent,
        answer,
        { ...later, feedback: { value: 'mostly right' } },
        { ...later, span_id: 'span-1' },
        { ...later, trace_id: 'trace-2' },
        { ...later, metadata: { 'mlflow.trace.session': 'session-1' } },
        { ...later, metadata: { 'mlflow.labelSchemaId': 'deleted-schema' } },
        { ...later, source: { source_id: 'reviewer', source_type: 'LLM_JUDGE' } },
        { ...later, source: { source_id: 'User', source_type: 'HUMAN' } },
      ],
      'reviewer',
    );
    expect(answers.get(schema.schema_id)).toEqual(recent);
  });

  it('reopens a stored multi-select expectation for the no-auth reviewer', () => {
    const question: LabelSchema = {
      ...schema,
      type: 'EXPECTATION',
      input: { categorical: { options: ['Alpha', 'Gamma'], multi_select: true } },
    };
    const saved: ExpectationAssessment = {
      assessment_id: answer.assessment_id,
      assessment_name: question.name,
      trace_id: answer.trace_id,
      source: { source_id: 'User', source_type: 'HUMAN' },
      create_time: answer.create_time,
      last_update_time: answer.last_update_time,
      expectation: { serialized_value: { value: '["Alpha", "Gamma"]', serialization_format: 'JSON_FORMAT' } },
    };
    expect(getTraceSchemaValue(saved)).toEqual(['Alpha', 'Gamma']);
    expect(getTraceSchemaAnswers('trace-1', [question], [saved], 'default', true).get(schema.schema_id)).toBe(saved);
    expect(getTraceSchemaAnswers('trace-1', [question], [saved], 'default').size).toBe(0);
  });

  it('accepts false and zero and enforces authored input constraints', () => {
    expect(isValidTraceSchemaValue(schema.input, false)).toBe(true);
    expect(isValidTraceSchemaValue(schema.input, 'false')).toBe(false);
    expect(isValidTraceSchemaValue({ numeric: { min_value: 0 } }, 0)).toBe(true);
    expect(isValidTraceSchemaValue({ numeric: { min_value: 0 } }, -1)).toBe(false);
    expect(isValidTraceSchemaValue({ text: { max_length: 4 } }, 'abcde')).toBe(false);
    expect(isValidTraceSchemaValue({ categorical: { options: ['A'], multi_select: true } }, ['A'])).toBe(true);
    expect(isValidTraceSchemaValue({ categorical: { options: ['A'], multi_select: true } }, ['B'])).toBe(false);
  });
});
