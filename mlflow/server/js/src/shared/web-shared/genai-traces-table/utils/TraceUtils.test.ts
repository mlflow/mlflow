import { describe, it, expect } from '@jest/globals';
import { uniq } from 'lodash';

import type { ModelTraceInfoV3, ModelTraceLocationMlflowExperiment } from '../../model-trace-explorer/ModelTrace.types';
import { ModelTraceSpanType } from '../../model-trace-explorer/ModelTrace.types';

import {
  getRetrievedContextFromTrace,
  getTracesTagKeys,
  MLFLOW_INTERNAL_PREFIX,
  applyTraceInfoV3ToEvalEntry,
  getCustomMetadataKeyFromColumnId,
  createCustomMetadataColumnId,
  getTagKeyFromColumnId,
  createTagColumnId,
  convertTraceInfoV3ToRunEvalEntry,
  getSpansLocation,
  decodeOtelAnyValue,
  getSpanAttribute,
  isOtelAnyValue,
  convertFeedbackAssessmentToRunEvalAssessment,
} from './TraceUtils';
import { KnownEvaluationResultAssessmentName } from '../components/GenAiEvaluationTracesReview.utils';
import type { RunEvaluationResultAssessment, RunEvaluationTracesDataEntry } from '../types';

const makeTrace = (spans: any[], tags: Record<string, string> | undefined = undefined) =>
  ({
    info: { tags },
    data: { spans },
  }) as any; // Cast to any to avoid bringing full ModelTrace typings into the test

const makeAssessment = (name: string, rest: Partial<RunEvaluationResultAssessment>) =>
  ({
    name,
    ...rest,
  }) as Partial<RunEvaluationResultAssessment>; // Cast to any to keep the test lightweight

describe('getTracesTagKeys', () => {
  it('returns unique tag keys that do not start with the internal prefix', () => {
    const traces: any[] = [
      {
        tags: {
          tag1: 'value1',
          [`${MLFLOW_INTERNAL_PREFIX}secret`]: 'dont_include',
        },
      },
      {
        tags: {
          tag2: 'value2',
          tag1: 'differentValue', // duplicate key "tag1"
        },
      },
    ];

    // Expected keys: "tag1" and "tag2"
    const expected = uniq(['tag1', 'tag2']);
    const result = getTracesTagKeys(traces);
    expect(result.sort()).toEqual(expected.sort());
  });

  it('returns an empty array if no tags are present', () => {
    const traces: any[] = [{ traceInfo: { tags: {} } }, { traceInfo: undefined }];
    expect(getTracesTagKeys(traces)).toEqual([]);
  });

  it('ignores keys that are falsey', () => {
    const traces: any[] = [
      {
        tags: {
          '': 'empty', // falsey key
          tag3: 'value3',
        },
      },
    ];
    const result = getTracesTagKeys(traces);
    expect(result).toEqual(['tag3']);
  });
});

describe('convertFeedbackAssessmentToRunEvalAssessment', () => {
  it.each([
    { lastUpdateTime: '2026-01-01T00:00:02Z', expectedTimestamp: Date.parse('2026-01-01T00:00:02Z') },
    { lastUpdateTime: '', expectedTimestamp: Date.parse('2026-01-01T00:00:01Z') },
    { lastUpdateTime: 'invalid', expectedTimestamp: 0 },
  ])('preserves the feedback timestamp: $lastUpdateTime', ({ lastUpdateTime, expectedTimestamp }) => {
    const assessment = convertFeedbackAssessmentToRunEvalAssessment({
      assessment_id: 'assessment-1',
      assessment_name: 'quality',
      trace_id: 'trace-1',
      source: { source_type: 'LLM_JUDGE', source_id: 'judge-1' },
      create_time: '2026-01-01T00:00:01Z',
      last_update_time: lastUpdateTime,
      feedback: { value: 'pass' },
    });

    expect(assessment.timestamp).toBe(expectedTimestamp);
  });
});

describe('applyTraceInfoV3ToEvalEntry', () => {
  const dummyTraceInfo: ModelTraceInfoV3 = {
    trace_id: 'trace123',
    trace_location: {
      type: 'MLFLOW_EXPERIMENT',
      mlflow_experiment: { experiment_id: 'exp123' },
    },
    request_time: '2023-10-01T00:00:00Z',
    state: 'OK',
    client_request_id: 'client456',
    request: '{"messages": [{"content": "Hello"}]}',
    response: '{"data": "output"}',
    tags: { key1: 'value1' },
    trace_metadata: {},
    assessments: [
      // Expectation assessment: will be processed into targets.
      {
        assessment_id: 'exp123',
        trace_id: 'trace123',
        create_time: '2023-10-01T00:00:00Z',
        last_update_time: '2023-10-01T00:00:00Z',
        assessment_name: 'expTest',
        expectation: { value: 'Expected target' },
        error: undefined,
        metadata: {},
        rationale: '',
      } as any,
      // Feedback assessment: will be processed into responseAssessmentsByName.
      {
        assessment_id: 'feed123',
        trace_id: 'trace123',
        create_time: '2023-10-01T00:00:00Z',
        last_update_time: '2023-10-01T00:00:00Z',
        assessment_name: 'feedTest',
        feedback: { value: 5 },
        error: undefined,
        metadata: {},
        rationale: '',
        source: {
          source_type: 'HUMAN',
          source_id: 'me',
        },
      },
      // Overall assessment: will be processed into overallAssessments.
      {
        assessment_id: 'overall123',
        trace_id: 'trace123',
        create_time: '2023-10-01T00:00:00Z',
        last_update_time: '2023-10-01T00:00:00Z',
        assessment_name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
        feedback: { value: 'pass' },
        error: undefined,
        metadata: {
          root_cause_assessment: 'rootCause123',
          root_cause_rationale: 'rationale123',
          suggested_action: 'action123',
        },
        rationale: '',
        source: {
          source_type: 'LLM_JUDGE',
          source_id: 'databricks',
        },
      },
      // An assessment to ignore.
      {
        assessment_id: 'ignore123',
        trace_id: 'trace123',
        create_time: '2023-10-01T00:00:00Z',
        last_update_time: '2023-10-01T00:00:00Z',
        assessment_name: 'agent/latency_seconds',
        expectation: { value: 'ignore_me' },
        error: undefined,
        metadata: {},
        rationale: '',
      },
    ],
  };

  // Build a base RunEvaluationTracesDataEntry whose traceInfo is our dummy.
  const baseEvalEntry: RunEvaluationTracesDataEntry = {
    evaluationId: 'baseId',
    requestId: 'baseId',
    inputsId: 'baseId',
    inputsTitle: '',
    inputs: {},
    outputs: {},
    targets: {},
    overallAssessments: [],
    responseAssessmentsByName: {},
    metrics: {},
    retrievalChunks: [],
    traceInfo: dummyTraceInfo,
  };

  it('should correctly convert a complex TraceInfoV3 entry', () => {
    const input: RunEvaluationTracesDataEntry[] = [baseEvalEntry];

    // Call the function under test.
    const result = applyTraceInfoV3ToEvalEntry(input);
    expect(result).toHaveLength(1);

    // Build the expected output.
    const expected: RunEvaluationTracesDataEntry = {
      // Evaluation data is replaced by converted fields
      evaluationId: dummyTraceInfo.trace_id, // "trace123"
      fullTraceId: `trace:/${
        (dummyTraceInfo.trace_location as ModelTraceLocationMlflowExperiment).mlflow_experiment.experiment_id
      }/${dummyTraceInfo.trace_id}`,
      requestId: dummyTraceInfo.client_request_id || '', // "client456"
      inputsId: dummyTraceInfo.trace_id, // same as trace_id
      // inputsTitle should be the content of the last message in the "messages" array.
      inputsTitle: 'Hello',
      // inputs: parsed from the request field.
      inputs: { messages: [{ content: 'Hello' }] },
      // outputs: parsed from the response field.
      outputs: { response: { data: 'output' } },
      // targets: from the expectation assessment "expTest"
      targets: { expTest: 'Expected target' },
      // overallAssessments
      overallAssessments: [
        {
          name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
          timestamp: Date.parse('2023-10-01T00:00:00Z'),
          // The metadata is parsed into rootCauseAssessment and suggestedActions.
          rootCauseAssessment: {
            assessmentName: 'rootCause123',
            suggestedActions: 'action123',
          },
          stringValue: 'pass',
          booleanValue: undefined,
          numericValue: undefined,
          errorCode: undefined,
          errorMessage: undefined,
          rationale: 'rationale123',
          metadata: {
            root_cause_assessment: 'rootCause123',
            root_cause_rationale: 'rationale123',
            suggested_action: 'action123',
          },
          source: {
            sourceType: 'AI_JUDGE',
            sourceId: 'databricks',
            metadata: {},
          },
        },
      ],
      // responseAssessmentsByName: feedback assessment "feedTest" is processed.
      responseAssessmentsByName: {
        feedTest: [
          {
            name: 'feedTest',
            timestamp: Date.parse('2023-10-01T00:00:00Z'),
            // Since the feedback value is a string, it is assigned as stringValue.
            stringValue: undefined,
            booleanValue: undefined,
            numericValue: 5,
            errorCode: undefined,
            errorMessage: undefined,
            rationale: '',
            rootCauseAssessment: undefined,
            metadata: {},
            source: {
              sourceType: 'HUMAN',
              sourceId: 'me',
              metadata: {},
            },
          },
        ],
        overall_assessment: [
          {
            name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
            timestamp: Date.parse('2023-10-01T00:00:00Z'),
            // The metadata is parsed into rootCauseAssessment and suggestedActions.
            rootCauseAssessment: {
              assessmentName: 'rootCause123',
              suggestedActions: 'action123',
            },
            stringValue: 'pass',
            booleanValue: undefined,
            numericValue: undefined,
            errorCode: undefined,
            errorMessage: undefined,
            rationale: 'rationale123',
            metadata: {
              root_cause_assessment: 'rootCause123',
              root_cause_rationale: 'rationale123',
              suggested_action: 'action123',
            },
            source: {
              sourceType: 'AI_JUDGE',
              sourceId: 'databricks',
              metadata: {},
            },
          },
        ],
      },
      metrics: {},
      retrievalChunks: [],
      // The original traceInfo is preserved.
      traceInfo: dummyTraceInfo,
    };

    expect(result[0]).toEqual(expected);
  });

  it('should handle expectation assessment with mixed-type array values', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace456',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp456' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client789',
      request: '{}',
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [
        {
          assessment_id: 'mixed123',
          trace_id: 'trace456',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'mixedArray',
          expectation: { value: ['{"key": "val"}', true, 42, { obj: 'value' }] },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
        } as any,
      ],
    };

    const evalEntry: RunEvaluationTracesDataEntry = {
      ...baseEvalEntry,
      traceInfo,
    };

    const result = applyTraceInfoV3ToEvalEntry([evalEntry]);

    // String should be parsed, non-strings should be preserved
    expect(result[0].targets['mixedArray']).toEqual([{ key: 'val' }, true, 42, { obj: 'value' }]);
  });

  it('should handle expectation assessment with boolean value', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace789',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp789' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client999',
      request: '{}',
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [
        {
          assessment_id: 'bool123',
          trace_id: 'trace789',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'booleanValue',
          expectation: { value: true },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
        } as any,
      ],
    };

    const evalEntry: RunEvaluationTracesDataEntry = {
      ...baseEvalEntry,
      traceInfo,
    };

    const result = applyTraceInfoV3ToEvalEntry([evalEntry]);

    // Boolean should be preserved
    expect(result[0].targets['booleanValue']).toBe(true);
  });

  it('should handle expectation assessment with numeric value', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace999',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp999' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client111',
      request: '{}',
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [
        {
          assessment_id: 'num123',
          trace_id: 'trace999',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'numericValue',
          expectation: { value: 3.14 },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
        } as any,
      ],
    };

    const evalEntry: RunEvaluationTracesDataEntry = {
      ...baseEvalEntry,
      traceInfo,
    };

    const result = applyTraceInfoV3ToEvalEntry([evalEntry]);

    // Number should be preserved
    expect(result[0].targets['numericValue']).toBe(3.14);
  });

  it('should filter out invalid assessments (valid === false)', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_invalid',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_invalid' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_invalid',
      request: '{}',
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [
        {
          assessment_id: 'exp_valid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'validExpectation',
          expectation: { value: 'Should be included' },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
          // valid is undefined, should be treated as valid
        } as any,
        {
          assessment_id: 'exp_invalid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'invalidExpectation',
          expectation: { value: 'Should NOT be included' },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
          valid: false, // This assessment has been overridden
        } as any,
        {
          assessment_id: 'feed_valid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'validFeedback',
          expectation: undefined,
          feedback: { value: 'yes' },
          error: undefined,
          metadata: {},
          rationale: '',
          valid: true, // Explicitly valid
          source: {
            source_type: 'AI_JUDGE',
            source_id: 'judge1',
          },
        },
        {
          assessment_id: 'feed_invalid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'invalidFeedback',
          expectation: undefined,
          feedback: { value: 'no' },
          error: undefined,
          metadata: {},
          rationale: '',
          valid: false, // This assessment has been overridden
          source: {
            source_type: 'AI_JUDGE',
            source_id: 'judge1',
          },
        },
        {
          assessment_id: 'overall_valid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
          expectation: undefined,
          feedback: { value: 'pass' },
          error: undefined,
          metadata: {},
          rationale: '',
          valid: true,
          source: {
            source_type: 'HUMAN',
            source_id: 'user123',
          },
        },
        {
          assessment_id: 'overall_invalid',
          trace_id: 'trace_invalid',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
          expectation: undefined,
          feedback: { value: 'fail' },
          error: undefined,
          metadata: {},
          rationale: '',
          valid: false, // This overall assessment was overridden
          source: {
            source_type: 'AI_JUDGE',
            source_id: 'judge1',
          },
        },
      ],
    };

    const evalEntry: RunEvaluationTracesDataEntry = {
      ...baseEvalEntry,
      traceInfo,
    };

    const result = applyTraceInfoV3ToEvalEntry([evalEntry]);

    // Valid expectation should be in targets
    expect(result[0].targets.validExpectation).toBe('Should be included');

    // Invalid expectation should NOT be in targets
    expect(result[0].targets.invalidExpectation).toBeUndefined();

    // Valid feedback should be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName.validFeedback).toHaveLength(1);
    expect(result[0].responseAssessmentsByName.validFeedback[0].stringValue).toBe('yes');

    // Invalid feedback should NOT be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName.invalidFeedback).toBeUndefined();
    // Valid overall assessment should be present
    expect(result[0].overallAssessments).toHaveLength(1);
    expect(result[0].overallAssessments[0].stringValue).toBe('pass');
    expect(result[0].overallAssessments[0].source?.sourceType).toBe('HUMAN');

    // Invalid overall assessment should NOT be in overallAssessments
    // (we verify by checking length is 1, not 2)
    expect(result[0].overallAssessments).toHaveLength(1);

    // Valid overall assessment should also be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName[KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT]).toHaveLength(1);
    expect(
      result[0].responseAssessmentsByName[KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT][0].stringValue,
    ).toBe('pass');
  });

  it('should include session-level assessments in responseAssessmentsByName for table display', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_session',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_session' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_session',
      request: '{}',
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [
        // Trace-level expectation assessment
        {
          assessment_id: 'exp_trace',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'traceLevelExpectation',
          expectation: { value: 'Should be included' },
          feedback: undefined,
          error: undefined,
          metadata: {},
          rationale: '',
        } as any,
        // Session-level expectation assessment
        {
          assessment_id: 'exp_session',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'sessionLevelExpectation',
          expectation: { value: 'Session level target' },
          feedback: undefined,
          error: undefined,
          metadata: {
            'mlflow.trace.session': 'session-123',
          },
          rationale: '',
        } as any,
        // Trace-level feedback assessment
        {
          assessment_id: 'feed_trace',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'traceLevelFeedback',
          expectation: undefined,
          feedback: { value: 'good' },
          error: undefined,
          metadata: {},
          rationale: '',
          source: {
            source_type: 'HUMAN',
            source_id: 'user1',
          },
        },
        // Session-level feedback assessment
        {
          assessment_id: 'feed_session',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: 'sessionLevelFeedback',
          expectation: undefined,
          feedback: { value: 'bad' },
          error: undefined,
          metadata: {
            'mlflow.trace.session': 'session-123',
          },
          rationale: '',
          source: {
            source_type: 'HUMAN',
            source_id: 'user1',
          },
        },
        // Trace-level overall assessment
        {
          assessment_id: 'overall_trace',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
          expectation: undefined,
          feedback: { value: 'pass' },
          error: undefined,
          metadata: {},
          rationale: 'Looks good',
          source: {
            source_type: 'AI_JUDGE',
            source_id: 'judge1',
          },
        },
        // Session-level overall assessment
        {
          assessment_id: 'overall_session',
          trace_id: 'trace_session',
          create_time: '2023-10-01T00:00:00Z',
          last_update_time: '2023-10-01T00:00:00Z',
          assessment_name: KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT,
          expectation: undefined,
          feedback: { value: 'fail' },
          error: undefined,
          metadata: {
            'mlflow.trace.session': 'session-456',
          },
          rationale: 'Session level issue',
          source: {
            source_type: 'AI_JUDGE',
            source_id: 'judge1',
          },
        },
      ],
    };

    const evalEntry: RunEvaluationTracesDataEntry = {
      ...baseEvalEntry,
      traceInfo,
    };

    const result = applyTraceInfoV3ToEvalEntry([evalEntry]);

    // Trace-level expectation should be in targets
    expect(result[0].targets['traceLevelExpectation']).toBe('Should be included');

    // Session-level expectation should also be in targets
    expect(result[0].targets['sessionLevelExpectation']).toBe('Session level target');

    // Trace-level feedback should be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName['traceLevelFeedback']).toHaveLength(1);
    expect(result[0].responseAssessmentsByName['traceLevelFeedback'][0].stringValue).toBe('good');

    // Session-level feedback should also be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName['sessionLevelFeedback']).toHaveLength(1);
    expect(result[0].responseAssessmentsByName['sessionLevelFeedback'][0].stringValue).toBe('bad');

    // Both trace-level and session-level overall assessments should be present
    expect(result[0].overallAssessments).toHaveLength(2);
    expect(result[0].overallAssessments[0].stringValue).toBe('pass');
    expect(result[0].overallAssessments[0].rationale).toBe('Looks good');
    expect(result[0].overallAssessments[1].stringValue).toBe('fail');
    expect(result[0].overallAssessments[1].rationale).toBe('Session level issue');

    // Both overall assessments should also be in responseAssessmentsByName
    expect(result[0].responseAssessmentsByName[KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT]).toHaveLength(2);
    expect(
      result[0].responseAssessmentsByName[KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT][0].stringValue,
    ).toBe('pass');
    expect(
      result[0].responseAssessmentsByName[KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT][1].stringValue,
    ).toBe('fail');
  });
});

describe('convertTraceInfoV3ToRunEvalEntry', () => {
  it('keeps a request field for JSON null input', () => {
    const result = convertTraceInfoV3ToRunEvalEntry({
      trace_id: 'trace_null_input',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_null_input' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      request_preview: 'null',
      tags: {},
      trace_metadata: {},
    });

    expect(result.inputs).toEqual({ request: 'null' });
    expect(result.inputsTitle).toBe('null');
  });
  it('should extract user message from Langchain format input using request_preview', () => {
    const langchainRequest = JSON.stringify([
      [
        {
          content: 'How to use Databricks?',
          additional_kwargs: {},
          response_metadata: {},
          type: 'human',
          name: null,
          id: null,
        },
      ],
    ]);

    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_langchain',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_langchain' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_langchain',
      request_preview: langchainRequest,
      response_preview: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [],
    };

    const result = convertTraceInfoV3ToRunEvalEntry(traceInfo);

    expect(result.inputsTitle).toEqual('How to use Databricks?');
  });

  it('should extract user message from OpenAI format input using request_preview', () => {
    const openaiRequest = JSON.stringify({
      messages: [
        { role: 'system', content: 'You are a helpful assistant' },
        { role: 'user', content: 'Hello there' },
      ],
    });

    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_openai',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_openai' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_openai',
      request_preview: openaiRequest,
      response_preview: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [],
    };

    const result = convertTraceInfoV3ToRunEvalEntry(traceInfo);

    expect(result.inputsTitle).toEqual('Hello there');
  });

  it('should fallback to deprecated request field when request_preview is not available', () => {
    const openaiRequest = JSON.stringify({
      messages: [{ role: 'user', content: 'Using deprecated request field' }],
    });

    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_deprecated',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_deprecated' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_deprecated',
      request: openaiRequest,
      response: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [],
    };

    const result = convertTraceInfoV3ToRunEvalEntry(traceInfo);

    expect(result.inputsTitle).toEqual('Using deprecated request field');
  });

  it('should fallback to stringified JSON for unknown formats', () => {
    const unknownRequest = JSON.stringify({ custom: 'data', values: [1, 2, 3] });

    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace_unknown',
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp_unknown' } },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client_unknown',
      request_preview: unknownRequest,
      response_preview: '{}',
      tags: {},
      trace_metadata: {},
      assessments: [],
    };

    const result = convertTraceInfoV3ToRunEvalEntry(traceInfo);

    expect(result.inputsTitle).toContain('"custom"');
    expect(result.inputsTitle).toContain('"data"');
  });
});

describe('getRetrievedContextFromTrace', () => {
  it('returns undefined when trace is nil', () => {
    expect(getRetrievedContextFromTrace({}, undefined)).toBeUndefined();
  });

  it('returns an empty array when no retriever spans exist', () => {
    const traceWithoutRetriever = makeTrace([
      {
        attributes: { 'mlflow.spanType': JSON.stringify('LLM') },
      },
    ]);

    expect(getRetrievedContextFromTrace({}, traceWithoutRetriever)).toEqual([]);
  });

  it('returns an empty array when retriever span has no outputs', () => {
    const spanMissingOutputs = {
      attributes: {
        'mlflow.spanType': JSON.stringify(ModelTraceSpanType.RETRIEVER),
      },
    };
    const trace = makeTrace([spanMissingOutputs]);

    expect(getRetrievedContextFromTrace({}, trace)).toEqual([]);
  });

  it('parses outputs and filters assessments by chunk index', () => {
    /* ---------- minimal trace with one LLM span + one RETRIEVER span -------- */
    const trace = {
      info: {},
      data: {
        spans: [
          {
            attributes: {
              'mlflow.spanType': 'LLM', // non‑retrieval span, don't JSON.stringify it to verify it doesn't throw an error
            },
          },
          {
            attributes: {
              'mlflow.spanType': JSON.stringify(ModelTraceSpanType.RETRIEVER),
              'mlflow.spanOutputs': JSON.stringify([
                {
                  page_content: 'Document 1',
                  metadata: { doc_uri: 's3://mybucket/doc1' },
                },
                {
                  page_content: 'Document 2',
                  metadata: { doc_uri: 's3://mybucket/doc2' },
                },
              ]),
            },
          },
        ],
      },
    } as any;

    /* ---------- assessments: two chunk‑specific + one generic --------------- */
    const responseAssessmentsByName: any = {
      chunk_relevance: [
        makeAssessment('chunk_relevance', {
          stringValue: 'yes',
          metadata: { span_output_key: '0' },
        }),
        makeAssessment('chunk_relevance', {
          stringValue: 'no',
          metadata: { span_output_key: '1' },
        }),
      ],
      relevance: [makeAssessment('relevance', {})], // no span_output_key → filtered out
    };

    const result = getRetrievedContextFromTrace(responseAssessmentsByName, trace);

    /* ---------- assertions -------------------------------------------------- */
    expect(result).toHaveLength(2);

    // Chunk 0
    expect(result?.[0].docUrl).toBe('s3://mybucket/doc1');
    expect(result?.[0].content).toBe('Document 1');
    expect(result?.[0].retrievalAssessmentsByName?.['chunk_relevance']).toHaveLength(1);
    expect(result?.[0].retrievalAssessmentsByName?.['chunk_relevance']?.[0].stringValue).toBe('yes');
    expect(result?.[0].retrievalAssessmentsByName?.['relevance']).toBeUndefined();

    // Chunk 1
    expect(result?.[1].docUrl).toBe('s3://mybucket/doc2');
    expect(result?.[1].content).toBe('Document 2');
    expect(result?.[1].retrievalAssessmentsByName?.['chunk_relevance']).toHaveLength(1);
    expect(result?.[1].retrievalAssessmentsByName?.['chunk_relevance']?.[0].stringValue).toBe('no');
    expect(result?.[1].retrievalAssessmentsByName?.['relevance']).toBeUndefined();
  });
});

describe('getCustomMetadataKeyFromColumnId', () => {
  it('extracts metadata key from column ID', () => {
    expect(getCustomMetadataKeyFromColumnId('custom_metadata:user_id')).toBe('user_id');
    expect(getCustomMetadataKeyFromColumnId('custom_metadata:environment')).toBe('environment');
    expect(getCustomMetadataKeyFromColumnId('custom_metadata:deployment_version')).toBe('deployment_version');
  });

  it('handles column IDs with multiple colons', () => {
    expect(getCustomMetadataKeyFromColumnId('custom_metadata:user:profile:id')).toBe('user:profile:id');
  });

  it('returns empty string for invalid column ID', () => {
    expect(getCustomMetadataKeyFromColumnId('custom_metadata:')).toBe('');
    expect(getCustomMetadataKeyFromColumnId('custom_metadata')).toBe('custom_metadata');
  });

  it('handles edge cases', () => {
    expect(getCustomMetadataKeyFromColumnId('')).toBe('');
    expect(getCustomMetadataKeyFromColumnId('invalid:format')).toBe('format');
  });
});

describe('createCustomMetadataColumnId', () => {
  it('creates column ID from metadata key', () => {
    expect(createCustomMetadataColumnId('user_id')).toBe('custom_metadata:user_id');
    expect(createCustomMetadataColumnId('environment')).toBe('custom_metadata:environment');
    expect(createCustomMetadataColumnId('deployment_version')).toBe('custom_metadata:deployment_version');
  });

  it('handles metadata keys with special characters', () => {
    expect(createCustomMetadataColumnId('user-id')).toBe('custom_metadata:user-id');
    expect(createCustomMetadataColumnId('user_id_123')).toBe('custom_metadata:user_id_123');
    expect(createCustomMetadataColumnId('user.id')).toBe('custom_metadata:user.id');
  });

  it('handles empty metadata key', () => {
    expect(createCustomMetadataColumnId('')).toBe('custom_metadata:');
  });
});

describe('Custom Metadata Column ID Round Trip', () => {
  it('should be able to create and extract metadata keys correctly', () => {
    const testKeys = ['user_id', 'environment', 'deployment_version', 'custom_field_123'];

    testKeys.forEach((key) => {
      const columnId = createCustomMetadataColumnId(key);
      const extractedKey = getCustomMetadataKeyFromColumnId(columnId);
      expect(extractedKey).toBe(key);
    });
  });

  it('should be able to create and extract tag keys correctly', () => {
    const testKeys = ['user_id', 'environment', 'deployment_version', 'custom_field_123'];

    testKeys.forEach((key) => {
      const columnId = createTagColumnId(key);
      const extractedKey = getTagKeyFromColumnId(columnId);
      expect(extractedKey).toBe(key);
    });
  });
});

describe('Custom Metadata Integration', () => {
  it('should handle trace metadata with custom fields', () => {
    const traceWithCustomMetadata: ModelTraceInfoV3 = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client456',
      request: '{"messages": [{"content": "Hello"}]}',
      response: '{"data": "output"}',
      tags: { key1: 'value1' },
      trace_metadata: {
        'mlflow.source.name': 'mlflow_field', // Should be filtered out
        user_id: 'custom_user_123',
        environment: 'production',
        deployment_version: 'v1.2.3',
        custom_field: 'custom_value',
      },
      assessments: [],
    };

    // Test that custom metadata fields are accessible
    expect(traceWithCustomMetadata.trace_metadata?.['user_id']).toBe('custom_user_123');
    expect(traceWithCustomMetadata.trace_metadata?.['environment']).toBe('production');
    expect(traceWithCustomMetadata.trace_metadata?.['deployment_version']).toBe('v1.2.3');
    expect(traceWithCustomMetadata.trace_metadata?.['custom_field']).toBe('custom_value');

    // Test that mlflow fields are present but should be filtered
    expect(traceWithCustomMetadata.trace_metadata?.['mlflow.source.name']).toBe('mlflow_field');
  });

  it('should handle trace metadata with no custom fields', () => {
    const traceWithOnlyMlflowMetadata: ModelTraceInfoV3 = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client456',
      request: '{"messages": [{"content": "Hello"}]}',
      response: '{"data": "output"}',
      tags: { key1: 'value1' },
      trace_metadata: {
        'mlflow.source.name': 'mlflow_field',
        'mlflow.traceInputs': '{"input": "data"}',
        'mlflow.traceOutputs': '{"output": "data"}',
      },
      assessments: [],
    };

    // Test that only mlflow fields are present
    expect(traceWithOnlyMlflowMetadata.trace_metadata?.['mlflow.source.name']).toBe('mlflow_field');
    expect(traceWithOnlyMlflowMetadata.trace_metadata?.['mlflow.traceInputs']).toBe('{"input": "data"}');
    expect(traceWithOnlyMlflowMetadata.trace_metadata?.['mlflow.traceOutputs']).toBe('{"output": "data"}');
  });

  it('should handle trace with no metadata', () => {
    const traceWithNoMetadata: ModelTraceInfoV3 = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      client_request_id: 'client456',
      request: '{"messages": [{"content": "Hello"}]}',
      response: '{"data": "output"}',
      tags: { key1: 'value1' },
      // trace_metadata is undefined
      assessments: [],
    } as any;

    expect(traceWithNoMetadata.trace_metadata).toBeUndefined();
  });
});

describe('getSpansLocation', () => {
  it('returns undefined when traceInfo is undefined', () => {
    expect(getSpansLocation(undefined)).toBeUndefined();
  });

  it('returns undefined when traceInfo.tags is undefined', () => {
    const traceInfo = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      // tags is undefined
    } as any;

    expect(getSpansLocation(traceInfo)).toBeUndefined();
  });

  it('returns undefined when traceInfo.tags is null', () => {
    const traceInfo = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      tags: null,
    } as any;

    expect(getSpansLocation(traceInfo)).toBeUndefined();
  });

  it('returns undefined when tags exist but spansLocation tag is not present', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      tags: { someOtherTag: 'value' },
    } as any;

    expect(getSpansLocation(traceInfo)).toBeUndefined();
  });

  it('returns the spans location when the tag is present', () => {
    const traceInfo: ModelTraceInfoV3 = {
      trace_id: 'trace123',
      trace_location: {
        type: 'MLFLOW_EXPERIMENT',
        mlflow_experiment: { experiment_id: 'exp123' },
      },
      request_time: '2023-10-01T00:00:00Z',
      state: 'OK',
      tags: { 'mlflow.trace.spansLocation': 'TRACKING_STORE' },
    } as any;

    expect(getSpansLocation(traceInfo)).toBe('TRACKING_STORE');
  });
});

describe('decodeOtelAnyValue', () => {
  it('decodes primitive values', () => {
    expect(decodeOtelAnyValue({ string_value: 'hello' })).toBe('hello');
    expect(decodeOtelAnyValue({ bool_value: false })).toBe(false);
    expect(decodeOtelAnyValue({ int_value: 42 })).toBe(42);
    expect(decodeOtelAnyValue({ int_value: '9007199254740000' })).toBe(9007199254740000);
    // int64 strings beyond the safe integer range are kept as strings to avoid losing precision
    expect(decodeOtelAnyValue({ int_value: '9007199254740993' })).toBe('9007199254740993');
    expect(decodeOtelAnyValue({ double_value: 3.14 })).toBe(3.14);
    expect(decodeOtelAnyValue({ bytes_value: 'aGVsbG8=' })).toBe('aGVsbG8=');
  });

  it('decodes unset values to null', () => {
    expect(decodeOtelAnyValue(undefined)).toBeNull();
    expect(decodeOtelAnyValue({})).toBeNull();
  });

  it('recursively decodes kvlist and array values', () => {
    expect(
      decodeOtelAnyValue({
        kvlist_value: {
          values: [
            {
              key: 'messages',
              value: {
                array_value: {
                  values: [
                    {
                      kvlist_value: {
                        values: [
                          { key: 'role', value: { string_value: 'user' } },
                          { key: 'content', value: { string_value: 'How are you?' } },
                        ],
                      },
                    },
                  ],
                },
              },
            },
            // null fields are serialized as kvlist entries without a value
            { key: 'stop' },
          ],
        },
      }),
    ).toEqual({
      messages: [{ role: 'user', content: 'How are you?' }],
      stop: null,
    });
  });

  it('decodes empty kvlist and array values', () => {
    expect(decodeOtelAnyValue({ kvlist_value: {} })).toEqual({});
    expect(decodeOtelAnyValue({ array_value: {} })).toEqual([]);
  });
});

describe('isOtelAnyValue', () => {
  it('returns true for OTLP AnyValue shapes', () => {
    expect(isOtelAnyValue({ string_value: 'hello' })).toBe(true);
    expect(isOtelAnyValue({ kvlist_value: { values: [] } })).toBe(true);
    expect(isOtelAnyValue({ array_value: { values: [] } })).toBe(true);
    // an empty object is how OTLP represents null
    expect(isOtelAnyValue({})).toBe(true);
  });

  it('returns false for other values', () => {
    expect(isOtelAnyValue('hello')).toBe(false);
    expect(isOtelAnyValue(42)).toBe(false);
    expect(isOtelAnyValue(null)).toBe(false);
    expect(isOtelAnyValue([])).toBe(false);
    expect(isOtelAnyValue({ custom_field: 'value' })).toBe(false);
  });
});

describe('getSpanAttribute', () => {
  it('returns values from V3 flat object attributes', () => {
    expect(getSpanAttribute({ 'mlflow.spanInputs': '{"x": 10}' }, 'mlflow.spanInputs')).toBe('{"x": 10}');
  });

  it('decodes typed values from OTLP array attributes', () => {
    const attributes = [
      { key: 'mlflow.spanType', value: { string_value: 'LLM' } },
      {
        key: 'mlflow.spanInputs',
        value: {
          kvlist_value: {
            values: [{ key: 'question', value: { string_value: 'How are you?' } }],
          },
        },
      },
    ] as any;

    expect(getSpanAttribute(attributes, 'mlflow.spanType')).toBe('LLM');
    expect(getSpanAttribute(attributes, 'mlflow.spanInputs')).toEqual({ question: 'How are you?' });
    expect(getSpanAttribute(attributes, 'nonexistent')).toBeUndefined();
  });
});
