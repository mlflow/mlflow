import { describe, it, expect, jest } from '@jest/globals';

import type { ThemeType } from '@databricks/design-system';
import { I18nUtils } from '@databricks/i18n';

import { convertFeedbackAssessmentToRunEvalAssessment } from './TraceUtils';
import {
  buildAggregatesFromCountMetrics,
  ERROR_KEY,
  getAssessmentAggregateOverallFraction,
  getAssessmentInfos,
  getAssessmentNumericAggregates,
  getBarChartData,
  getUniqueValueCountsBySourceId,
} from './AggregationUtils';
import {
  ASSESSMENT_SESSION_METADATA_KEY,
  INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE,
} from '../../model-trace-explorer/constants';
import type {
  AssessmentAggregates,
  AssessmentDType,
  AssessmentInfo,
  AssessmentRunCounts,
  AssessmentValueType,
  RunEvaluationResultAssessment,
  RunEvaluationResultAssessmentSource,
  RunEvaluationTracesDataEntry,
  RunEvaluationTracesRetrievalChunk,
} from '../types';

describe('getAssessmentInfos', () => {
  function makeTracesFromAssessments(
    assessmentData: {
      overallAssessments?: RunEvaluationResultAssessment[];
      responseAssessmentsByName?: Record<string, RunEvaluationResultAssessment[]>;
      retrievalChunks?: RunEvaluationTracesRetrievalChunk[];
    }[],
  ): RunEvaluationTracesDataEntry[] {
    return assessmentData.map((entry, index) => ({
      evaluationId: `eval-${index}`,
      requestId: `req-${index}`,
      inputs: {},
      inputsId: `inputs-${index}`,
      outputs: {},
      targets: {},
      overallAssessments: entry.overallAssessments || [],
      responseAssessmentsByName: entry.responseAssessmentsByName || {},
      metrics: {},
      retrievalChunks: entry.retrievalChunks,
    }));
  }

  const intl = I18nUtils.createIntlWithLocale();

  it('should correctly determine assessment data types across multiple rows', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes', rationale: 'Meets criteria' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', numericValue: 0.85 }],
          boolAssessment: [{ name: 'boolAssessment', booleanValue: true }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no', rationale: 'Fails criteria' }],
        responseAssessmentsByName: {
          stringAssessment: [{ name: 'stringAssessment', stringValue: 'partial' }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          dtype: 'pass-fail',
          uniqueValues: new Set(['yes', 'no']),
        }),
        expect.objectContaining({
          name: 'numericAssessment',
          dtype: 'numeric',
          uniqueValues: new Set([0.85]),
        }),
        expect.objectContaining({
          name: 'boolAssessment',
          dtype: 'boolean',
          uniqueValues: new Set([true]),
        }),
        expect.objectContaining({
          name: 'stringAssessment',
          dtype: 'string',
          uniqueValues: new Set(['partial']),
        }),
      ]),
    );
  });

  it('handles assessments with failures', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes', rationale: 'Meets criteria' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', numericValue: 0.85 }],
          errorAssessment: [{ name: 'errorAssessment', errorMessage: 'Error message' }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no', rationale: 'Fails criteria' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', errorMessage: 'Error message' }],
          stringAssessment: [{ name: 'stringAssessment', stringValue: 'partial' }],
          errorAssessment: [{ name: 'errorAssessment', errorMessage: 'Error message again' }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          dtype: 'pass-fail',
          uniqueValues: new Set(['yes', 'no']),
        }),
        expect.objectContaining({
          name: 'numericAssessment',
          dtype: 'numeric',
          uniqueValues: new Set([0.85]),
        }),
        expect.objectContaining({
          name: 'errorAssessment',
          dtype: 'unknown',
          uniqueValues: new Set(),
        }),
        expect.objectContaining({
          name: 'stringAssessment',
          dtype: 'string',
          uniqueValues: new Set(['partial', undefined]),
        }),
      ]),
    );
  });

  it('should correctly set isRetrievalAssessment if any rows has retrieval assessment', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes', rationale: 'Meets criteria' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', numericValue: 0.85 }],
          boolAssessment: [{ name: 'boolAssessment', booleanValue: true }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no', rationale: 'Fails criteria' }],
        responseAssessmentsByName: {
          stringAssessment: [{ name: 'stringAssessment', stringValue: 'partial' }],
        },
        retrievalChunks: [
          {
            content: 'retrieval content',
            docUrl: 'retrieval-doc-url',
            retrievalAssessmentsByName: { chunk_relevance: [{ name: 'chunk_relevance', stringValue: 'yes' }] },
          },
        ],
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          dtype: 'pass-fail',
          uniqueValues: new Set(['yes', 'no']),
        }),
        expect.objectContaining({
          name: 'numericAssessment',
          dtype: 'numeric',
          uniqueValues: new Set([0.85]),
        }),
        expect.objectContaining({
          name: 'boolAssessment',
          dtype: 'boolean',
          uniqueValues: new Set([true]),
        }),
        expect.objectContaining({
          name: 'stringAssessment',
          dtype: 'string',
          uniqueValues: new Set(['partial']),
        }),
        expect.objectContaining({
          name: 'chunk_relevance',
          dtype: 'pass-fail',
          isRetrievalAssessment: true,
          uniqueValues: new Set(['yes']),
        }),
      ]),
    );
  });

  it('should determine assessment data type as string for a mix of numeric and boolean rows', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes' }],
        responseAssessmentsByName: {
          sharedAssessment: [{ name: 'sharedAssessment', booleanValue: true }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes' }],
        responseAssessmentsByName: {
          sharedAssessment: [{ name: 'sharedAssessment', numericValue: 0.5 }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          dtype: 'pass-fail',
        }),
        expect.objectContaining({
          name: 'sharedAssessment',
          dtype: 'string',
        }),
      ]),
    );
  });

  it('should merge assessment values from multiple evaluations', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', numericValue: 1.0 }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no' }],
        responseAssessmentsByName: {
          stringAssessment: [{ name: 'stringAssessment', stringValue: 'low' }],
        },
      },
    ]);

    const otherEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes' }],
        responseAssessmentsByName: {
          numericAssessment: [{ name: 'numericAssessment', numericValue: 0.75 }],
          boolAssessment: [{ name: 'boolAssessment', booleanValue: false }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no' }],
        responseAssessmentsByName: {
          stringAssessment: [{ name: 'stringAssessment', stringValue: 'high' }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, otherEvaluationResults);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          dtype: 'pass-fail',
          uniqueValues: new Set(['yes', 'no']),
        }),
        expect.objectContaining({
          name: 'numericAssessment',
          dtype: 'numeric',
          uniqueValues: new Set([1.0, 0.75]),
        }),
        expect.objectContaining({
          name: 'boolAssessment',
          dtype: 'boolean',
          uniqueValues: new Set([false]),
        }),
        expect.objectContaining({
          name: 'stringAssessment',
          dtype: 'string',
          uniqueValues: new Set(['low', 'high']),
        }),
      ]),
    );
  });

  it('should exclude _issue_discovery_judge from assessment infos', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        responseAssessmentsByName: {
          [INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE]: [
            { name: INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE, booleanValue: false },
          ],
          quality: [{ name: 'quality', booleanValue: true }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    const names = result.map((info) => info.name);
    expect(names).not.toContain(INTERNAL_ASSESSMENT_ISSUE_DISCOVERY_JUDGE);
    expect(names).toContain('quality');
  });

  it('should exclude overall assessment if it has no valid values', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      { overallAssessments: [{ name: 'overall_assessment', stringValue: null }] },
      { overallAssessments: [{ name: 'overall_assessment', stringValue: null }] },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);
    expect(result).toEqual([]);
  });

  it('should mark assessments as editable when sourced from AI_JUDGE or HUMAN', () => {
    const aiSource: RunEvaluationResultAssessmentSource = {
      sourceType: 'AI_JUDGE',
      sourceId: 'ai-source-1',
      metadata: { model: 'GPT-4', version: '1.0' },
    };

    const humanSource: RunEvaluationResultAssessmentSource = {
      sourceType: 'HUMAN',
      sourceId: 'human-source-1',
      metadata: { reviewer: 'expert' },
    };

    const currentEvaluationResults = makeTracesFromAssessments([
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'yes', source: aiSource }],
        responseAssessmentsByName: {
          editableMetric: [{ name: 'editableMetric', stringValue: 'approved', source: humanSource }],
        },
      },
      {
        overallAssessments: [{ name: 'overall_assessment', stringValue: 'no', source: aiSource }],
        responseAssessmentsByName: {
          anotherEditableMetric: [{ name: 'anotherEditableMetric', booleanValue: true, source: aiSource }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);

    expect(result).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          name: 'overall_assessment',
          isEditable: true,
        }),
        expect.objectContaining({
          name: 'editableMetric',
          isEditable: true,
        }),
        expect.objectContaining({
          name: 'anotherEditableMetric',
          isEditable: true,
        }),
      ]),
    );
  });

  it('should set isSessionLevelAssessment to true when any assessment has session metadata', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        responseAssessmentsByName: {
          sessionAssessment: [
            {
              name: 'sessionAssessment',
              stringValue: 'yes',
              metadata: { [ASSESSMENT_SESSION_METADATA_KEY]: 'session-123' },
            },
          ],
        },
      },
      {
        responseAssessmentsByName: {
          sessionAssessment: [{ name: 'sessionAssessment', stringValue: 'no' }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);
    const sessionAssessmentInfo = result.find((info) => info.name === 'sessionAssessment');

    expect(sessionAssessmentInfo?.isSessionLevelAssessment).toBe(true);
  });

  it('should set isSessionLevelAssessment to false when no assessments have session metadata', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        responseAssessmentsByName: {
          regularAssessment: [{ name: 'regularAssessment', stringValue: 'yes' }],
        },
      },
      {
        responseAssessmentsByName: {
          regularAssessment: [{ name: 'regularAssessment', stringValue: 'no' }],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);
    const regularAssessmentInfo = result.find((info) => info.name === 'regularAssessment');

    expect(regularAssessmentInfo?.isSessionLevelAssessment).toBe(false);
  });

  it('should set isSessionLevelAssessment correctly when merging current and other evaluation results', () => {
    const currentEvaluationResults = makeTracesFromAssessments([
      {
        responseAssessmentsByName: {
          mixedAssessment: [{ name: 'mixedAssessment', stringValue: 'yes' }],
        },
      },
    ]);

    const otherEvaluationResults = makeTracesFromAssessments([
      {
        responseAssessmentsByName: {
          mixedAssessment: [
            {
              name: 'mixedAssessment',
              stringValue: 'no',
              metadata: { [ASSESSMENT_SESSION_METADATA_KEY]: 'session-456' },
            },
          ],
        },
      },
    ]);

    const result = getAssessmentInfos(intl, currentEvaluationResults, otherEvaluationResults);
    const mixedAssessmentInfo = result.find((info) => info.name === 'mixedAssessment');

    expect(mixedAssessmentInfo?.isSessionLevelAssessment).toBe(true);
  });

  describe('scorer description in tooltip', () => {
    const codeSource: RunEvaluationResultAssessmentSource = {
      sourceType: 'CODE',
      sourceId: 'my_custom_scorer',
      metadata: {},
    };

    it('falls back to generic message when no scorerDescriptionsByName is provided', () => {
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            my_custom_scorer: [{ name: 'my_custom_scorer', booleanValue: true, source: codeSource }],
          },
        },
      ]);

      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined);
      const info = result.find((r) => r.name === 'my_custom_scorer');

      expect(info?.description).toBe('This assessment is produced by a custom metric.');
    });

    it('falls back to generic message when scorer is not in scorerDescriptionsByName', () => {
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            my_custom_scorer: [{ name: 'my_custom_scorer', booleanValue: true, source: codeSource }],
          },
        },
      ]);

      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined, { other_scorer: 'Other desc' });
      const info = result.find((r) => r.name === 'my_custom_scorer');

      expect(info?.description).toBe('This assessment is produced by a custom metric.');
    });

    it('shows scorer name and description when scorerDescriptionsByName has an entry for the scorer', () => {
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            my_custom_scorer: [{ name: 'my_custom_scorer', booleanValue: true, source: codeSource }],
          },
        },
      ]);

      const scorerDescriptionsByName = { my_custom_scorer: 'Checks whether the response is accurate.' };
      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined, scorerDescriptionsByName);
      const info = result.find((r) => r.name === 'my_custom_scorer');

      expect(info?.description).toBe('my_custom_scorer \u2014 Checks whether the response is accurate.');
    });

    it('prefers a CODE scorer description over a built-in judge when their names collide', () => {
      // A user can register a custom CODE scorer with a name that matches a built-in judge
      // (for example "correctness"). The registered description must win over the built-in text.
      const collidingSource: RunEvaluationResultAssessmentSource = {
        sourceType: 'CODE',
        sourceId: 'correctness',
        metadata: {},
      };
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            correctness: [{ name: 'correctness', booleanValue: true, source: collidingSource }],
          },
        },
      ]);

      const scorerDescriptionsByName = { correctness: 'My project-specific accuracy check.' };
      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined, scorerDescriptionsByName);
      const info = result.find((r) => r.name === 'correctness');

      expect(info?.description).toBe('correctness — My project-specific accuracy check.');
    });

    it('prefers an AI_JUDGE scorer description over a built-in judge when their names collide', () => {
      const collidingSource: RunEvaluationResultAssessmentSource = {
        sourceType: 'AI_JUDGE',
        sourceId: 'correctness',
        metadata: {},
      };
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            correctness: [{ name: 'correctness', booleanValue: true, source: collidingSource }],
          },
        },
      ]);

      const scorerDescriptionsByName = { correctness: 'My registered LLM accuracy judge.' };
      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined, scorerDescriptionsByName);
      const info = result.find((r) => r.name === 'correctness');

      expect(info?.description).toBe('correctness — My registered LLM accuracy judge.');
    });

    it('does not use scorerDescriptionsByName for HUMAN-sourced assessments', () => {
      const humanSource: RunEvaluationResultAssessmentSource = {
        sourceType: 'HUMAN',
        sourceId: 'human_annotator',
        metadata: {},
      };
      const currentEvaluationResults = makeTracesFromAssessments([
        {
          responseAssessmentsByName: {
            human_annotator: [{ name: 'human_annotator', booleanValue: true, source: humanSource }],
          },
        },
      ]);

      const scorerDescriptionsByName = { human_annotator: 'Should not appear' };
      const result = getAssessmentInfos(intl, currentEvaluationResults, undefined, scorerDescriptionsByName);
      const info = result.find((r) => r.name === 'human_annotator');

      expect(info?.description).toBe('This assessment is produced by a human judge.');
    });
  });
});

describe('getAssessmentAggregateOverallFraction', () => {
  it('should compute correct fraction for pass-fail dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'overall_assessment',
      displayName: 'Overall Assessment',
      isKnown: true,
      isOverall: true,
      metricName: 'overall_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'pass-fail',
      uniqueValues: new Set(['yes', 'no']),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([
      ['yes', 3],
      ['no', 2],
    ]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(3 / 5);
  });

  it('should return 0 when no pass values exist for pass-fail dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'overall_assessment',
      displayName: 'Overall Assessment',
      isKnown: true,
      isOverall: true,
      metricName: 'overall_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'pass-fail',
      uniqueValues: new Set(['yes', 'no']),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([['no', 4]]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(0);
  });

  it('should compute correct fraction for boolean dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'bool_assessment',
      displayName: 'Boolean Assessment',
      isKnown: true,
      isOverall: false,
      metricName: 'bool_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'boolean',
      uniqueValues: new Set([true, false]),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([
      [true, 7],
      [false, 3],
    ]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(7 / 10);
  });

  it('should return 0 when no true values exist for boolean dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'bool_assessment',
      displayName: 'Boolean Assessment',
      isKnown: true,
      isOverall: false,
      metricName: 'bool_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'boolean',
      uniqueValues: new Set([true, false]),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([[false, 5]]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(0);
  });

  it('should compute correct fraction for numeric dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'bool_assessment',
      displayName: 'Boolean Assessment',
      isKnown: true,
      isOverall: false,
      metricName: 'bool_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'boolean',
      uniqueValues: new Set([true, false]),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([
      [true, 7],
      [false, 3],
    ]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(7 / 10);
  });

  it('should return 0 for empty assessment counts', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'empty_assessment',
      displayName: 'Empty Assessment',
      isKnown: true,
      isOverall: false,
      metricName: 'empty_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'pass-fail',
      uniqueValues: new Set(['yes', 'no']),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map();

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(0);
  });

  it('should return 0 for unknown dtype', () => {
    const assessmentInfo: AssessmentInfo = {
      name: 'unknown_assessment',
      displayName: 'Unknown Assessment',
      isKnown: true,
      isOverall: false,
      metricName: 'unknown_assessment',
      source: undefined,
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'string' as any, // invalid dtype to test default return
      uniqueValues: new Set(['yes', 'no']),
      docsLink: '',
      missingTooltip: '',
      description: '',
    };

    const assessmentRunCounts: AssessmentRunCounts = new Map([
      ['yes', 5],
      ['no', 5],
    ]);

    const result = getAssessmentAggregateOverallFraction(assessmentInfo, assessmentRunCounts);
    expect(result).toBe(0);
  });
});

describe('getBarChartData', () => {
  const intl = I18nUtils.createIntlWithLocale();
  const mockTheme = {
    colors: {
      textSecondary: 'red',
    },
  } as ThemeType;

  const createMockAssessmentInfo = (
    dtype: AssessmentDType,
    uniqueValues: AssessmentValueType[],
    containsErrors?: boolean,
  ): AssessmentInfo => ({
    name: 'assessment',
    displayName: 'Assessment',
    isKnown: true,
    isOverall: false,
    metricName: 'metric',
    source: undefined,
    isCustomMetric: false,
    isEditable: false,
    isRetrievalAssessment: false,
    dtype,
    uniqueValues: new Set(uniqueValues),
    docsLink: '',
    missingTooltip: '',
    description: '',
    containsErrors,
  });

  it('single run pass-fail', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('pass-fail', ['yes', 'no']);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        ['yes', 5],
        ['no', 3],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: 'Pass',
        current: expect.objectContaining({
          value: 5,
          fraction: 5 / 8,
          tooltip: '5/8 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: 'Fail',
        current: expect.objectContaining({
          value: 3,
          fraction: 3 / 8,
          tooltip: '3/8 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
    ]);
  });

  it('includes error bar chart', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('pass-fail', ['yes', 'no'], true);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        ['yes', 5],
        ['no', 3],
        ['Error', 2],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: 'Pass',
        current: expect.objectContaining({
          value: 5,
          fraction: 5 / 8,
          tooltip: '5/8 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: 'Fail',
        current: expect.objectContaining({
          value: 3,
          fraction: 3 / 8,
          tooltip: '3/8 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: 'Error',
        current: expect.objectContaining({
          value: 2,
          fraction: 0,
          tooltip: '2 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
    ]);
  });

  it('compare runs pass-fail', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('pass-fail', ['yes', 'no']);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        ['yes', 7],
        ['no', 3],
      ]),
      otherCounts: new Map([
        ['yes', 4],
        ['no', 6],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
      'Previous Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: 'Pass',
        current: expect.objectContaining({
          value: 7,
          fraction: 0.7,
          tooltip: '7/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 4,
          fraction: 0.4,
          tooltip: '4/10 for run "Previous Run"',
        }),
        scoreChange: 0.7 - 0.4,
      }),
      expect.objectContaining({
        name: 'Fail',
        current: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 6,
          fraction: 0.6,
          tooltip: '6/10 for run "Previous Run"',
        }),
        scoreChange: 0.3 - 0.6,
      }),
    ]);
  });

  it('single run boolean', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('boolean', [true, false]);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        [true, 8],
        [false, 2],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: 'True',
        current: expect.objectContaining({
          value: 8,
          fraction: 0.8,
          tooltip: '8/10 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: 'False',
        current: expect.objectContaining({
          value: 2,
          fraction: 0.2,
          tooltip: '2/10 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
    ]);
  });

  it('compare runs boolean', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('boolean', [true, false]);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        [true, 6],
        [false, 4],
      ]),
      otherCounts: new Map([
        [true, 3],
        [false, 7],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
      'Previous Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: 'True',
        current: expect.objectContaining({
          value: 6,
          fraction: 0.6,
          tooltip: '6/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Previous Run"',
        }),
        scoreChange: 0.6 - 0.3,
      }),
      expect.objectContaining({
        name: 'False',
        current: expect.objectContaining({
          value: 4,
          fraction: 0.4,
          tooltip: '4/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 7,
          fraction: 0.7,
          tooltip: '7/10 for run "Previous Run"',
        }),
        scoreChange: 0.4 - 0.7,
      }),
    ]);
  });

  it('single run numeric', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('numeric', [1, 2, 3]);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        [1, 4],
        [2, 3],
        [3, 3],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: '1',
        current: expect.objectContaining({
          value: 4,
          fraction: 0.4,
          tooltip: '4/10 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: '2',
        current: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
      expect.objectContaining({
        name: '3',
        current: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Current Run"',
        }),
        scoreChange: undefined,
      }),
    ]);
  });

  it('compare runs numeric', () => {
    const mockAssessmentInfo = createMockAssessmentInfo('numeric', [1, 2, 3]);
    const displayInfoCounts: AssessmentAggregates = {
      assessmentInfo: mockAssessmentInfo,
      currentCounts: new Map([
        [1, 6],
        [2, 2],
        [3, 2],
      ]),
      otherCounts: new Map([
        [1, 3],
        [2, 4],
        [3, 3],
      ]),
      currentNumRootCause: 0,
      otherNumRootCause: 0,
      assessmentFilters: [],
    };

    const result = getBarChartData(
      intl,
      mockTheme,
      mockAssessmentInfo,
      [],
      jest.fn(),
      displayInfoCounts,
      'Current Run',
      'Previous Run',
    );

    expect(result).toEqual([
      expect.objectContaining({
        name: '1',
        current: expect.objectContaining({
          value: 6,
          fraction: 0.6,
          tooltip: '6/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Previous Run"',
        }),
        scoreChange: 0.6 - 0.3,
      }),
      expect.objectContaining({
        name: '2',
        current: expect.objectContaining({
          value: 2,
          fraction: 0.2,
          tooltip: '2/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 4,
          fraction: 0.4,
          tooltip: '4/10 for run "Previous Run"',
        }),
        scoreChange: 0.2 - 0.4,
      }),
      expect.objectContaining({
        name: '3',
        current: expect.objectContaining({
          value: 2,
          fraction: 0.2,
          tooltip: '2/10 for run "Current Run"',
        }),
        other: expect.objectContaining({
          value: 3,
          fraction: 0.3,
          tooltip: '3/10 for run "Previous Run"',
        }),
        scoreChange: 0.2 - 0.3,
      }),
    ]);
  });
});

describe('getUniqueValueCountsBySourceId', () => {
  const mockAssessmentInfo: AssessmentInfo = {
    name: 'test_assessment',
    displayName: 'Test Assessment',
    isKnown: true,
    isOverall: false,
    metricName: 'test_metric',
    isCustomMetric: false,
    isEditable: false,
    isRetrievalAssessment: false,
    dtype: 'string',
    uniqueValues: new Set(['true', 'false']),
    docsLink: '',
    missingTooltip: '',
    description: '',
  };

  it('should return count {false: 1}', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      {
        name: 'test_assessment',
        stringValue: 'false',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
      },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      { value: 'false', count: 1, latestAssessment: assessments[0] },
    ]);
  });

  it('should include error counts', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      {
        name: 'test_assessment',
        errorMessage: 'Error message',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
      },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      { value: 'Error', count: 1, latestAssessment: assessments[0], errorMessages: ['Error message'] },
    ]);
  });

  it('retains distinct error messages in newest-first order without changing the failure count', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      { name: 'test_assessment', errorMessage: 'Timed out', timestamp: 100 },
      { name: 'other_assessment', errorMessage: 'Unrelated failure', timestamp: 500 },
      { name: 'test_assessment', errorMessage: 'Rate limited', timestamp: 300 },
      { name: 'test_assessment', errorMessage: 'Timed out', timestamp: 200 },
      { name: 'test_assessment', stringValue: 'pass', timestamp: 400 },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      { value: 'pass', count: 1, latestAssessment: assessments[4] },
      {
        value: 'Error',
        count: 3,
        latestAssessment: assessments[2],
        errorMessages: ['Rate limited', 'Timed out'],
      },
    ]);
  });

  it('uses the error code when a failed assessment has no message', () => {
    const assessment: RunEvaluationResultAssessment = { name: 'test_assessment', errorCode: 'INVALID_PARAMETER_VALUE' };
    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, [assessment])).toEqual([
      { value: 'Error', count: 1, latestAssessment: assessment, errorMessages: ['INVALID_PARAMETER_VALUE'] },
    ]);
  });

  it('orders converted V3 feedback errors by their last update time', () => {
    const assessments = [
      { errorMessage: 'Timed out', lastUpdateTime: '2026-01-01T00:00:01Z' },
      { errorMessage: 'Rate limited', lastUpdateTime: '2026-01-01T00:00:03Z' },
      { errorMessage: 'Timed out', lastUpdateTime: '2026-01-01T00:00:02Z' },
    ].map(({ errorMessage, lastUpdateTime }, index) =>
      convertFeedbackAssessmentToRunEvalAssessment({
        assessment_id: `assessment-${index}`,
        assessment_name: 'test_assessment',
        trace_id: 'trace-1',
        source: { source_type: 'LLM_JUDGE', source_id: 'judge-1' },
        create_time: '2026-01-01T00:00:00Z',
        last_update_time: lastUpdateTime,
        feedback: {},
        error: { error_code: 'INTERNAL_ERROR', error_message: errorMessage },
      }),
    );

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      {
        value: 'Error',
        count: 3,
        latestAssessment: assessments[1],
        errorMessages: ['Rate limited', 'Timed out'],
      },
    ]);
  });

  it('should return all counts when different AI values are provided', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      {
        name: 'test_assessment',
        stringValue: 'false',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
        timestamp: 200,
      },
      {
        name: 'test_assessment',
        stringValue: 'true',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
        timestamp: 100,
      },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      { value: 'false', count: 1, latestAssessment: assessments[0] },
      { value: 'true', count: 1, latestAssessment: assessments[1] },
    ]);
  });

  it('should prioritize HUMAN and AI_JUDGE equally', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      {
        name: 'test_assessment',
        stringValue: 'true',
        source: { sourceType: 'HUMAN', sourceId: 'user1', metadata: {} },
      },
      {
        name: 'test_assessment',
        stringValue: 'false',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
      },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      {
        value: 'true',
        count: 1,
        latestAssessment: assessments[0],
      },
      {
        value: 'false',
        count: 1,
        latestAssessment: assessments[1],
      },
    ]);
  });

  it('should handle multiple human sources and AI judge correctly', () => {
    const assessments: RunEvaluationResultAssessment[] = [
      {
        name: 'test_assessment',
        stringValue: 'true',
        source: { sourceType: 'HUMAN', sourceId: 'user1', metadata: {} },
        timestamp: 400,
      },
      {
        name: 'test_assessment',
        stringValue: 'false',
        source: { sourceType: 'HUMAN', sourceId: 'user1', metadata: {} },
        timestamp: 300,
      },
      {
        name: 'test_assessment',
        stringValue: 'false',
        source: { sourceType: 'HUMAN', sourceId: 'user2', metadata: {} },
        timestamp: 200,
      },
      {
        name: 'test_assessment',
        stringValue: 'true',
        source: { sourceType: 'AI_JUDGE', sourceId: 'databricks', metadata: {} },
        timestamp: 100,
      },
    ];

    expect(getUniqueValueCountsBySourceId(mockAssessmentInfo, assessments)).toEqual([
      { value: 'true', count: 2, latestAssessment: assessments[0] },
      { value: 'false', count: 2, latestAssessment: assessments[1] },
    ]);
  });
});

describe('buildAggregatesFromCountMetrics', () => {
  function makeAssessmentInfo(overrides: Partial<AssessmentInfo> = {}): AssessmentInfo {
    return {
      name: 'test-assessment',
      displayName: 'Test',
      isKnown: false,
      isOverall: false,
      metricName: 'test',
      isCustomMetric: false,
      isEditable: false,
      isRetrievalAssessment: false,
      dtype: 'pass-fail',
      uniqueValues: new Set(),
      docsLink: '',
      missingTooltip: '',
      description: '',
      ...overrides,
    };
  }

  it('builds counts for pass-fail assessments with JSON-encoded string values', () => {
    const info = makeAssessmentInfo({ name: 'quality', dtype: 'pass-fail' });
    const metricsData = [
      { assessmentName: 'quality', assessmentValue: '"yes"', count: 50 },
      { assessmentName: 'quality', assessmentValue: '"no"', count: 10 },
    ];
    const result = buildAggregatesFromCountMetrics(info, metricsData, []);
    expect(result.currentCounts?.get('yes')).toBe(50);
    expect(result.currentCounts?.get('no')).toBe(10);
  });

  it('builds counts for boolean assessments', () => {
    const info = makeAssessmentInfo({ name: 'correct', dtype: 'boolean' });
    const metricsData = [
      { assessmentName: 'correct', assessmentValue: 'true', count: 80 },
      { assessmentName: 'correct', assessmentValue: 'false', count: 20 },
    ];
    const result = buildAggregatesFromCountMetrics(info, metricsData, []);
    expect(result.currentCounts?.get(true)).toBe(80);
    expect(result.currentCounts?.get(false)).toBe(20);
  });

  it('maps null values to ERROR_KEY', () => {
    const info = makeAssessmentInfo({ name: 'quality', dtype: 'pass-fail' });
    const metricsData = [
      { assessmentName: 'quality', assessmentValue: '"yes"', count: 40 },
      { assessmentName: 'quality', assessmentValue: 'null', count: 5 },
    ];
    const result = buildAggregatesFromCountMetrics(info, metricsData, []);
    expect(result.currentCounts?.get('yes')).toBe(40);
    expect(result.currentCounts?.get(ERROR_KEY)).toBe(5);
  });

  it('builds numeric aggregates with histogram', () => {
    const info = makeAssessmentInfo({ name: 'score', dtype: 'numeric' });
    const metricsData = [
      { assessmentName: 'score', assessmentValue: '1.0', count: 10 },
      { assessmentName: 'score', assessmentValue: '5.0', count: 20 },
      { assessmentName: 'score', assessmentValue: '10.0', count: 15 },
    ];
    const result = buildAggregatesFromCountMetrics(info, metricsData, []);
    expect(result.currentNumericAverage).toBeCloseTo((1 * 10 + 5 * 20 + 10 * 15) / 45);
    expect(result.currentNumericAggregate).toBeDefined();
    expect(result.currentNumericAggregate?.min).toBe(1);
    expect(result.currentNumericAggregate?.max).toBe(10);
    expect(result.currentCounts).toBeUndefined();
  });

  it('filters metrics by assessment name', () => {
    const info = makeAssessmentInfo({ name: 'quality', dtype: 'pass-fail' });
    const metricsData = [
      { assessmentName: 'quality', assessmentValue: '"yes"', count: 50 },
      { assessmentName: 'other', assessmentValue: '"yes"', count: 100 },
    ];
    const result = buildAggregatesFromCountMetrics(info, metricsData, []);
    expect(result.currentCounts?.get('yes')).toBe(50);
    expect(result.currentCounts?.size).toBe(1);
  });

  it('filters assessment filters by name', () => {
    const info = makeAssessmentInfo({ name: 'quality', dtype: 'pass-fail' });
    const filters = [
      { assessmentName: 'quality', filterValue: 'yes', run: 'run1' },
      { assessmentName: 'other', filterValue: 'no', run: 'run1' },
    ];
    const result = buildAggregatesFromCountMetrics(info, [], filters);
    expect(result.assessmentFilters).toHaveLength(1);
    expect(result.assessmentFilters[0].assessmentName).toBe('quality');
  });
});

describe('excludeErroredValues', () => {
  const stringInfo: AssessmentInfo = {
    name: 'test_assessment',
    displayName: 'Test Assessment',
    isKnown: true,
    isOverall: false,
    metricName: 'test_metric',
    isCustomMetric: false,
    isEditable: false,
    isRetrievalAssessment: false,
    dtype: 'string',
    uniqueValues: new Set(['false']),
    docsLink: '',
    missingTooltip: '',
    description: '',
  };
  const valid: RunEvaluationResultAssessment = { name: 'test_assessment', stringValue: 'false', timestamp: 2 };
  const errored: RunEvaluationResultAssessment = {
    name: 'test_assessment',
    stringValue: 'false',
    errorCode: 'FAILED',
    timestamp: 1,
  };

  it('counts an errored assessment as a value by default', () => {
    expect(getUniqueValueCountsBySourceId(stringInfo, [valid, errored])).toEqual([
      { value: 'false', count: 2, latestAssessment: valid },
      { value: ERROR_KEY, count: 1, latestAssessment: errored, errorMessages: ['FAILED'] },
    ]);
  });

  it('counts an errored assessment only as an error when excluding errored values', () => {
    expect(getUniqueValueCountsBySourceId(stringInfo, [valid, errored], true)).toEqual([
      { value: 'false', count: 1, latestAssessment: valid },
      { value: ERROR_KEY, count: 1, latestAssessment: errored, errorMessages: ['FAILED'] },
    ]);
  });

  it('leaves errored scores out of numeric averages only when excluding errored values', () => {
    const numericInfo: AssessmentInfo = { ...stringInfo, dtype: 'numeric', uniqueValues: new Set([1, 5]) };
    const evalResults = [
      {
        evaluationId: 'eval-1',
        requestId: 'request-1',
        inputs: {},
        inputsId: 'inputs-1',
        outputs: {},
        targets: {},
        overallAssessments: [],
        responseAssessmentsByName: {
          test_assessment: [
            { name: 'test_assessment', numericValue: 5 },
            { name: 'test_assessment', numericValue: 1, errorMessage: 'Scorer failed' },
          ],
        },
        metrics: {},
      },
    ] as RunEvaluationTracesDataEntry[];

    expect(getAssessmentNumericAggregates(numericInfo, evalResults)?.average).toBe(3);
    expect(getAssessmentNumericAggregates(numericInfo, evalResults, true)?.average).toBe(5);
  });
});
