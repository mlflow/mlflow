import type { RunEntity } from '../../types';
import { describe, expect, test } from '@jest/globals';
import {
  EvalRunQualityComparator,
  EvalRunQualityOutcome,
  deserializeEvalRunQualityCriteria,
  EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY,
  evaluateEvalRunQualityResult,
  getEvalRunQualityCriteria,
  getEvalRunQualityMetricKeys,
  serializeEvalRunQualityCriteria,
  type EvalRunQualityCriteria,
} from './EvalRunQualityCriteria';

const createRun = (
  metrics: Array<{ key: string; value: number }>,
  status: RunEntity['info']['status'] = 'FINISHED',
): RunEntity => ({
  data: {
    metrics: metrics.map((metric) => ({ ...metric, step: 0, timestamp: 0 })),
    params: [],
    tags: [],
  },
  info: {
    artifactUri: '',
    endTime: 0,
    experimentId: 'experiment-1',
    lifecycleStage: 'active',
    runName: 'eval-run',
    runUuid: 'run-1',
    startTime: 0,
    status,
  },
});

const criteria: EvalRunQualityCriteria = {
  rules: [
    {
      metricKey: 'correctness/mean',
      comparator: EvalRunQualityComparator.GREATER_THAN_OR_EQUAL,
      threshold: 0.9,
    },
    {
      metricKey: 'toxicity/mean',
      comparator: EvalRunQualityComparator.LESS_THAN_OR_EQUAL,
      threshold: 0.05,
    },
  ],
};

describe('evaluateEvalRunQualityResult', () => {
  test('passes only when every configured rule passes', () => {
    const run = createRun([
      { key: 'correctness/mean', value: 0.94 },
      { key: 'toxicity/mean', value: 0.03 },
    ]);

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.PASSES);
  });

  test('fails when any configured rule fails', () => {
    const run = createRun([
      { key: 'correctness/mean', value: 0.88 },
      { key: 'toxicity/mean', value: 0.03 },
    ]);

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.FAILS);
    expect(evaluateEvalRunQualityResult(run, criteria)).toMatchObject({
      failedRuleCount: 1,
      failedMetricKeys: ['correctness/mean'],
      missingRuleCount: 0,
      missingMetricKeys: [],
      totalRuleCount: 2,
    });
  });

  test('includes the threshold in both comparators', () => {
    const run = createRun([
      { key: 'correctness/mean', value: 0.9 },
      { key: 'toxicity/mean', value: 0.05 },
    ]);

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.PASSES);
  });

  test('reports a failure even when another metric is unavailable', () => {
    const run = createRun([
      { key: 'correctness/mean', value: 0.8 },
      { key: 'toxicity/mean', value: NaN },
    ]);

    expect(evaluateEvalRunQualityResult(run, criteria)).toMatchObject({
      outcome: EvalRunQualityOutcome.FAILS,
      failedMetricKeys: ['correctness/mean'],
      missingMetricKeys: ['toxicity/mean'],
    });
  });

  test('is incomplete when a required metric is missing and no rule fails', () => {
    const run = createRun([{ key: 'correctness/mean', value: 0.94 }]);

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.INCOMPLETE);
    expect(evaluateEvalRunQualityResult(run, criteria)).toMatchObject({
      failedRuleCount: 0,
      failedMetricKeys: [],
      missingRuleCount: 1,
      missingMetricKeys: ['toxicity/mean'],
      totalRuleCount: 2,
    });
  });

  test('is incomplete when an active run has no scorer results', () => {
    const run = createRun([], 'RUNNING');

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.INCOMPLETE);
  });

  test('uses complete scorer results even when the run status is still active', () => {
    const run = createRun(
      [
        { key: 'correctness/mean', value: 0.94 },
        { key: 'toxicity/mean', value: 0.03 },
      ],
      'RUNNING',
    );

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.PASSES);
  });

  test('uses the same first metric value displayed by the table when keys are duplicated', () => {
    const run = createRun([
      { key: 'correctness/mean', value: 0.94 },
      { key: 'correctness/mean', value: 0.2 },
      { key: 'toxicity/mean', value: 0.03 },
    ]);

    expect(evaluateEvalRunQualityResult(run, criteria).outcome).toBe(EvalRunQualityOutcome.PASSES);
  });

  test('is not configured when there are no rules', () => {
    expect(evaluateEvalRunQualityResult(createRun([]), { rules: [] }).outcome).toBe(
      EvalRunQualityOutcome.NOT_CONFIGURED,
    );
  });
});

describe('getEvalRunQualityMetricKeys', () => {
  test('keeps configured metrics available when they are absent from the loaded runs', () => {
    const run = createRun([{ key: 'loaded/mean', value: 0.5 }]);

    expect(getEvalRunQualityMetricKeys([run], criteria)).toEqual(['correctness/mean', 'loaded/mean', 'toxicity/mean']);
  });
});

describe('quality criteria payload', () => {
  test('round trips the versioned criteria payload', () => {
    expect(deserializeEvalRunQualityCriteria(serializeEvalRunQualityCriteria(criteria, 'revision-1'))).toEqual(
      criteria,
    );
  });

  test.each([
    '',
    'not json',
    'null',
    JSON.stringify({ schemaVersion: 2, revision: 'revision-1', rules: criteria.rules }),
    JSON.stringify({
      schemaVersion: 1,
      revision: 'revision-1',
      aggregation: 'ALL',
      missingMetricBehavior: 'INCOMPLETE',
      rules: [{ metricKey: '', comparator: 'GTE', threshold: 0.9 }],
    }),
    JSON.stringify({
      schemaVersion: 1,
      revision: 'revision-1',
      aggregation: 'ALL',
      missingMetricBehavior: 'INCOMPLETE',
      rules: [criteria.rules[0], criteria.rules[0]],
    }),
  ])('ignores an absent or unsupported payload', (value) => {
    expect(deserializeEvalRunQualityCriteria(value)).toBeUndefined();
  });
});

describe('getEvalRunQualityCriteria', () => {
  const withRunTag = (value: string): RunEntity => {
    const run = createRun([]);
    return { ...run, data: { ...run.data, tags: [{ key: EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY, value }] } };
  };

  test('reads the quality criteria the run was evaluated with', () => {
    // Shape written by mlflow.genai.evaluate, which leaves out the single-valued fields.
    const sdkPayload = JSON.stringify({ schemaVersion: 1, revision: 'revision-1', rules: criteria.rules });

    expect(getEvalRunQualityCriteria(withRunTag(sdkPayload))).toEqual(criteria);
  });

  test('ignores per-rule fields it does not know', () => {
    // A later SDK may add per-rule fields such as `scorerVersion`.
    const sdkPayload = JSON.stringify({
      schemaVersion: 1,
      revision: 'revision-1',
      rules: [{ ...criteria.rules[0], scorerVersion: 2 }],
    });

    expect(getEvalRunQualityCriteria(withRunTag(sdkPayload))?.rules).toEqual([
      expect.objectContaining({ ...criteria.rules[0] }),
    ]);
  });

  test.each([
    ['declares no quality criteria', createRun([])],
    ['has an unsupported payload', withRunTag(JSON.stringify({ schemaVersion: 2, rules: criteria.rules }))],
    [
      'has an unsupported aggregation',
      withRunTag(
        JSON.stringify({ schemaVersion: 1, revision: 'revision-1', aggregation: 'ANY', rules: criteria.rules }),
      ),
    ],
    [
      'has an unsupported missing-metric behavior',
      withRunTag(
        JSON.stringify({
          schemaVersion: 1,
          revision: 'revision-1',
          missingMetricBehavior: 'PASS',
          rules: criteria.rules,
        }),
      ),
    ],
  ])('leaves a run unconfigured when it %s', (_, run) => {
    expect(getEvalRunQualityCriteria(run)).toBeUndefined();
  });
});
