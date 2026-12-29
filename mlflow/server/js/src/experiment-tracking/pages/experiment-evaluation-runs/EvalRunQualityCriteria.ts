import type { RunEntity } from '../../types';

export enum EvalRunQualityComparator {
  GREATER_THAN_OR_EQUAL = 'GTE',
  LESS_THAN_OR_EQUAL = 'LTE',
}

export interface EvalRunQualityRule {
  metricKey: string;
  comparator: EvalRunQualityComparator;
  threshold: number;
}

export interface EvalRunQualityCriteria {
  rules: EvalRunQualityRule[];
}

// Written by `mlflow.genai.evaluate` from its `quality_criteria` argument, in the same persisted shape except that
// it leaves out `aggregation` and `missingMetricBehavior`, which have only one supported value.
export const EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY = 'mlflow.genaiEvaluate.qualityCriteria';

interface PersistedEvalRunQualityCriteria {
  schemaVersion: 1;
  revision: string;
  aggregation: 'ALL';
  missingMetricBehavior: 'INCOMPLETE';
  rules: EvalRunQualityRule[];
}

const isEvalRunQualityRule = (value: unknown): value is EvalRunQualityRule => {
  if (!value || typeof value !== 'object') {
    return false;
  }
  const rule = value as Partial<EvalRunQualityRule>;
  return (
    typeof rule.metricKey === 'string' &&
    rule.metricKey.length > 0 &&
    (rule.comparator === EvalRunQualityComparator.GREATER_THAN_OR_EQUAL ||
      rule.comparator === EvalRunQualityComparator.LESS_THAN_OR_EQUAL) &&
    typeof rule.threshold === 'number' &&
    Number.isFinite(rule.threshold)
  );
};

export const serializeEvalRunQualityCriteria = (criteria: EvalRunQualityCriteria, revision: string): string =>
  JSON.stringify({
    schemaVersion: 1,
    revision,
    aggregation: 'ALL',
    missingMetricBehavior: 'INCOMPLETE',
    rules: criteria.rules,
  } satisfies PersistedEvalRunQualityCriteria);

export const deserializeEvalRunQualityCriteria = (value: string | undefined): EvalRunQualityCriteria | undefined => {
  if (!value) {
    return undefined;
  }
  try {
    const parsed = JSON.parse(value) as Partial<PersistedEvalRunQualityCriteria> | null;
    if (
      parsed?.schemaVersion !== 1 ||
      (parsed.aggregation ?? 'ALL') !== 'ALL' ||
      (parsed.missingMetricBehavior ?? 'INCOMPLETE') !== 'INCOMPLETE' ||
      typeof parsed.revision !== 'string' ||
      !Array.isArray(parsed.rules) ||
      parsed.rules.length === 0 ||
      !parsed.rules.every(isEvalRunQualityRule) ||
      new Set(parsed.rules.map((rule) => rule.metricKey)).size !== parsed.rules.length
    ) {
      return undefined;
    }
    return { rules: parsed.rules };
  } catch {
    return undefined;
  }
};

// Structural so both REST `RunEntity`s and GraphQL runs (nullable fields) are accepted.
interface RunWithTags {
  data?: { tags?: ReadonlyArray<{ key: string | null; value: string | null }> | null } | null;
}

export const getEvalRunQualityCriteria = (run: RunWithTags | null | undefined): EvalRunQualityCriteria | undefined =>
  deserializeEvalRunQualityCriteria(
    run?.data?.tags?.find((tag) => tag.key === EVAL_RUN_QUALITY_CRITERIA_RUN_TAG_KEY)?.value ?? undefined,
  );

export enum EvalRunQualityOutcome {
  NOT_CONFIGURED = 'NOT_CONFIGURED',
  PASSES = 'PASSES',
  FAILS = 'FAILS',
  INCOMPLETE = 'INCOMPLETE',
}

export interface EvalRunQualityResult {
  outcome: EvalRunQualityOutcome;
  failedRuleCount: number;
  failedMetricKeys: string[];
  missingRuleCount: number;
  missingMetricKeys: string[];
  totalRuleCount: number;
}

export const doesMetricValueMeetQualityRule = (value: number, rule: EvalRunQualityRule): boolean =>
  rule.comparator === EvalRunQualityComparator.GREATER_THAN_OR_EQUAL
    ? value >= rule.threshold
    : value <= rule.threshold;

export const getEvalRunMetricValue = (run: RunEntity, metricKey: string): number | undefined =>
  run.data.metrics?.find((metric) => metric.key === metricKey)?.value;

// Structural like `RunWithTags`.
interface RunWithMetrics {
  data?: { metrics?: ReadonlyArray<{ key: string | null }> | null } | null;
}

export const getEvalRunQualityMetricKeys = (
  runs: ReadonlyArray<RunWithMetrics>,
  criteria: EvalRunQualityCriteria | undefined,
): string[] =>
  Array.from(
    new Set([
      ...(criteria?.rules.map((rule) => rule.metricKey) ?? []),
      ...runs.flatMap((run) => (run.data?.metrics ?? []).flatMap((metric) => (metric.key ? [metric.key] : []))),
    ]),
  ).sort();

export const evaluateEvalRunQualityResult = (
  run: RunEntity,
  criteria: EvalRunQualityCriteria | undefined,
): EvalRunQualityResult => {
  const totalRuleCount = criteria?.rules.length ?? 0;
  if (!criteria?.rules.length) {
    return {
      outcome: EvalRunQualityOutcome.NOT_CONFIGURED,
      failedRuleCount: 0,
      failedMetricKeys: [],
      missingRuleCount: 0,
      missingMetricKeys: [],
      totalRuleCount,
    };
  }

  const failedMetricKeys: string[] = [];
  const missingMetricKeys: string[] = [];
  for (const rule of criteria.rules) {
    const value = getEvalRunMetricValue(run, rule.metricKey);
    if (value === undefined || !Number.isFinite(value)) {
      missingMetricKeys.push(rule.metricKey);
    } else if (!doesMetricValueMeetQualityRule(value, rule)) {
      failedMetricKeys.push(rule.metricKey);
    }
  }

  const outcome = failedMetricKeys.length
    ? EvalRunQualityOutcome.FAILS
    : missingMetricKeys.length
      ? EvalRunQualityOutcome.INCOMPLETE
      : EvalRunQualityOutcome.PASSES;
  return {
    outcome,
    failedRuleCount: failedMetricKeys.length,
    failedMetricKeys,
    missingRuleCount: missingMetricKeys.length,
    missingMetricKeys,
    totalRuleCount,
  };
};
