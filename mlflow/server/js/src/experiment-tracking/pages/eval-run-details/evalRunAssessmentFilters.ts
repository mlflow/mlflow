import {
  getAssessmentValue,
  isExpectationAssessment,
  type Assessment,
  type ModelTraceInfoV3,
} from '@databricks/web-shared/model-trace-explorer';
import {
  FilterOp,
  isClauseComplete,
  type FilterClause,
  type TraceFilterModel,
} from '@databricks/web-shared/traces-table';
import { isAssessmentColumnEligible } from '../../components/experiment-page/components/traces-v4/utils/assessmentColumns';
import {
  isAssessmentRangeOperator,
  matchesNumericAssessmentComparison,
  parseAssessmentNumber,
} from '../../components/experiment-page/components/traces-v4/utils/filterModel';

const NUMERIC_VALUE = /^-?(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i;

const isAssessmentField = (clause: FilterClause): boolean =>
  clause.field === 'assessment' || clause.field === 'expectation';

/**
 * Keeps assessment predicates local. The server searches feedback and expectation values across
 * all assessments on a trace, while this page matches values and rationale text within the run.
 */
export const splitEvalRunAssessmentFilters = (
  filterModel: TraceFilterModel,
): { serverFilterModel: TraceFilterModel; assessmentFilters: TraceFilterModel } => {
  const serverFilterModel: TraceFilterModel = [];
  const assessmentFilters: TraceFilterModel = [];
  for (const clause of filterModel) {
    if (
      clause.field === 'rationale' &&
      clause.key &&
      clause.operator === FilterOp.CONTAINS &&
      isClauseComplete(clause)
    ) {
      assessmentFilters.push(clause);
    } else if (isAssessmentField(clause) && isClauseComplete(clause)) {
      if (!(isAssessmentRangeOperator(clause.operator) && parseAssessmentNumber(clause.value) === undefined)) {
        assessmentFilters.push(clause);
      }
    } else {
      serverFilterModel.push(clause);
    }
  }
  return { serverFilterModel, assessmentFilters };
};

const valueMatches = (value: ReturnType<typeof getAssessmentValue>, filterValue: string): boolean => {
  const trimmed = filterValue.trim();
  const numericValue = typeof value === 'number' ? value : typeof value === 'string' ? value.trim() : undefined;
  if (numericValue !== undefined && NUMERIC_VALUE.test(String(numericValue)) && NUMERIC_VALUE.test(trimmed)) {
    // Whole numbers come back as `4.0` from the server, so compare numbers as numbers.
    return Number(numericValue) === Number(trimmed);
  }
  return value?.toString() === filterValue;
};

const latestAssessment = (trace: ModelTraceInfoV3, clause: FilterClause): Assessment | undefined =>
  (trace.assessments ?? [])
    .filter(
      (assessment) =>
        isAssessmentColumnEligible(assessment) &&
        assessment.assessment_name === clause.key &&
        isExpectationAssessment(assessment) === (clause.field === 'expectation'),
    )
    .reduce<
      Assessment | undefined
    >((latest, assessment) => (latest && (latest.create_time ?? '') >= (assessment.create_time ?? '') ? latest : assessment), undefined);

/** Matches a clause after the trace's assessments have been scoped to the run. */
export const matchesEvalRunAssessmentFilter = (trace: ModelTraceInfoV3, clause: FilterClause): boolean => {
  if (clause.field === 'rationale') {
    const needle = clause.value.toLowerCase();
    return (trace.assessments ?? []).some(
      (assessment) =>
        isAssessmentColumnEligible(assessment) &&
        'feedback' in assessment &&
        assessment.assessment_name === clause.key &&
        assessment.rationale?.toLowerCase().includes(needle),
    );
  }
  const assessment = latestAssessment(trace, clause);
  const value = assessment ? getAssessmentValue(assessment) : undefined;
  if (isAssessmentRangeOperator(clause.operator)) {
    return matchesNumericAssessmentComparison(value, clause.operator, clause.value);
  }
  switch (clause.operator) {
    case FilterOp.EQUALS:
      return valueMatches(value, clause.value);
    case FilterOp.NOT_EQUALS:
      return value !== null && value !== undefined && !valueMatches(value, clause.value);
    default:
      return true;
  }
};
