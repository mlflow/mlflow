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

const isAssessmentField = (clause: FilterClause): boolean =>
  clause.field === 'assessment' || clause.field === 'expectation';

const isInvalidAssessmentRangeClause = (clause: FilterClause): boolean =>
  isAssessmentField(clause) &&
  isClauseComplete(clause) &&
  isAssessmentRangeOperator(clause.operator) &&
  parseAssessmentNumber(clause.value) === undefined;

/**
 * Splits the run page's filters into the ones the server can apply and the feedback and expectation
 * clauses. The server matches those against any assessment on a trace, including ones other runs
 * logged on a linked trace, so the page matches them itself after scoping the traces to the run.
 */
export const splitEvalRunAssessmentFilters = (
  filterModel: TraceFilterModel,
): { serverFilterModel: TraceFilterModel; assessmentFilters: TraceFilterModel } => {
  const serverFilterModel: TraceFilterModel = [];
  const assessmentFilters: TraceFilterModel = [];
  for (const clause of filterModel) {
    if (isAssessmentField(clause) && isClauseComplete(clause)) {
      if (!isInvalidAssessmentRangeClause(clause)) {
        assessmentFilters.push(clause);
      }
    } else {
      serverFilterModel.push(clause);
    }
  }
  return { serverFilterModel, assessmentFilters };
};

const valueMatches = (value: ReturnType<typeof getAssessmentValue>, filterValue: string): boolean => {
  const parsedFilter = parseAssessmentNumber(filterValue);
  const parsedValue =
    typeof value === 'number'
      ? Number.isFinite(value)
        ? value
        : undefined
      : typeof value === 'string'
        ? parseAssessmentNumber(value)
        : undefined;
  if (parsedValue !== undefined && parsedFilter !== undefined) {
    // Whole numbers come back as `4.0` from the server, so compare numbers as numbers.
    return parsedValue === parsedFilter;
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

/** Whether a run-scoped trace matches one feedback or expectation clause, on its latest such assessment. */
export const matchesEvalRunAssessmentFilter = (trace: ModelTraceInfoV3, clause: FilterClause): boolean => {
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
