import type { ColumnDef } from '@tanstack/react-table';
import { isNil } from 'lodash';

import { KnownEvaluationResultAssessmentName } from './enum';
import {
  REQUEST_TIME_COLUMN_ID,
  STATE_COLUMN_ID,
  SOURCE_COLUMN_ID,
  TAGS_COLUMN_ID,
  EXECUTION_DURATION_COLUMN_ID,
  TRACE_NAME_COLUMN_ID,
  SORTABLE_INFO_COLUMNS,
  TRACE_ID_COLUMN_ID,
  SESSION_COLUMN_ID,
  INPUTS_COLUMN_ID,
  RESPONSE_COLUMN_ID,
  USER_COLUMN_ID,
  LOGGED_MODEL_COLUMN_ID,
  TOKENS_COLUMN_ID,
  COST_COLUMN_ID,
  SIMULATION_GOAL_COLUMN_ID,
  SIMULATION_PERSONA_COLUMN_ID,
  LINKED_PROMPTS_COLUMN_ID,
  ISSUES_COLUMN_ID,
  GIT_BRANCH_COLUMN_ID,
  GIT_COMMIT_COLUMN_ID,
  createExpectationColumnId,
} from './hooks/useTableColumns';
import type { TracesTableColumn, EvalTraceComparisonEntry, RunEvaluationTracesDataEntry } from './types';
import { TracesTableColumnGroup, TracesTableColumnType } from './types';
import { getTraceInfoInputs, shouldUseTraceInfoV3 } from './utils/TraceUtils';
import { SIMULATION_GOAL_KEY, SIMULATION_PERSONA_KEY } from './utils/SessionGroupingUtils';
import type { ModelTraceInfoV3 } from '../model-trace-explorer/ModelTrace.types';

const GROUP_PRIORITY = [
  TracesTableColumnGroup.BASE,
  TracesTableColumnGroup.EXPECTATION,
  TracesTableColumnGroup.ASSESSMENT,
  TracesTableColumnGroup.INFO,
  TracesTableColumnGroup.TAG,
] as const;

/** Preferred order *within* the BASE group by column ID */
const BASE_COLUMN_PRIORITY = [TRACE_ID_COLUMN_ID, INPUTS_COLUMN_ID, RESPONSE_COLUMN_ID] as const;

/** Preferred order *within* the INFO group by column ID */
const INFO_COLUMN_PRIORITY = [
  SESSION_COLUMN_ID,
  USER_COLUMN_ID,
  TRACE_NAME_COLUMN_ID,
  LOGGED_MODEL_COLUMN_ID,
  TOKENS_COLUMN_ID,
  COST_COLUMN_ID,
] as const;

/** Columns that should always appear at the end of the INFO group */
const INFO_COLUMN_LAST = [ISSUES_COLUMN_ID] as const;

/** Preferred order *within* the ASSESSMENT group by column ID */
const ASSESSMENT_COLUMN_PRIORITY = [KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT] as const;

/** Preferred order *within* the EXPECTATION group by column ID */
const EXPECTATION_COLUMN_PRIORITY = [createExpectationColumnId('expected_response')] as const;

const groupRank: Record<TracesTableColumnGroup, number> = Object.fromEntries(
  GROUP_PRIORITY.map((grp, idx) => [grp, idx]),
) as any;

const baseColumnRank: Record<string, number> = Object.fromEntries(BASE_COLUMN_PRIORITY.map((id, idx) => [id, idx]));
const infoColumnRank: Record<string, number> = Object.fromEntries(INFO_COLUMN_PRIORITY.map((id, idx) => [id, idx]));

const assessmentColumnRank: Record<string, number> = Object.fromEntries(
  ASSESSMENT_COLUMN_PRIORITY.map((id, idx) => [id, idx]),
);
const expectationColumnRank: Record<string, number> = Object.fromEntries(
  EXPECTATION_COLUMN_PRIORITY.map((id, idx) => [id, idx]),
);

export function sortGroupedColumns(
  columns: TracesTableColumn[],
  isComparing?: boolean,
  isGroupedBySession?: boolean,
): TracesTableColumn[] {
  return [...columns].sort((colA, colB) => {
    // If grouped by session, always put session column first
    if (isGroupedBySession) {
      if (colA.id === SESSION_COLUMN_ID) return -1;
      if (colB.id === SESSION_COLUMN_ID) return 1;
    }

    // If grouped by session, put goal and persona columns near the front (after session)
    if (isGroupedBySession) {
      const isGoalOrPersonaA = colA.id === SIMULATION_GOAL_COLUMN_ID || colA.id === SIMULATION_PERSONA_COLUMN_ID;
      const isGoalOrPersonaB = colB.id === SIMULATION_GOAL_COLUMN_ID || colB.id === SIMULATION_PERSONA_COLUMN_ID;
      if (isGoalOrPersonaA && !isGoalOrPersonaB) return -1;
      if (!isGoalOrPersonaA && isGoalOrPersonaB) return 1;
      // Between goal and persona, put goal first
      if (colA.id === SIMULATION_GOAL_COLUMN_ID && colB.id === SIMULATION_PERSONA_COLUMN_ID) return -1;
      if (colA.id === SIMULATION_PERSONA_COLUMN_ID && colB.id === SIMULATION_GOAL_COLUMN_ID) return 1;
    }

    // If comparing, always put request time column first
    if (isComparing) {
      if (colA.id === INPUTS_COLUMN_ID) return -1;
      if (colB.id === INPUTS_COLUMN_ID) return 1;
    }

    // 1) Compare their groups by precomputed rank.
    const groupA = colA.group ?? TracesTableColumnGroup.INFO;
    const groupB = colB.group ?? TracesTableColumnGroup.INFO;
    const groupComparison = groupRank[groupA] - groupRank[groupB];
    if (groupComparison !== 0) return groupComparison;

    // 2) Same group: within-group ordering, in GROUP_PRIORITY order
    if (groupA === TracesTableColumnGroup.BASE) {
      const rankA = baseColumnRank[colA.id] ?? Infinity;
      const rankB = baseColumnRank[colB.id] ?? Infinity;
      if (rankA !== rankB) return rankA - rankB;
      return colA.label.localeCompare(colB.label);
    }

    if (groupA === TracesTableColumnGroup.EXPECTATION) {
      const rankA = expectationColumnRank[colA.id] ?? Infinity;
      const rankB = expectationColumnRank[colB.id] ?? Infinity;
      if (rankA !== rankB) return rankA - rankB;
      return colA.label.localeCompare(colB.label);
    }

    if (groupA === TracesTableColumnGroup.ASSESSMENT) {
      const rankA = assessmentColumnRank[colA.id] ?? Infinity;
      const rankB = assessmentColumnRank[colB.id] ?? Infinity;
      if (rankA !== rankB) return rankA - rankB;
      return colA.label.localeCompare(colB.label);
    }

    if (groupA === TracesTableColumnGroup.INFO) {
      // Columns in INFO_COLUMN_LAST should always appear at the end
      const isLastA = INFO_COLUMN_LAST.includes(colA.id as (typeof INFO_COLUMN_LAST)[number]);
      const isLastB = INFO_COLUMN_LAST.includes(colB.id as (typeof INFO_COLUMN_LAST)[number]);
      if (isLastA && !isLastB) return 1;
      if (!isLastA && isLastB) return -1;

      const rankA = infoColumnRank[colA.id] ?? Infinity;
      const rankB = infoColumnRank[colB.id] ?? Infinity;
      if (rankA !== rankB) return rankA - rankB;
      return colA.label.localeCompare(colB.label);
    }

    // TAG (or any other fallback)
    return colA.label.localeCompare(colB.label);
  });
}

export const sortColumns = (columns: ColumnDef<EvalTraceComparisonEntry>[], selectedColumns: TracesTableColumn[]) => {
  return columns.sort((a, b) => {
    const getPriority = (col: typeof a) => {
      const colType = selectedColumns.find((c) => c.id === col.id)?.type;

      if (colType === TracesTableColumnType.INPUT) return 1;
      if (col.id === TRACE_NAME_COLUMN_ID) return 2;
      if (colType === TracesTableColumnType.TRACE_INFO) return 3;
      if (colType === TracesTableColumnType.INTERNAL_MONITOR_REQUEST_TIME) return 4;
      if (colType === TracesTableColumnType.ASSESSMENT) return 5;
      return 999; // keep any other columns after the known ones
    };

    // primary sort key: our priority number
    const diff = getPriority(a) - getPriority(b);
    if (diff !== 0) return diff;

    // secondary key: for assessment columns, prioritize 'Overall' and then sort alphabetically by label
    const aCol = selectedColumns.find((c) => c.id === a.id);
    const bCol = selectedColumns.find((c) => c.id === b.id);
    if (aCol?.type === TracesTableColumnType.ASSESSMENT && bCol?.type === TracesTableColumnType.ASSESSMENT) {
      if (aCol.id === KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT) return -1;
      if (bCol.id === KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT) return 1;
      return (aCol.label || '').localeCompare(bCol.label || '');
    }

    // tertiary key: original array order (stable sort fallback)
    return 0;
  });
};

export const traceInfoSortingFn = (
  traceInfoA: ModelTraceInfoV3 | undefined,
  traceInfoB: ModelTraceInfoV3 | undefined,
  colId: string,
) => {
  // only support sorting by request time for now
  if (!SORTABLE_INFO_COLUMNS.includes(colId)) {
    return 0;
  }

  const aVal = String(getTraceInfoValueWithColId(traceInfoA as ModelTraceInfoV3, colId) ?? '');
  const bVal = String(getTraceInfoValueWithColId(traceInfoB as ModelTraceInfoV3, colId) ?? '');

  return aVal.localeCompare(bVal, undefined, { numeric: true });
};

export const getTraceInfoValueWithColId = (traceInfo: ModelTraceInfoV3, colId: string) => {
  switch (colId) {
    case REQUEST_TIME_COLUMN_ID:
    case EXECUTION_DURATION_COLUMN_ID:
    case TAGS_COLUMN_ID:
    case STATE_COLUMN_ID:
      return traceInfo[colId];
    case SOURCE_COLUMN_ID:
      return traceInfo.tags;
    case TRACE_ID_COLUMN_ID:
      return traceInfo.trace_id;
    case SESSION_COLUMN_ID:
      return traceInfo.tags?.['mlflow.trace.session'];
    case SIMULATION_GOAL_COLUMN_ID:
      return traceInfo.trace_metadata?.['mlflow.simulation.goal'];
    case SIMULATION_PERSONA_COLUMN_ID:
      return traceInfo.trace_metadata?.['mlflow.simulation.persona'];
    case LINKED_PROMPTS_COLUMN_ID:
      return traceInfo.tags?.['mlflow.linkedPrompts'];
    case GIT_BRANCH_COLUMN_ID:
      return traceInfo.trace_metadata?.['mlflow.source.git.branch'];
    case GIT_COMMIT_COLUMN_ID:
      return traceInfo.trace_metadata?.['mlflow.source.git.commit'];
    default:
      // Return null for unknown column IDs to avoid breaking the UI
      return null;
  }
};

function getUniqueInputRequests(
  evaluationResults: RunEvaluationTracesDataEntry[],
): Map<string, RunEvaluationTracesDataEntry> {
  const resultMap = new Map<string, RunEvaluationTracesDataEntry>();
  // If there are duplicate input ids, we need to append a count to the key to ensure uniqueness.
  const duplicateIndexMap = new Map<string, number>();

  evaluationResults?.forEach((entry) => {
    let key = shouldUseTraceInfoV3([entry]) ? getTraceInfoInputs(entry.traceInfo as ModelTraceInfoV3) : entry.inputsId;
    if (resultMap.has(key)) {
      const currentCount = duplicateIndexMap.get(entry.inputsId) || 0;
      const newCount = currentCount + 1;
      duplicateIndexMap.set(entry.inputsId, newCount);
      key = `${entry.inputsId}_${newCount}`;
    }
    resultMap.set(key, entry);
  });
  return resultMap;
}

export function computeEvaluationsComparison(
  currentRunEvalResults: RunEvaluationTracesDataEntry[],
  otherRunEvalResults?: RunEvaluationTracesDataEntry[],
): EvalTraceComparisonEntry[] {
  if (isNil(otherRunEvalResults)) {
    return currentRunEvalResults.map((entry) => ({ currentRunValue: entry }));
  }

  // TODO(nsthorat): This logic does not work when a single eval run contains the same input ids, e.g. there is multiple evals with the same
  // input id. This is a bug in the current implementation.

  // Merge the two eval results by joining on inputsId. There may be results that are only present in one of the two.
  const otherRunEvalResultsMap = getUniqueInputRequests(otherRunEvalResults);

  const currentRunEvalResultsMap = getUniqueInputRequests(currentRunEvalResults);
  const allRequestIds = new Set([...currentRunEvalResultsMap.keys(), ...otherRunEvalResultsMap.keys()]);

  return Array.from(allRequestIds).map((inputsId) => {
    return {
      currentRunValue: currentRunEvalResultsMap.get(inputsId),
      otherRunValue: otherRunEvalResultsMap.get(inputsId),
    };
  });
}

/**
 * Returns simulation columns (goal/persona) that should be auto-selected based on trace metadata.
 * Only returns columns that exist in allColumns and are not already in selectedColumns.
 */
export function getSimulationColumnsToAdd(
  traces: ModelTraceInfoV3[],
  allColumns: TracesTableColumn[],
  selectedColumns: TracesTableColumn[],
): TracesTableColumn[] {
  if (traces.length === 0) {
    return [];
  }

  let hasGoalMetadata = false;
  let hasPersonaMetadata = false;

  for (const trace of traces) {
    if (!hasGoalMetadata && trace.trace_metadata?.[SIMULATION_GOAL_KEY]) {
      hasGoalMetadata = true;
    }
    if (!hasPersonaMetadata && trace.trace_metadata?.[SIMULATION_PERSONA_KEY]) {
      hasPersonaMetadata = true;
    }
    if (hasGoalMetadata && hasPersonaMetadata) {
      break;
    }
  }

  if (!hasGoalMetadata && !hasPersonaMetadata) {
    return [];
  }

  const columnsToAdd: TracesTableColumn[] = [];
  const goalColumn = allColumns.find((col) => col.id === SIMULATION_GOAL_COLUMN_ID);
  const personaColumn = allColumns.find((col) => col.id === SIMULATION_PERSONA_COLUMN_ID);

  if (hasGoalMetadata && goalColumn && !selectedColumns.some((col) => col.id === SIMULATION_GOAL_COLUMN_ID)) {
    columnsToAdd.push(goalColumn);
  }
  if (hasPersonaMetadata && personaColumn && !selectedColumns.some((col) => col.id === SIMULATION_PERSONA_COLUMN_ID)) {
    columnsToAdd.push(personaColumn);
  }

  return columnsToAdd;
}
