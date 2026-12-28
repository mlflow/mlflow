import { countBy } from 'lodash';
import moment from 'moment';
import type { IntlShape } from 'react-intl';
import type { RunEntity } from '../../types';
import { tableToCsv } from '../../utils/CsvUtils';
import { getDisplayedEvalRunDatasetInput } from '../eval-run-details/datasetLineage';
import { EVAL_RUNS_COLUMN_LABELS, EvalRunsTableColumnId } from './ExperimentEvaluationRunsTable.constants';
import {
  EVAL_RUN_TYPE_LABELS,
  UNNAMED_EVAL_RUN_DATASET_MESSAGE,
  getEvalRunCellValueBasedOnColumn,
  getVisibleEvalRunsColumns,
  isEvalRunTest,
  isUnnamedEvalRunDataset,
  parseEvalRunsTableKeyedColumnKey,
} from './ExperimentEvaluationRunsTable.utils';
import type { ExperimentEvaluationRunsPageMode } from './hooks/useExperimentEvaluationRunsPageMode';

const getCsvValue = (
  columnId: string,
  run: RunEntity,
  intl: IntlShape,
  modelNames: ReadonlyMap<string, string>,
): string | number | undefined => {
  switch (columnId) {
    case EvalRunsTableColumnId.runName:
      return run.info.runName;
    case EvalRunsTableColumnId.status:
      return run.info.status;
    case EvalRunsTableColumnId.type:
      return intl.formatMessage(EVAL_RUN_TYPE_LABELS[isEvalRunTest(run) ? 'test' : 'eval']);
    case EvalRunsTableColumnId.createdAt: {
      const startTime = Number(run.info.startTime);
      return startTime && Number.isFinite(startTime) ? moment(startTime).format('YYYY-MM-DD HH:mm:ss') : undefined;
    }
    case EvalRunsTableColumnId.dataset: {
      const dataset = getDisplayedEvalRunDatasetInput(run.inputs?.datasetInputs)?.dataset;
      if (!dataset) {
        return undefined;
      }
      return isUnnamedEvalRunDataset(dataset.name)
        ? intl.formatMessage(UNNAMED_EVAL_RUN_DATASET_MESSAGE)
        : dataset.name;
    }
    case EvalRunsTableColumnId.datasetVersion:
      return getDisplayedEvalRunDatasetInput(run.inputs?.datasetInputs)?.dataset?.digest;
    case EvalRunsTableColumnId.modelVersion: {
      const modelId = run.inputs?.modelInputs?.[0]?.modelId;
      return modelId && (modelNames.get(modelId) ?? modelId);
    }
    default:
      return getEvalRunCellValueBasedOnColumn(columnId, run);
  }
};

export const evalRunsToCsv = ({
  runs,
  selectedColumns,
  uniqueColumns,
  viewMode,
  intl,
  modelNames = new Map<string, string>(),
}: {
  runs: RunEntity[];
  selectedColumns: Record<string, boolean>;
  uniqueColumns: string[];
  viewMode: ExperimentEvaluationRunsPageMode;
  intl: IntlShape;
  modelNames?: ReadonlyMap<string, string>;
}): string => {
  const columnIds = getVisibleEvalRunsColumns(viewMode, true, uniqueColumns, selectedColumns).flatMap(({ id }) =>
    id && id !== EvalRunsTableColumnId.checkbox && id !== EvalRunsTableColumnId.visibility ? [id] : [],
  );
  const keyedColumnIds = new Set(columnIds.filter(parseEvalRunsTableKeyedColumnKey));
  const labels = columnIds.map((id) => {
    const label = EVAL_RUNS_COLUMN_LABELS[id as EvalRunsTableColumnId];
    return label ? intl.formatMessage(label) : (parseEvalRunsTableKeyedColumnKey(id)?.key ?? id);
  });
  const counts = countBy(labels);
  // Reserve qualified names so resolving a duplicate cannot introduce another collision.
  const headers = labels.map((label, index) =>
    keyedColumnIds.has(columnIds[index]) && (counts[label] > 1 || keyedColumnIds.has(label)) ? columnIds[index] : label,
  );

  return tableToCsv(
    headers,
    runs.map((run) => columnIds.map((id) => getCsvValue(id, run, intl, modelNames))),
  );
};
