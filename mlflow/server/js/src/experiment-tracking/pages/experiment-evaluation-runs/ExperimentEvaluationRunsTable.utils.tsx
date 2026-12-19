import { defineMessage } from 'react-intl';
import { MLFLOW_RUN_TYPE_TAG, MLFLOW_RUN_TYPE_VALUE_TEST } from '../../constants';
import { DEFAULT_INLINE_DATASET_NAME } from '../../types';
import type { RunEntity } from '../../types';
import type { EvalRunQualityCriteria } from './EvalRunQualityCriteria';
import type { ExperimentRunsSelectorResult } from '../../components/experiment-page/utils/experimentRuns.selector';
import type { KeyValueEntity } from '../../../common/types';
import {
  EvalRunsTableKeyedColumnPrefix,
  getExperimentEvalRunsDefaultColumns,
} from './ExperimentEvaluationRunsTable.constants';
import { KeyedValueCell, SortableHeaderCell } from './ExperimentEvaluationRunsTableCellRenderers';
import type { ExperimentEvaluationRunsPageMode } from './hooks/useExperimentEvaluationRunsPageMode';

export const EVAL_RUN_TYPE_LABELS = {
  test: defineMessage({
    defaultMessage: 'Test',
    description: 'Type pill text for a regression-test run in the evaluation runs table',
  }),
  eval: defineMessage({
    defaultMessage: 'Eval',
    description: 'Type pill text for a regular evaluation run in the evaluation runs table',
  }),
};

export const UNNAMED_EVAL_RUN_DATASET_MESSAGE = defineMessage({
  defaultMessage: 'Unnamed dataset',
  description:
    'Eval runs table > dataset column > label for a dataset logged without a meaningful name (e.g. inline code/local data)',
});

export const isEvalRunTest = (run: RunEntity) =>
  run.data?.tags?.find(({ key }) => key === MLFLOW_RUN_TYPE_TAG)?.value === MLFLOW_RUN_TYPE_VALUE_TEST;

export const isUnnamedEvalRunDataset = (name: string) => !name || name === DEFAULT_INLINE_DATASET_NAME;

export const createEvalRunsTableKeyedColumnKey = (columnType: EvalRunsTableKeyedColumnPrefix, key: string): string =>
  [columnType, key].join('.');
export const parseEvalRunsTableKeyedColumnKey = (
  key: string,
): undefined | { columnType: EvalRunsTableKeyedColumnPrefix; key: string } => {
  const [columnType, ...rest] = key.split('.');
  if (
    !rest.length ||
    !Object.values(EvalRunsTableKeyedColumnPrefix).includes(columnType as EvalRunsTableKeyedColumnPrefix)
  ) {
    return undefined;
  }
  return {
    columnType: columnType as EvalRunsTableKeyedColumnPrefix,
    key: rest.join('.'),
  };
};

export const getEvalRunCellValueBasedOnColumn = (columnId: string, rowData: RunEntity): string | number | undefined => {
  const { columnType, key: rowDataKey } = parseEvalRunsTableKeyedColumnKey(columnId) ?? {};
  if (!rowDataKey) {
    return undefined;
  }
  switch (columnType) {
    case EvalRunsTableKeyedColumnPrefix.METRIC:
      return rowData.data?.metrics?.find((metric) => metric.key === rowDataKey)?.value ?? undefined;
    case EvalRunsTableKeyedColumnPrefix.PARAM:
      return rowData.data?.params?.find((param) => param.key === rowDataKey)?.value ?? undefined;
    case EvalRunsTableKeyedColumnPrefix.TAG:
      return rowData.data?.tags?.find((tag) => tag.key === rowDataKey)?.value ?? undefined;
    default:
      return undefined;
  }
};

export const getVisibleEvalRunsColumns = (
  viewMode: ExperimentEvaluationRunsPageMode,
  enableNewEvalRunsUi: boolean | undefined,
  uniqueColumns: string[],
  selectedColumns: Record<string, boolean>,
  getQualityCriteria?: (run: RunEntity) => EvalRunQualityCriteria | undefined,
) => {
  const allColumns = getExperimentEvalRunsDefaultColumns(viewMode, enableNewEvalRunsUi, getQualityCriteria);

  // add a column for each available metric, param, or tag
  uniqueColumns.forEach((column) => {
    const parsedColumn = parseEvalRunsTableKeyedColumnKey(column);
    const isMetricColumn = parsedColumn?.columnType === EvalRunsTableKeyedColumnPrefix.METRIC;

    allColumns.push({
      id: column,
      accessorFn: (row) => {
        if ('subRuns' in row) {
          return undefined;
        }
        return getEvalRunCellValueBasedOnColumn(column, row);
      },
      cell: KeyedValueCell,
      header: SortableHeaderCell,
      enableSorting: true,
      // Use 'basic' (numeric) sorting for metrics, 'alphanumeric' for params/tags
      sortingFn: isMetricColumn ? 'basic' : 'alphanumeric',
      meta: {
        styles: {
          minWidth: 100,
          maxWidth: 200,
        },
      },
    });
  });
  return allColumns.filter((column) => selectedColumns[column.id ?? '']);
};

// Mirror the legacy `ExperimentRunsSelectorResult` shape so the shared RunsSearchAutoComplete /
// filter tooling can be reused as-is. Used by the V2 eval-runs toolbar.
export const getRunTableMetadata = (runsData: RunEntity[]): ExperimentRunsSelectorResult => {
  const metricKeys = new Set<string>();
  const paramKeys = new Set<string>();
  const tags: Record<string, KeyValueEntity>[] = [];
  const runInfos = runsData.map((run) => run.info);
  const metricsList = runsData.map((run) => run.data.metrics ?? []);
  const paramsList = runsData.map((run) => run.data.params ?? []);
  const datasetsList = runsData.map((run) => run.inputs?.datasetInputs ?? []);

  runsData.forEach((run) => {
    run.data.metrics?.forEach((metric) => metricKeys.add(metric.key));
    run.data.params?.forEach((param) => paramKeys.add(param.key));
    const runTags: Record<string, KeyValueEntity> = {};
    run.data.tags?.forEach((tag) => {
      runTags[tag.key] = { key: tag.key, value: tag.value };
    });
    tags.push(runTags);
  });

  return {
    runInfos,
    metricsList,
    paramsList,
    metricKeyList: Array.from(metricKeys),
    paramKeyList: Array.from(paramKeys),
    tagsList: tags,
    datasetsList,
  } as ExperimentRunsSelectorResult;
};
