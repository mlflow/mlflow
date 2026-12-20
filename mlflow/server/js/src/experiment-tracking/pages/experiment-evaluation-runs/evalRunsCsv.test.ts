import { test, expect } from '@jest/globals';
import { createIntl } from 'react-intl';
import { MLFLOW_RUN_TYPE_TAG, MLFLOW_RUN_TYPE_VALUE_TEST } from '../../constants';
import type { RunEntity } from '../../types';
import { evalRunsToCsv } from './evalRunsCsv';
import { ExperimentEvaluationRunsPageMode } from './hooks/useExperimentEvaluationRunsPageMode';

const run: RunEntity = {
  info: {
    artifactUri: '',
    endTime: 0,
    experimentId: 'one',
    lifecycleStage: 'active',
    runUuid: 'run-one',
    runName: 'Baseline, "A"',
    startTime: 0,
    status: 'FINISHED',
  },
  inputs: {
    datasetInputs: [
      {
        dataset: { digest: 'd1', name: 'dataset', profile: '', schema: '', source: '', sourceType: 'code' },
        tags: [],
      },
    ],
    modelInputs: [{ modelId: 'm-1' }],
  },
  data: {
    metrics: [
      { key: 'accuracy', value: -0.98123456, timestamp: 0, step: 0 },
      { key: 'hidden', value: 9, timestamp: 0, step: 0 },
    ],
    params: [{ key: 'template', value: '=A1' }],
    tags: [{ key: MLFLOW_RUN_TYPE_TAG, value: MLFLOW_RUN_TYPE_VALUE_TEST }],
  },
};

const intl = createIntl({ locale: 'en' });

test('uses the visible table order and keeps raw metrics, model names, and blank values', () => {
  const secondRun = {
    ...run,
    inputs: undefined,
    info: { ...run.info, runName: 'Candidate' },
    data: {
      metrics: [],
      params: [],
      tags: [],
    },
  };
  expect(
    evalRunsToCsv({
      runs: [run, secondRun],
      selectedColumns: {
        checkbox: true,
        visibility: true,
        run_name: true,
        quality: true,
        type: true,
        dataset: true,
        dataset_version: true,
        model_version: true,
        'metric.accuracy': true,
        'metric.hidden': false,
        'param.template': true,
        'metric.absentFromTable': true,
      },
      uniqueColumns: ['metric.hidden', 'metric.accuracy', 'param.template'],
      viewMode: ExperimentEvaluationRunsPageMode.CHARTS,
      intl,
      modelNames: new Map([['m-1', 'Scorer model']]),
    }),
  ).toBe(
    '"Run Name","Type","Dataset","Dataset version","Version","accuracy","template"\n' +
      `"Baseline, ""A""","Test","Unnamed dataset","d1","Scorer model","-0.98123456","'=A1"\n` +
      '"Candidate","Eval",,,,,\n',
  );
});

test('exports the stored dataset name and version when an inline input comes first', () => {
  const mixedInputRun: RunEntity = {
    ...run,
    inputs: {
      datasetInputs: [
        ...(run.inputs?.datasetInputs ?? []),
        {
          dataset: {
            digest: 'stored-v1',
            name: 'golden-set',
            profile: '',
            schema: '',
            source: '{"dataset_id":"stored-id"}',
            sourceType: 'mlflow_evaluation_dataset',
          },
          tags: [],
        },
      ],
    },
  };
  expect(
    evalRunsToCsv({
      runs: [mixedInputRun],
      selectedColumns: { dataset: true, dataset_version: true },
      uniqueColumns: [],
      viewMode: ExperimentEvaluationRunsPageMode.CHARTS,
      intl,
    }),
  ).toBe('"Dataset","Dataset version"\n"golden-set","stored-v1"\n');
});

test('qualifies ambiguous headers and falls back to the logged model ID', () => {
  expect(
    evalRunsToCsv({
      runs: [run],
      selectedColumns: {
        model_version: true,
        'metric.accuracy': true,
        'param.accuracy': true,
        'tag.metric.accuracy': true,
      },
      uniqueColumns: ['metric.accuracy', 'param.accuracy', 'tag.metric.accuracy'],
      viewMode: ExperimentEvaluationRunsPageMode.TRACES,
      intl,
    }),
  ).toBe('"Version","metric.accuracy","param.accuracy","tag.metric.accuracy"\n"m-1","-0.98123456",,\n');
});
