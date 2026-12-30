import { describe, expect, it } from '@jest/globals';
import { renderHook } from '@testing-library/react';
import type { LoggedModelProto } from '../../../types';
import {
  getMetricByDatasetChartDataKey,
  useExperimentLoggedModelsChartsData,
} from './useExperimentLoggedModelsChartsData';

describe('useExperimentLoggedModelsChartsData', () => {
  it('should use the latest value of each metric regardless of the logging order', () => {
    const loggedModels: LoggedModelProto[] = [
      {
        info: { model_id: 'm-1', name: 'model-1' },
        data: {
          metrics: [
            { key: 'loss', value: 0.5, step: 2, timestamp: 1 },
            { key: 'loss', value: 0.9, step: 0, timestamp: 3 },
            { key: 'loss', value: 0.7, step: 1, timestamp: 1, dataset_name: 'train' },
            { key: 'loss', value: 0.8, step: 0, timestamp: 2, dataset_name: 'train' },
          ],
        },
      },
    ];

    const { result } = renderHook(() => useExperimentLoggedModelsChartsData(loggedModels));

    expect(result.current[0].metrics[getMetricByDatasetChartDataKey('loss')].value).toBe(0.5);
    expect(result.current[0].metrics[getMetricByDatasetChartDataKey('loss', 'train')].value).toBe(0.7);
  });
});
