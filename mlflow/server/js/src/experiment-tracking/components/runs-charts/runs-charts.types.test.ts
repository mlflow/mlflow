import { describe, test, expect } from '@jest/globals';
import {
  RunsChartsBarCardConfig,
  RunsChartsCardConfig,
  RunsChartsLineCardConfig,
  RunsChartType,
} from './runs-charts.types';
import type { RunsChartsRunData } from './components/RunsCharts.common';

describe('RunsChartsCardConfig.getBaseChartAndSectionConfigs', () => {
  const createMockRunData = (metrics: Record<string, any>): RunsChartsRunData => ({
    uuid: 'test-run-uuid',
    displayName: 'Test Run',
    metrics,
    params: {},
    tags: {},
    images: {},
  });

  describe('nodeLevelMetricsConfig integration', () => {
    test('creates Node system metrics section and charts when common node metrics are provided', () => {
      const runsData = [
        createMockRunData({
          'system/node_0/cpu_utilization_percentage': { key: 'system/node_0/cpu_utilization_percentage', value: 50 },
          'system/node_1/cpu_utilization_percentage': { key: 'system/node_1/cpu_utilization_percentage', value: 60 },
        }),
      ];

      const nodeLevelMetricsConfig = {
        nodeIndexes: ['0', '1'],
        commonMetrics: ['cpu_utilization_percentage'],
        gpuIndexes: [],
        commonGpuMetrics: [],
        enabled: true as const,
      };

      const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
        runsData,
        nodeLevelMetricsConfig,
      });

      // Verify Node system metrics section was created
      const nodeSectionExists = resultSectionSet.some((section) => section.name === 'Node system metrics');
      expect(nodeSectionExists).toBe(true);

      // Verify chart was created for the common metric
      const cpuChart = resultChartSet.find(
        (chart) =>
          chart instanceof RunsChartsLineCardConfig &&
          chart.nodeLevelSystemMetricConfiguration?.metric === 'cpu_utilization_percentage' &&
          chart.nodeLevelSystemMetricConfiguration?.type === 'node',
      ) as RunsChartsLineCardConfig;

      expect(cpuChart).toBeDefined();
      expect(cpuChart.displayName).toBe('cpu_utilization_percentage');
      expect(cpuChart.selectedMetricKeys).toEqual([
        'system/node_0/cpu_utilization_percentage',
        'system/node_1/cpu_utilization_percentage',
      ]);
    });

    test('creates GPU system metrics section and charts when common GPU metrics are provided', () => {
      const runsData = [
        createMockRunData({
          'system/node_0/gpu_0_utilization_percentage': {
            key: 'system/node_0/gpu_0_utilization_percentage',
            value: 70,
          },
          'system/node_1/gpu_0_utilization_percentage': {
            key: 'system/node_1/gpu_0_utilization_percentage',
            value: 80,
          },
        }),
      ];

      const nodeLevelMetricsConfig = {
        nodeIndexes: ['0', '1'],
        commonMetrics: [],
        gpuIndexes: [0],
        commonGpuMetrics: ['utilization_percentage'],
        enabled: true as const,
      };

      const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
        runsData,
        nodeLevelMetricsConfig,
      });

      // Verify GPU system metrics section was created
      const gpuSectionExists = resultSectionSet.some((section) => section.name === 'GPU system metrics');
      expect(gpuSectionExists).toBe(true);

      // Verify chart was created for the common GPU metric
      const gpuChart = resultChartSet.find(
        (chart) =>
          chart instanceof RunsChartsLineCardConfig &&
          chart.nodeLevelSystemMetricConfiguration?.metric === 'utilization_percentage' &&
          chart.nodeLevelSystemMetricConfiguration?.type === 'gpu',
      ) as RunsChartsLineCardConfig;

      expect(gpuChart).toBeDefined();
      expect(gpuChart.displayName).toBe('utilization_percentage');
      expect(gpuChart.selectedMetricKeys).toEqual([
        'system/node_0/gpu_0_utilization_percentage',
        'system/node_1/gpu_0_utilization_percentage',
      ]);
    });

    test('creates charts for multiple GPU indexes across multiple nodes', () => {
      const runsData = [
        createMockRunData({
          'system/node_0/gpu_0_power_usage_watts': { key: 'system/node_0/gpu_0_power_usage_watts', value: 100 },
          'system/node_0/gpu_1_power_usage_watts': { key: 'system/node_0/gpu_1_power_usage_watts', value: 110 },
          'system/node_1/gpu_0_power_usage_watts': { key: 'system/node_1/gpu_0_power_usage_watts', value: 120 },
          'system/node_1/gpu_1_power_usage_watts': { key: 'system/node_1/gpu_1_power_usage_watts', value: 130 },
        }),
      ];

      const nodeLevelMetricsConfig = {
        nodeIndexes: ['0', '1'],
        commonMetrics: [],
        gpuIndexes: [0, 1],
        commonGpuMetrics: ['power_usage_watts'],
        enabled: true as const,
      };

      const { resultChartSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
        runsData,
        nodeLevelMetricsConfig,
      });

      const powerChart = resultChartSet.find(
        (chart) =>
          chart instanceof RunsChartsLineCardConfig &&
          chart.nodeLevelSystemMetricConfiguration?.metric === 'power_usage_watts',
      ) as RunsChartsLineCardConfig;

      expect(powerChart).toBeDefined();
      expect(powerChart.selectedMetricKeys).toEqual([
        'system/node_0/gpu_0_power_usage_watts',
        'system/node_0/gpu_1_power_usage_watts',
        'system/node_1/gpu_0_power_usage_watts',
        'system/node_1/gpu_1_power_usage_watts',
      ]);
    });

    test('does not create node-level sections when nodeLevelMetricsConfig is disabled', () => {
      const runsData = [
        createMockRunData({
          'system/node_0/cpu_utilization_percentage': { key: 'system/node_0/cpu_utilization_percentage', value: 50 },
        }),
      ];

      const nodeLevelMetricsConfig = {
        nodeIndexes: [],
        commonMetrics: [],
        gpuIndexes: [],
        commonGpuMetrics: [],
        enabled: false,
      };

      const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
        runsData,
        nodeLevelMetricsConfig,
      });

      // Verify Node/GPU system metrics sections were not created
      const nodeSectionExists = resultSectionSet.some((section) => section.name === 'Node system metrics');
      const gpuSectionExists = resultSectionSet.some((section) => section.name === 'GPU system metrics');

      expect(nodeSectionExists).toBe(false);
      expect(gpuSectionExists).toBe(false);

      // Verify no node-level charts were created
      const nodeLevelCharts = resultChartSet.filter(
        (chart) => chart instanceof RunsChartsLineCardConfig && chart.nodeLevelSystemMetricConfiguration,
      );
      expect(nodeLevelCharts).toHaveLength(0);
    });

    test('does not create sections when common metrics arrays are empty', () => {
      const runsData = [createMockRunData({})];

      const nodeLevelMetricsConfig = {
        nodeIndexes: ['0'],
        commonMetrics: [],
        gpuIndexes: [],
        commonGpuMetrics: [],
        enabled: true as const,
      };

      const { resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
        runsData,
        nodeLevelMetricsConfig,
      });

      const nodeSectionExists = resultSectionSet.some((section) => section.name === 'Node system metrics');
      const gpuSectionExists = resultSectionSet.some((section) => section.name === 'GPU system metrics');

      expect(nodeSectionExists).toBe(false);
      expect(gpuSectionExists).toBe(false);
    });
  });

  test('uses section-relative display names for generated nested metric charts', () => {
    const runsData = [
      createMockRunData({
        'train/losses/grouped_by_x/after_y/mae': {
          key: 'train/losses/grouped_by_x/after_y/mae',
          value: 0.1,
          step: 0,
        },
        'system/gpu_1': {
          key: 'system/gpu_1',
          value: 10,
          step: 2,
        },
      }),
    ];

    const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
      runsData,
    });

    const nestedMetricChart = resultChartSet.find(
      (chart) => 'metricKey' in chart && chart.metricKey === 'train/losses/grouped_by_x/after_y/mae',
    );
    const systemMetricChart = resultChartSet.find(
      (chart) => 'metricKey' in chart && chart.metricKey === 'system/gpu_1',
    );

    expect(nestedMetricChart?.displayName).toBe('mae');
    expect(systemMetricChart?.displayName).toBe('gpu_1');
    expect(resultSectionSet.some((section) => section.name === 'train/losses/grouped_by_x/after_y')).toBe(true);
    expect(resultSectionSet.some((section) => section.name === 'System metrics')).toBe(true);
  });
});

describe('RunsChartsCardConfig.updateChartAndSectionConfigs', () => {
  const createRunData = (uuid: string, step: number): RunsChartsRunData => ({
    uuid,
    displayName: uuid,
    metrics: { eval_MAE: { key: 'eval_MAE', value: 0.5, step, timestamp: 0 } },
    params: {},
    tags: {},
    images: {},
  });

  const getChartType = (charts: RunsChartsCardConfig[]) =>
    charts.find((chart) => 'metricKey' in chart && chart.metricKey === 'eval_MAE')?.type;

  const updateCharts = (initialRunsData: RunsChartsRunData[], runsData: RunsChartsRunData[]) => {
    const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
      runsData: initialRunsData,
    });
    return RunsChartsCardConfig.updateChartAndSectionConfigs({
      compareRunCharts: resultChartSet,
      compareRunSections: resultSectionSet,
      runsData,
      isAccordionReordered: false,
    });
  };

  test('converts a generated bar chart to a line chart when a run has multiple steps', () => {
    const { resultChartSet, isResultUpdated } = updateCharts(
      [createRunData('run_a', 0)],
      [createRunData('run_a', 0), createRunData('run_b', 4)],
    );

    expect(isResultUpdated).toBe(true);
    expect(getChartType(resultChartSet)).toBe(RunsChartType.LINE);
  });

  test('converts a generated line chart back to a bar chart when no run has multiple steps', () => {
    const { resultChartSet, isResultUpdated } = updateCharts(
      [createRunData('run_a', 0), createRunData('run_b', 4)],
      [createRunData('run_a', 0)],
    );

    expect(isResultUpdated).toBe(true);
    expect(getChartType(resultChartSet)).toBe(RunsChartType.BAR);
  });

  test('does not change the type of a user-configured chart', () => {
    const { resultChartSet, resultSectionSet } = RunsChartsCardConfig.getBaseChartAndSectionConfigs({
      runsData: [createRunData('run_a', 4)],
    });
    const userConfiguredCharts = resultChartSet.map((chart) => ({ ...chart, isGenerated: false }));

    const { resultChartSet: updatedChartSet, isResultUpdated } = RunsChartsCardConfig.updateChartAndSectionConfigs({
      compareRunCharts: userConfiguredCharts,
      compareRunSections: resultSectionSet,
      runsData: [createRunData('run_a', 0)],
      isAccordionReordered: false,
    });

    expect(isResultUpdated).toBe(false);
    expect(getChartType(updatedChartSet)).toBe(RunsChartType.LINE);
  });
});

describe('RunsChartsCardConfig.getDisplayNameForUpdatedMetricSelection', () => {
  test('preserves the display name when a legacy chart selection is normalized', () => {
    const config = new RunsChartsBarCardConfig(true);
    config.metricKey = 'train/loss';
    config.displayName = 'loss';

    expect(RunsChartsCardConfig.getDisplayNameForUpdatedMetricSelection(config, ['train/loss'])).toBe('loss');
  });

  test('clears the display name when the selected metric changes', () => {
    const config = new RunsChartsLineCardConfig(true);
    config.metricKey = 'train/loss';
    config.selectedMetricKeys = ['train/loss'];
    config.displayName = 'loss';

    expect(
      RunsChartsCardConfig.getDisplayNameForUpdatedMetricSelection(config, ['validation/accuracy']),
    ).toBeUndefined();
  });
});
