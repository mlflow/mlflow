import { jest, describe, test, expect } from '@jest/globals';
import type { RunsMetricsLinePlotProps } from './RunsMetricsLinePlot';
import { RunsMetricsLinePlot } from './RunsMetricsLinePlot';
import { renderWithIntl, cleanup } from '../../../../common/utils/TestUtils.react18';
import { LazyPlot } from '../../LazyPlot';
import type { PlotParams } from 'react-plotly.js';
import { RunsChartsLineChartXAxisType } from './RunsCharts.common';

jest.mock('../../LazyPlot', () => ({
  LazyPlot: jest.fn(() => null),
}));

describe('RunsMetricsLinePlot', () => {
  const defaultProps: RunsMetricsLinePlotProps = {
    metricKey: 'testMetric',
    xAxisKey: RunsChartsLineChartXAxisType.STEP,
    lineSmoothness: 0,
    runsData: [
      {
        displayName: 'Run 1',
        uuid: 'run-1',
        metricsHistory: {
          testMetric: [
            { value: 0, step: 0, key: 'testMetric', timestamp: 1100 },
            { value: 10, step: 1, key: 'testMetric', timestamp: 1200 },
            { value: 20, step: 2, key: 'testMetric', timestamp: 1300 },
            { value: 30, step: 3, key: 'testMetric', timestamp: 1400 },
          ],
        },
      },
    ],
    selectedXAxisMetricKey: '',
  };

  // Helper function to get the last rendered props of the LazyPlot component
  const getLastRenderedPlotProps = (): PlotParams => {
    const [props] = jest.mocked(LazyPlot).mock.lastCall ?? [];
    return props;
  };

  test('it should properly filter negative values when using log scale on X axis', () => {
    // Render with linear scale and expect all values to be present
    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xAxisScaleType="linear" />);
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ x: [0, 1, 2, 3] }));
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ y: [0, 10, 20, 30] }));
    cleanup();

    // Render with log scale and expect non-positive values to be filtered out
    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xAxisScaleType="log" />);
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ x: [1, 2, 3] }));
    expect(getLastRenderedPlotProps().data[0]).toEqual(expect.objectContaining({ y: [10, 20, 30] }));
    cleanup();
  });

  test('keeps metric X and Y points aligned on a log axis', () => {
    const props: RunsMetricsLinePlotProps = {
      ...defaultProps,
      xAxisKey: RunsChartsLineChartXAxisType.METRIC,
      selectedXAxisMetricKey: 'xMetric',
      runsData: [
        {
          ...defaultProps.runsData[0],
          metricsHistory: {
            ...defaultProps.runsData[0].metricsHistory,
            xMetric: [-1, 10, 100, 1000].map((value, step) => ({
              value,
              step,
              key: 'xMetric',
              timestamp: 1100 + step * 100,
            })),
          },
        },
      ],
    };

    renderWithIntl(<RunsMetricsLinePlot {...props} xAxisScaleType="log" />);

    expect(getLastRenderedPlotProps().data[0]).toEqual(
      expect.objectContaining({ x: [10, 100, 1000], y: [10, 20, 30] }),
    );
    expect(getLastRenderedPlotProps().layout.xaxis).toEqual(expect.objectContaining({ type: 'log' }));
    cleanup();
  });

  test('it should clear zoom ranges after autoscale', () => {
    const { rerender } = renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xRange={[1, 2]} yRange={[10, 20]} />);

    expect(getLastRenderedPlotProps().layout).toEqual(
      expect.objectContaining({
        xaxis: expect.objectContaining({ range: [1, 2], autorange: false }),
        yaxis: expect.objectContaining({ range: [10, 20], autorange: false }),
      }),
    );

    rerender(<RunsMetricsLinePlot {...defaultProps} />);

    expect(getLastRenderedPlotProps().layout).toEqual(
      expect.objectContaining({
        xaxis: expect.objectContaining({ range: undefined, autorange: true }),
        yaxis: expect.objectContaining({ range: undefined, autorange: true }),
      }),
    );
  });

  test('it should fill the group band as a closed shape instead of down to zero', () => {
    const entry = (value: number, step: number) => ({ value, step, key: 'testMetric', timestamp: 1000 + step });
    const min = [entry(1.0, 0), entry(1.01, 1), entry(1.02, 2)];
    const max = [entry(1.05, 0), entry(1.06, 1), entry(1.07, 2)];
    const groupRunData = {
      displayName: 'Group 1',
      uuid: 'group-1',
      groupParentInfo: {
        isRemainingRunsGroup: false,
        groupingValues: [],
        groupId: 'group-1',
        runUuids: ['run-1', 'run-2'],
        aggregatedMetricData: {},
        aggregatedParamData: {},
      },
      metricsHistory: { testMetric: min },
      aggregatedMetricsHistory: { testMetric: { min, max, average: min } },
    } as RunsMetricsLinePlotProps['runsData'][number];

    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} runsData={[groupRunData]} />);

    const [bandTrace] = getLastRenderedPlotProps().data;
    expect(bandTrace).toEqual(
      expect.objectContaining({
        fill: 'toself',
        x: [2, 1, 0, 0, 1, 2],
        y: [1.02, 1.01, 1.0, 1.05, 1.06, 1.07],
      }),
    );
  });

  test('it should drop steps where either bound is not finite from the group band', () => {
    const entry = (value: number, step: number) => ({ value, step, key: 'testMetric', timestamp: 1000 + step });
    // Step 1 has a NaN in both bounds; step 2 has only a non-finite max (one run logged Infinity)
    const min = [entry(1.0, 0), entry(NaN, 1), entry(1.02, 2), entry(1.03, 3)];
    const max = [entry(1.05, 0), entry(NaN, 1), entry(Infinity, 2), entry(1.08, 3)];
    const groupRunData = {
      displayName: 'Group 1',
      uuid: 'group-1',
      groupParentInfo: {
        isRemainingRunsGroup: false,
        groupingValues: [],
        groupId: 'group-1',
        runUuids: ['run-1', 'run-2'],
        aggregatedMetricData: {},
        aggregatedParamData: {},
      },
      metricsHistory: { testMetric: min },
      aggregatedMetricsHistory: { testMetric: { min, max, average: min } },
    } as RunsMetricsLinePlotProps['runsData'][number];

    renderWithIntl(<RunsMetricsLinePlot {...defaultProps} runsData={[groupRunData]} />);

    const [bandTrace] = getLastRenderedPlotProps().data;
    expect(bandTrace).toEqual(
      expect.objectContaining({
        fill: 'toself',
        x: [3, 0, 0, 3],
        y: [1.03, 1.0, 1.05, 1.08],
      }),
    );
  });

  test.each([
    { description: 'steps start at 0', firstStep: 0, nanAtStepZero: false },
    { description: 'steps start at 1', firstStep: 1, nanAtStepZero: false },
    { description: 'step 0 has a NaN bound', firstStep: 0, nanAtStepZero: true },
  ])(
    'it should keep both bounds of the group band on a log X axis when $description',
    ({ firstStep, nanAtStepZero }) => {
      const entry = (value: number, step: number) => ({ value, step, key: 'testMetric', timestamp: 1000 + step });
      const steps = [0, 1, 2, 3].filter((step) => step >= firstStep);
      const min = steps.map((step) => entry(nanAtStepZero && step === 0 ? NaN : 1.0 + step / 100, step));
      const max = steps.map((step) => entry(1.05 + step / 100, step));
      const groupRunData = {
        displayName: 'Group 1',
        uuid: 'group-1',
        groupParentInfo: {
          isRemainingRunsGroup: false,
          groupingValues: [],
          groupId: 'group-1',
          runUuids: ['run-1', 'run-2'],
          aggregatedMetricData: {},
          aggregatedParamData: {},
        },
        metricsHistory: { testMetric: min },
        aggregatedMetricsHistory: { testMetric: { min, max, average: min } },
      } as RunsMetricsLinePlotProps['runsData'][number];

      renderWithIntl(<RunsMetricsLinePlot {...defaultProps} xAxisScaleType="log" runsData={[groupRunData]} />);

      const [bandTrace] = getLastRenderedPlotProps().data;
      expect(bandTrace).toEqual(
        expect.objectContaining({
          fill: 'toself',
          x: [3, 2, 1, 1, 2, 3],
          y: [1.03, 1.02, 1.01, 1.06, 1.07, 1.08],
        }),
      );
    },
  );

  test('it should keep the relative-time origin of the group band when a leading bound is not finite', () => {
    const entry = (value: number, step: number) => ({ value, step, key: 'testMetric', timestamp: 1000 * (step + 1) });
    const min = [entry(1.0, 0), entry(1.01, 1), entry(1.02, 2)];
    const max = [entry(NaN, 0), entry(1.06, 1), entry(1.07, 2)];
    const groupRunData = {
      displayName: 'Group 1',
      uuid: 'group-1',
      groupParentInfo: {
        isRemainingRunsGroup: false,
        groupingValues: [],
        groupId: 'group-1',
        runUuids: ['run-1', 'run-2'],
        aggregatedMetricData: {},
        aggregatedParamData: {},
      },
      metricsHistory: { testMetric: min },
      aggregatedMetricsHistory: { testMetric: { min, max, average: min } },
    } as RunsMetricsLinePlotProps['runsData'][number];

    renderWithIntl(
      <RunsMetricsLinePlot
        {...defaultProps}
        xAxisKey={RunsChartsLineChartXAxisType.TIME_RELATIVE}
        runsData={[groupRunData]}
      />,
    );

    const [bandTrace, dataTrace] = getLastRenderedPlotProps().data;
    expect(dataTrace).toEqual(expect.objectContaining({ x: [0, 1, 2] }));
    expect(bandTrace).toEqual(
      expect.objectContaining({
        fill: 'toself',
        x: [2, 1, 1, 2],
        y: [1.02, 1.01, 1.06, 1.07],
      }),
    );
  });
});
