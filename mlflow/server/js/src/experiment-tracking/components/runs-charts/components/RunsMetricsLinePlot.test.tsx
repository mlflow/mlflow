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
});
