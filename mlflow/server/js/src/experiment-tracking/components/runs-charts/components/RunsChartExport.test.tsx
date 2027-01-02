import { describe, expect, jest, test } from '@jest/globals';
import { renderWithIntl } from '../../../../common/utils/TestUtils.react18';
import { LazyPlot } from '../../LazyPlot';
import { createChartImageDownloadHandler } from '../hooks/useChartImageDownloadHandler';
import type { RunsChartAxisDef, RunsChartsRunData } from './RunsCharts.common';
import { RunsContourPlot } from './RunsContourPlot';
import { RunsScatterPlot } from './RunsScatterPlot';

jest.mock('../../LazyPlot', () => ({
  LazyPlot: jest.fn(() => null),
}));

jest.mock('../hooks/useChartImageDownloadHandler', () => ({
  createChartImageDownloadHandler: jest.fn(() => jest.fn()),
}));

const createRun = (uuid: string, values: Record<string, number>): RunsChartsRunData => ({
  uuid,
  displayName: `Name of ${uuid}`,
  metrics: Object.fromEntries(
    Object.entries(values).map(([key, value]) => [key, { key, value, step: 0, timestamp: 0 }]),
  ),
  params: Object.fromEntries(Object.entries(values).map(([key, value]) => [key, { key, value }])),
  tags: {},
  images: {},
});

describe.each([
  ['scatter', RunsScatterPlot],
  ['contour', RunsContourPlot],
] as const)('%s chart export', (chartType, Component) => {
  test.each<RunsChartAxisDef['type']>(['METRIC', 'PARAM'])(
    'keeps labels aligned with points after filtering missing %s values',
    (type) => {
      const runsData = [
        createRun('missing-x', { y: 2, z: 3 }),
        createRun('zero-run', { x: 0, y: 0, z: 0 }),
        createRun('missing-y', { x: 1, z: 3 }),
        ...(chartType === 'contour' ? [createRun('missing-z', { x: 1, y: 2 })] : []),
        createRun('measured-run', { x: 4, y: 8, z: 12 }),
        createRun('missing-all', {}),
      ];

      renderWithIntl(
        <Component
          runsData={runsData}
          xAxis={{ type, key: 'x' }}
          yAxis={{ type, key: 'y' }}
          zAxis={{ type, key: 'z' }}
          onSetDownloadHandler={jest.fn()}
        />,
      );

      const [data] = jest.mocked(createChartImageDownloadHandler).mock.lastCall ?? [];
      const expectedPoints = {
        x: [0, 4],
        y: [0, 8],
        text: ['Name of zero-run', 'Name of measured-run'],
        customdata:
          chartType === 'contour'
            ? [
                ['zero-run', 'Name of zero-run', 0],
                ['measured-run', 'Name of measured-run', 12],
              ]
            : [
                ['zero-run', 'Name of zero-run'],
                ['measured-run', 'Name of measured-run'],
              ],
      };
      expect(data?.find((trace) => trace.type === 'scatter')).toEqual(
        expect.objectContaining({ ...expectedPoints, mode: 'text+markers' }),
      );
      const [plotProps] = jest.mocked(LazyPlot).mock.lastCall ?? [];
      expect(plotProps.data.find((trace) => trace.type === 'scatter')).toEqual(
        expect.objectContaining({ ...expectedPoints, mode: 'markers' }),
      );
    },
  );

  test('exports no point labels when every run is missing coordinates', () => {
    renderWithIntl(
      <Component
        runsData={[createRun('missing-all', {})]}
        xAxis={{ type: 'METRIC', key: 'x' }}
        yAxis={{ type: 'METRIC', key: 'y' }}
        zAxis={{ type: 'METRIC', key: 'z' }}
        onSetDownloadHandler={jest.fn()}
      />,
    );

    const [data] = jest.mocked(createChartImageDownloadHandler).mock.lastCall ?? [];
    expect(data?.find((trace) => trace.type === 'scatter')).toEqual(
      expect.objectContaining({ x: [], y: [], text: [], customdata: [], mode: 'text+markers' }),
    );
  });
});
