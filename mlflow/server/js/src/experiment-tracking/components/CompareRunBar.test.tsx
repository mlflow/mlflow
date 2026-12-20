import { select } from '@databricks/design-system/test-utils/rtl';
import { describe, expect, it, jest } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithIntl, screen } from '../../common/utils/TestUtils.react18';
import type { RunInfoEntity } from '../types';
import { getStableColorForRun } from '../utils/RunNameUtils';
import { CompareRunBar } from './CompareRunBar';

jest.mock('./LazyPlot', () => ({
  LazyPlot: ({ data, layout }: { data: unknown; layout: unknown }) => (
    <pre data-testid="bar-plot">{JSON.stringify({ data, layout })}</pre>
  ),
}));

describe('CompareRunBar', () => {
  it('plots selected metric and parameter values by run ID with the configured colors', async () => {
    const runIds = ['run-1', 'run-2', 'run-3'];
    const customColor = '#113355';
    renderWithIntl(
      <CompareRunBar
        runInfos={runIds.map((runUuid) => ({ runUuid }) as RunInfoEntity)}
        runDisplayNames={['Same name', 'Same name', 'Other name']}
        paramLists={[[{ key: 'max-depth', value: '3' }], [], [{ key: 'max-depth', value: '8' }]]}
        metricLists={[[{ key: 'validation-error', value: 0 }], [{ key: 'validation-error', value: 1.5 }], []]}
        colorByRunUuid={{ 'run-2': customColor }}
      />,
    );

    expect(screen.getByText('Select a parameter or metric to plot.')).toBeInTheDocument();
    const selector = screen.getByRole('combobox', { name: 'Value:' });

    await userEvent.click(selector);
    await userEvent.click(select.getOptions(selector)[select.getOptionNames(selector).indexOf('validation-error')]);
    expect(JSON.parse(screen.getByTestId('bar-plot').textContent ?? '{}')).toMatchObject({
      data: [{ x: ['run-1', 'run-2'], y: [0, 1.5], marker: { color: [getStableColorForRun('run-1'), customColor] } }],
      layout: {
        xaxis: { ticktext: ['Same name<br>run-1', 'Same name<br>run-2'] },
        yaxis: { title: 'validation-error' },
      },
    });

    await userEvent.click(selector);
    await userEvent.click(select.getOptions(selector)[select.getOptionNames(selector).indexOf('max-depth')]);
    expect(JSON.parse(screen.getByTestId('bar-plot').textContent ?? '{}')).toMatchObject({
      data: [{ x: ['run-1', 'run-3'], y: ['3', '8'] }],
      layout: { yaxis: { title: 'max-depth' } },
    });
  });
});
