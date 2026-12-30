import {
  FormUI,
  SimpleSelect,
  SimpleSelectOption,
  SimpleSelectOptionGroup,
  Typography,
} from '@databricks/design-system';
import { escape, truncate } from 'lodash';
import { useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';
import type { RunInfoEntity } from '../types';
import { getStableColorForRun } from '../utils/RunNameUtils';
import { CompareRunPlotContainer } from './CompareRunPlotContainer';
import CompareRunUtil from './CompareRunUtil';
import { LazyPlot } from './LazyPlot';

type Value = { key: string; value: number | string };

type CompareRunBarProps = {
  runInfos: RunInfoEntity[];
  runDisplayNames: string[];
  metricLists: Value[][];
  paramLists: Value[][];
  colorByRunUuid: Record<string, string>;
};

const paramPrefix = 'param-';
const metricPrefix = 'metric-';

export const CompareRunBar = ({
  runInfos,
  runDisplayNames,
  metricLists,
  paramLists,
  colorByRunUuid,
}: CompareRunBarProps) => {
  const intl = useIntl();
  const [selection, setSelection] = useState<{ key: string; isParam: boolean }>();
  const numericParams = paramLists.map((list) =>
    list.map(({ key, value }) => {
      const number = typeof value === 'string' && !value.trim() ? NaN : Number(value);
      return { key, value: Number.isFinite(number) ? number : NaN };
    }),
  );
  const paramKeys = CompareRunUtil.getKeys(numericParams, true);
  const metricKeys = CompareRunUtil.getKeys(metricLists, false);

  const bars = selection
    ? runInfos.flatMap(({ runUuid }, index) => {
        const list = (selection.isParam ? numericParams : metricLists)[index];
        const entry = list.find(({ key }) => key === selection.key);
        if (!entry) {
          return [];
        }
        return {
          runUuid,
          name: escape(runDisplayNames[index]),
          tickName: escape(truncate(runDisplayNames[index], { length: 24 })),
          value: Number(entry.value),
          color: colorByRunUuid[runUuid] || getStableColorForRun(runUuid),
        };
      })
    : [];
  const runIds = bars.map(({ runUuid }) => runUuid);

  return (
    <CompareRunPlotContainer
      controls={
        <>
          <div>
            <FormUI.Label htmlFor="bar-value-selector">
              <FormattedMessage
                defaultMessage="Value:"
                description="Label for the value selector in the compare-runs bar chart"
              />
            </FormUI.Label>
          </div>
          <SimpleSelect
            id="bar-value-selector"
            componentId="mlflow.compare-runs.bar-chart.value-selector"
            css={{ width: '100%' }}
            placeholder={intl.formatMessage({
              defaultMessage: 'Select parameter or metric',
              description: 'Placeholder for the value selector in the compare-runs bar chart',
            })}
            onChange={({ target: { value } }) => {
              const isParam = value.startsWith(paramPrefix);
              const key = value.slice((isParam ? paramPrefix : metricPrefix).length);
              setSelection({ key, isParam });
            }}
          >
            <SimpleSelectOptionGroup
              label={intl.formatMessage({
                defaultMessage: 'Parameters',
                description: 'Parameter option group in the compare-runs bar chart',
              })}
            >
              {paramKeys.map((key) => (
                <SimpleSelectOption key={key} value={paramPrefix + key}>
                  {key}
                </SimpleSelectOption>
              ))}
            </SimpleSelectOptionGroup>
            <SimpleSelectOptionGroup
              label={intl.formatMessage({
                defaultMessage: 'Metrics',
                description: 'Metric option group in the compare-runs bar chart',
              })}
            >
              {metricKeys.map((key) => (
                <SimpleSelectOption key={key} value={metricPrefix + key}>
                  {key}
                </SimpleSelectOption>
              ))}
            </SimpleSelectOptionGroup>
          </SimpleSelect>
        </>
      }
    >
      {selection ? (
        <LazyPlot
          css={{ width: '100%' }}
          data={[
            {
              type: 'bar',
              x: runIds,
              y: bars.map(({ value }) => value),
              text: bars.map(({ name, runUuid }) => `${name} · ${runUuid.slice(0, 8)}`),
              textposition: 'none',
              hovertemplate: '%{text}<br>%{y}<extra></extra>',
              marker: { color: bars.map(({ color }) => color) },
            },
          ]}
          layout={{
            height: 450,
            margin: { t: 30 },
            xaxis: {
              type: 'category',
              tickmode: 'array',
              tickvals: runIds,
              ticktext: bars.map(({ tickName, runUuid }) => `${tickName}<br>${runUuid.slice(0, 8)}`),
              automargin: true,
              title: intl.formatMessage({
                defaultMessage: 'Run',
                description: 'X axis title in the compare-runs bar chart',
              }),
            },
            yaxis: { title: escape(selection.key), automargin: true },
          }}
          config={{ responsive: true, displaylogo: false }}
          useResizeHandler
        />
      ) : (
        <div css={{ minHeight: 450, display: 'grid', placeItems: 'center' }}>
          <Typography.Text size="xl">
            <FormattedMessage
              defaultMessage="Select a parameter or metric to plot."
              description="Prompt shown before selecting a value in the compare-runs bar chart"
            />
          </Typography.Text>
        </div>
      )}
    </CompareRunPlotContainer>
  );
};
