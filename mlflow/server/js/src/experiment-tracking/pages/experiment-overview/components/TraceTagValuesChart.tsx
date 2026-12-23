import { useMemo, useState } from 'react';
import { truncate, uniqueId } from 'lodash';
import { ChartLineIcon, SimpleSelect, SimpleSelectOption, useDesignSystemTheme } from '@databricks/design-system';
import { FormattedMessage, useIntl } from 'react-intl';
import { Bar, BarChart, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import {
  AggregationType,
  MetricViewType,
  TraceMetricKey,
  type MetricDataPoint,
} from '@databricks/web-shared/model-trace-explorer';
import { useOverviewChartContext } from '../OverviewChartContext';
import { useTraceMetricsQuery } from '../hooks/useTraceMetricsQuery';
import { formatTimestampForTraceMetrics, getTimestampFromDataPoint, useChartColors } from '../utils/chartUtils';
import {
  DEFAULT_CHART_CONTENT_HEIGHT,
  OverviewChartContainer,
  OverviewChartEmptyState,
  OverviewChartErrorState,
  OverviewChartHeader,
  OverviewChartLoadingState,
  ScrollableTooltip,
  useChartXAxisProps,
  useChartYAxisProps,
  useScrollableLegendProps,
} from './OverviewChartComponents';

const MAX_POINTS = 1000;
const MAX_VALUES = 20;
const formatTagValue = (value: string) => truncate(value, { length: 24 });
const renderTagValueLegend = (value: string) => (
  <span title={value} css={{ color: 'var(--db-text-base)', fontSize: 'var(--db-font-size-sm)' }}>
    {formatTagValue(value)}
  </span>
);

export function buildTagValueSeries(points: MetricDataPoint[], timeBuckets: number[], intervalSeconds: number) {
  const buckets = timeBuckets.map((timestamp) => ({
    name: formatTimestampForTraceMetrics(timestamp, intervalSeconds),
    counts: new Map<string, number>(),
  }));
  const byTimestamp = new Map(timeBuckets.map((timestamp, index) => [timestamp, buckets[index].counts]));
  const values = new Set<string>();
  for (const point of points) {
    const value = point.dimensions['tag_value'];
    const bucket = byTimestamp.get(getTimestampFromDataPoint(point));
    if (value === undefined || !bucket) continue;
    values.add(value);
    bucket.set(value, (bucket.get(value) ?? 0) + (point.values[AggregationType.COUNT] ?? 0));
  }
  return { buckets, values: [...values].sort() };
}

export function TraceTagValuesChart() {
  const { experimentIds, timeSeriesStartTimeMs, endTimeMs, timeIntervalSeconds, timeBuckets, filters } =
    useOverviewChartContext();
  const intl = useIntl();
  const { theme } = useDesignSystemTheme();
  const title = intl.formatMessage({
    defaultMessage: 'Traces by tag value',
    description: 'Title of the trace tag chart',
  });
  const [selectId] = useState(() => uniqueId('trace-tag-key-'));
  const [selectedKey, setSelectedKey] = useState<string>();
  const xAxisProps = useChartXAxisProps();
  const yAxisProps = useChartYAxisProps();
  const legendProps = useScrollableLegendProps();
  const { getChartColor } = useChartColors();
  const query = {
    experimentIds,
    startTimeMs: timeSeriesStartTimeMs,
    endTimeMs,
    viewType: MetricViewType.TRACES,
    metricName: TraceMetricKey.TRACE_COUNT,
    aggregations: [{ aggregation_type: AggregationType.COUNT }],
    filters,
    maxResults: MAX_POINTS + 1,
  };
  const keys = useTraceMetricsQuery({
    ...query,
    dimensions: ['tag_key'],
    enabled: timeSeriesStartTimeMs !== undefined && endTimeMs !== undefined,
  });
  const keyPoints = keys.data?.data_points ?? [];
  const tagKeys = keyPoints.map((point) => point.dimensions['tag_key']).filter(Boolean);
  const key = selectedKey && tagKeys.includes(selectedKey) ? selectedKey : tagKeys[0];
  const keyLimitReached = keyPoints.length > MAX_POINTS;
  const counts = useTraceMetricsQuery({
    ...query,
    dimensions: key ? [`tag_value:${key}`] : undefined,
    timeIntervalSeconds,
    enabled: Boolean(key) && !keyLimitReached,
  });
  const { buckets, values } = useMemo(
    () => buildTagValueSeries(counts.data?.data_points ?? [], timeBuckets, timeIntervalSeconds),
    [counts.data, timeBuckets, timeIntervalSeconds],
  );
  const limitReached =
    keyLimitReached || (counts.data?.data_points?.length ?? 0) > MAX_POINTS || values.length > MAX_VALUES;

  if (keys.isLoading) return <OverviewChartLoadingState />;
  if (keys.error) return <OverviewChartErrorState />;

  let content;
  if (counts.isLoading) {
    content = <OverviewChartLoadingState height={DEFAULT_CHART_CONTENT_HEIGHT} />;
  } else if (counts.error) {
    content = <OverviewChartErrorState height={DEFAULT_CHART_CONTENT_HEIGHT} />;
  } else if (limitReached) {
    content = (
      <OverviewChartEmptyState
        message={
          <FormattedMessage
            defaultMessage="Too many tag values or time buckets to chart. Narrow the time range or choose a different tag."
            description="Message shown when the trace tag value chart would be too large"
          />
        }
      />
    );
  } else if (values.length === 0) {
    content = <OverviewChartEmptyState />;
  } else {
    const emptyValueLabel = intl.formatMessage({
      defaultMessage: '(empty)',
      description: 'Label for an empty trace tag value in the chart legend',
    });
    content = (
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={buckets} margin={{ top: 10, right: 20, left: 10, bottom: 0 }}>
          <XAxis dataKey="name" {...xAxisProps} />
          <YAxis {...yAxisProps} allowDecimals={false} />
          <Tooltip
            content={
              <ScrollableTooltip
                formatter={(count, name) => [count, formatTagValue(name)]}
                componentId="mlflow.overview.usage.traces.view_traces_link"
              />
            }
            cursor={{ fill: theme.colors.actionTertiaryBackgroundHover }}
            wrapperStyle={{ pointerEvents: 'auto', maxWidth: 'min(256px, 80%)', overflowWrap: 'anywhere' }}
          />
          <Legend {...legendProps} formatter={renderTagValueLegend} />
          {values.map((value, index) => (
            <Bar
              key={value}
              stackId="tag-values"
              name={value || emptyValueLabel}
              dataKey={(bucket: (typeof buckets)[number]) => bucket.counts.get(value) ?? 0}
              fill={getChartColor(index)}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    );
  }

  return (
    <OverviewChartContainer componentId="mlflow.overview.usage.trace_tag_values" role="region" aria-label={title}>
      <div css={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
        <OverviewChartHeader icon={<ChartLineIcon />} title={title} />
        {key && !keyLimitReached && (
          <SimpleSelect
            id={selectId}
            componentId="mlflow.overview.usage.trace_tag_values.tag_key"
            aria-label={intl.formatMessage({ defaultMessage: 'Tag key', description: 'Trace tag chart key selector' })}
            value={key}
            onChange={({ target }) => setSelectedKey(target.value)}
          >
            {tagKeys.map((tagKey) => (
              <SimpleSelectOption key={tagKey} value={tagKey}>
                {tagKey}
              </SimpleSelectOption>
            ))}
          </SimpleSelect>
        )}
      </div>
      <div css={{ height: DEFAULT_CHART_CONTENT_HEIGHT }}>{content}</div>
    </OverviewChartContainer>
  );
}
