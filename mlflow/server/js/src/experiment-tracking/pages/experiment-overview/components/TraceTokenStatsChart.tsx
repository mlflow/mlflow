import React, { useCallback } from 'react';
import { useDesignSystemTheme, BarChartIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, ReferenceLine } from 'recharts';
import { useTraceTokenStatsChartData } from '../hooks/useTraceTokenStatsChartData';
import {
  OverviewChartLoadingState,
  OverviewChartErrorState,
  OverviewChartEmptyState,
  OverviewChartHeader,
  OverviewChartContainer,
  ScrollableTooltip,
  useChartXAxisProps,
  useChartYAxisProps,
  useScrollableLegendProps,
  DEFAULT_CHART_CONTENT_HEIGHT,
} from './OverviewChartComponents';
import { formatCount, useLegendHighlight, getLineDotStyle } from '../utils/chartUtils';
import { useOverviewChartContext } from '../OverviewChartContext';

interface TraceTokenStatsChartProps {
  title?: React.ReactNode;
  subtitle?: React.ReactNode;
}

export const TraceTokenStatsChart: React.FC<TraceTokenStatsChartProps> = ({ title, subtitle }) => {
  const { theme } = useDesignSystemTheme();
  const xAxisProps = useChartXAxisProps();
  const yAxisProps = useChartYAxisProps();
  const scrollableLegendProps = useScrollableLegendProps();
  const { getOpacity, handleLegendMouseEnter, handleLegendMouseLeave } = useLegendHighlight();
  const { experimentIds, timeIntervalSeconds } = useOverviewChartContext();

  // Fetch and process token stats chart data
  const { chartData, avgTokens, isLoading, error, hasData } = useTraceTokenStatsChartData();

  const tooltipFormatter = useCallback(
    (value: number, name: string) => [formatCount(value), name] as [string, string],
    [],
  );

  // Line colors
  const lineColors = {
    p50: theme.colors.green300,
    p90: theme.colors.green500,
    p99: theme.colors.yellow500,
  };

  if (isLoading) {
    return <OverviewChartLoadingState />;
  }

  if (error) {
    return <OverviewChartErrorState />;
  }

  return (
    <OverviewChartContainer componentId="mlflow.charts.trace_token_stats">
      <OverviewChartHeader
        icon={<BarChartIcon />}
        title={
          title ?? <FormattedMessage defaultMessage="Tokens per Trace" description="Title for the token stats chart" />
        }
        value={avgTokens !== undefined ? formatCount(Math.round(avgTokens)) : undefined}
        subtitle={
          avgTokens !== undefined
            ? (subtitle ?? (
                <FormattedMessage defaultMessage="avg per trace" description="Subtitle for average tokens per trace" />
              ))
            : undefined
        }
      />

      {/* Chart */}
      <div
        css={{
          height: DEFAULT_CHART_CONTENT_HEIGHT,
          marginTop: 'var(--db-space-2)',
        }}
      >
        {hasData ? (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 10, right: 30, left: 10, bottom: 0 }}>
              <XAxis dataKey="name" {...xAxisProps} />
              <YAxis {...yAxisProps} />
              <Tooltip
                content={
                  <ScrollableTooltip
                    formatter={tooltipFormatter}
                    componentId="mlflow.overview.usage.token_stats.view_traces_link"
                    linkConfig={{
                      experimentId: experimentIds[0],
                      timeIntervalSeconds,
                    }}
                  />
                }
                cursor={{ stroke: theme.colors.actionTertiaryBackgroundHover }}
                wrapperStyle={{ pointerEvents: 'auto' }}
              />
              <Line
                type="monotone"
                dataKey="p50"
                stroke={lineColors.p50}
                strokeWidth={2}
                dot={getLineDotStyle(lineColors.p50)}
                name="p50"
                strokeOpacity={getOpacity('p50')}
              />
              <Line
                type="monotone"
                dataKey="p90"
                stroke={lineColors.p90}
                strokeWidth={2}
                dot={getLineDotStyle(lineColors.p90)}
                name="p90"
                strokeOpacity={getOpacity('p90')}
              />
              <Line
                type="monotone"
                dataKey="p99"
                stroke={lineColors.p99}
                strokeWidth={2}
                dot={getLineDotStyle(lineColors.p99)}
                name="p99"
                strokeOpacity={getOpacity('p99')}
              />
              {avgTokens !== undefined && (
                <ReferenceLine
                  y={avgTokens}
                  stroke={theme.colors.textSecondary}
                  strokeDasharray="4 4"
                  label={{
                    value: `AVG (${formatCount(Math.round(avgTokens))})`,
                    position: 'insideTopRight',
                    fill: theme.colors.textSecondary,
                    fontSize: 10,
                  }}
                />
              )}
              <Legend
                verticalAlign="bottom"
                iconType="plainline"
                onMouseEnter={handleLegendMouseEnter}
                onMouseLeave={handleLegendMouseLeave}
                {...scrollableLegendProps}
              />
            </LineChart>
          </ResponsiveContainer>
        ) : (
          <OverviewChartEmptyState />
        )}
      </div>
    </OverviewChartContainer>
  );
};
