import React from 'react';
import { WrenchIcon, CheckCircleIcon, ClockIcon, XCircleFillIcon } from '@databricks/design-system';
import { FormattedMessage } from 'react-intl';
import { useToolCallStatisticsData } from '../hooks/useToolCallStatisticsData';
import { formatCount, formatLatency } from '../utils/chartUtils';
import { StatCard } from './OverviewLayoutComponents';
import { OverviewChartErrorState } from './OverviewChartComponents';

export const ToolCallStatistics: React.FC = () => {
  // Fetch and process tool call statistics using the custom hook
  const { totalCalls, failedCalls, successRate, avgLatency, isLoading, error } = useToolCallStatisticsData();

  if (error) {
    return <OverviewChartErrorState />;
  }

  return (
    <div
      css={{
        display: 'flex',
        gap: 'var(--db-space-4)',
        flexWrap: 'wrap',
      }}
    >
      <StatCard
        icon={<WrenchIcon />}
        iconColor="var(--db-accent-text)"
        iconBgColor="color-mix(in srgb, var(--db-accent-text) 10%, transparent)"
        value={formatCount(totalCalls)}
        label={
          <FormattedMessage defaultMessage="Total Tool Calls" description="Label for total tool calls statistic" />
        }
        isLoading={isLoading}
      />
      <StatCard
        icon={<ClockIcon />}
        iconColor="var(--db-caution-text)"
        iconBgColor="color-mix(in srgb, var(--db-caution-text) 10%, transparent)"
        value={formatLatency(avgLatency)}
        label={<FormattedMessage defaultMessage="Avg Latency" description="Label for average latency statistic" />}
        isLoading={isLoading}
      />
      <StatCard
        icon={<CheckCircleIcon />}
        iconColor="var(--db-positive-text)"
        iconBgColor="color-mix(in srgb, var(--db-positive-text) 10%, transparent)"
        value={`${successRate.toFixed(2)}%`}
        label={<FormattedMessage defaultMessage="Success Rate" description="Label for success rate statistic" />}
        isLoading={isLoading}
      />
      <StatCard
        icon={<XCircleFillIcon />}
        iconColor="var(--db-negative-text)"
        iconBgColor="color-mix(in srgb, var(--db-negative-text) 10%, transparent)"
        value={formatCount(failedCalls)}
        label={<FormattedMessage defaultMessage="Failed Calls" description="Label for failed calls statistic" />}
        isLoading={isLoading}
      />
    </div>
  );
};
