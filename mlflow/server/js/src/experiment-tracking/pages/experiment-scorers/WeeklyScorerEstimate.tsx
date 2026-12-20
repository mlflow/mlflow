import { useState } from 'react';
import { FormattedMessage } from '@databricks/i18n';
import { Typography } from '@databricks/design-system';
import { useDebounce } from 'use-debounce';
import { searchMlflowTracesQueryFn } from '@databricks/web-shared/genai-traces-table';
import { AggregationType, MetricViewType, TraceMetricKey } from '@databricks/web-shared/model-trace-explorer';
import { useQuery } from '../../../common/utils/reactQueryHooks';
import { useTraceMetricsQuery } from '../experiment-overview/hooks/useTraceMetricsQuery';

const WEEK_MS = 7 * 24 * 60 * 60 * 1000;
const FILTERED_TRACE_LIMIT = 500;

interface WeeklyScorerEstimateProps {
  experimentId: string;
  sampleRate: number;
  filter?: string;
}

export function WeeklyScorerEstimate({ experimentId, sampleRate, filter = '' }: WeeklyScorerEstimateProps) {
  const [endTimeMs] = useState(Date.now);
  const startTimeMs = endTimeMs - WEEK_MS;
  const trimmedFilter = filter.trim();
  const [debouncedFilter] = useDebounce(trimmedFilter, 400);
  const isCurrentFilter = trimmedFilter === debouncedFilter;
  const traceCount = useTraceMetricsQuery({
    experimentIds: [experimentId],
    startTimeMs,
    endTimeMs,
    viewType: MetricViewType.TRACES,
    metricName: TraceMetricKey.TRACE_COUNT,
    aggregations: [{ aggregation_type: AggregationType.COUNT }],
    enabled: isCurrentFilter && !trimmedFilter,
  });
  const filteredTraceCount = useQuery({
    queryKey: ['scorer-estimate-matching-traces', experimentId, debouncedFilter, startTimeMs, endTimeMs],
    queryFn: async ({ signal }) => {
      const traces = await searchMlflowTracesQueryFn({
        signal,
        locations: [{ type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: experimentId } }],
        filter: `timestamp_ms >= ${startTimeMs} AND timestamp_ms < ${endTimeMs} AND ${debouncedFilter}`,
        pageSize: 100,
        limit: FILTERED_TRACE_LIMIT,
      });
      return traces.length;
    },
    enabled: isCurrentFilter && Boolean(trimmedFilter),
    retry: false,
  });

  if (!isCurrentFilter) return null;
  const result = trimmedFilter ? filteredTraceCount : traceCount;
  if (result.isError) {
    return (
      <Typography.Hint>
        <FormattedMessage
          defaultMessage="Weekly estimate unavailable"
          description="Judge run estimate failed to load"
        />
      </Typography.Hint>
    );
  }
  if (!result.isSuccess) return null;

  const count = trimmedFilter
    ? (filteredTraceCount.data ?? 0)
    : (traceCount.data?.data_points?.[0]?.values[AggregationType.COUNT] ?? 0);
  const runs = Math.round((count * sampleRate) / 100);
  // shortcut: a filtered search that hits the cap only provides a lower bound.
  const atLeast = Boolean(trimmedFilter) && count >= FILTERED_TRACE_LIMIT;
  return (
    <Typography.Hint>
      {atLeast ? (
        <FormattedMessage
          defaultMessage="Estimated weekly judge runs: at least {runs, number}"
          description="Lower-bound estimate based on last week's matching trace volume and the current sample rate"
          values={{ runs }}
        />
      ) : (
        <FormattedMessage
          defaultMessage="Estimated weekly judge runs: {runs, number}"
          description="Estimate based on last week's trace volume and the current sample rate"
          values={{ runs }}
        />
      )}
    </Typography.Hint>
  );
}
