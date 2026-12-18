import { useMemo, useCallback } from 'react';
import { MetricViewType, AggregationType, TraceMetricKey } from '@databricks/web-shared/model-trace-explorer';
import { useTraceMetricsQuery } from './useTraceMetricsQuery';
import { formatTimestampForTraceMetrics, useTimestampValueMap } from '../utils/chartUtils';
import { useOverviewChartContext } from '../OverviewChartContext';
import { shouldEnableBatchedTokenMetricQueries } from '../../../../common/utils/FeatureUtils';

const TOKEN_TIME_SERIES_METRIC_NAMES = [TraceMetricKey.INPUT_TOKENS, TraceMetricKey.OUTPUT_TOKENS];

export interface TokenUsageChartDataPoint {
  name: string;
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  cacheCreationTokens: number;
  timestampMs: number;
}

export interface UseTraceTokenUsageChartDataResult {
  chartData: TokenUsageChartDataPoint[];
  totalTokens: number;
  totalInputTokens: number;
  totalOutputTokens: number;
  /** Total cache read tokens in the time range */
  totalCacheReadTokens: number;
  /** Total cache creation tokens in the time range */
  totalCacheCreationTokens: number;
  isLoading: boolean;
  error: unknown;
  hasData: boolean;
}

export function useTraceTokenUsageChartData({
  enabled = true,
}: { enabled?: boolean } = {}): UseTraceTokenUsageChartDataResult {
  const { experimentIds, startTimeMs, timeSeriesStartTimeMs, endTimeMs, timeIntervalSeconds, timeBuckets, filters } =
    useOverviewChartContext();

  const isBatchingEnabled = Boolean(shouldEnableBatchedTokenMetricQueries());
  const commonParams = {
    experimentIds,
    startTimeMs: timeSeriesStartTimeMs,
    endTimeMs,
    viewType: MetricViewType.TRACES,
    filters,
  };
  const timeSeriesAggregations = [{ aggregation_type: AggregationType.SUM }];

  // Batched path: single query for input + output tokens
  const {
    data: batchedData,
    isLoading: isLoadingBatched,
    error: batchedError,
  } = useTraceMetricsQuery({
    ...commonParams,
    metricNames: TOKEN_TIME_SERIES_METRIC_NAMES,
    aggregations: timeSeriesAggregations,
    timeIntervalSeconds,
    enabled: isBatchingEnabled && enabled,
  });

  // Non-batched path: separate queries
  const {
    data: inputData,
    isLoading: isLoadingInput,
    error: inputError,
  } = useTraceMetricsQuery({
    ...commonParams,
    metricName: TraceMetricKey.INPUT_TOKENS,
    aggregations: timeSeriesAggregations,
    timeIntervalSeconds,
    enabled: !isBatchingEnabled && enabled,
  });

  const {
    data: outputData,
    isLoading: isLoadingOutput,
    error: outputError,
  } = useTraceMetricsQuery({
    ...commonParams,
    metricName: TraceMetricKey.OUTPUT_TOKENS,
    aggregations: timeSeriesAggregations,
    timeIntervalSeconds,
    enabled: !isBatchingEnabled && enabled,
  });

  // Fetch cache read tokens over time
  const { data: cacheReadTokensData } = useTraceMetricsQuery({
    ...commonParams,
    metricName: TraceMetricKey.CACHE_READ_INPUT_TOKENS,
    aggregations: [{ aggregation_type: AggregationType.SUM }],
    timeIntervalSeconds,
    enabled,
  });

  // Fetch cache creation tokens over time
  const { data: cacheCreationTokensData } = useTraceMetricsQuery({
    ...commonParams,
    metricName: TraceMetricKey.CACHE_CREATION_INPUT_TOKENS,
    aggregations: [{ aggregation_type: AggregationType.SUM }],
    timeIntervalSeconds,
    enabled,
  });

  // Fetch total tokens (without time bucketing) for the header.
  // Uses [SUM, AVG] so React Query deduplicates with the identical call
  // in useTraceTokenStatsChartData.
  const {
    data: totalData,
    isLoading: isLoadingTotal,
    error: totalError,
  } = useTraceMetricsQuery({
    ...commonParams,
    startTimeMs,
    metricName: TraceMetricKey.TOTAL_TOKENS,
    aggregations: [{ aggregation_type: AggregationType.SUM }, { aggregation_type: AggregationType.AVG }],
    enabled,
  });

  // The series can start before the selected range (aligned to the oldest bucket), so the header
  // totals come from whole-range queries.
  const hasAlignedSeriesStart = timeSeriesStartTimeMs !== startTimeMs;
  const wholeRangeParams = {
    ...commonParams,
    startTimeMs,
    aggregations: [{ aggregation_type: AggregationType.SUM }],
  };
  const {
    data: wholeRangeBatchedData,
    isLoading: isLoadingWholeRangeBatched,
    error: wholeRangeBatchedError,
  } = useTraceMetricsQuery({
    ...wholeRangeParams,
    metricNames: TOKEN_TIME_SERIES_METRIC_NAMES,
    enabled: isBatchingEnabled && enabled && hasAlignedSeriesStart,
  });
  const {
    data: wholeRangeInputData,
    isLoading: isLoadingWholeRangeInput,
    error: wholeRangeInputError,
  } = useTraceMetricsQuery({
    ...wholeRangeParams,
    metricName: TraceMetricKey.INPUT_TOKENS,
    enabled: !isBatchingEnabled && enabled && hasAlignedSeriesStart,
  });
  const {
    data: wholeRangeOutputData,
    isLoading: isLoadingWholeRangeOutput,
    error: wholeRangeOutputError,
  } = useTraceMetricsQuery({
    ...wholeRangeParams,
    metricName: TraceMetricKey.OUTPUT_TOKENS,
    enabled: !isBatchingEnabled && enabled && hasAlignedSeriesStart,
  });
  const { data: wholeRangeCacheReadData } = useTraceMetricsQuery({
    ...wholeRangeParams,
    metricName: TraceMetricKey.CACHE_READ_INPUT_TOKENS,
    enabled: enabled && hasAlignedSeriesStart,
  });
  const { data: wholeRangeCacheCreationData } = useTraceMetricsQuery({
    ...wholeRangeParams,
    metricName: TraceMetricKey.CACHE_CREATION_INPUT_TOKENS,
    enabled: enabled && hasAlignedSeriesStart,
  });

  // Merge all data points (only one path is active) and filter by metric_name
  const allTimeSeriesPoints = useMemo(
    () => [...(batchedData?.data_points ?? []), ...(inputData?.data_points ?? []), ...(outputData?.data_points ?? [])],
    [batchedData?.data_points, inputData?.data_points, outputData?.data_points],
  );

  const cacheReadDataPoints = useMemo(() => cacheReadTokensData?.data_points || [], [cacheReadTokensData?.data_points]);
  const cacheCreationDataPoints = useMemo(
    () => cacheCreationTokensData?.data_points || [],
    [cacheCreationTokensData?.data_points],
  );

  const inputDataPoints = useMemo(
    () => allTimeSeriesPoints.filter((dp) => dp.metric_name === TraceMetricKey.INPUT_TOKENS),
    [allTimeSeriesPoints],
  );
  const outputDataPoints = useMemo(
    () => allTimeSeriesPoints.filter((dp) => dp.metric_name === TraceMetricKey.OUTPUT_TOKENS),
    [allTimeSeriesPoints],
  );

  const isLoading =
    isLoadingTotal ||
    (isBatchingEnabled
      ? isLoadingBatched || isLoadingWholeRangeBatched
      : isLoadingInput || isLoadingOutput || isLoadingWholeRangeInput || isLoadingWholeRangeOutput);
  const error =
    totalError ||
    (isBatchingEnabled
      ? batchedError || wholeRangeBatchedError
      : inputError || outputError || wholeRangeInputError || wholeRangeOutputError);
  const totalTokens = totalData?.data_points?.[0]?.values?.[AggregationType.SUM] || 0;

  const wholeRangeTokenPoints = useMemo(
    () => [
      ...(wholeRangeBatchedData?.data_points ?? []),
      ...(wholeRangeInputData?.data_points ?? []),
      ...(wholeRangeOutputData?.data_points ?? []),
    ],
    [wholeRangeBatchedData?.data_points, wholeRangeInputData?.data_points, wholeRangeOutputData?.data_points],
  );

  const { totalInputTokens, totalOutputTokens, totalCacheReadTokens, totalCacheCreationTokens } = useMemo(() => {
    const sumOf = (points: { values?: Record<string, number> }[]) =>
      points.reduce((sum, dp) => sum + (dp.values?.[AggregationType.SUM] || 0), 0);
    if (!hasAlignedSeriesStart) {
      return {
        totalInputTokens: sumOf(inputDataPoints),
        totalOutputTokens: sumOf(outputDataPoints),
        totalCacheReadTokens: sumOf(cacheReadDataPoints),
        totalCacheCreationTokens: sumOf(cacheCreationDataPoints),
      };
    }
    return {
      totalInputTokens: sumOf(wholeRangeTokenPoints.filter((dp) => dp.metric_name === TraceMetricKey.INPUT_TOKENS)),
      totalOutputTokens: sumOf(wholeRangeTokenPoints.filter((dp) => dp.metric_name === TraceMetricKey.OUTPUT_TOKENS)),
      totalCacheReadTokens: sumOf(wholeRangeCacheReadData?.data_points ?? []),
      totalCacheCreationTokens: sumOf(wholeRangeCacheCreationData?.data_points ?? []),
    };
  }, [
    hasAlignedSeriesStart,
    inputDataPoints,
    outputDataPoints,
    cacheReadDataPoints,
    cacheCreationDataPoints,
    wholeRangeTokenPoints,
    wholeRangeCacheReadData?.data_points,
    wholeRangeCacheCreationData?.data_points,
  ]);

  const sumExtractor = useCallback(
    (dp: { values?: Record<string, number> }) => dp.values?.[AggregationType.SUM] || 0,
    [],
  );
  const inputTokensMap = useTimestampValueMap(inputDataPoints, sumExtractor);
  const outputTokensMap = useTimestampValueMap(outputDataPoints, sumExtractor);
  const cacheReadTokensMap = useTimestampValueMap(cacheReadDataPoints, sumExtractor);
  const cacheCreationTokensMap = useTimestampValueMap(cacheCreationDataPoints, sumExtractor);

  const chartData = useMemo(() => {
    return timeBuckets.map((timestampMs) => ({
      name: formatTimestampForTraceMetrics(timestampMs, timeIntervalSeconds),
      inputTokens: inputTokensMap.get(timestampMs) || 0,
      outputTokens: outputTokensMap.get(timestampMs) || 0,
      cacheReadTokens: cacheReadTokensMap.get(timestampMs) || 0,
      cacheCreationTokens: cacheCreationTokensMap.get(timestampMs) || 0,
      timestampMs,
    }));
  }, [timeBuckets, inputTokensMap, outputTokensMap, cacheReadTokensMap, cacheCreationTokensMap, timeIntervalSeconds]);

  return {
    chartData,
    totalTokens,
    totalInputTokens,
    totalOutputTokens,
    totalCacheReadTokens,
    totalCacheCreationTokens,
    isLoading,
    error,
    hasData: inputDataPoints.length > 0 || outputDataPoints.length > 0,
  };
}
