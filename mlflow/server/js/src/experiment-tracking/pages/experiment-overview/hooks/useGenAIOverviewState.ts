import { useMemo, useState } from 'react';
import {
  AggregationType,
  MetricViewType,
  TIME_BUCKET_DIMENSION_KEY,
  TraceDimensionKey,
  TraceMetricKey,
  type MetricDataPoint,
} from '@databricks/web-shared/model-trace-explorer';
import { ErrorCodes } from '../../../../common/constants';
import { ErrorWrapper } from '../../../../common/utils/ErrorWrapper';
import { useExperimentContainsTraces } from '../../../components/traces/hooks/useExperimentContainsTraces';
import { useMonitoringConfig } from '../../../hooks/useMonitoringConfig';
import { useSqlWarehouseContextSafe } from '../../experiment-page-tabs/SqlWarehouseContext';
import type { GenAIOverviewActivityPoint, GenAIOverviewTraceState } from '../genAIOverview.types';
import { generateTimeBuckets } from '../utils/chartUtils';
import {
  createGenAIOverviewTimeRange,
  createGenAIOverviewTimeRangeForLabel,
  TIME_UNIT_SECONDS,
  TimeUnit,
} from '../utils/timeUtils';
import { useTraceMetricsQuery } from './useTraceMetricsQuery';

export const GENAI_OVERVIEW_TIME_INTERVAL_SECONDS = TIME_UNIT_SECONDS[TimeUnit.Day];
export const GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS = TIME_UNIT_SECONDS[TimeUnit.Month];
const FIRST_TRACE_POLL_INTERVAL_MS = 5000;

const isPermissionDenied = (error: unknown) =>
  error instanceof ErrorWrapper && error.getErrorCode() === ErrorCodes.PERMISSION_DENIED;

interface ResolveGenAIOverviewTraceStateParams {
  dataPoints?: MetricDataPoint[];
  isLoading: boolean;
  error: unknown;
  warehouseRequired: boolean;
  warehousesLoading: boolean;
  startTimeMs: number;
  endTimeMs: number;
  timeIntervalSeconds?: number;
}

export const resolveGenAIOverviewTraceState = ({
  dataPoints,
  isLoading,
  error,
  warehouseRequired,
  warehousesLoading,
  startTimeMs,
  endTimeMs,
  timeIntervalSeconds = GENAI_OVERVIEW_TIME_INTERVAL_SECONDS,
}: ResolveGenAIOverviewTraceStateParams): GenAIOverviewTraceState => {
  if (warehousesLoading || isLoading) return { status: 'loading' };
  if (warehouseRequired) return { status: 'warehouse-required' };
  if (isPermissionDenied(error)) return { status: 'permission-denied' };
  if (error) return { status: 'error' };
  const countByTimestamp = new Map<number, number>();
  for (const dataPoint of dataPoints ?? []) {
    const timestampMs = new Date(dataPoint.dimensions?.[TIME_BUCKET_DIMENSION_KEY]).getTime();
    if (!Number.isNaN(timestampMs)) {
      countByTimestamp.set(
        timestampMs,
        (countByTimestamp.get(timestampMs) ?? 0) + (dataPoint.values?.[AggregationType.COUNT] ?? 0),
      );
    }
  }

  const activity: GenAIOverviewActivityPoint[] = generateTimeBuckets(startTimeMs, endTimeMs, timeIntervalSeconds).map(
    (timestampMs) => ({ timestampMs, count: countByTimestamp.get(timestampMs) ?? 0 }),
  );
  const totalCount = activity.reduce((total, point) => total + point.count, 0);
  return totalCount > 0 ? { status: 'ready', activity, totalCount } : { status: 'empty', activity };
};

export const useGenAIOverviewTraceState = (experimentId: string, useRollingSevenDayRange: boolean = false) => {
  const { dateNow } = useMonitoringConfig();
  const [{ legacyTimeRange, yearRange }] = useState(() => {
    const now = new Date();
    return {
      legacyTimeRange: createGenAIOverviewTimeRange(now, false),
      yearRange: createGenAIOverviewTimeRangeForLabel(now, 'LAST_YEAR'),
    };
  });
  const rollingTimeRange = useMemo(() => createGenAIOverviewTimeRange(dateNow, true), [dateNow]);
  const timeRange = useRollingSevenDayRange ? rollingTimeRange : legacyTimeRange;
  const sqlWarehouseContext = useSqlWarehouseContextSafe();
  const warehouseRequired = Boolean(sqlWarehouseContext?.hasV4Location && !sqlWarehouseContext.warehouseId);

  const traceCountQuery = {
    experimentIds: [experimentId],
    viewType: MetricViewType.TRACES,
    metricName: TraceMetricKey.TRACE_COUNT,
    aggregations: [{ aggregation_type: AggregationType.COUNT }],
    dimensions: [TraceDimensionKey.TRACE_STATUS],
  };
  const warehousesLoading = Boolean(sqlWarehouseContext?.warehousesLoading);
  const recent = useTraceMetricsQuery({
    ...traceCountQuery,
    ...timeRange,
    timeIntervalSeconds: GENAI_OVERVIEW_TIME_INTERVAL_SECONDS,
    enabled: Boolean(experimentId) && !warehouseRequired,
    refetchIntervalWhileEmptyMs: FIRST_TRACE_POLL_INTERVAL_MS,
  });
  const recentState = resolveGenAIOverviewTraceState({
    ...timeRange,
    dataPoints: recent.data?.data_points,
    isLoading: recent.isLoading,
    error: recent.isRefetchError ? null : recent.error,
    warehouseRequired,
    warehousesLoading,
  });

  const checkHistory = recentState.status === 'empty' && Boolean(experimentId);
  const history = useExperimentContainsTraces({ experimentId, enabled: checkHistory });
  const checkYear = checkHistory && history.containsTraces && !history.error;
  const year = useTraceMetricsQuery({
    ...traceCountQuery,
    ...yearRange,
    timeIntervalSeconds: GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS,
    enabled: checkYear,
  });

  let state = recentState;
  let retry = () => {
    void recent.refetch();
  };
  if (checkYear) {
    retry = () => {
      void year.refetch();
    };
    const yearState = resolveGenAIOverviewTraceState({
      ...yearRange,
      dataPoints: year.data?.data_points,
      isLoading: year.isLoading,
      error: year.error,
      warehouseRequired,
      warehousesLoading,
      timeIntervalSeconds: GENAI_OVERVIEW_YEAR_INTERVAL_SECONDS,
    });
    state =
      yearState.status === 'ready'
        ? { ...yearState, yearRange }
        : yearState.status === 'empty'
          ? { ...yearState, hasOlderTraces: true }
          : yearState;
  } else if (checkHistory && history.error) {
    state = { status: isPermissionDenied(history.error) ? 'permission-denied' : 'error' };
    retry = () => {
      void history.refetch();
    };
  } else if (checkHistory && history.isLoading) {
    state = { status: 'loading' };
  }

  return { state, retry };
};
