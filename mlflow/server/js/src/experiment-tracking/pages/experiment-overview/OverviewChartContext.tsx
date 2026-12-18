import React, { createContext, useContext, useMemo } from 'react';

/**
 * Context value for overview chart props shared across all chart components.
 * This eliminates prop drilling through intermediate components.
 */
export interface OverviewChartContextValue {
  /** Array of experiment IDs to query metrics for */
  experimentIds: string[];
  /** Start of the selected range, used by whole-range queries such as totals and averages */
  startTimeMs?: number;
  /**
   * Start used by queries grouped by `timeIntervalSeconds`, typically aligned to the oldest bucket so
   * that bucket isn't partially counted. Defaults to `startTimeMs`.
   */
  timeSeriesStartTimeMs?: number;
  endTimeMs?: number;
  /** Time interval in seconds for grouping metrics by time bucket */
  timeIntervalSeconds: number;
  /** Pre-computed array of timestamp (ms) for all time buckets in the range */
  timeBuckets: number[];
  /** When true, hides "View traces for this period" links in chart tooltips */
  hideTooltipLinks?: boolean;
  /** Custom URL builder for tooltip links. Overrides default traces page navigation. */
  tooltipLinkUrlBuilder?: (experimentId: string, timestampMs: number, timeIntervalSeconds: number) => string;
  /** Custom link text for tooltip links. Overrides default "View traces for this period" text. */
  tooltipLinkText?: React.ReactNode;
  /** Optional filter expressions applied to all chart queries */
  filters?: string[];
  /**
   * Optional filter strings (in Traces page URL format `column::operator::value[::key]`,
   * where the trailing `::key` segment is optional and only used for filters that
   * disambiguate within a column group like assessment filters) to apply when navigating
   * from chart tooltip "View traces" links to the Traces tab. Distinct from `filters`,
   * which uses the metrics-API DSL.
   */
  tracesNavigationFilters?: string[];
}

export const OverviewChartContext = createContext<OverviewChartContextValue | null>(null);

interface OverviewChartProviderProps extends OverviewChartContextValue {
  children: React.ReactNode;
}

/**
 * Provider component that supplies chart props to all descendant components.
 * Wrap chart sections with this provider to enable context-based prop access.
 */
export const OverviewChartProvider: React.FC<OverviewChartProviderProps> = ({
  children,
  experimentIds,
  startTimeMs,
  timeSeriesStartTimeMs = startTimeMs,
  endTimeMs,
  timeIntervalSeconds,
  timeBuckets,
  hideTooltipLinks,
  tooltipLinkUrlBuilder,
  tooltipLinkText,
  filters,
  tracesNavigationFilters,
}) => {
  const value = useMemo(
    () => ({
      experimentIds,
      startTimeMs,
      timeSeriesStartTimeMs,
      endTimeMs,
      timeIntervalSeconds,
      timeBuckets,
      hideTooltipLinks,
      tooltipLinkUrlBuilder,
      tooltipLinkText,
      filters,
      tracesNavigationFilters,
    }),
    [
      experimentIds,
      startTimeMs,
      timeSeriesStartTimeMs,
      endTimeMs,
      timeIntervalSeconds,
      timeBuckets,
      hideTooltipLinks,
      tooltipLinkUrlBuilder,
      tooltipLinkText,
      filters,
      tracesNavigationFilters,
    ],
  );

  return <OverviewChartContext.Provider value={value}>{children}</OverviewChartContext.Provider>;
};

/**
 * Hook to access overview chart props from context.
 * Must be used within an OverviewChartProvider.
 */
export function useOverviewChartContext(): OverviewChartContextValue {
  const context = useContext(OverviewChartContext);
  if (!context) {
    throw new Error('useOverviewChartContext must be used within an OverviewChartProvider');
  }
  return context;
}
