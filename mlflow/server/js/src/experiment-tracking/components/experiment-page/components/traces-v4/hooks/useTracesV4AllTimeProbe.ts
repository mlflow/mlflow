import { useTracesPageQuery, useTraceTokenCache, type TracesQueryIdentity } from '@databricks/web-shared/traces-table';

export type TracesV4EmptyStateKind = 'checking' | 'time-filtered' | 'no-traces' | 'probe-error';

/**
 * A one-row query with no time bound distinguishes a truly empty search from traces hidden by the range.
 * Enable it only once the first page in the range has come back empty.
 */
export const useTracesV4AllTimeProbe = ({
  identity,
  enabled,
}: {
  identity: TracesQueryIdentity;
  enabled: boolean;
}): TracesV4EmptyStateKind => {
  const allTimeTokenCache = useTraceTokenCache();
  const allTimeProbe = useTracesPageQuery({
    identity,
    pageIndex: 1,
    tokenCache: allTimeTokenCache,
    enabled,
    onPageIndexChange: () => undefined,
  });

  if (!enabled) {
    return 'no-traces';
  }
  if (allTimeProbe.isLoading || allTimeProbe.isFetching || allTimeProbe.isPreviousData) {
    return 'checking';
  }
  if (allTimeProbe.error) {
    return 'probe-error';
  }
  if (allTimeProbe.dataUpdatedAt === 0) {
    return 'checking';
  }
  return allTimeProbe.traces.length > 0 ? 'time-filtered' : 'no-traces';
};
