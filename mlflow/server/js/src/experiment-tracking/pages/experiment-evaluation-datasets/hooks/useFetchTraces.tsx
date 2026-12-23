import { useQuery } from '@databricks/web-shared/query-client';
import { getTrace } from '../../../utils/TraceUtils';
import { FETCH_TRACES_QUERY_KEY } from '../constants';
import { chunk } from 'lodash';

const MAX_PARALLEL_REQUESTS = 20;

// TODO: migrate this to the batch get traces API in a shared location when it is available
export const fetchDatasetTraces = async (traceIds: string[]) => {
  const results = [];
  for (const ids of chunk(traceIds, MAX_PARALLEL_REQUESTS)) {
    const traces = await Promise.all(ids.map((traceId) => getTrace(traceId)));
    results.push(...traces);
  }
  return results;
};

export const useFetchTraces = ({ traceIds, enabled }: { traceIds: string[]; enabled: boolean }) => {
  return useQuery({
    queryKey: [FETCH_TRACES_QUERY_KEY, traceIds],
    queryFn: () => fetchDatasetTraces(traceIds),
    enabled,
  });
};
