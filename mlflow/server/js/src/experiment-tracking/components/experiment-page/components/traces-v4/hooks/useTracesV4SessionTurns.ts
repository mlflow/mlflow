import { useMemo, useState } from 'react';
import { useInfiniteQuery } from '@databricks/web-shared/query-client';
import {
  createTraceLocationForExperiment,
  SEARCH_MLFLOW_TRACES_QUERY_KEY,
} from '@databricks/web-shared/genai-traces-table';
import { SESSION_ID_METADATA_KEY, type ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { fetchTracesPage } from '@databricks/web-shared/traces-table';
import { escapeFilterValue } from '../utils/buildTracesV4SearchParams';

const SESSION_WINDOW_MS = 30 * 24 * 60 * 60 * 1000;
const SESSION_PAGE_SIZE = 100;

interface TurnPageBounds {
  startMs?: number;
  endMs?: number;
  pageToken?: string;
}

interface TurnPage {
  traces: ModelTraceInfoV3[];
  bounds: TurnPageBounds;
  nextPageToken?: string;
}

const useSessionTurnPages = (
  experimentId: string,
  sessionId: string,
  anchorMs: number,
  direction: 'older' | 'newer',
  hasAnchor: boolean,
) => {
  const older = direction === 'older';
  const firstBounds: TurnPageBounds = older
    ? { startMs: anchorMs - SESSION_WINDOW_MS, endMs: hasAnchor ? anchorMs + 1 : undefined }
    : { startMs: anchorMs + 1, endMs: anchorMs + SESSION_WINDOW_MS + 1 };
  return useInfiniteQuery<TurnPage, Error>({
    queryKey: [SEARCH_MLFLOW_TRACES_QUERY_KEY, 'session-turns', experimentId, sessionId, anchorMs, direction],
    enabled: older || hasAnchor,
    refetchOnWindowFocus: false,
    queryFn: async ({ pageParam = firstBounds, signal }) => {
      const bounds = pageParam as TurnPageBounds;
      const clauses = [`request_metadata."${SESSION_ID_METADATA_KEY}" = '${escapeFilterValue(sessionId)}'`];
      if (bounds.startMs !== undefined) {
        clauses.push(`attributes.timestamp_ms >= ${bounds.startMs}`);
      }
      if (bounds.endMs !== undefined) {
        clauses.push(`attributes.timestamp_ms < ${bounds.endMs}`);
      }
      const response = await fetchTracesPage(
        {
          locations: [createTraceLocationForExperiment(experimentId)],
          filter: clauses.join(' AND '),
          orderBy: [`timestamp ${older ? 'DESC' : 'ASC'}`],
          pageSize: SESSION_PAGE_SIZE,
        },
        bounds.pageToken,
        signal,
      );
      return { traces: response.trace_infos ?? [], nextPageToken: response.next_page_token, bounds };
    },
    getNextPageParam: ({ bounds, nextPageToken }) => {
      if (nextPageToken) {
        return { ...bounds, pageToken: nextPageToken };
      }
      return older
        ? bounds.startMs === undefined
          ? undefined
          : { endMs: bounds.startMs }
        : bounds.endMs === undefined
          ? undefined
          : { startMs: bounds.endMs };
    },
  });
};

export const useTracesV4SessionTurns = (experimentId: string, sessionId: string, anchorTime?: string) => {
  const [openedAt] = useState(Date.now);
  const anchorTimestamp = anchorTime ? Date.parse(anchorTime) : NaN;
  const hasAnchor = Number.isFinite(anchorTimestamp);
  const anchorMs = hasAnchor ? anchorTimestamp : openedAt;
  const older = useSessionTurnPages(experimentId, sessionId, anchorMs, 'older', hasAnchor);
  const newer = useSessionTurnPages(experimentId, sessionId, anchorMs, 'newer', hasAnchor);
  const traces = useMemo(() => {
    const byTraceId = new Map<string, ModelTraceInfoV3>();
    for (const page of [...(older.data?.pages ?? []), ...(newer.data?.pages ?? [])]) {
      for (const trace of page.traces) {
        byTraceId.set(trace.trace_id, trace);
      }
    }
    return Array.from(byTraceId.values()).sort(
      (left, right) => Date.parse(left.request_time) - Date.parse(right.request_time),
    );
  }, [newer.data, older.data]);
  return { traces, older, newer, isLoading: older.isLoading || (hasAnchor && newer.isLoading) };
};
