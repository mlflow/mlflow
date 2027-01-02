import { useLayoutEffect, useMemo, useRef, useState } from 'react';
import { BadRequestError } from '@databricks/web-shared/errors';
import { useInfiniteQuery, useQueryClient } from '@databricks/web-shared/query-client';
import {
  createTraceLocationForExperiment,
  SEARCH_MLFLOW_TRACES_QUERY_KEY,
} from '@databricks/web-shared/genai-traces-table';
import { SESSION_ID_METADATA_KEY, type ModelTraceInfoV3 } from '@databricks/web-shared/model-trace-explorer';
import { fetchTracesPage } from '@databricks/web-shared/traces-table';
import { useServerInfo } from '@mlflow/mlflow/src/experiment-tracking/hooks/useServerInfo';
import { escapeFilterValue } from '../utils/buildTracesV4SearchParams';
import { parseSessionPath, sessionHierarchyPattern, type SessionHierarchyGroup } from '../utils/sessionHierarchy';

const SESSION_WINDOW_MS = 30 * 24 * 60 * 60 * 1000;
const SESSION_PAGE_SIZE = 100;
const MAX_SESSION_SEARCH_PAGES = 4;

interface TurnPageBounds {
  startMs?: number;
  endMs?: number;
  pageToken?: string;
}

interface TurnPage {
  traces: ModelTraceInfoV3[];
  nextBounds?: TurnPageBounds;
}

const useSessionTurnPages = (
  experimentId: string,
  sessionId: string | undefined,
  anchorMs: number,
  direction: 'older' | 'newer',
  hasAnchor: boolean,
  hierarchyGroup?: SessionHierarchyGroup,
) => {
  const queryClient = useQueryClient();
  const { data: serverInfo } = useServerInfo();
  const regexDisabled = Boolean(hierarchyGroup && serverInfo?.trace_search_regex_supported === false);
  const likeOnlyKey = ['session-group-like-only', experimentId];
  const older = direction === 'older';
  const firstBounds: TurnPageBounds = older
    ? { startMs: anchorMs - SESSION_WINDOW_MS, endMs: hasAnchor ? anchorMs + 1 : undefined }
    : { startMs: anchorMs + 1, endMs: anchorMs + SESSION_WINDOW_MS + 1 };
  const activeSearch = useRef<symbol>();
  useLayoutEffect(
    () => () => {
      activeSearch.current = undefined;
    },
    [experimentId, sessionId, anchorMs, direction, hasAnchor, hierarchyGroup],
  );
  const query = useInfiniteQuery<TurnPage, Error>({
    queryKey: [
      SEARCH_MLFLOW_TRACES_QUERY_KEY,
      'session-turns',
      experimentId,
      hierarchyGroup ?? sessionId,
      regexDisabled,
      anchorMs,
      direction,
      hasAnchor,
    ],
    enabled: sessionId !== undefined && (older || hasAnchor),
    refetchOnWindowFocus: false,
    queryFn: async ({ pageParam = firstBounds, signal }) => {
      const sessionKey = `request_metadata."${SESSION_ID_METADATA_KEY}"`;
      const sessionClause = hierarchyGroup
        ? `${sessionKey} RLIKE '${sessionHierarchyPattern(hierarchyGroup)}'`
        : `${sessionKey} = '${escapeFilterValue(sessionId ?? '')}'`;
      const search = async (bounds: TurnPageBounds, pageSize: number, maxPages: number) => {
        const timeClauses: string[] = [];
        if (bounds.startMs !== undefined) {
          timeClauses.push(`attributes.timestamp_ms >= ${bounds.startMs}`);
        }
        if (bounds.endMs !== undefined) {
          timeClauses.push(`attributes.timestamp_ms < ${bounds.endMs}`);
        }
        const fetchPage = (useLike: boolean, pageToken?: string) =>
          fetchTracesPage(
            {
              locations: [createTraceLocationForExperiment(experimentId)],
              filter: [useLike ? `${sessionKey} LIKE '%"%'` : sessionClause, ...timeClauses].join(' AND '),
              orderBy: [`timestamp ${older ? 'DESC' : 'ASC'}`],
              pageSize: useLike ? SESSION_PAGE_SIZE : pageSize,
            },
            pageToken,
            signal,
          );
        let nextPageToken = bounds.pageToken;
        let traces: ModelTraceInfoV3[];
        let pageCount = 0;
        do {
          const useLike = regexDisabled || Boolean(hierarchyGroup && queryClient.getQueryData<boolean>(likeOnlyKey));
          let response;
          try {
            response = await fetchPage(useLike, nextPageToken);
          } catch (error) {
            if (
              !hierarchyGroup ||
              useLike ||
              !(error instanceof BadRequestError) ||
              !error.message.includes('RLIKE operator is not supported')
            ) {
              throw error;
            }
            queryClient.setQueryData(likeOnlyKey, true);
            response = await fetchPage(true, nextPageToken);
          }
          const candidates = response.trace_infos ?? [];
          traces = hierarchyGroup
            ? candidates.filter((trace) => {
                const path = parseSessionPath(
                  trace.trace_metadata?.[SESSION_ID_METADATA_KEY] ?? '',
                  hierarchyGroup.path.length,
                );
                return path && hierarchyGroup.path.every((value, index) => value === path[index]);
              })
            : candidates;
          nextPageToken = response.next_page_token;
          pageCount++;
          // LIKE can return pages of unrelated groups. Leave the cursor for the next action.
        } while (!traces.length && nextPageToken && pageCount < maxPages);
        return { traces, nextPageToken };
      };
      const bounds = pageParam as TurnPageBounds;
      const { traces, nextPageToken } = await search(bounds, SESSION_PAGE_SIZE, MAX_SESSION_SEARCH_PAGES);
      if (nextPageToken) {
        return { traces, nextBounds: { ...bounds, pageToken: nextPageToken } };
      }
      const boundary = older ? bounds.startMs : bounds.endMs;
      if (boundary === undefined) {
        return { traces };
      }
      const remaining = older ? { endMs: boundary } : { startMs: boundary };
      try {
        const probe = await search(remaining, 1, 1);
        if (probe.traces.length) {
          return { traces, nextBounds: remaining };
        }
        if (probe.nextPageToken) {
          return { traces, nextBounds: { ...remaining, pageToken: probe.nextPageToken } };
        }
        return { traces };
      } catch (error) {
        if (signal?.aborted) {
          throw error;
        }
        // If the probe failed, keep the loaded page and let the user try the remaining range.
        return { traces, nextBounds: remaining };
      }
    },
    getNextPageParam: ({ nextBounds }) => nextBounds,
  });
  const fetchNextTurnPage = async (isCurrent = () => true) => {
    const request = Symbol();
    activeSearch.current = request;
    let result = await query.fetchNextPage({ cancelRefetch: false });
    // Only an explicit paging action follows additional batches of unrelated candidates.
    while (
      activeSearch.current === request &&
      isCurrent() &&
      result.hasNextPage &&
      !result.isError &&
      !result.data?.pages.at(-1)?.traces.length
    ) {
      result = await query.fetchNextPage({ cancelRefetch: false });
    }
    return result;
  };
  return { ...query, fetchNextTurnPage };
};

export const useTracesV4SessionTurns = (
  experimentId: string,
  sessionId: string | undefined,
  anchorTime?: string,
  hierarchyGroup?: SessionHierarchyGroup,
) => {
  const [openedAt] = useState(Date.now);
  const anchorTimestamp = anchorTime ? Date.parse(anchorTime) : NaN;
  const hasAnchor = Number.isFinite(anchorTimestamp);
  const anchorMs = hasAnchor ? anchorTimestamp : openedAt;
  const older = useSessionTurnPages(experimentId, sessionId, anchorMs, 'older', hasAnchor, hierarchyGroup);
  const newer = useSessionTurnPages(experimentId, sessionId, anchorMs, 'newer', hasAnchor, hierarchyGroup);
  const traces = useMemo(() => {
    const byTraceId = new Map<string, ModelTraceInfoV3>();
    const earlier = (older.data?.pages ?? []).flatMap((page) => page.traces).reverse();
    const later = (newer.data?.pages ?? []).flatMap((page) => page.traces);
    for (const trace of [...earlier, ...later]) {
      byTraceId.set(trace.trace_id, trace);
    }
    return Array.from(byTraceId.values()).sort(
      (left, right) => Date.parse(left.request_time) - Date.parse(right.request_time),
    );
  }, [newer.data, older.data]);
  return { traces, older, newer, isLoading: older.isLoading || (hasAnchor && newer.isLoading) };
};
