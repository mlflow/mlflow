import {
  useTracesV4Search,
  type UseTracesV4SearchResult,
} from '../../experiment-tracking/components/experiment-page/components/traces-v4/hooks/useTracesV4Search';

interface UseWorkspaceTracesControllerParams {
  /** ANDed in front of the user's filter. Null searches nothing. */
  baseFilter: string | null;
  persistenceId: string;
  /** Usually the active workspace, which the request leaves to a header. */
  cacheScope: string | undefined;
}

export type UseWorkspaceTracesControllerResult = Omit<UseTracesV4SearchResult, 'timeRange' | 'flags'> & {
  flags: Omit<UseTracesV4SearchResult['flags'], 'hasActiveSearch'>;
};

/** Sends no `locations`, so the backend searches every readable experiment of the active workspace. */
export const useWorkspaceTracesController = ({
  baseFilter,
  persistenceId,
  cacheScope,
}: UseWorkspaceTracesControllerParams): UseWorkspaceTracesControllerResult =>
  useTracesV4Search({ persistenceKey: persistenceId, scope: { cacheScope }, baseFilter });
