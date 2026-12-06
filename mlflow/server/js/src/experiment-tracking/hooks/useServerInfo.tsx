import type { ReactNode } from 'react';
import { useEffect } from 'react';
import type { QueryClient } from '../../common/utils/reactQueryHooks';
import { useQuery, useQueryClient } from '../../common/utils/reactQueryHooks';
import { fetchAPI, getAjaxUrl } from '../../common/utils/FetchUtils';

const SERVER_INFO_QUERY_KEY = 'serverInfo';
export const SERVER_INFO_PATH = 'ajax-api/3.0/mlflow/server-info';

export const getServerInfoUrl = (): string => getAjaxUrl(SERVER_INFO_PATH);

interface ServerInfoResponse {
  store_type: string | null;
  trace_search_regex_supported?: boolean;
  workspaces_enabled: boolean;
  trace_archival_enabled: boolean;
  multipart_uploads_enabled: boolean;
  multipart_downloads_enabled: boolean;
  /** Absent on servers that predate it. */
  artifact_serving_enabled?: boolean;
  /** Skill upload limits: total file bytes and file count. Absent on servers that predate them. */
  skill_content_max_size?: number;
  skill_content_max_files?: number;
  /** Client auth provider name, when the server advertises one for generated snippets. */
  tracking_auth?: string;
  presigned_upload_run_id_supported?: boolean;
  presigned_upload_model_id_supported?: boolean;
  model_artifact_presigned_downloads_supported?: boolean;
  logged_model_artifact_read_credentials_supported?: boolean;
  artifacts_presigned_only?: boolean;
  /** Whether Image Grid charts show run parameters by default. Absent on servers that predate it. */
  image_chart_show_run_params?: boolean;
  features_enabled?: Record<FeatureKey, boolean>;
}

/**
 * Valid keys for the `features_enabled` map in server-info.
 * Add new entries here when introducing a new runtime feature toggle.
 */
export const SERVER_FEATURE_KEYS = {
  GATEWAY: 'gateway',
  SCHEDULED_ISSUE_DETECTION: 'scheduled_issue_detection',
} as const;

export type FeatureKey = (typeof SERVER_FEATURE_KEYS)[keyof typeof SERVER_FEATURE_KEYS];

// Default response when the API call fails (e.g., older server without this endpoint)
const DEFAULT_RESPONSE: ServerInfoResponse = {
  store_type: '',
  workspaces_enabled: false,
  trace_archival_enabled: false,
  multipart_uploads_enabled: false,
  multipart_downloads_enabled: false,
};

// Module-level reference to the QueryClient for synchronous access
let queryClientRef: QueryClient | null = null;

/**
 * How long to wait for server-info before giving up and using DEFAULT_RESPONSE.
 *
 * This is a backstop for a request that never settles, not a latency budget. MlflowRouter holds
 * the whole UI on a skeleton until this query resolves, and without a bound there is nothing to
 * resolve it.
 *
 * The bound is deliberately generous because the two failure directions are not symmetric. Timing
 * out late costs a few more seconds of skeleton. Timing out early lands the app in its
 * "workspaces disabled" fallback against a server that has them enabled, and that state is cached
 * for the session, so it does not self-correct. This endpoint can also legitimately be slow on a
 * cold server: it initialises the tracking store and, with proxied artifacts, may construct an
 * artifact repository client before it answers.
 */
export const SERVER_INFO_TIMEOUT_MS = 30_000;

/**
 * Fetches server info from the backend.
 * Returns default response if the request fails or does not respond in time.
 * Uses default headers for OAuth/K8s deployments that rely on cookie-derived headers + Authorization.
 */
async function fetchServerInfo(): Promise<ServerInfoResponse> {
  // AbortSignal.timeout would be tidier, but browserslist still includes chrome >= 94 and it
  // requires 103+.
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), SERVER_INFO_TIMEOUT_MS);

  try {
    return await fetchAPI(getServerInfoUrl(), { signal: controller.signal });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      // Without this the timeout is indistinguishable from a server that reports these defaults.
      // eslint-disable-next-line no-console
      console.warn(`MLflow: server-info did not respond within ${SERVER_INFO_TIMEOUT_MS}ms; using defaults.`);
    }
    // Network error, abort, or other failure - return default
    return DEFAULT_RESPONSE;
  } finally {
    clearTimeout(timeoutId);
  }
}

/**
 * Hook to get server info from the backend.
 * This information is fetched once and cached for the session.
 */
export function useServerInfo() {
  return useQuery({
    queryKey: [SERVER_INFO_QUERY_KEY],
    queryFn: fetchServerInfo,
    staleTime: Infinity, // This info doesn't change during the session
    refetchOnWindowFocus: false,
    refetchOnMount: false,
    retry: false,
  });
}

/**
 * Hook to check if the tracking store is using FileStore.
 * Returns true if FileStore is being used, false otherwise.
 * Returns undefined while loading.
 */
export function useIsFileStore(): boolean | undefined {
  const { data } = useServerInfo();
  return data ? data.store_type === 'FileStore' : undefined;
}

export function useTraceArchivalEnabled(): boolean {
  const { data } = useServerInfo();
  return data?.trace_archival_enabled ?? false;
}

export function useMultipartDownloadsEnabled(): boolean {
  const { data } = useServerInfo();
  return data?.multipart_downloads_enabled ?? false;
}

/**
 * Whether the server stores content itself (`mlflow server --serve-artifacts`), as uploaded skills need.
 * Unknown (an older server, or server-info failed) counts as enabled: the server still refuses content
 * it can't store, and an option shouldn't disappear because a capability check didn't answer.
 */
export function useArtifactServingEnabled(): boolean {
  const { data } = useServerInfo();
  return data?.artifact_serving_enabled !== false;
}

/** The limits the server checks a skill upload against, or undefined for a server that does not report them. */
export function useSkillContentLimits(): { maxBytes?: number; maxFiles?: number } {
  const { data } = useServerInfo();
  return { maxBytes: data?.skill_content_max_size, maxFiles: data?.skill_content_max_files };
}

interface ServerInfoProviderProps {
  children: ReactNode;
}

/**
 * Provider component that captures the QueryClient reference for synchronous access.
 * Wrap your app with this inside QueryClientProvider.
 */
export const ServerInfoProvider = ({ children }: ServerInfoProviderProps) => {
  const queryClient = useQueryClient();

  // Store queryClient reference for synchronous access during render
  queryClientRef = queryClient;

  useEffect(() => {
    return () => {
      // Only clear if this is still the active reference
      if (queryClientRef === queryClient) {
        queryClientRef = null;
      }
    };
  }, [queryClient]);

  // Trigger the query so it's cached for synchronous access
  useServerInfo();

  return <>{children}</>;
};

export const useWorkspacesEnabled = (): { workspacesEnabled: boolean; loading: boolean } => {
  const { data, isLoading } = useServerInfo();
  return {
    workspacesEnabled: data?.workspaces_enabled ?? false,
    loading: isLoading,
  };
};

// For synchronous access (e.g., in WorkspaceUtils)
// Returns the cached value from React Query or false if not yet loaded
export const getWorkspacesEnabledSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.workspaces_enabled ?? false;
};

export const getMultipartDownloadsEnabledSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.multipart_downloads_enabled ?? false;
};

export const getMultipartUploadsEnabledSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.multipart_uploads_enabled ?? false;
};

export const getPresignedUploadRunIdSupportedSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.presigned_upload_run_id_supported ?? false;
};

export const getArtifactsPresignedOnlySync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.artifacts_presigned_only ?? false;
};

export const getModelArtifactPresignedDownloadsSupportedSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.model_artifact_presigned_downloads_supported ?? false;
};

export const getLoggedModelArtifactReadCredentialsSupportedSync = (): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.logged_model_artifact_read_credentials_supported ?? false;
};

/**
 * Subscribes React components to a server feature value and re-renders when server-info loads.
 * Prefer this hook in React render paths.
 */
export const useFeatureEnabled = (key: FeatureKey, defaultValue = true): boolean => {
  const { data } = useServerInfo();
  return data?.features_enabled?.[key] ?? defaultValue;
};

/**
 * Reads a server feature from the current cache without subscribing to updates.
 * Use this accessor only where React hooks are unavailable.
 */
export const getFeatureEnabledSync = (key: FeatureKey, defaultValue = true): boolean => {
  const cachedData = queryClientRef?.getQueryData<ServerInfoResponse>([SERVER_INFO_QUERY_KEY]);
  return cachedData?.features_enabled?.[key] ?? defaultValue;
};

// For testing purposes - allows resetting the cached state
export const resetServerInfoCache = (): void => {
  queryClientRef?.removeQueries({ queryKey: [SERVER_INFO_QUERY_KEY] });
};
