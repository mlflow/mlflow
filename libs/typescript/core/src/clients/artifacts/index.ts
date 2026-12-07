import { ArtifactsClient } from './base';
import { DatabricksArtifactsClient } from './databricks';
import { MlflowArtifactsClient } from './mlflow';
import { AuthProvider } from '../../auth';
import { TraceTagKey } from '../../core/constants';
import { TraceInfo } from '../../core/entities/trace_info';
import { getArtifactUriScheme, isLocalArtifactUri } from '../../core/utils/artifact_uri';

/**
 * Options for creating an ArtifactsClient.
 */
export interface ArtifactsClientOptions {
  /**
   * The tracking URI (e.g., "databricks", "http://localhost:5000")
   */
  trackingUri: string;

  /**
   * The resolved host URL for API requests
   */
  host: string;

  /**
   * Authentication provider
   */
  authProvider: AuthProvider;
}

/**
 * Get the appropriate artifacts client based on the tracking URI.
 *
 * @param trackingUri - The tracking URI (e.g., "databricks", "http://localhost:5000")
 * @param host - The resolved host URL for API requests
 * @param authProvider - The authentication provider to get tokens for authenticated requests
 * @returns The appropriate artifacts client.
 */
export function getArtifactsClient({
  trackingUri,
  host,
  authProvider,
}: {
  trackingUri: string;
  host: string;
  authProvider: AuthProvider;
}): ArtifactsClient {
  if (trackingUri.startsWith('databricks')) {
    return new DatabricksArtifactsClient({ host, authProvider });
  } else {
    return new MlflowArtifactsClient({ host, authProvider });
  }
}

/**
 * Return the trace's artifact location when the SDK cannot write `traces.json` there, or
 * `undefined` when it can.
 *
 * Databricks uploads go through server-issued credentials, so they work for any location.
 * Otherwise the SDK writes only local paths and `mlflow-artifacts:` URIs. A tracking server
 * started with `--no-serve-artifacts` returns its artifact root instead, such as `s3://...`.
 * A trace without an artifact location also returns `undefined`, so the upload still reports
 * the missing tag.
 */
export function getUnwritableTraceArtifactLocation(
  trackingUri: string,
  traceInfo: TraceInfo,
): string | undefined {
  if (trackingUri.startsWith('databricks')) {
    return undefined;
  }
  const artifactUri = traceInfo.tags?.[TraceTagKey.MLFLOW_ARTIFACT_LOCATION];
  if (
    !artifactUri ||
    isLocalArtifactUri(artifactUri) ||
    getArtifactUriScheme(artifactUri) === 'mlflow-artifacts'
  ) {
    return undefined;
  }
  return artifactUri;
}

/**
 * Error message for a trace whose spans could be stored neither in `traces.json` (see
 * {@link getUnwritableTraceArtifactLocation}) nor in the tracking store.
 */
export function formatNoSpanDataMessage(
  traceId: string,
  artifactLocation: string,
  reason: string,
): string {
  return (
    `Trace ${traceId} has no span data: the SDK cannot write trace data to the artifact ` +
    `location "${artifactLocation}" (it supports only local paths and mlflow-artifacts: URIs), ` +
    `and ${reason}.`
  );
}

export { ArtifactsClient };
