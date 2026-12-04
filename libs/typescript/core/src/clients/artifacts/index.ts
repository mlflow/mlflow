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

function getNonDatabricksArtifactLocation(
  trackingUri: string,
  traceInfo: TraceInfo,
): string | undefined {
  if (trackingUri.startsWith('databricks')) {
    return undefined;
  }
  return traceInfo.tags?.[TraceTagKey.MLFLOW_ARTIFACT_LOCATION] || undefined;
}

/**
 * Return the trace's artifact location when the SDK cannot write `traces.json` there, or
 * `undefined` when it can.
 *
 * Databricks uploads go through server-issued credentials, so they work for any location.
 * Otherwise the SDK writes only local paths, `mlflow-artifacts:` URIs, and `s3:` URIs (see
 * {@link getS3TraceArtifactLocation}). A tracking server started with `--no-serve-artifacts`
 * returns its artifact root instead, such as `gs://...`. A trace without an artifact location
 * also returns `undefined`, so the upload still reports the missing tag.
 */
export function getUnwritableTraceArtifactLocation(
  trackingUri: string,
  traceInfo: TraceInfo,
): string | undefined {
  const artifactUri = getNonDatabricksArtifactLocation(trackingUri, traceInfo);
  if (artifactUri === undefined || isLocalArtifactUri(artifactUri)) {
    return undefined;
  }
  const scheme = getArtifactUriScheme(artifactUri);
  return scheme === 'mlflow-artifacts' || scheme === 's3' ? undefined : artifactUri;
}

/**
 * Return the trace's artifact location when it is an `s3:` URI (a tracking server started with
 * `--no-serve-artifacts`, such as SageMaker managed MLflow), or `undefined` otherwise.
 *
 * The synchronous exporter writes such a location directly with the client's AWS credentials.
 * The server may also reject OTLP span ingestion, while the client may lack S3 access, so the
 * span data is stored if either the upload or the ingestion succeeds. The WAL daemon does not
 * write to S3 (see {@link formatNoSpanDataInBackgroundMessage}).
 */
export function getS3TraceArtifactLocation(
  trackingUri: string,
  traceInfo: TraceInfo,
): string | undefined {
  const artifactUri = getNonDatabricksArtifactLocation(trackingUri, traceInfo);
  return artifactUri !== undefined && getArtifactUriScheme(artifactUri) === 's3'
    ? artifactUri
    : undefined;
}

/**
 * Error message for a trace whose spans could be stored neither in `traces.json` nor in the
 * tracking store. `uploadError` is the failure of the `traces.json` upload; without it, the SDK
 * cannot write to the artifact location at all (see {@link getUnwritableTraceArtifactLocation}).
 */
export function formatNoSpanDataMessage(
  traceId: string,
  artifactLocation: string,
  reason: string,
  uploadError?: string,
): string {
  const artifactFailure =
    uploadError === undefined
      ? `the SDK cannot write trace data to the artifact location "${artifactLocation}" ` +
        '(it supports only local paths, mlflow-artifacts: URIs, and s3: URIs)'
      : `writing trace data to the artifact location "${artifactLocation}" failed (${uploadError})`;
  return joinNoSpanDataMessage(traceId, artifactFailure, reason);
}

/**
 * {@link formatNoSpanDataMessage} for a trace that the WAL daemon exports to an `s3:` artifact
 * location.
 *
 * The daemon uploads for every process that shares its WAL directory, with the AWS
 * configuration of whichever process started it. Its upload could reach another store or
 * carry another process's credentials, so only the synchronous exporter, which runs in the
 * process that created the trace, writes to S3.
 */
export function formatNoSpanDataInBackgroundMessage(
  traceId: string,
  artifactLocation: string,
  reason: string,
): string {
  const artifactFailure =
    'background trace logging does not write trace data to the artifact location ' +
    `"${artifactLocation}" (set MLFLOW_ENABLE_ASYNC_TRACE_LOGGING=false to write it with the ` +
    'synchronous export)';
  return joinNoSpanDataMessage(traceId, artifactFailure, reason);
}

function joinNoSpanDataMessage(traceId: string, artifactFailure: string, reason: string): string {
  return `Trace ${traceId} has no span data: ${artifactFailure}, and ${reason}.`;
}

/**
 * The `reason` of {@link formatNoSpanDataMessage}: why the tracking store does not hold a
 * trace's spans. `error` is the failure of the span ingestion request. Without one, the spans
 * were not sent, and `unsupported` says whether the server reported that it does not support
 * span ingestion.
 */
export function describeSpanIngestionFailure(
  failure: { error: string } | { unsupported: boolean },
): string {
  if ('error' in failure) {
    return `the tracking server did not accept the spans: ${failure.error}`;
  }
  return failure.unsupported
    ? 'the tracking server does not support span ingestion'
    : 'the spans were not sent to the tracking server';
}

export { ArtifactsClient };
