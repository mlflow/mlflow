import { ArtifactsClient, UploadTraceDataOptions } from './base';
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
 * Return the trace's artifact location when it is an `s3:` URI that the SDK writes directly
 * with the client's AWS credentials (a tracking server started with `--no-serve-artifacts`, such
 * as SageMaker managed MLflow), or `undefined` otherwise.
 *
 * Such servers may also reject OTLP span ingestion, while the client may lack S3 access, so the
 * span data is stored if either the upload or the ingestion succeeds.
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

/**
 * Describe a `traces.json` upload failure for a trace whose spans the tracking server stored.
 * The TypeScript SDK reads spans only from the artifact location, so the WAL daemon records
 * the failure once in its log. The sync exporter stays quiet: a client without S3 access is the
 * normal case on servers that ingest spans.
 */
export function formatTraceDataUploadFailureMessage(
  traceId: string,
  artifactLocation: string,
  uploadError: string,
): string {
  return (
    `Writing trace data for trace ${traceId} to the artifact location "${artifactLocation}" ` +
    `failed (${uploadError}). The tracking server stored the spans, but the TypeScript SDK ` +
    'reads spans from the artifact location, so getTrace and searchTraces cannot return the ' +
    'spans of traces whose upload failed. Further upload failures are not reported.'
  );
}

export { ArtifactsClient, UploadTraceDataOptions };
