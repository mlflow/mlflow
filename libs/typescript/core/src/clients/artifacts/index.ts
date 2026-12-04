import { ArtifactsClient } from './base';
import { DatabricksArtifactsClient } from './databricks';
import { MlflowArtifactsClient } from './mlflow';
import { AuthProvider } from '../../auth';
import { SpansLocation, TraceTagKey } from '../../core/constants';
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
 * Return the trace's artifact location when the SDK cannot write `traces.json` there through
 * the local file system or the tracking server, or `undefined` when it can.
 *
 * Databricks uploads go through server-issued credentials, so they work for any location.
 * Otherwise only local paths and `mlflow-artifacts:` URIs are written that way. A tracking
 * server started with `--no-serve-artifacts` returns its artifact root instead, such as
 * `gs://...`. A trace without an artifact location also returns `undefined`, so the upload
 * still reports the missing tag.
 *
 * `s3:` locations are returned too. Only the synchronous exporter writes them, and it checks
 * {@link getS3TraceArtifactLocation} first.
 */
export function getUnwritableTraceArtifactLocation(
  trackingUri: string,
  traceInfo: TraceInfo,
): string | undefined {
  const artifactUri = getNonDatabricksArtifactLocation(trackingUri, traceInfo);
  if (artifactUri === undefined || isLocalArtifactUri(artifactUri)) {
    return undefined;
  }
  return getArtifactUriScheme(artifactUri) === 'mlflow-artifacts' ? undefined : artifactUri;
}

/**
 * Return the trace's artifact location when it is an `s3:` URI (a tracking server started with
 * `--no-serve-artifacts`, such as SageMaker managed MLflow), or `undefined` otherwise.
 *
 * The synchronous exporter writes such a location directly with the client's AWS credentials.
 * The server may also reject OTLP span ingestion, while the client may lack S3 access, so the
 * span data is stored if either the upload or the ingestion succeeds.
 *
 * The WAL daemon does not write to S3. It uploads for every process that shares its WAL
 * directory, with the AWS configuration of whichever process started it, so its upload could
 * reach another store or carry another process's credentials. It handles `s3:` locations as
 * {@link getUnwritableTraceArtifactLocation} says.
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
 * Whether the tracking server keeps the trace's spans in the tracking store. The server sets
 * the `mlflow.trace.spansLocation` tag once it has stored spans of the trace, and readers
 * that follow the tag do not read `traces.json`. The synchronous exporter then does not
 * write it to S3, as `_should_log_spans_to_artifacts` decides in the Python SDK.
 */
export function areSpansInTrackingStore(traceInfo: TraceInfo): boolean {
  return traceInfo.tags?.[TraceTagKey.SPANS_LOCATION] === SpansLocation.TRACKING_STORE;
}

/**
 * Error message for a trace whose spans could be stored neither in `traces.json` nor in the
 * tracking store. `uploadError` is the failure of the `traces.json` upload; without it, the SDK
 * did not attempt one (see {@link getUnwritableTraceArtifactLocation}).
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
        '(it supports only local paths and mlflow-artifacts: URIs, and s3: URIs when ' +
        'background trace logging is off)'
      : `writing trace data to the artifact location "${artifactLocation}" failed (${uploadError})`;
  return `Trace ${traceId} has no span data: ${artifactFailure}, and ${reason}.`;
}

/**
 * Error message for a trace whose spans the server keeps in the tracking store (see
 * {@link areSpansInTrackingStore}) when the server did not store the spans of this export.
 * `reason` is as in {@link formatNoSpanDataMessage}.
 */
export function formatSpansNotStoredMessage(
  traceId: string,
  artifactLocation: string,
  reason: string,
): string {
  return (
    `Spans of trace ${traceId} were not stored: the tracking server keeps this trace's ` +
    `spans in the tracking store (${TraceTagKey.SPANS_LOCATION}=` +
    `${SpansLocation.TRACKING_STORE}), so the SDK did not write trace data to the ` +
    `artifact location "${artifactLocation}", and ${reason}.`
  );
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
