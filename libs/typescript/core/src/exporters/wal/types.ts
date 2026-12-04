/**
 * Type definitions for the per-user trace upload WAL.
 *
 * The WAL is an append-only JSONL file. Each line is one of the variants of
 * {@link WalLine}: either an append (a complete trace record) or a tombstone
 * (a marker that shadows a previously-appended record by id).
 */

/**
 * One queued trace upload, serialized to a single JSONL line.
 */
export interface WalRecord {
  id: string;
  trackingUri: string;
  experimentId: string;
  traceInfo: Record<string, unknown>;
  traceData: unknown;
  attempts: number;
  nextAttemptAt: number;
  createdAt: number;
  firstAttemptAt?: number;
  otlpSpans?: string; // base64 encoded ExportTraceServiceRequest protobuf
  /**
   * `MLFLOW_S3_ENDPOINT_URL` of the process that queued the trace, or `''` when it is unset.
   * The daemon uploads for every process that shares its WAL directory, so its own
   * environment does not say where the `s3://` artifact location of a trace lives. Records
   * queued by SDK versions without S3 support have neither this field nor the next.
   */
  s3EndpointUrl?: string;
  /**
   * `getAwsConfigFingerprint()` of the process that queued the trace. The daemon writes to
   * S3 only for processes whose AWS configuration matches its own.
   */
  awsConfigFingerprint?: string;
}

export type WalLine = { type: 'append'; record: WalRecord } | { type: 'tombstone'; id: string };
