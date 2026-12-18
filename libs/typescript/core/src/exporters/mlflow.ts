import { Trace } from '../core/entities/trace';
import { ExportResult } from '@opentelemetry/core';
import {
  Span as OTelSpan,
  SpanProcessor,
  ReadableSpan as OTelReadableSpan,
  SpanExporter,
} from '@opentelemetry/sdk-trace-base';
import { Context } from '@opentelemetry/api';
import { createAndRegisterMlflowSpan } from '../core/api';
import { getConfiguredTraceMetadata, getConfiguredTraceTags } from '../core/context';
import { InMemoryTraceManager } from '../core/trace_manager';
import { TraceInfo } from '../core/entities/trace_info';
import { createTraceLocationFromExperimentId } from '../core/entities/trace_location';
import { fromOtelStatus, TraceState } from '../core/entities/trace_state';
import {
  SpanAttributeKey,
  TRACE_ID_PREFIX,
  TRACE_SCHEMA_VERSION,
  TraceMetadataKey,
  TraceTagKey,
} from '../core/constants';
import { convertHrTimeToMs, aggregateUsageFromSpans, isRootSpan } from '../core/utils';
import { getConfig } from '../core/config';
import { MlflowClient } from '../clients';
import {
  areSpansInTrackingStore,
  describeSpanIngestionFailure,
  formatNoSpanDataMessage,
  getS3TraceArtifactLocation,
  getUnwritableTraceArtifactLocation,
} from '../clients/artifacts';
import { executeOnSpanEndHooks, executeOnSpanStartHooks } from './span_processor_hooks';
import { resolveEnvironmentMetadata } from '../core/utils/environment';
import {
  isSpanIngestionUnsupportedError,
  sendOtlpSpansIfSupported,
  serializeSpansToOtlpBytes,
} from './otlp';

/**
 * Generate a MLflow-compatible trace ID for the given span.
 * @param span The span to generate the trace ID for
 */
function generateTraceId(span: OTelSpan): string {
  // NB: trace Id is already hex string in Typescript OpenTelemetry SDK
  return TRACE_ID_PREFIX + span.spanContext().traceId;
}

export class MlflowSpanProcessor implements SpanProcessor {
  private _exporter: SpanExporter;

  constructor(exporter: SpanExporter) {
    this._exporter = exporter;
  }

  /**
   * Called when a {@link Span} is started, if the `span.isRecording()`
   * returns true.
   * @param span the Span that just started.
   */
  onStart(span: OTelSpan, _parentContext: Context): void {
    const otelTraceId = span.spanContext().traceId;

    let traceId: string;
    const experimentId = getConfig().experimentId;

    if (isRootSpan(span)) {
      // This is a root span
      traceId = generateTraceId(span);

      // Build trace metadata, merging context-injected values
      const traceMetadata: Record<string, string> = {
        ...resolveEnvironmentMetadata(),
        [TraceMetadataKey.SCHEMA_VERSION]: TRACE_SCHEMA_VERSION,
      };
      const ctxMetadata = getConfiguredTraceMetadata();
      if (ctxMetadata) {
        Object.assign(traceMetadata, ctxMetadata);
      }

      // Build trace tags, merging context-injected values
      const tags: Record<string, string> = {};
      const ctxTags = getConfiguredTraceTags();
      if (ctxTags) {
        Object.assign(tags, ctxTags);
      }

      const trace_info = new TraceInfo({
        traceId: traceId,
        traceLocation: createTraceLocationFromExperimentId(experimentId),
        requestTime: convertHrTimeToMs(span.startTime),
        executionDuration: 0,
        state: TraceState.IN_PROGRESS,
        traceMetadata,
        tags,
        assessments: [],
      });
      InMemoryTraceManager.getInstance().registerTrace(otelTraceId, trace_info);
    } else {
      traceId = InMemoryTraceManager.getInstance().getMlflowTraceIdFromOtelId(otelTraceId) || '';

      if (!traceId) {
        console.warn(`No trace ID found for span ${span.name}. Skipping.`);
        return;
      }
    }

    // Set trace ID to the span
    span.setAttribute(SpanAttributeKey.TRACE_ID, JSON.stringify(traceId));

    createAndRegisterMlflowSpan(span);
    executeOnSpanStartHooks(span);
  }

  /**
   * Called when a {@link ReadableSpan} is ended, if the `span.isRecording()`
   * returns true.
   * @param span the Span that just ended.
   */
  onEnd(span: OTelReadableSpan): void {
    const traceManager = InMemoryTraceManager.getInstance();

    executeOnSpanEndHooks(span);

    // Only trigger trace export for root span completion
    if (!isRootSpan(span)) {
      return;
    }

    // Update trace info
    const traceId = traceManager.getMlflowTraceIdFromOtelId(span.spanContext().traceId);
    if (!traceId) {
      console.warn(`No trace ID found for span ${span.name}. Skipping.`);
      return;
    }

    const trace = InMemoryTraceManager.getInstance().getTrace(traceId);
    if (!trace) {
      console.warn(`No trace found for span ${span.name}. Skipping.`);
      return;
    }

    // V3 search reads user and session from TraceInfo metadata. Only UC-backed V4 traces need
    // those values promoted to root-span attributes.
    this.updateTraceInfo(trace.info, span);
    // Aggregate token usage from all spans and add to trace metadata
    const allSpans = Array.from(trace.spanDict.values());
    const aggregatedUsage = aggregateUsageFromSpans(allSpans);
    if (aggregatedUsage) {
      trace.info.traceMetadata[TraceMetadataKey.TOKEN_USAGE] = JSON.stringify(aggregatedUsage);
    }

    this._exporter.export([span], (_) => {});
  }

  /**
   * Update the trace info with the span end time and status.
   * @param trace The trace to update
   * @param span The span to update the trace with
   */
  updateTraceInfo(traceInfo: TraceInfo, span: OTelReadableSpan): void {
    traceInfo.executionDuration = convertHrTimeToMs(span.endTime) - traceInfo.requestTime;

    let state = fromOtelStatus(span.status.code);
    // NB: In OpenTelemetry, status code remains UNSET if not explicitly set
    // by the user. However, there is no way to set the status when using
    // `trace` function wrapper. Therefore, we just automatically set the status
    // to OK if it is not ERROR.
    if (state === TraceState.STATE_UNSPECIFIED) {
      state = TraceState.OK;
    }
    traceInfo.state = state;
  }

  /**
   * Shuts down the processor. Called when SDK is shut down. This is an
   * opportunity for processor to do any cleanup required.
   */
  async shutdown() {
    await this._exporter.shutdown();
  }

  /**
   * Forces to export all finished spans
   */
  async forceFlush() {
    // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
    await this._exporter.forceFlush!();
  }
}

export class MlflowSpanExporter implements SpanExporter {
  private _client: MlflowClient;
  private _pendingExports: Record<string, Promise<void>> = {}; // traceId -> export promise
  private _trackingUri: string;
  private _spanIngestionUnsupported = false;

  /**
   * @param trackingUri The tracking URI `client` was built for. Bound here so a
   * later `init()` that changes the global config cannot change how traces sent
   * through this client are exported.
   */
  constructor(client: MlflowClient, trackingUri: string) {
    this._client = client;
    this._trackingUri = trackingUri;
  }

  export(spans: OTelReadableSpan[], _resultCallback: (result: ExportResult) => void): void {
    for (const span of spans) {
      // Only export root spans
      if (!isRootSpan(span)) {
        continue;
      }

      const traceManager = InMemoryTraceManager.getInstance();
      const trace = traceManager.popTrace(span.spanContext().traceId);
      if (!trace) {
        console.warn(`No trace found for span ${span.name}. Skipping.`);
        continue;
      }

      // Set the last active trace ID
      traceManager.lastActiveTraceId = trace.info.traceId;

      // Export trace to backend and track the promise
      const exportPromise = this.exportTraceToBackend(trace).catch((error) => {
        console.error(`Failed to export trace ${trace.info.traceId}:`, error);
      });
      this._pendingExports[trace.info.traceId] = exportPromise;
    }
  }

  /**
   * Export a complete trace to the MLflow backend
   * Step 1: Create trace metadata via StartTraceV3 endpoint
   * Step 2: Upload trace data (spans) via artifact repository pattern
   * Step 3: Send OTLP spans to the span-ingestion endpoint so they land in the
   * spans table that powers DB-backed metrics (best-effort, see
   * {@link exportSpansToTrackingStore})
   *
   * Steps 2 and 3 depend only on step 1, so they run concurrently. Only the
   * artifact upload decides whether the export succeeded, unless the SDK cannot
   * write to the trace's artifact location (see {@link exportSpansWithoutArtifact})
   * or the location is an `s3:` URI (see {@link exportWithS3Artifact}).
   */
  private async exportTraceToBackend(trace: Trace): Promise<void> {
    try {
      // Step 1: Create trace metadata in backend
      const traceInfo = await this._client.createTrace(trace.info);
      // Check for S3 first: getUnwritableTraceArtifactLocation returns `s3:` locations too.
      const s3Location = getS3TraceArtifactLocation(this._trackingUri, traceInfo);
      if (s3Location !== undefined) {
        await this.exportWithS3Artifact(traceInfo, trace, s3Location);
        return;
      }
      const unwritableLocation = getUnwritableTraceArtifactLocation(this._trackingUri, traceInfo);
      if (unwritableLocation !== undefined) {
        await this.exportSpansWithoutArtifact(traceInfo, trace, unwritableLocation);
        return;
      }
      const [upload] = await Promise.allSettled([
        // Step 2: Upload trace data (spans) to artifact storage
        this._client.uploadTraceData(traceInfo, trace.data),
        // Step 3: Persist spans to the tracking-store DB for cost/token metrics
        this.exportSpansToTrackingStore(traceInfo, trace),
      ]);
      if (upload.status === 'rejected') {
        throw upload.reason;
      }
    } finally {
      // Remove the promise from the pending exports
      delete this._pendingExports[trace.info.traceId];
    }
  }

  /**
   * Export spans for a trace whose artifact location the SDK cannot write (e.g.
   * `gs://` on a server started with `--no-serve-artifacts`). The tracking store
   * then holds the only copy of the spans, so the export succeeds only if the
   * server accepts them.
   */
  private async exportSpansWithoutArtifact(
    traceInfo: TraceInfo,
    trace: Trace,
    artifactLocation: string,
  ): Promise<void> {
    let reason: string;
    try {
      // Drop warnings that say the spans remain in the trace artifact; the error below replaces them.
      if (await this.sendSpansToTrackingStore(traceInfo, trace, () => {})) {
        return;
      }
      reason = describeSpanIngestionFailure({ unsupported: this._spanIngestionUnsupported });
    } catch (err) {
      reason = this.spanIngestionFailureReason(err);
    }
    throw new Error(formatNoSpanDataMessage(trace.info.traceId, artifactLocation, reason));
  }

  /**
   * Export a trace whose artifact location is an `s3:` URI (e.g. SageMaker managed
   * MLflow or a server started with `--no-serve-artifacts`). The client may lack S3
   * access and the server may reject span ingestion, so the export succeeds if
   * either the `traces.json` upload or the span ingestion stores the spans.
   *
   * A trace whose spans the server already keeps in the tracking store is exported
   * by {@link exportWithS3Fallback} instead.
   */
  private async exportWithS3Artifact(
    traceInfo: TraceInfo,
    trace: Trace,
    artifactLocation: string,
  ): Promise<void> {
    if (areSpansInTrackingStore(traceInfo)) {
      await this.exportWithS3Fallback(traceInfo, trace, artifactLocation);
      return;
    }
    // Hold back ingestion warnings until the upload result says whether they apply.
    const warnings: string[] = [];
    const [upload, ingestion] = await Promise.allSettled([
      this._client.uploadTraceData(traceInfo, trace.data),
      this.sendSpansToTrackingStore(traceInfo, trace, (message) => warnings.push(message)),
    ]);
    if (upload.status === 'fulfilled') {
      if (ingestion.status === 'rejected') {
        this.warnSpanIngestionFailure(trace.info.traceId, ingestion.reason);
      } else {
        warnings.forEach((message) => console.warn(message));
      }
      return;
    }
    // The tracking server stored the spans, so the trace is complete. Stay quiet: a client
    // without S3 access is the normal case on servers that ingest spans.
    if (ingestion.status === 'fulfilled' && ingestion.value) {
      return;
    }
    const reason =
      ingestion.status === 'rejected'
        ? this.spanIngestionFailureReason(ingestion.reason)
        : describeSpanIngestionFailure({ unsupported: this._spanIngestionUnsupported });
    throw new Error(
      formatNoSpanDataMessage(trace.info.traceId, artifactLocation, reason, String(upload.reason)),
    );
  }

  /**
   * Export a trace to an `s3:` location when the server already keeps the trace's
   * spans in the tracking store (see {@link areSpansInTrackingStore}). Readers look
   * for the spans there, so they are sent first, and a successful ingestion needs
   * no second copy in S3. The tag is about the spans stored earlier, not these: if
   * the server does not store these, they are written to `traces.json` so that they
   * are not lost.
   */
  private async exportWithS3Fallback(
    traceInfo: TraceInfo,
    trace: Trace,
    artifactLocation: string,
  ): Promise<void> {
    const traceId = trace.info.traceId;
    // Hold back ingestion warnings: they apply only if the spans end up in the artifact.
    const warnings: string[] = [];
    let reason: string;
    try {
      if (await this.sendSpansToTrackingStore(traceInfo, trace, (m) => warnings.push(m))) {
        return;
      }
      reason = describeSpanIngestionFailure({ unsupported: this._spanIngestionUnsupported });
    } catch (err) {
      reason = this.spanIngestionFailureReason(err);
    }
    try {
      await this._client.uploadTraceData(traceInfo, trace.data);
    } catch (uploadError) {
      throw new Error(
        `Spans of trace ${traceId} were not stored: ${reason}, and writing them to the ` +
          `artifact location "${artifactLocation}" failed (${String(uploadError)}).`,
      );
    }
    warnings.forEach((message) => console.warn(message));
    console.warn(
      `[mlflow] The tracking server keeps the spans of trace ${traceId} in the tracking ` +
        `store, but ${reason}. The spans of this export were written to the artifact ` +
        `location "${artifactLocation}" instead. MlflowClient of this SDK reads them from ` +
        `there, but other readers that follow the ${TraceTagKey.SPANS_LOCATION} tag do not.`,
    );
  }

  /**
   * Describe a span-ingestion failure for an error message, latching servers that
   * do not support span ingestion.
   */
  private spanIngestionFailureReason(err: unknown): string {
    if (isSpanIngestionUnsupportedError(err)) {
      this._spanIngestionUnsupported = true;
    }
    return describeSpanIngestionFailure({ error: String(err) });
  }

  /**
   * Send the trace's spans to the tracking store's OTLP span-ingestion endpoint
   * (mirrors the WAL daemon's sendOtlpSpans). Best-effort and never rejects: the
   * trace is exported through the artifact, so an ingestion failure must not
   * fail the export.
   */
  private async exportSpansToTrackingStore(traceInfo: TraceInfo, trace: Trace): Promise<void> {
    try {
      await this.sendSpansToTrackingStore(traceInfo, trace);
    } catch (err) {
      this.warnSpanIngestionFailure(trace.info.traceId, err);
    }
  }

  /**
   * Warn about a span-ingestion failure for a trace whose spans are in the trace
   * artifact. Servers that do not support span ingestion are latched and warned
   * about once.
   */
  private warnSpanIngestionFailure(traceId: string, err: unknown): void {
    if (isSpanIngestionUnsupportedError(err)) {
      if (!this._spanIngestionUnsupported) {
        this._spanIngestionUnsupported = true;
        console.warn(
          `[mlflow] Span ingestion is not supported by the tracking server ` +
            `(HTTP ${err.status}); skipping OTLP span export for the rest of this process. ` +
            'Spans remain in the trace artifact only.',
        );
      }
    } else {
      console.warn(
        `Failed to send OTLP spans for trace ${traceId} to the tracking store; ` +
          `spans remain in the trace artifact only: ${String(err)}`,
      );
    }
  }

  /**
   * Send the trace's spans to the tracking store and return whether they were
   * sent. Skipped for Databricks tracking URIs, for traces that are not stored
   * in an MLflow experiment, and after the server reports that span ingestion is
   * unsupported. Rejects when the request fails.
   */
  private async sendSpansToTrackingStore(
    traceInfo: TraceInfo,
    trace: Trace,
    warn?: (message: string) => void,
  ): Promise<boolean> {
    const experimentId = traceInfo.traceLocation.mlflowExperiment?.experimentId;
    if (experimentId === undefined || this._spanIngestionUnsupported) {
      return false;
    }

    const otlpBytes = serializeSpansToOtlpBytes(
      trace.data.spans.map((s) => s._span),
      this._trackingUri,
    );
    return await sendOtlpSpansIfSupported(
      this._trackingUri,
      experimentId,
      otlpBytes,
      (id, bytes) => this._client.exportOtlpSpans(id, bytes),
      `trace ${trace.info.traceId}`,
      warn,
    );
  }

  /**
   * Force flush all pending trace exports.
   * Waits for all async export operations to complete.
   */
  async forceFlush(): Promise<void> {
    await Promise.all(Object.values(this._pendingExports));
    this._pendingExports = {};
  }

  /**
   * Shutdown the exporter.
   * Waits for all pending exports to complete before shutting down.
   */
  async shutdown(): Promise<void> {
    await this.forceFlush();
  }
}
