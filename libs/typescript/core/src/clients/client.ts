import { TraceInfo } from '../core/entities/trace_info';
import { Trace } from '../core/entities/trace';
import {
  BatchGetTracesV3,
  CreateAssessment,
  CreateExperiment,
  CreateTraceInfoV4,
  DeleteExperiment,
  ExportOtlpTraces,
  ExportOtlpTracesOss,
  GetExperiment,
  GetExperimentByName,
  GetTraceInfoV3,
  GetTraceV3,
  SearchTracesV3,
  StartTraceV3,
  type TraceProtoJson,
} from './spec';
import {
  AssessmentSourceType,
  assertFeedbackPayload,
  assertMetadataStringMap,
  Feedback,
  standardizeSourceType,
  type AssessmentError,
  type AssessmentSource,
  type FeedbackValueType,
} from '../core/entities/assessment';
import { makeRawRequest, makeRequest, MlflowHttpError } from './utils';
import { TraceData } from '../core/entities/trace_data';
import { ArtifactsClient, getArtifactsClient } from './artifacts';
import { AuthProvider, HeadersProvider } from '../auth';
import {
  DATABRICKS_UC_TABLE_HEADER,
  MLFLOW_EXPERIMENT_ID_HEADER,
  SpansLocation,
  TraceTagKey,
} from '../core/constants';
import type { ISpan } from '../core/entities/span';
import { convertHrTimeToNanoSeconds } from '../core/utils';
import { otelProtoJsonToSerializedSpan } from '../core/utils/otel_proto_json';
import { serializeTraceLocation, type TraceLocation } from '../core/entities/trace_location';
import { OTLPTraceExporter } from '@opentelemetry/exporter-trace-otlp-proto';
import type { ReadableSpan as OTelReadableSpan } from '@opentelemetry/sdk-trace-base';
import { ExportResultCode, type ExportResult } from '@opentelemetry/core';

export interface SearchTracesOptions {
  /** Trace locations (e.g. MLflow experiments) to search over. */
  locations: TraceLocation[];
  /** Search filter string, e.g. `"tags.env = 'prod'"`. */
  filter?: string;
  /** Maximum number of traces to return in a single page. */
  maxResults?: number;
  /** List of order-by clauses, e.g. `['timestamp_ms DESC']`. */
  orderBy?: string[];
  /** Pagination token obtained from a previous searchTraces call. */
  pageToken?: string;
  /**
   * Whether to fetch span data for each matching trace. Defaults to `true`.
   * When `false`, only trace metadata is returned and the traces have empty
   * span data.
   */
  includeSpans?: boolean;
}

export interface SearchTracesResult {
  traces: Trace[];
  nextPageToken?: string;
}

/** Maximum number of traces to request in a single BatchGetTraces call, as in the Python SDK. */
const BATCH_GET_TRACES_MAX_BATCH_SIZE = 10;

/**
 * Client for MLflow tracing operations.
 *
 * Supports multiple authentication methods:
 * - Databricks: PAT tokens, OAuth M2M, Azure CLI/MSI, Google Cloud
 * - OSS MLflow: Basic auth, Bearer tokens, or no auth
 */
export class MlflowClient {
  /** Client implementation to upload/download trace data artifacts */
  private artifactsClient: ArtifactsClient;

  /** Headers provider for authenticated requests */
  private headersProvider: HeadersProvider;

  /** Host URL for API requests */
  private hostUrl: string;

  /** Whether the tracking URI points to Databricks rather than an OSS tracking server */
  private isDatabricks: boolean;

  /**
   * Creates a new MlflowClient.
   *
   * @param trackingUri - The tracking URI (e.g., "databricks", "http://localhost:5000")
   * @param authProvider - The authentication provider to get tokens for authenticated requests
   */
  constructor(options: { trackingUri: string; authProvider: AuthProvider }) {
    this.headersProvider = options.authProvider.getHeadersProvider();
    this.hostUrl = options.authProvider.getHost();
    this.isDatabricks = options.trackingUri.startsWith('databricks');

    this.artifactsClient = getArtifactsClient({
      trackingUri: options.trackingUri,
      host: this.hostUrl,
      authProvider: options.authProvider,
    });
  }

  /**
   * Get the host URL for this client.
   */
  getHost(): string {
    return this.hostUrl;
  }

  // === TRACE LOGGING METHODS ===
  /**
   * Create a new TraceInfo record in the backend store.
   * Corresponding to the Python SDK's start_trace_v3() method.
   *
   * Note: the backend API is named as "Start" due to unfortunate miscommunication.
   * The API is indeed called at the "end" of a trace, not the "start".
   */
  async createTrace(traceInfo: TraceInfo): Promise<TraceInfo> {
    const url = StartTraceV3.getEndpoint(this.hostUrl);
    const payload: StartTraceV3.Request = { trace: { trace_info: traceInfo.toJson() } };
    const response = await makeRequest<StartTraceV3.Response>(
      'POST',
      url,
      this.headersProvider,
      payload,
    );
    return TraceInfo.fromJson(response.trace.trace_info);
  }

  /**
   * Create a new TraceInfo record in the Databricks V4 (Unity Catalog)
   * trace-info endpoint. Used for UC-backed traces so that trace-level
   * tags and metadata persist alongside spans uploaded via OTLP.
   *
   * Corresponds to Python's `DatabricksRestStore._start_trace_v4`.
   *
   * @param location - The UC location string ("catalog.schema" or
   *                   "catalog.schema.table_prefix") that comes from
   *                   the trace ID `trace:/<location>/<hex>`.
   * @param otelTraceId - The hex OTel trace ID portion.
   * @param traceInfo - The full TraceInfo to persist; the backend reads
   *                    `tags`, `trace_metadata`, `state`, durations, etc.
   */
  async createTraceInfoV4(
    location: string,
    otelTraceId: string,
    traceInfo: TraceInfo,
  ): Promise<TraceInfo> {
    const url = CreateTraceInfoV4.getEndpoint(this.hostUrl, location, otelTraceId);
    const payload: CreateTraceInfoV4.Request = traceInfo.toJson();
    const response = await makeRequest<CreateTraceInfoV4.Response>(
      'POST',
      url,
      this.headersProvider,
      payload,
    );
    return TraceInfo.fromJson(response);
  }

  /**
   * Upload OTel spans to a Databricks Unity Catalog location via the OTLP
   * HTTP+protobuf endpoint. The `spansTableName` is the fully qualified
   * spans table (catalog.schema.table) and is forwarded as the
   * `X-Databricks-UC-Table-Name` header used by Databricks to route the
   * payload to the correct UC location.
   *
   * Uses `@opentelemetry/exporter-trace-otlp-proto` which serializes the
   * spans to the OTLP `ExportTraceServiceRequest` protobuf wire format —
   * the Databricks endpoint only accepts `application/x-protobuf`, not
   * the OTLP/HTTP+JSON form.
   */
  async exportOtlpSpansToUc(spans: OTelReadableSpan[], spansTableName: string): Promise<void> {
    if (spans.length === 0) {
      return;
    }
    // Fetch fresh auth headers for every export so OAuth-rotated tokens are
    // honored. The exporter takes a static headers map at construction time,
    // so we rebuild it per call rather than caching an instance.
    const authHeaders = await this.headersProvider();
    const exporter = new OTLPTraceExporter({
      url: ExportOtlpTraces.getEndpoint(this.hostUrl),
      headers: {
        ...authHeaders,
        [DATABRICKS_UC_TABLE_HEADER]: spansTableName,
      },
    });
    try {
      await new Promise<void>((resolve, reject) => {
        exporter.export(spans, (result: ExportResult) => {
          if (result.code === ExportResultCode.SUCCESS) {
            resolve();
          } else {
            reject(result.error ?? new Error(`OTLP span export failed with code ${result.code}`));
          }
        });
      });
    } finally {
      // Drain any pending state so the exporter doesn't keep handles open.
      await exporter.shutdown().catch(() => undefined);
    }
  }

  /**
   * Export OTLP spans to an OSS (non-Databricks) tracking server.
   *
   * `otlpProtoBytes` is an already-serialized OTLP `ExportTraceServiceRequest`
   * protobuf (captured at WAL-write time), POSTed as `application/x-protobuf`
   * with the experiment id forwarded via the `x-mlflow-experiment-id` header.
   */
  async exportOtlpSpans(experimentId: string, otlpProtoBytes: Uint8Array): Promise<void> {
    if (otlpProtoBytes.length === 0) {
      return;
    }
    await makeRawRequest(
      'POST',
      ExportOtlpTracesOss.getEndpoint(this.hostUrl),
      this.headersProvider,
      otlpProtoBytes,
      {
        'Content-Type': 'application/x-protobuf',
        [MLFLOW_EXPERIMENT_ID_HEADER]: experimentId,
      },
    );
  }

  // === TRACE RETRIEVAL METHODS ===
  /**
   * Get a single trace by ID
   * Fetches both trace info and trace data from backend
   * Corresponds to Python: client.get_trace()
   *
   * The spans are read from the tracking server when it stores them (see
   * {@link TraceTagKey.SPANS_LOCATION}), and from the `traces.json` artifact otherwise.
   * A trace that the tracking server stores can also have spans in `traces.json`, because
   * the exporter writes spans there when the server does not accept them. Those spans are
   * added to the ones the server returns. When the server reports that the spans it stores
   * are not fully logged yet, or the request for them fails temporarily, the trace is read
   * from `traces.json` alone, and the error of the request is thrown only if no spans can
   * be read from there.
   */
  async getTrace(traceId: string): Promise<Trace> {
    const traceInfo = await this.getTraceInfo(traceId);
    if (!this.isServedByTrackingServer(traceInfo)) {
      const traceData = await this.artifactsClient.downloadTraceData(traceInfo);
      return new Trace(traceInfo, traceData);
    }
    const [serverTrace, artifactSpans] = await Promise.all([
      this.getTraceFromTrackingServer(traceId),
      this.downloadArtifactSpans(traceInfo),
    ]);
    if (serverTrace instanceof Trace) {
      return withArtifactSpans(serverTrace, artifactSpans);
    }
    if (artifactSpans.length === 0) {
      throw serverTrace.error;
    }
    if (serverTrace.temporaryFailure) {
      console.warn(
        `Failed to get the spans of trace ${traceId} from the tracking server, so they were read from the trace artifact:`,
        serverTrace.error,
      );
    }
    return new Trace(traceInfo, new TraceData(artifactSpans));
  }

  /**
   * Read the spans in the `traces.json` artifact of a trace that the tracking server serves.
   *
   * The spans location tag says where the server has stored spans so far, not where all
   * spans are: the exporter writes the spans of an export to `traces.json` when the server
   * does not accept them, so the artifact can hold spans that the server does not return.
   *
   * Most traces have no such spans, and a client often cannot read the artifact location
   * (such as an `s3:` location without AWS credentials), so a `traces.json` that is missing
   * or cannot be read counts as no spans.
   */
  private async downloadArtifactSpans(traceInfo: TraceInfo): Promise<ISpan[]> {
    try {
      return (await this.artifactsClient.downloadTraceData(traceInfo)).spans;
    } catch {
      return [];
    }
  }

  /**
   * Whether the trace's spans must be fetched from the tracking server because it keeps them
   * in its tracking store or archive. Databricks does not serve the endpoints used for that,
   * so its traces are always read from the `traces.json` artifact.
   */
  private isServedByTrackingServer(traceInfo: TraceInfo): boolean {
    const spansLocation = traceInfo.tags[TraceTagKey.SPANS_LOCATION];
    return (
      !this.isDatabricks &&
      (spansLocation === SpansLocation.TRACKING_STORE ||
        spansLocation === SpansLocation.ARCHIVE_REPO)
    );
  }

  /**
   * Get a trace and its spans from the tracking server.
   * Endpoint: GET /api/3.0/mlflow/traces/get
   *
   * When the server has the trace but reports that its spans are not fully logged yet, or
   * the request fails temporarily, the error for that is returned and not thrown, so that
   * the caller can read the trace from `traces.json`. Every other failure is thrown, such
   * as a request that the server does not authorize or a trace that it does not have.
   */
  private async getTraceFromTrackingServer(traceId: string): Promise<Trace | UnreturnedTrace> {
    let response: GetTraceV3.Response;
    try {
      const url = GetTraceV3.getEndpoint(this.hostUrl, traceId);
      response = await makeRequest<GetTraceV3.Response>('GET', url, this.headersProvider);
    } catch (error) {
      if (isGetTraceUnsupportedError(error)) {
        return this.getTraceFromBatch(traceId);
      }
      if (isTraceIncompleteError(error)) {
        return { error, temporaryFailure: false };
      }
      if (isTemporaryFailure(error)) {
        return { error, temporaryFailure: true };
      }
      throw error;
    }
    if (!response.trace?.trace_info) {
      throw new Error('Invalid response format: missing trace_info');
    }
    return traceFromProtoJson(response.trace);
  }

  /**
   * Get a trace and its spans from a tracking server that predates the get endpoint.
   * Endpoint: GET /api/3.0/mlflow/traces/batchGet
   */
  private async getTraceFromBatch(traceId: string): Promise<Trace | UnreturnedTrace> {
    const { traces, failures } = await this.batchGetTraces([traceId]);
    if (traces.length > 0) {
      return traces[0];
    }
    if (failures.length > 0) {
      return { error: failures[0].error, temporaryFailure: true };
    }
    // The caller has just read the trace info, so a trace that is missing from the answer is
    // one whose spans are not fully logged yet.
    return { error: new Error(`Trace with ID ${traceId} is not found.`), temporaryFailure: false };
  }

  /**
   * Get complete traces with their spans from the tracking server. Traces that do not exist
   * or whose spans are not fully logged yet are missing from the result.
   * Endpoint: GET /api/3.0/mlflow/traces/batchGet
   *
   * The traces are requested in batches. A batch whose request fails temporarily does not
   * fail the other batches: its error is returned in `failures`, and its traces are missing
   * from the result. Every other failure is thrown, such as a request that the server does
   * not authorize.
   */
  private async batchGetTraces(
    traceIds: string[],
  ): Promise<{ traces: Trace[]; failures: BatchFailure[] }> {
    const batches: string[][] = [];
    for (let i = 0; i < traceIds.length; i += BATCH_GET_TRACES_MAX_BATCH_SIZE) {
      batches.push(traceIds.slice(i, i + BATCH_GET_TRACES_MAX_BATCH_SIZE));
    }
    const failures: BatchFailure[] = [];
    const responses = await Promise.all(
      batches.map(async (batch): Promise<BatchGetTracesV3.Response> => {
        try {
          return await makeRequest<BatchGetTracesV3.Response>(
            'GET',
            BatchGetTracesV3.getEndpoint(this.hostUrl, batch),
            this.headersProvider,
          );
        } catch (error) {
          if (!isTemporaryFailure(error)) {
            throw error;
          }
          failures.push({ traceIds: batch, error });
          return {};
        }
      }),
    );
    const traces = responses.flatMap((response) => (response.traces ?? []).map(traceFromProtoJson));
    return { traces, failures };
  }

  /**
   * Get trace info using V3 API
   * Endpoint: GET /api/3.0/mlflow/traces/{trace_id}
   */
  async getTraceInfo(traceId: string): Promise<TraceInfo> {
    const url = GetTraceInfoV3.getEndpoint(this.hostUrl, traceId);
    const response = await makeRequest<GetTraceInfoV3.Response>('GET', url, this.headersProvider);

    // The V3 API returns a Trace object with trace_info field
    if (response.trace?.trace_info) {
      return TraceInfo.fromJson(response.trace.trace_info);
    }

    throw new Error(`Invalid response format: missing trace_info: ${JSON.stringify(response)}`);
  }

  /**
   * Search for traces that match the given search criteria.
   * Corresponding to the Python SDK's search_traces() method.
   *
   * By default the span data of each matching trace is fetched as well: from
   * the tracking server in batches for traces whose spans it stores, and from
   * the `traces.json` artifact otherwise. As in {@link getTrace}, spans that a
   * trace stored by the tracking server has in `traces.json` are added, and a
   * trace is read from `traces.json` alone when its spans are not fully logged
   * to the tracking server yet or the request for them fails temporarily, so
   * there is one artifact download per trace in both cases. Traces whose span
   * data cannot be read from either place are skipped, matching the Python
   * SDK's behavior. A request that the tracking server does not authorize
   * fails the search. Pass
   * `includeSpans: false` to return trace metadata only, with empty span data.
   *
   * Locations are passed through to the tracking server, which validates
   * that it supports the requested location types.
   *
   * @param options.locations Trace locations (e.g. MLflow experiments) to search over.
   * @param options.filter Search filter string, e.g. `"tags.env = 'prod'"`.
   * @param options.maxResults Maximum number of traces to return in a single page.
   * @param options.orderBy List of order-by clauses, e.g. `['timestamp_ms DESC']`.
   * @param options.pageToken Pagination token obtained from a previous searchTraces call.
   * @param options.includeSpans Whether to fetch span data for each trace. Defaults to `true`.
   * @returns The matching traces and, when more results are available, a token for the next page.
   *
   * @example
   * ```typescript
   * const { traces, nextPageToken } = await client.searchTraces({
   *   locations: [
   *     { type: TraceLocationType.MLFLOW_EXPERIMENT, mlflowExperiment: { experimentId: '123' } },
   *   ],
   *   filter: "tags.env = 'prod'",
   *   maxResults: 10,
   *   orderBy: ['timestamp_ms DESC'],
   * });
   * ```
   */
  async searchTraces(options: SearchTracesOptions): Promise<SearchTracesResult> {
    const { locations, includeSpans = true } = options;
    if (!locations?.length) {
      throw new Error('At least one location must be specified for searching traces.');
    }

    const url = SearchTracesV3.getEndpoint(this.hostUrl);
    const payload: SearchTracesV3.Request = {
      locations: locations.map(serializeTraceLocation),
      filter: options.filter,
      max_results: options.maxResults,
      order_by: options.orderBy,
      page_token: options.pageToken,
    };
    const response = await makeRequest<SearchTracesV3.Response>(
      'POST',
      url,
      this.headersProvider,
      payload,
    );
    const traceInfos = (response.traces ?? []).map((trace) => TraceInfo.fromJson(trace));

    const traces = includeSpans
      ? await this.loadTracesForSearch(traceInfos)
      : traceInfos.map((traceInfo) => new Trace(traceInfo, new TraceData()));

    return {
      traces,
      nextPageToken: response.next_page_token || undefined,
    };
  }

  /**
   * Fetch span data for search results, keeping the order of `traceInfos` and leaving out
   * the traces whose span data is unavailable.
   */
  private async loadTracesForSearch(traceInfos: TraceInfo[]): Promise<Trace[]> {
    const serverTraceInfos: TraceInfo[] = [];
    const artifactTraceInfos: TraceInfo[] = [];
    for (const traceInfo of traceInfos) {
      if (this.isServedByTrackingServer(traceInfo)) {
        serverTraceInfos.push(traceInfo);
      } else {
        artifactTraceInfos.push(traceInfo);
      }
    }

    const [serverResult, serverTraceArtifactSpans, artifactTraces] = await Promise.all([
      this.batchGetTraces(serverTraceInfos.map((traceInfo) => traceInfo.traceId)),
      Promise.all(serverTraceInfos.map((traceInfo) => this.downloadArtifactSpans(traceInfo))),
      Promise.all(
        artifactTraceInfos.map((traceInfo) => this.downloadTraceDataForSearch(traceInfo)),
      ),
    ]);

    const serverTracesById = new Map(
      serverResult.traces.map((trace) => [trace.info.traceId, trace]),
    );
    const tracesById = new Map<string, Trace>();
    serverTraceInfos.forEach((traceInfo, i) => {
      const serverTrace = serverTracesById.get(traceInfo.traceId);
      const artifactSpans = serverTraceArtifactSpans[i];
      if (serverTrace) {
        tracesById.set(traceInfo.traceId, withArtifactSpans(serverTrace, artifactSpans));
      } else if (artifactSpans.length > 0) {
        // The search has just returned the trace, so the server did not return it because
        // its spans are not fully logged yet, or because the request for its batch failed
        // temporarily. The trace is then read from `traces.json` alone.
        tracesById.set(traceInfo.traceId, new Trace(traceInfo, new TraceData(artifactSpans)));
      }
    });
    for (const { traceIds, error } of serverResult.failures) {
      const leftOut = traceIds.filter((traceId) => !tracesById.has(traceId)).length;
      console.warn(
        `Failed to get the spans of ${traceIds.length} traces from the tracking server. ` +
          `${traceIds.length - leftOut} of them were read from the trace artifact, and ` +
          `${leftOut} were left out of the search result:`,
        error,
      );
    }
    for (const trace of artifactTraces) {
      if (trace) {
        tracesById.set(trace.info.traceId, trace);
      }
    }
    return traceInfos
      .map((traceInfo) => tracesById.get(traceInfo.traceId))
      .filter((trace): trace is Trace => trace !== undefined);
  }

  /**
   * Fetch span data for a search result. Returns undefined when the data
   * cannot be downloaded (e.g. missing or corrupted) so the trace is dropped
   * from the results with a warning, matching the Python SDK.
   */
  private async downloadTraceDataForSearch(traceInfo: TraceInfo): Promise<Trace | undefined> {
    try {
      const traceData = await this.artifactsClient.downloadTraceData(traceInfo);
      return new Trace(traceInfo, traceData);
    } catch (error) {
      console.warn(`Failed to download trace data for trace ${traceInfo.traceId}:`, error);
      return undefined;
    }
  }

  /**
   * Upload trace data to the artifact store.
   */
  async uploadTraceData(traceInfo: TraceInfo, traceData: TraceData): Promise<void> {
    await this.artifactsClient.uploadTraceData(traceInfo, traceData);
  }

  /**
   * Log feedback on a persisted trace via the V3 assessments API.
   * Corresponds to Python `mlflow.log_feedback`.
   *
   * Databricks Unity Catalog V4 assessment posting is not included in this method.
   */
  async logFeedback(params: {
    traceId: string;
    name?: string;
    value?: FeedbackValueType;
    error?: AssessmentError | string;
    source?: AssessmentSource;
    rationale?: string;
    metadata?: Record<string, string>;
    spanId?: string;
  }): Promise<Feedback> {
    assertFeedbackPayload({ value: params.value, error: params.error });
    const metadata = assertMetadataStringMap(params.metadata);
    const source = params.source
      ? {
          sourceType: standardizeSourceType(params.source.sourceType),
          sourceId: params.source.sourceId || 'default',
        }
      : { sourceType: AssessmentSourceType.CODE, sourceId: 'default' };

    const feedback = new Feedback({
      name: params.name,
      value: params.value,
      error: params.error,
      source,
      rationale: params.rationale,
      metadata,
      spanId: params.spanId,
      traceId: params.traceId,
    });

    const url = CreateAssessment.getEndpoint(this.hostUrl, params.traceId);
    const payload: CreateAssessment.Request = { assessment: feedback.toJson() };
    const response = await makeRequest<CreateAssessment.Response>(
      'POST',
      url,
      this.headersProvider,
      payload,
    );
    return Feedback.fromJson(response.assessment);
  }

  // === EXPERIMENT METHODS  ===
  /**
   * Create a new experiment
   */
  async createExperiment(
    name: string,
    artifactLocation?: string,
    tags?: Record<string, string>,
  ): Promise<string> {
    const url = CreateExperiment.getEndpoint(this.hostUrl);
    const payload: CreateExperiment.Request = { name, artifact_location: artifactLocation, tags };
    const response = await makeRequest<CreateExperiment.Response>(
      'POST',
      url,
      this.headersProvider,
      payload,
    );
    return response.experiment_id;
  }

  /**
   * Get an experiment by ID, including its tags. Used to auto-resolve UC
   * trace destinations from a Databricks-linked experiment.
   */
  async getExperiment(
    experimentId: string,
  ): Promise<{ experimentId: string; name: string; tags: Record<string, string> } | null> {
    const url = GetExperiment.getEndpoint(this.hostUrl, experimentId);
    try {
      const response = await makeRequest<GetExperiment.Response>('GET', url, this.headersProvider);
      const exp = response.experiment;
      if (!exp?.experiment_id) {
        return null;
      }
      const tags: Record<string, string> = {};
      for (const tag of exp.tags ?? []) {
        tags[tag.key] = tag.value;
      }
      return { experimentId: exp.experiment_id, name: exp.name, tags };
    } catch (error) {
      if (
        error instanceof MlflowHttpError &&
        (error.status === 404 || error.errorCode === 'RESOURCE_DOES_NOT_EXIST')
      ) {
        return null;
      }
      throw error;
    }
  }

  /**
   * Get an experiment by name.
   */
  async getExperimentByName(name: string): Promise<{ experimentId: string; name: string } | null> {
    const url = GetExperimentByName.getEndpoint(this.hostUrl, name);
    try {
      const response = await makeRequest<GetExperimentByName.Response>(
        'GET',
        url,
        this.headersProvider,
      );
      if (!response.experiment?.experiment_id || !response.experiment?.name) {
        return null;
      }
      return {
        experimentId: response.experiment.experiment_id,
        name: response.experiment.name,
      };
    } catch (error) {
      if (
        error instanceof MlflowHttpError &&
        (error.status === 404 || error.errorCode === 'RESOURCE_DOES_NOT_EXIST')
      ) {
        return null;
      }
      throw error;
    }
  }

  /**
   * Delete an experiment
   */
  async deleteExperiment(experimentId: string): Promise<void> {
    const url = DeleteExperiment.getEndpoint(this.hostUrl);
    const payload: DeleteExperiment.Request = { experiment_id: experimentId };
    await makeRequest<void>('POST', url, this.headersProvider, payload);
  }
}

function traceFromProtoJson(trace: TraceProtoJson): Trace {
  const spans = (trace.spans ?? []).map(otelProtoJsonToSerializedSpan);
  return new Trace(TraceInfo.fromJson(trace.trace_info), TraceData.fromJson({ spans }));
}

/**
 * Add the spans of `traces.json` that the tracking server did not return to a trace read
 * from it. A span that is in both places is taken from the tracking server. The spans are
 * then ordered as the tracking server orders them: root spans first, then by start time.
 */
function withArtifactSpans(trace: Trace, artifactSpans: ISpan[]): Trace {
  const spansById = new Map(trace.data.spans.map((span) => [span.spanId, span]));
  const serverSpanCount = spansById.size;
  for (const span of artifactSpans) {
    if (!spansById.has(span.spanId)) {
      spansById.set(span.spanId, span);
    }
  }
  if (spansById.size === serverSpanCount) {
    return trace;
  }
  const spans = [...spansById.values()].sort((a, b) => {
    const rootFirst = Number(a.parentId != null) - Number(b.parentId != null);
    if (rootFirst !== 0) {
      return rootFirst;
    }
    const startTimeDifference =
      convertHrTimeToNanoSeconds(a.startTime) - convertHrTimeToNanoSeconds(b.startTime);
    return startTimeDifference < 0n ? -1 : startTimeDifference > 0n ? 1 : 0;
  });
  return new Trace(trace.info, new TraceData(spans));
}

/**
 * The outcome of a request for the spans of a trace that the tracking server did not answer
 * with the trace, for a reason that leaves `traces.json` as a place to read the trace from:
 * the server stores fewer spans than the trace metadata announces, or the request failed
 * temporarily. `error` is what the caller reports when the trace cannot be read from
 * `traces.json` either.
 */
interface UnreturnedTrace {
  error: Error;
  temporaryFailure: boolean;
}

/** A batch of a batchGet request that failed temporarily. */
interface BatchFailure {
  traceIds: string[];
  error: Error;
}

/**
 * Whether a request that `makeRequest` sent to the tracking server failed for a reason that
 * says nothing about the trace, so that the same request can succeed later: the server
 * answered with the status of a failing or overloaded server (5xx, 429 or 408), or the
 * request ended without an answer that could be read, such as a connection failure or a
 * timeout. `makeRequest` throws an `MlflowHttpError` for every answer with an error status,
 * so any other error of it is of the second kind.
 *
 * Every other answer is a decision of the server about the request, such as 401, 403 or 404,
 * and is not a temporary failure.
 */
function isTemporaryFailure(error: unknown): error is Error {
  if (error instanceof MlflowHttpError) {
    return error.status >= 500 || error.status === 429 || error.status === 408;
  }
  return error instanceof Error;
}

/**
 * Whether a GetTrace request failed because the spans that the tracking server stores for the
 * trace are not fully logged yet: it has fewer spans than `num_spans` in the trace metadata
 * `mlflow.trace.sizeStats`. The server reports that with the same error code as a trace that
 * does not exist, so the message tells the two apart.
 */
function isTraceIncompleteError(error: unknown): error is MlflowHttpError {
  return (
    error instanceof MlflowHttpError &&
    error.errorCode === 'RESOURCE_DOES_NOT_EXIST' &&
    error.body.includes('is not fully exported yet')
  );
}

/**
 * Whether a GetTrace request failed because the tracking server predates the endpoint. Such
 * a server routes `/mlflow/traces/get` to GetTraceInfo and looks up a trace with ID "get".
 */
function isGetTraceUnsupportedError(error: unknown): boolean {
  return (
    error instanceof MlflowHttpError &&
    error.errorCode === 'RESOURCE_DOES_NOT_EXIST' &&
    error.body.includes("Trace with ID 'get' not found")
  );
}
