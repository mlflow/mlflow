/**
 * MLflow API Request/Response Specifications
 *
 * This module defines the types and interfaces for MLflow API communication,
 * including request payloads and response structures for all trace-related endpoints.
 */

import type { TraceInfo } from '../core/entities/trace_info';
import type { SerializedAssessment } from '../core/entities/assessment';
import type { SerializedTraceLocation } from '../core/entities/trace_location';
import type { OtelProtoJsonSpan } from '../core/utils/otel_proto_json';
import { ArtifactCredentialType } from './artifacts/databricks';

/**
 * Create a new TraceInfo entity in the backend.
 */
export namespace StartTraceV3 {
  export const getEndpoint = (host: string) => `${host}/api/3.0/mlflow/traces`;

  export interface Request {
    trace: {
      trace_info: Parameters<typeof TraceInfo.fromJson>[0];
    };
  }

  export interface Response {
    trace: {
      trace_info: Parameters<typeof TraceInfo.fromJson>[0];
    };
  }
}

/**
 * Get the TraceInfo entity for a given trace ID.
 */
export namespace GetTraceInfoV3 {
  export const getEndpoint = (host: string, traceId: string) =>
    `${host}/api/3.0/mlflow/traces/${traceId}`;

  export interface Response {
    trace: {
      trace_info: Parameters<typeof TraceInfo.fromJson>[0];
    };
  }
}

/**
 * Search trace metadata using the V3 traces API.
 */
export namespace SearchTracesV3 {
  export const getEndpoint = (host: string) => `${host}/api/3.0/mlflow/traces/search`;

  export interface Request {
    locations: SerializedTraceLocation[];
    filter?: string;
    max_results?: number;
    order_by?: string[];
    page_token?: string;
  }

  export interface Response {
    traces?: Parameters<typeof TraceInfo.fromJson>[0][];
    next_page_token?: string;
  }
}

/**
 * A complete trace as the tracking server returns it: the TraceInfo and the spans, which are
 * OpenTelemetry `Span` protos in protobuf JSON form rather than the `traces.json` format.
 */
export interface TraceProtoJson {
  trace_info: Parameters<typeof TraceInfo.fromJson>[0];
  spans?: OtelProtoJsonSpan[];
}

/**
 * Get a trace with its spans from the tracking store. Only for OSS tracking servers.
 * Endpoint: GET /api/3.0/mlflow/traces/get?trace_id={trace_id}
 */
export namespace GetTraceV3 {
  export const getEndpoint = (host: string, traceId: string) =>
    `${host}/api/3.0/mlflow/traces/get?trace_id=${encodeURIComponent(traceId)}`;

  export interface Response {
    trace?: TraceProtoJson;
  }
}

/**
 * Get complete traces with their spans from the tracking store. Traces that do not exist or
 * whose spans are not fully logged yet are left out. Only for OSS tracking servers.
 * Endpoint: GET /api/3.0/mlflow/traces/batchGet?trace_ids={id}&trace_ids={id}
 */
export namespace BatchGetTracesV3 {
  export const getEndpoint = (host: string, traceIds: string[]) => {
    const params = new URLSearchParams(traceIds.map((traceId) => ['trace_ids', traceId]));
    return `${host}/api/3.0/mlflow/traces/batchGet?${params.toString()}`;
  };

  export interface Response {
    traces?: TraceProtoJson[];
  }
}

/** Create Experiment (used for testing) */
export namespace CreateExperiment {
  export const getEndpoint = (host: string) => `${host}/api/2.0/mlflow/experiments/create`;

  export interface Request {
    name?: string;
    artifact_location?: string;
    tags?: Record<string, string>;
  }

  export interface Response {
    experiment_id: string;
  }
}

/** Get Experiment (used for UC destination auto-resolution) */
export namespace GetExperiment {
  export const getEndpoint = (host: string, experimentId: string) =>
    `${host}/api/2.0/mlflow/experiments/get?experiment_id=${encodeURIComponent(experimentId)}`;

  export interface Response {
    experiment?: {
      experiment_id: string;
      name: string;
      artifact_location?: string;
      lifecycle_stage?: string;
      tags?: { key: string; value: string }[];
    };
  }
}

/** Get Experiment By Name */
export namespace GetExperimentByName {
  export const getEndpoint = (host: string, experimentName: string) =>
    `${host}/api/2.0/mlflow/experiments/get-by-name?experiment_name=${encodeURIComponent(experimentName)}`;

  export interface Response {
    experiment?: {
      experiment_id: string;
      name: string;
    };
  }
}

/** Delete Experiment (used for testing) */
export namespace DeleteExperiment {
  export const getEndpoint = (host: string) => `${host}/api/2.0/mlflow/experiments/delete`;

  export interface Request {
    experiment_id: string;
  }
}

/**
 * Create trace info using the V4 API path. Used for Databricks Unity Catalog
 * backed traces (UC schema or UC table prefix locations).
 *
 * Endpoint: POST /api/4.0/mlflow/traces/{location}/{otel_trace_id}/info
 * where `{location}` is "catalog.schema" or "catalog.schema.table_prefix",
 * and `{otel_trace_id}` is the hex OTel trace ID (no `trace:/<location>/` prefix).
 */
export namespace CreateTraceInfoV4 {
  export const getEndpoint = (host: string, location: string, otelTraceId: string) =>
    `${host}/api/4.0/mlflow/traces/${encodeURIComponent(location)}/${otelTraceId}/info`;

  // The Databricks RPC convention extracts `location_id` and `trace_info.trace_id`
  // from the URL path; the HTTP body is the serialized TraceInfo proto directly
  // (not wrapped in `{ trace_info: ... }`). Mirrors Python's
  // `message_to_json(trace_info.to_proto())`.
  export type Request = Parameters<typeof TraceInfo.fromJson>[0];

  // Backend returns a TraceInfo proto serialized as JSON.
  export type Response = Parameters<typeof TraceInfo.fromJson>[0];
}

/**
 * OTLP span upload endpoint for Databricks Unity Catalog backed traces.
 *
 * Endpoint: POST /api/2.0/otel/v1/traces
 * Required header: `X-Databricks-UC-Table-Name: <fully_qualified_spans_table>`
 * Content-Type: application/x-protobuf (OTLP/HTTP+protobuf); the Databricks
 * endpoint does not accept the OTLP/HTTP+JSON form.
 */
export namespace ExportOtlpTraces {
  export const getEndpoint = (host: string) => `${host}/api/2.0/otel/v1/traces`;
}

/**
 * Create an assessment on a trace using the V3 traces API.
 * Endpoint: POST /api/3.0/mlflow/traces/{trace_id}/assessments
 */
export namespace CreateAssessment {
  export const getEndpoint = (host: string, traceId: string) =>
    `${host}/api/3.0/mlflow/traces/${encodeURIComponent(traceId)}/assessments`;

  export interface Request {
    assessment: SerializedAssessment;
  }

  export interface Response {
    assessment: SerializedAssessment;
  }
}

/**
 * OTLP span upload endpoint for OSS (non-Databricks) tracking servers.
 *
 * Endpoint: POST /v1/traces
 * Required header: `x-mlflow-experiment-id: <experiment_id>`
 * Content-Type: application/x-protobuf (OTLP/HTTP+protobuf).
 */
export namespace ExportOtlpTracesOss {
  export const getEndpoint = (host: string) => `${host}/v1/traces`;
}

/**
 * Get credentials for uploading trace data to the artifact store. Only used for Databricks.
 */
export namespace GetCredentialsForTraceDataUpload {
  export const getEndpoint = (host: string, traceId: string) =>
    `${host}/api/2.0/mlflow/traces/${traceId}/credentials-for-data-upload`;

  export interface Response {
    credential_info: {
      type: ArtifactCredentialType;
      signed_uri: string;
    };
  }
}

/**
 * Get credentials for downloading trace data from the artifact store. Only used for Databricks.
 */
export namespace GetCredentialsForTraceDataDownload {
  export const getEndpoint = (host: string, traceId: string) =>
    `${host}/api/2.0/mlflow/traces/${traceId}/credentials-for-data-download`;

  export interface Response {
    credential_info: {
      type: ArtifactCredentialType;
      signed_uri: string;
    };
  }
}
