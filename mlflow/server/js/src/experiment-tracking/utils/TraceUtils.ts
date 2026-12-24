import { MlflowService } from '../sdk/MlflowService';
import {
  type ModelTrace,
  type ModelTraceSpan,
  type ModelTraceSpanV2,
  type ModelTraceSpanV3,
  type ModelTraceInfoV3,
  type Assessment,
  type ExpectationAssessment,
  TracesServiceV4,
  TracesServiceV3,
  isV4TraceId,
  getExperimentTraceV3,
} from '@databricks/web-shared/model-trace-explorer';
import {
  getSpanAttribute,
  getSpansLocation,
  TRACKING_STORE_SPANS_LOCATION,
} from '@databricks/web-shared/genai-traces-table';

export async function getTrace(
  traceId?: string,
  traceInfo?: ModelTrace['info'],
  // The shared GetTraceFunction contract includes this position; OSS has no SQL warehouse transport.
  _sqlWarehouseId?: string,
  options?: { signal?: AbortSignal; compactPayloads?: boolean },
  // prettier-ignore
): Promise<ModelTrace | undefined> {
  if (!traceId) {
    return undefined;
  }
  const signal = options?.signal;
  const parseOptions = options && { compactPayloads: options.compactPayloads };

  // Check spans location tag to decide the source of span data
  // If spans are in the tracking store, use V3 get-trace (allow_partial=true)
  // Otherwise, fall back to artifact route. Currently, tracking store tag is
  // only set when the backend is OSS SQLAlchemyStore.
  if (getSpansLocation(traceInfo as ModelTraceInfoV3) === TRACKING_STORE_SPANS_LOCATION) {
    const traceResp = await getExperimentTraceV3({ traceId, ...options });
    // The get-trace response is { trace: { trace_info, spans } } (see GetTrace.Response),
    // so the spans live under trace.spans. Reshape into the { info, data: { spans } } shape
    // the UI expects, mirroring getTraceV4. Returning here avoids falling through to the
    // artifact route, which would issue a second full-trace request for the same trace.
    if (traceResp?.trace) {
      return {
        info: traceResp.trace.trace_info || {},
        data: { spans: traceResp.trace.spans ?? [] },
      };
    }
  }

  // v4 trace ID
  if (isV4TraceId(traceId)) {
    // prettier-ignore
    return TracesServiceV4.getTraceV4(
      traceId,
      undefined,
      signal,
      parseOptions,
    );
  }

  // v3 trace ID
  if (traceId.startsWith('tr-')) {
    return TracesServiceV3.getTraceV3(traceId, signal, parseOptions);
  }
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  const trace = await getTraceLegacy(traceId);
  // shortcut: the legacy SDK cannot abort transport; suppress results after cancellation.
  if (signal?.aborted) throw new DOMException('Aborted', 'AbortError');
  return trace;
}

/**
 * Fetches trace information and data for a given trace ID using the legacy API.
 *
 * @param requestId - The ID of the request to fetch
 * @returns Promise resolving to ModelTrace object or undefined if trace cannot be fetched
 */
export async function getTraceLegacy(requestId?: string): Promise<ModelTrace | undefined> {
  if (!requestId) {
    return undefined;
  }

  const [traceInfo, traceData] = await Promise.all([
    // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
    MlflowService.getExperimentTraceInfo(requestId!).then((response) => response.trace_info || {}),
    // get-trace-artifact is only currently supported in mlflow 2.0 apis
    // eslint-disable-next-line @typescript-eslint/no-non-null-assertion
    MlflowService.getExperimentTraceData(requestId!),
  ]);
  return traceData
    ? {
        info: traceInfo,
        data: traceData,
      }
    : undefined;
}

export function isRootSpan(span: ModelTraceSpan): boolean {
  // Check if it's V3 format (has trace_id and span_id fields)
  if ('trace_id' in span && 'span_id' in span) {
    const v3Span = span as ModelTraceSpanV3;
    return !v3Span.parent_span_id;
  }

  // V2 format (has context field)
  const v2Span = span as ModelTraceSpanV2;
  return !v2Span.parent_span_id && !v2Span.parent_id;
}

export function getRootSpan(trace: ModelTrace): ModelTraceSpan | null {
  const spans = trace.data?.spans || [];
  return spans.find(isRootSpan) || null;
}

/**
 * Converts a value to a string representation
 * If already a string, returns as-is. Otherwise, JSON stringifies it.
 */
function ensureString(value: any): string {
  if (typeof value === 'string') {
    return value;
  }
  return JSON.stringify(value);
}

/**
 * Helper function to extract a field from a span, supporting both V2 and V3 formats.
 * V2 format has direct fields (inputs/outputs), while V3 format uses attributes.
 */
function extractFieldFromSpan(
  rootSpan: ModelTraceSpan,
  v2FieldName: 'inputs' | 'outputs',
  v3AttributeKey: string,
): string | null {
  // V2 format - direct field
  if (v2FieldName in rootSpan) {
    const value = (rootSpan as any)[v2FieldName];
    if (value !== undefined) {
      return ensureString(value);
    }
  }

  // V3 format or V2 with attributes - check attributes
  if (getSpanAttribute(rootSpan.attributes, v3AttributeKey) !== undefined) {
    return ensureString(getSpanAttribute(rootSpan.attributes, v3AttributeKey));
  }

  return null;
}

export function extractInputs(trace: ModelTrace): string | null {
  const rootSpan = getRootSpan(trace);
  if (!rootSpan) return null;

  return extractFieldFromSpan(rootSpan, 'inputs', 'mlflow.spanInputs');
}

export function extractOutputs(trace: ModelTrace): string | null {
  const rootSpan = getRootSpan(trace);
  if (!rootSpan) return null;

  return extractFieldFromSpan(rootSpan, 'outputs', 'mlflow.spanOutputs');
}

function isExpectationAssessment(assessment: Assessment): assessment is ExpectationAssessment {
  return 'expectation' in assessment;
}

function extractExpectationValue(expectation: ExpectationAssessment['expectation']): any {
  if ('value' in expectation) {
    return expectation.value;
  }

  if ('serialized_value' in expectation && expectation.serialized_value) {
    try {
      return JSON.parse(expectation.serialized_value.value);
    } catch {
      return expectation.serialized_value.value;
    }
  }

  return null;
}

export function extractExpectations(trace: ModelTrace): Record<string, any> {
  const result: Record<string, any> = {};

  // Check if info is ModelTraceInfoV3 (has assessments)
  const info = trace.info as ModelTraceInfoV3;
  if (!info.assessments || !Array.isArray(info.assessments)) {
    return result;
  }

  // Filter and process assessments
  info.assessments.forEach((assessment: Assessment) => {
    // Only process expectation assessments (not feedback)
    if (!isExpectationAssessment(assessment)) {
      return;
    }

    // Skip invalid assessments
    if (assessment.valid === false) {
      return;
    }

    // Only include HUMAN source type
    if (assessment.source?.source_type !== 'HUMAN') {
      return;
    }

    // Extract the expectation value
    const value = extractExpectationValue(assessment.expectation);
    if (value !== undefined && value !== null) {
      result[assessment.assessment_name] = value;
    }
  });

  return result;
}

/**
 * Single document retrieved from a retrieval span
 */
export interface RetrievedDocument {
  doc_uri: string;
  content: string;
}

/**
 * Retrieval context from a single retrieval span
 */
export interface RetrievalContext {
  span_id: string;
  span_name: string;
  documents: Array<RetrievedDocument>;
}

/**
 * All retrieval contexts for a trace (chat assessments API format)
 */
export interface TraceRetrievalContexts {
  retrieved_documents: Array<RetrievalContext>;
}

/**
 * Extract context from the outermost retrievers with usable documents.
 * An explicit empty result also takes precedence over descendant retrievers.
 */
export function extractRetrievalContext(trace: ModelTrace): TraceRetrievalContexts | null {
  const parentIdBySpanId = new Map<string, string | null | undefined>();
  const authoritativeSpanIds = new Set<string>();
  const retrievalResults: RetrievalContext[] = [];

  for (const span of trace.data?.spans ?? []) {
    const spanId = 'span_id' in span ? span.span_id : span.context.span_id;
    const parentId = 'span_id' in span ? span.parent_span_id : span.parent_span_id || span.parent_id;
    parentIdBySpanId.set(spanId, parentId);

    const spanType = 'span_id' in span ? getSpanAttribute(span.attributes, 'mlflow.spanType') : span.span_type;
    if (spanType !== 'RETRIEVER' && spanType !== '"RETRIEVER"') {
      continue;
    }

    let outputs = 'span_id' in span ? getSpanAttribute(span.attributes, 'mlflow.spanOutputs') : span.outputs;
    if (typeof outputs === 'string') {
      try {
        outputs = JSON.parse(outputs);
      } catch {
        continue;
      }
    }
    if (!Array.isArray(outputs)) {
      continue;
    }

    const documents: RetrievedDocument[] = [];
    for (const item of outputs) {
      const doc_uri = item?.doc_uri || item?.uri || item?.metadata?.doc_uri || '';
      const content = item?.content || item?.page_content || item?.text || '';
      if (doc_uri || content) {
        documents.push({ doc_uri, content });
      }
    }
    if (outputs.length === 0 || documents.length > 0) {
      authoritativeSpanIds.add(spanId);
    }
    if (documents.length > 0) {
      retrievalResults.push({ span_id: spanId, span_name: span.name || spanId, documents });
    }
  }

  const retrievedDocuments = retrievalResults.filter(({ span_id: spanId }) => {
    const visitedSpanIds = new Set([spanId]);
    let parentId = parentIdBySpanId.get(spanId);
    while (parentId) {
      if (authoritativeSpanIds.has(parentId) || visitedSpanIds.has(parentId)) {
        return false;
      }
      visitedSpanIds.add(parentId);
      parentId = parentIdBySpanId.get(parentId);
    }
    return true;
  });
  return retrievedDocuments.length > 0 ? { retrieved_documents: retrievedDocuments } : null;
}
