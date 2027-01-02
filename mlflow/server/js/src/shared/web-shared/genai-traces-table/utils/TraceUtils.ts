import { isNil, uniq } from 'lodash';

import type {
  Assessment,
  ExpectationAssessment,
  FeedbackAssessment,
  IssueReferenceAssessment,
  ModelTrace,
  ModelTraceLocation,
  ModelTraceOtelAnyValue,
  ModelTraceSpan,
  ModelTraceInfoV3,
  RetrieverDocument,
} from '../../model-trace-explorer/ModelTrace.types';
import { createTraceV4LongIdentifier } from '../../model-trace-explorer/ModelTraceExplorer.utils';
import { getAssessmentValue } from '../../model-trace-explorer/assessments-pane/utils';
import { ModelTraceSpanType } from '../../model-trace-explorer/ModelTrace.types';

import { getLlmMessagePreview } from './LlmMessagePreview';
import { doesTraceSupportV4API } from './TraceLocationUtils';
import {
  isInternalAssessmentName,
  MLFLOW_ASSESSMENT_SOURCE_RUN_ID,
  MLFLOW_TRACE_SOURCE_SCORER_NAME_TAG,
} from '../../model-trace-explorer/constants';
import {
  getEvaluationResultAssessmentValue,
  KnownEvaluationResultAssessmentStringValue,
  stringifyValue,
  tryExtractUserMessageContent,
} from '../components/GenAiEvaluationTracesReview.utils';
import { KnownEvaluationResultAssessmentName } from '../enum';
import { CUSTOM_METADATA_COLUMN_ID, TAGS_COLUMN_ID } from '../hooks/useTableColumns';
import type {
  AssessmentType,
  RunEvaluationResultAssessment,
  RunEvaluationResultAssessmentSource,
  RunEvaluationTracesDataEntry,
  RunEvaluationTracesRetrievalChunk,
} from '../types';

// This is the key used by the eval harness to record
// which chunk a given retrieval assessment corresponds to.
const MLFLOW_SPAN_OUTPUT_KEY = 'span_output_key';

const MLFLOW_ASSESSMENT_ROOT_CAUSE_ASSESSMENT = 'root_cause_assessment';
const MLFLOW_ASSESSMENT_ROOT_CAUSE_RATIONALE = 'root_cause_rationale';
const MLFLOW_ASSESSMENT_SUGGESTED_ACTION = 'suggested_action';
export const MLFLOW_SOURCE_RUN_KEY = 'mlflow.sourceRun';

export const MLFLOW_INTERNAL_PREFIX = 'mlflow.';

export const DEFAULT_RUN_PLACEHOLDER_NAME = 'monitor';

const SPANS_LOCATION_TAG_KEY = 'mlflow.trace.spansLocation';
export const TRACKING_STORE_SPANS_LOCATION = 'TRACKING_STORE';

/**
 * Extracts the experiment ID from a trace location, if it is an MLflow experiment location.
 */
export const getExperimentIdFromTraceLocation = (location?: ModelTraceLocation): string | undefined => {
  if (location?.type === 'MLFLOW_EXPERIMENT') {
    return location.mlflow_experiment.experiment_id;
  }
  return undefined;
};

export const getRowIdFromEvaluation = (evaluation?: RunEvaluationTracesDataEntry) => {
  return evaluation?.evaluationId || '';
};

export const getRowIdFromTrace = (trace?: ModelTraceInfoV3) => {
  return trace?.trace_id || '';
};

export const getTagKeyFromColumnId = (columnId: string) => {
  return columnId.split(':').pop();
};

export const getCustomMetadataKeyFromColumnId = (columnId: string) => {
  return columnId.slice(columnId.indexOf(':') + 1);
};

export const createTagColumnId = (tagKey: string) => {
  return `${TAGS_COLUMN_ID}:${tagKey}`;
};

export const createCustomMetadataColumnId = (metadataKey: string) => {
  return `${CUSTOM_METADATA_COLUMN_ID}:${metadataKey}`;
};

export const getTracesTagKeys = (traces: ModelTraceInfoV3[]): string[] => {
  return uniq(
    traces
      .map((result) => {
        return Object.keys(result.tags || {}).filter((key) => key && !key.startsWith(MLFLOW_INTERNAL_PREFIX));
      })
      .flat(),
  );
};

/**
 * Filter out the traces that are not created by the given evaluation run.
 *
 * NB: This utility is also used for the general trace view in a Run Detail page.
 *
 * @param traces - The traces to filter.
 * @param runUuid - The run UUID to filter by.
 * @returns The filtered traces.
 */
export const filterTracesByAssessmentSourceRunId = (
  traces: ModelTraceInfoV3[] | undefined,
  runUuid?: string | null,
): ModelTraceInfoV3[] | undefined => {
  if (!traces || !runUuid) {
    return traces;
  }

  return traces.reduce<ModelTraceInfoV3[]>((acc, trace) => {
    const assessments = trace.assessments || [];

    // Filter assessments to those that are created by this evaluation run.
    const filteredAssessments = assessments.filter((assessment) => {
      const sourceRunId = assessment.metadata?.[MLFLOW_ASSESSMENT_SOURCE_RUN_ID];
      return !sourceRunId || sourceRunId === runUuid;
    });

    // Filter out the scorer traces.
    const sourceScorerName = trace.tags?.[MLFLOW_TRACE_SOURCE_SCORER_NAME_TAG];
    if (sourceScorerName) {
      return acc;
    }

    // Early return to avoid the overhead of copying the trace and assessments below.
    if (filteredAssessments.length === assessments.length) {
      acc.push(trace);
      return acc;
    }

    // Render only the assessments that are created by this evaluation run. This is to avoid showing
    // feedbacks logged from other runs in the evaluation results.
    acc.push({
      ...trace,
      assessments: filteredAssessments,
    });
    return acc;
  }, []);
};

// This function checks if the traceInfo field is present in the first entry of the evalResults array.
// We assume that all entries in evalResults will either contain traceInfo or not.
export const shouldUseTraceInfoV3 = (evalResults: RunEvaluationTracesDataEntry[]): boolean => {
  return evalResults.length > 0 && Boolean(evalResults[0].traceInfo);
};

const safelyParseValue = <T>(val: string): string | T => {
  try {
    return JSON.parse(val);
  } catch {
    return val;
  }
};

export const getTraceInfoInputs = (traceInfo: ModelTraceInfoV3) => {
  return traceInfo.request_preview || traceInfo.request || traceInfo.trace_metadata?.['mlflow.traceInputs'] || '';
};

export const getTraceInfoOutputs = (traceInfo: ModelTraceInfoV3) => {
  return traceInfo.response_preview || traceInfo.response || traceInfo.trace_metadata?.['mlflow.traceOutputs'] || '';
};

// Explicit previews are authoritative, including JSON and empty strings.
export const getTraceInfoInputPreview = (traceInfo: ModelTraceInfoV3): string =>
  traceInfo.request_preview ?? getTraceInfoInputs(traceInfo);

/**
 * Returns the "spans location" tag value if present.
 */
export function getSpansLocation(traceInfo?: ModelTraceInfoV3): string | undefined {
  return traceInfo?.tags?.[SPANS_LOCATION_TAG_KEY] || undefined;
}

const isExpectationAssessment = (assessment: Assessment): assessment is ExpectationAssessment => {
  return Boolean('expectation' in assessment && assessment.expectation);
};

const isFeedbackAssessment = (assessment: Assessment): assessment is FeedbackAssessment => {
  return Boolean('feedback' in assessment && assessment.feedback);
};

const isIssueReferenceAssessment = (assessment: Assessment): assessment is IssueReferenceAssessment => {
  return Boolean('issue' in assessment && assessment.issue);
};

const LIST_TRACES_IGNORE_ASSESSMENTS = ['agent/latency_seconds'];

function processExpectationAssessment(assessment: ExpectationAssessment, targets: Record<string, any>): void {
  const assessmentName = assessment.assessment_name;
  const assessmentValue = getAssessmentValue(assessment);

  if (Array.isArray(assessmentValue)) {
    // Parse string elements if possible, otherwise keep original values (booleans, numbers, objects, etc.)
    targets[assessmentName] = assessmentValue.map((val) => (typeof val === 'string' ? safelyParseValue(val) : val));
  } else if (typeof assessmentValue === 'string') {
    // Parse JSON-encoded strings like "true", "42", "{...}", etc.
    targets[assessmentName] = safelyParseValue(assessmentValue);
  } else {
    // Preserve non-string primitives and objects (boolean, number, null, plain objects)
    targets[assessmentName] = assessmentValue;
  }
}

function processFeedbackAssessment(
  assessment: FeedbackAssessment,
  overallAssessments: RunEvaluationResultAssessment[],
  responseAssessmentsByName: Record<string, RunEvaluationResultAssessment[]>,
): void {
  const assessmentName = assessment.assessment_name;
  const evalResultAssessment = convertFeedbackAssessmentToRunEvalAssessment(assessment);

  if (assessmentName === KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT) {
    overallAssessments.push(evalResultAssessment);
  }
  if (!responseAssessmentsByName[assessmentName]) {
    responseAssessmentsByName[assessmentName] = [];
  }

  responseAssessmentsByName[assessmentName].push(evalResultAssessment);
}

const convertAssessmentV3Source = (assessment: Assessment): RunEvaluationResultAssessmentSource | undefined => {
  if (!assessment.source?.source_type) {
    return undefined;
  }
  const sourceType = assessment.source?.source_type;

  let runEvalSourceType: AssessmentType;
  if (sourceType === 'LLM_JUDGE') {
    runEvalSourceType = 'AI_JUDGE';
  } else {
    runEvalSourceType = sourceType as AssessmentType;
  }

  return {
    sourceType: runEvalSourceType,
    sourceId: assessment.source?.source_id || '',
    metadata: {},
  };
};

export const convertFeedbackAssessmentToRunEvalAssessment = (
  assessment: FeedbackAssessment,
): RunEvaluationResultAssessment => {
  const assessmentValue = assessment.feedback?.value;
  const isOverallAssessment = assessment.assessment_name === KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT;
  const source = convertAssessmentV3Source(assessment);
  const error = assessment.feedback?.error || assessment.error;
  return {
    name: assessment.assessment_name,
    timestamp: Date.parse(assessment.last_update_time || assessment.create_time) || 0,
    stringValue: typeof assessmentValue === 'string' ? assessmentValue : undefined,
    booleanValue: typeof assessmentValue === 'boolean' ? assessmentValue : undefined,
    numericValue: typeof assessmentValue === 'number' ? assessmentValue : undefined,
    errorCode: error?.error_code,
    errorMessage: error?.error_message,
    rationale: assessment.metadata?.[MLFLOW_ASSESSMENT_ROOT_CAUSE_RATIONALE] || assessment.rationale,
    source,
    rootCauseAssessment: isOverallAssessment
      ? {
          assessmentName: assessment.metadata?.[MLFLOW_ASSESSMENT_ROOT_CAUSE_ASSESSMENT] || '',
          suggestedActions: assessment.metadata?.[MLFLOW_ASSESSMENT_SUGGESTED_ACTION],
        }
      : undefined,
    metadata: assessment.metadata,
  };
};

// Name of the synthetic per-test "Result" assessment used by the regression-test
// view. Kept here so the data layer, the cell renderer, and the detail drawer
// agree on the single column name.
export const RESULT_ASSESSMENT_NAME = 'Result';

// `mlflow.runType` tag value for an @mlflow.test regression-test run. The table
// enters regression-test mode when the caller passes this run type.
export const REGRESSION_TEST_RUN_TYPE = 'test';

/**
 * Read an `mlflow.*` tag from a trace info, tolerating both the tracking-store
 * array-of-`{key, value}` shape and the trace-server record / `trace_metadata`
 * shapes.
 */
export const readTraceTag = (info: any, key: string): string | undefined => {
  const tags = info?.tags;
  if (Array.isArray(tags)) return tags.find((t: any) => t?.key === key)?.value;
  if (tags && typeof tags === 'object' && tags[key] != null) return String(tags[key]);
  const meta = info?.trace_metadata?.[key];
  return meta != null ? String(meta) : undefined;
};

export const convertTraceInfoV3ToRunEvalEntry = (
  traceInfo: ModelTraceInfoV3,
  options?: { synthesizeResult?: boolean },
): RunEvaluationTracesDataEntry => {
  const evaluationId = getRowIdFromTrace(traceInfo);

  // Prepare containers for our assessments.
  const overallAssessments: RunEvaluationResultAssessment[] = [];
  const responseAssessmentsByName: Record<string, RunEvaluationResultAssessment[]> = {};
  const targets: Record<string, any> = {};
  const issues: { id: string; name: string }[] = [];

  traceInfo.assessments?.forEach((assessment) => {
    const assessmentName = assessment.assessment_name;

    if (LIST_TRACES_IGNORE_ASSESSMENTS.includes(assessmentName) || isInternalAssessmentName(assessmentName)) {
      return;
    }

    if (assessment.valid === false) {
      return;
    }

    if (isExpectationAssessment(assessment)) {
      processExpectationAssessment(assessment, targets);
    } else if (isFeedbackAssessment(assessment)) {
      processFeedbackAssessment(assessment, overallAssessments, responseAssessmentsByName);
    } else if (isIssueReferenceAssessment(assessment)) {
      const issueName = assessment.issue.issue_name || assessmentName;
      // assessmentName is the issue_id
      issues.push({ id: assessmentName, name: issueName });
    }
  });

  // Synthesize a single "Result" assessment per trace (pass iff all assertions
  // pass), rendered as one pass-fail column. Gated behind `synthesizeResult`.
  if (options?.synthesizeResult) {
    const scorerResults = Object.entries(responseAssessmentsByName)
      .filter(([name]) => name !== KnownEvaluationResultAssessmentName.OVERALL_ASSESSMENT)
      // Count every assertion (a scorer name can carry multiple), so the N/M
      // header count matches the per-assertion hover-card breakdown.
      .flatMap(([, arr]) => arr)
      .filter(Boolean);
    if (scorerResults.length > 0) {
      const passedCount = scorerResults.filter((a) => {
        const value = getEvaluationResultAssessmentValue(a);
        return value === KnownEvaluationResultAssessmentStringValue.YES || value === true;
      }).length;
      responseAssessmentsByName[RESULT_ASSESSMENT_NAME] = [
        {
          name: RESULT_ASSESSMENT_NAME,
          // 'yes'/'no' so the column is treated as a pass-fail assessment.
          stringValue: passedCount === scorerResults.length ? 'yes' : 'no',
          rationale: `${passedCount}/${scorerResults.length} assertions passed`,
          source: scorerResults[0].source,
          timestamp: scorerResults[0].timestamp,
        },
      ];
    }
  }

  // trace server has input/output in request/response field, and mlflow tracking server has it in the metadata
  const rawInputs = getTraceInfoInputs(traceInfo);
  const rawOutputs = getTraceInfoOutputs(traceInfo);

  let inputsTitle = rawInputs;
  let inputs: Record<string, any> = {};
  let outputs: Record<string, any> = {};
  try {
    const parsedInputs: Record<string, any> | null = JSON.parse(rawInputs);
    inputs = parsedInputs ?? { request: rawInputs };
    if (parsedInputs !== null) {
      const messages = inputs['messages'];
      inputsTitle =
        getLlmMessagePreview(inputs, 'input') ??
        (Array.isArray(messages) && !isNil(messages[0]?.content)
          ? messages[messages.length - 1]?.content
          : (tryExtractUserMessageContent(inputs) ?? stringifyValue(inputs)));
    }
  } catch {
    inputs = {
      request: rawInputs,
    };
  }

  try {
    outputs = { response: JSON.parse(rawOutputs) };
  } catch {
    outputs = { response: rawOutputs };
  }
  return {
    evaluationId,
    requestId: traceInfo.client_request_id || evaluationId,
    inputsId: evaluationId,
    inputsTitle,
    inputs,
    outputs,
    targets,
    overallAssessments,
    responseAssessmentsByName,
    metrics: {},
    traceInfo,
    fullTraceId: createTraceV4LongIdentifier(traceInfo),
    issues: issues.length > 0 ? issues : undefined,
  };
};

export const applyTraceInfoV3ToEvalEntry = (
  evalResults: RunEvaluationTracesDataEntry[],
  options?: { synthesizeResult?: boolean },
): RunEvaluationTracesDataEntry[] => {
  if (!shouldUseTraceInfoV3(evalResults)) {
    return evalResults;
  }
  return evalResults.map((result) => {
    if (!result.traceInfo) {
      return result;
    }
    // Convert the single TraceInfo to a single RunEvaluationTracesDataEntry
    const converted = convertTraceInfoV3ToRunEvalEntry(result.traceInfo, options);
    // Merge the newly converted fields with the existing data
    return {
      ...result,
      ...converted,
    };
  });
};

export const isTraceExportable = (entry: RunEvaluationTracesDataEntry) => {
  let responseJson;
  try {
    responseJson = JSON.parse(entry.outputs['response']);
  } catch {
    if (!entry.outputs['response']) {
      return false;
    }
    // entry.outputs.response may already be parsed in case of external monitors
    // so try using it directly here.
    responseJson = entry.outputs['response'];
  }
  if (isNil(responseJson)) {
    return false;
  }

  const responseIsChatCompletion =
    (Array.isArray(responseJson['messages']) && !isNil(responseJson['messages']?.[0]?.['content'])) ||
    (Array.isArray(responseJson['choices']) && !isNil(responseJson['choices']?.[0]?.['message']?.['content']));

  return responseIsChatCompletion;
};

export function getRetrievedContextFromTrace(
  responseAssessmentsByName: Record<string, RunEvaluationResultAssessment[]>,
  trace: ModelTrace | undefined,
): RunEvaluationTracesRetrievalChunk[] | undefined {
  if (isNil(trace)) {
    return undefined;
  }
  let docUriKey = 'doc_uri';
  const tags = trace.info.tags as Record<string, string> | undefined;
  if (tags?.['retrievers']) {
    const retrieverInfos = safelyParseValue<{ doc_uri: string; chunk_id: string }[]>(tags['retrievers']);
    if (typeof retrieverInfos === 'object' && retrieverInfos.length > 0) {
      docUriKey = retrieverInfos[0].doc_uri;
    }
  }

  const retrievalSpans = trace.data.spans.filter(
    (span) =>
      getSpanAttribute(span.attributes, 'mlflow.spanType') &&
      safelyParseValue(getSpanAttribute(span.attributes, 'mlflow.spanType') as string) === ModelTraceSpanType.RETRIEVER,
  );
  if (retrievalSpans.length === 0) {
    return [];
  }

  // Return the last retrieval span chronologically since it is the one analyzed by our judges.
  const spanOutputs = getSpanAttribute(retrievalSpans.at(-1)?.attributes, 'mlflow.spanOutputs');
  if (!spanOutputs) {
    return [];
  }

  const outputs = safelyParseValue(spanOutputs) as RetrieverDocument[];
  if (!Array.isArray(outputs)) {
    return [];
  }

  const retrievalChunks = outputs.map((doc, index) => {
    return {
      docUrl: doc.metadata?.[docUriKey],
      content: doc.page_content,
      retrievalAssessmentsByName: getRetrievalAssessmentsByName(responseAssessmentsByName, index),
    };
  });

  return retrievalChunks;
}

const getRetrievalAssessmentsByName = (
  responseAssessmentsByName: Record<string, RunEvaluationResultAssessment[]>,
  chunkIndex: number,
): Record<string, RunEvaluationResultAssessment[]> => {
  const filteredResponseAssessmentsByName = Object.fromEntries(
    Object.entries(responseAssessmentsByName)
      .map(([key, assessments]) => [
        key,
        assessments.filter((assessment) => Number(assessment?.metadata?.[MLFLOW_SPAN_OUTPUT_KEY]) === chunkIndex),
      ])
      .filter(([key, filteredAssessments]) => filteredAssessments.length > 0),
  );

  return filteredResponseAssessmentsByName;
};

const OTEL_ANY_VALUE_KEYS = [
  'string_value',
  'bool_value',
  'int_value',
  'double_value',
  'bytes_value',
  'array_value',
  'kvlist_value',
] as const;

/**
 * Check whether a value looks like an OTLP AnyValue (typed attribute value
 * returned by OTLP-based endpoints such as V3 traces/get and V4 batchGet).
 */
export const isOtelAnyValue = (value: unknown): value is ModelTraceOtelAnyValue =>
  typeof value === 'object' &&
  value !== null &&
  !Array.isArray(value) &&
  // an empty object is how OTLP represents null, so it is a valid AnyValue
  (Object.keys(value).length === 0 || OTEL_ANY_VALUE_KEYS.some((key) => key in value));

/**
 * Decode an OTLP AnyValue into a plain JS value. Complex values (dicts and
 * lists, e.g. `mlflow.spanInputs` / `mlflow.spanOutputs`) arrive as nested
 * `kvlist_value` / `array_value` structures and are decoded recursively.
 * An unset value (e.g. a kvlist entry for a null field) decodes to null.
 */
export const decodeOtelAnyValue = (value: ModelTraceOtelAnyValue | undefined | null): any => {
  if (isNil(value)) {
    return null;
  }
  if (!isNil(value.string_value)) {
    return value.string_value;
  }
  if (!isNil(value.bool_value)) {
    return value.bool_value;
  }
  if (!isNil(value.int_value)) {
    if (typeof value.int_value !== 'string') {
      return value.int_value;
    }
    // int64 values may be serialized as strings in proto3 JSON; keep the string
    // when the value cannot be represented exactly as a JS number
    const parsed = Number(value.int_value);
    return Number.isSafeInteger(parsed) ? parsed : value.int_value;
  }
  if (!isNil(value.double_value)) {
    return value.double_value;
  }
  if (!isNil(value.bytes_value)) {
    return value.bytes_value;
  }
  if (value.array_value) {
    return (value.array_value.values ?? []).map(decodeOtelAnyValue);
  }
  if (value.kvlist_value) {
    return Object.fromEntries((value.kvlist_value.values ?? []).map((kv) => [kv.key, decodeOtelAnyValue(kv.value)]));
  }
  return null;
};

/**
 * Extract an attribute value from span attributes.
 * V3 traces have flat objects: { 'mlflow.spanInputs': '{"x": 10}' }
 * V4 traces have arrays: [{ key: 'mlflow.spanInputs', value: { string_value: '{"x":10}' } }]
 */
export const getSpanAttribute = (attributes: ModelTraceSpan['attributes'], attributeKey: string): any => {
  if (!attributes) {
    return undefined;
  }

  // V3: attributes is a flat object
  if (!Array.isArray(attributes)) {
    return attributes[attributeKey];
  }

  // V4: attributes is an array - find the matching key
  const attribute = attributes.find((attr) => attr.key === attributeKey);
  if (!attribute?.value) {
    return undefined;
  }

  // V4 values are typed OTLP AnyValues - decode into a plain JS value
  return decodeOtelAnyValue(attribute.value);
};

/**
 * V4 UC traces: trace:/catalog_name.schema_name/trace_id
 * V3 traces or others: trace_id as-is
 * Both V3 and V4 traces have the same traceInfo schema; what's different is the trace location
 */
export const formatTraceId = (traceInfo: ModelTraceInfoV3 | undefined, fallbackId?: string): string => {
  const traceId = traceInfo?.trace_id || fallbackId;

  // Check if this is a V4 UC schema trace
  // TODO: Support other trace locations
  if (traceInfo && doesTraceSupportV4API(traceInfo)) {
    return createTraceV4LongIdentifier(traceInfo);
  }

  return traceId || '';
};
