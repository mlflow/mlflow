import invariant from 'invariant';
import { first, isString } from 'lodash';

import type {
  ModelTrace,
  ModelTraceSpan,
  Assessment,
  Expectation,
  Feedback,
  ModelTraceInfoV3,
  ModelTraceLocation,
  ModelTraceSearchLocation,
  ModelTraceSpanV3,
} from './ModelTrace.types';
import { fetchAPI, getAjaxUrl } from './ModelTraceExplorer.request.utils';
import { encodeAssessmentIdPathSegment } from '../utils/encodeAssessmentIdPathSegment';
import { createTraceResponseParser, TraceResponseWorkerLostError } from './traceResponseParser';
import type { TraceResponseParseOptions } from './traceResponseParsing';
import {
  createTraceV4SerializedLocation,
  parseTraceV4SerializedLocation,
  parseV4TraceId,
} from './ModelTraceExplorer.utils';

let traceResponseParser: ReturnType<typeof createTraceResponseParser> | undefined;
const fetchTraceJSON = (url: string, signal?: AbortSignal, options?: TraceResponseParseOptions) => {
  // Bulk consumers need raw payload strings and should not queue behind the drawer worker.
  if (!options?.compactPayloads) return fetchAPI(url, 'GET', undefined, signal);
  if (!traceResponseParser) {
    traceResponseParser = createTraceResponseParser();
    window.addEventListener(
      'pagehide',
      () => {
        traceResponseParser?.dispose();
        traceResponseParser = undefined;
      },
      { once: true },
    );
  }
  const parser = traceResponseParser;
  return fetchAPI(url, 'GET', undefined, signal, (response) => parser.parse(response, signal, options)).catch(
    (error) => {
      if (error instanceof TraceResponseWorkerLostError && !signal?.aborted) {
        return fetchAPI(url, 'GET', undefined, signal);
      }
      throw error;
    },
  );
};

export const deleteAssessment = async ({ traceId, assessmentId }: { traceId: string; assessmentId: string }) =>
  fetchAPI(
    getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}/assessments/${encodeAssessmentIdPathSegment(assessmentId)}`),
    'DELETE',
  );

// these fields are set by the server on create
export type CreateAssessmentPayload = {
  assessment: Omit<Assessment, 'assessment_id' | 'create_time' | 'last_update_time'>;
};

export type CreateAssessmentV3Response = {
  assessment: Assessment;
};

export const createAssessment = ({
  payload,
}: {
  payload: CreateAssessmentPayload;
}): Promise<CreateAssessmentV3Response> =>
  fetchAPI(getAjaxUrl(`ajax-api/3.0/mlflow/traces/${payload.assessment.trace_id}/assessments`), 'POST', payload);

export const fetchTraceInfoV3 = ({ traceId }: { traceId: string }) =>
  fetchAPI(getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}`));

export type FetchTraceInfoV3Response = {
  trace?: {
    trace_info?: ModelTrace['info'];
  };
};

// V4 trace-info response: the trace info is returned at the response root.
export type GetTraceInfoV4Response = ModelTraceInfoV3;

// Either the V3-wrapped or V4-root trace-info response, as returned by the
// trace-info query which dispatches between the two APIs at runtime.
export type ModelTraceInfoQueryResponse = FetchTraceInfoV3Response | GetTraceInfoV4Response;

export const fetchBatchTraceInfosV3 = async ({
  traceIds,
}: {
  traceIds: string[];
}): Promise<{ trace_infos: ModelTraceInfoV3[] }> =>
  fetchAPI(getAjaxUrl('ajax-api/3.0/mlflow/traces/batchGetInfos'), 'POST', { trace_ids: traceIds });

export type UpdateAssessmentPayload = {
  // we only support updating these fields
  assessment: {
    feedback?: Feedback;
    expectation?: Expectation;
    rationale?: string;
    metadata?: Record<string, string>;
    assessment_name?: string;
  };
  // comma-separated list of fields to update
  update_mask: string;
};

export type UpdateAssessmentV3Response = {
  assessment: Assessment;
};

export const updateAssessment = async ({
  traceId,
  assessmentId,
  payload,
}: {
  traceId: string;
  assessmentId: string;
  payload: UpdateAssessmentPayload;
}) =>
  fetchAPI(
    getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}/assessments/${encodeAssessmentIdPathSegment(assessmentId)}`),
    'PATCH',
    payload,
  );

export type CreateAssessmentV4Response = Assessment;

/**
 * Creates an assessment for a trace using the V4 API.
 *
 * @param payload - The assessment data to create
 * @param traceLocation - Location descriptor for the trace. Can be either:
 *   - A ModelTraceLocation object
 *   - A string in one of these formats:
 *     - Experiment location: experiment ID
 *     - UC Schema location: catalog.schema
 * @param sqlWarehouseId - Optional SQL warehouse ID
 */
const createAssessmentV4 = ({
  // prettier-ignore
  payload: {
    assessment,
  },
  traceLocation,
}: {
  payload: CreateAssessmentPayload;
  traceLocation?: ModelTraceLocation | string;
}): Promise<CreateAssessmentV4Response> => {
  invariant(traceLocation, 'Trace location is required for creating assessment via V4 API');
  const serializedLocation = isString(traceLocation) ? traceLocation : createTraceV4SerializedLocation(traceLocation);
  invariant(serializedLocation, 'Trace location could not be resolved');

  const requestBody: Record<string, any> = assessment;

  const queryParams = new URLSearchParams();
  const endpointPath = getAjaxUrl(
    `ajax-api/4.0/mlflow/traces/${serializedLocation}/${assessment.trace_id}/assessments`,
  );
  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;

  return fetchAPI(urlWithParams, 'POST', requestBody);
};

export type UpdateAssessmentV4Response = Assessment;

/**
 * Updates an existing assessment using the V4 API.
 *
 * @param traceId - The ID of the trace containing the assessment
 * @param assessmentId - The ID of the assessment to update
 * @param payload - The assessment fields to update and update mask
 * @param traceLocation - Location descriptor for the trace. Can be either:
 *   - A ModelTraceLocation object
 *   - A string in one of these formats:
 *     - Experiment location: experiment ID
 *     - UC Schema location: catalog.schema
 * @param sqlWarehouseId - Optional SQL warehouse ID
 */
const updateAssessmentV4 = async ({
  traceId,
  assessmentId,
  payload,
  traceLocation,
}: {
  traceId: string;
  assessmentId: string;
  payload: UpdateAssessmentPayload;
  traceLocation?: ModelTraceLocation | string;
}) => {
  const { assessment, update_mask } = payload;
  invariant(traceLocation, 'Trace location is required for updating assessment via V4 API');
  const serializedLocation = isString(traceLocation) ? traceLocation : createTraceV4SerializedLocation(traceLocation);
  invariant(serializedLocation, 'Trace location could not be resolved');

  const queryParams = new URLSearchParams();
  queryParams.append('update_mask', update_mask);
  const endpointPath = getAjaxUrl(
    `ajax-api/4.0/mlflow/traces/${serializedLocation}/${traceId}/assessments/${encodeAssessmentIdPathSegment(assessmentId)}`,
  );
  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;
  return fetchAPI(urlWithParams, 'PATCH', assessment);
};

/**
 * Deletes an assessment using the V4 API.
 *
 * @param traceId - The ID of the trace containing the assessment
 * @param assessmentId - The ID of the assessment to delete
 * @param traceLocation - Location descriptor for the trace. Can be either:
 *   - A ModelTraceLocation object
 *   - A string in one of these formats:
 *     - Experiment location: experiment ID
 *     - UC Schema location: catalog.schema
 * @param sqlWarehouseId - Optional SQL warehouse ID
 */
const deleteAssessmentV4 = async ({
  traceId,
  sqlWarehouseId,
  assessmentId,
  traceLocation,
}: {
  traceId: string;
  sqlWarehouseId?: string;
  assessmentId: string;
  traceLocation: ModelTraceLocation | string;
}) => {
  const queryParams = new URLSearchParams();
  invariant(traceLocation, 'Trace location is required for deleting assessment via V4 API');
  const serializedLocation = isString(traceLocation) ? traceLocation : createTraceV4SerializedLocation(traceLocation);
  invariant(serializedLocation, 'Trace location could not be resolved');
  const endpointPath = getAjaxUrl(
    `ajax-api/4.0/mlflow/traces/${serializedLocation}/${traceId}/assessments/${encodeAssessmentIdPathSegment(assessmentId)}`,
  );
  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;
  return fetchAPI(urlWithParams, 'DELETE');
};

export const searchTracesV4 = async ({
  signal,
  orderBy,
  locations,
  filter,
  pageSize,
}: {
  signal?: AbortSignal;
  orderBy?: string[];
  filter?: string;
  locations?: ModelTraceSearchLocation[];
  pageSize?: number;
}) => {
  const payload = {
    locations,
    filter,
    max_results: pageSize ?? 1000,
    order_by: orderBy,
  } satisfies Record<string, any>;
  const queryResponse = await fetchAPI(getAjaxUrl('ajax-api/4.0/mlflow/traces/search'), 'POST', payload, signal);

  const json = queryResponse as { trace_infos: ModelTraceInfoV3[]; next_page_token?: string };

  return json?.trace_infos ?? [];
};

export const getBatchTracesV4 = async ({
  traceIds,
  traceLocation,
  signal,
  compactPayloads,
}: {
  /**
   * List of trace IDs to fetch.
   */
  traceIds: string[];
  /**
   * Location descriptor of the traces. All provided trace ID must correspond to and share the same location.
   */
  traceLocation: ModelTraceLocation | string;
  signal?: AbortSignal;
  compactPayloads?: boolean;
}) => {
  const locationString = isString(traceLocation) ? traceLocation : createTraceV4SerializedLocation(traceLocation);

  const endpointPath = getAjaxUrl(`ajax-api/4.0/mlflow/traces/${locationString}/batchGet`);

  const queryParams = new URLSearchParams();
  for (const traceId of traceIds) {
    queryParams.append('trace_ids', traceId);
  }

  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;

  const data: {
    traces: {
      trace_info: ModelTraceInfoV3;
      spans: ModelTraceSpanV3[];
    }[];
  } = await fetchTraceJSON(urlWithParams, signal, { compactPayloads });

  return data;
};

/**
 * Traces API: get a single trace (info + spans) with optional partial support. Only supported
 * by OSS SQLAlchemyStore now.
 */
export const getExperimentTraceV3 = ({
  traceId,
  signal,
  compactPayloads,
}: {
  traceId: string;
  signal?: AbortSignal;
  compactPayloads?: boolean;
}) => {
  const endpointPath = getAjaxUrl(`ajax-api/3.0/mlflow/traces/get`);

  const queryParams = new URLSearchParams();
  queryParams.append('trace_id', traceId);
  queryParams.append('allow_partial', 'true');
  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;

  return fetchTraceJSON(urlWithParams, signal, { compactPayloads });
};

/**
 * Fetch function for V4 traces.
 * TraceV3 is the same format for V4 traces
 */
const getTraceV4 = async (
  traceInput: Partial<ModelTraceInfoV3> | string,
  sqlWarehouseId?: string,
  signal?: AbortSignal,
  options?: TraceResponseParseOptions,
): Promise<{
  info: ModelTraceInfoV3;
  data: {
    spans: ModelTraceSpan[];
  };
}> => {
  let traceId: string;
  let traceLocation: ModelTraceLocation;

  if (typeof traceInput === 'string') {
    const parsed = parseV4TraceId(traceInput);
    invariant(parsed?.trace_id, 'Could not parse trace ID from serialized trace identifier');
    invariant(parsed?.trace_location, 'Could not parse trace location from serialized trace identifier');
    traceId = parsed.trace_id;
    traceLocation = parseTraceV4SerializedLocation(parsed.trace_location);
  } else {
    invariant(traceInput.trace_id, 'Trace ID is required');
    invariant(traceInput.trace_location, 'Trace location is required');

    traceId = traceInput.trace_id;
    traceLocation = traceInput.trace_location;
  }

  const traceResponse = await getBatchTracesV4({
    traceIds: [traceId],
    traceLocation: traceLocation,
    signal,
    compactPayloads: options?.compactPayloads,
  });

  const trace = first(
    // Convert response to the commonly used format
    traceResponse.traces.map((trace) => ({
      info: trace.trace_info,
      data: { spans: trace.spans },
    })),
  );

  invariant(trace, 'No trace found in response');
  return trace;
};

// prettier-ignore
export const getTraceInfoV4 = ({
  traceId,
  traceLocation,
}: {
  traceId: string;
  traceLocation: ModelTraceLocation | string;
}) => {
  const serializedLocation = isString(traceLocation) ? traceLocation : createTraceV4SerializedLocation(traceLocation);
  const endpointPath = getAjaxUrl(`ajax-api/4.0/mlflow/traces/${serializedLocation}/${traceId}/info`);
  const queryParams = new URLSearchParams();

  const urlWithParams = `${endpointPath}?${queryParams.toString()}`;

  return fetchAPI(urlWithParams);
};

export const setTraceTagV4 = async ({
  traceLocation,
  tag,
  traceId,
}: {
  traceLocation: ModelTraceLocation;
  tag: { key: string; value: string };
  traceId: string;
}) => {
  const serializedTraceLocation = createTraceV4SerializedLocation(traceLocation);
  const endpointPath = getAjaxUrl(`ajax-api/4.0/mlflow/traces/${serializedTraceLocation}/${traceId}/tags`);
  const searchParams = new URLSearchParams();
  const queryString = searchParams.toString();
  const uri = `${endpointPath}?${queryString}`;
  return fetchAPI(uri, 'PATCH', tag);
};

export const deleteTraceTagV4 = async ({
  tagKey,
  traceId,
  traceLocation,
}: {
  tagKey: string;
  traceId: string;
  traceLocation: ModelTraceLocation;
}) => {
  const serializedTraceLocation = createTraceV4SerializedLocation(traceLocation);
  const endpointPath = getAjaxUrl(
    `ajax-api/4.0/mlflow/traces/${serializedTraceLocation}/${traceId}/tags/${encodeURIComponent(tagKey)}`,
  );
  const searchParams = new URLSearchParams();
  const queryString = searchParams.toString();
  const uri = `${endpointPath}?${queryString}`;
  return fetchAPI(uri, 'DELETE');
};

export const setTraceTagV3 = async ({ tag, traceId }: { tag: { key: string; value: string }; traceId: string }) => {
  const endpointPath = getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}/tags`);
  return fetchAPI(endpointPath, 'PATCH', tag);
};

export const getTraceV3Data = (traceId: string, signal?: AbortSignal, options?: TraceResponseParseOptions) => {
  const endpointPath = getAjaxUrl(`ajax-api/3.0/mlflow/get-trace-artifact`);
  const searchParams = new URLSearchParams();
  searchParams.append('request_id', traceId);
  const queryString = searchParams.toString();
  const uri = `${endpointPath}?${queryString}`;
  return fetchTraceJSON(uri, signal, options);
};

export const getTraceSpanOutline = async (traceId: string, signal?: AbortSignal): Promise<ModelTraceSpanV3[]> => {
  const endpointPath = getAjaxUrl('ajax-api/3.0/mlflow/get-trace-artifact');
  const params = new URLSearchParams({ request_id: traceId, span_projection: 'outline' });
  const response = await fetchAPI(`${endpointPath}?${params}`, 'GET', undefined, signal);
  return response.span_outline ?? [];
};

export const getTraceSpanContent = async (
  traceId: string,
  spanIds: string[],
  signal: AbortSignal,
): Promise<ModelTraceSpan[]> => {
  const endpointPath = getAjaxUrl('ajax-api/3.0/mlflow/get-trace-artifact');
  const params = new URLSearchParams({ request_id: traceId, span_projection: 'content' });
  spanIds.forEach((spanId) => params.append('span_id', spanId));
  const response = await fetchTraceJSON(`${endpointPath}?${params}`, signal, { compactPayloads: true });
  return response.spans ?? [];
};

export const getTraceV3Info = (traceId: string, signal?: AbortSignal) => {
  const endpointPath = getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}`);
  return fetchAPI(endpointPath, 'GET', undefined, signal);
};

/**
 * Combines two requests (info and data) into a single response to get the full trace.
 */
export const getTraceV3 = async (traceId: string, signal?: AbortSignal, options?: TraceResponseParseOptions) => {
  const [traceInfoResponse, traceDataResponse] = await Promise.all([
    getTraceV3Info(traceId, signal),
    getTraceV3Data(traceId, signal, options),
  ]);
  const traceInfo = traceInfoResponse?.trace?.trace_info;
  return {
    info: traceInfo,
    data: traceDataResponse,
  };
};

export const deleteTraceTagV3 = async ({ tagKey, traceId }: { tagKey: string; traceId: string }) => {
  const endpointPath = getAjaxUrl(`ajax-api/3.0/mlflow/traces/${traceId}/tags`);
  const searchParams = new URLSearchParams();

  searchParams.append('key', tagKey);

  const queryString = searchParams.toString();
  const uri = `${endpointPath}?${queryString}`;
  return fetchAPI(uri, 'DELETE');
};

/**
 * Service containing methods for interacting with the V4 traces API.
 */
export const TracesServiceV4 = {
  searchTracesV4,
  getBatchTracesV4,
  getTraceV4,
  getTraceInfoV4,
  createAssessmentV4,
  updateAssessmentV4,
  deleteAssessmentV4,
  // END-EDGE
  setTraceTagV4,
  deleteTraceTagV4,
};

/**
 * Service containing methods for interacting with the V3 traces API.
 */
export const TracesServiceV3 = {
  setTraceTagV3,
  deleteTraceTagV3,
  getTraceV3Info,
  getTraceV3Data,
  getTraceV3,
};
