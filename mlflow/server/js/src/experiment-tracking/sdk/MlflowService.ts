/**
 * NOTE: this code file was automatically migrated to TypeScript using ts-migrate and
 * may contain multiple `any` type annotations and `@ts-expect-error` directives.
 * If possible, please improve types while making changes to this file. If the type
 * annotations are already looking good, please remove this comment.
 */

/**
 * DO NOT EDIT!!!
 *
 * @NOTE(dli) 12-21-2016
 *   This file is generated. For now, it is a snapshot of the proto services as of
 *   Aug 1, 2018 3:42:41 PM. We will update the generation pipeline to actually
 *   place these generated objects in the correct location shortly.
 */
import type { ModelTraceInfo, ModelTraceData } from '@databricks/web-shared/model-trace-explorer';
import { type ParsedQs, stringify as queryStringStringify } from 'qs';
import { ErrorWrapper } from '../../common/utils/ErrorWrapper';
import { encodeLoggedModelIdPathSegment } from '@databricks/web-shared/utils/encodeLoggedModelIdPathSegment';
import {
  defaultResponseParser,
  deleteJson,
  fetchEndpoint,
  getAjaxUrl,
  getJson,
  HTTPMethods,
  patchJson,
  postJson,
} from '../../common/utils/FetchUtils';
import type { LoggedModelProto, RunInfoEntity } from '../types';
import {
  transformGetExperimentResponse,
  transformGetRunResponse,
  transformSearchExperimentsResponse,
  transformSearchRunsResponse,
} from './FieldNameTransformers';

type CreateRunApiRequest = {
  experiment_id: string;
  start_time?: number;
  tags?: any;
  run_name?: string;
};

type GetCredentialsForLoggedModelArtifactReadResult = {
  credentials: {
    credential_info: {
      type: string;
      signed_uri: string;
      path: string;
      headers?: Record<string, string> | { name: string; value: string }[];
    };
  }[];
};

export type MultipartUploadCredential = {
  url: string;
  part_number: number;
  headers?: Record<string, string>;
};

export type MultipartUploadPart = {
  part_number: number;
  etag?: string;
  url?: string;
};

const searchRunsPath = () => 'ajax-api/2.0/mlflow/runs/search';

const encodePathForRoute = (path: string) => path.split('/').map(encodeURIComponent).join('/');

const getMlflowArtifactsUrl = (action: string, path: string, artifactServiceBaseUrl?: string) => {
  const route = `${artifactServiceBaseUrl ? 'api' : 'ajax-api'}/2.0/mlflow-artifacts/${action}/${encodePathForRoute(
    path,
  )}`;
  return artifactServiceBaseUrl ? new URL(route, artifactServiceBaseUrl).toString() : route;
};

const getMlflowArtifactsRequest = (action: string, path: string, artifactServiceBaseUrl?: string) => {
  const relativeUrl = getMlflowArtifactsUrl(action, path, artifactServiceBaseUrl);
  if (new URL(relativeUrl, document.baseURI).origin !== window.location.origin) {
    // Artifact roots may be controlled by another user. Sending tracking credentials
    // is unsafe, while omitting them loses the artifact server's auth/workspace context.
    throw new ErrorWrapper(
      {
        error_code: 'PERMISSION_DENIED',
        message:
          'The MLflow UI cannot access an artifact server on a different origin. Configure a reverse proxy so the artifact server shares the MLflow UI origin.',
        external_artifact_service: true,
      },
      403,
    );
  }
  return { relativeUrl };
};

// eslint-disable-next-line @typescript-eslint/no-extraneous-class -- TODO(FEINF-4274)
export class MlflowService {
  /**
   * Create a mlflow experiment
   */
  static createExperiment = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/create', data });

  /**
   * Delete a mlflow experiment
   */
  static deleteExperiment = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/delete', data });

  static restoreExperiment = (data: { experiment_id: string }) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/restore', data });

  /**
   * Update a mlflow experiment
   */
  static updateExperiment = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/update', data });

  /**
   * Search mlflow experiments
   */
  static searchExperiments = (data: any) =>
    getJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/search', data }).then(transformSearchExperimentsResponse);

  /**
   * Get mlflow experiment
   */
  static getExperiment = (data: any) =>
    getJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/get', data }).then(transformGetExperimentResponse);

  /**
   * Get mlflow experiment by name
   */
  static getExperimentByName = (data: any) =>
    getJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/get-by-name', data }).then(transformGetExperimentResponse);

  /**
   * Create a mlflow experiment run
   */
  static createRun = (data: CreateRunApiRequest) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/create', data }) as Promise<{
      run: { info: RunInfoEntity };
    }>;

  /**
   * Delete a mlflow experiment run
   */
  static deleteRun = (data: { run_id: string }) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/delete', data });

  /**
   * Create a presigned URL for downloading a run artifact directly from cloud storage.
   */
  static createPresignedDownloadUrl = (data: { run_id: string; path: string }) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/artifacts/presigned-download-url', data }) as Promise<{
      presigned_url?: string;
      headers?: Record<string, string>;
      file_size?: number;
    }>;

  static getModelVersionPresignedDownloadUrl = (data: { name: string; version: string; path: string }) =>
    getJson({ relativeUrl: 'model-versions/get-artifact', data: { ...data, presigned: 'true' } }) as Promise<{
      url?: string;
      headers?: Record<string, string>;
    }>;

  /**
   * Create a presigned URL for uploading directly to a run or logged-model artifact store.
   */
  static createPresignedUploadUrl = (data: { run_id?: string; model_id?: string; path: string }) =>
    postJson({
      relativeUrl: 'ajax-api/2.0/mlflow/artifacts/presigned-upload-url',
      data,
      retries: 0,
    }) as Promise<{
      presigned_url?: string;
      headers?: Record<string, string>;
    }>;

  /**
   * Create a presigned URL for downloading an artifact served through the mlflow-artifacts proxy.
   */
  static getMlflowArtifactsPresignedDownloadUrl = async (path: string, artifactServiceBaseUrl?: string) =>
    getJson(getMlflowArtifactsRequest('presigned', path, artifactServiceBaseUrl)) as Promise<{
      url?: string;
      headers?: Record<string, string>;
      file_size?: number;
    }>;

  static getMlflowArtifactsProxyUrl = (path: string, artifactServiceBaseUrl?: string) =>
    getAjaxUrl(getMlflowArtifactsRequest('artifacts', path, artifactServiceBaseUrl).relativeUrl);

  static uploadMlflowArtifact = async (path: string, body: BodyInit, artifactServiceBaseUrl?: string) =>
    fetchEndpoint({
      ...getMlflowArtifactsRequest('artifacts', path, artifactServiceBaseUrl),
      method: HTTPMethods.PUT,
      body,
      success: defaultResponseParser,
      retries: 0,
    });

  static createMlflowArtifactsMultipartUpload = async (
    artifactPath: string,
    data: { path: string; num_parts: number },
    artifactServiceBaseUrl?: string,
  ) =>
    postJson({
      ...getMlflowArtifactsRequest('mpu/create', artifactPath, artifactServiceBaseUrl),
      data,
      retries: 0,
    }) as Promise<{
      upload_id?: string;
      credentials?: MultipartUploadCredential[];
    }>;

  static completeMlflowArtifactsMultipartUpload = async (
    artifactPath: string,
    data: { path: string; upload_id?: string; parts: MultipartUploadPart[] },
    artifactServiceBaseUrl?: string,
  ) =>
    postJson({
      ...getMlflowArtifactsRequest('mpu/complete', artifactPath, artifactServiceBaseUrl),
      data,
      retries: 0,
    });

  static abortMlflowArtifactsMultipartUpload = async (
    artifactPath: string,
    data: { path: string; upload_id?: string },
    artifactServiceBaseUrl?: string,
  ) =>
    postJson({
      ...getMlflowArtifactsRequest('mpu/abort', artifactPath, artifactServiceBaseUrl),
      data,
      retries: 0,
    });

  /**
   * Search datasets used in experiments
   */
  static searchDatasets = (data: any) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/search-datasets', data });

  /**
   * Restore a mlflow experiment run
   */
  static restoreRun = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/restore', data });

  /**
   * Update a mlflow experiment run
   */
  static updateRun = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/update', data });

  /**
   * Log mlflow experiment run metric
   */
  static logMetric = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/log-metric', data });

  /**
   * Log mlflow experiment run parameter
   */
  static logParam = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/log-parameter', data });

  /**
   * Get mlflow experiment run
   */
  static getRun = (data: any) =>
    getJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/get', data }).then(transformGetRunResponse);

  /**
   * Search mlflow experiment runs
   */
  static searchRuns = (data: any) =>
    postJson({ relativeUrl: searchRunsPath(), data }).then(transformSearchRunsResponse);

  /**
   * List model artifacts
   */
  static listArtifacts = (data: any) => getJson({ relativeUrl: 'ajax-api/2.0/mlflow/artifacts/list', data });

  /**
   * List model artifacts for logged models
   */
  static listArtifactsLoggedModel = async ({ loggedModelId, path }: { loggedModelId: string; path: string }) =>
    getJson({
      relativeUrl: `ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}/artifacts/directories`,
      data: path ? { artifact_directory_path: path } : {},
    });

  static getLoggedModel = async (loggedModelId: string) =>
    getJson({
      relativeUrl: `ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}`,
    }) as Promise<{
      model: LoggedModelProto;
    }>;

  static getLoggedModelPresignedDownloadUrl = async ({
    loggedModelId,
    path,
  }: {
    loggedModelId: string;
    path: string;
  }) =>
    getJson({
      relativeUrl: `ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}/artifacts/files`,
      data: { artifact_file_path: path, presigned: 'true' },
    }) as Promise<{ url?: string; headers?: Record<string, string> }>;

  static getCredentialsForLoggedModelArtifactRead = async ({
    loggedModelId,
    path,
  }: {
    loggedModelId: string;
    path: string;
  }) =>
    postJson({
      relativeUrl: `ajax-api/2.0/mlflow/logged-models/${encodeLoggedModelIdPathSegment(loggedModelId)}/artifacts/credentials-for-download`,
      data: {
        paths: [path],
      },
    }) as Promise<GetCredentialsForLoggedModelArtifactReadResult>;

  /**
   * Get metric history
   */
  static getMetricHistory = (data: any) => getJson({ relativeUrl: 'ajax-api/2.0/mlflow/metrics/get-history', data });

  /**
   * Set mlflow experiment run tag
   */
  static setTag = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/set-tag', data });

  /**
   * Delete mlflow experiment run tag
   */
  static deleteTag = (data: any) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/delete-tag', data });

  /**
   * Set mlflow experiment tag
   */
  static setExperimentTag = (data: any) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/set-experiment-tag', data });

  /**
   * Delete mlflow experiment tag
   */
  static deleteExperimentTag = (data: any) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/experiments/delete-experiment-tag', data });

  /**
   * Create prompt engineering run
   */
  static createPromptLabRun = (data: {
    experiment_id: string;
    tags?: { key: string; value: string }[];
    prompt_template: string;
    prompt_parameters: { key: string; value: string }[];
    model_route: string;
    model_parameters: { key: string; value: string | number | undefined }[];
    model_output_parameters: { key: string; value: string | number }[];
    model_output: string;
  }) => postJson({ relativeUrl: 'ajax-api/2.0/mlflow/runs/create-promptlab-run', data });

  /**
   * Proxy post request to gateway server
   */
  static gatewayProxyPost = (data: { gateway_path: string; json_data: any }, error?: any) =>
    postJson({ relativeUrl: 'ajax-api/2.0/mlflow/gateway-proxy', data, error });

  /**
   * Proxy get request to gateway server
   */
  static gatewayProxyGet = (data: { gateway_path: string; json_data?: any }) =>
    getJson({ relativeUrl: 'ajax-api/2.0/mlflow/gateway-proxy', data });

  /**
   * Traces API: get traces list
   */
  static getExperimentTraces = (
    experimentIds: string[],
    orderBy: string,
    pageToken?: string,
    filterString = '',
    maxResults?: number,
  ) => {
    type GetExperimentTracesResponse = {
      traces?: ModelTraceInfo[];
      next_page_token?: string;
      prev_page_token?: string;
    };

    // usually we send array data via POST request, but since this
    // is a GET, we need to treat it specially. we use `qs` to
    // serialize the array into a query string which the backend
    // can handle. this is similar to the approach taken in the
    // GetMetricHistoryBulkInterval API.
    const queryString = queryStringStringify(
      {
        experiment_ids: experimentIds,
        order_by: orderBy,
        page_token: pageToken,
        max_results: maxResults,
        filter: filterString,
      },
      { arrayFormat: 'repeat' },
    );

    return fetchEndpoint({
      relativeUrl: `ajax-api/2.0/mlflow/traces?${queryString}`,
    }) as Promise<GetExperimentTracesResponse>;
  };

  static getExperimentTraceInfo = (requestId: string) => {
    type GetExperimentTraceInfoResponse = {
      trace_info?: ModelTraceInfo;
    };

    return getJson({
      relativeUrl: `ajax-api/2.0/mlflow/traces/${requestId}/info`,
    }) as Promise<GetExperimentTraceInfoResponse>;
  };

  static getExperimentTraceInfoV3 = (requestId: string) => {
    type GetExperimentTraceInfoV3Response = {
      trace?: {
        trace_info?: ModelTraceInfo;
      };
    };

    return getJson({
      relativeUrl: `ajax-api/3.0/mlflow/traces/${requestId}`,
    }) as Promise<GetExperimentTraceInfoV3Response>;
  };

  /**
   * Traces API: get credentials for data download
   */
  static getExperimentTraceData = <T = ModelTraceData>(traceRequestId: string) => {
    return getJson({
      relativeUrl: `ajax-api/2.0/mlflow/get-trace-artifact`,
      data: {
        request_id: traceRequestId,
      },
    }) as Promise<T>;
  };

  /**
   * Traces API: set trace tag
   */
  static setExperimentTraceTag = (traceRequestId: string, key: string, value: string) =>
    patchJson({
      relativeUrl: `ajax-api/2.0/mlflow/traces/${traceRequestId}/tags`,
      data: {
        key,
        value,
      },
    });

  /**
   * Traces API: set trace tag V3
   */
  static setExperimentTraceTagV3 = (traceRequestId: string, key: string, value: string) =>
    patchJson({
      relativeUrl: `ajax-api/3.0/mlflow/traces/${traceRequestId}/tags`,
      data: {
        key,
        value,
      },
    });

  /**
   * Traces API: delete trace tag V3
   */
  static deleteExperimentTraceTagV3 = (traceRequestId: string, key: string) =>
    deleteJson({
      relativeUrl: `ajax-api/3.0/mlflow/traces/${traceRequestId}/tags`,
      data: {
        key,
      },
    });

  /**
   * Traces API: delete trace tag
   */
  static deleteExperimentTraceTag = (traceRequestId: string, key: string) =>
    deleteJson({
      relativeUrl: `ajax-api/2.0/mlflow/traces/${traceRequestId}/tags`,
      data: {
        key,
      },
    });

  static deleteTracesV3 = (experimentId: string, traceRequestIds: string[]) =>
    postJson({
      relativeUrl: `ajax-api/3.0/mlflow/traces/delete-traces`,
      data: {
        experiment_id: experimentId,
        request_ids: traceRequestIds,
      },
    }) as Promise<{ traces_deleted: number }>;

  static deleteTraces = (experimentId: string, traceRequestIds: string[]) =>
    postJson({
      relativeUrl: `ajax-api/2.0/mlflow/traces/delete-traces`,
      data: {
        experiment_id: experimentId,
        request_ids: traceRequestIds,
      },
    }) as Promise<{ traces_deleted: number }>;
}
