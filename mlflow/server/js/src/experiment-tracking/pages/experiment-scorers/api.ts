import { fetchAPI, fetchOrFail, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { catchNetworkErrorIfExists } from '../../utils/NetworkUtils';
import type { FeedbackAssessment } from '@databricks/web-shared/model-trace-explorer';
import type { TrackingJobQueryResult } from '../../../common/hooks/useGetTrackingServerJobStatus';
import type { EvaluateTracesParams, ScorerConfig } from './types';

export const SCORER_JOB_POLLING_INTERVAL = 1500;

export type ScorerJobResult = Record<
  string,
  { assessments: FeedbackAssessment[]; failures?: { error_code: string; error_message: string }[] }
>;

export const invokeScorer = ({
  experimentId,
  serializedScorer,
  traceIds,
  saveAssessment,
  registeredScorer,
}: Pick<EvaluateTracesParams, 'experimentId' | 'serializedScorer' | 'saveAssessment' | 'registeredScorer'> & {
  traceIds: string[];
}): Promise<{ jobs: { job_id: string }[] }> =>
  fetchAPI(getAjaxUrl('ajax-api/3.0/mlflow/scorer/invoke'), {
    method: 'POST',
    body: {
      experiment_id: experimentId,
      serialized_scorer: serializedScorer,
      trace_ids: traceIds,
      log_assessments: saveAssessment,
      scorer_name: registeredScorer?.name,
      scorer_version: registeredScorer?.version,
    },
  });

export const getScorerInvokeJob = (jobId: string): Promise<TrackingJobQueryResult<ScorerJobResult>> =>
  fetchAPI(getAjaxUrl(`ajax-api/3.0/jobs/${jobId}`));

/**
 * Type for the registerScorer API response
 * Matches the protobuf definition in mlflow/protos/service.proto (RegisterScorer.Response)
 */
export interface RegisterScorerResponse {
  version: number;
  scorer_id: string;
  experiment_id: string;
  name: string;
  serialized_scorer: string;
  creation_time: number;
}

/**
 * Type for individual scorer entity in listScorers API response
 * Matches the protobuf definition in mlflow/protos/service.proto (Scorer message)
 */
export interface MLflowScorer {
  experiment_id: number;
  scorer_name: string;
  scorer_version: number;
  serialized_scorer: string;
  creation_time: number;
  scorer_id: string;
  tags?: Record<string, string>;
}

/**
 * Type for the listScorers API response
 * Matches the protobuf definition in mlflow/protos/service.proto (ListScorers.Response)
 */
export interface ListScorersResponse {
  scorers: MLflowScorer[];
}

/**
 * Get scheduled scorers for an experiment
 */
export async function listScheduledScorers(
  experimentId: string,
  paginationParams?: { page_size?: number; page_token?: string },
) {
  const params = new URLSearchParams();
  params.append('experiment_id', experimentId);
  return fetchOrFail(getAjaxUrl(`ajax-api/3.0/mlflow/scorers/list?${params.toString()}`))
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists) as Promise<ListScorersResponse>;
}

export async function getRegisteredScorer(experimentId: string, name: string, version: number) {
  const params = new URLSearchParams({ experiment_id: experimentId, name, version: String(version) });
  return fetchOrFail(getAjaxUrl(`ajax-api/3.0/mlflow/scorers/get?${params.toString()}`))
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists) as Promise<{ scorer: MLflowScorer }>;
}

export async function listRegisteredScorerVersions(experimentId: string, name: string) {
  const params = new URLSearchParams({ experiment_id: experimentId, name });
  return fetchOrFail(getAjaxUrl(`ajax-api/3.0/mlflow/scorers/versions?${params.toString()}`))
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists) as Promise<{ scorers?: MLflowScorer[] }>;
}

export function updateScorerTags(
  experimentId: string,
  name: string,
  tags: Record<string, string>,
  deleteKeys: string[],
) {
  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/update-tags'), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ experiment_id: experimentId, name, tags, delete_keys: deleteKeys }),
  }).catch(catchNetworkErrorIfExists);
}

/**
 * Update scheduled scorers for an experiment
 */
export async function updateScheduledScorers(
  experimentId: string,
  scheduledScorers: {
    scorers: ScorerConfig[];
  },
  updateMask: string = 'scheduled_scorers.scorers',
) {
  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/update'), {
    method: 'PATCH',
    body: JSON.stringify({
      experiment_id: experimentId,
      scheduled_scorers: scheduledScorers,
      update_mask: updateMask,
    }),
  })
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}

/**
 * Create scheduled scorers for an experiment
 */
export async function createScheduledScorers(
  experimentId: string,
  scheduledScorers: {
    scorers: ScorerConfig[];
  },
) {
  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/create'), {
    method: 'POST',
    body: JSON.stringify({
      experiment_id: experimentId,
      scheduled_scorers: scheduledScorers,
    }),
  })
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}

/**
 * Register a single scorer for an experiment
 */
export async function registerScorer(experimentId: string, scorer: ScorerConfig): Promise<RegisterScorerResponse> {
  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/register'), {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      experiment_id: experimentId,
      name: scorer.name,
      serialized_scorer: scorer.serialized_scorer,
    }),
  })
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}

/**
 * Delete scheduled scorers for an experiment
 */
export async function deleteScheduledScorers(experimentId: string, scorerNames?: string[]) {
  const body: any = {
    experiment_id: experimentId,
  };

  // Add scorer name if provided to delete a specific scorer
  if (scorerNames && (scorerNames?.length ?? 0) > 0) {
    // Backend expects 'name' parameter for the scorer name
    body.name = scorerNames?.[0];
  }

  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/delete'), {
    method: 'DELETE',
    body: JSON.stringify(body),
  })
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}

/**
 * Type for online scoring config
 */
export interface OnlineScoringConfig {
  sample_rate: number;
  filter_string?: string;
  scorer_id?: string;
  online_scoring_config_id?: string;
  experiment_id?: string;
}

/**
 * Get online scoring configurations for a list of scorer IDs
 */
export async function getOnlineScoringConfigs(scorerIds: string[]): Promise<{ configs: OnlineScoringConfig[] }> {
  const params = new URLSearchParams();
  scorerIds.forEach((id) => params.append('scorer_ids', id));
  return fetchOrFail(getAjaxUrl(`ajax-api/3.0/mlflow/scorers/online-configs?${params.toString()}`))
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}

/**
 * Update online scoring configuration for a scorer
 * This sets the sample_rate and filter_string for automatic trace evaluation
 */
export async function updateOnlineScoringConfig(
  experimentId: string,
  scorerName: string,
  sampleRate: number,
  filterString?: string,
): Promise<{ config: OnlineScoringConfig }> {
  return fetchOrFail(getAjaxUrl('ajax-api/3.0/mlflow/scorers/online-config'), {
    method: 'PUT',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      experiment_id: experimentId,
      name: scorerName,
      sample_rate: sampleRate,
      filter_string: filterString || null,
    }),
  })
    .then((res) => res.json())
    .catch(catchNetworkErrorIfExists);
}
