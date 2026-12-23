import { fetchOrFail, getAjaxUrl } from '../../../common/utils/FetchUtils';
import { enrichErrorFromResponseBody } from './api';

export { formatJsonPreservingNumbers as formatReplayRequest } from '../../../shared/web-shared/model-trace-explorer/formatJsonPreservingNumbers';

export const prepareNativeReplay = (protocol: string, endpoint: string, payloadJson: string, sourceModel?: string) => {
  if (!endpoint) throw new Error('Select a model endpoint.');
  // Parsing here validates syntax only. The resulting JS object is never submitted.
  const parsed: unknown = JSON.parse(payloadJson);
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('The request body must be a JSON object.');
  }
  if ('model' in parsed && parsed.model !== sourceModel) {
    throw new Error('Choose the target model using the endpoint selector above the request.');
  }
  return {
    path: 'gateway/replay',
    body: { protocol, endpoint_name: endpoint, payload_json: payloadJson, source_model: sourceModel },
  };
};

export const runNativeReplay = async (
  protocol: string,
  endpoint: string,
  payloadJson: string,
  sourceModel?: string,
) => {
  const prepared = prepareNativeReplay(protocol, endpoint, payloadJson, sourceModel);
  try {
    const response = await fetchOrFail(getAjaxUrl(prepared.path), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(prepared.body),
    });
    return (await response.json()) as Record<string, any>;
  } catch (error) {
    throw await enrichErrorFromResponseBody(error);
  }
};
