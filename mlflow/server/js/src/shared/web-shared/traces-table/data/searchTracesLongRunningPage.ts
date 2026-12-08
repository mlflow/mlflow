import { type LongRunningOperation, POLL_INTERVAL_MS, pollUntilDone, toPageResult } from './longRunningOperation';
import { fetchAPI, getAjaxUrl } from '../../model-trace-explorer/ModelTraceExplorer.request.utils';
import {
  buildSearchTracesPagePayload,
  type SearchTracesPageResponse,
  type TracesQueryIdentity,
} from './useTracesPageQuery';

/**
 * Initiate a long-running search. The request body is identical to the synchronous search — the
 * shared `buildSearchTracesPagePayload` keeps the two in lockstep, mirroring the backend contract
 * that `SearchTracesLongRunningRequest` and `SearchTracesRequest` carry the same parameters.
 */
const initiate = (
  identity: TracesQueryIdentity,
  pageToken: string | undefined,
  signal: AbortSignal | undefined,
): Promise<LongRunningOperation> =>
  fetchAPI(
    getAjaxUrl('ajax-api/4.0/mlflow/traces/search-long-running'),
    'POST',
    buildSearchTracesPagePayload(identity, pageToken),
    signal,
  ) as Promise<LongRunningOperation>;

const pollOperation = (name: string, signal: AbortSignal | undefined): Promise<LongRunningOperation> =>
  fetchAPI(
    getAjaxUrl(`ajax-api/4.0/mlflow/traces/search/operations/${name}`),
    'GET',
    undefined,
    signal,
  ) as Promise<LongRunningOperation>;

// Only caller-warehouse searches return a SQL statement ID that the cancel API accepts.
const SQL_STATEMENT_ID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const cancelOperation = (operationName: string): void => {
  if (!SQL_STATEMENT_ID_PATTERN.test(operationName)) {
    return;
  }
  void fetchAPI(getAjaxUrl(`ajax-api/2.0/sql/statements/${operationName}/cancel`), 'POST').catch(() => {});
};

const abortError = (): DOMException => new DOMException('Aborted', 'AbortError');

/** Keep a warehouse initiate request alive so its cancellable statement ID is not lost on abort. */
const initiateKeepingCancellableName = (
  identity: TracesQueryIdentity,
  pageToken: string | undefined,
  signal: AbortSignal | undefined,
): Promise<LongRunningOperation> => {
  if (!signal || !identity.sqlWarehouseId) {
    return initiate(identity, pageToken, signal);
  }
  const request = initiate(identity, pageToken, undefined);
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      reject(abortError());
      request.then(
        (operation) => {
          if (!operation.done && operation.name) {
            cancelOperation(operation.name);
          }
        },
        () => {},
      );
    };
    signal.addEventListener('abort', onAbort, { once: true });
    request.then(
      (operation) => {
        signal.removeEventListener('abort', onAbort);
        resolve(operation);
      },
      (error: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(error);
      },
    );
  });
};

/**
 * Fetch one page of traces via the async "search traces long running" API: initiate the search, then
 * poll the returned operation until it completes. Returns the same `{ trace_infos, next_page_token }`
 * shape as the synchronous search, so the token cache and numbered pagination are unaffected.
 *
 * Cancellation is driven by `signal` — React Query aborts it when the query is superseded (new search,
 * sort, page, or filter) or the component unmounts. That stops the poll loop and, for searches on the
 * caller's warehouse, requests cancellation of the server-side SQL statement.
 *
 * `pollIntervalMs` is injectable purely so tests can exercise multi-poll behavior without fake timers.
 */
export const fetchTracesLongRunningPage = async (
  identity: TracesQueryIdentity,
  pageToken: string | undefined,
  signal?: AbortSignal,
  pollIntervalMs: number = POLL_INTERVAL_MS,
): Promise<SearchTracesPageResponse> => {
  if (signal?.aborted) {
    throw abortError();
  }
  const initiated = await initiateKeepingCancellableName(identity, pageToken, signal);

  // The backend never completes on initiate today, but honor it defensively.
  if (initiated.done) {
    return toPageResult(initiated);
  }
  // A nameless operation means no OTEL tables resolved for the location — an empty result set.
  if (!initiated.name) {
    return { trace_infos: [], next_page_token: undefined };
  }

  const operationName = initiated.name;
  // The signal can abort after the initiate response settles but before this continuation runs.
  if (signal?.aborted) {
    cancelOperation(operationName);
    throw abortError();
  }
  const onAbort = () => cancelOperation(operationName);
  signal?.addEventListener('abort', onAbort, { once: true });
  try {
    return toPageResult(await pollUntilDone(pollOperation, operationName, signal, pollIntervalMs));
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
};
