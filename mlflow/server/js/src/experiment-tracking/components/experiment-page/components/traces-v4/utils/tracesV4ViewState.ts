import type { TracesTableViewState } from '@databricks/web-shared/traces-table';

interface TracesV4ViewStateInput {
  error: unknown;
  hasRows: boolean;
  isResultsPending: boolean;
  isEmptyPageBeyondFirst: boolean;
  /** Empty with no search or filter applied. */
  hasNoTraces: boolean;
  hasNoSearchResults: boolean;
}

/** In order of precedence: a first-load error, then end-of-results, then the two empty states, else the table. */
export const getTracesV4ViewState = ({
  error,
  hasRows,
  isResultsPending,
  isEmptyPageBeyondFirst,
  hasNoTraces,
  hasNoSearchResults,
}: TracesV4ViewStateInput): { viewState: TracesTableViewState; showErrorAlert: boolean } => {
  const showErrorAlert = Boolean(error) && hasRows; // refetch failed but prior rows remain
  // A fetch in flight (first load OR a reload — keepPreviousData keeps isLoading false on reload)
  // renders the skeleton, so error/empty branches wait until the fetch settles.
  const showFirstLoadError = Boolean(error) && !hasRows && !isResultsPending;
  const viewState: TracesTableViewState = showFirstLoadError
    ? 'error'
    : isEmptyPageBeyondFirst
      ? 'no-more-results'
      : hasNoTraces
        ? 'empty'
        : hasNoSearchResults
          ? 'no-results'
          : 'ready';
  return { viewState, showErrorAlert };
};
