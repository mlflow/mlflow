import { describe, expect, it } from '@jest/globals';
import { getTracesV4ViewState } from './tracesV4ViewState';

const settled = {
  error: undefined,
  hasRows: true,
  isResultsPending: false,
  isEmptyPageBeyondFirst: false,
  hasNoTraces: false,
  hasNoSearchResults: false,
};
const error = new Error('search failed');

describe('getTracesV4ViewState', () => {
  it.each([
    { name: 'the rows', input: settled, viewState: 'ready', showErrorAlert: false },
    {
      name: 'the rows with an error banner when a refetch fails',
      input: { ...settled, error },
      viewState: 'ready',
      showErrorAlert: true,
    },
    { name: 'the error on a first load that fails', input: { ...settled, error, hasRows: false }, viewState: 'error' },
    {
      name: 'the skeleton, not the error, while a fetch is still in flight',
      input: { ...settled, error, hasRows: false, isResultsPending: true },
      viewState: 'ready',
    },
    {
      name: 'the error over every empty state',
      input: {
        ...settled,
        error,
        hasRows: false,
        isEmptyPageBeyondFirst: true,
        hasNoTraces: true,
        hasNoSearchResults: true,
      },
      viewState: 'error',
    },
    {
      name: 'the end of the results over the empty states',
      input: { ...settled, hasRows: false, isEmptyPageBeyondFirst: true, hasNoTraces: true, hasNoSearchResults: true },
      viewState: 'no-more-results',
    },
    {
      name: 'the empty state over no search results',
      input: { ...settled, hasRows: false, hasNoTraces: true, hasNoSearchResults: true },
      viewState: 'empty',
    },
    {
      name: 'no search results',
      input: { ...settled, hasRows: false, hasNoSearchResults: true },
      viewState: 'no-results',
    },
  ])('shows $name', ({ input, viewState, showErrorAlert = false }) => {
    expect(getTracesV4ViewState(input)).toEqual({ viewState, showErrorAlert });
  });
});
