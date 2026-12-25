import { describe, it, expect, jest } from '@jest/globals';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import React from 'react';

import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';

import { fetchAPI } from '../../../../common/utils/FetchUtils';
import { useAddItemsToReviewQueueMutation } from './useAddItemsToReviewQueueMutation';
import { LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY } from './useListReviewQueueItemsQuery';
import { LIST_REVIEW_QUEUES_QUERY_KEY } from './useListReviewQueuesQuery';
import { useRemoveItemsFromReviewQueueMutation } from './useRemoveItemsFromReviewQueueMutation';
import { useSetReviewQueueItemAssigneesMutation } from './useSetReviewQueueItemAssigneesMutation';
import { useUpdateReviewQueueMutation } from './useUpdateReviewQueueMutation';

jest.mock('../../../../common/utils/FetchUtils', () => ({
  fetchAPI: jest.fn(() => Promise.resolve({})),
  getAjaxUrl: (path: string) => path,
}));

// Renders the given mutation hook and fires it on click, against a real
// QueryClient whose invalidateQueries is spied on.
const renderMutation = (useMutationHook: () => { run: (p: { queue_id: string; item_ids: string[] }) => unknown }) => {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const spy = jest.spyOn(queryClient, 'invalidateQueries');
  const Probe = () => {
    const { run } = useMutationHook();
    return (
      <button type="button" onClick={() => run({ queue_id: 'rq-1', item_ids: ['tr-1'] })}>
        go
      </button>
    );
  };
  render(
    <QueryClientProvider client={queryClient}>
      <Probe />
    </QueryClientProvider>,
  );
  fireEvent.click(screen.getByText('go'));
  return spy;
};

describe('review-queue mutations', () => {
  it('refreshes item assignments after changing a queue’s reviewers', async () => {
    const spy = renderMutation(() => {
      const { updateReviewQueueAsync } = useUpdateReviewQueueMutation();
      return { run: ({ queue_id }) => updateReviewQueueAsync({ queue_id, users: ['alice'] }) };
    });
    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, 'rq-1']);
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUES_QUERY_KEY]);
    });
  });

  it('refreshes the queue after a failed bulk assignee update', async () => {
    jest.mocked(fetchAPI).mockRejectedValueOnce(new Error('Trace is no longer attached'));
    const spy = renderMutation(() => {
      const { mutate } = useSetReviewQueueItemAssigneesMutation();
      return { run: (params) => mutate({ ...params, assignees: ['alice'], operation: 'add' }) };
    });
    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith(
        expect.objectContaining({ queryKey: [LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, 'rq-1'] }),
      );
    });
  });

  it('add invalidates both the queue trace list and the queue list (per-trace membership)', async () => {
    const spy = renderMutation(() => {
      const { addItemsToReviewQueueAsync } = useAddItemsToReviewQueueMutation();
      return { run: addItemsToReviewQueueAsync };
    });
    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY]);
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUES_QUERY_KEY]);
    });
  });

  it('remove invalidates both the queue trace list and the queue list (per-trace membership)', async () => {
    const spy = renderMutation(() => {
      const { removeItemsFromReviewQueueAsync } = useRemoveItemsFromReviewQueueMutation();
      return { run: removeItemsFromReviewQueueAsync };
    });
    await waitFor(() => {
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY]);
      expect(spy).toHaveBeenCalledWith([LIST_REVIEW_QUEUES_QUERY_KEY]);
    });
  });
});
