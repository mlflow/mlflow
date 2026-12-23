import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';

import { fetchAPI, getAjaxUrl } from '../../../../common/utils/FetchUtils';
import { REVIEW_QUEUES_API_BASE } from './constants';
import { LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY } from './useListReviewQueueItemsQuery';

type SetReviewQueueItemAssigneesParams = {
  queue_id: string;
  assignees: string[];
} & ({ item_id: string } | { item_ids: string[]; operation: 'add' | 'remove' });

export const useSetReviewQueueItemAssigneesMutation = () => {
  const queryClient = useQueryClient();
  return useMutation<unknown, Error, SetReviewQueueItemAssigneesParams>({
    mutationFn: (params: SetReviewQueueItemAssigneesParams) =>
      fetchAPI(getAjaxUrl(`${REVIEW_QUEUES_API_BASE}/items/set-assignees`), { method: 'POST', body: params }),
    onSettled: (_data, _error, { queue_id }) =>
      queryClient.invalidateQueries({ queryKey: [LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, queue_id] }),
  });
};
