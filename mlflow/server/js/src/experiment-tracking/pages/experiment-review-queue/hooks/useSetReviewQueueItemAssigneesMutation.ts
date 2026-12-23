import { useMutation, useQueryClient } from '@databricks/web-shared/query-client';

import { fetchAPI, getAjaxUrl } from '../../../../common/utils/FetchUtils';
import { REVIEW_QUEUES_API_BASE } from './constants';
import { LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY } from './useListReviewQueueItemsQuery';

interface SetReviewQueueItemAssigneesParams {
  queue_id: string;
  item_id: string;
  assignees: string[];
}

export const useSetReviewQueueItemAssigneesMutation = () => {
  const queryClient = useQueryClient();
  return useMutation<unknown, Error, SetReviewQueueItemAssigneesParams>({
    mutationFn: (params: SetReviewQueueItemAssigneesParams) =>
      fetchAPI(getAjaxUrl(`${REVIEW_QUEUES_API_BASE}/items/set-assignees`), { method: 'POST', body: params }),
    onSuccess: (_, { queue_id }) =>
      queryClient.invalidateQueries({ queryKey: [LIST_REVIEW_QUEUE_ITEMS_QUERY_KEY, queue_id] }),
  });
};
