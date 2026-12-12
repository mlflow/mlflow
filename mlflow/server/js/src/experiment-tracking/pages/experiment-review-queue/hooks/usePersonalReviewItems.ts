import { useCallback, useMemo } from 'react';

import { useQueries } from '@databricks/web-shared/query-client';

import { isQueueMember } from '../queuePermissions';
import type { ReviewQueue, ReviewQueueItem } from '../types';
import { buildReviewQueueItemsQuery } from './useListReviewQueueItemsQuery';

export interface PersonalReviewItem {
  key: string;
  item: ReviewQueueItem;
  queue: ReviewQueue;
}

export const getPersonalReviewItemKey = (item: ReviewQueueItem) => `${item.queue_id}/${item.item_id}`;

/** Items from every custom queue assigned to a reviewer who has no USER queue. */
export const usePersonalReviewItems = ({
  queues,
  reviewer,
  enabled,
}: {
  queues: ReviewQueue[];
  reviewer: string;
  enabled: boolean;
}) => {
  const sourceQueues = useMemo(
    () => (enabled ? queues.filter((queue) => queue.queue_type === 'CUSTOM' && isQueueMember(queue, reviewer)) : []),
    [enabled, queues, reviewer],
  );
  const queries = useQueries({
    queries: sourceQueues.map((queue) => buildReviewQueueItemsQuery({ queueId: queue.queue_id })),
  });
  const rows = useMemo(
    () =>
      sourceQueues.flatMap((queue, index) =>
        (queries[index]?.data?.items ?? []).map((item) => ({
          key: getPersonalReviewItemKey(item),
          item,
          queue,
        })),
      ),
    [queries, sourceQueues],
  );
  const refetchRows = useCallback(async () => {
    const results = await Promise.all(queries.map((query) => query.refetch()));
    return sourceQueues.flatMap((queue, index) =>
      (results[index]?.data?.items ?? queries[index]?.data?.items ?? []).map((item) => ({
        key: getPersonalReviewItemKey(item),
        item,
        queue,
      })),
    );
  }, [queries, sourceQueues]);

  return {
    sourceQueues,
    rows,
    isLoading: queries.some((query) => query.isLoading),
    failedSourceNames: sourceQueues.flatMap((queue, index) => (queries[index]?.isError ? [queue.name] : [])),
    refetchRows,
  };
};
