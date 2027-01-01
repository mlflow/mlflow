import { useCallback, useMemo } from 'react';

import { useQueries } from '@databricks/web-shared/query-client';

import { isQueueMember, isReviewItemAvailable } from '../queuePermissions';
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
  authAvailable,
  enabled,
}: {
  queues: ReviewQueue[];
  reviewer: string;
  authAvailable: boolean;
  enabled: boolean;
}) => {
  const sourceQueues = useMemo(
    () => (enabled ? queues.filter((queue) => queue.queue_type === 'CUSTOM' && isQueueMember(queue, reviewer)) : []),
    [enabled, queues, reviewer],
  );
  const queries = useQueries({
    queries: sourceQueues.map((queue) => buildReviewQueueItemsQuery({ queueId: queue.queue_id })),
  });
  const toRows = useCallback(
    (queue: ReviewQueue, items: ReviewQueueItem[]) =>
      items
        .filter((item) => isReviewItemAvailable(item, reviewer, authAvailable))
        .map((item) => ({ key: getPersonalReviewItemKey(item), item, queue })),
    [reviewer, authAvailable],
  );
  const rows = useMemo(
    () => sourceQueues.flatMap((queue, index) => toRows(queue, queries[index]?.data?.items ?? [])),
    [queries, sourceQueues, toRows],
  );
  const refetchRows = useCallback(async () => {
    const results = await Promise.all(queries.map((query) => query.refetch()));
    return sourceQueues.flatMap((queue, index) =>
      toRows(queue, results[index]?.data?.items ?? queries[index]?.data?.items ?? []),
    );
  }, [queries, sourceQueues, toRows]);

  return {
    sourceQueues,
    rows,
    isLoading: queries.some((query) => query.isLoading),
    failedSourceNames: sourceQueues.flatMap((queue, index) => (queries[index]?.isError ? [queue.name] : [])),
    refetchRows,
  };
};
