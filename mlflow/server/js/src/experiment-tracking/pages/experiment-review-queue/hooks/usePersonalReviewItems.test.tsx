import { describe, expect, it, jest } from '@jest/globals';
import { renderHook } from '@testing-library/react';

import type { ReviewQueue, ReviewQueueItem } from '../types';
import { usePersonalReviewItems } from './usePersonalReviewItems';

const queue: ReviewQueue = {
  queue_id: 'rq-1',
  experiment_id: 'exp-1',
  name: 'Review',
  queue_type: 'CUSTOM',
  users: ['alice'],
  creation_time_ms: 0,
  last_update_time_ms: 0,
};
const mockMine: ReviewQueueItem = {
  queue_id: 'rq-1',
  item_id: 'mine',
  item_type: 'TRACE',
  status: 'PENDING',
  assignees: ['Alice'],
  creation_time_ms: 0,
  last_update_time_ms: 0,
};
const mockUnassigned = { ...mockMine, item_id: 'unassigned', assignees: [] };
const mockOther = { ...mockMine, item_id: 'other', assignees: ['bob'] };
jest.mock('@databricks/web-shared/query-client', () => ({
  useQueries: () => [
    {
      data: { items: [mockMine, mockUnassigned, mockOther] },
      refetch: async () => ({ data: { items: [{ ...mockMine, assignees: ['bob'] }, mockUnassigned, mockOther] } }),
    },
  ],
}));

describe('usePersonalReviewItems', () => {
  it.each([true, false])('applies the same assignment filter on load and refresh (auth: %s)', async (authAvailable) => {
    const { result } = renderHook(() =>
      usePersonalReviewItems({ queues: [queue], reviewer: 'alice', authAvailable, enabled: true }),
    );
    const ids = (rows: typeof result.current.rows) => rows.map(({ item }) => item.item_id);
    expect(ids(result.current.rows)).toEqual(authAvailable ? ['mine', 'unassigned'] : ['mine', 'unassigned', 'other']);
    expect(ids(await result.current.refetchRows())).toEqual(
      authAvailable ? ['unassigned'] : ['mine', 'unassigned', 'other'],
    );
  });
});
