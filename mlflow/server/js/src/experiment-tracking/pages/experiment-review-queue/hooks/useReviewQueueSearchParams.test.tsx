import { jest, describe, beforeEach, test, expect } from '@jest/globals';
import { renderHook, act } from '@testing-library/react';

import { getReviewQueuePageRoute, useReviewQueueSearchParams } from './useReviewQueueSearchParams';
import { useSearchParams } from '../../../../common/utils/RoutingUtils';

jest.mock('../../../../common/utils/RoutingUtils', () => ({
  ...(jest.requireActual<typeof import('../../../../common/utils/RoutingUtils')>(
    '../../../../common/utils/RoutingUtils',
  ) as any),
  useSearchParams: jest.fn(),
}));

describe('getReviewQueuePageRoute', () => {
  test('builds the queue deep link', () => {
    expect(getReviewQueuePageRoute('exp-1')).toEqual('/experiments/exp-1/review-queue');
    expect(getReviewQueuePageRoute('exp-1', 'rq-1')).toEqual('/experiments/exp-1/review-queue?selectedQueueId=rq-1');
    expect(getReviewQueuePageRoute('exp-1', 'rq-1', { startReview: true })).toEqual(
      '/experiments/exp-1/review-queue?selectedQueueId=rq-1&startReview=true',
    );
    expect(getReviewQueuePageRoute('exp-1', undefined, { startReview: true })).toEqual(
      '/experiments/exp-1/review-queue?startReview=true',
    );
  });

  test('keeps the personal view separate from a stored queue named my-reviews', () => {
    expect(getReviewQueuePageRoute('exp-1', 'my-reviews')).toContain('selectedQueueId=my-reviews');
    expect(getReviewQueuePageRoute('exp-1', undefined, { myReviews: true })).toContain('reviewView=my-reviews');
  });
});

describe('useReviewQueueSearchParams', () => {
  let mockSearchParams = new URLSearchParams();
  const mockSetSearchParams = jest.fn<ReturnType<typeof useSearchParams>[1]>((next) => {
    const params = typeof next === 'function' ? next(mockSearchParams) : next;
    if (!(params instanceof URLSearchParams)) {
      throw new Error('Expected URLSearchParams from the review queue hook');
    }
    mockSearchParams = params;
  });

  const mockParams = (init?: Record<string, string>) => {
    mockSearchParams = new URLSearchParams(init);
    jest.mocked(useSearchParams).mockReturnValue([mockSearchParams, mockSetSearchParams]);
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockParams();
  });

  test('reads selection and start-review intent from the URL', () => {
    mockParams({ selectedQueueId: 'rq-1', selectedItemId: 'tr-1', startReview: 'true' });

    const { result } = renderHook(() => useReviewQueueSearchParams());

    expect(result.current.selectedQueueId).toEqual('rq-1');
    expect(result.current.openItemId).toEqual('tr-1');
    expect(result.current.startReviewRequested).toBe(true);
  });

  test('preserves queue search through queue selection and clears only the search param', () => {
    mockParams({ queueSearch: 'quality' });
    const { result } = renderHook(() => useReviewQueueSearchParams());

    expect(result.current.queueSearch).toBe('quality');
    act(() => result.current.selectQueue('rq-1'));
    expect(mockSearchParams.get('queueSearch')).toBe('quality');

    act(() => result.current.setQueueSearch('queue one'));
    expect(mockSearchParams.get('queueSearch')).toBe('queue one');
    expect(mockSetSearchParams).toHaveBeenLastCalledWith(expect.any(Function), { replace: true });

    act(() => result.current.setQueueSearch(''));
    expect(mockSearchParams.get('queueSearch')).toBeNull();
    expect(mockSearchParams.get('selectedQueueId')).toBe('rq-1');
  });

  test('selecting a queue closes the open item and voids the start-review intent', () => {
    mockParams({ selectedQueueId: 'rq-1', selectedItemId: 'tr-1', startReview: 'true' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.selectQueue('rq-2'));

    expect(mockSearchParams.get('selectedQueueId')).toEqual('rq-2');
    expect(mockSearchParams.get('selectedItemId')).toBeNull();
    expect(mockSearchParams.get('startReview')).toBeNull();
  });

  test('auto-select preserves the start-review intent', () => {
    mockParams({ startReview: 'true' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.selectQueue('rq-1', { preserveStartReview: true }));

    expect(mockSearchParams.get('selectedQueueId')).toEqual('rq-1');
    expect(mockSearchParams.get('startReview')).toEqual('true');
  });

  test('selecting the personal view clears a stored queue selection', () => {
    mockParams({ selectedQueueId: 'my-reviews' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    expect(result.current.myReviewsRequested).toBe(false);
    act(() => result.current.selectMyReviews());

    expect(mockSearchParams.get('selectedQueueId')).toBeNull();
    expect(mockSearchParams.get('reviewView')).toEqual('my-reviews');
  });

  test('clearing the queue selection drops all selection params', () => {
    mockParams({ selectedQueueId: 'rq-1', selectedItemId: 'tr-1' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.selectQueue(undefined));

    expect([...mockSearchParams.keys()]).toEqual([]);
  });

  test('opening and closing an item only touches the item param', () => {
    mockParams({ selectedQueueId: 'rq-1' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.setOpenItemId('tr-1'));
    expect(mockSearchParams.get('selectedItemId')).toEqual('tr-1');
    expect(mockSearchParams.get('selectedQueueId')).toEqual('rq-1');

    act(() => result.current.setOpenItemId(null));
    expect(mockSearchParams.get('selectedItemId')).toBeNull();
    expect(mockSearchParams.get('selectedQueueId')).toEqual('rq-1');
  });

  test('consuming the start-review intent swaps it for the first to-do item', () => {
    mockParams({ selectedQueueId: 'rq-1', startReview: 'true' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.consumeStartReview('tr-todo'));

    expect(mockSearchParams.get('startReview')).toBeNull();
    expect(mockSearchParams.get('selectedItemId')).toEqual('tr-todo');
  });

  test('consuming the start-review intent with no to-do items stays on the list', () => {
    mockParams({ selectedQueueId: 'rq-1', startReview: 'true' });

    const { result } = renderHook(() => useReviewQueueSearchParams());
    act(() => result.current.consumeStartReview(null));

    expect(mockSearchParams.get('startReview')).toBeNull();
    expect(mockSearchParams.get('selectedItemId')).toBeNull();
  });
});
