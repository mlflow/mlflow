import { afterEach, describe, expect, it, jest } from '@jest/globals';

import type { ModelTraceSpanNode } from '../ModelTrace.types';
import { collectModelTraceSearchMatches } from './collectModelTraceSearchMatches';

const span = (key: string): ModelTraceSpanNode => ({
  key,
  title: key,
  attributes: { value: 'needle' },
  start: 0,
  end: 1,
  assessments: [],
  traceId: 'tr-search-fixture',
});

describe('collectModelTraceSearchMatches', () => {
  afterEach(() => {
    jest.restoreAllMocks();
    jest.useRealTimers();
  });

  it('yields between batches and suppresses completion after cancellation', () => {
    jest.useFakeTimers();
    let clock = 0;
    jest.spyOn(performance, 'now').mockImplementation(() => (clock += 100));
    const complete = jest.fn();
    const cancel = collectModelTraceSearchMatches(
      Array.from({ length: 2 }, (_, index) => span(String(index))),
      'needle',
      complete,
    );
    expect(complete).not.toHaveBeenCalled();
    cancel();
    jest.runAllTimers();
    expect(complete).not.toHaveBeenCalled();
  });

  it('visits repeated and cyclic span references once', async () => {
    const root = span('root');
    root.children = [root];
    const matches = await new Promise<Map<ModelTraceSpanNode, unknown>>((resolve) => {
      collectModelTraceSearchMatches([root, root], 'needle', resolve);
    });
    expect(matches.size).toBe(1);
  });
});
