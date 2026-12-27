import { afterEach, beforeEach, describe, expect, jest, test } from '@jest/globals';
import { getStartEndForLabel, type TracesV4TimeLabel } from './timeRange';

describe('getStartEndForLabel', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  test.each<{ label: TracesV4TimeLabel; startTime: string }>([
    { label: 'LAST_5_MINUTES', startTime: '2025-12-31T23:54:50.123Z' },
    { label: 'LAST_15_MINUTES', startTime: '2025-12-31T23:44:50.123Z' },
    { label: 'LAST_HOUR', startTime: '2025-12-31T22:59:50.123Z' },
    { label: 'LAST_24_HOURS', startTime: '2025-12-30T23:59:50.123Z' },
    { label: 'LAST_7_DAYS', startTime: '2025-12-24T23:59:50.123Z' },
    { label: 'LAST_30_DAYS', startTime: '2025-12-01T23:59:50.123Z' },
    { label: 'LAST_YEAR', startTime: '2024-12-31T23:59:50.123Z' },
  ])('$label stays anchored to dateNow when the live clock crosses a boundary', ({ label, startTime }) => {
    const endTime = '2025-12-31T23:59:50.123Z';
    const dateNow = new Date(endTime);

    jest.setSystemTime(dateNow);
    expect(getStartEndForLabel(dateNow, label)).toEqual({ startTime, endTime });

    // The selector reuses a cached anchor for up to a minute, including across UTC boundaries.
    jest.setSystemTime(new Date('2026-01-01T00:00:10.123Z'));
    expect(getStartEndForLabel(dateNow, label)).toEqual({ startTime, endTime });
    expect(dateNow.toISOString()).toBe(endTime);
  });

  test('LAST_24_HOURS stays a day long across the January/February boundary', () => {
    jest.setSystemTime(new Date('2026-02-01T00:00:10Z'));
    expect(getStartEndForLabel(new Date('2026-01-31T23:59:50Z'), 'LAST_24_HOURS')).toEqual({
      startTime: '2026-01-30T23:59:50.000Z',
      endTime: '2026-01-31T23:59:50.000Z',
    });
  });

  test('ALL retains the anchor as its end and CUSTOM leaves both bounds unset', () => {
    jest.setSystemTime(new Date('2026-02-01T00:00:10Z'));
    const dateNow = new Date('2026-01-31T23:59:50Z');
    expect(getStartEndForLabel(dateNow, 'ALL')).toEqual({
      startTime: undefined,
      endTime: dateNow.toISOString(),
    });
    expect(getStartEndForLabel(dateNow, 'CUSTOM')).toEqual({ startTime: undefined, endTime: undefined });
  });
});
