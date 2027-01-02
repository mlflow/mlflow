import { jest, describe, beforeEach, afterEach, it, expect } from '@jest/globals';
import { act, renderHook } from '@testing-library/react';

import {
  startTimeLabelToStartEndTime,
  useMonitoringFilters,
  type MonitoringFilters,
  type START_TIME_LABEL,
} from './useMonitoringFilters';
import { useParams, useSearchParams } from '../../common/utils/RoutingUtils';

jest.mock('../../common/utils/RoutingUtils', () => ({
  useParams: jest.fn(),
  useSearchParams: jest.fn(),
}));

jest.mock('./useMonitoringConfig', () => ({
  useMonitoringConfig: () => ({ dateNow: new Date('2025-01-01T00:00:00Z') }),
}));

let mockLocalStorageValue: MonitoringFilters | undefined = undefined;
const mockPersistLocalStorage = jest.fn((val: MonitoringFilters | undefined) => {
  mockLocalStorageValue = val;
});

jest.mock('@databricks/web-shared/hooks', () => ({
  useLocalStorage: () => [mockLocalStorageValue, mockPersistLocalStorage],
}));

describe('useMonitoringFilters - persistence', () => {
  let mockSearchParams: URLSearchParams;
  const mockSetSearchParams = jest.fn((setter: any) => {
    mockSearchParams = setter(mockSearchParams);
  });

  beforeEach(() => {
    mockSearchParams = new URLSearchParams();
    mockLocalStorageValue = undefined;
    jest.clearAllMocks();
    jest.mocked(useParams).mockReturnValue({ experimentId: 'exp-123' });
    jest.mocked(useSearchParams).mockReturnValue([mockSearchParams, mockSetSearchParams]);
  });

  describe('persist=true', () => {
    it('saves filters to localStorage when setMonitoringFilters is called', () => {
      const { result } = renderHook(() => useMonitoringFilters({ persist: true }));

      const testFilters: MonitoringFilters = { startTimeLabel: 'LAST_24_HOURS' };

      act(() => {
        result.current[1](testFilters);
      });

      expect(mockPersistLocalStorage).toHaveBeenCalledWith(testFilters);
    });
  });

  describe('persist=false (default)', () => {
    it('does NOT save to localStorage when setMonitoringFilters is called', () => {
      const { result } = renderHook(() => useMonitoringFilters());

      act(() => {
        result.current[1]({ startTimeLabel: 'LAST_24_HOURS' });
      });

      expect(mockPersistLocalStorage).not.toHaveBeenCalled();
    });
  });

  describe('loadPersistedValues=true', () => {
    it('rehydrates from localStorage when URL params are empty', () => {
      const persistedFilters: MonitoringFilters = { startTimeLabel: 'LAST_30_DAYS' };
      mockLocalStorageValue = persistedFilters;

      renderHook(() => useMonitoringFilters({ loadPersistedValues: true }));

      expect(mockSetSearchParams).toHaveBeenCalled();
    });

    it('does NOT rehydrate when URL params already exist', () => {
      mockSearchParams = new URLSearchParams('startTimeLabel=LAST_HOUR');
      jest.mocked(useSearchParams).mockReturnValue([mockSearchParams, mockSetSearchParams]);

      const persistedFilters: MonitoringFilters = { startTimeLabel: 'LAST_30_DAYS' };
      mockLocalStorageValue = persistedFilters;

      renderHook(() => useMonitoringFilters({ loadPersistedValues: true }));

      expect(mockSetSearchParams).not.toHaveBeenCalled();
    });
  });
});

describe('startTimeLabelToStartEndTime', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it.each<{ label: START_TIME_LABEL; startTime: string }>([
    { label: 'LAST_HOUR', startTime: '2025-12-31T22:59:50.123Z' },
    { label: 'LAST_24_HOURS', startTime: '2025-12-30T23:59:50.123Z' },
    { label: 'LAST_7_DAYS', startTime: '2025-12-24T23:59:50.123Z' },
    { label: 'LAST_30_DAYS', startTime: '2025-12-01T23:59:50.123Z' },
    { label: 'LAST_YEAR', startTime: '2024-12-31T23:59:50.123Z' },
  ])('$label stays anchored to dateNow when the live clock crosses a boundary', ({ label, startTime }) => {
    const endTime = '2025-12-31T23:59:50.123Z';
    const dateNow = new Date(endTime);

    // useMonitoringConfig caches dateNow, so the live clock can already be past a UTC boundary.
    jest.setSystemTime(new Date('2026-01-01T00:00:10.123Z'));
    expect(startTimeLabelToStartEndTime(dateNow, label)).toEqual({ startTime, endTime });
    expect(dateNow.toISOString()).toBe(endTime);
  });

  it('LAST_24_HOURS stays a day long across the January/February boundary', () => {
    jest.setSystemTime(new Date('2026-02-01T00:00:10Z'));
    expect(startTimeLabelToStartEndTime(new Date('2026-01-31T23:59:50Z'), 'LAST_24_HOURS')).toEqual({
      startTime: '2026-01-30T23:59:50.000Z',
      endTime: '2026-01-31T23:59:50.000Z',
    });
  });
});
