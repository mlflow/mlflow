import { jest, describe, it, expect, beforeEach, beforeAll, afterEach } from '@jest/globals';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { renderWithIntl } from '../../../common/utils/TestUtils.react18';
import ExperimentGenAIOverviewPage from './ExperimentGenAIOverviewPage';
import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';

import { fetchOrFail } from '../../../common/utils/FetchUtils';
import { setupTestRouter, testRoute, TestRouter } from '@mlflow/mlflow/src/common/utils/RoutingTestUtils';
import { generatePath, useLocation } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import { RoutePaths } from '../../routes';

import { shouldEnableIssueDetection } from '../../../common/utils/FeatureUtils';
import { buildTagValueSeries } from './components/TraceTagValuesChart';
import type { QueryTraceMetricsRequest } from '@databricks/web-shared/model-trace-explorer';

// Mock FetchUtils
jest.mock('../../../common/utils/FetchUtils', () => ({
  fetchOrFail: jest.fn(),
  getAjaxUrl: (url: string) => url,
}));

// Mock FeatureUtils
jest.mock('../../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../../common/utils/FeatureUtils')>('../../../common/utils/FeatureUtils'),
  shouldEnableIssueDetection: jest.fn(),
}));

const TracesTabStub = () => {
  const location = useLocation();
  return <div data-testid="traces-tab-stub">{location.search}</div>;
};

beforeEach(() => {
  localStorage.setItem('mlflow.detectIssues.guidanceShown_v1', 'true');
});

// Mock useGetExperimentQuery
const mockUseGetExperimentQuery = jest.fn();
jest.mock('../../hooks/useExperimentQuery', () => ({
  useGetExperimentQuery: (params: any) => mockUseGetExperimentQuery(params),
}));

const mockFetchOrFail = jest.mocked(fetchOrFail);
const getMetricRequests = () =>
  mockFetchOrFail.mock.calls.map(([, init]) => JSON.parse(String(init?.body ?? '{}')) as QueryTraceMetricsRequest);
const getTimeSeriesRequest = () => getMetricRequests().find((request) => request.time_interval_seconds !== undefined);
const mockShouldEnableIssueDetection = jest.mocked(shouldEnableIssueDetection);

const mockHasV4Location = jest.fn<() => boolean | undefined>();
jest.mock('../experiment-page-tabs/SqlWarehouseContext', () => ({
  useSqlWarehouseContextSafe: () => {
    const v4 = mockHasV4Location();
    return v4 !== undefined ? { hasV4Location: v4 } : null;
  },
}));

const mockLocalStorageValue = jest.fn<() => boolean>();
const mockSetLocalStorageValue = jest.fn();
jest.mock('@databricks/web-shared/hooks', () => ({
  ...jest.requireActual<Record<string, unknown>>('@databricks/web-shared/hooks'),
  useLocalStorage: () => [mockLocalStorageValue(), mockSetLocalStorageValue],
}));

describe('ExperimentGenAIOverviewPage', () => {
  const { history } = setupTestRouter();
  const testExperimentId = 'test-experiment-456';

  const createQueryClient = () =>
    new QueryClient({
      defaultOptions: {
        queries: {
          retry: false,
        },
      },
    });

  const defaultUrl = generatePath(RoutePaths.experimentPageTabDashboard, {
    experimentId: testExperimentId,
    overviewTab: 'usage',
  });

  const HOUR_MS = 60 * 60 * 1000;
  const DAY_MS = 24 * HOUR_MS;

  // Charts query from the start of the bucket containing the range start. `expectedStartMs` is computed
  // after rendering, so allow 1 minute of drift before it.
  const expectStartAlignedToBucket = (startTimeMs: number, expectedStartMs: number, bucketMs: number) => {
    expect(startTimeMs % bucketMs).toBe(0);
    expect(startTimeMs).toBeGreaterThanOrEqual(Math.floor((expectedStartMs - 60000) / bucketMs) * bucketMs);
    expect(startTimeMs).toBeLessThanOrEqual(Math.floor(expectedStartMs / bucketMs) * bucketMs);
  };

  const renderComponent = (initialUrl = defaultUrl) => {
    const queryClient = createQueryClient();
    return renderWithIntl(
      <QueryClientProvider client={queryClient}>
        <DesignSystemProvider>
          <TestRouter
            history={history}
            routes={[
              testRoute(<ExperimentGenAIOverviewPage />, RoutePaths.experimentPageTabDashboard),
              testRoute(<TracesTabStub />, RoutePaths.experimentPageTabTraces),
            ]}
            initialEntries={[initialUrl]}
          />
        </DesignSystemProvider>
      </QueryClientProvider>,
    );
  };

  beforeEach(() => {
    jest.clearAllMocks();
    mockHasV4Location.mockReturnValue(undefined);
    mockLocalStorageValue.mockReturnValue(false);
    // Default mock for fetchOrFail to return empty data
    mockFetchOrFail.mockResolvedValue({
      json: () => Promise.resolve({ data_points: [] }),
    } as Response);
    // Default mock for shouldEnableIssueDetection
    mockShouldEnableIssueDetection.mockReturnValue(false);
    // Default mock for useGetExperimentQuery - returns non-demo experiment
    mockUseGetExperimentQuery.mockReturnValue({
      data: {
        experimentId: testExperimentId,
        name: 'Test Experiment',
        tags: [],
      },
      loading: false,
      error: null,
    });
  });

  describe('page rendering', () => {
    it('should render all tabs', async () => {
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Usage' })).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: 'Quality' })).toBeInTheDocument();
        expect(screen.getByRole('tab', { name: 'Tool calls' })).toBeInTheDocument();
      });
    });

    it('should have Usage tab selected by default', async () => {
      renderComponent();

      await waitFor(() => {
        const usageTab = screen.getByRole('tab', { name: 'Usage' });
        expect(usageTab).toHaveAttribute('aria-selected', 'true');
      });
    });

    it('should render the tab content area', async () => {
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tabpanel')).toBeInTheDocument();
      });
    });

    it('should render the control bar with time range and time unit selectors', async () => {
      renderComponent();

      expect(await screen.findByTestId('time-unit-select-dropdown')).toBeInTheDocument();
      expect(await screen.findByTestId('time-range-select-dropdown')).toBeInTheDocument();
    });

    it('should have proper container structure', async () => {
      renderComponent();

      await waitFor(() => {
        // Check for tabs structure
        expect(screen.getByRole('tablist')).toBeInTheDocument();
        expect(screen.getByRole('tabpanel')).toBeInTheDocument();
      });
    });

    it('should switch to Quality tab when clicked', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Quality' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Quality' }));

      await waitFor(() => {
        const qualityTab = screen.getByRole('tab', { name: 'Quality' });
        expect(qualityTab).toHaveAttribute('aria-selected', 'true');
      });
    });

    it('should switch to Tool calls tab when clicked', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Tool calls' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Tool calls' }));

      await waitFor(() => {
        const toolCallsTab = screen.getByRole('tab', { name: 'Tool calls' });
        expect(toolCallsTab).toHaveAttribute('aria-selected', 'true');
      });
    });
  });

  describe('time range selection', () => {
    it('should render the date selector', async () => {
      renderComponent();

      await waitFor(() => {
        // Look for the date selector by its test id
        const dateSelector = screen.getByTestId('time-range-select-dropdown');
        expect(dateSelector).toBeInTheDocument();
      });
    });

    it('should open time range dropdown when clicked', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByTestId('time-range-select-dropdown')).toBeInTheDocument();
      });

      const dateSelector = screen.getByTestId('time-range-select-dropdown');
      await user.click(dateSelector);

      // Check that dropdown options are visible
      await waitFor(() => {
        expect(screen.getByRole('listbox')).toBeInTheDocument();
      });
    });

    it('should have a default time range selected', async () => {
      renderComponent();

      await waitFor(() => {
        const dateSelector = screen.getByTestId('time-range-select-dropdown');
        // Default is LAST_7_DAYS
        expect(dateSelector).toHaveTextContent(/7 days/i);
      });
    });

    it('should use LAST_7_DAYS as default time range for API calls', async () => {
      renderComponent();

      await waitFor(() => {
        expect(getTimeSeriesRequest()).toBeDefined();
      });

      const callBody = getTimeSeriesRequest()!;
      const now = Date.now();

      // The oldest day bucket is queried from midnight UTC so it is not cut off at the current time of day
      expect(callBody.time_interval_seconds).toBe(86400);
      expectStartAlignedToBucket(callBody.start_time_ms!, now - 7 * DAY_MS, DAY_MS);
      expect(callBody.end_time_ms).toBeGreaterThanOrEqual(now - 60000); // Allow 1 minute tolerance
      expect(callBody.end_time_ms).toBeLessThanOrEqual(now);
    });

    it('should handle custom time range from URL parameters', async () => {
      const customStartTime = '2025-01-01T00:00:00.000Z';
      const customEndTime = '2025-01-07T23:59:59.999Z';
      const urlWithParams = `${defaultUrl}?startTimeLabel=CUSTOM&startTime=${encodeURIComponent(
        customStartTime,
      )}&endTime=${encodeURIComponent(customEndTime)}`;

      renderComponent(urlWithParams);

      await waitFor(() => {
        const callBody = JSON.parse((mockFetchOrFail.mock.calls[0]?.[1] as any)?.body || '{}');
        expect(callBody.start_time_ms).toEqual(expect.any(Number));
        expect(callBody.end_time_ms).toEqual(expect.any(Number));
      });
    });

    it('should not align the start of a custom time range to the bucket boundary', async () => {
      const customStartTime = '2025-01-01T09:30:00.000Z';
      const customEndTime = '2025-01-01T17:30:00.000Z';
      const urlWithParams = `${defaultUrl}?startTimeLabel=CUSTOM&startTime=${encodeURIComponent(
        customStartTime,
      )}&endTime=${encodeURIComponent(customEndTime)}`;

      renderComponent(urlWithParams);

      await waitFor(() => {
        expect(getTimeSeriesRequest()).toBeDefined();
      });

      const callBody = getTimeSeriesRequest()!;
      expect(callBody.time_interval_seconds).toBe(3600);
      expect(callBody.start_time_ms).toBe(new Date(customStartTime).getTime());
    });

    it('should keep whole-range queries at the selected start when the bucket is longer than the range', async () => {
      const user = userEvent.setup();
      renderComponent(`${defaultUrl}?startTimeLabel=LAST_HOUR`);

      await user.click(await screen.findByTestId('time-unit-select-dropdown'));
      await user.click(await screen.findByRole('option', { name: 'Day' }));

      const getCallBodies = () => getMetricRequests().filter((body) => !body.dimensions?.includes('tag_key'));
      await waitFor(() => {
        const bodies = getCallBodies();
        expect(bodies.some((body) => body.time_interval_seconds === 86400)).toBe(true);
        expect(bodies.some((body) => body.time_interval_seconds === undefined)).toBe(true);
      });

      const now = Date.now();
      const bodies = getCallBodies();
      for (const body of bodies.filter((b) => b.time_interval_seconds === 86400)) {
        expectStartAlignedToBucket(body.start_time_ms!, now - HOUR_MS, DAY_MS);
      }
      for (const body of bodies.filter((b) => b.time_interval_seconds === undefined)) {
        expect(body.start_time_ms).toBeGreaterThanOrEqual(now - HOUR_MS - 60000);
        expect(body.start_time_ms).toBeLessThanOrEqual(now - HOUR_MS);
      }
    });

    it('should compute header totals over the selected range when the series starts at the bucket boundary', async () => {
      // Series queries start at midnight UTC and return more than the whole-range queries over the last hour
      mockFetchOrFail.mockImplementation(async (_url, options) => {
        const body = JSON.parse((options as any)?.body || '{}');
        const isSeries = body.time_interval_seconds !== undefined;
        const timeBucket = isSeries ? { time_bucket: new Date(Date.now() - HOUR_MS).toISOString() } : {};
        const metricNames = body.metric_names ?? [body.metric_name];
        let dataPoints: any[] = [];
        if (metricNames.includes('trace_count')) {
          dataPoints = [
            {
              metric_name: 'trace_count',
              dimensions: { ...timeBucket, trace_status: 'OK' },
              values: { COUNT: isSeries ? 7 : 3 },
            },
          ];
        } else if (metricNames.includes('total_cost')) {
          dataPoints = [
            {
              metric_name: 'total_cost',
              dimensions: { ...timeBucket, span_model_name: 'test-model' },
              values: { SUM: isSeries ? 9.5 : 4.25 },
            },
          ];
        }
        return { json: () => Promise.resolve({ data_points: dataPoints }) } as Response;
      });

      const user = userEvent.setup();
      renderComponent(`${defaultUrl}?startTimeLabel=LAST_HOUR`);

      await user.click(await screen.findByTestId('time-unit-select-dropdown'));
      await user.click(await screen.findByRole('option', { name: 'Day' }));

      // Cost Breakdown and Cost Over Time headers
      await waitFor(() => {
        expect(screen.getAllByText(/\$4\.25/).length).toBeGreaterThanOrEqual(2);
      });
      expect(screen.queryByText(/\$9\.50/)).not.toBeInTheDocument();
      // Traces header
      expect(screen.getByText('3')).toBeInTheDocument();
      expect(screen.queryByText('7')).not.toBeInTheDocument();
    });
  });

  describe('chart integration', () => {
    it('groups counts and fills missing tag value buckets', () => {
      const start = Date.parse('2025-01-01T00:00:00Z');
      const point = (value: string, count: number) => ({
        metric_name: 'trace_count',
        dimensions: { tag_value: value, time_bucket: new Date(start).toISOString() },
        values: { COUNT: count },
      });
      const { buckets, values } = buildTagValueSeries(
        [point('us.west', 2), point('us.west', 3), point('__proto__', 1)],
        [start, start + DAY_MS],
        86400,
      );
      expect(values).toEqual(['__proto__', 'us.west']);
      expect(buckets.map((bucket) => bucket.counts.get('us.west') ?? 0)).toEqual([5, 0]);
    });

    it('charts the selected trace tag key', async () => {
      mockFetchOrFail.mockImplementation(async (_url, init) => {
        const body = JSON.parse(String(init?.body ?? '{}')) as QueryTraceMetricsRequest;
        const [dimension] = body.dimensions ?? [];
        const pointsByDimension = new Map<string, Record<string, string>[]>([
          ['tag_key', [{ tag_key: '' }, { tag_key: 'region' }, { tag_key: 'tier' }]],
          ['tag_value:region', [{ tag_value: 'west' }]],
          ['tag_value:tier', [{ tag_value: 'production' }]],
        ]);
        return {
          json: () =>
            Promise.resolve({
              data_points: (pointsByDimension.get(dimension) ?? []).map((dims) => ({
                metric_name: 'trace_count',
                dimensions: { ...dims, time_bucket: new Date(body.start_time_ms!).toISOString() },
                values: { COUNT: 5 },
              })),
            }),
        } as Response;
      });

      const user = userEvent.setup();
      renderComponent();
      expect(await screen.findByTestId('bar-west')).toBeInTheDocument();
      await user.click(screen.getByRole('combobox', { name: 'Tag key' }));
      await user.click(await screen.findByRole('option', { name: 'tier' }));
      expect(await screen.findByTestId('bar-production')).toBeInTheDocument();
      expect(screen.queryByTestId('bar-west')).not.toBeInTheDocument();
      expect(getMetricRequests()).toContainEqual(
        expect.objectContaining({
          dimensions: ['tag_value:tier'],
          experiment_ids: [testExperimentId],
          time_interval_seconds: 86400,
        }),
      );
    });

    it('should render all chart components', async () => {
      renderComponent();

      // Verify all charts are rendered
      await waitFor(() => {
        expect(screen.getByText('Traces')).toBeInTheDocument();
        expect(screen.getByText('Latency')).toBeInTheDocument();
        expect(screen.getByText('Errors')).toBeInTheDocument();
      });
    });

    it('should pass experimentId to chart API calls', async () => {
      renderComponent();

      await waitFor(() => {
        expect(mockFetchOrFail).toHaveBeenCalled();
      });

      // Verify experimentId is passed to chart API calls
      const callBody = JSON.parse((mockFetchOrFail.mock.calls[0]?.[1] as any)?.body || '{}');
      expect(callBody.experiment_ids).toEqual([testExperimentId]);
    });

    it('should render charts in correct layout', async () => {
      renderComponent();

      await waitFor(() => {
        // Traces chart should be present (full width)
        expect(screen.getByText('Traces')).toBeInTheDocument();
        // Latency and Errors charts should be present (side by side)
        expect(screen.getByText('Latency')).toBeInTheDocument();
        expect(screen.getByText('Errors')).toBeInTheDocument();
      });
    });
  });

  describe('detect issues button', () => {
    it('should not render detect issues button when feature is disabled', async () => {
      mockShouldEnableIssueDetection.mockReturnValue(false);
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tablist')).toBeInTheDocument();
      });

      expect(screen.queryByRole('button', { name: 'Detect issues in traces' })).not.toBeInTheDocument();
    });

    it('should render detect issues button when feature is enabled', async () => {
      mockShouldEnableIssueDetection.mockReturnValue(true);
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Detect issues in traces' })).toBeInTheDocument();
      });
    });

    it('should navigate to the traces tab with detectIssues param when button is clicked', async () => {
      mockShouldEnableIssueDetection.mockReturnValue(true);
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('button', { name: 'Detect issues in traces' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('button', { name: 'Detect issues in traces' }));

      expect(await screen.findByTestId('traces-tab-stub')).toHaveTextContent('?detectIssues=true');
    });
  });

  describe('metrics filter', () => {
    it('should render the metrics filter button on the Usage tab', async () => {
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('button', { name: /filters/i })).toBeInTheDocument();
      });
    });

    it('should not render the metrics filter button on the Quality tab', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Quality' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Quality' }));

      await waitFor(() => {
        expect(screen.queryByRole('button', { name: /filters/i })).not.toBeInTheDocument();
      });
    });

    it('should not render the metrics filter button on the Tool calls tab', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Tool calls' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Tool calls' }));

      await waitFor(() => {
        expect(screen.queryByRole('button', { name: /filters/i })).not.toBeInTheDocument();
      });
    });

    it('should reshow the metrics filter button when switching back to the Usage tab', async () => {
      const user = userEvent.setup();
      renderComponent();

      await waitFor(() => {
        expect(screen.getByRole('tab', { name: 'Quality' })).toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Quality' }));
      await waitFor(() => {
        expect(screen.queryByRole('button', { name: /filters/i })).not.toBeInTheDocument();
      });

      await user.click(screen.getByRole('tab', { name: 'Usage' }));
      await waitFor(() => {
        expect(screen.getByRole('button', { name: /filters/i })).toBeInTheDocument();
      });
    });
  });

  describe('demo experiment time range', () => {
    it('should set time range from demo experiment tags', async () => {
      // Mock demo experiment with time range tags
      const demoStartTimeMs = Date.now() - 7 * 24 * 60 * 60 * 1000; // 7 days ago
      const demoEndTimeMs = Date.now();

      mockUseGetExperimentQuery.mockReturnValue({
        data: {
          experimentId: testExperimentId,
          name: 'MLflow Demo',
          tags: [
            { key: 'mlflow.demo.version.traces', value: '1' },
            { key: 'mlflow.demo.start_time_ms', value: String(demoStartTimeMs) },
            { key: 'mlflow.demo.end_time_ms', value: String(demoEndTimeMs) },
          ],
        },
        loading: false,
        error: null,
      });

      renderComponent();

      // The first queries can use the default range before the demo range is applied
      const findDemoCallBody = () =>
        mockFetchOrFail.mock.calls
          .map((call) => JSON.parse((call[1] as any)?.body || '{}'))
          .find((body) => body.start_time_ms === demoStartTimeMs);

      await waitFor(() => {
        expect(findDemoCallBody()).toBeDefined();
      });

      // Verify that the API was called with the demo time range
      const callBody = findDemoCallBody();
      expect(callBody.end_time_ms).toBeGreaterThanOrEqual(demoEndTimeMs - 1000);
      expect(callBody.end_time_ms).toBeLessThanOrEqual(demoEndTimeMs + 1000);
    });

    it('should not override user-selected time range for demo experiments', async () => {
      // Mock demo experiment with time range tags
      const demoStartTimeMs = Date.now() - 7 * 24 * 60 * 60 * 1000;
      const demoEndTimeMs = Date.now();

      mockUseGetExperimentQuery.mockReturnValue({
        data: {
          experimentId: testExperimentId,
          name: 'MLflow Demo',
          tags: [
            { key: 'mlflow.demo.version.traces', value: '1' },
            { key: 'mlflow.demo.start_time_ms', value: String(demoStartTimeMs) },
            { key: 'mlflow.demo.end_time_ms', value: String(demoEndTimeMs) },
          ],
        },
        loading: false,
        error: null,
      });

      // User has already selected a custom time range in URL
      const customStartTime = '2025-01-01T00:00:00.000Z';
      const customEndTime = '2025-01-07T23:59:59.999Z';
      const urlWithParams = `/experiments/${testExperimentId}/dashboard/usage?startTimeLabel=LAST_24_HOURS`;

      renderComponent(urlWithParams);

      await waitFor(() => {
        expect(mockFetchOrFail).toHaveBeenCalled();
      });

      // Verify that the API was called with the user-selected time range, not demo time range
      const callBody = JSON.parse((mockFetchOrFail.mock.calls[0]?.[1] as any)?.body || '{}');
      const now = Date.now();
      const oneDayAgo = now - 24 * 60 * 60 * 1000;

      // Should use LAST_24_HOURS, not the demo time range
      expectStartAlignedToBucket(callBody.start_time_ms, oneDayAgo, HOUR_MS);
      // Should NOT match demo start time
      expect(Math.abs(callBody.start_time_ms - demoStartTimeMs)).toBeGreaterThan(60000);
    });

    it('should use default time range for non-demo experiments', async () => {
      // Mock non-demo experiment (no demo version tags)
      mockUseGetExperimentQuery.mockReturnValue({
        data: {
          experimentId: testExperimentId,
          name: 'Regular Experiment',
          tags: [{ key: 'some.other.tag', value: 'value' }],
        },
        loading: false,
        error: null,
      });

      renderComponent();

      await waitFor(() => {
        expect(mockFetchOrFail).toHaveBeenCalled();
      });

      // Verify that the API was called with the default 7-day time range
      const callBody = JSON.parse((mockFetchOrFail.mock.calls[0]?.[1] as any)?.body || '{}');
      const now = Date.now();
      const sevenDaysAgo = now - 7 * 24 * 60 * 60 * 1000;

      expectStartAlignedToBucket(callBody.start_time_ms, sevenDaysAgo, DAY_MS);
    });

    it('should not set time range if demo experiment lacks time tags', async () => {
      // Mock demo experiment without time range tags
      mockUseGetExperimentQuery.mockReturnValue({
        data: {
          experimentId: testExperimentId,
          name: 'MLflow Demo',
          tags: [
            { key: 'mlflow.demo.version.traces', value: '1' },
            // Missing mlflow.demo.start_time_ms and mlflow.demo.end_time_ms
          ],
        },
        loading: false,
        error: null,
      });

      renderComponent();

      await waitFor(() => {
        expect(mockFetchOrFail).toHaveBeenCalled();
      });

      // Verify that the API was called with the default 7-day time range
      const callBody = JSON.parse((mockFetchOrFail.mock.calls[0]?.[1] as any)?.body || '{}');
      const now = Date.now();
      const sevenDaysAgo = now - 7 * 24 * 60 * 60 * 1000;

      expectStartAlignedToBucket(callBody.start_time_ms, sevenDaysAgo, DAY_MS);
    });

    it('should handle loading state while fetching experiment data', async () => {
      // Mock loading state
      mockUseGetExperimentQuery.mockReturnValue({
        data: undefined,
        loading: true,
        error: null,
      });

      renderComponent();

      await waitFor(() => {
        // Should still render the page with default time range
        expect(screen.getByRole('tablist')).toBeInTheDocument();
      });
    });

    it('should handle error state when fetching experiment data', async () => {
      // Mock error state
      mockUseGetExperimentQuery.mockReturnValue({
        data: undefined,
        loading: false,
        error: { message: 'Failed to fetch experiment' },
      });

      renderComponent();

      await waitFor(() => {
        // Should still render the page with default time range
        expect(screen.getByRole('tablist')).toBeInTheDocument();
      });
    });
  });
});
