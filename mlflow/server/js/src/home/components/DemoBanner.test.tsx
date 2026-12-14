import { describe, expect, it, jest, beforeEach } from '@jest/globals';
import userEvent from '@testing-library/user-event';
import { renderWithDesignSystem, screen, waitFor } from '@mlflow/mlflow/src/common/utils/TestUtils.react18';
import { PermissionError } from '@databricks/web-shared/errors';
import { DemoBanner } from './DemoBanner';

const mockNavigate = jest.fn();

jest.mock('../../common/utils/RoutingUtils', () => ({
  ...jest.requireActual<typeof import('../../common/utils/RoutingUtils')>('../../common/utils/RoutingUtils'),
  useNavigate: () => mockNavigate,
}));

const mockFetchAPI = jest.fn<any>();
jest.mock('../../common/utils/FetchUtils', () => ({
  getAjaxUrl: (url: string) => `/${url}`,
  fetchAPI: (...args: unknown[]) => mockFetchAPI(...args),
}));

describe('DemoBanner', () => {
  beforeEach(() => {
    mockNavigate.mockClear();
    mockFetchAPI.mockReset();
    localStorage.clear();
    jest.restoreAllMocks();
  });

  it('renders banner with title and launch button', () => {
    renderWithDesignSystem(<DemoBanner />);

    expect(screen.getByText('New to MLflow?')).toBeInTheDocument();
    expect(screen.getByText('Launch Demo')).toBeInTheDocument();
  });

  it('dismisses banner on close and persists in localStorage', async () => {
    renderWithDesignSystem(<DemoBanner />);

    expect(screen.getByText('New to MLflow?')).toBeInTheDocument();

    await userEvent.click(screen.getByLabelText('Dismiss'));

    expect(screen.queryByText('New to MLflow?')).not.toBeInTheDocument();
    expect(localStorage.getItem('mlflow.demo.banner.dismissed')).toBe('true');
  });

  it('does not render when previously dismissed', () => {
    localStorage.setItem('mlflow.demo.banner.dismissed', 'true');

    renderWithDesignSystem(<DemoBanner />);

    expect(screen.queryByText('New to MLflow?')).not.toBeInTheDocument();
  });

  it('navigates to returned URL on successful demo generation', async () => {
    mockFetchAPI.mockResolvedValueOnce({ navigation_url: '/experiments/123/traces' });

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith('/experiments/123/traces');
    });
  });

  it('opens the existing demo with a read when generation is refused', async () => {
    mockFetchAPI.mockRejectedValueOnce(new PermissionError({}));
    mockFetchAPI.mockResolvedValueOnce({
      experiment: {
        experiment_id: '7',
        lifecycle_stage: 'active',
        tags: [{ key: 'mlflow.demo.version.traces', value: '1' }],
      },
    });

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith('/experiments/7');
    });
    expect(mockFetchAPI).toHaveBeenLastCalledWith(
      '/ajax-api/2.0/mlflow/experiments/get-by-name?experiment_name=MLflow+Demo',
    );
  });

  it('opens an existing demo that only has the owner tag when generation is refused', async () => {
    mockFetchAPI.mockRejectedValueOnce(new PermissionError({}));
    mockFetchAPI.mockResolvedValueOnce({
      experiment: {
        experiment_id: '8',
        lifecycle_stage: 'active',
        tags: [{ key: 'mlflow.demo.owner', value: 'true' }],
      },
    });

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockNavigate).toHaveBeenCalledWith('/experiments/8');
    });
  });

  it('does not fall back to the existing demo when generation fails for another reason', async () => {
    mockFetchAPI.mockRejectedValueOnce(new Error('Internal server error'));
    mockFetchAPI.mockResolvedValueOnce({
      experiment: {
        experiment_id: '7',
        lifecycle_stage: 'active',
        tags: [{ key: 'mlflow.demo.version.traces', value: '1' }],
      },
    });

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockFetchAPI).toHaveBeenCalledTimes(1);
    });
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it('does not open a same-name experiment the demo did not create', async () => {
    mockFetchAPI.mockRejectedValueOnce(new PermissionError({}));
    mockFetchAPI.mockResolvedValueOnce({
      experiment: { experiment_id: '7', lifecycle_stage: 'active', tags: [] },
    });

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockFetchAPI).toHaveBeenCalledTimes(2);
    });
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it('does not navigate on failed demo generation', async () => {
    mockFetchAPI.mockRejectedValueOnce(new Error('Network error'));

    renderWithDesignSystem(<DemoBanner />);

    await userEvent.click(screen.getByText('Launch Demo'));

    await waitFor(() => {
      expect(mockNavigate).not.toHaveBeenCalled();
    });
  });
});
