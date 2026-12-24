import { jest, describe, beforeEach, afterEach, it, expect } from '@jest/globals';
import React from 'react';
import { renderHook, act, render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from 'react-intl';
import { DesignSystemProvider } from '@databricks/design-system';
import { QueryClient, QueryClientProvider } from '@mlflow/mlflow/src/common/utils/reactQueryHooks';
import {
  useRunJudgesOnTracesConfiguration,
  useRunJudgesOnTracesConfigurationForExperiment,
} from './useRunScorerInTracesViewConfiguration';
import { useExperimentIds } from '../../../components/experiment-page/hooks/useExperimentIds';
import { useGetScheduledScorers } from './useGetScheduledScorers';
import { LLM_TEMPLATE } from '../types';
import type { ScorerEvaluation } from '../useEvaluateTracesAsync';

jest.mock('../../../../gateway/hooks/useEndpointsQuery', () => ({
  useEndpointsQuery: () => ({ data: [{ endpoint_id: 'endpoint-1', name: 'judge-model' }] }),
}));

jest.mock('../SampleScorerOutputPanelContainer', () => ({
  __esModule: true,
  default: () => <div>Judge preview</div>,
}));

jest.mock('./useGetScheduledScorers', () => ({
  useGetScheduledScorers: jest.fn(() => ({
    data: {
      scheduledScorers: [
        { name: 'tone_judge', type: 'llm' },
        { name: 'gateway_judge', type: 'llm', model: 'gateway:/review.endpoint' },
      ],
    },
    isLoading: false,
  })),
}));

jest.mock('../../../components/experiment-page/hooks/useExperimentIds', () => ({
  useExperimentIds: jest.fn(() => ['exp-1']),
}));

const queryClient = new QueryClient({
  defaultOptions: { queries: { retry: false } },
});

// Wrapper with required providers
const wrapper = ({ children }: { children: React.ReactNode }) => (
  <QueryClientProvider client={queryClient}>
    <DesignSystemProvider>
      <IntlProvider locale="en">{children}</IntlProvider>
    </DesignSystemProvider>
  </QueryClientProvider>
);

describe('useRunJudgesOnTracesConfiguration', () => {
  let mockEvaluateTraces: jest.Mock;

  beforeEach(() => {
    jest.clearAllMocks();
    queryClient.setQueryData(['serverInfo'], { features_enabled: { gateway: true } });
    mockEvaluateTraces = jest.fn();
  });

  it('uses the explicit experiment for hidden and open modals without reading the route', async () => {
    const ExplicitModal = ({ experimentId }: { experimentId: string }) => {
      const { showRunJudgesModal, RunJudgesModal } = useRunJudgesOnTracesConfigurationForExperiment(
        experimentId,
        mockEvaluateTraces,
        undefined,
      );
      return (
        <>
          <button onClick={() => showRunJudgesModal(['trace-1'])}>open explicit</button>
          {RunJudgesModal}
        </>
      );
    };
    const user = userEvent.setup();
    const { rerender } = render(<ExplicitModal experimentId="explicit-experiment" />, { wrapper });
    expect(useGetScheduledScorers).toHaveBeenLastCalledWith('explicit-experiment', { enabled: false });
    expect(useExperimentIds).not.toHaveBeenCalled();
    await user.click(screen.getByText('open explicit'));
    expect(await screen.findByText('tone_judge')).toBeInTheDocument();
    expect(useGetScheduledScorers).toHaveBeenLastCalledWith('explicit-experiment', { enabled: true });
    rerender(<ExplicitModal experimentId="next-experiment" />);
    expect(useGetScheduledScorers).toHaveBeenLastCalledWith('next-experiment', { enabled: true });
    expect(useExperimentIds).not.toHaveBeenCalled();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  it('should return showRunJudgesModal and RunJudgesModal', () => {
    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, undefined, undefined), {
      wrapper,
    });

    expect(result.current.showRunJudgesModal).toBeInstanceOf(Function);
    expect(result.current.RunJudgesModal).toBeDefined();
    expect(result.current.JudgesStatusBanner).toBeNull();
  });

  it('should show the modal when showRunJudgesModal is called', () => {
    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, undefined, undefined), {
      wrapper,
    });

    act(() => {
      result.current.showRunJudgesModal(['trace-1', 'trace-2']);
    });

    // The modal should now be visible (RunJudgesModal is a JSX element)
    expect(result.current.RunJudgesModal).toBeDefined();
  });

  it('runs both judge types and keeps the selection when going back from creation', async () => {
    const ModalTestComponent = () => {
      const { showRunJudgesModal, RunJudgesModal } = useRunJudgesOnTracesConfiguration(
        mockEvaluateTraces,
        undefined,
        undefined,
      );
      return (
        <>
          <button onClick={() => showRunJudgesModal(['trace-1'])}>open</button>
          {RunJudgesModal}
        </>
      );
    };
    const user = userEvent.setup();
    render(<ModalTestComponent />, { wrapper });

    await user.click(screen.getByText('open'));
    await user.click(await screen.findByText('tone_judge'));

    await user.click(screen.getByRole('checkbox', { name: /^Correctness/i }));

    await user.click(screen.getByRole('button', { name: 'Create judge' }));
    expect(screen.getByRole('dialog', { name: 'Create LLM judge' })).toBeVisible();
    expect(screen.getAllByRole('dialog')).toHaveLength(1);
    expect(screen.getByText('Judge preview')).toBeVisible();

    await user.click(screen.getByRole('button', { name: 'Back to judges' }));
    expect(screen.getByRole('checkbox', { name: 'tone_judge' })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: /^Correctness/i })).toBeChecked();

    await user.click(screen.getByRole('button', { name: 'Run judges' }));
    expect(mockEvaluateTraces).toHaveBeenNthCalledWith(
      1,
      { name: 'tone_judge', type: 'llm' },
      ['trace-1'],
      'gateway:/judge-model',
    );
    expect(mockEvaluateTraces).toHaveBeenNthCalledWith(
      2,
      LLM_TEMPLATE.CORRECTNESS,
      ['trace-1'],
      'gateway:/judge-model',
    );
  });

  it('blocks a selected Gateway judge if disabled server info arrives after the dialog opens', async () => {
    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, undefined, undefined), {
      wrapper,
    });
    act(() => result.current.showRunJudgesModal(['trace-1']));
    render(result.current.RunJudgesModal, { wrapper });
    const user = userEvent.setup();
    const gatewayJudge = screen.getByRole('checkbox', { name: 'gateway_judge' });
    await user.click(gatewayJudge);
    expect(screen.getByRole('button', { name: 'Run judge' })).toBeEnabled();

    act(() => {
      queryClient.setQueryData(['serverInfo'], { features_enabled: { gateway: false } });
    });

    expect(await screen.findByText(/AI Gateway is disabled on this server/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Run judge' })).toBeDisabled();
    expect(screen.getByRole('checkbox', { name: /^Correctness/i })).toBeDisabled();

    await user.click(gatewayJudge);
    expect(gatewayJudge).toBeDisabled();
    await user.click(screen.getByRole('checkbox', { name: 'tone_judge' }));
    await user.click(screen.getByRole('button', { name: 'Run judge' }));

    expect(mockEvaluateTraces).toHaveBeenCalledTimes(1);
    expect(mockEvaluateTraces).toHaveBeenCalledWith({ name: 'tone_judge', type: 'llm' }, ['trace-1'], undefined);
  });

  it('should return null JudgesStatusBanner when there are no evaluations', () => {
    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, {}, undefined), {
      wrapper,
    });

    expect(result.current.JudgesStatusBanner).toBeNull();
  });

  it('should show loading banner when evaluation is in progress', () => {
    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Test Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: true,
      },
    } satisfies Record<string, ScorerEvaluation>;

    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined), {
      wrapper,
    });

    expect(result.current.JudgesStatusBanner).not.toBeNull();

    // Render the banner and check its content
    const { getByText } = render(<>{result.current.JudgesStatusBanner}</>, { wrapper });
    expect(getByText(/Running judge "Test Judge"/)).toBeDefined();
  });

  it('should show error banner when evaluation fails', () => {
    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Failing Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: false,
        error: new Error('Something went wrong'),
      },
    } satisfies Record<string, ScorerEvaluation>;

    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined), {
      wrapper,
    });

    expect(result.current.JudgesStatusBanner).not.toBeNull();

    const { getByText } = render(<>{result.current.JudgesStatusBanner}</>, { wrapper });
    expect(getByText(/Failing Judge/)).toBeDefined();
    expect(getByText(/Something went wrong/)).toBeDefined();
  });

  it('should show success banner when evaluation completes', () => {
    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Success Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: false,
      },
    } satisfies Record<string, ScorerEvaluation>;

    const { result } = renderHook(() => useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined), {
      wrapper,
    });

    expect(result.current.JudgesStatusBanner).not.toBeNull();

    const { getByText } = render(<>{result.current.JudgesStatusBanner}</>, { wrapper });
    expect(getByText(/Success Judge.*completed successfully/)).toBeDefined();
  });

  it('should hide dismissed evaluations from the banner', async () => {
    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Judge A',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: false,
      },
      'eval-2': {
        requestKey: 'eval-2',
        label: 'Judge B',
        jobIds: ['job-2'],
        jobStatuses: {},
        isLoading: false,
      },
    } satisfies Record<string, ScorerEvaluation>;

    // Use a component that renders the banner directly from the hook,
    // so dismiss state updates propagate correctly
    const BannerTestComponent = () => {
      const { JudgesStatusBanner } = useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined);
      return <div>{JudgesStatusBanner}</div>;
    };

    const { getByText, queryByText } = render(<BannerTestComponent />, { wrapper });

    // Both should be visible initially
    expect(getByText(/Judge A/)).toBeDefined();
    expect(getByText(/Judge B/)).toBeDefined();

    // Dismiss eval-1 by clicking the close button on the first alert
    const user = userEvent.setup();
    const closeButtons = screen.getAllByRole('button');
    await user.click(closeButtons[0]);

    // Judge A should be dismissed, Judge B should remain
    expect(queryByText(/Judge A/)).toBeNull();
    expect(getByText(/Judge B/)).toBeDefined();
  });

  it('should auto-dismiss success banners after 10 seconds', async () => {
    jest.useFakeTimers();

    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Auto Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: false,
      },
    } satisfies Record<string, ScorerEvaluation>;

    const BannerTestComponent = () => {
      const { JudgesStatusBanner } = useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined);
      return <div>{JudgesStatusBanner}</div>;
    };

    render(<BannerTestComponent />, { wrapper });

    expect(screen.getByText(/Auto Judge.*completed successfully/)).toBeDefined();

    // Still visible just before the fade starts (9 seconds)
    act(() => {
      jest.advanceTimersByTime(9000);
    });
    expect(screen.getByText(/Auto Judge.*completed successfully/)).toBeDefined();

    // Dismissed after the full 10 seconds
    act(() => {
      jest.advanceTimersByTime(1000);
    });

    await waitFor(() => {
      expect(screen.queryByText(/Auto Judge.*completed successfully/)).toBeNull();
    });
  });

  it('should auto-dismiss error banners after 10 seconds', async () => {
    jest.useFakeTimers();

    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Error Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: false,
        error: new Error('Something went wrong'),
      },
    } satisfies Record<string, ScorerEvaluation>;

    const BannerTestComponent = () => {
      const { JudgesStatusBanner } = useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined);
      return <div>{JudgesStatusBanner}</div>;
    };

    render(<BannerTestComponent />, { wrapper });

    expect(screen.getByText(/Error Judge/)).toBeDefined();

    // Still visible just before the fade starts (9 seconds)
    act(() => {
      jest.advanceTimersByTime(9000);
    });
    expect(screen.getByText(/Error Judge/)).toBeDefined();

    // Dismissed after the full 10 seconds
    act(() => {
      jest.advanceTimersByTime(1000);
    });

    await waitFor(() => {
      expect(screen.queryByText(/Error Judge/)).toBeNull();
    });
  });

  it('should not auto-dismiss loading banners', async () => {
    jest.useFakeTimers();

    const evaluations = {
      'eval-1': {
        requestKey: 'eval-1',
        label: 'Loading Judge',
        jobIds: ['job-1'],
        jobStatuses: {},
        isLoading: true,
      },
    } satisfies Record<string, ScorerEvaluation>;

    const BannerTestComponent = () => {
      const { JudgesStatusBanner } = useRunJudgesOnTracesConfiguration(mockEvaluateTraces, evaluations, undefined);
      return <div>{JudgesStatusBanner}</div>;
    };

    render(<BannerTestComponent />, { wrapper });

    expect(screen.getByText(/Loading Judge/)).toBeDefined();

    act(() => {
      jest.advanceTimersByTime(10000);
    });

    // Should still be visible after 10 seconds
    expect(screen.getByText(/Loading Judge/)).toBeDefined();
  });
});
