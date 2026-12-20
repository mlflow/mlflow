import { describe, expect, jest, test } from '@jest/globals';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from '@databricks/i18n';
import { DesignSystemProvider } from '@databricks/design-system';
import { TestRouter, testRoute } from '../../../common/utils/RoutingTestUtils';
import { shouldEnableNewEvalRunsUi } from '../../../common/utils/FeatureUtils';
import ExperimentScorersContentContainer from './ExperimentScorersContentContainer';
import { useGetScheduledScorers } from './hooks/useGetScheduledScorers';
import { deleteScheduledScorers, updateOnlineScoringConfig } from './api';
import type { ScheduledScorer } from './types';

jest.mock('../../../common/utils/FeatureUtils', () => ({
  ...jest.requireActual<typeof import('../../../common/utils/FeatureUtils')>('../../../common/utils/FeatureUtils'),
  shouldEnableNewEvalRunsUi: jest.fn(() => false),
}));
jest.mock('./hooks/useGetScheduledScorers', () => ({ useGetScheduledScorers: jest.fn() }));
jest.mock('../experiment-overview/hooks/useTraceMetricsQuery', () => ({
  useTraceMetricsQuery: () => ({ isSuccess: false }),
}));
jest.mock('./ScorerCardContainer', () => ({
  __esModule: true,
  default: ({ scorer, initiallyExpanded }: { scorer: { name: string }; initiallyExpanded?: boolean }) => (
    <div data-testid={`scorer-card-${scorer.name}`}>{initiallyExpanded === undefined ? 'default' : 'expanded'}</div>
  ),
}));
jest.mock('./ScorerModalRenderer', () => ({ __esModule: true, default: () => null }));

jest.mock('./api', () => ({
  deleteScheduledScorers: jest.fn(),
  updateOnlineScoringConfig: jest.fn(),
}));

const renderPage = (
  url: string,
  scorerNames = ['quality', 'tone'],
  scorers: ScheduledScorer[] = scorerNames.map((name) => ({ name, type: 'llm' })),
) => {
  const data = { scheduledScorers: scorers };
  jest.mocked(useGetScheduledScorers).mockReturnValue({
    data,
    refetch: async () => ({ data }),
    isLoading: false,
    isError: false,
    error: null,
  } as unknown as ReturnType<typeof useGetScheduledScorers>);
  render(
    <TestRouter
      initialEntries={[url]}
      routes={[
        testRoute(
          <IntlProvider locale="en">
            <DesignSystemProvider>
              <ExperimentScorersContentContainer experimentId="exp-1" />
            </DesignSystemProvider>
          </IntlProvider>,
          '/experiments/:experimentId/judges',
        ),
      ]}
    />,
  );
};

describe('ExperimentScorersContentContainer linked scorer', () => {
  test('flag on: opens the scorer named in the link', () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
    renderPage('/experiments/exp-1/judges?selectedScorerName=quality');

    expect(screen.getByTestId('scorer-card-quality')).toHaveTextContent('expanded');
    expect(screen.getByTestId('scorer-card-tone')).toHaveTextContent('default');
    expect(screen.queryByText(/isn't registered in this experiment/)).not.toBeInTheDocument();
  });

  test("flag on: says so when the linked scorer isn't registered in this experiment", () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
    renderPage('/experiments/exp-1/judges?selectedScorerName=safety');

    expect(screen.getByText("The judge “safety” isn't registered in this experiment.")).toBeInTheDocument();
    expect(screen.getByTestId('scorer-card-quality')).toHaveTextContent('default');
  });

  test('flag on: says so above the empty state when the experiment has no judges', () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(true);
    renderPage('/experiments/exp-1/judges?selectedScorerName=safety', []);

    expect(screen.getByText("The judge “safety” isn't registered in this experiment.")).toBeInTheDocument();
  });

  test('flag off: ignores the link and leaves every card as before', () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
    renderPage('/experiments/exp-1/judges?selectedScorerName=quality');

    expect(screen.getByTestId('scorer-card-quality')).toHaveTextContent('default');
    expect(screen.getByTestId('scorer-card-tone')).toHaveTextContent('default');
  });

  test('flag off: shows no message for a scorer the experiment does not have', () => {
    jest.mocked(shouldEnableNewEvalRunsUi).mockReturnValue(false);
    renderPage('/experiments/exp-1/judges?selectedScorerName=safety');

    expect(screen.queryByText(/isn't registered in this experiment/)).not.toBeInTheDocument();
  });
});

describe('ExperimentScorersContentContainer bulk actions', () => {
  test('starts eligible selected judges without changing the filter or an active judge', async () => {
    const user = userEvent.setup();
    jest.mocked(updateOnlineScoringConfig).mockResolvedValue({ config: { sample_rate: 1 } });
    renderPage('/experiments/exp-1/judges', undefined, [
      { name: 'quality', type: 'llm', model: 'gateway:/demo', filterString: "status = 'OK'" },
      { name: 'tone', type: 'llm', model: 'gateway:/demo', sampleRate: 25 },
      { name: 'safety', type: 'llm', model: 'openai:/gpt-4' },
    ]);

    await user.click(screen.getByRole('checkbox', { name: 'Select all judges' }));
    await user.click(screen.getByRole('button', { name: 'Start monitoring (100%)' }));

    await waitFor(() => {
      expect(updateOnlineScoringConfig).toHaveBeenCalledTimes(1);
      expect(updateOnlineScoringConfig).toHaveBeenCalledWith('exp-1', 'quality', 1, "status = 'OK'");
      expect(screen.getByRole('checkbox', { name: 'Select judge quality' })).not.toBeChecked();
      expect(screen.getByRole('checkbox', { name: 'Select judge tone' })).toBeChecked();
      expect(screen.getByRole('checkbox', { name: 'Select judge safety' })).toBeChecked();
    });
  });

  test('confirms deletion and keeps failed judges selected', async () => {
    const user = userEvent.setup();
    jest.mocked(deleteScheduledScorers).mockResolvedValueOnce({}).mockRejectedValueOnce(new Error('Failed'));
    renderPage('/experiments/exp-1/judges');

    await user.click(screen.getByRole('checkbox', { name: 'Select all judges' }));
    await user.click(screen.getByRole('button', { name: 'Delete' }));
    const modal = await screen.findByRole('dialog', { name: 'Delete judges' });
    expect(deleteScheduledScorers).not.toHaveBeenCalled();
    await user.click(within(modal).getByRole('button', { name: 'Delete' }));

    expect(await screen.findByText('Could not update these judges: tone.')).toBeInTheDocument();
    expect(deleteScheduledScorers).toHaveBeenNthCalledWith(1, 'exp-1', ['quality']);
    expect(deleteScheduledScorers).toHaveBeenNthCalledWith(2, 'exp-1', ['tone']);
    expect(screen.getByRole('checkbox', { name: 'Select judge quality' })).not.toBeChecked();
    expect(screen.getByRole('checkbox', { name: 'Select judge tone' })).toBeChecked();
  });
});
