import { expect, it, jest } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { displayErrorNotification, type FeedbackAssessment } from '@databricks/web-shared/model-trace-explorer';
import { QueryClient, QueryClientProvider } from '@databricks/web-shared/query-client';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { IntlProvider } from 'react-intl';

import { TrackingJobStatus } from '../../../../common/hooks/useGetTrackingServerJobStatus';
import { useOverrideAssessment } from '../../../../shared/web-shared/model-trace-explorer/hooks/useOverrideAssessment';
import { getRegisteredScorer, getScorerInvokeJob, invokeScorer } from '../api';
import { RerunScorerButton } from './RerunScorerButton';

jest.mock('../api', () => ({
  getRegisteredScorer: jest.fn(),
  getScorerInvokeJob: jest.fn(),
  invokeScorer: jest.fn(),
}));
jest.mock('../../../../shared/web-shared/model-trace-explorer/hooks/useOverrideAssessment');
jest.mock('@databricks/web-shared/model-trace-explorer', () => ({ displayErrorNotification: jest.fn() }));

const assessment: FeedbackAssessment = {
  trace_id: 'trace-id',
  assessment_id: 'failed-feedback',
  span_id: 'root-span',
  assessment_name: 'quality',
  source: { source_type: 'CODE', source_id: 'quality' },
  create_time: '2026-01-01T00:00:00Z',
  last_update_time: '2026-01-01T00:00:00Z',
  feedback: { error: { error_code: 'SCORER_ERROR' } },
};

it.each([true, false])('saves only a successful retry (success: %s)', async (success) => {
  const overrideAssessmentMutation = jest.fn();
  jest.mocked(useOverrideAssessment).mockReturnValue({ overrideAssessmentMutation, isLoading: false });
  jest.mocked(getRegisteredScorer).mockResolvedValue({
    scorer: {
      scorer_name: 'quality',
      scorer_version: 2,
      scorer_id: 'judge-id',
      experiment_id: 1,
      creation_time: 0,
      serialized_scorer: JSON.stringify({ instructions_judge_pydantic_data: { instructions: 'Inspect the outputs' } }),
    },
  });
  jest.mocked(invokeScorer).mockResolvedValue({ jobs: [{ job_id: 'job-id' }] });
  jest.mocked(getScorerInvokeJob).mockResolvedValue({
    status: TrackingJobStatus.SUCCEEDED,
    jobId: 'job-id',
    result: {
      'trace-id': {
        assessments: [success ? { ...assessment, span_id: undefined, feedback: { value: false } } : assessment],
      },
    },
  });
  const queryClient = new QueryClient();
  render(
    <QueryClientProvider client={queryClient}>
      <DesignSystemProvider>
        <IntlProvider locale="en">
          <RerunScorerButton
            assessment={assessment}
            experimentId="1"
            rootSpanId="root-span"
            scorerName="quality"
            scorerVersion={2}
          />
        </IntlProvider>
      </DesignSystemProvider>
    </QueryClientProvider>,
  );
  const retry = await screen.findByRole('button', { name: 'Re-run' });
  await userEvent.setup().click(retry);
  expect(getRegisteredScorer).toHaveBeenCalledWith('1', 'quality', 2);
  expect(invokeScorer).toHaveBeenCalledWith(
    expect.objectContaining({
      traceIds: ['trace-id'],
      saveAssessment: false,
      registeredScorer: { name: 'quality', version: 2 },
    }),
  );
  if (success) {
    await waitFor(() =>
      expect(overrideAssessmentMutation).toHaveBeenCalledWith(
        expect.objectContaining({
          oldAssessment: assessment,
          value: { feedback: { value: false } },
        }),
      ),
    );
  } else {
    await waitFor(() => expect(displayErrorNotification).toHaveBeenCalled());
    expect(overrideAssessmentMutation).not.toHaveBeenCalled();
  }
});
