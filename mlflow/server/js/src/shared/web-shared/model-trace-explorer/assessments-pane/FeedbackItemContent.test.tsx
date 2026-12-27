import { DesignSystemProvider } from '@databricks/design-system';
import { describe, expect, test } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { IntlProvider } from 'react-intl';
import { MemoryRouter, Route, Routes } from '../../../../common/utils/RoutingUtils';
import type { FeedbackAssessment } from '../ModelTrace.types';
import { FeedbackItemContent as V2FeedbackItemContent } from '../v2/assessments-pane/FeedbackItemContent';
import { FeedbackItemContent } from './FeedbackItemContent';

const feedback: FeedbackAssessment = {
  assessment_id: 'a-1',
  assessment_name: 'quality',
  trace_id: 'tr-1',
  create_time: '2026-01-01T00:00:00Z',
  last_update_time: '2026-01-01T00:00:00Z',
  source: { source_type: 'LLM_JUDGE', source_id: 'quality' },
  feedback: { value: 'yes' },
  metadata: {
    'mlflow.assessment.scorerName': 'quality / review',
    'mlflow.assessment.scorerVersion': '7',
    'mlflow.assessment.scorerTraceId': 'tr-2',
  },
};

describe.each([
  ['legacy', FeedbackItemContent],
  ['v2', V2FeedbackItemContent],
] as const)('%s assessment pane', (_variant, FeedbackContent) => {
  function renderFeedback(value: FeedbackAssessment, route = '/experiments/:experimentId/traces') {
    return render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <MemoryRouter initialEntries={[route.replace(':experimentId', '123')]}>
            <Routes>
              <Route path={route} element={<FeedbackContent feedback={value} />} />
            </Routes>
          </MemoryRouter>
        </DesignSystemProvider>
      </IntlProvider>,
    );
  }

  test('links to the registered scorer and shows its recorded version alongside the execution trace link', () => {
    renderFeedback(feedback);

    expect(screen.getByRole('link', { name: 'quality / review' })).toHaveAttribute(
      'href',
      '/experiments/123/judges?selectedScorerName=quality+%2F+review&selectedScorerVersion=7',
    );
    expect(screen.getByText('v7')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'View trace' })).toBeInTheDocument();
  });

  test.each(['/experiments/:experimentId/traces', '/traces'])(
    'links to the recorded registration experiment from %s',
    (route) => {
      renderFeedback(
        { ...feedback, metadata: { ...feedback.metadata, 'mlflow.assessment.scorerExperimentId': '456' } },
        route,
      );

      expect(screen.getByRole('link', { name: 'quality / review' })).toHaveAttribute(
        'href',
        '/experiments/456/judges?selectedScorerName=quality+%2F+review&selectedScorerVersion=7',
      );
    },
  );

  test('suppresses scorer provenance for human overrides', () => {
    renderFeedback({ ...feedback, source: { source_type: 'HUMAN', source_id: 'Avery Chen' } });

    expect(screen.queryByText('Scorer')).not.toBeInTheDocument();
    expect(screen.queryByText('v7')).not.toBeInTheDocument();
  });
});
