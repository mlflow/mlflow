import { describe, expect, it } from '@jest/globals';
import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { ExpectationItem } from './ExpectationItem';
import { FeedbackItemContent } from './FeedbackItemContent';
import { QueryClient, QueryClientProvider } from '../../query-client/queryClient';
import type { ExpectationAssessment, FeedbackAssessment, ModelTrace } from '../ModelTrace.types';
import { MOCK_TRACE_INFO_V3 } from '../ModelTraceExplorer.test-utils';
import { ModelTraceExplorerContextProvider } from '../ModelTraceExplorerContext';
import { ModelTraceExplorerUpdateTraceContextProvider } from '../contexts/UpdateTraceContext';

const TRACE_EXPERIMENT_ID = '3363486573189371'; // The experiment MOCK_TRACE_INFO_V3 was logged to.

const assessmentBase = {
  trace_id: 'tr-1',
  create_time: '2026-12-01T00:00:00.000Z',
  last_update_time: '2026-12-01T00:00:00.000Z',
};

const sessionFeedback: FeedbackAssessment = {
  ...assessmentBase,
  assessment_id: 'a-feedback',
  assessment_name: 'conversation_quality',
  source: { source_type: 'LLM_JUDGE', source_id: 'judge' },
  feedback: { value: 'yes' },
  metadata: { 'mlflow.trace.session': 'session-1', 'mlflow.assessment.scorerTraceId': 'tr-judge' },
};

const sessionExpectation: ExpectationAssessment = {
  ...assessmentBase,
  assessment_id: 'a-expectation',
  assessment_name: 'expected_answer',
  source: { source_type: 'HUMAN', source_id: 'reviewer' },
  expectation: { value: 'sunny' },
  metadata: { 'mlflow.trace.session': 'session-1' },
};

const renderItems = ({
  url,
  traceInfo,
  hostExperimentId,
}: {
  url: string;
  traceInfo?: ModelTrace['info'];
  hostExperimentId?: string;
}) => {
  const items = (
    <>
      <FeedbackItemContent feedback={sessionFeedback} />
      <ExpectationItem expectation={sessionExpectation} />
    </>
  );
  return render(
    <DesignSystemProvider>
      <IntlProvider locale="en">
        <QueryClientProvider client={new QueryClient()}>
          <ModelTraceExplorerContextProvider experimentId={hostExperimentId}>
            <ModelTraceExplorerUpdateTraceContextProvider modelTraceInfo={traceInfo}>
              <MemoryRouter initialEntries={[url]}>
                <Routes>
                  <Route path="/experiments/:experimentId/*" element={items} />
                  <Route path="/mcp-registry/:serverName" element={items} />
                </Routes>
              </MemoryRouter>
            </ModelTraceExplorerUpdateTraceContextProvider>
          </ModelTraceExplorerContextProvider>
        </QueryClientProvider>
      </IntlProvider>
    </DesignSystemProvider>,
  );
};

const hrefs = () => screen.queryAllByRole('link').map((link) => link.getAttribute('href'));

const linksInto = (experimentId: string) => [
  `/experiments/${experimentId}/chat-sessions/session-1?selectedTraceId=tr-1`,
  `/experiments/${experimentId}/traces?selectedEvaluationId=tr-judge&traceId=tr-judge`,
  `/experiments/${experimentId}/chat-sessions/session-1?selectedTraceId=tr-1`,
];

describe('assessment session and judge trace links', () => {
  it.each([
    {
      name: "the trace's experiment over the one in the URL",
      url: '/experiments/7/traces',
      traceInfo: MOCK_TRACE_INFO_V3,
      hostExperimentId: '7',
      expected: TRACE_EXPERIMENT_ID,
    },
    {
      name: 'the experiment the host supplies for a trace stored outside an experiment',
      url: '/mcp-registry/weather?view=traces',
      traceInfo: {
        ...MOCK_TRACE_INFO_V3,
        trace_location: { type: 'UC_SCHEMA', uc_schema: { catalog_name: 'main', schema_name: 'traces' } },
      } as ModelTrace['info'],
      hostExperimentId: 'experiment-1',
      expected: 'experiment-1',
    },
    {
      name: 'the experiment in the URL when nothing else names one',
      url: '/experiments/7/traces',
      traceInfo: undefined,
      hostExperimentId: undefined,
      expected: '7',
    },
  ])('links into $name', ({ url, traceInfo, hostExperimentId, expected }) => {
    renderItems({ url, traceInfo, hostExperimentId });

    expect(hrefs()).toEqual(linksInto(expected));
  });

  it('shows the session as plain text and no judge trace link when no experiment is known', () => {
    renderItems({ url: '/mcp-registry/weather?view=traces', hostExperimentId: '' });

    expect(hrefs()).toEqual([]);
    expect(screen.getAllByText('session-1')).toHaveLength(2);
  });
});
