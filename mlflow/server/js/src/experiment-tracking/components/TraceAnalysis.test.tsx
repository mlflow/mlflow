import { beforeEach, expect, jest, test } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import { act } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { renderWithIntl, screen } from '../../common/utils/TestUtils.react18';
import type { FeedbackAssessment } from '../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import { useCreateAssessment } from '../../shared/web-shared/model-trace-explorer/hooks/useCreateAssessment';
import { ModelSpanType } from '../../shared/web-shared/model-trace-explorer/v2/ModelTrace.types';
import { normalizeNewSpanData } from '../../shared/web-shared/model-trace-explorer/v2/ModelTraceExplorer.utils';
import { useFeatureEnabled } from '../hooks/useServerInfo';
import { PlaygroundApi } from '../pages/playground/api';
import { TraceAnalysis } from './TraceAnalysis';

jest.mock('../hooks/useServerInfo', () => ({
  SERVER_FEATURE_KEYS: { GATEWAY: 'gateway' },
  useFeatureEnabled: jest.fn(),
}));

jest.mock('../pages/playground/api', () => ({
  PlaygroundApi: { chatCompletionContent: jest.fn() },
}));

jest.mock('../../shared/web-shared/model-trace-explorer/hooks/useCreateAssessment', () => ({
  useCreateAssessment: jest.fn(),
}));

jest.mock('./EndpointSelector', () => ({
  EndpointSelector: ({ onEndpointSelect }: { onEndpointSelect: (endpoint: string) => void }) => (
    <button onClick={() => onEndpointSelect('trace-review')}>Select test endpoint</button>
  ),
}));

const invoke = jest.mocked(PlaygroundApi.chatCompletionContent);

const selectSpan = jest.fn();
const saveAnalysis = jest.fn<ReturnType<typeof useCreateAssessment>['createAssessmentMutation']>();

const root = {
  key: 'root',
  title: 'Retrieval',
  type: ModelSpanType.RETRIEVER,
  start: 0,
  end: 4000,
  inputs: { query: 'summary' },
  outputs: 'a'.repeat(1000),
};

const mount = (
  spans: React.ComponentProps<typeof TraceAnalysis>['spans'] = { root },
  assessments?: FeedbackAssessment[],
) =>
  renderWithIntl(
    <DesignSystemProvider>
      <TraceAnalysis
        traceId="tr-test"
        spans={spans}
        assessments={assessments}
        onSelectSpan={selectSpan}
        renderAssessments={(analysis) => <>{analysis}</>}
      />
    </DesignSystemProvider>,
  );

beforeEach(() => {
  invoke.mockReset();
  saveAnalysis.mockReset();
  selectSpan.mockClear();
  jest.mocked(useCreateAssessment).mockReturnValue({ createAssessmentMutation: saveAnalysis, isLoading: false });
  jest.mocked(useFeatureEnabled).mockReturnValue(true);
});

test('asks for a configured endpoint before sending bounded trace data and displays its response', async () => {
  invoke.mockResolvedValue('Retrieval returned a long result.');
  const user = userEvent.setup();
  mount();

  const analyze = screen.getByRole('button', { name: 'Analyze trace' });
  expect(analyze).toBeDisabled();
  expect(invoke).not.toHaveBeenCalled();

  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  await user.click(analyze);

  expect(await screen.findByText('Retrieval returned a long result.')).toBeVisible();
  expect(invoke).toHaveBeenCalledTimes(1);
  const request = invoke.mock.calls[0][0];
  expect(request.model).toBe('trace-review');
  expect(JSON.parse(request.messages[1].content ?? '')).toEqual({
    trace_id: 'tr-test',
    total_spans: 1,
    span_sample: [
      {
        id: 'root',
        name: 'Retrieval',
        type: 'RETRIEVER',
        duration_ms: 4,
        input_excerpt: '{"query":"summary"}',
        output_excerpt: 'a'.repeat(600),
      },
    ],
  });
});

test('keeps late failures and slow spans in the bounded sample', async () => {
  invoke.mockResolvedValue('Analysis ready.');
  const user = userEvent.setup();
  const shortSpans = Object.fromEntries(
    Array.from({ length: 35 }, (_, index) => {
      const key = `step-${index}`;
      return [key, { key, parentId: 'root', start: 0, end: 1000 }];
    }),
  );
  const exception = {
    name: 'exception',
    attributes: {
      'exception.type': 'ConnectionError',
      'exception.message': 'x'.repeat(500),
      'exception.stacktrace': 'internal call frames',
    },
  };
  const failed = normalizeNewSpanData(
    {
      trace_id: 'tr-test',
      span_id: '0000000000000002',
      parent_span_id: '0000000000000001',
      trace_state: '',
      name: 'Failed',
      start_time_unix_nano: '0',
      end_time_unix_nano: '100000',
      status: { code: 'STATUS_CODE_ERROR', message: 'Unavailable' },
      attributes: {},
    },
    0,
    100000,
    [],
    {},
    'tr-test',
  );
  mount({
    root,
    ...shortSpans,
    slow: { key: 'slow', parentId: 'root', start: 1000, end: 1501000 },
    exception: { key: 'exception', parentId: 'root', start: 0, end: 100, events: [exception, exception, exception] },
    [failed.key]: failed,
  });
  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  await user.click(screen.getByRole('button', { name: 'Analyze trace' }));
  expect(await screen.findByText('Analysis ready.')).toBeVisible();

  const payload = JSON.parse(invoke.mock.calls[0][0].messages[1].content ?? '');
  expect(payload.total_spans).toBe(39);
  expect(payload.span_sample).toHaveLength(30);
  expect(payload.span_sample).toEqual(
    expect.arrayContaining([
      expect.objectContaining({ id: 'root' }),
      expect.objectContaining({ id: 'slow', duration_ms: 1500 }),
      expect.objectContaining({ id: failed.key, status: 'ERROR', status_message: 'Unavailable' }),
      expect.objectContaining({
        id: 'exception',
        exceptions: Array(2).fill({ type: 'ConnectionError', message: 'x'.repeat(200) }),
      }),
    ]),
  );
});

test('shows how to enable analysis when Gateway is disabled', () => {
  jest.mocked(useFeatureEnabled).mockReturnValue(false);
  mount();
  expect(screen.getByText('Enable AI Gateway to analyze this trace.')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Analyze trace' })).not.toBeInTheDocument();
  expect(invoke).not.toHaveBeenCalled();
});

test('keeps the selected endpoint available for retry after an empty result', async () => {
  invoke.mockResolvedValueOnce('').mockResolvedValueOnce('Analysis ready.');
  const user = userEvent.setup();
  mount();

  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  const analyze = screen.getByRole('button', { name: 'Analyze trace' });
  await user.click(analyze);
  expect(await screen.findByText(/Trace analysis failed/)).toBeVisible();
  await user.click(analyze);
  expect(await screen.findByText('Analysis ready.')).toBeVisible();
});

test('links findings to spans in the request and ignores unsupported evidence', async () => {
  invoke.mockResolvedValue(
    '```json\n' +
      JSON.stringify({
        summary: 'Reviewed the retrieval.',
        findings: [
          { description: 'The result was unusually long.', span_id: 'root' },
          { description: 'Unsupported evidence.', span_id: 'missing' },
          { description: 'Malformed evidence.', span_id: ['root'] },
        ],
      }) +
      '\n```',
  );
  const user = userEvent.setup();
  mount();

  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  await user.click(screen.getByRole('button', { name: 'Analyze trace' }));

  expect(await screen.findByText('Reviewed the retrieval.')).toBeVisible();
  expect(screen.getByText('The result was unusually long.')).toBeVisible();
  expect(screen.queryByText('Unsupported evidence.')).not.toBeInTheDocument();
  expect(screen.queryByText('Malformed evidence.')).not.toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'View span: Retrieval' }));
  expect(selectSpan).toHaveBeenCalledWith('root');
  const expectedAssessment: Omit<FeedbackAssessment, 'assessment_id' | 'create_time' | 'last_update_time'> = {
    assessment_name: 'mlflow.trace_analysis',
    trace_id: 'tr-test',
    source: { source_type: 'LLM_JUDGE', source_id: 'trace-review' },
    feedback: { value: 'Reviewed the retrieval.' },
    metadata: {
      'mlflow.trace_analysis.findings': '[{"span_id":"root","description":"The result was unusually long."}]',
    },
  };
  expect(saveAnalysis).toHaveBeenCalledWith({ assessment: expectedAssessment }, expect.any(Object));
});

test('restores saved analysis and span links with Gateway disabled', async () => {
  jest.mocked(useFeatureEnabled).mockReturnValue(false);
  mount(undefined, [
    {
      assessment_id: 'a-test',
      assessment_name: 'mlflow.trace_analysis',
      trace_id: 'tr-test',
      source: { source_type: 'LLM_JUDGE', source_id: 'trace-review' },
      feedback: { value: 'A saved summary.' },
      create_time: '2026-01-01T00:00:00Z',
      last_update_time: '2026-01-01T00:00:00Z',
      metadata: {
        'mlflow.trace_analysis.findings': JSON.stringify([
          { span_id: 'root', description: 'Evidence from the trace.' },
          { span_id: 'deleted', description: 'Evidence from an unavailable span.' },
        ]),
      },
    },
  ]);

  expect(screen.getByText('A saved summary.')).toBeVisible();
  expect(screen.getByText('Saved to this trace')).toBeVisible();
  expect(screen.queryByText('Evidence from an unavailable span.')).not.toBeInTheDocument();
  await userEvent.click(screen.getByRole('button', { name: 'View span: Retrieval' }));
  expect(selectSpan).toHaveBeenCalledWith('root');
  expect(invoke).not.toHaveBeenCalled();
});

test('shows complete streaming findings before saving the completed analysis', async () => {
  const completed = [
    JSON.stringify({ summary: 'Reviewed the retrieval.' }),
    JSON.stringify({ description: 'The retrieval was too slow.', span_id: 'root' }),
  ].join('\n');
  let complete: (content: string) => void = () => {};
  invoke.mockImplementationOnce(
    (_request, receive) =>
      new Promise((resolve) => {
        complete = resolve;
        receive(completed + '\n{"description":');
      }),
  );
  const user = userEvent.setup();
  mount();

  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  await user.click(screen.getByRole('button', { name: 'Analyze trace' }));

  expect(await screen.findByText('Reviewed the retrieval.')).toBeVisible();
  expect(invoke.mock.calls[0][0].messages[0].content).toContain('"description" and "span_id"');
  expect(screen.getByText('The retrieval was too slow.')).toBeVisible();
  expect(screen.getByRole('button', { name: 'View span: Retrieval' })).toBeVisible();
  expect(screen.getByText('Receiving analysis…')).toBeVisible();
  expect(saveAnalysis).not.toHaveBeenCalled();

  await act(async () => complete(completed));

  expect(screen.queryByText('Receiving analysis…')).not.toBeInTheDocument();
  expect(saveAnalysis).toHaveBeenCalledTimes(1);
});
