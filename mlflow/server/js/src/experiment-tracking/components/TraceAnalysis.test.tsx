import { beforeEach, expect, jest, test } from '@jest/globals';
import { DesignSystemProvider } from '@databricks/design-system';
import userEvent from '@testing-library/user-event';

import { renderWithIntl, screen } from '../../common/utils/TestUtils.react18';
import { ModelSpanType } from '../../shared/web-shared/model-trace-explorer/v2/ModelTrace.types';
import { useFeatureEnabled } from '../hooks/useServerInfo';
import { PlaygroundApi } from '../pages/playground/api';
import { TraceAnalysis } from './TraceAnalysis';

jest.mock('../hooks/useServerInfo', () => ({
  SERVER_FEATURE_KEYS: { GATEWAY: 'gateway' },
  useFeatureEnabled: jest.fn(),
}));

jest.mock('../pages/playground/api', () => ({
  PlaygroundApi: { chatCompletion: jest.fn() },
}));

jest.mock('./EndpointSelector', () => ({
  EndpointSelector: ({ onEndpointSelect }: { onEndpointSelect: (endpoint: string) => void }) => (
    <button onClick={() => onEndpointSelect('trace-review')}>Select test endpoint</button>
  ),
}));

const invoke = jest.mocked(PlaygroundApi.chatCompletion);

const mount = () =>
  renderWithIntl(
    <DesignSystemProvider>
      <TraceAnalysis
        traceId="tr-test"
        spans={{
          root: {
            key: 'root',
            title: 'Retrieval',
            type: ModelSpanType.RETRIEVER,
            start: 0,
            end: 4000,
            inputs: { query: 'summary' },
            outputs: 'a'.repeat(1000),
          },
        }}
        renderAssessments={(analysis) => <>{analysis}</>}
      />
    </DesignSystemProvider>,
  );

beforeEach(() => {
  invoke.mockReset();
  jest.mocked(useFeatureEnabled).mockReturnValue(true);
});

test('asks for a configured endpoint before sending bounded trace data and displays its response', async () => {
  invoke.mockResolvedValue({
    choices: [{ message: { role: 'assistant', content: 'Retrieval returned a long result.' } }],
  });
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

test('shows how to enable analysis when Gateway is disabled', () => {
  jest.mocked(useFeatureEnabled).mockReturnValue(false);
  mount();
  expect(screen.getByText('Enable AI Gateway to analyze this trace.')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Analyze trace' })).not.toBeInTheDocument();
  expect(invoke).not.toHaveBeenCalled();
});

test('keeps the selected endpoint available for retry after an empty result', async () => {
  invoke.mockResolvedValueOnce({ choices: [] }).mockResolvedValueOnce({
    choices: [{ message: { role: 'assistant', content: 'Analysis ready.' } }],
  });
  const user = userEvent.setup();
  mount();

  await user.click(screen.getByRole('button', { name: 'Select test endpoint' }));
  const analyze = screen.getByRole('button', { name: 'Analyze trace' });
  await user.click(analyze);
  expect(await screen.findByText(/Trace analysis failed/)).toBeVisible();
  await user.click(analyze);
  expect(await screen.findByText('Analysis ready.')).toBeVisible();
});
