import { describe, it, expect } from '@jest/globals';
import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { render } from '@databricks/web-shared/test-utils/render';

import { DesignSystemProvider } from '@databricks/design-system';
import { IntlProvider } from '@databricks/i18n';

import { SingleChatTurnTrajectory } from './SingleChatTurnTrajectory';
import type { ModelTrace, ModelTraceEvent, ModelTraceSpanV3 } from '../ModelTrace.types';

const span = (
  id: string,
  parentId: string | null,
  [startSec, endSec]: [number, number],
  attributes: Record<string, unknown>,
  events?: ModelTraceEvent[],
): ModelTraceSpanV3 => ({
  trace_id: 'trace-1',
  span_id: id,
  trace_state: '',
  parent_span_id: parentId,
  name: id,
  start_time_unix_nano: String(startSec * 1e9),
  end_time_unix_nano: String(endSec * 1e9),
  status: { code: 'STATUS_CODE_OK' },
  attributes: Object.fromEntries(Object.entries(attributes).map(([key, value]) => [key, JSON.stringify(value)])),
  events,
});

const failure = [{ name: 'exception', attributes: { 'exception.message': 'boom' } }];

const trace: ModelTrace = {
  data: {
    spans: [
      span('root', null, [0, 10], {
        'mlflow.spanType': 'CHAIN',
        'mlflow.spanInputs': 'What is the weather?',
        'mlflow.spanOutputs': 'It is sunny.',
      }),
      span('think', 'root', [1, 2], {
        'mlflow.spanType': 'LLM',
        'mlflow.spanOutputs': { reasoning: 'Need to look up weather' },
      }),
      span('lookup', 'root', [3, 6], {
        'mlflow.spanType': 'TOOL',
        'mlflow.spanInputs': { city: 'Paris' },
        'mlflow.spanOutputs': { forecast: 'sunny' },
      }),
      span(
        'lookup2',
        'root',
        [4, 5],
        { 'mlflow.spanType': 'TOOL', 'mlflow.spanInputs': { city: 'Rome' }, 'mlflow.spanOutputs': 'no data' },
        failure,
      ),
    ],
  },
  info: {
    trace_id: 'trace-1',
    request_time: '2025-04-19T09:04:07.875Z',
    state: 'OK',
    tags: {},
    trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } },
  },
};

describe('SingleChatTurnTrajectory', () => {
  const renderTurn = () =>
    render(
      <IntlProvider locale="en">
        <DesignSystemProvider>
          <SingleChatTurnTrajectory trace={trace} />
        </DesignSystemProvider>
      </IntlProvider>,
    );

  it('renders request and response bubbles and a thought row', () => {
    renderTurn();
    expect(screen.getByText('What is the weather?')).toBeInTheDocument();
    expect(screen.getByText('It is sunny.')).toBeInTheDocument();
    expect(screen.getByText('Thought')).toBeInTheDocument();
  });

  it('shows tool group count and failures, and tool args and output when expanded', async () => {
    renderTurn();
    expect(screen.getByText(/parallel/)).toBeInTheDocument();
    expect(screen.getByText(/1 failed/)).toBeInTheDocument();

    await userEvent.click(screen.getByText(/tool calls/));
    await userEvent.click(screen.getByText('lookup'));
    expect(screen.getByText('Inputs')).toBeInTheDocument();
    // The args also appear in the card's one-line summary, so match the expanded field too.
    expect(screen.getAllByText(/Paris/).length).toBeGreaterThan(1);
    expect(screen.getAllByText(/sunny/).length).toBeGreaterThan(1);
  });
});
