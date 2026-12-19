import { describe, it, expect } from '@jest/globals';

import { extractSessionTurnTrajectory } from './sessionTrajectory';
import type { ModelTrace, ModelTraceEvent, ModelTraceInfoV3, ModelTraceSpanV3 } from '../ModelTrace.types';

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

const root = (inputs: unknown, outputs: unknown, extra: Record<string, unknown> = {}) =>
  span('root', null, [0, 10], {
    'mlflow.spanType': 'CHAIN',
    'mlflow.spanInputs': inputs,
    'mlflow.spanOutputs': outputs,
    ...extra,
  });

const tool = (name: string, time: [number, number], events?: ModelTraceEvent[]) =>
  span(
    name,
    'root',
    time,
    { 'mlflow.spanType': 'TOOL', 'mlflow.spanInputs': { q: name }, 'mlflow.spanOutputs': `${name} done` },
    events,
  );

const llm = (id: string, time: [number, number], outputs: unknown) =>
  span(id, 'root', time, { 'mlflow.spanType': 'LLM', 'mlflow.spanOutputs': outputs });

const createTrace = (spans: ModelTraceSpanV3[], info: Partial<ModelTraceInfoV3> = {}): ModelTrace => ({
  data: { spans },
  info: {
    trace_id: 'trace-1',
    request_time: '2025-04-19T09:04:07.875Z',
    state: 'OK',
    tags: {},
    trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: 'exp-1' } },
    ...info,
  },
});

describe('extractSessionTurnTrajectory', () => {
  it('groups back-to-back non-overlapping tool calls as sequential', () => {
    const { steps } = extractSessionTurnTrajectory(
      createTrace([root({ query: 'Q' }, { answer: 'A' }), tool('search', [1, 2]), tool('fetch', [3, 4])]),
    );

    expect(steps).toHaveLength(1);
    expect(steps[0]).toMatchObject({ kind: 'tool_group', group: { isParallel: false, failedCount: 0 } });
    expect(steps[0]).toMatchObject({ group: { items: [{ name: 'search' }, { name: 'fetch' }] } });
  });

  it('marks time-overlapping tool calls as parallel and counts failures', () => {
    const failing = [{ name: 'exception', attributes: { 'exception.message': 'boom' } }];
    const { steps } = extractSessionTurnTrajectory(
      createTrace([root({ query: 'Q' }, { answer: 'A' }), tool('search', [1, 4]), tool('fetch', [2, 3], failing)]),
    );

    expect(steps).toHaveLength(1);
    expect(steps[0]).toMatchObject({ group: { isParallel: true, failedCount: 1 } });
    expect(steps[0]).toMatchObject({ group: { items: [{ failed: false }, { name: 'fetch', failed: true }] } });
  });

  it('emits thoughts from LLM reasoning and splits tool groups around them', () => {
    const { steps } = extractSessionTurnTrajectory(
      createTrace([
        root({ query: 'Q' }, { answer: 'A' }),
        llm('llm-1', [0.5, 1], { reasoning: 'Need to search first' }),
        tool('search', [1, 2]),
        llm('llm-2', [2, 2.5], { reasoning: 'Now fetch the page' }),
        tool('fetch', [3, 4]),
        llm('llm-3', [4, 5], 'no reasoning here'),
      ]),
    );

    expect(steps).toMatchObject([
      { kind: 'thought', text: 'Need to search first' },
      { kind: 'tool_group', group: { items: [{ name: 'search' }] } },
      { kind: 'thought', text: 'Now fetch the page' },
      { kind: 'tool_group', group: { items: [{ name: 'fetch' }] } },
    ]);
  });

  it('falls back to root chat message tool calls when there are no child spans', () => {
    const { steps } = extractSessionTurnTrajectory(
      createTrace([
        root(
          { query: 'Q' },
          { answer: 'A' },
          {
            'mlflow.chat.messages': [
              { role: 'user', content: 'Q' },
              {
                role: 'assistant',
                content: '',
                tool_calls: [{ id: 'call_1', type: 'function', function: { name: 'search', arguments: '{"q":"x"}' } }],
              },
              { role: 'tool', tool_call_id: 'call_1', content: 'search result' },
            ],
          },
        ),
      ]),
    );

    expect(steps).toMatchObject([
      {
        kind: 'tool_group',
        group: { items: [{ id: 'call_1', name: 'search', rawInputs: { q: 'x' }, outputText: 'search result' }] },
      },
    ]);
  });

  it("keeps a tool's own child spans out of the trajectory", () => {
    const nested = (name: string, parent: string, time: [number, number], type: string) =>
      span(name, parent, time, { 'mlflow.spanType': type, 'mlflow.spanOutputs': { reasoning: 'inner thinking' } });
    const { steps } = extractSessionTurnTrajectory(
      createTrace([
        root({ query: 'Q' }, { answer: 'A' }),
        tool('research_agent', [1, 5]),
        nested('inner_llm', 'research_agent', [2, 3], 'CHAT_MODEL'),
        nested('web_search', 'research_agent', [3, 4], 'TOOL'),
        tool('summarize', [6, 7]),
      ]),
    );

    expect(steps).toMatchObject([
      { kind: 'tool_group', group: { isParallel: false, items: [{ name: 'research_agent' }, { name: 'summarize' }] } },
    ]);
  });

  it('splits chat-message tool calls around each round of reasoning', () => {
    const call = (id: string, name: string) => ({ id, type: 'function', function: { name, arguments: '{}' } });
    const { steps } = extractSessionTurnTrajectory(
      createTrace([
        root(
          { query: 'Q' },
          { answer: 'A' },
          {
            'mlflow.chat.messages': [
              { role: 'user', content: 'Q' },
              { role: 'assistant', content: '', reasoning: 'first search', tool_calls: [call('c1', 'search')] },
              { role: 'tool', tool_call_id: 'c1', content: 'found' },
              { role: 'assistant', content: '', reasoning: 'now fetch', tool_calls: [call('c2', 'fetch')] },
              { role: 'tool', tool_call_id: 'c2', content: 'page' },
              { role: 'assistant', content: 'A' },
            ],
          },
        ),
      ]),
    );

    expect(steps).toMatchObject([
      { kind: 'thought', text: 'first search' },
      { kind: 'tool_group', group: { items: [{ name: 'search' }] } },
      { kind: 'thought', text: 'now fetch' },
      { kind: 'tool_group', group: { items: [{ name: 'fetch' }] } },
    ]);
  });

  it("leaves earlier turns' tool calls in the chat history out of the fallback", () => {
    const call = (id: string, name: string) => ({ id, type: 'function', function: { name, arguments: '{}' } });
    const { steps } = extractSessionTurnTrajectory(
      createTrace([
        root(
          { query: 'Q2' },
          { answer: 'A2' },
          {
            'mlflow.chat.messages': [
              { role: 'user', content: 'Q1' },
              { role: 'assistant', content: '', reasoning: 'old thought', tool_calls: [call('c1', 'lookup_order')] },
              { role: 'tool', tool_call_id: 'c1', content: 'shipped' },
              { role: 'assistant', content: 'A1' },
              { role: 'user', content: 'Q2' },
              { role: 'assistant', content: '', tool_calls: [call('c2', 'update_address')] },
              { role: 'tool', tool_call_id: 'c2', content: 'ok' },
              { role: 'assistant', content: 'A2' },
            ],
          },
        ),
      ]),
    );

    expect(steps).toMatchObject([
      { kind: 'tool_group', group: { items: [{ name: 'update_address', outputText: 'ok' }] } },
    ]);
  });

  it('builds bubble previews from key-value inputs and outputs', () => {
    const result = extractSessionTurnTrajectory(
      createTrace([root({ user_id: 'u1', query: 'What is MLflow?' }, { answer: 'An ML platform.' })]),
    );

    expect(result.requestPreview).toBe('What is MLflow?');
    expect(result.responsePreview).toBe('An ML platform.');
  });

  it('returns info previews and no steps for a minimal trace without spans', () => {
    const result = extractSessionTurnTrajectory(createTrace([], { request_preview: 'hi', response_preview: 'bye' }));

    expect(result).toEqual({
      requestText: 'hi',
      responseText: 'bye',
      requestPreview: 'hi',
      responsePreview: 'bye',
      steps: [],
    });
  });
});
