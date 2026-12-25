import { describe, expect, it } from '@jest/globals';
import { MOCK_TRACE, mockSpans } from '@databricks/web-shared/model-trace-explorer/ModelTraceExplorer.test-utils';
import type { ModelTrace } from '@databricks/web-shared/model-trace-explorer';
import { normalizeConversation as normalizeLegacyConversation } from '@databricks/web-shared/model-trace-explorer/ModelTraceExplorer.utils';
import { normalizeConversation } from '@databricks/web-shared/model-trace-explorer/v2/ModelTraceExplorer.utils';
import { buildPlaygroundPrefillFromTrace } from './traceToPlayground';
import { buildRequestMessages, getEmptyVariables, getToolParametersError, toWireTool } from './utils';

const makeTrace = (
  inputs: unknown,
  outputs: unknown = { choices: [{ message: { role: 'assistant', content: 'Answer' } }] },
  messageFormat?: string,
): ModelTrace => ({
  ...MOCK_TRACE,
  data: {
    spans: [
      {
        ...mockSpans[0],
        context: { span_id: 'chat-span', trace_id: '1' },
        parent_id: null,
        name: 'chat',
        attributes: {
          'mlflow.spanType': JSON.stringify('CHAT_MODEL'),
          'mlflow.spanInputs': JSON.stringify(inputs),
          'mlflow.spanOutputs': JSON.stringify(outputs),
          ...(messageFormat ? { 'mlflow.message.format': JSON.stringify(messageFormat) } : {}),
        },
      },
    ],
  },
});

describe('trace replay with the shared raw-trace parser', () => {
  it('accepts developer messages in both parsers and opens their conversation', () => {
    const inputs = {
      messages: [
        { role: 'developer', content: 'Use Celsius' },
        { role: 'user', content: 'Weather?' },
      ],
    };
    expect(normalizeLegacyConversation(inputs)).toEqual(inputs.messages);
    expect(normalizeConversation(inputs)).toEqual(inputs.messages);
    expect(buildPlaygroundPrefillFromTrace(makeTrace(inputs))?.messages).toEqual([
      { role: 'system', content: 'Use Celsius' },
      { role: 'user', content: 'Weather?' },
    ]);
  });

  it.each([true, false])('keeps function strict=%s and a callable no-argument schema through the wire', (strict) => {
    const prefill = buildPlaygroundPrefillFromTrace(
      makeTrace({
        messages: [{ role: 'user', content: 'Run the tool' }],
        tools: [{ type: 'function', function: { name: 'now', strict, parameters: { type: 'object' } } }],
        max_completion_tokens: 128,
      }),
    );
    expect(prefill?.params).toEqual({ max_completion_tokens: 128 });
    expect(prefill?.tools).toHaveLength(1);
    const tool = { id: 'tool-1', ...prefill!.tools[0] };
    expect(getToolParametersError(tool.params)).toBeNull();
    expect(toWireTool(tool)).toEqual({
      type: 'function',
      function: { name: 'now', strict, parameters: { type: 'object', properties: {} } },
    });
  });

  it.each([
    ['Responses instructions', { input: 'Weather?', instructions: 'Use Celsius' }, 'Use Celsius', 'openai'],
    [
      'Gemini string instructions',
      { contents: [{ role: 'user', parts: [{ text: 'Weather?' }] }], config: { system_instruction: 'Use Celsius' } },
      'Use Celsius',
      'gemini',
    ],
    [
      'Gemini text parts',
      {
        contents: [{ role: 'user', parts: [{ text: 'Weather?' }] }],
        config: { system_instruction: { parts: [{ text: 'Use Celsius' }, { text: 'Be brief' }] } },
      },
      'Use Celsius\nBe brief',
      'gemini',
    ],
  ])('restores %s', (_, inputs, expected, messageFormat) => {
    const outputs =
      messageFormat === 'gemini'
        ? { candidates: [{ content: { role: 'model', parts: [{ text: 'Answer' }] } }] }
        : undefined;
    const prefill = buildPlaygroundPrefillFromTrace(makeTrace(inputs, outputs, messageFormat as string));
    expect(prefill?.messages[0]).toEqual({ role: 'system', content: expected });
    expect(prefill?.messages.at(-1)).toEqual({ role: 'user', content: 'Weather?' });
  });

  it.each([
    [{ type: 'none' }, 'none'],
    [{ type: 'any' }, 'required'],
    [
      { type: 'tool', name: 'weather' },
      { type: 'function', function: { name: 'weather' } },
    ],
  ])('preserves native Anthropic tool choice %j', (tool_choice, expected) => {
    const prefill = buildPlaygroundPrefillFromTrace(
      makeTrace({
        messages: [{ role: 'user', content: 'Weather?' }],
        tool_choice,
      }),
    );
    expect(prefill?.toolChoice).toEqual(expected);
  });

  it('pairs out-of-order Gemini results by name and retains thought signatures and literal assistant history', () => {
    const prefill = buildPlaygroundPrefillFromTrace(
      makeTrace({
        contents: [
          { role: 'user', parts: [{ text: 'Compare the weather' }] },
          {
            role: 'model',
            parts: [
              { function_call: { name: 'paris', args: {} }, thought_signature: 'captured-signature' },
              { function_call: { name: 'london', args: {} } },
            ],
          },
          {
            role: 'user',
            parts: [
              { function_response: { name: 'london', response: { temperature: 10 } } },
              { function_response: { name: 'paris', response: { temperature: 20 } } },
            ],
          },
          { role: 'model', parts: [{ text: 'Historical {{ literal }}' }] },
          { role: 'user', parts: [{ text: 'Which is warmer?' }] },
        ],
      }),
    );
    expect(prefill?.toolResults).toEqual([
      { name: 'london', args: '{}', result: '{"temperature":10}' },
      { name: 'paris', args: '{}', result: '{"temperature":20}' },
    ]);
    const messages = prefill!.messages;
    expect(messages.filter((message) => message.role === 'tool')).toEqual([
      {
        role: 'tool',
        content: '{"temperature":20}',
        toolName: 'paris',
        tool_call_id: 'paris',
        toolResultCompleted: true,
      },
      {
        role: 'tool',
        content: '{"temperature":10}',
        toolName: 'london',
        tool_call_id: 'london',
        toolResultCompleted: true,
      },
    ]);
    expect(getEmptyVariables(messages, {})).toEqual([]);
    const wire = buildRequestMessages(messages, {});
    expect(wire[1].tool_calls?.[0]).toMatchObject({ thought_signature: 'captured-signature' });
    expect(wire.at(-2)).toEqual({ role: 'assistant', content: 'Historical {{ literal }}' });
  });

  it('groups parallel Responses tool calls and keeps completed empty results in follow-up history', () => {
    const prefill = buildPlaygroundPrefillFromTrace(
      makeTrace(
        {
          input: [
            { role: 'user', content: 'Check both tools' },
            { type: 'function_call', call_id: 'a', name: 'first', arguments: '{}' },
            { role: 'assistant', content: 'Checking the other tool' },
            { type: 'function_call', call_id: 'b', name: 'second', arguments: '{}' },
            { type: 'function_call_output', call_id: 'b', output: 'Second result' },
            { type: 'function_call_output', call_id: 'a', output: '' },
            { role: 'assistant', content: 'Historical {{ literal }}' },
            { role: 'user', content: 'What happened?' },
          ],
        },
        undefined,
        'openai',
      ),
    );
    const messages = prefill!.messages;
    expect(messages[1]).toMatchObject({
      role: 'assistant',
      content: 'Checking the other tool',
      isModelReply: true,
      tool_calls: [
        { id: 'a', function: { name: 'first', arguments: '{}' } },
        { id: 'b', function: { name: 'second', arguments: '{}' } },
      ],
    });
    expect(messages.filter((message) => message.role === 'tool')).toEqual([
      { role: 'tool', content: '', tool_call_id: 'a', toolResultCompleted: true },
      { role: 'tool', content: 'Second result', tool_call_id: 'b', toolResultCompleted: true },
    ]);
    expect(prefill?.toolResults).toContainEqual({ name: 'first', args: '{}', result: '' });
    expect(getEmptyVariables(messages, {})).toEqual([]);
    expect(buildRequestMessages(messages, {})[2]).toEqual({ role: 'tool', content: '', tool_call_id: 'a' });
  });
});
