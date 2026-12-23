import type { ModelTrace } from '../../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import type { ChatMessage } from './types';

export const recordedTraceId = 'tr-12345678901234567890123456789012';
export const recordedExperimentId = '1';
export const recordedModelSpanId = '0000000000000008';
export const recordedHistory: ChatMessage[] = [
  {
    role: 'system',
    content: 'Use only the local forecast tool. Preserve the city name.',
  },
  {
    role: 'user',
    content: 'We previously discussed a trip to Paris.',
  },
  {
    role: 'assistant',
    content: 'I remember: Paris.',
  },
  {
    role: 'user',
    content: 'Check the weather before I leave.',
  },
  {
    role: 'assistant',
    content: 'I will check Paris.',
    tool_calls: [
      {
        id: 'call_local_weather',
        type: 'function',
        function: {
          name: 'lookup_weather',
          arguments: '{"city":"Paris"}',
        },
      },
    ],
  },
  {
    role: 'tool',
    tool_call_id: 'call_local_weather',
    content: '{"city":"Paris","celsius":21}',
  },
  {
    role: 'user',
    content: 'Summarize the result in one sentence.',
  },
];
export const recordedRequestJson = JSON.stringify({
  model: 'gpt-4o-mini',
  messages: recordedHistory,
  tools: [
    {
      type: 'function',
      function: { name: 'lookup_weather', parameters: { type: 'object', properties: { city: { type: 'string' } } } },
    },
  ],
});

export const makeReplayTrace = (): ModelTrace => {
  const encodeId = (id: number) => btoa(String.fromCharCode(0, 0, 0, 0, 0, 0, 0, id));
  const span = (id: number, parent: number, type: string, attributes: Record<string, string> = {}) => ({
    name: id === 8 ? 'Completions' : `span-${id}`,
    span_id: encodeId(id),
    parent_span_id: parent ? encodeId(parent) : '',
    trace_id: recordedTraceId,
    start_time_unix_nano: '1000000000',
    end_time_unix_nano: '1100000000',
    status: { code: 'STATUS_CODE_OK' },
    attributes: { 'mlflow.spanType': JSON.stringify(type), ...attributes },
  });
  const ancestors = Array.from({ length: 7 }, (_, index) => span(index + 1, index, 'AGENT'));
  const output = {
    model: 'gpt-4o-mini',
    choices: [{ message: { role: 'assistant', content: 'Final Answer: Paris is sunny at 21 C.' } }],
    usage: { prompt_tokens: 40, completion_tokens: 12, total_tokens: 52 },
  };
  return {
    info: {
      trace_id: recordedTraceId,
      trace_location: { type: 'MLFLOW_EXPERIMENT', mlflow_experiment: { experiment_id: recordedExperimentId } },
    },
    data: {
      spans: [
        ...ancestors,
        span(8, 7, 'CHAT_MODEL', {
          'mlflow.spanOutputs': JSON.stringify(output),
          'mlflow.message.format': JSON.stringify('openai'),
        }),
        span(9, 8, 'CHAT_MODEL', {
          'mlflow.model.request': JSON.stringify({
            schema_version: 1,
            protocol: 'openai_chat',
            encoding: 'json',
            payload_attribute: 'mlflow.spanInputs',
          }),
          'mlflow.spanInputs': JSON.stringify(recordedRequestJson),
          'mlflow.spanOutputs': JSON.stringify(output),
          'mlflow.llm.model': JSON.stringify('gpt-4o-mini'),
        }),
      ],
    },
  } as unknown as ModelTrace;
};
