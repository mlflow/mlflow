import { afterEach, describe, expect, it, jest } from '@jest/globals';
import type { ModelTraceSpan } from '../../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import { getModelTraceSpanId } from '../../../shared/web-shared/model-trace-explorer/ModelTraceExplorer.utils';
import * as FetchUtils from '../../../common/utils/FetchUtils';
import { buildSpanReplay, findReplayEndpoint, replayOutputMessages } from './spanReplay';
import { formatReplayRequest, prepareNativeReplay, runNativeReplay } from './spanReplayApi';
import {
  makeReplayTrace,
  recordedExperimentId,
  recordedModelSpanId,
  recordedRequestJson,
} from './spanReplay.test-utils';

describe('span replay', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it('selects a nested model request without using its display projection as executable input', () => {
    const trace = makeReplayTrace();
    const selected = trace.data.spans.find((span) => getModelTraceSpanId(span) === recordedModelSpanId);
    if (!selected?.attributes || Array.isArray(selected.attributes)) throw new Error('Missing model');
    selected.attributes['mlflow.spanInputs'] = JSON.stringify({ messages: 'Display projection' });
    const before = JSON.stringify(trace);
    const replay = buildSpanReplay(trace, recordedModelSpanId, recordedExperimentId);
    expect(replay.requests[0].requestJson).toBe(recordedRequestJson);
    expect(JSON.stringify(trace)).toBe(before);
  });

  it('finds a request associated by a deferred callback', () => {
    const trace = makeReplayTrace();
    const selected = trace.data.spans[7];
    const captured = trace.data.spans[8];
    if (!selected.attributes || Array.isArray(selected.attributes)) throw new Error('Missing model');
    selected.attributes['mlflow.model.request_span_ids'] = JSON.stringify([getModelTraceSpanId(captured)]);
    trace.data.spans[8] = {
      ...captured,
      parent_span_id: 'parent_span_id' in selected ? selected.parent_span_id : undefined,
    } as ModelTraceSpan;
    expect(buildSpanReplay(trace, recordedModelSpanId, recordedExperimentId).requests[0].requestJson).toBe(
      recordedRequestJson,
    );
  });

  it('accepts ordinary OTLP string attributes without parsing the request body', () => {
    const trace = makeReplayTrace();
    trace.data.spans = trace.data.spans.map((span) => {
      if (!span.attributes || Array.isArray(span.attributes)) throw new Error('Expected attribute map');
      const attributes = Object.entries(span.attributes).map(([key, encoded]) => {
        const value: unknown = JSON.parse(encoded);
        return { key, value: { string_value: typeof value === 'string' ? value : JSON.stringify(value) } };
      });
      return { ...span, attributes } as ModelTraceSpan;
    });
    expect(buildSpanReplay(trace, recordedModelSpanId, recordedExperimentId).requests[0].requestJson).toBe(
      recordedRequestJson,
    );
  });

  it('rejects missing captures, unknown envelopes, and cross-experiment selection', () => {
    const trace = makeReplayTrace();
    expect(() => buildSpanReplay(trace, recordedModelSpanId, 'another')).toThrow('different experiment');
    expect(() => buildSpanReplay(trace, 'missing', recordedExperimentId)).toThrow('not found');
    const captured = trace.data.spans[8];
    if (!captured.attributes || Array.isArray(captured.attributes)) throw new Error('Missing request');
    captured.attributes['mlflow.model.request'] = JSON.stringify({ schema_version: 2 });
    expect(() => buildSpanReplay(trace, recordedModelSpanId, recordedExperimentId)).toThrow('unsupported schema');
    delete captured.attributes['mlflow.model.request'];
    expect(() => buildSpanReplay(trace, recordedModelSpanId, recordedExperimentId)).toThrow('no recorded provider');
  });

  it('keeps native output text and tool argument keys in the comparison', () => {
    const [message] = replayOutputMessages(
      {
        candidates: [
          {
            content: {
              role: 'model',
              parts: [
                { text: 'Paris is sunny.' },
                { functionCall: { id: 'weather', name: 'weather', args: { city: 'Paris', requestKey: 'local' } } },
              ],
            },
          },
        ],
      },
      'gemini_generate_content',
    );
    expect(message.content).toBe('Paris is sunny.');
    expect(message.tool_calls?.[0]?.id).toBe('weather');
    expect(JSON.parse(message.tool_calls?.[0]?.function?.arguments ?? '{}')).toEqual({
      city: 'Paris',
      requestKey: 'local',
    });
  });

  it('requires an unambiguous model endpoint match', () => {
    const endpoint = { name: 'route', model_mappings: [{ model_definition: { model_name: 'gpt-4o-mini' } }] } as any;
    expect(findReplayEndpoint('gpt-4o-mini', [endpoint])).toBe('route');
    expect(findReplayEndpoint('gpt-4o-mini', [endpoint, { ...endpoint, name: 'another' }])).toBeUndefined();
  });

  it('preserves integer lexemes, inline media, and schemas without a properties map', () => {
    const body =
      '{"seed":9223372036854775807,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,YQ=="}}]}],"tools":[{"type":"function","function":{"name":"dynamic","parameters":{"type":"object","additionalProperties":{"type":"string"}}}}]}';
    const formatted = formatReplayRequest(body);
    const prepared = prepareNativeReplay('openai_chat', 'target', formatted);
    expect(formatted).toContain('9223372036854775807');
    expect(prepared.body.payload_json).toBe(formatted);
    expect(JSON.parse(formatted).tools[0].function.parameters).toEqual({
      type: 'object',
      additionalProperties: { type: 'string' },
    });
  });

  it('blocks conflicting model edits and invalid request JSON', () => {
    expect(() => prepareNativeReplay('openai_chat', 'target', '{"model":"changed"}', 'original')).toThrow(
      'endpoint selector',
    );
    expect(() => prepareNativeReplay('openai_chat', '', '{}')).toThrow('Select a model endpoint');
    expect(() => prepareNativeReplay('openai_chat', 'target', '[]')).toThrow('JSON object');
  });

  it('submits authoritative JSON text through the native replay API', async () => {
    const fetch = jest
      .spyOn(FetchUtils, 'fetchOrFail')
      .mockResolvedValue({ json: async () => ({ choices: [] }) } as unknown as Response);
    await runNativeReplay('openai_chat', 'target', recordedRequestJson, 'gpt-4o-mini');
    expect(fetch).toHaveBeenCalledWith(
      expect.stringContaining('gateway/replay'),
      expect.objectContaining({
        body: JSON.stringify({
          protocol: 'openai_chat',
          endpoint_name: 'target',
          payload_json: recordedRequestJson,
          source_model: 'gpt-4o-mini',
        }),
      }),
    );
  });
});
