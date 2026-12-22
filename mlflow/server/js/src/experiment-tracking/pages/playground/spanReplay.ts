import type { Endpoint } from '../../../gateway/types';
import type { ModelTrace, ModelTraceSpan } from '../../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import { ModelSpanType } from '../../../shared/web-shared/model-trace-explorer/ModelTrace.types';
import {
  convertOtelAttributesToMap,
  getModelTraceSpanId,
  getModelTraceSpanParentId,
  getModelTraceSpanStartTime,
  getModelTraceSpanEndTime,
  getModelTraceId,
  normalizeConversation,
} from '../../../shared/web-shared/model-trace-explorer/ModelTraceExplorer.utils';
import { getSpanTokenUsage } from '../../../shared/web-shared/model-trace-explorer/v2/ModelTraceTokenUsage.utils';
import type { ChatCompletionUsage, ChatMessage } from './types';

export interface SpanReplayOriginal {
  messages: ChatMessage[];
  error?: string;
  latencyMs?: number;
  totalTokens?: number;
}

export interface RecordedModelRequest {
  spanId: string;
  protocol: string;
  requestJson: string;
  model?: string;
  original: SpanReplayOriginal;
}

export interface SpanReplay {
  traceId: string;
  spanId: string;
  spanName: string;
  model?: string;
  requests: RecordedModelRequest[];
  original: SpanReplayOriginal;
}

const asRecord = (value: unknown): Record<string, unknown> | undefined =>
  value !== null && typeof value === 'object' && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined;

const parseAttribute = (value: unknown): unknown => {
  if (typeof value !== 'string') return value;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
};

const OUTPUT_FORMATS = {
  openai_chat: 'openai',
  openai_responses: 'openai-agent',
  anthropic_messages: 'anthropic',
  gemini_generate_content: 'gemini',
  bedrock_converse: 'bedrock',
  typesafe_system_one: 'typesafe',
} satisfies Record<string, string>;

// Display conversion is intentionally confined to outputs. It never supplies executable input.
export const replayOutputMessages = (output: unknown, protocol?: string): ChatMessage[] => {
  const messages = normalizeConversation(
    output,
    protocol ? OUTPUT_FORMATS[protocol as keyof typeof OUTPUT_FORMATS] : undefined,
  );
  if (messages?.length) return messages.map((message) => ({ ...message, content: message.content ?? null }));
  return output == null
    ? []
    : [{ role: 'assistant', content: typeof output === 'string' ? output : JSON.stringify(output, null, 2) }];
};

export const replayTokenUsage = (output: unknown): ChatCompletionUsage | undefined => {
  const response = asRecord(output);
  const usage = asRecord(response?.['usage'] ?? response?.['usageMetadata']);
  if (!usage) return undefined;
  const explicit = usage['total_tokens'] ?? usage['totalTokens'] ?? usage['totalTokenCount'];
  if (typeof explicit === 'number') return { total_tokens: explicit };
  const input = usage['input_tokens'] ?? usage['prompt_tokens'];
  const result = usage['output_tokens'] ?? usage['completion_tokens'];
  return typeof input === 'number' && typeof result === 'number' ? { total_tokens: input + result } : undefined;
};

export const buildSpanReplay = (trace: ModelTrace, spanId: string, experimentId: string): SpanReplay => {
  const location = 'trace_location' in trace.info ? trace.info.trace_location : undefined;
  const recordedExperimentId =
    location?.type === 'MLFLOW_EXPERIMENT'
      ? location.mlflow_experiment.experiment_id
      : 'experiment_id' in trace.info
        ? trace.info.experiment_id
        : undefined;
  if (recordedExperimentId !== undefined && recordedExperimentId !== experimentId) {
    throw new Error('This trace belongs to a different experiment. Open Playground from that experiment.');
  }
  const rawSpans = trace.trace_data?.spans ?? trace.data.spans;
  const spans = new Map(rawSpans.map((span) => [getModelTraceSpanId(span), span]));
  const selected = spans.get(spanId);
  if (!selected) throw new Error('The selected span was not found in this trace.');
  const attributesOf = (span: ModelTraceSpan) => asRecord(convertOtelAttributesToMap(span).attributes) ?? {};
  const attribute = (span: ModelTraceSpan, key: string): unknown => {
    const value = attributesOf(span)[key];
    // OTLP AnyValues already preserve the attribute's type. Legacy maps JSON-encode values.
    return Array.isArray(span.attributes) ? value : parseAttribute(value);
  };
  const type =
    parseAttribute(attribute(selected, 'mlflow.spanType')) ??
    ('span_type' in selected ? selected.span_type : undefined);
  if (type !== ModelSpanType.CHAT_MODEL && type !== ModelSpanType.LLM) {
    throw new Error('Select the model span whose request you want to replay.');
  }
  const descendants = new Set([spanId]);
  const pending = [spanId];
  while (pending.length) {
    const parentId = pending.pop();
    for (const [id, span] of spans) {
      if (!descendants.has(id) && getModelTraceSpanParentId(span) === parentId) {
        descendants.add(id);
        pending.push(id);
      }
    }
  }
  const linked = parseAttribute(attribute(selected, 'mlflow.model.request_span_ids'));
  if (Array.isArray(linked)) {
    for (const id of linked) if (typeof id === 'string') descendants.add(id);
  }
  const originalOf = (span: ModelTraceSpan, protocol?: string): SpanReplayOriginal => {
    const rawOutput = attribute(span, 'mlflow.spanOutputs');
    const output = Array.isArray(span.attributes) ? parseAttribute(rawOutput) : rawOutput;
    const converted = convertOtelAttributesToMap(span);
    const exception = converted.events?.find((event) => event.name === 'exception');
    const status = span.status;
    const statusError = status && 'code' in status && status.code === 'STATUS_CODE_ERROR';
    const error =
      exception?.attributes?.['exception.message'] ??
      (statusError ? ('message' in status && status.message) || 'The original request failed.' : undefined);
    const usage = getSpanTokenUsage({ attributes: attributesOf(span) }) ?? replayTokenUsage(output);
    const latency = (getModelTraceSpanEndTime(span) - getModelTraceSpanStartTime(span)) / 1e6;
    const displayFormat = parseAttribute(attribute(span, 'mlflow.message.format'));
    return {
      messages:
        typeof displayFormat === 'string'
          ? (normalizeConversation(output, displayFormat)?.map((message) => ({
              ...message,
              content: message.content ?? null,
            })) ?? replayOutputMessages(output, protocol))
          : replayOutputMessages(output, protocol),
      ...(error && { error: String(error) }),
      ...(attribute(span, 'mlflow.model.response_buffered') !== false &&
        Number.isFinite(latency) &&
        latency >= 0 && { latencyMs: latency }),
      ...(usage && { totalTokens: usage.total_tokens }),
    };
  };
  const requests: RecordedModelRequest[] = [];
  for (const id of descendants) {
    const span = spans.get(id);
    if (!span) continue;
    const envelope = asRecord(parseAttribute(attribute(span, 'mlflow.model.request')));
    if (!envelope) continue;
    if (
      envelope['schema_version'] !== 1 ||
      envelope['encoding'] !== 'json' ||
      envelope['payload_attribute'] !== 'mlflow.spanInputs'
    ) {
      throw new Error('The recorded request uses an unsupported schema version. Update MLflow to replay it.');
    }
    if (typeof envelope['capture_error'] === 'string') throw new Error(envelope['capture_error']);
    const requestJson = attribute(span, 'mlflow.spanInputs');
    if (typeof requestJson !== 'string' || typeof envelope['protocol'] !== 'string') {
      throw new Error('The recorded model request is missing its payload or protocol.');
    }
    const model = attribute(span, 'mlflow.llm.model');
    requests.push({
      spanId: id,
      protocol: envelope['protocol'],
      requestJson,
      ...(typeof model === 'string' && { model }),
      original: originalOf(span, envelope['protocol']),
    });
  }
  if (!requests.length) {
    throw new Error(
      'This span has no recorded provider request. Set MLFLOW_ENABLE_SPAN_REPLAY=true in the tracing application and run it again, or select a captured model_request span.',
    );
  }
  requests.sort((left, right) => {
    const leftSpan = spans.get(left.spanId);
    const rightSpan = spans.get(right.spanId);
    return leftSpan && rightSpan ? getModelTraceSpanStartTime(leftSpan) - getModelTraceSpanStartTime(rightSpan) : 0;
  });
  const model = attribute(selected, 'mlflow.llm.model') ?? requests[requests.length - 1].model;
  return {
    traceId: getModelTraceId(trace),
    spanId,
    spanName: selected.name,
    ...(typeof model === 'string' && { model }),
    requests,
    original: originalOf(selected, requests[requests.length - 1].protocol),
  };
};

export const findReplayEndpoint = (model: string | undefined, endpoints: Endpoint[]): string | undefined => {
  if (!model) return undefined;
  const name = model.replace(/^gateway:\//, '');
  const exact = endpoints.find((endpoint) => endpoint.name === name);
  if (exact) return exact.name;
  const matching = endpoints.filter(
    (endpoint) =>
      endpoint.model_mappings.length === 1 && endpoint.model_mappings[0].model_definition?.model_name === model,
  );
  return matching.length === 1 ? matching[0].name : undefined;
};
