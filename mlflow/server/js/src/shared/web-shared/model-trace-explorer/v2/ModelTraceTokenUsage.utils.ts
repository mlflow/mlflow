import type { TokenUsage } from '../ModelTraceExplorerTokenUsageHoverCard';
import { mayBeJsonText } from '../attributeJson';

// Breakdowns the backend writes to `mlflow.chat.tokenUsage` beyond the base counts (see TokenUsageKey).
const TOKEN_USAGE_DETAIL_KEYS = [
  'reasoning_output_tokens',
  'text_input_tokens',
  'text_output_tokens',
  'text_cache_read_input_tokens',
  'image_input_tokens',
  'image_output_tokens',
  'image_cache_read_input_tokens',
  'audio_input_tokens',
  'audio_output_tokens',
  'audio_cache_read_input_tokens',
] as const;

export type TokenUsageDetailKey = (typeof TOKEN_USAGE_DETAIL_KEYS)[number];

export type SpanTokenUsage = Partial<TokenUsage> &
  Pick<TokenUsage, 'total_tokens'> &
  Partial<Record<TokenUsageDetailKey, number>>;

const compactNumberFormatter = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });

export const formatCompactNumber = (value: number): string => compactNumberFormatter.format(value);

export interface SpanTokenUsageSource {
  attributes?: unknown;
  tokenUsage?: SpanTokenUsage;
}

const MLFLOW_TOKEN_USAGE_ATTRIBUTE = 'mlflow.chat.tokenUsage';
const OTEL_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.input_tokens';
const OTEL_OUTPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.output_tokens';
const OTEL_LEGACY_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.prompt_tokens';
const OTEL_LEGACY_OUTPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.completion_tokens';
const OTEL_CACHE_READ_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.cache_read.input_tokens';
const OTEL_CACHE_CREATION_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.cache_creation.input_tokens';
// The underscore spelling is non-standard but still emitted by some producers.
const OTEL_LEGACY_CACHE_READ_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.cache_read_input_tokens';
const OTEL_LEGACY_CACHE_CREATION_INPUT_TOKENS_ATTRIBUTE = 'gen_ai.usage.cache_creation_input_tokens';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value);

const getAttribute = (attributes: unknown, key: string): unknown => {
  if (isRecord(attributes)) {
    return attributes[key];
  }

  if (!Array.isArray(attributes)) {
    return undefined;
  }

  const attribute = attributes.find((candidate) => isRecord(candidate) && candidate['key'] === key);
  if (!isRecord(attribute) || !isRecord(attribute['value'])) {
    return undefined;
  }

  const value = attribute['value'];
  return value['string_value'] ?? value['int_value'] ?? value['double_value'] ?? value['bool_value'];
};

const getFiniteNumber = (value: unknown): number | undefined => {
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : undefined;
  }

  if (typeof value !== 'string' || value.trim() === '') {
    return undefined;
  }

  const parsedValue = Number(value);
  return Number.isFinite(parsedValue) ? parsedValue : undefined;
};

const getNumberField = (value: Record<string, unknown>, field: string): number | undefined =>
  getFiniteNumber(value[field]);

const normalizeMlflowTokenUsage = (value: unknown): SpanTokenUsage | undefined => {
  let parsedValue = value;
  if (typeof parsedValue === 'string') {
    if (!mayBeJsonText(parsedValue)) {
      return undefined;
    }
    try {
      parsedValue = JSON.parse(parsedValue);
    } catch {
      return undefined;
    }
  }

  if (!isRecord(parsedValue)) {
    return undefined;
  }

  let inputTokens = getNumberField(parsedValue, 'input_tokens');
  let outputTokens = getNumberField(parsedValue, 'output_tokens');
  const totalTokens =
    getNumberField(parsedValue, 'total_tokens') ??
    (inputTokens !== undefined && outputTokens !== undefined ? inputTokens + outputTokens : undefined);

  if (totalTokens === undefined) {
    return undefined;
  }

  if (inputTokens === undefined && outputTokens !== undefined) {
    inputTokens = Math.max(totalTokens - outputTokens, 0);
  }
  if (outputTokens === undefined && inputTokens !== undefined) {
    outputTokens = Math.max(totalTokens - inputTokens, 0);
  }

  const cacheReadInputTokens = getNumberField(parsedValue, 'cache_read_input_tokens');
  const cacheCreationInputTokens = getNumberField(parsedValue, 'cache_creation_input_tokens');

  const detailUsage: Partial<Record<TokenUsageDetailKey, number>> = {};
  for (const key of TOKEN_USAGE_DETAIL_KEYS) {
    const value = getNumberField(parsedValue, key);
    if (value !== undefined) {
      detailUsage[key] = value;
    }
  }

  return {
    total_tokens: totalTokens,
    ...(inputTokens !== undefined ? { input_tokens: inputTokens } : {}),
    ...(outputTokens !== undefined ? { output_tokens: outputTokens } : {}),
    ...(cacheReadInputTokens !== undefined ? { cache_read_input_tokens: cacheReadInputTokens } : {}),
    ...(cacheCreationInputTokens !== undefined ? { cache_creation_input_tokens: cacheCreationInputTokens } : {}),
    ...detailUsage,
  };
};

const getOtelCacheTokens = (
  attributes: unknown,
): Partial<Pick<TokenUsage, 'cache_read_input_tokens' | 'cache_creation_input_tokens'>> => {
  const cacheReadInputTokens =
    getFiniteNumber(getAttribute(attributes, OTEL_CACHE_READ_INPUT_TOKENS_ATTRIBUTE)) ??
    getFiniteNumber(getAttribute(attributes, OTEL_LEGACY_CACHE_READ_INPUT_TOKENS_ATTRIBUTE));
  const cacheCreationInputTokens =
    getFiniteNumber(getAttribute(attributes, OTEL_CACHE_CREATION_INPUT_TOKENS_ATTRIBUTE)) ??
    getFiniteNumber(getAttribute(attributes, OTEL_LEGACY_CACHE_CREATION_INPUT_TOKENS_ATTRIBUTE));

  return {
    ...(cacheReadInputTokens !== undefined ? { cache_read_input_tokens: cacheReadInputTokens } : {}),
    ...(cacheCreationInputTokens !== undefined ? { cache_creation_input_tokens: cacheCreationInputTokens } : {}),
  };
};

const getOtelTokenUsage = (attributes: unknown): SpanTokenUsage | undefined => {
  const inputTokens =
    getFiniteNumber(getAttribute(attributes, OTEL_INPUT_TOKENS_ATTRIBUTE)) ??
    getFiniteNumber(getAttribute(attributes, OTEL_LEGACY_INPUT_TOKENS_ATTRIBUTE));
  const outputTokens =
    getFiniteNumber(getAttribute(attributes, OTEL_OUTPUT_TOKENS_ATTRIBUTE)) ??
    getFiniteNumber(getAttribute(attributes, OTEL_LEGACY_OUTPUT_TOKENS_ATTRIBUTE));

  if (inputTokens === undefined || outputTokens === undefined) {
    return undefined;
  }

  return {
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    total_tokens: inputTokens + outputTokens,
    ...getOtelCacheTokens(attributes),
  };
};

export const getSpanTokenUsage = (span: SpanTokenUsageSource): SpanTokenUsage | undefined => {
  if (span.tokenUsage) {
    return span.tokenUsage;
  }

  // The token usage blob owns the fields it provides; OTel attributes fill in the rest.
  const mlflowUsage = normalizeMlflowTokenUsage(getAttribute(span.attributes, MLFLOW_TOKEN_USAGE_ATTRIBUTE));
  const otelUsage = getOtelTokenUsage(span.attributes);
  const base = mlflowUsage && otelUsage ? { ...otelUsage, ...mlflowUsage } : (mlflowUsage ?? otelUsage);

  if (!base) {
    return undefined;
  }

  // OTel cache attributes must fill in even when getOtelTokenUsage bailed for missing
  // input/output; the blob still owns any cache field it already provides.
  return { ...getOtelCacheTokens(span.attributes), ...base };
};
