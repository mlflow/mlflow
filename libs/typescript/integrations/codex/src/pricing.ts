import { readFileSync } from 'node:fs';
import type { TokenUsage } from './types.js';

interface Rates {
  input_per_million_tokens: number;
  output_per_million_tokens: number;
  cache_read_per_million_tokens?: number;
  cache_write_per_million_tokens?: number;
  long_context?: (Partial<Rates> & { threshold_tokens: number })[];
}

type Catalog = { models: Record<string, { pricing?: Rates }> };
export interface LlmCost {
  input_cost: number;
  output_cost: number;
  total_cost: number;
}

// One fetch per hook process, shared by all requests in the turn.
const catalogs = new Map<string, Promise<Catalog | undefined>>();

export function loadPricing(): Promise<Catalog | undefined> {
  const base =
    process.env.MLFLOW_MODEL_CATALOG_URI ??
    'https://github.com/mlflow/mlflow/releases/download/model-catalog%2Flatest';
  if (!base.trim()) {
    return Promise.resolve(undefined);
  }
  const url = `${base.replace(/\/+$/, '')}/openai.json`;
  let pending = catalogs.get(url);
  if (!pending) {
    pending = (async () => {
      try {
        if (url.startsWith('file:')) {
          return JSON.parse(readFileSync(new URL(url), 'utf8')) as Catalog;
        }
        const response = await fetch(url, { signal: AbortSignal.timeout(5000) });
        return response.ok ? ((await response.json()) as Catalog) : undefined;
      } catch {
        return undefined;
      }
    })();
    catalogs.set(url, pending);
  }
  return pending;
}

export function calculateCost(
  catalog: Catalog | undefined,
  model: string,
  usage: TokenUsage,
): LlmCost | undefined {
  const pricing = catalog?.models?.[model.replace(/^openai\//, '')]?.pricing;
  if (pricing?.input_per_million_tokens == null || pricing.output_per_million_tokens == null) {
    return undefined;
  }
  let rates = pricing;
  for (const tier of [...(pricing.long_context ?? [])].sort(
    (a, b) => a.threshold_tokens - b.threshold_tokens,
  )) {
    if (usage.input_tokens > tier.threshold_tokens) {
      rates = { ...rates, ...tier };
    }
  }
  const cached = usage.cached_input_tokens ?? 0;
  const written = usage.cache_write_input_tokens ?? 0;
  // Codex includes both cache categories in input_tokens.
  const input =
    (Math.max(usage.input_tokens - cached - written, 0) * rates.input_per_million_tokens +
      cached * (rates.cache_read_per_million_tokens ?? rates.input_per_million_tokens) +
      written * (rates.cache_write_per_million_tokens ?? rates.input_per_million_tokens)) /
    1e6;
  const output = (usage.output_tokens * rates.output_per_million_tokens) / 1e6;
  return { input_cost: input, output_cost: output, total_cost: input + output };
}
