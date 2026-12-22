import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { calculateCost } from '../src/pricing';

const catalog = JSON.parse(readFileSync(resolve(__dirname, 'fixtures/openai.json'), 'utf8'));

describe('Codex catalog pricing', () => {
  it('charges cached input once and includes reasoning only through output_tokens', () => {
    const cost = calculateCost(catalog, 'priced-model', {
      input_tokens: 2000,
      cached_input_tokens: 800,
      cache_write_input_tokens: 100,
      output_tokens: 300,
      reasoning_output_tokens: 200,
      total_tokens: 2300,
    });
    expect(cost?.input_cost).toBeCloseTo(0.00261, 10);
    expect(cost?.output_cost).toBeCloseTo(0.003, 10);
    expect(cost?.total_cost).toBeCloseTo(0.00561, 10);
  });

  it('selects long-context prices using each request input, including cached tokens', () => {
    const cost = calculateCost(catalog, 'openai/priced-model', {
      input_tokens: 300000,
      cached_input_tokens: 200000,
      output_tokens: 100,
      total_tokens: 300100,
    });
    expect(cost?.input_cost).toBeCloseTo(0.48, 10);
    expect(cost?.output_cost).toBeCloseTo(0.0015, 10);
  });

  it('omits cost when the model or its catalog is unavailable', () => {
    const usage = { input_tokens: 100, output_tokens: 100, total_tokens: 200 };
    expect(calculateCost(catalog, 'unlisted-model', usage)).toBeUndefined();
    expect(calculateCost(undefined, 'priced-model', usage)).toBeUndefined();
  });
});
