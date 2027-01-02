import { describe, it, expect } from '@jest/globals';
import {
  generateCopyName,
  hasMixedGeminiDecisionModels,
  hasMixedTypeSafeProviders,
  isGeminiDecisionModel,
} from './gatewayUtils';

describe('gatewayUtils', () => {
  describe('hasMixedTypeSafeProviders', () => {
    it.each<[string[], boolean]>([
      [[], false],
      [['typesafe'], false],
      [['typesafe', 'typesafe'], false],
      [['typesafe', ''], false],
      [['openai', 'anthropic'], false],
      [['typesafe', 'openai'], true],
      [['anthropic', 'typesafe'], true],
    ])('checks provider compatibility for %j', (providers, expected) => {
      expect(hasMixedTypeSafeProviders(providers.map((provider) => ({ provider })))).toBe(expected);
    });
  });

  describe('isGeminiDecisionModel', () => {
    it.each([
      ['gemini', 'gemini-decision-2', true],
      ['vertex_ai', 'gemini-decision-2', true],
      ['gemini', 'models/gemini-decision-1', false],
      ['vertex_ai', 'models/gemini-decision-1', false],
      ['openai', 'gemini-decision-2', false],
      ['vertex_ai', 'gemini-2.5-flash', false],
      ['gemini', 'gemini-decision', false],
      ['gemini', '', false],
      ['gemini', undefined, false],
      [undefined, 'gemini-decision-2', false],
    ])('identifies %s / %s as a decision model: %s', (provider, modelName, expected) => {
      expect(isGeminiDecisionModel(provider, modelName)).toBe(expected);
    });
  });

  describe('hasMixedGeminiDecisionModels', () => {
    it.each<[[string, string][], boolean]>([
      [[], false],
      [[['gemini', 'gemini-decision-2']], false],
      [
        [
          ['gemini', 'gemini-decision-2'],
          ['vertex_ai', 'gemini-decision-2'],
        ],
        false,
      ],
      [
        [
          ['gemini', 'gemini-decision-2'],
          ['gemini', ''],
        ],
        false,
      ],
      [
        [
          ['gemini', 'gemini-decision-2'],
          ['gemini', 'gemini-2.5-flash'],
        ],
        true,
      ],
      [
        [
          ['openai', 'gpt-4o'],
          ['vertex_ai', 'gemini-decision-2'],
        ],
        true,
      ],
    ])('checks model compatibility for %j', (models, expected) => {
      expect(hasMixedGeminiDecisionModels(models.map(([provider, modelName]) => ({ provider, modelName })))).toBe(
        expected,
      );
    });
  });

  describe('generateCopyName', () => {
    it('generates a basic copy name', () => {
      expect(generateCopyName('my-endpoint', [])).toBe('my-endpoint-copy-1');
    });

    it('avoids conflicts with existing names', () => {
      expect(generateCopyName('my-endpoint', ['my-endpoint-copy-1'])).toBe('my-endpoint-copy-2');
    });

    it('skips multiple conflicting names', () => {
      const existing = ['my-endpoint-copy-1', 'my-endpoint-copy-2', 'my-endpoint-copy-3'];
      expect(generateCopyName('my-endpoint', existing)).toBe('my-endpoint-copy-4');
    });

    it('does not conflict with unrelated names', () => {
      expect(generateCopyName('my-endpoint', ['other-endpoint', 'another-copy-1'])).toBe('my-endpoint-copy-1');
    });

    it('handles the original name being in the list', () => {
      expect(generateCopyName('my-endpoint', ['my-endpoint'])).toBe('my-endpoint-copy-1');
    });
  });
});
