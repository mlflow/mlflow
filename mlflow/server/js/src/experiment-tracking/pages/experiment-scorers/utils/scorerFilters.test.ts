import { describe, expect, test } from '@jest/globals';
import { matchesScorerFilters, scorerTagOptions } from './scorerFilters';

describe('judge filters', () => {
  const judge = { name: 'Response length', tags: { team: 'support', enabled: '' } };
  const [team, enabled] = scorerTagOptions(judge.tags);

  test('combines a case-insensitive judge name search with every selected tag', () => {
    expect(matchesScorerFilters(judge, ' RESPONSE ', [team.value, enabled.value])).toBe(true);
    expect(matchesScorerFilters(judge, 'duration', [team.value])).toBe(false);
    expect(matchesScorerFilters(judge, 'response', [team.value, JSON.stringify(['env', 'prod'])])).toBe(false);
  });

  test('retains untagged judges without a tag filter and matches empty-value tags explicitly', () => {
    expect(matchesScorerFilters({ name: 'Response length' }, 'response', [])).toBe(true);
    expect(matchesScorerFilters({ name: 'Response length' }, 'response', [enabled.value])).toBe(false);
    expect(enabled.label).toBe('enabled');
  });
});
