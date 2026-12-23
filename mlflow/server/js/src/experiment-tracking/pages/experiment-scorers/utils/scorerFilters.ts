import type { ScheduledScorer } from '../types';

export const scorerTagLabel = (key: string, value: string) => (value ? `${key}: ${value}` : key);

export const scorerTagOptions = (tags?: Record<string, string>) =>
  Object.entries(tags ?? {}).map(([key, value]) => ({
    value: JSON.stringify([key, value]),
    label: scorerTagLabel(key, value),
  }));

export function matchesScorerFilters(
  scorer: Pick<ScheduledScorer, 'name' | 'tags'>,
  name: string,
  tagValues: string[],
) {
  if (!scorer.name.toLowerCase().includes(name.trim().toLowerCase())) {
    return false;
  }
  const tags = new Set(scorerTagOptions(scorer.tags).map((option) => option.value));
  return tagValues.every((value) => tags.has(value));
}
