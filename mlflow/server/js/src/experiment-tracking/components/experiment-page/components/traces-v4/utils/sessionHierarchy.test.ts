import { describe, expect, test } from '@jest/globals';
import { parseSessionHierarchyLevels, parseSessionPath } from './sessionHierarchy';

describe('session hierarchy', () => {
  test('reads the level names and ordered session values written by the Python SDK', () => {
    expect(parseSessionHierarchyLevels('{"version":1,"levels":[{"name":"Trip"},{"name":"Topic"}]}')).toEqual([
      'Trip',
      'Topic',
    ]);
    expect(parseSessionPath('["trip","topic"]', 2)).toEqual(['trip', 'topic']);
    expect(parseSessionPath('["trip","topic","turn"]', 2)).toEqual(['trip', 'topic', 'turn']);
    expect(parseSessionPath('["trip"]')).toEqual(['trip']);
  });

  test.each([
    null,
    '',
    '{broken',
    '{"version":1,"levels":[{"name":"Trip"},{"name":"Trip"}]}',
    '{"version":"1","levels":[{"name":"Trip"}]}',
    '{"version":1,"levels":[{"name":""}]}',
  ])('ignores an invalid hierarchy tag (%s)', (value) => {
    expect(parseSessionHierarchyLevels(value)).toBeUndefined();
  });

  test.each(['flat', '[]', '["trip",2]'])('keeps non-matching paths flat (%s)', (id) => {
    expect(parseSessionPath(id)).toBeUndefined();
  });
});
