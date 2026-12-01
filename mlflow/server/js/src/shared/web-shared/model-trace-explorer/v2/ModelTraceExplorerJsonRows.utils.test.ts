import { describe, expect, it } from '@jest/globals';

import { DEFAULT_JSON_ROWS_EXPAND_DEPTH, getJsonRows, JSON_ROWS_MAX_DEPTH } from './ModelTraceExplorerJsonRows.utils';

const expandToDefaultDepth = (_container: WeakKey, depth: number) => depth <= DEFAULT_JSON_ROWS_EXPAND_DEPTH;

const describeRows = (rows: ReturnType<typeof getJsonRows>) =>
  rows.map((row) => {
    switch (row.kind) {
      case 'primitive':
        return `${row.line} ${row.nodeKey ?? '-'}=${String(row.value)}${row.isLast ? '' : ','}`;
      case 'open':
        return `${row.line} ${row.nodeKey ?? '-'}${row.isArray ? '[' : '{'}${row.collapsed ? '...' : ''}`;
      case 'close':
        return `${row.line} ${row.isArray ? ']' : '}'}`;
      default:
        return `${row.line} max-depth`;
    }
  });

describe('getJsonRows', () => {
  it('keeps depth-limited line counts correct when the same value appears at another depth', () => {
    const leaf = { nested: { value: 1 } };
    let deep: unknown = leaf;
    for (let depth = 0; depth < 100; depth++) deep = [deep];
    getJsonRows(deep, () => false);
    const rows = getJsonRows({ leaf, after: true }, (_container, depth) => depth === 0);
    expect(describeRows(rows)).toEqual(['1 -{', '6 leaf{...', '7 after=true', '8 }']);
  });

  it('emits the maximum-depth row for expanded nesting past the cutoff', () => {
    let value: unknown = 'hidden leaf';
    for (let depth = 0; depth < JSON_ROWS_MAX_DEPTH + 2; depth++) value = [value];
    const rows = getJsonRows(value, () => true);
    expect(rows[JSON_ROWS_MAX_DEPTH + 1]).toEqual({
      kind: 'maxDepth',
      depth: JSON_ROWS_MAX_DEPTH + 1,
      line: JSON_ROWS_MAX_DEPTH + 2,
    });
    expect(rows.filter((row) => row.kind === 'maxDepth')).toHaveLength(1);
    expect(rows.some((row) => row.kind === 'primitive')).toBe(false);
  });

  it('stops at the row limit', () => {
    const value = Object.fromEntries(Array.from({ length: 1000 }, (_, index) => [`key-${index}`, index]));
    const full = getJsonRows(value, expandToDefaultDepth);
    const preview = getJsonRows(value, expandToDefaultDepth, 8);

    expect(full).toHaveLength(1002);
    expect(preview).toEqual(full.slice(0, 8));
  });
});
