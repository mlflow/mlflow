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

  it('retains line numbers for large expanded containers', () => {
    const value = Object.fromEntries(Array.from({ length: 1000 }, (_, index) => [`key-${index}`, index]));
    const full = getJsonRows(value, expandToDefaultDepth);

    expect(full).toHaveLength(1002);
    expect(full.at(-1)).toMatchObject({ kind: 'close', line: 1002 });
  });

  it('bounds an expanded string without renumbering its sibling', () => {
    const value = 'a'.repeat(1999) + '🐈' + 'b'.repeat(4500);
    const root = { document: value, sibling: value };
    const rows = getJsonRows(root, expandToDefaultDepth, new Set([2]));
    const chunks = rows.flatMap((row) => (row.kind === 'stringChunk' ? [row.value.slice(row.start, row.end)] : []));

    expect(chunks[0]).toHaveLength(1999);
    expect(chunks.every((chunk) => chunk.length <= 2000)).toBe(true);
    expect(chunks.join('')).toBe(value);
    expect(rows.at(-2)).toMatchObject({ kind: 'primitive', nodeKey: 'sibling', line: 3 });
    expect(rows.at(-1)).toMatchObject({ kind: 'close', line: 4 });
  });
});
