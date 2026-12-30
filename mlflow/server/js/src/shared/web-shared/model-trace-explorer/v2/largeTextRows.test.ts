import { describe, expect, it } from '@jest/globals';

import { getLargeTextRows, getLargeTextSearchRows } from './largeTextRows';

describe('getLargeTextRows', () => {
  const getRowText = (text: string) => getLargeTextRows(text).map(({ start, end }) => text.slice(start, end));

  it('retains line breaks and empty lines', () => {
    expect(getRowText('first\n\nlast\n')).toEqual(['first', '', 'last', '']);
  });

  it('bounds long rows without splitting an emoji', () => {
    const prefix = 'a'.repeat(1999);
    expect(getRowText(`${prefix}🙂tail`)).toEqual([prefix, '🙂tail']);
  });
});

describe('getLargeTextSearchRows', () => {
  it('carries the same occurrence across rows and skips empty rows', () => {
    const text = 'start\n\nend';
    const rows = getLargeTextRows(text);
    const { matches } = getLargeTextSearchRows(text, rows, 'T\n\nE');
    expect(matches[0]).toEqual({ firstOffset: 4, firstIndex: 0, lastIndex: 0 });
    expect(matches[1]).toBeUndefined();
    expect(matches[2]).toEqual(matches[0]);
  });

  it('keeps non-overlapping indexes across the long-line boundary', () => {
    const text = 'x'.repeat(1999) + '[.*] [.*]';
    const { matches } = getLargeTextSearchRows(text, getLargeTextRows(text), '[.*]');
    expect(matches).toEqual([
      { firstOffset: 1999, firstIndex: 0, lastIndex: 0 },
      { firstOffset: 1999, firstIndex: 0, lastIndex: 1 },
    ]);
  });

  it('stores one entry per row for dense matches', () => {
    const text = 'x'.repeat(100001);
    const rows = getLargeTextRows(text);
    const { matches } = getLargeTextSearchRows(text, rows, 'x');
    expect(matches).toHaveLength(rows.length);
    expect(matches[0]).toEqual({ firstOffset: 0, firstIndex: 0, lastIndex: 1999 });
    expect(matches[matches.length - 1]?.lastIndex).toBe(100000);
    expect(getLargeTextSearchRows(text, rows, ' ').matches).toEqual([]);
  });
});
