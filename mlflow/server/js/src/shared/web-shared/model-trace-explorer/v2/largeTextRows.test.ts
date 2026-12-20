import { describe, expect, it } from '@jest/globals';

import { getLargeTextRows } from './largeTextRows';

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
