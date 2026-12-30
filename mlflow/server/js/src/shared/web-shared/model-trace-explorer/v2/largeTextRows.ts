import { escapeRegExp } from 'lodash';

const MAX_ROW_LENGTH = 2_000;

type TextRow = { start: number; end: number };
type RowMatches = { firstOffset: number; firstIndex: number; lastIndex: number };

export function getLargeTextRows(text: string): TextRow[] {
  const rows: TextRow[] = [];
  let start = 0;
  do {
    const newline = text.indexOf('\n', start);
    const lineEnd = newline < 0 ? text.length : newline;
    do {
      let end = Math.min(start + MAX_ROW_LENGTH, lineEnd);
      // Keep UTF-16 surrogate pairs together when splitting long lines.
      if (end < lineEnd && /[\uD800-\uDBFF]/.test(text[end - 1]) && /[\uDC00-\uDFFF]/.test(text[end])) {
        end--;
      }
      rows.push({ start, end });
      start = end;
    } while (start < lineEnd);
    if (newline < 0) break;
    start = newline + 1;
  } while (start <= text.length);
  return rows;
}

export function getLargeTextSearchRows(text: string, rows: TextRow[], query: string) {
  const matches: (RowMatches | undefined)[] = [];
  const pattern = escapeRegExp(query.trim());
  if (!pattern) return { pattern, matches, matchCount: 0 };

  const regex = new RegExp(pattern, 'gi');
  let rowIndex = 0;
  let matchIndex = 0;
  for (const match of text.matchAll(regex)) {
    const start = match.index;
    const end = start + match[0].length;
    while (rowIndex < rows.length && rows[rowIndex].end <= start) rowIndex++;
    for (let index = rowIndex; index < rows.length && rows[index].start < end; index++) {
      const row = rows[index];
      if (row.start === row.end) continue;
      const entry = matches[index] ?? { firstOffset: start, firstIndex: matchIndex, lastIndex: matchIndex };
      entry.lastIndex = matchIndex;
      matches[index] = entry;
    }
    matchIndex++;
  }
  return { pattern, matches, matchCount: matchIndex };
}
