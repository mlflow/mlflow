const MAX_ROW_LENGTH = 2_000;

export function getLargeTextRows(text: string): { start: number; end: number }[] {
  const rows: { start: number; end: number }[] = [];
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
