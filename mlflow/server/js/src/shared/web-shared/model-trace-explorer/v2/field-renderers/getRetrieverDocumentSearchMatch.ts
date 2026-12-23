import { escapeRegExp } from 'lodash';

import type { RetrieverDocument } from '../ModelTrace.types';

export function getRetrieverDocumentSearchMatch(
  data: string,
  documents: Pick<RetrieverDocument, 'page_content'>[],
  query: string,
  activeMatchIndex: number,
) {
  const pattern = escapeRegExp(query.trim());
  if (!pattern) return undefined;

  let selected: RegExpMatchArray | undefined;
  let index = 0;
  for (const match of data.matchAll(new RegExp(pattern, 'gi'))) {
    if (index++ === activeMatchIndex) {
      selected = match;
      break;
    }
  }
  if (selected?.index === undefined) return undefined;

  // Global search indexes the pretty-printed JSON, including metadata and escapes.
  const property = '\n    "page_content": ';
  let cursor = 0;
  for (const [documentIndex, document] of documents.entries()) {
    if (typeof document.page_content !== 'string') continue;
    const value = JSON.stringify(document.page_content);
    const propertyStart = data.indexOf(property + value, cursor);
    if (propertyStart < 0) continue;
    const start = propertyStart + property.length + 1;
    cursor = start + value.length - 1;
    if (selected.index < start || selected.index + selected[0].length >= cursor) continue;

    try {
      const prefix: string = JSON.parse('"' + data.slice(start, selected.index) + '"');
      const literalMatch = new RegExp(pattern, 'iy');
      literalMatch.lastIndex = prefix.length;
      if (literalMatch.test(document.page_content)) {
        const regex = new RegExp(pattern, 'gi');
        let matchIndex = 0;
        while (regex.exec(prefix)) matchIndex++;
        return { documentIndex, matchIndex };
      }
    } catch {
      // A hit inside an escape sequence has no plain-text equivalent.
    }
    return undefined;
  }
  return undefined;
}
