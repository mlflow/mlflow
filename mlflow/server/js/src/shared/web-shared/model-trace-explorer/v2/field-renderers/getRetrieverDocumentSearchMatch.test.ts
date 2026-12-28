import { describe, expect, it } from '@jest/globals';

import { getRetrieverDocumentSearchMatch } from './getRetrieverDocumentSearchMatch';

describe('getRetrieverDocumentSearchMatch', () => {
  const documents = [
    { page_content: 'term', metadata: { label: 'term' } },
    { page_content: 'line\nTERM term', metadata: {} },
  ];
  const data = JSON.stringify(documents, null, 2);

  it('counts metadata hits globally and selects the correct document occurrence', () => {
    expect(getRetrieverDocumentSearchMatch(data, documents, 'term', 1)).toBeUndefined();
    expect(getRetrieverDocumentSearchMatch(data, documents, 'term', 3)).toEqual({ documentIndex: 1, matchIndex: 1 });
  });

  it('does not treat a JSON backspace escape as a hit in a document', () => {
    const escaped = [{ page_content: '\b beta', metadata: {} }];
    const serialized = JSON.stringify(escaped, null, 2);
    expect(getRetrieverDocumentSearchMatch(serialized, escaped, 'b', 0)).toBeUndefined();
    expect(getRetrieverDocumentSearchMatch(serialized, escaped, 'b', 1)).toEqual({ documentIndex: 0, matchIndex: 0 });
  });
});
