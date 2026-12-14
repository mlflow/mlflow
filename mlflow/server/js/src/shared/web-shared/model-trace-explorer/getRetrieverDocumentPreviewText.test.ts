import { expect, it } from '@jest/globals';

import { getRetrieverDocumentPreviewText } from './getRetrieverDocumentPreviewText';

it('bounds previews without splitting emoji or rejecting missing content', () => {
  const prefix = 'x'.repeat(998);
  expect(getRetrieverDocumentPreviewText(`${prefix}🌳`)).toBe(`${prefix}🌳`);
  expect(getRetrieverDocumentPreviewText('x'.repeat(1001))).toBe(`${'x'.repeat(999)}…`);
  expect(getRetrieverDocumentPreviewText(`${prefix}🌳tail`)).toBe(`${prefix}…`);
  expect(getRetrieverDocumentPreviewText(null as unknown as string)).toBeNull();
});
