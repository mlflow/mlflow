import { describe, expect, it } from '@jest/globals';

import { encodeLoggedModelIdPathSegment } from './encodeLoggedModelIdPathSegment';

describe('encodeLoggedModelIdPathSegment', () => {
  it.each([
    ['m-0123456789abcdef', 'm-0123456789abcdef'],
    ['m-1?x=1#y %', 'm-1%3Fx%3D1%23y%20%25'],
    ['...', '...'],
  ])('encodes %s', (loggedModelId, expected) => {
    expect(encodeLoggedModelIdPathSegment(loggedModelId)).toBe(expected);
  });

  it.each(['m-1/artifacts/directories', '../other', '.', '..'])('rejects %s', (loggedModelId) => {
    expect(() => encodeLoggedModelIdPathSegment(loggedModelId)).toThrow('Invalid logged model ID');
  });
});
