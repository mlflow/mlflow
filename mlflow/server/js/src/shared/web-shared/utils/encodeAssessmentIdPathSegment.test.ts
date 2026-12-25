import { describe, expect, it } from '@jest/globals';

import { encodeAssessmentIdPathSegment } from './encodeAssessmentIdPathSegment';

describe('encodeAssessmentIdPathSegment', () => {
  it.each([
    ['a-0123456789abcdef0123456789abcdef', 'a-0123456789abcdef0123456789abcdef'],
    ['a-1?x=1#y %\\', 'a-1%3Fx%3D1%23y%20%25%5C'],
    ['...', '...'],
  ])('encodes %s', (assessmentId, expected) => {
    expect(encodeAssessmentIdPathSegment(assessmentId)).toBe(expected);
  });

  it.each(['a-1/other', '../other', '.', '..'])('rejects %s', (assessmentId) => {
    expect(() => encodeAssessmentIdPathSegment(assessmentId)).toThrow('Invalid assessment ID');
  });
});
