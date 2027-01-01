import { describe, expect, it } from '@jest/globals';

import { getAssessmentValue } from './utils';
import type { Assessment, Expectation } from '../ModelTrace.types';
import { MOCK_ASSESSMENT, MOCK_EXPECTATION } from '../ModelTraceExplorer.test-utils';

const serialized = (value: string): Expectation => ({
  serialized_value: { value, serialization_format: 'JSON_FORMAT' },
});

const expectationAssessment = (expectation: Expectation): Assessment => ({ ...MOCK_EXPECTATION, expectation });

describe('getAssessmentValue', () => {
  it('returns the feedback value', () => {
    expect(getAssessmentValue({ ...MOCK_ASSESSMENT, feedback: { value: 3 } })).toBe(3);
  });

  it.each([[42], [4.5], ['42'], [true], [null]])('returns the direct expectation value %p', (value) => {
    expect(getAssessmentValue(expectationAssessment({ value }))).toBe(value);
  });

  it.each([
    ['42', 42],
    ['-7', -7],
    ['4.5', 4.5],
    ['0', 0],
  ])('returns the serialized number %s as a number', (text, expected) => {
    expect(getAssessmentValue(expectationAssessment(serialized(text)))).toBe(expected);
  });

  it.each([
    ['["fact 1", "fact 2"]'],
    ['{"label": "positive"}'],
    ['"42"'],
    ['true'],
    ['null'],
    ['unfinished {'],
    [''],
    // Not exact as a JavaScript number, so it isn't shown rounded
    ['9007199254740993'],
    ['1e999'],
  ])('returns the serialized text %s unchanged', (text) => {
    expect(getAssessmentValue(expectationAssessment(serialized(text)))).toBe(text);
  });
});
