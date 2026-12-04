import { describe, expect, test } from '@jest/globals';
import { getImageChartShowRunParams } from './useImageChartShowRunParams';

describe('getImageChartShowRunParams', () => {
  test.each([
    // [chart config, global config, expected]
    [{ showRunParams: true, useGlobalShowRunParams: true }, undefined, true],
    [{ showRunParams: true, useGlobalShowRunParams: true }, { showRunParams: false }, false],
    [{ showRunParams: false, useGlobalShowRunParams: true }, { showRunParams: true }, true],
    [{ showRunParams: true, useGlobalShowRunParams: false }, { showRunParams: false }, true],
    [{ showRunParams: false, useGlobalShowRunParams: false }, { showRunParams: true }, false],
    // Charts saved before the global setting existed
    [{ showRunParams: true }, { showRunParams: false }, false],
    [{ showRunParams: true }, undefined, true],
    [{ showRunParams: false }, { showRunParams: true }, false],
    [{}, { showRunParams: false }, false],
    [{}, undefined, true],
  ])('chart %j with global settings %j shows run params: %s', (config, globalConfig, expected) => {
    expect(getImageChartShowRunParams(config, globalConfig)).toBe(expected);
  });
});
