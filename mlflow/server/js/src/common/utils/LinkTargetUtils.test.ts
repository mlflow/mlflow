import { describe, expect, test } from '@jest/globals';
import { isAllowedLinkTarget } from './LinkTargetUtils';

describe('isAllowedLinkTarget', () => {
  test.each([
    // eslint-disable-next-line no-script-url
    'javascript:alert(1)',
    ' JavaScript:alert(1)',
    'java\tscript:alert(1)',
    'java\nscript:alert(1)',
    '\u0001javascript:alert(1)',
    'data:text/html,<p>hi</p>',
    'vbscript:msgbox(1)',
    'file:///etc/passwd',
  ])('refuses %j', (to) => {
    expect(isAllowedLinkTarget(to)).toBe(false);
  });

  test.each([
    'https://mlflow.org/docs/latest/',
    'HTTPS://mlflow.org/',
    'http://localhost:5000/',
    'mailto:someone@example.com',
    '/experiments/1',
    '/experiments/1?tab=runs#section',
    '#/experiments/1',
    'runs/abc',
    './runs/abc',
    '../models',
    '',
  ])('accepts %j', (to) => {
    expect(isAllowedLinkTarget(to)).toBe(true);
  });
});
