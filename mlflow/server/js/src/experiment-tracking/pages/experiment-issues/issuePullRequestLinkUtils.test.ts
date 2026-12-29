import { expect, test } from '@jest/globals';

import { parseIssuePullRequestUrl } from './issuePullRequestLinkUtils';

test.each([
  'https://github.com/team/repository/pull/1',
  'https://gitlab.com/team/subgroup/repository/-/merge_requests/7',
])('accepts a submitted change URL %s', (url) => {
  expect(parseIssuePullRequestUrl(` ${url} `)).toBe(url);
});

test.each([
  'https://github.com/other/../pull/1',
  'https://github.com/team/repository/pull/1?redirect=elsewhere',
  'https://gitlab.com/team/repository/-/merge_requests/9007199254740992',
  'https://gitlab.com/team/repository/-/tree/main/-/merge_requests/7',
  'https://github.com.example.com/team/repository/pull/1',
  'https://name:secret@github.com/team/repository/pull/1',
  'https://github.com/team/repository/compare/main...fix',
])('rejects an invalid change URL %s', (url) => {
  expect(parseIssuePullRequestUrl(url)).toBeUndefined();
});
