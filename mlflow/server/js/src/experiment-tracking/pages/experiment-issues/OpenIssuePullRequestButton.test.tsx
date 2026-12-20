import { describe, expect, jest, test } from '@jest/globals';
import userEvent from '@testing-library/user-event';

import { renderWithDesignSystem, screen } from '../../../common/utils/TestUtils.react18';
import { getIssuePullRequestFormUrl, OpenIssuePullRequestButton } from './OpenIssuePullRequestButton';

describe('getIssuePullRequestFormUrl', () => {
  test('uses branch query parameters for a nested GitLab project', () => {
    const url = new URL(getIssuePullRequestFormUrl('https://gitlab.com/team/subgroup/project', 'main', 'fix/refund')!);
    expect(url.pathname).toBe('/team/subgroup/project/-/merge_requests/new');
    expect(url.searchParams.get('merge_request[source_branch]')).toBe('fix/refund');
    expect(url.searchParams.get('merge_request[target_branch]')).toBe('main');
  });

  test.each([
    ['https://github.com.evil.example/team/repo', 'main', 'fix'],
    ['https://gitlab.com/team/../repo', 'main', 'fix'],
    ['https://name:secret@github.com/team/repo', 'main', 'fix'],
    ['https://github.com/team/repo/pull/1', 'main', 'fix'],
    ['https://github.com/team/repo', 'main', 'main'],
  ])('does not build a link for invalid input %s', (repository, base, head) => {
    expect(getIssuePullRequestFormUrl(repository, base, head)).toBeUndefined();
  });
});

test('opens the GitHub form for a pushed fix branch', async () => {
  const user = userEvent.setup();
  const open = jest.spyOn(window, 'open').mockImplementation(() => null);
  try {
    renderWithDesignSystem(<OpenIssuePullRequestButton issueId="iss-a" />);
    await user.click(screen.getByRole('button', { name: 'Open pull request' }));
    const submit = screen.getByRole('button', { name: 'Continue to code host' });
    expect(submit).toBeDisabled();
    await user.type(screen.getByLabelText('Repository URL'), 'https://github.com/team/repo');
    await user.type(screen.getByLabelText('Fix branch'), 'fix/refund');
    await user.click(submit);
    expect(open).toHaveBeenCalledWith(
      'https://github.com/team/repo/compare/main...fix%2Frefund?expand=1',
      '_blank',
      'noopener,noreferrer',
    );
  } finally {
    open.mockRestore();
  }
});
