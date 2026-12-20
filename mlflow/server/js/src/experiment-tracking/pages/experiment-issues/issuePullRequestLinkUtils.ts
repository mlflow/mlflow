export const ISSUE_PULL_REQUEST_URL_KEY = 'mlflow.issues.pullRequestUrl';

export const readIssuePullRequestUrl = (value: string | undefined) => {
  if (value?.startsWith('{')) {
    try {
      const stored = JSON.parse(value);
      if (stored?.merged === true && typeof stored.url === 'string') {
        return parseIssuePullRequestUrl(stored.url);
      }
    } catch {
      return undefined;
    }
    return undefined;
  }
  return parseIssuePullRequestUrl(value);
};

export const parseIssuePullRequestUrl = (value: string | undefined) => {
  const url = value?.trim();
  if (!url || url.length > 2048) {
    return undefined;
  }
  const target =
    /^https:\/\/github\.com\/([\w.-]+\/[\w.-]+)\/pull\/([1-9]\d*)$/.exec(url) ??
    /^https:\/\/gitlab\.com\/([\w.-]+(?:\/[\w.-]+)+)\/-\/merge_requests\/([1-9]\d*)$/.exec(url);
  if (!target) {
    return undefined;
  }
  const [, project, number] = target;
  const isGitLab = url.startsWith('https://gitlab.com/');
  const invalidProject = project.split('/').some((part) => part === '.' || part === '..' || (isGitLab && part === '-'));
  return Number.isSafeInteger(Number(number)) && !invalidProject ? url : undefined;
};
