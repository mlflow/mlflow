export const ISSUE_PULL_REQUEST_URL_KEY = 'mlflow.issues.pullRequestUrl';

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
  return Number.isSafeInteger(Number(number)) && !project.split('/').some((part) => part === '.' || part === '..')
    ? url
    : undefined;
};
