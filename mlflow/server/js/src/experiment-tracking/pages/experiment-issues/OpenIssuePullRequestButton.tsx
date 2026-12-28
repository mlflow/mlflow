import { Button, FormUI, Input, Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';

const parseRepository = (repository: string) => {
  const target = /^https:\/\/(github\.com|gitlab\.com)\/([\w.-]+(?:\/[\w.-]+)+)\/?$/i.exec(repository.trim());
  if (!target) {
    return undefined;
  }

  const [, host, clonePath] = target;
  const isGitHub = host.toLowerCase() === 'github.com';
  const path = clonePath.replace(/\.git$/i, '');
  const parts = path.split('/');
  if (
    (isGitHub ? parts.length !== 2 : parts.includes('-')) ||
    parts.some((part) => !part || part === '.' || part === '..')
  ) {
    return undefined;
  }
  return { isGitHub, path };
};

export const getIssuePullRequestFormUrl = (repository: string, baseBranch: string, fixBranch: string) => {
  const target = parseRepository(repository);
  const base = baseBranch.trim();
  const head = fixBranch.trim();
  if (!target || !base || !head || base === head) {
    return undefined;
  }

  const { isGitHub, path } = target;
  if (isGitHub) {
    try {
      return `https://github.com/${path}/compare/${encodeURIComponent(base)}...${encodeURIComponent(head)}?expand=1`;
    } catch {
      return undefined;
    }
  }
  const params = new URLSearchParams({
    'merge_request[source_branch]': head,
    'merge_request[target_branch]': base,
  });
  return `https://gitlab.com/${path}/-/merge_requests/new?${params}`;
};

export const OpenIssuePullRequestButton = ({ issueId }: { issueId: string }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const id = `issue-pull-request-${issueId}`;
  const [isOpen, setIsOpen] = useState(false);
  const [repository, setRepository] = useState('');
  const [baseBranch, setBaseBranch] = useState('main');
  const [fixBranch, setFixBranch] = useState('');
  const formUrl = getIssuePullRequestFormUrl(repository, baseBranch, fixBranch);
  const invalidRepository = repository.trim() !== '' && !parseRepository(repository);
  const title = intl.formatMessage({
    defaultMessage: 'Open pull request',
    description: 'Button and modal title for opening a pull request from a pushed issue fix',
  });

  return (
    <>
      <Button
        componentId="mlflow.experiment-issues.detail.proposed-fix.open-pull-request"
        css={{ alignSelf: 'flex-start' }}
        onClick={() => setIsOpen(true)}
      >
        {title}
      </Button>
      <Modal
        componentId="mlflow.experiment-issues.detail.proposed-fix.pull-request-dialog"
        title={title}
        visible={isOpen}
        onCancel={() => setIsOpen(false)}
        okText={intl.formatMessage({
          defaultMessage: 'Continue to code host',
          description: 'Action opening the code host pull request form in a new tab',
        })}
        okButtonProps={{ disabled: !formUrl }}
        onOk={() => {
          if (formUrl) {
            window.open(formUrl, '_blank', 'noopener,noreferrer');
            setIsOpen(false);
          }
        }}
      >
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.md }}>
          <Typography.Text color="secondary">
            <FormattedMessage
              defaultMessage="Push your fix branch to GitHub or GitLab, then review and submit the change there."
              description="Instructions for opening the code host pull request form from an MLflow issue"
            />
          </Typography.Text>
          <div>
            <FormUI.Label htmlFor={`${id}-repository`}>
              <FormattedMessage defaultMessage="Repository URL" description="Label for the code host repository URL" />
            </FormUI.Label>
            <Input
              id={`${id}-repository`}
              componentId="mlflow.experiment-issues.detail.proposed-fix.repository-url"
              value={repository}
              onChange={(event) => setRepository(event.target.value)}
              placeholder="https://github.com/owner/repository"
              aria-invalid={invalidRepository}
              aria-describedby={invalidRepository ? `${id}-repository-error` : undefined}
            />
            {invalidRepository && (
              <FormUI.Message
                type="error"
                id={`${id}-repository-error`}
                message={
                  <FormattedMessage
                    defaultMessage="Enter an HTTPS repository URL from GitHub or GitLab."
                    description="Error for a repository URL that cannot open the code host pull request form"
                  />
                }
              />
            )}
          </div>
          <div>
            <FormUI.Label htmlFor={`${id}-base`}>
              <FormattedMessage
                defaultMessage="Base branch"
                description="Label for the target branch of the pull request"
              />
            </FormUI.Label>
            <Input
              id={`${id}-base`}
              componentId="mlflow.experiment-issues.detail.proposed-fix.base-branch"
              value={baseBranch}
              onChange={(event) => setBaseBranch(event.target.value)}
            />
          </div>
          <div>
            <FormUI.Label htmlFor={`${id}-fix`}>
              <FormattedMessage
                defaultMessage="Fix branch"
                description="Label for the branch with the pushed issue fix"
              />
            </FormUI.Label>
            <Input
              id={`${id}-fix`}
              componentId="mlflow.experiment-issues.detail.proposed-fix.fix-branch"
              value={fixBranch}
              onChange={(event) => setFixBranch(event.target.value)}
            />
          </div>
        </div>
      </Modal>
    </>
  );
};
