import { Alert, Button, FormUI, Input, Modal, Typography, useDesignSystemTheme } from '@databricks/design-system';
import { useState } from 'react';
import { FormattedMessage, useIntl } from 'react-intl';

import type { Issue } from '../../components/run-page/hooks/useSearchIssuesQuery';
import {
  ISSUE_PULL_REQUEST_URL_KEY,
  parseIssuePullRequestUrl,
  readIssuePullRequestUrl,
} from './issuePullRequestLinkUtils';
import { useSetIssuePullRequestLink } from './useExperimentIssues';

export const IssuePullRequestLink = ({ issue }: { issue: Issue }) => {
  const { theme } = useDesignSystemTheme();
  const intl = useIntl();
  const inputId = `issue-pull-request-link-${issue.issue_id}`;
  const saved = readIssuePullRequestUrl(issue.metadata?.[ISSUE_PULL_REQUEST_URL_KEY]);
  const [draft, setDraft] = useState('');
  const [isOpen, setIsOpen] = useState(false);
  const mutation = useSetIssuePullRequestLink(issue.experiment_id, issue.issue_id);
  const link = parseIssuePullRequestUrl(draft);
  const invalidLink = draft.trim() !== '' && !link;
  const removing = Boolean(saved && !draft.trim());
  const title = saved ? (
    <FormattedMessage defaultMessage="Edit pull request link" description="Action to edit a saved issue fix link" />
  ) : (
    <FormattedMessage
      defaultMessage="Link pull request"
      description="Action to associate a submitted pull request with an issue"
    />
  );

  return (
    <>
      {saved && (
        <Typography.Link
          componentId="mlflow.experiment-issues.detail.proposed-fix.view-pull-request"
          href={saved}
          openInNewTab
        >
          <FormattedMessage
            defaultMessage="View linked change"
            description="Link to the saved issue fix on its code host"
          />
        </Typography.Link>
      )}
      <Button
        componentId="mlflow.experiment-issues.detail.proposed-fix.link-pull-request"
        onClick={() => {
          mutation.reset();
          setDraft(saved ?? '');
          setIsOpen(true);
        }}
      >
        {title}
      </Button>
      <Modal
        componentId="mlflow.experiment-issues.detail.proposed-fix.link-pull-request-dialog"
        title={title}
        visible={isOpen}
        onCancel={() => setIsOpen(false)}
        confirmLoading={mutation.isLoading}
        okButtonProps={{ disabled: !removing && (!link || link === saved) }}
        okText={
          removing ? (
            <FormattedMessage defaultMessage="Remove link" description="Remove the linked code change from the issue" />
          ) : (
            <FormattedMessage defaultMessage="Save link" description="Save the linked code change on the issue" />
          )
        }
        onOk={() => mutation.mutate(link, { onSuccess: () => setIsOpen(false) })}
      >
        <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.sm }}>
          <FormUI.Label htmlFor={inputId}>
            {intl.formatMessage({
              defaultMessage: 'Pull request or merge request URL',
              description: 'Label for the submitted GitHub pull request or GitLab merge request link',
            })}
          </FormUI.Label>
          <Input
            id={inputId}
            componentId="mlflow.experiment-issues.detail.proposed-fix.link-pull-request-url"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            aria-invalid={invalidLink}
            aria-describedby={invalidLink ? `${inputId}-error` : undefined}
          />
          {invalidLink && (
            <FormUI.Message
              type="error"
              id={`${inputId}-error`}
              message={
                <FormattedMessage
                  defaultMessage="Enter a GitHub pull request or GitLab merge request URL that ends at its number."
                  description="Error shown when an issue link is not a valid pull request or merge request URL"
                />
              }
            />
          )}
          {mutation.isError && (
            <Alert
              componentId="mlflow.experiment-issues.detail.proposed-fix.link-pull-request-error"
              type="error"
              closable={false}
              message={
                <FormattedMessage
                  defaultMessage="Unable to update the link"
                  description="Error saving the issue fix link"
                />
              }
            />
          )}
        </div>
      </Modal>
    </>
  );
};
