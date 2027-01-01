import {
  Button,
  CheckIcon,
  ChevronDownIcon,
  ChevronUpIcon,
  CopyIcon,
  Typography,
  useDesignSystemTheme,
} from '@databricks/design-system';
import { useCopyController } from '@databricks/web-shared/copy';
import { useMemo, useState } from 'react';
import { FormattedMessage } from 'react-intl';

import { useLocation } from '../../../common/utils/RoutingUtils';
import { useActiveWorkspace } from '../../../workspaces/utils/WorkspaceUtils';
import type { Issue } from '../../components/run-page/hooks/useSearchIssuesQuery';
import { IssueDetailSectionTitle } from './IssueDetailSectionTitle';
import { IssuePullRequestLink } from './IssuePullRequestLink';
import { OpenIssuePullRequestButton } from './OpenIssuePullRequestButton';
import { buildIssueFixPrompt } from './issueFixPrompt';
import { useIssueEvidenceTraces } from './useIssueEvidenceTraces';

/** How many lines of the prompt show until it is expanded, and their height in `em`. */
const COLLAPSED_PROMPT_LINES = 5;
const PROMPT_LINE_HEIGHT = 1.6;

export interface IssueProposedFixSectionProps {
  experimentId: string;
  issue: Issue;
}

/**
 * The fix prompt for an issue, for a coding agent to run in the connected repository. It is
 * collapsed to its first lines, and its Copy button stays visible either way.
 *
 * The affected traces come from the same query the Evidence section uses, so naming them in the
 * prompt costs no extra request.
 */
export const IssueProposedFixSection = ({ experimentId, issue }: IssueProposedFixSectionProps) => {
  const { theme } = useDesignSystemTheme();
  // Derived from the issue rather than generated: one fix section renders per issue, and issue IDs
  // are already constrained to characters an HTML id accepts.
  const headingId = `issue-fix-heading-${issue.issue_id}`;
  const promptId = `issue-fix-prompt-${issue.issue_id}`;
  const [isExpanded, setIsExpanded] = useState(false);
  const { pathname, search, hash } = useLocation();
  const workspace = useActiveWorkspace();
  // Resolved against the document's base, which carries the server's `--static-prefix`: an origin
  // plus the hash route would drop that prefix and point the agent at an unserved path.
  const issueUrl = new URL(`#${pathname}${search}${hash}`, document.baseURI).toString();
  // Same query as the Evidence section above, so its loading and error states are this section's
  // too -- including the retry it already offers, which is why this one does not repeat it.
  const { traceInfos, isLoading, isError, hasNextPage } = useIssueEvidenceTraces(experimentId, issue.issue_id);
  const traceIds = useMemo(
    () => traceInfos.map((trace) => trace.trace_id).filter((traceId): traceId is string => Boolean(traceId)),
    [traceInfos],
  );
  const prompt = buildIssueFixPrompt(experimentId, issue, issueUrl, {
    traceIds,
    // `GetIssue` returns no trace count, so this is usually undefined and the prompt points to the
    // trace search rather than inventing a total from the page in memory.
    totalTraceCount: issue.trace_count,
    hasMoreTraces: Boolean(hasNextPage),
    workspace,
  });
  const { copied, copy } = useCopyController(prompt);
  // An unresolved lookup reads as "no traces", which would hand the agent a prompt with nothing
  // to inspect. A lookup that resolved to nothing is fine -- that prompt is honest.
  const tracesUnavailable = isLoading || isError;

  return (
    <section
      aria-labelledby={headingId}
      data-testid="experiment-issue-proposed-fix"
      css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-2)' }}
    >
      <div css={{ display: 'flex', flexDirection: 'column', gap: 'var(--db-space-1)' }}>
        <IssueDetailSectionTitle id={headingId}>
          <FormattedMessage
            defaultMessage="Fix this issue"
            description="Experiment issues tab > Issue detail > Heading of the section with a prompt that fixes the issue"
          />
        </IssueDetailSectionTitle>
        <Typography.Text color="secondary">
          <FormattedMessage
            defaultMessage="Copy the prompt below to fix this issue with your coding agent."
            description="Experiment issues tab > Issue detail > Fix this issue section > Explains what the prompt below is for"
          />
        </Typography.Text>
      </div>
      <div
        css={{
          position: 'relative',
          overflow: 'hidden',
          border: '1px solid var(--db-border-base)',
          borderRadius: 'var(--db-shape-container-small)',
          backgroundColor: 'var(--db-surface-subtle)',
        }}
      >
        <div
          css={{
            position: 'absolute',
            top: 'var(--db-space-2)',
            right: 'var(--db-space-2)',
            zIndex: 1,
            backgroundColor: theme.colors.backgroundPrimary,
            borderRadius: theme.borders.borderRadiusSm,
          }}
        >
          <Button
            componentId="mlflow.experiment-issues.detail.proposed-fix.copy"
            size="small"
            disabled={tracesUnavailable}
            icon={copied ? <CheckIcon /> : <CopyIcon />}
            onClick={copy}
          >
            {copied ? (
              <FormattedMessage
                defaultMessage="Copied"
                description="Experiment issues tab > Issue detail > Fix this issue > Shown after the fix prompt was copied"
              />
            ) : (
              <FormattedMessage
                defaultMessage="Copy"
                description="Experiment issues tab > Issue detail > Fix this issue > Copies the fix prompt"
              />
            )}
          </Button>
        </div>
        <pre
          id={promptId}
          css={{
            margin: 0,
            // Room on the right, so the first lines don't run under the Copy button.
            padding: `${theme.spacing.md}px ${theme.spacing.lg * 4}px ${theme.spacing.md}px ${theme.spacing.md}px`,
            fontFamily: 'monospace',
            fontSize: 'var(--db-font-size-sm)',
            lineHeight: PROMPT_LINE_HEIGHT,
            color: `var(--db-text-base, ${theme.colors.textPrimary})`,
            whiteSpace: 'pre-wrap',
            overflowWrap: 'anywhere',
            ...(isExpanded
              ? {}
              : {
                  maxHeight: `calc(${PROMPT_LINE_HEIGHT * COLLAPSED_PROMPT_LINES}em + ${theme.spacing.md}px)`,
                  overflow: 'hidden',
                  maskImage: 'linear-gradient(to bottom, black 60%, transparent)',
                }),
          }}
        >
          {prompt}
        </pre>
        <div css={{ display: 'flex', justifyContent: 'center', borderTop: '1px solid var(--db-border-base)' }}>
          <Button
            componentId="mlflow.experiment-issues.detail.proposed-fix.toggle"
            type="tertiary"
            size="small"
            endIcon={isExpanded ? <ChevronUpIcon /> : <ChevronDownIcon />}
            aria-expanded={isExpanded}
            aria-controls={promptId}
            onClick={() => setIsExpanded((expanded) => !expanded)}
          >
            {isExpanded ? (
              <FormattedMessage
                defaultMessage="Show less"
                description="Experiment issues tab > Issue detail > Fix this issue > Collapses the fix prompt"
              />
            ) : (
              <FormattedMessage
                defaultMessage="Show more"
                description="Experiment issues tab > Issue detail > Fix this issue > Expands the whole fix prompt"
              />
            )}
          </Button>
        </div>
      </div>
      <div css={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: theme.spacing.sm }}>
        <OpenIssuePullRequestButton issueId={issue.issue_id} />
        <IssuePullRequestLink issue={issue} />
      </div>
    </section>
  );
};
