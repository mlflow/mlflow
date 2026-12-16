import { HoverCard, Overflow, Tag, useDesignSystemTheme } from '@databricks/design-system';
import { useNavigate } from '@mlflow/mlflow/src/common/utils/RoutingUtils';
import Routes from '@mlflow/mlflow/src/experiment-tracking/routes';
import { ExperimentPageTabName } from '@mlflow/mlflow/src/experiment-tracking/constants';
import { shouldEnableExperimentIssuesTab } from '@mlflow/mlflow/src/common/utils/FeatureUtils';
import { getIssue } from '@mlflow/mlflow/src/experiment-tracking/components/run-page/hooks/useGetIssueQuery';
import { SELECTED_ISSUE_ID_PARAM } from '@mlflow/mlflow/src/experiment-tracking/constants';

import { useVisibleIssueIds } from '../../model-trace-explorer/hooks/useVisibleIssueReferences';

import { NullCell } from './NullCell';
import { StackedComponents } from './StackedComponents';

export interface Issue {
  id: string;
  name: string;
}

const IssueTag = ({ issue }: { issue: Issue }) => {
  const navigate = useNavigate();

  const handleClick = async () => {
    // The experiment Issues tab is the only destination for an issue, so there is nowhere to go
    // while it is disabled. Issues logged by an earlier build can outlive the flag being turned
    // back off, and their tags would otherwise navigate to a Page Not Found.
    if (!shouldEnableExperimentIssuesTab()) {
      return;
    }
    try {
      const issueData = await getIssue(issue.id);
      if (issueData.experiment_id) {
        const baseUrl = Routes.getExperimentPageTabRoute(issueData.experiment_id, ExperimentPageTabName.Issues);
        const params = new URLSearchParams({ [SELECTED_ISSUE_ID_PARAM]: issue.id });
        const url = `${baseUrl}?${params.toString()}`;
        navigate(url);
      }
    } catch (error) {
      // fail silently
    }
  };

  return (
    <Tag
      componentId="mlflow.genai-traces-table.issue-tag"
      color="coral"
      css={{ width: 'min-content', maxWidth: '100%', cursor: 'pointer' }}
      onClick={handleClick}
    >
      {issue.name}
    </Tag>
  );
};

const IssuesList = ({
  issues,
  isComparing,
  experimentId,
}: {
  issues: Issue[] | undefined;
  isComparing: boolean;
  experimentId: string | undefined;
}) => {
  const { theme } = useDesignSystemTheme();
  // A trace keeps its reference to an issue after someone marks it "Not an issue", so the column
  // listed findings that had already been ruled out.
  const visibleIssueIds = useVisibleIssueIds(
    (issues ?? []).map(({ id }) => id),
    experimentId,
  );
  const visibleIssues = (issues ?? []).filter(({ id }) => visibleIssueIds.has(id));

  if (visibleIssues.length === 0) {
    return <NullCell isComparing={isComparing} />;
  }

  const firstIssue = visibleIssues[0];
  const remainingIssues = visibleIssues.slice(1);

  return (
    <div css={{ display: 'flex', flexDirection: 'column', gap: theme.spacing.xs, minWidth: 0 }}>
      <Overflow>
        <IssueTag issue={firstIssue} />
      </Overflow>
      {remainingIssues.length > 0 && (
        <HoverCard
          trigger={
            <Tag
              componentId="mlflow.genai-traces-table.issue-tag-overflow-trigger"
              css={{
                cursor: 'default',
                width: 'fit-content',
              }}
            >
              +{remainingIssues.length}
            </Tag>
          }
          content={
            <div
              css={{
                display: 'flex',
                flexDirection: 'column',
                gap: theme.spacing.xs,
                maxHeight: 200,
                overflowY: 'auto',
              }}
            >
              {remainingIssues.map((issue) => (
                <IssueTag key={issue.id} issue={issue} />
              ))}
            </div>
          }
        />
      )}
    </div>
  );
};

export const IssuesCell = ({
  issues,
  otherIssues,
  isComparing,
  experimentId,
}: {
  issues: Issue[] | undefined;
  otherIssues: Issue[] | undefined;
  isComparing: boolean;
  /** The trace's own experiment. Defaults to the host's, which is wrong when traces span experiments. */
  experimentId?: string;
}) => {
  return (
    <StackedComponents
      first={<IssuesList issues={issues} isComparing={isComparing} experimentId={experimentId} />}
      second={isComparing && <IssuesList issues={otherIssues} isComparing={isComparing} experimentId={experimentId} />}
    />
  );
};
